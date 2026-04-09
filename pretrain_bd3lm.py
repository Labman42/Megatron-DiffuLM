# Copyright (c) 2025, NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Pretrain Block Diffusion Language Model (BD3LM).

Extends MDLM (pretrain_diffusion.py) with block-wise attention for the
Block Diffusion training objective from:
    Block Diffusion: Interpolating Between Autoregressive and Diffusion Language Models
    https://arxiv.org/abs/2503.09573

Key differences from MDLM:
- Input is doubled: concat([x_t, x_0], dim=1) → shape [b, 2L]
- Position IDs repeat: [0..L-1, 0..L-1]
- Block attention mask: 3-part specialized mask (M_BD | M_OBC | M_BC)
- Loss only on first L tokens (x_t predictions); x_0 half has zero loss_mask
"""

# Capture the true program start time BEFORE any heavy imports.
import time
_PROGRAM_START_TIME = time.time()

# Suppress warnings on all ranks but rank 0.
import os
import warnings
rank = int(os.environ.get('RANK', 0))
if rank != 0:
    warnings.filterwarnings("ignore", category=UserWarning)
    warnings.filterwarnings("ignore", category=FutureWarning)

from functools import partial
from typing import Optional

import torch

from diffusion_builders import bd3lm_builder
from megatron.core import parallel_state
from megatron.core.datasets.blended_megatron_dataset_builder import BlendedMegatronDatasetBuilder
from megatron.core.datasets.gpt_dataset import GPTDataset, GPTDatasetConfig, MockGPTDataset
from megatron.core.enums import ModelType
from megatron.core.models.diffusion.alpha_scheduler import get_alpha_scheduler
from megatron.core.rerun_state_machine import get_rerun_state_machine
from megatron.core.utils import get_attr_wrapped_model, StragglerDetector
from megatron.training import (
    get_args,
    get_timers,
    get_tokenizer,
    pretrain,
    print_rank_0,
    set_startup_timestamps,
)
from megatron.training.arguments import core_transformer_config_from_args
from megatron.training.utils import (
    get_batch_on_this_cp_rank,
    get_batch_on_this_tp_rank,
    get_blend_and_blend_per_split,
    is_first_or_last_pipeline_stage,
)
from model_provider import model_provider

stimer = StragglerDetector()

# Module-level scheduler cache (instantiated once per process).
_scheduler = None


def _get_scheduler():
    """Return the cached alpha scheduler, instantiating it on first call."""
    global _scheduler
    if _scheduler is None:
        args = get_args()
        scheduler_name = getattr(args, 'diffusion_alpha_scheduler', 'LinearAlphaScheduler')
        _scheduler = get_alpha_scheduler(scheduler_name)
    return _scheduler


def _create_bd3lm_attention_mask(seq_len_2l: int, block_size: int, device: torch.device) -> torch.Tensor:
    """Build the BD3LM block attention mask as a dense boolean tensor for SDPA.

    Constructs a [1, 1, 2L, 2L] boolean tensor where True means the query at
    position q can attend to the key at position kv.  The mask is composed of
    three sub-masks:

    - M_BD  (Block Diagonal):       same block, same segment (x_t↔x_t or x_0↔x_0)
    - M_OBC (Offset Block Causal):  x_t query attends to earlier x_0 key blocks
    - M_BC  (Block Causal):         x_0 query attends to current and earlier x_0 blocks

    Memory: O(L^2). For long sequences, prefer flex_attention backend.

    Args:
        seq_len_2l: Total doubled sequence length (2 * L).
        block_size: Number of tokens per diffusion block.
        device: Target device for the mask tensor.

    Returns:
        Boolean attention mask of shape [1, 1, 2L, 2L].
    """
    n = seq_len_2l // 2  # original sequence length L

    # Build index grids: q_idx [2L, 1], kv_idx [1, 2L]
    q_idx = torch.arange(seq_len_2l, device=device).unsqueeze(1)   # [2L, 1]
    kv_idx = torch.arange(seq_len_2l, device=device).unsqueeze(0)  # [1, 2L]

    # Which half does each position belong to?
    x0_flag_q  = q_idx  >= n   # True = x_0 half, False = x_t half
    x0_flag_kv = kv_idx >= n

    # Block index for each position (positions in x_0 half are offset by n).
    block_q  = torch.where(x0_flag_q,  (q_idx  - n) // block_size, q_idx  // block_size)
    block_kv = torch.where(x0_flag_kv, (kv_idx - n) // block_size, kv_idx // block_size)

    # 1. Block Diagonal (M_BD): same block, same segment.
    block_diagonal = (block_q == block_kv) & (x0_flag_q == x0_flag_kv)

    # 2. Offset Block Causal (M_OBC): x_t query attends to strictly earlier x_0 blocks.
    offset_block_causal = (block_q > block_kv) & x0_flag_kv & ~x0_flag_q

    # 3. Block Causal (M_BC): x_0 query attends to current and earlier x_0 blocks.
    block_causal = (block_q >= block_kv) & x0_flag_kv & x0_flag_q

    mask = block_diagonal | offset_block_causal | block_causal  # [2L, 2L]
    return mask.unsqueeze(0).unsqueeze(0)  # [1, 1, 2L, 2L]


# ---------------------------------------------------------------------------
# flex_attention backend (PyTorch 2.5+)
# ---------------------------------------------------------------------------
# flex_attention uses a compiled mask function instead of a dense O(L^2) tensor.
# This is significantly more memory-efficient and faster for long sequences.

_FLEX_AVAILABLE = False
try:
    from torch.nn.attention.flex_attention import (
        create_block_mask,
        flex_attention as _flex_attention,
    )
    _FLEX_AVAILABLE = True
except ImportError:
    pass


def _bd3lm_flex_mask_fn(b, h, q_idx, kv_idx, *, block_size, n):
    """Mask function for flex_attention's create_block_mask.

    This is the pointwise mask function that flex_attention compiles into an
    efficient block-sparse kernel. It must be a pure function of the indices.

    Matches dllm's _create_bd3lm_attention_mask exactly.

    Args:
        b, h: Batch and head indices (unused for mask logic).
        q_idx, kv_idx: Query and key position indices.
        block_size: Diffusion block size.
        n: Original sequence length L (half of the 2L total).

    Returns:
        Boolean mask value for position (q_idx, kv_idx).
    """
    x0_flag_q = q_idx >= n
    x0_flag_kv = kv_idx >= n

    block_q = torch.where(x0_flag_q, (q_idx - n) // block_size, q_idx // block_size)
    block_kv = torch.where(x0_flag_kv, (kv_idx - n) // block_size, kv_idx // block_size)

    block_diagonal = (block_q == block_kv) & (x0_flag_q == x0_flag_kv)
    offset_block_causal = (block_q > block_kv) & x0_flag_kv & ~x0_flag_q
    block_causal = (block_q >= block_kv) & x0_flag_kv & x0_flag_q

    return block_diagonal | offset_block_causal | block_causal


def _create_bd3lm_sft_attention_mask(
    prompt_len: int, response_len: int, block_size: int, device: torch.device,
) -> torch.Tensor:
    """Build the SFT-optimized BD3LM three-segment attention mask.

    Instead of doubling the full sequence [x_t | x_0] (2L), we use a compact
    three-segment layout: [prompt | resp_xt | resp_x0] (P + 2R total).

    This saves prompt_len tokens of redundancy since prompt is never masked.

    Layout:
        positions [0, P)        : prompt  (clean, global context)
        positions [P, P+R)      : resp_xt (noised response)
        positions [P+R, P+2R)   : resp_x0 (clean response)

    Attention rules:
        prompt   → prompt:     full bidirectional (within prompt)
        resp_xt  → prompt:     full (all resp_xt can see all prompt)
        resp_xt  → resp_xt:    block diagonal (same block only)
        resp_xt  → resp_x0:    offset block causal (earlier blocks only)
        resp_x0  → prompt:     full (all resp_x0 can see all prompt)
        resp_x0  → resp_x0:    block causal (current + earlier blocks)
        resp_x0  → resp_xt:    NOT allowed
        prompt   → resp_xt:    NOT allowed
        prompt   → resp_x0:    NOT allowed

    Args:
        prompt_len: Number of prompt tokens (P).
        response_len: Number of response tokens (R).
        block_size: Block size for diffusion blocks.
        device: Target device.

    Returns:
        Boolean attention mask of shape [1, 1, P+2R, P+2R].
    """
    P = prompt_len
    R = response_len
    T = P + 2 * R  # total length

    q_idx = torch.arange(T, device=device).unsqueeze(1)   # [T, 1]
    kv_idx = torch.arange(T, device=device).unsqueeze(0)  # [1, T]

    # Segment flags
    is_prompt_q = q_idx < P
    is_prompt_kv = kv_idx < P
    is_resp_xt_q = (q_idx >= P) & (q_idx < P + R)
    is_resp_xt_kv = (kv_idx >= P) & (kv_idx < P + R)
    is_resp_x0_q = q_idx >= P + R
    is_resp_x0_kv = kv_idx >= P + R

    # Block indices for response tokens (relative to response start)
    resp_block_q = torch.where(
        is_resp_xt_q, (q_idx - P) // block_size,
        torch.where(is_resp_x0_q, (q_idx - P - R) // block_size, torch.zeros_like(q_idx))
    )
    resp_block_kv = torch.where(
        is_resp_xt_kv, (kv_idx - P) // block_size,
        torch.where(is_resp_x0_kv, (kv_idx - P - R) // block_size, torch.zeros_like(kv_idx))
    )

    # 1. Prompt ↔ Prompt: full bidirectional
    prompt_self = is_prompt_q & is_prompt_kv

    # 2. resp_xt → prompt: full attention
    resp_xt_to_prompt = is_resp_xt_q & is_prompt_kv

    # 3. resp_xt ↔ resp_xt: block diagonal (same block)
    resp_xt_bd = is_resp_xt_q & is_resp_xt_kv & (resp_block_q == resp_block_kv)

    # 4. resp_xt → resp_x0: offset block causal (strictly earlier blocks)
    resp_xt_to_x0 = is_resp_xt_q & is_resp_x0_kv & (resp_block_q > resp_block_kv)

    # 5. resp_x0 → prompt: full attention
    resp_x0_to_prompt = is_resp_x0_q & is_prompt_kv

    # 6. resp_x0 ↔ resp_x0: block causal (current + earlier blocks)
    resp_x0_bc = is_resp_x0_q & is_resp_x0_kv & (resp_block_q >= resp_block_kv)

    mask = (prompt_self | resp_xt_to_prompt | resp_xt_bd | resp_xt_to_x0
            | resp_x0_to_prompt | resp_x0_bc)

    return mask.unsqueeze(0).unsqueeze(0)  # [1, 1, T, T]


def _bd3lm_sft_flex_mask_fn(b, h, q_idx, kv_idx, *, block_size, prompt_len, response_len):
    """Mask function for flex_attention SFT-optimized BD3LM.

    Three-segment layout: [prompt(P) | resp_xt(R) | resp_x0(R)]
    """
    P = prompt_len
    R = response_len

    is_prompt_q = q_idx < P
    is_prompt_kv = kv_idx < P
    is_resp_xt_q = (q_idx >= P) & (q_idx < P + R)
    is_resp_xt_kv = (kv_idx >= P) & (kv_idx < P + R)
    is_resp_x0_q = q_idx >= P + R
    is_resp_x0_kv = kv_idx >= P + R

    resp_block_q = torch.where(
        is_resp_xt_q, (q_idx - P) // block_size,
        torch.where(is_resp_x0_q, (q_idx - P - R) // block_size, torch.zeros_like(q_idx))
    )
    resp_block_kv = torch.where(
        is_resp_xt_kv, (kv_idx - P) // block_size,
        torch.where(is_resp_x0_kv, (kv_idx - P - R) // block_size, torch.zeros_like(kv_idx))
    )

    prompt_self = is_prompt_q & is_prompt_kv
    resp_xt_to_prompt = is_resp_xt_q & is_prompt_kv
    resp_xt_bd = is_resp_xt_q & is_resp_xt_kv & (resp_block_q == resp_block_kv)
    resp_xt_to_x0 = is_resp_xt_q & is_resp_x0_kv & (resp_block_q > resp_block_kv)
    resp_x0_to_prompt = is_resp_x0_q & is_prompt_kv
    resp_x0_bc = is_resp_x0_q & is_resp_x0_kv & (resp_block_q >= resp_block_kv)

    return (prompt_self | resp_xt_to_prompt | resp_xt_bd | resp_xt_to_x0
            | resp_x0_to_prompt | resp_x0_bc)


def _create_bd3lm_sft_flex_block_mask(
    prompt_len: int, response_len: int, block_size: int, device: torch.device,
):
    """Create flex_attention BlockMask for SFT-optimized BD3LM."""
    from functools import partial as _partial
    T = prompt_len + 2 * response_len

    mask_fn = _partial(
        _bd3lm_sft_flex_mask_fn,
        block_size=block_size, prompt_len=prompt_len, response_len=response_len,
    )
    return create_block_mask(mask_fn, B=None, H=None, Q_LEN=T, KV_LEN=T, device=device)


def _create_bd3lm_flex_block_mask(seq_len_2l: int, block_size: int, device: torch.device):
    """Create a flex_attention BlockMask for BD3LM.

    Uses torch.nn.attention.flex_attention.create_block_mask to compile
    the mask function into a block-sparse representation. This avoids
    materializing the full O(L^2) dense mask.

    Args:
        seq_len_2l: Total doubled sequence length (2 * L).
        block_size: Diffusion block size.
        device: Target device.

    Returns:
        BlockMask object for use with flex_attention.
    """
    from functools import partial as _partial
    n = seq_len_2l // 2

    mask_fn = _partial(_bd3lm_flex_mask_fn, block_size=block_size, n=n)

    block_mask = create_block_mask(
        mask_fn,
        B=None,
        H=None,
        Q_LEN=seq_len_2l,
        KV_LEN=seq_len_2l,
        device=device,
    )
    return block_mask


def get_batch(data_iterator, vp_stage: Optional[int] = None):
    """Generate a batch.

    Returns tokens, labels, loss_mask, attention_mask, position_ids, packed_seq_params.
    Mirrors the structure of pretrain_diffusion.py's get_batch().
    """
    args = get_args()
    config = core_transformer_config_from_args(args)

    if not is_first_or_last_pipeline_stage(vp_stage):
        return None, None, None, None, None, None

    # Get batches based on the TP rank.
    batch = get_batch_on_this_tp_rank(data_iterator)

    batch.pop('cu_seqlens', None)
    batch.pop('cu_seqlens_padded', None)
    batch.pop('max_seqlen', None)
    local_cp_size = batch.pop('local_cp_size', None)

    # Slice batch along sequence dimension for context parallelism.
    batch = get_batch_on_this_cp_rank(batch)
    packed_seq_params = None

    return (*batch.values(), packed_seq_params)


def loss_func(loss_mask: torch.Tensor, output_tensor: torch.Tensor, model=None):
    """BD3LM loss function.

    Args:
        loss_mask (torch.Tensor): Diffusion-weighted loss mask [b, 2s].
            Non-zero only for the first s positions (x_t predictions).
            Encodes masking pattern, scheduler weights, and normalization factor.
        output_tensor (torch.Tensor): Per-token CE losses from the model [b, 2s].
        model: The model (unused here, kept for API consistency).

    Returns:
        Tuple of (loss scalar, num_tokens int, report dict).
    """
    losses = output_tensor.view(-1).float()
    loss_mask = loss_mask.view(-1).float()
    loss = torch.sum(losses * loss_mask)

    # num_tokens counts non-zero positions in the diffusion loss mask.
    num_tokens = (loss_mask > 0).sum().clone().detach().to(torch.int)
    report = {'bd3lm loss': torch.cat([loss.clone().detach().view(1), num_tokens.view(1)])}

    # Check individual rank losses are not NaN/Inf prior to DP all-reduce.
    rerun_state_machine = get_rerun_state_machine()
    args = get_args()
    if args.check_for_nan_in_loss_and_grad:
        rerun_state_machine.validate_result(
            result=loss,
            rejection_func=torch.isnan,
            message="found NaN in local forward loss calculation",
            tolerance=0.0,
            fatal=True,
        )
        rerun_state_machine.validate_result(
            result=loss,
            rejection_func=torch.isinf,
            message="found Inf in local forward loss calculation",
            tolerance=0.0,
            fatal=True,
        )

    return loss, num_tokens, report


def bd3lm_forward_step(data_iterator, model):
    """Forward step for block diffusion language modeling (BD3LM).

    Implements the BD3LM training objective from:
        Block Diffusion: Interpolating Between Autoregressive and Diffusion Language Models
        https://arxiv.org/abs/2503.09573

    The model sees a doubled sequence [x_t | x_0] of length 2L with a specialized
    block attention mask. Loss is computed only over the first L positions (x_t).

    The loss mask encodes: loss_weights * masked_mask / norm_factor for positions 0..L-1,
    and zero for positions L..2L-1, so Megatron's standard sum(CE * loss_mask) gives the
    correct scalar.

    Args:
        data_iterator: Input data iterator.
        model: The DiffusionLanguageModel.

    Returns:
        Tuple of (output_tensor, loss_func_partial).
    """
    args = get_args()
    timers = get_timers()

    # Get the batch.
    timers('batch-generator', log_level=2).start()
    global stimer
    with stimer(bdata=True):
        vp_stage = get_attr_wrapped_model(model, "vp_stage")
        tokens, labels, loss_mask, attention_mask, position_ids, packed_seq_params = get_batch(
            data_iterator, vp_stage
        )
    timers('batch-generator').stop()

    with stimer:
        is_pp_first = parallel_state.is_pipeline_first_stage()
        is_pp_last = parallel_state.is_pipeline_last_stage()

        if tokens is None and not is_pp_first and not is_pp_last:
            # Middle PP stage: no data, just pass through.
            output_tensor = model(None, None, None)
            return output_tensor, partial(loss_func, loss_mask, model=model)

        block_size = getattr(args, 'diffusion_block_size', 32)

        # --- Helper: compute diffusion_loss_mask (first L positions only) ---
        def _compute_bd3lm_loss_mask(loss_mask_local, b, l, device):
            """Compute the BD3LM diffusion loss mask for the doubled [2L] sequence.

            Uses a CPU RNG seeded by (iteration, dp_rank, cp_rank) so all TP ranks
            and PP stages produce identical masks for the same micro-batch.

            Returns:
                noised_input_ids: [b, L] — x_t with random tokens replaced by [MASK]
                bd3lm_loss_mask:  [b, 2L] — non-zero only for first L positions
            """
            scheduler = _get_scheduler()
            epsilon = getattr(args, 'diffusion_time_epsilon', 1e-3)

            dp_rank = parallel_state.get_data_parallel_rank()
            cp_rank = parallel_state.get_context_parallel_rank()
            iteration = getattr(args, 'curr_iteration', 0)
            cpu_rng = torch.Generator(device='cpu')
            cpu_rng.manual_seed(iteration * 100003 + dp_rank * 997 + cp_rank)

            t = epsilon + (1.0 - epsilon) * torch.rand(b, generator=cpu_rng)
            t_device = t.to(device=device, dtype=torch.float32)

            alpha_t = scheduler(t_device)
            p_mask = (1.0 - alpha_t).unsqueeze(1).expand(b, l)

            maskable_mask = (loss_mask_local > 0)
            rand_mask = torch.rand(b, l, generator=cpu_rng).to(device=device)
            masked_mask = (rand_mask < p_mask) & maskable_mask

            loss_weight_type = getattr(args, 'diffusion_loss_weight_type', 'scheduler')
            if loss_weight_type == 'scheduler':
                loss_weights = scheduler.weight(t_device).unsqueeze(1).repeat(1, l)
            else:
                loss_weights = torch.ones(b, l, device=device)

            # Weighted mask for first L positions only.
            diff_loss_mask_first_half = loss_weights * masked_mask.float()

            loss_norm_type = getattr(args, 'diffusion_loss_norm_type', 'token')
            if loss_norm_type == 'token':
                diff_loss_mask_first_half = diff_loss_mask_first_half / maskable_mask.sum().clamp(min=1)
            elif loss_norm_type == 'sequence':
                diff_loss_mask_first_half = diff_loss_mask_first_half / (
                    maskable_mask.sum(-1, keepdim=True).clamp(min=1) * b
                )
            elif loss_norm_type == 'batch':
                diff_loss_mask_first_half = diff_loss_mask_first_half / b
            else:
                raise ValueError(f"Invalid diffusion_loss_norm_type: {loss_norm_type}")

            # Second half (x_0 positions) has zero loss weight.
            zero_second_half = torch.zeros(b, l, dtype=diff_loss_mask_first_half.dtype, device=device)
            bd3lm_loss_mask = torch.cat([diff_loss_mask_first_half, zero_second_half], dim=1)  # [b, 2L]

            return masked_mask, bd3lm_loss_mask

        if is_pp_first and tokens is not None:
            # === First PP stage: apply diffusion masking and build input ===
            b, l = tokens.shape
            device = tokens.device
            tp_rank = parallel_state.get_tensor_model_parallel_rank()
            tp_group = parallel_state.get_tensor_model_parallel_group()
            tp_src = parallel_state.get_tensor_model_parallel_src_rank()

            # Detect SFT mode: check if loss_mask has leading zeros (prompt tokens).
            # In SFT, loss_mask=0 for prompt, 1 for response. We use the compact
            # three-segment layout [prompt | resp_xt | resp_x0] to save memory.
            use_sft_compact = getattr(args, 'sft', False)

            if tp_rank == 0:
                masked_mask, bd3lm_loss_mask = _compute_bd3lm_loss_mask(loss_mask, b, l, device)
                mask_token_id = getattr(args, 'diffusion_mask_token_id', 128255)
                noised_input_ids = torch.where(
                    masked_mask, torch.tensor(mask_token_id, device=device), tokens
                )

            if use_sft_compact:
                # ---- SFT compact layout: [prompt | resp_xt | resp_x0] ----
                # Detect prompt length per sample (first contiguous loss_mask==0 region).
                # For simplicity, use a uniform prompt_len = min across batch.
                if tp_rank == 0:
                    # Find prompt length: number of leading zeros in loss_mask per sample.
                    # Use the minimum across batch for uniform layout.
                    prompt_lens = []
                    for i in range(b):
                        mask_row = loss_mask[i]
                        # Find first position where loss_mask > 0
                        nonzero = (mask_row > 0).nonzero(as_tuple=True)[0]
                        plen = nonzero[0].item() if len(nonzero) > 0 else l
                        prompt_lens.append(plen)
                    prompt_len = min(prompt_lens)
                    response_len = l - prompt_len

                    # Build compact inputs
                    prompt_tokens = tokens[:, :prompt_len]                # [b, P]
                    resp_xt = noised_input_ids[:, prompt_len:]            # [b, R]
                    resp_x0 = tokens[:, prompt_len:]                      # [b, R]
                    # [prompt | resp_xt | resp_x0] shape [b, P+2R]
                    compact_input_ids = torch.cat([prompt_tokens, resp_xt, resp_x0], dim=1)

                    # Loss mask: only resp_xt positions (middle segment) have non-zero weights.
                    # Extract resp_xt loss weights from bd3lm_loss_mask's first half.
                    resp_loss_weights = bd3lm_loss_mask[:, prompt_len:l]   # [b, R] from first half
                    zero_prompt = torch.zeros(b, prompt_len, dtype=resp_loss_weights.dtype, device=device)
                    zero_x0 = torch.zeros(b, response_len, dtype=resp_loss_weights.dtype, device=device)
                    compact_loss_mask = torch.cat([zero_prompt, resp_loss_weights, zero_x0], dim=1)  # [b, P+2R]

                    # Labels: prompt=0 (ignored), resp_xt=clean tokens (targets), resp_x0=0 (ignored)
                    zero_p_labels = torch.zeros(b, prompt_len, dtype=tokens.dtype, device=device)
                    resp_labels = tokens[:, prompt_len:]                   # [b, R]
                    zero_x0_labels = torch.zeros(b, response_len, dtype=tokens.dtype, device=device)
                    compact_labels = torch.cat([zero_p_labels, resp_labels, zero_x0_labels], dim=1)

                    # Metadata tensors for broadcast
                    meta = torch.tensor([prompt_len, response_len], dtype=torch.long, device=device)
                else:
                    meta = torch.empty(2, dtype=torch.long, device=device)

                # Broadcast metadata, then build on non-TP-rank-0
                torch.distributed.broadcast(meta, tp_src, group=tp_group)
                prompt_len = meta[0].item()
                response_len = meta[1].item()
                total_len = prompt_len + 2 * response_len

                if tp_rank != 0:
                    compact_input_ids = torch.empty(b, total_len, dtype=tokens.dtype, device=device)
                    compact_loss_mask = torch.empty(b, total_len, dtype=torch.float32, device=device)
                    compact_labels = torch.empty(b, total_len, dtype=tokens.dtype, device=device)

                torch.distributed.broadcast(compact_input_ids, tp_src, group=tp_group)
                torch.distributed.broadcast(compact_loss_mask, tp_src, group=tp_group)
                torch.distributed.broadcast(compact_labels, tp_src, group=tp_group)

                # Position IDs: [0..P-1, P..P+R-1, P..P+R-1] — response positions shared
                prompt_pos = torch.arange(prompt_len, device=device)
                resp_pos = torch.arange(prompt_len, prompt_len + response_len, device=device)
                compact_pos = torch.cat([prompt_pos, resp_pos, resp_pos]).unsqueeze(0).expand(b, -1)

                # Block attention mask (three-segment)
                attn_backend = getattr(args, 'diffusion_attn_backend', 'dense')
                if attn_backend == 'flex' and _FLEX_AVAILABLE:
                    block_attn_mask = _create_bd3lm_sft_flex_block_mask(
                        prompt_len, response_len, block_size, device)
                else:
                    block_attn_mask = _create_bd3lm_sft_attention_mask(
                        prompt_len, response_len, block_size, device)

                output_tensor = model(
                    compact_input_ids, compact_pos, block_attn_mask,
                    labels=compact_labels, loss_mask=compact_loss_mask,
                    packed_seq_params=packed_seq_params,
                )
                bd3lm_loss_mask = compact_loss_mask

            else:
                # ---- Standard layout: [x_t | x_0] (2L) ----
                if tp_rank != 0:
                    noised_input_ids = torch.empty_like(tokens)
                    bd3lm_loss_mask = torch.empty(b, 2 * l, dtype=torch.float32, device=device)

                torch.distributed.broadcast(noised_input_ids, tp_src, group=tp_group)
                torch.distributed.broadcast(bd3lm_loss_mask, tp_src, group=tp_group)

                concat_input_ids = torch.cat([noised_input_ids, tokens], dim=1)  # [b, 2L]

                base_pos = torch.arange(l, device=device).unsqueeze(0).expand(b, l)
                concat_position_ids = torch.cat([base_pos, base_pos], dim=1)  # [b, 2L]

                attn_backend = getattr(args, 'diffusion_attn_backend', 'dense')
                if attn_backend == 'flex' and _FLEX_AVAILABLE:
                    block_attn_mask = _create_bd3lm_flex_block_mask(2 * l, block_size, device)
                else:
                    block_attn_mask = _create_bd3lm_attention_mask(2 * l, block_size, device)

                zero_labels = torch.zeros(b, l, dtype=tokens.dtype, device=device)
                concat_labels = torch.cat([tokens, zero_labels], dim=1)

                output_tensor = model(
                    concat_input_ids, concat_position_ids, block_attn_mask,
                    labels=concat_labels, loss_mask=bd3lm_loss_mask,
                    packed_seq_params=packed_seq_params,
                )

        elif is_pp_last:
            # === Last PP stage: compute bd3lm_loss_mask for loss function ===
            tp_rank = parallel_state.get_tensor_model_parallel_rank()
            tp_group = parallel_state.get_tensor_model_parallel_group()
            tp_src = parallel_state.get_tensor_model_parallel_src_rank()

            if tp_rank == 0 and loss_mask is not None:
                b, l = loss_mask.shape
                device = loss_mask.device
                _, bd3lm_loss_mask = _compute_bd3lm_loss_mask(loss_mask, b, l, device)
            else:
                if labels is not None:
                    b, l = labels.shape
                    device = labels.device
                else:
                    b = args.micro_batch_size
                    l = args.seq_length
                    device = torch.cuda.current_device()
                bd3lm_loss_mask = torch.empty(b, 2 * l, dtype=torch.float32, device=device)

            torch.distributed.broadcast(bd3lm_loss_mask, tp_src, group=tp_group)

            # Labels for 2L sequence: pipeline receives hidden states, tokens may be None.
            if labels is not None:
                b_l, l_l = labels.shape
                device_l = labels.device
                zero_labels = torch.zeros(b_l, l_l, dtype=labels.dtype, device=device_l)
                concat_labels = torch.cat([labels, zero_labels], dim=1)  # [b, 2L]
            else:
                concat_labels = labels

            output_tensor = model(
                tokens, position_ids, attention_mask,
                labels=concat_labels, loss_mask=bd3lm_loss_mask,
                packed_seq_params=packed_seq_params,
            )

        else:
            # PP=1 case or unexpected: standard handling.
            output_tensor = model(tokens, position_ids, attention_mask)
            bd3lm_loss_mask = loss_mask

    return output_tensor, partial(loss_func, bd3lm_loss_mask, model=model)


def is_dataset_built_on_rank(vp_stage=None):
    return (
        is_first_or_last_pipeline_stage(vp_stage)
        and parallel_state.get_tensor_model_parallel_rank() == 0
    )


def core_gpt_dataset_config_from_args(args):
    tokenizer = get_tokenizer()

    blend, blend_per_split = get_blend_and_blend_per_split(args)

    return GPTDatasetConfig(
        random_seed=args.seed,
        sequence_length=args.seq_length,
        blend=blend,
        blend_per_split=blend_per_split,
        split=args.split,
        num_dataset_builder_threads=args.num_dataset_builder_threads,
        path_to_cache=args.data_cache_path,
        mmap_bin_files=args.mmap_bin_files,
        tokenizer=tokenizer,
        reset_position_ids=args.reset_position_ids,
        reset_attention_mask=args.reset_attention_mask,
        eod_mask_loss=args.eod_mask_loss,
        create_attention_mask=args.create_attention_mask_in_dataloader,
        context_parallel_size=args.context_parallel_size,
        data_parallel_size=args.data_parallel_size,
    )


def train_valid_test_datasets_provider(train_val_test_num_samples):
    """Build the train, validation, and test datasets."""
    args = get_args()

    print_rank_0('> building train, validation, and test datasets for BD3LM ...')

    if args.mock_data:
        dataset_type = MockGPTDataset
    else:
        dataset_type = GPTDataset

    config = core_gpt_dataset_config_from_args(args)

    train_ds, valid_ds, test_ds = BlendedMegatronDatasetBuilder(
        dataset_type,
        train_val_test_num_samples,
        is_dataset_built_on_rank,
        config,
    ).build()

    print_rank_0('> finished creating BD3LM datasets ...')

    return train_ds, valid_ds, test_ds


if __name__ == "__main__":
    # Timestamp right after entering __main__ block (after all imports/library setup).
    _MAIN_ENTRY_TIME = time.time()

    # Register startup timestamps for timing report in pretrain().
    set_startup_timestamps(program_start=_PROGRAM_START_TIME, main_entry=_MAIN_ENTRY_TIME)

    train_valid_test_datasets_provider.is_distributed = True

    pretrain(
        train_valid_test_datasets_provider,
        partial(model_provider, bd3lm_builder),
        ModelType.encoder_or_decoder,
        bd3lm_forward_step,
        args_defaults={'tokenizer_type': 'NullTokenizer'},
    )
