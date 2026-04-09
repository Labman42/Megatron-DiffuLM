# Copyright (c) 2025, NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Pretrain EditFlow Language Model.

EditFlow is a continuous-time edit process that transforms a source sequence x0
into a target sequence x1 via substitution, deletion, and insertion operations.

The loss has two components:
    1. Survival term:  E[w(t) * sum_i(sub_rate_i + del_rate_i + ins_rate_i) / |x1|]
    2. Positive edit terms: E[w(t) * sum_e(-log rate(e) - log Q(token|e)) / |x1|]

where w(t) = κ'(t) / (1 - κ(t) + ε) is the loss weight from the kappa scheduler.

The loss computation exactly matches dllm's EditFlowTrainer.compute_loss().

Note on pipeline parallelism:
    EditFlow alignment and edit extraction require Python list operations that
    run only on TP rank 0 of the first PP stage.  For PP > 1 the last-stage
    loss computation requires side-channel communication of edits/weights; this
    is marked as a known limitation and returns a zero placeholder for the last
    stage in PP > 1 configurations.  PP = 1 (the common case) is fully supported.

Usage (PP=1, mock data):
    torchrun --nproc_per_node=8 pretrain_editflow.py \\
        --num-layers 12 --hidden-size 768 --num-attention-heads 12 \\
        --seq-length 256 --max-position-embeddings 256 \\
        --micro-batch-size 4 --global-batch-size 32 \\
        --train-iters 100000 --lr 1e-4 \\
        --mock-data \\
        --editflow-kappa-scheduler linear \\
        --editflow-mask-token-id 128255 \\
        --editflow-x0-length 128
"""

import time

_PROGRAM_START_TIME = time.time()

import os
import warnings

rank = int(os.environ.get('RANK', 0))
if rank != 0:
    warnings.filterwarnings("ignore", category=UserWarning)
    warnings.filterwarnings("ignore", category=FutureWarning)

from functools import partial
from typing import List, Optional

import torch
import torch.nn.functional as F

from diffusion_builders import editflow_builder
from megatron.core import parallel_state
from megatron.core.datasets.blended_megatron_dataset_builder import BlendedMegatronDatasetBuilder
from megatron.core.datasets.gpt_dataset import GPTDataset, GPTDatasetConfig, MockGPTDataset
from megatron.core.enums import ModelType
from megatron.core.models.diffusion.editflow_utils import (
    BLANK,
    Edit,
    align_with_blanks,
    build_remaining_edits,
    get_kappa_scheduler,
    kappa_mix,
    pad_1d,
    strip_blanks,
)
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

# Module-level kappa scheduler cache (instantiated once per process).
_kappa_scheduler = None


def _get_kappa_scheduler():
    """Return the cached kappa scheduler, instantiating it on first call."""
    global _kappa_scheduler
    if _kappa_scheduler is None:
        args = get_args()
        scheduler_name = getattr(args, 'editflow_kappa_scheduler', 'linear')
        _kappa_scheduler = get_kappa_scheduler(scheduler_name)
    return _kappa_scheduler


# ---------------------------------------------------------------------------
# Batch loading
# ---------------------------------------------------------------------------

def get_batch(data_iterator, vp_stage: Optional[int] = None):
    """Generate a batch, mirroring pretrain_diffusion.py's get_batch()."""
    if not is_first_or_last_pipeline_stage(vp_stage):
        return None, None, None, None, None, None

    batch = get_batch_on_this_tp_rank(data_iterator)

    batch.pop('cu_seqlens', None)
    batch.pop('cu_seqlens_padded', None)
    batch.pop('max_seqlen', None)
    batch.pop('local_cp_size', None)

    batch = get_batch_on_this_cp_rank(batch)

    return (*batch.values(), None)  # packed_seq_params=None


# ---------------------------------------------------------------------------
# EditFlow loss (matches EditFlowTrainer.compute_loss() exactly)
# ---------------------------------------------------------------------------

def _safe_log(x: torch.Tensor) -> torch.Tensor:
    """Numerically-safe log: clamps input away from zero."""
    return torch.log(x.clamp_min(1e-12))


def _editflow_loss_from_edits(
    model_out: dict,
    edits_list: List[List[Edit]],
    x1_ids: List[List[int]],
    x_mask: torch.Tensor,
    x_tok: torch.Tensor,
    w: torch.Tensor,
    normalize_per_position: bool,
) -> torch.Tensor:
    """Compute the scalar EditFlow loss given pre-computed edit lists.

    Exactly mirrors EditFlowTrainer.compute_loss() lines 308-406.

    Args:
        model_out:              Dict from EditFlowLanguageModel.forward():
                                sub_logits [B,L,V], ins_logits [B,L,V],
                                sub_rate_hat [B,L], del_rate_hat [B,L],
                                ins_rate_hat [B,L].
        edits_list:             Remaining edits per example.
        x1_ids:                 Target sequences (used for denominator |x1|).
        x_mask:                 [B, Lmax] int64 mask (1=real, 0=pad).
        x_tok:                  [B, Lmax] int64 z_t token ids.
        w:                      [B] loss weights w(t), already clamped.
        normalize_per_position: Divide loss by |x1| per example when True.

    Returns:
        Scalar loss tensor.
    """
    sub_rate_hat = model_out["sub_rate_hat"]   # [B, L]
    del_rate_hat = model_out["del_rate_hat"]   # [B, L]
    ins_rate_hat = model_out["ins_rate_hat"]   # [B, L]
    logQ_sub = F.log_softmax(model_out["sub_logits"], dim=-1)  # [B, L, V]
    logQ_ins = F.log_softmax(model_out["ins_logits"], dim=-1)  # [B, L, V]

    # Anchor: zero-cost graph touch on all heads.
    # Ensures every parameter participates in the backward pass even when some
    # edit types do not appear in a given batch (important for ZeRO-2/3, DDP).
    anchor = (
        sub_rate_hat.sum() * 0.0
        + del_rate_hat.sum() * 0.0
        + ins_rate_hat.sum() * 0.0
        + logQ_sub.sum() * 0.0
        + logQ_ins.sum() * 0.0
    )

    B = sub_rate_hat.shape[0]
    device = x_tok.device
    mask_f = x_mask.float()  # [B, L]

    # Per-example normalisation denominator: |x1| or 1.
    L1 = torch.tensor(
        [len(x1) for x1 in x1_ids], device=device, dtype=torch.float32
    ).clamp_min(1.0)
    denom = L1 if normalize_per_position else torch.ones_like(L1)

    # --- 1) Survival term ---
    # Integrate total rate over all valid positions.
    Lambda_hat = (
        (sub_rate_hat + del_rate_hat + ins_rate_hat) * mask_f
    ).sum(dim=1)  # [B]
    loss_surv = ((w * Lambda_hat) / denom).mean()

    # --- 2) Positive edit terms (vectorised over edits within each example) ---
    pos_sub_list, tok_sub_list = [], []
    pos_ins_list, tok_ins_list = [], []
    pos_del_list = []

    for b, edits in enumerate(edits_list):
        cur_len = int(x_mask[b].sum().item())
        ps, ts, pi, ti, pd = [], [], [], [], []
        for e in edits:
            if not (0 <= e.pos < cur_len):
                raise AssertionError(
                    f"edit pos {e.pos} out of range {cur_len} for batch index {b}"
                )
            if e.kind == "SUB":
                ps.append(e.pos)
                ts.append(e.token)
            elif e.kind == "INS":
                pi.append(e.pos)
                ti.append(e.token)
            else:  # "DEL"
                pd.append(e.pos)

        pos_sub_list.append(
            torch.tensor(ps, device=device, dtype=torch.long) if ps else None
        )
        tok_sub_list.append(
            torch.tensor(ts, device=device, dtype=torch.long) if ts else None
        )
        pos_ins_list.append(
            torch.tensor(pi, device=device, dtype=torch.long) if pi else None
        )
        tok_ins_list.append(
            torch.tensor(ti, device=device, dtype=torch.long) if ti else None
        )
        pos_del_list.append(
            torch.tensor(pd, device=device, dtype=torch.long) if pd else None
        )

    loss_pos_terms = []
    for b in range(B):
        lp = x_tok.new_zeros(())
        if pos_sub_list[b] is not None:
            lp = lp - (
                logQ_sub[b, pos_sub_list[b], tok_sub_list[b]]
                + _safe_log(sub_rate_hat[b, pos_sub_list[b]])
            ).sum()
        if pos_ins_list[b] is not None:
            lp = lp - (
                logQ_ins[b, pos_ins_list[b], tok_ins_list[b]]
                + _safe_log(ins_rate_hat[b, pos_ins_list[b]])
            ).sum()
        if pos_del_list[b] is not None:
            lp = lp - _safe_log(del_rate_hat[b, pos_del_list[b]]).sum()
        loss_pos_terms.append(lp)

    loss_pos_per = torch.stack(loss_pos_terms)  # [B]
    loss_pos = ((w * loss_pos_per) / denom).mean()

    return loss_surv + loss_pos + anchor


# ---------------------------------------------------------------------------
# Loss function called by Megatron's training loop
# ---------------------------------------------------------------------------

def _editflow_scalar_loss_func(loss_scalar: torch.Tensor, num_tokens: int, output_tensor, **kw):
    """Adapter: returns pre-computed scalar loss in Megatron's (loss, n, report) format."""
    report = {
        'editflow loss': torch.stack([
            loss_scalar.clone().detach(),
            torch.tensor(num_tokens, dtype=loss_scalar.dtype, device=loss_scalar.device),
        ])
    }
    return loss_scalar, num_tokens, report


def _zero_loss_func(output_tensor, **kw):
    """Placeholder for PP > 1 last stage where edits are not yet available."""
    if isinstance(output_tensor, torch.Tensor):
        placeholder = output_tensor.sum() * 0.0
    else:
        placeholder = torch.tensor(0.0, requires_grad=True)
    return placeholder, 0, {'editflow loss': torch.zeros(2)}


# ---------------------------------------------------------------------------
# Forward step
# ---------------------------------------------------------------------------

def editflow_forward_step(data_iterator, model):
    """Forward step for EditFlow language model training.

    Steps (PP=1 path):
        1. Load batch (x1_ids from dataset tokens; x0 = BOS + masks).
        2. Sample t ~ U[ε, 1) per example.
        3. Align x0 and x1 via Needleman-Wunsch.
        4. Create z_t via κ(t)-Bernoulli mixing.
        5. Strip blanks to get the model input x_t.
        6. Forward pass through EditFlowLanguageModel (returns dict).
        7. Compute EditFlow loss (survival + positive edit terms).
        8. Return (loss, loss_func).

    Args:
        data_iterator: Megatron data iterator.
        model: EditFlowLanguageModel instance.

    Returns:
        Tuple of (output_tensor, loss_func).
    """
    args = get_args()
    timers = get_timers()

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

        # Middle pipeline stage: no data, pass through hidden states.
        if tokens is None and not is_pp_first and not is_pp_last:
            output_tensor = model(None, None, None)
            return output_tensor, _zero_loss_func

        device = tokens.device if tokens is not None else torch.cuda.current_device()
        B = tokens.shape[0] if tokens is not None else args.micro_batch_size

        # --- EditFlow hyperparameters from args ---
        time_epsilon = getattr(args, 'editflow_time_epsilon', 1e-3)
        max_w = getattr(args, 'editflow_max_w', 20.0)
        normalize_per_position = getattr(args, 'editflow_normalize_per_position', True)
        mask_token_id = getattr(args, 'editflow_mask_token_id', 128255)
        x0_length = getattr(args, 'editflow_x0_length', 128)
        bos_id = getattr(args, 'editflow_bos_token_id', 1)
        pad_id = getattr(args, 'editflow_pad_token_id', 0)
        scheduler = _get_kappa_scheduler()

        if is_pp_first and tokens is not None:
            tp_rank = parallel_state.get_tensor_model_parallel_rank()
            tp_group = parallel_state.get_tensor_model_parallel_group()
            tp_src = parallel_state.get_tensor_model_parallel_src_rank()

            # TP rank 0: perform alignment and κ-mixing; broadcast results.
            if tp_rank == 0:
                # Build x1_ids: strip padding via loss_mask.
                x1_ids: List[List[int]] = []
                for b in range(B):
                    if loss_mask is not None:
                        valid = (loss_mask[b] > 0).nonzero(as_tuple=True)[0]
                        end = int(valid[-1].item()) + 1 if valid.numel() > 0 else tokens.shape[1]
                    else:
                        end = tokens.shape[1]
                    seq = tokens[b, :end].tolist()
                    if not seq or seq[0] != bos_id:
                        seq = [bos_id] + seq
                    x1_ids.append(seq)

                # Build x0_ids: BOS + mask tokens of fixed length x0_length.
                x0_ids: List[List[int]] = [
                    [bos_id] + [mask_token_id] * x0_length for _ in range(B)
                ]

                # Sample t ~ U[epsilon, 1) per example.
                t_cpu = (1.0 - time_epsilon) * torch.rand(B, 1)
                k_cpu = scheduler.kappa(t_cpu)            # [B, 1]
                w_cpu = scheduler.weight(t_cpu).squeeze(1)  # [B]
                if max_w > 0:
                    w_cpu = w_cpu.clamp(max=max_w)

                # Align x0 and x1 and create z_t via κ-mixing.
                aligns = [align_with_blanks(x0, x1) for x0, x1 in zip(x0_ids, x1_ids)]
                z0_list = [a["z0"] for a in aligns]
                z1_list = [a["z1"] for a in aligns]

                zt_list: List[List[int]] = [
                    kappa_mix(z0, z1, float(kb))
                    for z0, z1, kb in zip(z0_list, z1_list, k_cpu.squeeze(1).tolist())
                ]

                # Strip blanks to get model input x_t.
                xt_list = [strip_blanks(zt) for zt in zt_list]

                # Compute remaining edits (what still needs to happen to reach z1).
                edits_list: List[List[Edit]] = [
                    build_remaining_edits(zt, z1)
                    for zt, z1 in zip(zt_list, z1_list)
                ]

                # Pad x_t sequences into a dense batch tensor.
                x_tok, x_mask = pad_1d(xt_list, pad_val=pad_id)   # [B, Lmax]
                x_tok = x_tok.to(device)
                x_mask = x_mask.to(device)
                w = w_cpu.to(device=device, dtype=torch.float32)
                Lmax = x_tok.shape[1]

                # Broadcast Lmax so other TP ranks can allocate correctly.
                Lmax_t = torch.tensor([Lmax], dtype=torch.long, device=device)
                torch.distributed.broadcast(Lmax_t, tp_src, group=tp_group)

            else:
                # Other TP ranks: receive Lmax, then receive x_tok / x_mask / w.
                Lmax_t = torch.zeros(1, dtype=torch.long, device=device)
                torch.distributed.broadcast(Lmax_t, tp_src, group=tp_group)
                Lmax = int(Lmax_t.item())

                x_tok = torch.zeros(B, Lmax, dtype=torch.long, device=device)
                x_mask = torch.zeros(B, Lmax, dtype=torch.long, device=device)
                w = torch.zeros(B, dtype=torch.float32, device=device)
                edits_list = None
                x1_ids = None

            # Broadcast x_tok, x_mask, w to all TP ranks.
            torch.distributed.broadcast(x_tok, tp_src, group=tp_group)
            torch.distributed.broadcast(x_mask, tp_src, group=tp_group)
            torch.distributed.broadcast(w, tp_src, group=tp_group)

            # Position IDs for z_t: simple 0..Lmax-1 range.
            position_ids_xt = (
                torch.arange(x_tok.shape[1], device=device)
                .unsqueeze(0)
                .expand(B, -1)
                .contiguous()
            )

            # Forward pass: returns dict (no labels passed).
            output_tensor = model(
                x_tok,
                position_ids_xt,
                attention_mask=None,      # bidirectional: no causal mask
                labels=None,
                packed_seq_params=packed_seq_params,
            )

            # PP=1: both first and last stage — compute loss here.
            if is_pp_last and isinstance(output_tensor, dict):
                if tp_rank == 0:
                    loss = _editflow_loss_from_edits(
                        model_out=output_tensor,
                        edits_list=edits_list,
                        x1_ids=x1_ids,
                        x_mask=x_mask,
                        x_tok=x_tok,
                        w=w,
                        normalize_per_position=normalize_per_position,
                    )
                else:
                    # Non-rank-0 TP: compute loss from model outputs (same tensors
                    # after TP all-reduce) but use empty edits/x1_ids.
                    loss = _editflow_loss_from_edits(
                        model_out=output_tensor,
                        edits_list=[[] for _ in range(B)],
                        x1_ids=[[bos_id] for _ in range(B)],
                        x_mask=x_mask,
                        x_tok=x_tok,
                        w=w,
                        normalize_per_position=normalize_per_position,
                    )

                # NaN/Inf check.
                rerun_state_machine = get_rerun_state_machine()
                if args.check_for_nan_in_loss_and_grad:
                    rerun_state_machine.validate_result(
                        result=loss,
                        rejection_func=torch.isnan,
                        message="found NaN in EditFlow forward loss",
                        tolerance=0.0,
                        fatal=True,
                    )
                    rerun_state_machine.validate_result(
                        result=loss,
                        rejection_func=torch.isinf,
                        message="found Inf in EditFlow forward loss",
                        tolerance=0.0,
                        fatal=True,
                    )

                num_tokens = int(x_mask.sum().item())
                return loss, partial(_editflow_scalar_loss_func, loss, num_tokens)

            # PP > 1 first stage: pass hidden states to next stage.
            # Edits/w are not yet transmitted to the last stage (known limitation).
            return output_tensor, _zero_loss_func

        elif is_pp_last:
            # PP > 1 last stage: receives hidden states from pipeline.
            # Edits and w are not available here without a side-channel.
            # Returns a placeholder zero loss; full PP>1 support is future work.
            output_tensor = model(
                tokens,
                position_ids,
                attention_mask,
                labels=None,
                packed_seq_params=packed_seq_params,
            )
            return output_tensor, _zero_loss_func

        else:
            # Fallback.
            output_tensor = model(tokens, position_ids, attention_mask)
            return output_tensor, _zero_loss_func


# ---------------------------------------------------------------------------
# Dataset provider
# ---------------------------------------------------------------------------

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
    print_rank_0('> building train, validation, and test datasets for EditFlow LM ...')

    dataset_type = MockGPTDataset if args.mock_data else GPTDataset
    config = core_gpt_dataset_config_from_args(args)

    train_ds, valid_ds, test_ds = BlendedMegatronDatasetBuilder(
        dataset_type,
        train_val_test_num_samples,
        is_dataset_built_on_rank,
        config,
    ).build()

    print_rank_0('> finished creating EditFlow LM datasets ...')
    return train_ds, valid_ds, test_ds


# ---------------------------------------------------------------------------
# Argument additions
# ---------------------------------------------------------------------------

def add_editflow_args(parser):
    """Add EditFlow-specific command-line arguments."""
    group = parser.add_argument_group(title='editflow')
    group.add_argument(
        '--editflow-kappa-scheduler',
        type=str,
        default='linear',
        choices=['linear', 'cubic', 'cosine',
                 'LinearKappaScheduler', 'CubicKappaScheduler', 'CosineKappaScheduler'],
        help='Kappa scheduler: linear (κ=t), cubic, or cosine.',
    )
    group.add_argument(
        '--editflow-time-epsilon',
        type=float,
        default=1e-3,
        help='Lower bound for uniform time sampling: t ~ U[epsilon, 1).',
    )
    group.add_argument(
        '--editflow-max-w',
        type=float,
        default=20.0,
        help='Maximum loss weight clamp value. 0 = no clamp.',
    )
    group.add_argument(
        '--editflow-normalize-per-position',
        action='store_true',
        default=True,
        help='Normalise loss by |x1| (target length). Default: True.',
    )
    group.add_argument(
        '--editflow-mask-token-id',
        type=int,
        default=128255,
        help='Token ID for mask tokens used in x0.',
    )
    group.add_argument(
        '--editflow-x0-length',
        type=int,
        default=128,
        help='Number of mask tokens in x0 (excluding BOS).',
    )
    group.add_argument(
        '--editflow-bos-token-id',
        type=int,
        default=1,
        help='BOS token ID prepended to x0 and x1.',
    )
    group.add_argument(
        '--editflow-pad-token-id',
        type=int,
        default=0,
        help='Padding token ID for variable-length collation.',
    )
    return parser


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    _MAIN_ENTRY_TIME = time.time()
    set_startup_timestamps(program_start=_PROGRAM_START_TIME, main_entry=_MAIN_ENTRY_TIME)

    train_valid_test_datasets_provider.is_distributed = True

    pretrain(
        train_valid_test_datasets_provider,
        partial(model_provider, editflow_builder),
        ModelType.encoder_or_decoder,
        editflow_forward_step,
        args_defaults={'tokenizer_type': 'NullTokenizer'},
        extra_args_provider=add_editflow_args,
    )
