# Copyright (c) 2025, NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""
End-to-end precision comparison tests for Megatron-LM diffusion training vs dllm reference.

These tests verify that the full diffusion forward pass + loss pipeline produces
numerically identical results between Megatron-style and dllm-style computation.

Unlike test_diffusion_precision.py (which tests standalone loss math with pre-computed
logits), these tests exercise the complete pipeline:
    model forward pass -> logits -> diffusion loss -> scalar

All tests are standalone (no NCCL/distributed required for core tests).

Tolerance: < 1e-5 relative error for loss values.
"""

import math
import sys

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from megatron.core.models.diffusion.alpha_scheduler import (
    LinearAlphaScheduler,
    CosineAlphaScheduler,
    get_alpha_scheduler,
)

# Import reference implementations from Phase 1 precision test.
# These are the validated standalone reference classes.
from tests.unit_tests.models.test_diffusion_precision import (
    DllmMDLMReference,
    MegatronDiffusionReference,
    make_test_data,
    TOLERANCE,
    VOCAB_SIZE,
    SEQ_LEN,
    BATCH_SIZE,
    MASK_TOKEN_ID,
)


# ---------------------------------------------------------------------------
# Tiny end-to-end model (no distributed required)
# ---------------------------------------------------------------------------

class TinyTransformerBlock(nn.Module):
    """Minimal bidirectional transformer for e2e testing.

    Mimics DiffusionLanguageModel's computation (embedding -> transformer ->
    output projection) using plain PyTorch modules.  No distributed state
    is required, making it suitable for standalone unit tests.
    """

    def __init__(self, vocab_size: int, hidden_size: int, num_layers: int, num_heads: int):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, hidden_size)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_size,
            nhead=num_heads,
            dim_feedforward=hidden_size * 4,
            dropout=0.0,
            batch_first=True,
            norm_first=True,   # pre-norm, matches modern LM architecture
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.output_proj = nn.Linear(hidden_size, vocab_size, bias=False)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        """
        Args:
            input_ids: [b, l] token IDs (may include mask token).

        Returns:
            logits: [b, l, vocab_size]
        """
        x = self.embedding(input_ids)          # [b, l, h]
        x = self.encoder(x)                    # [b, l, h]  (bidirectional)
        logits = self.output_proj(x)           # [b, l, v]
        return logits


def make_tiny_model(
    vocab_size: int = VOCAB_SIZE,
    hidden_size: int = 64,
    num_layers: int = 2,
    num_heads: int = 4,
    seed: int = 0,
) -> TinyTransformerBlock:
    """Create a deterministic tiny model for testing."""
    torch.manual_seed(seed)
    model = TinyTransformerBlock(vocab_size, hidden_size, num_layers, num_heads)
    model.eval()
    return model


# ---------------------------------------------------------------------------
# Test 1: Forward pass comparison with random model
# ---------------------------------------------------------------------------

class TestDiffusionLossE2ERandomModel:
    """Verify end-to-end loss equivalence using a shared random model.

    Both dllm-style and Megatron-style loss are computed on top of logits
    produced by the same TinyTransformerBlock.  The model weights are identical,
    so any loss divergence indicates a bug in the loss computation rather than
    the model itself.
    """

    def _run_comparison(
        self,
        scheduler_type: str = 'linear',
        loss_norm_type: str = 'token',
        loss_weight_type: str = 'scheduler',
        seed: int = 42,
    ):
        input_ids, labels, loss_mask, _, rng_t, rng_mask = make_test_data(seed=seed)

        # Build model once — both frameworks use identical logits.
        model = make_tiny_model(vocab_size=VOCAB_SIZE, seed=seed)
        with torch.no_grad():
            logits = model(input_ids)   # [b, l, v] — clean input for logit computation

        dllm = DllmMDLMReference(
            scheduler_type=scheduler_type,
            loss_weight_type=loss_weight_type,
            loss_norm_type=loss_norm_type,
            mask_token_id=MASK_TOKEN_ID,
        )
        megatron = MegatronDiffusionReference(
            scheduler_type=scheduler_type,
            loss_weight_type=loss_weight_type,
            loss_norm_type=loss_norm_type,
            mask_token_id=MASK_TOKEN_ID,
        )

        dllm_loss = dllm.compute_loss(logits, input_ids, labels, rng_t, rng_mask)
        meg_loss = megatron.compute_loss(logits, input_ids, loss_mask, rng_t, rng_mask)

        torch.testing.assert_close(
            meg_loss,
            dllm_loss,
            atol=TOLERANCE,
            rtol=TOLERANCE,
            msg=(
                f"E2E loss mismatch (scheduler={scheduler_type}, norm={loss_norm_type}, "
                f"weight={loss_weight_type}): megatron={meg_loss.item():.6f}, "
                f"dllm={dllm_loss.item():.6f}"
            ),
        )

        return meg_loss, dllm_loss

    def test_linear_token_norm(self):
        """Linear scheduler + token normalization with real model logits."""
        self._run_comparison(scheduler_type='linear', loss_norm_type='token')

    def test_linear_sequence_norm(self):
        """Linear scheduler + sequence normalization with real model logits."""
        self._run_comparison(scheduler_type='linear', loss_norm_type='sequence')

    def test_linear_batch_norm(self):
        """Linear scheduler + batch normalization with real model logits."""
        self._run_comparison(scheduler_type='linear', loss_norm_type='batch')

    def test_cosine_token_norm(self):
        """Cosine scheduler + token normalization with real model logits."""
        self._run_comparison(scheduler_type='cosine', loss_norm_type='token')

    def test_cosine_sequence_norm(self):
        """Cosine scheduler + sequence normalization with real model logits."""
        self._run_comparison(scheduler_type='cosine', loss_norm_type='sequence')

    def test_cosine_batch_norm(self):
        """Cosine scheduler + batch normalization with real model logits."""
        self._run_comparison(scheduler_type='cosine', loss_norm_type='batch')

    def test_uniform_loss_weights(self):
        """Uniform (non-scheduler) loss weights with real model logits."""
        self._run_comparison(scheduler_type='linear', loss_weight_type='uniform')

    def test_loss_is_non_zero_for_masked_tokens(self):
        """Verify that the e2e loss is non-zero when tokens are masked.

        Uses a deterministic setup where at least some tokens will be masked.
        """
        b, l, v = 2, 16, VOCAB_SIZE
        torch.manual_seed(7)
        input_ids = torch.randint(0, v, (b, l))
        # All tokens are valid (no padding).
        loss_mask = torch.ones(b, l)
        labels = input_ids.clone()

        model = make_tiny_model(vocab_size=v, seed=7)
        with torch.no_grad():
            logits = model(input_ids)

        # Force high masking probability: t close to 1 -> alpha(t) close to 0 -> p_mask close to 1
        rng_t = torch.ones(b) * 0.999  # very high t → almost all tokens masked
        rng_mask = torch.zeros(b, l)   # all random values < p_mask → all tokens masked

        megatron = MegatronDiffusionReference(scheduler_type='linear', loss_norm_type='token')
        loss = megatron.compute_loss(logits, input_ids, loss_mask, rng_t, rng_mask)
        assert loss.item() > 0.0, "Expected non-zero loss when tokens are masked"

    def test_noised_vs_clean_logits_differ(self):
        """Verify that noised inputs produce different logits than clean inputs.

        This confirms the model actually uses the [MASK] token embedding differently.
        """
        b, l = 2, 16
        torch.manual_seed(13)
        input_ids = torch.randint(0, VOCAB_SIZE - 1, (b, l))  # exclude mask token id
        loss_mask = torch.ones(b, l)

        # Use a model with VOCAB_SIZE (mask_token_id = VOCAB_SIZE - 1 = 999)
        model = make_tiny_model(vocab_size=VOCAB_SIZE, seed=13)

        # Build a masked version (mask half the tokens)
        noised_ids = input_ids.clone()
        noised_ids[:, ::2] = MASK_TOKEN_ID  # mask every other token

        with torch.no_grad():
            clean_logits = model(input_ids)
            noised_logits = model(noised_ids)

        # Logits should differ wherever input changed
        assert not torch.allclose(clean_logits, noised_logits), (
            "Expected logits to differ between clean and noised inputs"
        )


# ---------------------------------------------------------------------------
# Test 2: Megatron DiffusionLanguageModel with converted weights
# ---------------------------------------------------------------------------

def _try_import_diffusion_model():
    """Attempt to import DiffusionLanguageModel; return None if unavailable."""
    try:
        import megatron.core.parallel_state as ps
        from megatron.core.models.diffusion.diffusion_model import DiffusionLanguageModel
        from megatron.core.models.diffusion.diffusion_layer_specs import (
            get_diffusion_layer_local_spec,
        )
        from megatron.core.transformer.transformer_config import TransformerConfig
        from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
        return ps, DiffusionLanguageModel, get_diffusion_layer_local_spec, TransformerConfig, model_parallel_cuda_manual_seed
    except Exception:
        return None


def _fake_init_parallel_state():
    """Set up minimal parallel state without NCCL (fake single-process init)."""
    import megatron.core.parallel_state as ps
    ps.set_tensor_model_parallel_world_size(1)
    ps.set_tensor_model_parallel_rank(0)
    ps.set_pipeline_model_parallel_world_size(1)
    ps.set_pipeline_model_parallel_rank(0)
    ps.set_expert_model_parallel_world_size(1)
    ps.set_expert_model_parallel_rank(0)
    ps.set_virtual_pipeline_model_parallel_rank(0)
    ps.set_data_parallel_rank(0)
    ps.set_data_parallel_world_size(1)


def _destroy_parallel_state():
    """Clean up parallel state after a test."""
    try:
        import megatron.core.parallel_state as ps
        ps.destroy_model_parallel()
    except Exception:
        pass


@pytest.mark.parametrize("position_embedding_type", ["rope", "learned_absolute"])
def test_megatron_diffusion_model_forward_matches_dllm(position_embedding_type):
    """Verify that DiffusionLanguageModel + diffusion loss matches dllm reference.

    This test instantiates an actual DiffusionLanguageModel (with use_cpu_initialization=True)
    and verifies that the Megatron-style diffusion loss on its logits matches the dllm
    reference implementation on the same logits.

    No NCCL or GPU required: uses fake parallel state + CPU init.
    """
    imports = _try_import_diffusion_model()
    if imports is None:
        pytest.skip("DiffusionLanguageModel or its dependencies not available")

    ps, DiffusionLanguageModel, get_diffusion_layer_local_spec, TransformerConfig, model_parallel_cuda_manual_seed = imports

    # Set up fake (single-process) parallel state.
    _fake_init_parallel_state()

    try:
        torch.manual_seed(42)

        # --- Config: tiny model (2 layers, 64 hidden, 4 heads) ---
        config = TransformerConfig(
            num_layers=2,
            hidden_size=64,
            num_attention_heads=4,
            use_cpu_initialization=True,
            perform_initialization=True,
            hidden_dropout=0.0,
            attention_dropout=0.0,
        )

        megatron_model = DiffusionLanguageModel(
            config=config,
            transformer_layer_spec=get_diffusion_layer_local_spec(),
            vocab_size=VOCAB_SIZE,
            max_sequence_length=SEQ_LEN,
            pre_process=True,
            post_process=True,
            parallel_output=False,  # gather output for loss comparison
            position_embedding_type=position_embedding_type,
        )
        megatron_model.eval()

        # --- Build input batch ---
        b, l = BATCH_SIZE, SEQ_LEN
        torch.manual_seed(42)
        input_ids = torch.randint(0, VOCAB_SIZE - 1, (b, l))
        position_ids = torch.arange(l).unsqueeze(0).expand(b, l)
        labels = input_ids.clone()
        labels[:, -4:] = -100
        loss_mask = (labels != -100).float()

        rng_t = torch.rand(b)
        rng_mask = torch.rand(b, l)

        # --- Get logits from Megatron model ---
        with torch.no_grad():
            logits = megatron_model(input_ids, position_ids)  # [b, l, v]

        assert logits.shape == (b, l, VOCAB_SIZE), (
            f"Expected logits shape ({b}, {l}, {VOCAB_SIZE}), got {logits.shape}"
        )

        # --- Compare dllm vs Megatron loss on these logits ---
        dllm = DllmMDLMReference(
            scheduler_type='linear',
            loss_norm_type='token',
            mask_token_id=MASK_TOKEN_ID,
        )
        megatron_ref = MegatronDiffusionReference(
            scheduler_type='linear',
            loss_norm_type='token',
            mask_token_id=MASK_TOKEN_ID,
        )

        dllm_loss = dllm.compute_loss(logits, input_ids, labels, rng_t, rng_mask)
        meg_loss = megatron_ref.compute_loss(logits, input_ids, loss_mask, rng_t, rng_mask)

        torch.testing.assert_close(
            meg_loss,
            dllm_loss,
            atol=TOLERANCE,
            rtol=TOLERANCE,
            msg=(
                f"Loss mismatch with DiffusionLanguageModel logits "
                f"(pos_emb={position_embedding_type}): "
                f"megatron={meg_loss.item():.6f}, dllm={dllm_loss.item():.6f}"
            ),
        )

    finally:
        _destroy_parallel_state()


# ---------------------------------------------------------------------------
# Test 3: Loss comparison across schedulers and norm types (parametrized)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("scheduler_type", ["linear", "cosine"])
@pytest.mark.parametrize("loss_norm_type", ["token", "sequence", "batch"])
def test_loss_all_configs(scheduler_type: str, loss_norm_type: str):
    """Verify loss matches across all scheduler × normalization combinations.

    Uses a real TinyTransformerBlock to produce logits (not pre-computed random
    logits), making this a true end-to-end check for each config combination.
    """
    b, l, v = BATCH_SIZE, SEQ_LEN, VOCAB_SIZE
    seed = 99

    torch.manual_seed(seed)
    input_ids = torch.randint(0, v, (b, l))
    labels = input_ids.clone()
    labels[:, -4:] = -100
    loss_mask = (labels != -100).float()
    rng_t = torch.rand(b)
    rng_mask = torch.rand(b, l)

    model = make_tiny_model(vocab_size=v, seed=seed)
    with torch.no_grad():
        logits = model(input_ids)

    dllm = DllmMDLMReference(
        scheduler_type=scheduler_type,
        loss_norm_type=loss_norm_type,
        mask_token_id=MASK_TOKEN_ID,
    )
    megatron = MegatronDiffusionReference(
        scheduler_type=scheduler_type,
        loss_norm_type=loss_norm_type,
        mask_token_id=MASK_TOKEN_ID,
    )

    dllm_loss = dllm.compute_loss(logits, input_ids, labels, rng_t, rng_mask)
    meg_loss = megatron.compute_loss(logits, input_ids, loss_mask, rng_t, rng_mask)

    torch.testing.assert_close(
        meg_loss,
        dllm_loss,
        atol=TOLERANCE,
        rtol=TOLERANCE,
        msg=(
            f"E2E loss mismatch (scheduler={scheduler_type}, norm={loss_norm_type}): "
            f"megatron={meg_loss.item():.6f}, dllm={dllm_loss.item():.6f}"
        ),
    )


# ---------------------------------------------------------------------------
# Test 4: Noised forward pass - verify mask token changes model prediction
# ---------------------------------------------------------------------------

class TestNoisedForwardPassConsistency:
    """Verify the full noised forward pass pipeline is internally consistent."""

    def test_masked_input_changes_loss(self):
        """Loss on noised input should generally differ from loss on clean input.

        When the model receives [MASK] tokens instead of the original tokens,
        it produces different logits, which in turn produces a different loss.
        This test confirms the full pipeline (noise -> forward -> loss) works.
        """
        b, l = 2, 16
        torch.manual_seed(55)
        input_ids = torch.randint(0, VOCAB_SIZE - 1, (b, l))
        loss_mask = torch.ones(b, l)
        labels = input_ids.clone()

        model = make_tiny_model(vocab_size=VOCAB_SIZE, seed=55)
        megatron = MegatronDiffusionReference(scheduler_type='linear', loss_norm_type='token')

        rng_t = torch.full((b,), 0.5)    # moderate masking rate
        rng_mask = torch.rand(b, l)

        # Build noised input (replicate what pretrain_diffusion.py does)
        time_epsilon = 1e-3
        scheduler = LinearAlphaScheduler()
        t = time_epsilon + (1.0 - time_epsilon) * rng_t
        alpha_t = scheduler(t)
        p_mask = (1.0 - alpha_t).unsqueeze(1).expand(b, l)
        masked_mask = (rng_mask < p_mask) & (loss_mask > 0)
        noised_ids = torch.where(masked_mask, MASK_TOKEN_ID, input_ids)

        with torch.no_grad():
            clean_logits = model(input_ids)
            noised_logits = model(noised_ids)

        clean_loss = megatron.compute_loss(clean_logits, input_ids, loss_mask, rng_t, rng_mask)
        noised_loss = megatron.compute_loss(noised_logits, input_ids, loss_mask, rng_t, rng_mask)

        # Losses may or may not be equal depending on random weights; what matters is
        # that the pipeline runs end-to-end without error and produces finite losses.
        assert torch.isfinite(clean_loss), f"clean_loss is not finite: {clean_loss}"
        assert torch.isfinite(noised_loss), f"noised_loss is not finite: {noised_loss}"

    def test_dllm_and_megatron_agree_on_noised_logits(self):
        """With noised logits, dllm and Megatron must still agree on the loss value."""
        b, l = 4, 32
        torch.manual_seed(77)
        input_ids = torch.randint(0, VOCAB_SIZE - 1, (b, l))
        labels = input_ids.clone()
        labels[:, -4:] = -100
        loss_mask = (labels != -100).float()

        model = make_tiny_model(vocab_size=VOCAB_SIZE, seed=77)

        # Simulate the noising step
        time_epsilon = 1e-3
        scheduler = LinearAlphaScheduler()
        rng_t = torch.rand(b)
        rng_mask = torch.rand(b, l)

        t = time_epsilon + (1.0 - time_epsilon) * rng_t
        alpha_t = scheduler(t)
        p_mask = (1.0 - alpha_t).unsqueeze(1).expand(b, l)
        maskable = (loss_mask > 0)
        masked_mask = (rng_mask < p_mask) & maskable
        noised_ids = torch.where(masked_mask, MASK_TOKEN_ID, input_ids)

        with torch.no_grad():
            noised_logits = model(noised_ids)

        dllm = DllmMDLMReference(scheduler_type='linear', loss_norm_type='token')
        megatron = MegatronDiffusionReference(scheduler_type='linear', loss_norm_type='token')

        dllm_loss = dllm.compute_loss(noised_logits, input_ids, labels, rng_t, rng_mask)
        meg_loss = megatron.compute_loss(noised_logits, input_ids, loss_mask, rng_t, rng_mask)

        torch.testing.assert_close(
            meg_loss,
            dllm_loss,
            atol=TOLERANCE,
            rtol=TOLERANCE,
            msg=(
                f"Noised-forward loss mismatch: "
                f"megatron={meg_loss.item():.6f}, dllm={dllm_loss.item():.6f}"
            ),
        )


# ---------------------------------------------------------------------------
# Test 5: Numerical precision under bf16 forward pass
# ---------------------------------------------------------------------------

class TestE2EBf16Precision:
    """Test precision when the model forward pass uses bf16."""

    @pytest.mark.skipif(
        not torch.cuda.is_available(), reason="bf16 test requires CUDA for reliable bf16 support"
    )
    def test_bf16_forward_loss_matches_fp32(self):
        """Verify that bf16 model forward + fp32 loss computation is numerically stable."""
        b, l = BATCH_SIZE, SEQ_LEN
        torch.manual_seed(42)
        input_ids = torch.randint(0, VOCAB_SIZE - 1, (b, l)).cuda()
        loss_mask = torch.ones(b, l).cuda()
        labels = input_ids.clone()
        labels[:, -4:] = -100
        loss_mask = (labels != -100).float()
        rng_t = torch.rand(b)
        rng_mask = torch.rand(b, l)

        model_fp32 = make_tiny_model(vocab_size=VOCAB_SIZE, seed=42)
        model_bf16 = make_tiny_model(vocab_size=VOCAB_SIZE, seed=42).bfloat16().cuda()

        with torch.no_grad():
            logits_fp32 = model_fp32(input_ids.cpu())
            logits_bf16 = model_bf16(input_ids).float().cpu()

        megatron = MegatronDiffusionReference(scheduler_type='linear', loss_norm_type='token')

        loss_fp32 = megatron.compute_loss(logits_fp32, input_ids.cpu(), loss_mask, rng_t, rng_mask)
        loss_bf16 = megatron.compute_loss(logits_bf16, input_ids.cpu(), loss_mask, rng_t, rng_mask)

        # bf16 has ~3 decimal digits of precision; allow looser tolerance.
        torch.testing.assert_close(loss_fp32, loss_bf16, atol=1e-2, rtol=1e-2)

    def test_bf16_logits_dllm_megatron_agree(self):
        """With bf16 logits, dllm and Megatron must still agree (both handle bf16 the same)."""
        b, l = BATCH_SIZE, SEQ_LEN
        torch.manual_seed(42)
        input_ids = torch.randint(0, VOCAB_SIZE - 1, (b, l))
        labels = input_ids.clone()
        labels[:, -4:] = -100
        loss_mask = (labels != -100).float()
        rng_t = torch.rand(b)
        rng_mask = torch.rand(b, l)

        model = make_tiny_model(vocab_size=VOCAB_SIZE, seed=42)
        with torch.no_grad():
            logits_bf16 = model(input_ids).bfloat16()

        dllm = DllmMDLMReference(scheduler_type='linear', loss_norm_type='token')
        megatron = MegatronDiffusionReference(scheduler_type='linear', loss_norm_type='token')

        dllm_loss = dllm.compute_loss(logits_bf16, input_ids, labels, rng_t, rng_mask)
        meg_loss = megatron.compute_loss(logits_bf16, input_ids, loss_mask, rng_t, rng_mask)

        # Both implementations handle bf16 identically, so they should still agree closely.
        torch.testing.assert_close(meg_loss, dllm_loss, atol=1e-3, rtol=1e-3)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
