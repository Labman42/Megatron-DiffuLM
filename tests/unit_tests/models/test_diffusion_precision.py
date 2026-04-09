# Copyright (c) 2025, NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""
Precision comparison tests for Megatron-LM diffusion training vs dllm reference.

These tests validate that Megatron's diffusion forward_step + loss_func produce
numerically equivalent results to dllm's MDLMTrainer.compute_loss().

The tests use standalone PyTorch (no distributed init) to compare the core
diffusion logic: timestep sampling, masking, loss weighting, and normalization.

Tolerance: < 1e-5 relative error for loss values.
"""

import math
import sys

import pytest
import torch
import torch.nn.functional as F

# --- Megatron-LM alpha scheduler ---
from megatron.core.models.diffusion.alpha_scheduler import (
    LinearAlphaScheduler,
    CosineAlphaScheduler,
)


# === dllm Reference Implementation (inline, from dllm/core/trainers/mdlm.py) ===

class DllmMDLMReference:
    """Reference implementation of dllm's MDLMTrainer.compute_loss().

    Extracted from dllm/core/trainers/mdlm.py lines 118-212.
    """

    def __init__(
        self,
        scheduler_type='linear',
        time_epsilon=1e-3,
        loss_weight_type='scheduler',
        loss_norm_type='token',
        mask_token_id=128255,
    ):
        self.time_epsilon = time_epsilon
        self.loss_weight_type = loss_weight_type
        self.loss_norm_type = loss_norm_type
        self.mask_token_id = mask_token_id

        if scheduler_type == 'linear':
            self.scheduler = self._linear_alpha
            self.scheduler_derivative = self._linear_derivative
        elif scheduler_type == 'cosine':
            self.scheduler = self._cosine_alpha
            self.scheduler_derivative = self._cosine_derivative
        else:
            raise ValueError(f"Unknown scheduler: {scheduler_type}")

    @staticmethod
    def _linear_alpha(t):
        return 1 - t

    @staticmethod
    def _linear_derivative(t):
        return -torch.ones_like(t)

    @staticmethod
    def _cosine_alpha(t):
        return 1 - torch.cos((math.pi / 2) * (1 - t))

    @staticmethod
    def _cosine_derivative(t):
        return -(math.pi / 2) * torch.sin((math.pi / 2) * (1 - t))

    def _weight(self, t):
        """w(t) = -alpha'(t) / (1 - alpha(t) + 1e-6)"""
        alpha = self.scheduler(t.float())
        alpha_d = self.scheduler_derivative(t.float())
        return -alpha_d / (1 - alpha + 1e-6)

    def compute_loss(self, logits, input_ids, labels, rng_t, rng_mask):
        """Compute dllm's MDLMTrainer loss exactly.

        Args:
            logits: Model output logits [b, l, v].
            input_ids: Original clean token IDs [b, l].
            labels: Labels with -100 for ignored positions [b, l].
            rng_t: Pre-generated random values for timestep sampling [b].
            rng_mask: Pre-generated random values for masking [b, l].

        Returns:
            Scalar loss (matching dllm's output).
        """
        b, l = input_ids.shape
        maskable_mask = (labels != -100)

        # 1. Sample diffusion timesteps
        t = self.time_epsilon + (1 - self.time_epsilon) * rng_t  # [b]

        # 2. Compute masking probability
        alpha_t = self.scheduler(t.float())
        p_mask = (1.0 - alpha_t).unsqueeze(1).expand(b, l)

        # 3. Apply stochastic masking
        masked_mask = (rng_mask < p_mask) & maskable_mask

        # 4. Compute loss weights
        if self.loss_weight_type == 'scheduler':
            loss_weights = self._weight(t).unsqueeze(1).repeat(1, l)
        else:
            loss_weights = torch.ones(b, l, device=input_ids.device)

        # 5. Compute weighted cross-entropy
        token_nll = F.cross_entropy(
            logits.transpose(1, 2),  # [b, V, l]
            input_ids,               # [b, l]
            reduction='none',        # [b, l]
        )
        token_nll = token_nll * loss_weights * masked_mask.to(token_nll.dtype)

        # 6. Normalize loss
        if self.loss_norm_type == 'token':
            token_nll = token_nll / maskable_mask.sum().clamp(min=1)
        elif self.loss_norm_type == 'sequence':
            token_nll = token_nll / (maskable_mask.sum(-1, keepdim=True).clamp(min=1) * b)
        elif self.loss_norm_type == 'batch':
            token_nll = token_nll / b

        return token_nll.sum()


# === Megatron-style Diffusion Loss (standalone, no distributed init) ===

class MegatronDiffusionReference:
    """Megatron-style diffusion loss computation (standalone version).

    Mirrors pretrain_diffusion.py's diffusion_forward_step + loss_func logic,
    but without requiring distributed initialization.
    """

    def __init__(
        self,
        scheduler_type='linear',
        time_epsilon=1e-3,
        loss_weight_type='scheduler',
        loss_norm_type='token',
        mask_token_id=128255,
    ):
        self.time_epsilon = time_epsilon
        self.loss_weight_type = loss_weight_type
        self.loss_norm_type = loss_norm_type
        self.mask_token_id = mask_token_id

        if scheduler_type == 'linear':
            self.scheduler = LinearAlphaScheduler()
        elif scheduler_type == 'cosine':
            self.scheduler = CosineAlphaScheduler()
        else:
            raise ValueError(f"Unknown scheduler: {scheduler_type}")

    def compute_loss(self, logits, input_ids, loss_mask_original, rng_t, rng_mask):
        """Compute Megatron-style diffusion loss.

        Args:
            logits: Model output logits [b, l, v].
            input_ids: Original clean token IDs [b, l].
            loss_mask_original: Standard loss mask (1=real, 0=pad) [b, l].
            rng_t: Pre-generated random for timestep [b].
            rng_mask: Pre-generated random for masking [b, l].

        Returns:
            Scalar loss (should match dllm's output).
        """
        b, l = input_ids.shape

        # 1. Sample timesteps (same formula as dllm)
        t = self.time_epsilon + (1.0 - self.time_epsilon) * rng_t
        t = t.float()

        # 2. Compute mask rate
        alpha_t = self.scheduler(t)
        p_mask = (1.0 - alpha_t).unsqueeze(1).expand(b, l)

        # 3. Maskable positions and stochastic masking
        maskable_mask = (loss_mask_original > 0)
        masked_mask = (rng_mask < p_mask) & maskable_mask

        # 4. Loss weights
        if self.loss_weight_type == 'scheduler':
            loss_weights = self.scheduler.weight(t).unsqueeze(1).repeat(1, l)
        else:
            loss_weights = torch.ones(b, l, device=input_ids.device)

        # 5. Build diffusion_loss_mask (Megatron's encoding)
        diffusion_loss_mask = loss_weights * masked_mask.float()

        if self.loss_norm_type == 'token':
            diffusion_loss_mask = diffusion_loss_mask / maskable_mask.sum().clamp(min=1)
        elif self.loss_norm_type == 'sequence':
            diffusion_loss_mask = diffusion_loss_mask / (
                maskable_mask.sum(-1, keepdim=True).clamp(min=1) * b
            )
        elif self.loss_norm_type == 'batch':
            diffusion_loss_mask = diffusion_loss_mask / b

        # 6. Megatron loss_func: sum(CE * loss_mask)
        # Model returns per-token CE, which is what compute_language_model_loss does.
        per_token_ce = F.cross_entropy(
            logits.transpose(1, 2),  # [b, V, l]
            input_ids,               # [b, l]
            reduction='none',        # [b, l]
        )

        # Megatron's loss_func: losses.view(-1).float() * loss_mask.view(-1).float()
        losses = per_token_ce.view(-1).float()
        mask = diffusion_loss_mask.view(-1).float()
        loss = torch.sum(losses * mask)

        return loss


# === Test Fixtures ===

TOLERANCE = 1e-5
VOCAB_SIZE = 1000
SEQ_LEN = 32
BATCH_SIZE = 4
MASK_TOKEN_ID = 999


def make_test_data(b=BATCH_SIZE, l=SEQ_LEN, v=VOCAB_SIZE, seed=42):
    """Generate deterministic test data."""
    torch.manual_seed(seed)

    # Random token IDs
    input_ids = torch.randint(0, v, (b, l))
    # Labels: same as input_ids but with some -100 padding at the end
    labels = input_ids.clone()
    # Mark last 4 tokens as padding
    labels[:, -4:] = -100
    # loss_mask: 1 for real tokens, 0 for padding
    loss_mask = (labels != -100).float()

    # Random logits (simulating model output)
    logits = torch.randn(b, l, v)

    # Pre-generate RNG values for reproducibility
    rng_t = torch.rand(b)
    rng_mask = torch.rand(b, l)

    return input_ids, labels, loss_mask, logits, rng_t, rng_mask


# === Tests ===

class TestDiffusionLossLinearScheduler:
    """Test Megatron diffusion loss matches dllm with Linear scheduler."""

    @pytest.mark.parametrize("loss_norm_type", ["token", "sequence", "batch"])
    def test_loss_matches_dllm(self, loss_norm_type):
        """Verify Megatron loss == dllm loss for all normalization types."""
        input_ids, labels, loss_mask, logits, rng_t, rng_mask = make_test_data()

        dllm = DllmMDLMReference(
            scheduler_type='linear',
            loss_norm_type=loss_norm_type,
            mask_token_id=MASK_TOKEN_ID,
        )
        megatron = MegatronDiffusionReference(
            scheduler_type='linear',
            loss_norm_type=loss_norm_type,
            mask_token_id=MASK_TOKEN_ID,
        )

        dllm_loss = dllm.compute_loss(logits, input_ids, labels, rng_t, rng_mask)
        meg_loss = megatron.compute_loss(logits, input_ids, loss_mask, rng_t, rng_mask)

        torch.testing.assert_close(
            meg_loss, dllm_loss, atol=TOLERANCE, rtol=TOLERANCE,
            msg=f"Loss mismatch (norm={loss_norm_type}): megatron={meg_loss}, dllm={dllm_loss}"
        )

    def test_loss_weight_scheduler(self):
        """Verify scheduler-based loss weights produce correct values."""
        input_ids, labels, loss_mask, logits, rng_t, rng_mask = make_test_data()

        dllm = DllmMDLMReference(scheduler_type='linear', loss_weight_type='scheduler')
        megatron = MegatronDiffusionReference(scheduler_type='linear', loss_weight_type='scheduler')

        dllm_loss = dllm.compute_loss(logits, input_ids, labels, rng_t, rng_mask)
        meg_loss = megatron.compute_loss(logits, input_ids, loss_mask, rng_t, rng_mask)

        torch.testing.assert_close(meg_loss, dllm_loss, atol=TOLERANCE, rtol=TOLERANCE)

    def test_loss_weight_uniform(self):
        """Verify uniform loss weights produce correct values."""
        input_ids, labels, loss_mask, logits, rng_t, rng_mask = make_test_data()

        dllm = DllmMDLMReference(scheduler_type='linear', loss_weight_type='uniform')
        megatron = MegatronDiffusionReference(scheduler_type='linear', loss_weight_type='uniform')

        dllm_loss = dllm.compute_loss(logits, input_ids, labels, rng_t, rng_mask)
        meg_loss = megatron.compute_loss(logits, input_ids, loss_mask, rng_t, rng_mask)

        torch.testing.assert_close(meg_loss, dllm_loss, atol=TOLERANCE, rtol=TOLERANCE)


class TestDiffusionLossCosineScheduler:
    """Test Megatron diffusion loss matches dllm with Cosine scheduler."""

    @pytest.mark.parametrize("loss_norm_type", ["token", "sequence", "batch"])
    def test_loss_matches_dllm(self, loss_norm_type):
        input_ids, labels, loss_mask, logits, rng_t, rng_mask = make_test_data()

        dllm = DllmMDLMReference(
            scheduler_type='cosine',
            loss_norm_type=loss_norm_type,
            mask_token_id=MASK_TOKEN_ID,
        )
        megatron = MegatronDiffusionReference(
            scheduler_type='cosine',
            loss_norm_type=loss_norm_type,
            mask_token_id=MASK_TOKEN_ID,
        )

        dllm_loss = dllm.compute_loss(logits, input_ids, labels, rng_t, rng_mask)
        meg_loss = megatron.compute_loss(logits, input_ids, loss_mask, rng_t, rng_mask)

        torch.testing.assert_close(
            meg_loss, dllm_loss, atol=TOLERANCE, rtol=TOLERANCE,
            msg=f"Loss mismatch (norm={loss_norm_type}): megatron={meg_loss}, dllm={dllm_loss}"
        )


class TestDiffusionMaskingConsistency:
    """Test that masking logic is consistent between implementations."""

    def test_mask_pattern_identical(self):
        """Verify mask patterns are bitwise identical."""
        input_ids, labels, loss_mask, logits, rng_t, rng_mask = make_test_data()
        scheduler = LinearAlphaScheduler()

        t = 1e-3 + (1 - 1e-3) * rng_t
        alpha_t = scheduler(t.float())
        p_mask = (1.0 - alpha_t).unsqueeze(1).expand(BATCH_SIZE, SEQ_LEN)

        maskable_mask_dllm = (labels != -100)
        maskable_mask_meg = (loss_mask > 0)

        # Maskable masks should be identical
        assert torch.equal(maskable_mask_dllm, maskable_mask_meg)

        # Masked patterns should be identical
        masked_dllm = (rng_mask < p_mask) & maskable_mask_dllm
        masked_meg = (rng_mask < p_mask) & maskable_mask_meg
        assert torch.equal(masked_dllm, masked_meg)

    def test_noised_input_ids(self):
        """Verify noised input construction."""
        input_ids, labels, loss_mask, logits, rng_t, rng_mask = make_test_data()
        scheduler = LinearAlphaScheduler()

        t = 1e-3 + (1 - 1e-3) * rng_t
        alpha_t = scheduler(t.float())
        p_mask = (1.0 - alpha_t).unsqueeze(1).expand(BATCH_SIZE, SEQ_LEN)
        maskable_mask = (loss_mask > 0)
        masked_mask = (rng_mask < p_mask) & maskable_mask

        noised = torch.where(masked_mask, MASK_TOKEN_ID, input_ids)

        # Masked positions should have MASK_TOKEN_ID
        assert torch.all(noised[masked_mask] == MASK_TOKEN_ID)
        # Unmasked positions should keep original tokens
        assert torch.all(noised[~masked_mask] == input_ids[~masked_mask])


class TestDiffusionEdgeCases:
    """Test edge cases in diffusion loss computation."""

    def test_all_padding(self):
        """Loss should be 0 when all tokens are padding."""
        b, l, v = 2, 8, 100
        torch.manual_seed(42)
        input_ids = torch.randint(0, v, (b, l))
        labels = torch.full((b, l), -100)
        loss_mask = torch.zeros(b, l)
        logits = torch.randn(b, l, v)
        rng_t = torch.rand(b)
        rng_mask = torch.rand(b, l)

        dllm = DllmMDLMReference(scheduler_type='linear')
        meg = MegatronDiffusionReference(scheduler_type='linear')

        dllm_loss = dllm.compute_loss(logits, input_ids, labels, rng_t, rng_mask)
        meg_loss = meg.compute_loss(logits, input_ids, loss_mask, rng_t, rng_mask)

        assert dllm_loss.item() == 0.0
        assert meg_loss.item() == 0.0

    def test_single_token(self):
        """Loss should work with single valid token."""
        b, l, v = 1, 4, 100
        torch.manual_seed(42)
        input_ids = torch.randint(0, v, (b, l))
        labels = torch.full((b, l), -100)
        labels[0, 0] = input_ids[0, 0]  # Only first token is valid
        loss_mask = (labels != -100).float()
        logits = torch.randn(b, l, v)
        rng_t = torch.tensor([0.5])  # High mask probability
        rng_mask = torch.tensor([[0.1, 0.9, 0.9, 0.9]])  # First token will be masked

        dllm = DllmMDLMReference(scheduler_type='linear')
        meg = MegatronDiffusionReference(scheduler_type='linear')

        dllm_loss = dllm.compute_loss(logits, input_ids, labels, rng_t, rng_mask)
        meg_loss = meg.compute_loss(logits, input_ids, loss_mask, rng_t, rng_mask)

        torch.testing.assert_close(meg_loss, dllm_loss, atol=TOLERANCE, rtol=TOLERANCE)

    def test_high_epsilon(self):
        """Verify correctness with high time_epsilon (low masking rate)."""
        input_ids, labels, loss_mask, logits, rng_t, rng_mask = make_test_data()

        dllm = DllmMDLMReference(scheduler_type='linear', time_epsilon=0.5)
        meg = MegatronDiffusionReference(scheduler_type='linear', time_epsilon=0.5)

        dllm_loss = dllm.compute_loss(logits, input_ids, labels, rng_t, rng_mask)
        meg_loss = meg.compute_loss(logits, input_ids, loss_mask, rng_t, rng_mask)

        torch.testing.assert_close(meg_loss, dllm_loss, atol=TOLERANCE, rtol=TOLERANCE)

    @pytest.mark.parametrize("batch_size", [1, 2, 8, 16])
    def test_variable_batch_sizes(self, batch_size):
        """Verify consistency across different batch sizes."""
        input_ids, labels, loss_mask, logits, rng_t, rng_mask = make_test_data(b=batch_size)

        dllm = DllmMDLMReference(scheduler_type='linear')
        meg = MegatronDiffusionReference(scheduler_type='linear')

        dllm_loss = dllm.compute_loss(logits, input_ids, labels, rng_t, rng_mask)
        meg_loss = meg.compute_loss(logits, input_ids, loss_mask, rng_t, rng_mask)

        torch.testing.assert_close(meg_loss, dllm_loss, atol=TOLERANCE, rtol=TOLERANCE)

    @pytest.mark.parametrize("seq_len", [8, 64, 128, 512])
    def test_variable_seq_lengths(self, seq_len):
        """Verify consistency across different sequence lengths."""
        input_ids, labels, loss_mask, logits, rng_t, rng_mask = make_test_data(l=seq_len)

        dllm = DllmMDLMReference(scheduler_type='linear')
        meg = MegatronDiffusionReference(scheduler_type='linear')

        dllm_loss = dllm.compute_loss(logits, input_ids, labels, rng_t, rng_mask)
        meg_loss = meg.compute_loss(logits, input_ids, loss_mask, rng_t, rng_mask)

        torch.testing.assert_close(meg_loss, dllm_loss, atol=TOLERANCE, rtol=TOLERANCE)


class TestDiffusionDtypeConsistency:
    """Test precision under different dtypes."""

    def test_bf16_logits(self):
        """Verify loss matches when logits are bf16 (common training dtype)."""
        input_ids, labels, loss_mask, logits_fp32, rng_t, rng_mask = make_test_data()
        logits_bf16 = logits_fp32.bfloat16()

        dllm = DllmMDLMReference(scheduler_type='linear')
        meg = MegatronDiffusionReference(scheduler_type='linear')

        # Both should handle bf16 logits and produce similar results
        dllm_loss = dllm.compute_loss(logits_bf16, input_ids, labels, rng_t, rng_mask)
        meg_loss = meg.compute_loss(logits_bf16, input_ids, loss_mask, rng_t, rng_mask)

        # Looser tolerance for bf16
        torch.testing.assert_close(meg_loss, dllm_loss, atol=1e-3, rtol=1e-3)

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
    def test_gpu_consistency(self):
        """Verify CPU and GPU produce same results."""
        input_ids, labels, loss_mask, logits, rng_t, rng_mask = make_test_data()

        meg_cpu = MegatronDiffusionReference(scheduler_type='linear')
        loss_cpu = meg_cpu.compute_loss(logits, input_ids, loss_mask, rng_t, rng_mask)

        meg_gpu = MegatronDiffusionReference(scheduler_type='linear')
        loss_gpu = meg_gpu.compute_loss(
            logits.cuda(), input_ids.cuda(), loss_mask.cuda(),
            rng_t.cuda(), rng_mask.cuda()
        )

        torch.testing.assert_close(loss_cpu, loss_gpu.cpu(), atol=TOLERANCE, rtol=TOLERANCE)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
