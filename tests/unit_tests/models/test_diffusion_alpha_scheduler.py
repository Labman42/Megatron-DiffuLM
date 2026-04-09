# Copyright (c) 2025, NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""
Precision comparison tests for diffusion alpha schedulers.

Validates that Megatron-LM's alpha scheduler implementations produce
identical results to the dllm reference implementation.

Tolerance: < 1e-6 relative error for all values.
"""

import math
import sys

import pytest
import torch


# ---- Megatron-LM implementation ----
from megatron.core.models.diffusion.alpha_scheduler import (
    BaseAlphaScheduler,
    CosineAlphaScheduler,
    LinearAlphaScheduler,
    get_alpha_scheduler,
)


# ---- dllm reference (inline to avoid import dependency) ----
class DllmLinearAlphaScheduler:
    """Reference: dllm/core/schedulers/alpha.py LinearAlphaScheduler."""

    def alpha(self, t):
        t_tensor = torch.as_tensor(t, dtype=torch.float32)
        return 1 - t_tensor

    def alpha_derivative(self, t):
        t_tensor = torch.as_tensor(t, dtype=torch.float32)
        return -torch.ones_like(t_tensor)

    def weight(self, t):
        return -self.alpha_derivative(t) / (1 - self.alpha(t) + 1e-6)

    def __call__(self, t):
        return self.alpha(t)


class DllmCosineAlphaScheduler:
    """Reference: dllm/core/schedulers/alpha.py CosineAlphaScheduler."""

    def alpha(self, t):
        t_tensor = torch.as_tensor(t, dtype=torch.float32)
        return 1 - torch.cos((math.pi / 2) * (1 - t_tensor))

    def alpha_derivative(self, t):
        t_tensor = torch.as_tensor(t, dtype=torch.float32)
        return -(math.pi / 2) * torch.sin((math.pi / 2) * (1 - t_tensor))

    def weight(self, t):
        return -self.alpha_derivative(t) / (1 - self.alpha(t) + 1e-6)

    def __call__(self, t):
        return self.alpha(t)


# ---- Test fixtures ----
TIMESTEPS_SCALAR = [0.0, 0.001, 0.1, 0.25, 0.5, 0.75, 0.9, 0.999, 1.0]
TIMESTEPS_TENSOR = torch.tensor([0.001, 0.1, 0.25, 0.5, 0.75, 0.9, 0.999])
TOLERANCE = 1e-6


class TestLinearAlphaScheduler:
    """Test LinearAlphaScheduler matches dllm reference."""

    def setup_method(self):
        self.megatron_sched = LinearAlphaScheduler()
        self.dllm_sched = DllmLinearAlphaScheduler()

    def test_alpha_scalar(self):
        for t in TIMESTEPS_SCALAR:
            meg = self.megatron_sched.alpha(t)
            ref = self.dllm_sched.alpha(t).item()
            assert abs(meg - ref) < TOLERANCE, f"alpha({t}): megatron={meg}, dllm={ref}"

    def test_alpha_tensor(self):
        meg = self.megatron_sched.alpha(TIMESTEPS_TENSOR)
        ref = self.dllm_sched.alpha(TIMESTEPS_TENSOR)
        torch.testing.assert_close(meg, ref, atol=TOLERANCE, rtol=TOLERANCE)

    def test_alpha_derivative_tensor(self):
        meg = self.megatron_sched.alpha_derivative(TIMESTEPS_TENSOR)
        ref = self.dllm_sched.alpha_derivative(TIMESTEPS_TENSOR)
        torch.testing.assert_close(meg, ref, atol=TOLERANCE, rtol=TOLERANCE)

    def test_weight_tensor(self):
        meg = self.megatron_sched.weight(TIMESTEPS_TENSOR)
        ref = self.dllm_sched.weight(TIMESTEPS_TENSOR)
        torch.testing.assert_close(meg, ref, atol=TOLERANCE, rtol=TOLERANCE)

    def test_callable(self):
        """Test __call__ matches alpha()."""
        meg_call = self.megatron_sched(TIMESTEPS_TENSOR)
        meg_alpha = self.megatron_sched.alpha(TIMESTEPS_TENSOR)
        torch.testing.assert_close(meg_call, meg_alpha, atol=0, rtol=0)

    def test_weight_known_values(self):
        """Linear scheduler weight should be 1/(1-alpha(t)+1e-6) = 1/(t+1e-6)."""
        t = torch.tensor([0.5])
        w = self.megatron_sched.weight(t)
        expected = 1.0 / (0.5 + 1e-6)
        assert abs(w.item() - expected) < TOLERANCE


class TestCosineAlphaScheduler:
    """Test CosineAlphaScheduler matches dllm reference."""

    def setup_method(self):
        self.megatron_sched = CosineAlphaScheduler()
        self.dllm_sched = DllmCosineAlphaScheduler()

    def test_alpha_scalar(self):
        for t in TIMESTEPS_SCALAR:
            meg = self.megatron_sched.alpha(t)
            ref = self.dllm_sched.alpha(t).item()
            assert abs(meg - ref) < TOLERANCE, f"alpha({t}): megatron={meg}, dllm={ref}"

    def test_alpha_tensor(self):
        meg = self.megatron_sched.alpha(TIMESTEPS_TENSOR)
        ref = self.dllm_sched.alpha(TIMESTEPS_TENSOR)
        torch.testing.assert_close(meg, ref, atol=TOLERANCE, rtol=TOLERANCE)

    def test_alpha_derivative_tensor(self):
        meg = self.megatron_sched.alpha_derivative(TIMESTEPS_TENSOR)
        ref = self.dllm_sched.alpha_derivative(TIMESTEPS_TENSOR)
        torch.testing.assert_close(meg, ref, atol=TOLERANCE, rtol=TOLERANCE)

    def test_weight_tensor(self):
        meg = self.megatron_sched.weight(TIMESTEPS_TENSOR)
        ref = self.dllm_sched.weight(TIMESTEPS_TENSOR)
        torch.testing.assert_close(meg, ref, atol=TOLERANCE, rtol=TOLERANCE)

    def test_boundary_alpha_0(self):
        """alpha(0) should be ~1 (no masking)."""
        assert abs(self.megatron_sched.alpha(0.0) - 1.0) < TOLERANCE

    def test_boundary_alpha_1(self):
        """alpha(1) should be 0 (full masking)."""
        assert abs(self.megatron_sched.alpha(1.0) - 0.0) < TOLERANCE

    def test_monotonically_decreasing(self):
        """alpha(t) should be monotonically decreasing."""
        t = torch.linspace(0, 1, 100)
        alphas = self.megatron_sched.alpha(t)
        diffs = alphas[1:] - alphas[:-1]
        assert torch.all(diffs <= 0), "alpha(t) is not monotonically decreasing"


class TestAlphaSchedulerRegistry:
    """Test scheduler registry and factory."""

    def test_get_linear(self):
        sched = get_alpha_scheduler("LinearAlphaScheduler")
        assert isinstance(sched, LinearAlphaScheduler)

    def test_get_cosine(self):
        sched = get_alpha_scheduler("CosineAlphaScheduler")
        assert isinstance(sched, CosineAlphaScheduler)

    def test_case_insensitive(self):
        sched = get_alpha_scheduler("linearalphascheduler")
        assert isinstance(sched, LinearAlphaScheduler)

    def test_unknown_raises(self):
        with pytest.raises(ValueError, match="Unknown scheduler"):
            get_alpha_scheduler("NonexistentScheduler")


class TestAlphaSchedulerDeviceConsistency:
    """Test that schedulers produce same results on different devices."""

    def test_cpu_consistency(self):
        sched = LinearAlphaScheduler()
        t_cpu = torch.tensor([0.1, 0.5, 0.9])
        alpha_cpu = sched.alpha(t_cpu)
        weight_cpu = sched.weight(t_cpu)

        # Verify fp32 precision
        assert alpha_cpu.dtype == torch.float32
        assert weight_cpu.dtype == torch.float32

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
    def test_cpu_gpu_match(self):
        sched = CosineAlphaScheduler()
        t_cpu = torch.tensor([0.1, 0.5, 0.9])
        t_gpu = t_cpu.cuda()

        alpha_cpu = sched.alpha(t_cpu)
        alpha_gpu = sched.alpha(t_gpu)

        torch.testing.assert_close(alpha_cpu, alpha_gpu.cpu(), atol=TOLERANCE, rtol=TOLERANCE)


class TestDiffusionTimestepSampling:
    """Test timestep sampling matches dllm's MDLMTrainer pattern."""

    def test_timestep_range(self):
        """Verify t ~ U[epsilon, 1) produces values in correct range."""
        time_epsilon = 1e-3
        b = 1000
        torch.manual_seed(42)
        t = time_epsilon + (1 - time_epsilon) * torch.rand(b)
        assert t.min() >= time_epsilon
        assert t.max() < 1.0

    def test_masking_rate_from_scheduler(self):
        """Verify p_mask = 1 - alpha(t) matches dllm."""
        sched = LinearAlphaScheduler()
        dllm_sched = DllmLinearAlphaScheduler()

        t = torch.tensor([0.1, 0.5, 0.9])
        p_mask_meg = 1.0 - sched(t)
        p_mask_dllm = 1.0 - dllm_sched(t)
        torch.testing.assert_close(p_mask_meg, p_mask_dllm, atol=TOLERANCE, rtol=TOLERANCE)

    def test_stochastic_masking_pattern(self):
        """Verify masking pattern generation matches dllm's approach."""
        sched = LinearAlphaScheduler()
        b, l = 2, 8
        time_epsilon = 1e-3

        torch.manual_seed(42)
        t = time_epsilon + (1 - time_epsilon) * torch.rand(b)
        p_mask = 1.0 - sched(t).unsqueeze(1).expand(b, l)

        torch.manual_seed(123)
        masked_mask = torch.rand((b, l)) < p_mask

        # Verify mask properties
        assert masked_mask.dtype == torch.bool
        assert masked_mask.shape == (b, l)
        # Higher t should mask more tokens
        if t[0] > t[1]:
            assert masked_mask[0].sum() >= masked_mask[1].sum() - 2  # Allow some variance

    def test_loss_weight_computation(self):
        """Verify loss weight computation matches dllm exactly."""
        sched = LinearAlphaScheduler()
        dllm_sched = DllmLinearAlphaScheduler()

        b, l = 4, 16
        t = torch.tensor([0.1, 0.3, 0.5, 0.9])

        # Megatron: loss_weights = scheduler.weight(t).unsqueeze(1).repeat(1, l)
        meg_weights = sched.weight(t).unsqueeze(1).repeat(1, l)

        # dllm: same formula
        dllm_weights = dllm_sched.weight(t).unsqueeze(1).repeat(1, l)

        torch.testing.assert_close(meg_weights, dllm_weights, atol=TOLERANCE, rtol=TOLERANCE)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
