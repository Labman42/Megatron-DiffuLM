# Copyright (c) 2025, NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""
Precision comparison tests for EditFlow kappa schedulers.

Validates that Megatron-LM's kappa scheduler implementations produce
identical results to the dllm reference implementation.

Tolerance: < 1e-6 relative error for all values.
"""

import math

import pytest
import torch


# ---- Megatron-LM implementation ----
from megatron.core.models.diffusion.kappa_scheduler import (
    BaseKappaScheduler,
    CosineKappaScheduler,
    CubicKappaScheduler,
    LinearKappaScheduler,
    get_kappa_scheduler_class,
    make_kappa_scheduler,
)


# ---- dllm reference (inline to avoid import dependency) ----
class DllmLinearKappaScheduler:
    """Reference: dllm/core/schedulers/kappa.py LinearKappaScheduler (a=-1, b=0)."""

    def kappa(self, t):
        t_tensor = torch.as_tensor(t, dtype=torch.float32)
        a, b = -1.0, 0.0
        return (a + 1) * (t_tensor**3) - (a + b + 1) * (t_tensor**2) + (b + 1) * t_tensor

    def kappa_derivative(self, t):
        t_tensor = torch.as_tensor(t, dtype=torch.float32)
        a, b = -1.0, 0.0
        return 3 * (a + 1) * (t_tensor**2) - 2 * (a + b + 1) * t_tensor + (b + 1)

    def weight(self, t):
        return self.kappa_derivative(t) / (1 - self.kappa(t) + 1e-6)

    def __call__(self, t):
        return self.kappa(t)


class DllmCubicKappaScheduler:
    """Reference: dllm/core/schedulers/kappa.py CubicKappaScheduler."""

    def __init__(self, a=1.0, b=1.0):
        self.a = a
        self.b = b

    def kappa(self, t):
        t_tensor = torch.as_tensor(t, dtype=torch.float32)
        return (
            (self.a + 1) * (t_tensor**3)
            - (self.a + self.b + 1) * (t_tensor**2)
            + (self.b + 1) * t_tensor
        )

    def kappa_derivative(self, t):
        t_tensor = torch.as_tensor(t, dtype=torch.float32)
        return (
            3 * (self.a + 1) * (t_tensor**2)
            - 2 * (self.a + self.b + 1) * t_tensor
            + (self.b + 1)
        )

    def weight(self, t):
        return self.kappa_derivative(t) / (1 - self.kappa(t) + 1e-6)

    def __call__(self, t):
        return self.kappa(t)


class DllmCosineKappaScheduler:
    """Reference: dllm/core/schedulers/kappa.py CosineKappaScheduler."""

    def kappa(self, t):
        t_tensor = torch.as_tensor(t, dtype=torch.float32)
        return 1.0 - torch.cos(0.5 * math.pi * t_tensor)

    def kappa_derivative(self, t):
        t_tensor = torch.as_tensor(t, dtype=torch.float32)
        return 0.5 * math.pi * torch.sin(0.5 * math.pi * t_tensor)

    def weight(self, t):
        return self.kappa_derivative(t) / (1 - self.kappa(t) + 1e-6)

    def __call__(self, t):
        return self.kappa(t)


# ---- Test fixtures ----
TIMESTEPS_SCALAR = [0.0, 0.001, 0.1, 0.25, 0.5, 0.75, 0.9, 0.999, 1.0]
TIMESTEPS_TENSOR = torch.tensor([0.001, 0.1, 0.25, 0.5, 0.75, 0.9, 0.999])
TOLERANCE = 1e-6


class TestLinearKappaScheduler:
    """Test LinearKappaScheduler matches dllm reference."""

    def setup_method(self):
        self.megatron_sched = LinearKappaScheduler()
        self.dllm_sched = DllmLinearKappaScheduler()

    def test_kappa_scalar(self):
        for t in TIMESTEPS_SCALAR:
            meg = self.megatron_sched.kappa(t)
            ref = self.dllm_sched.kappa(t).item()
            assert abs(meg - ref) < TOLERANCE, f"kappa({t}): megatron={meg}, dllm={ref}"

    def test_kappa_tensor(self):
        meg = self.megatron_sched.kappa(TIMESTEPS_TENSOR)
        ref = self.dllm_sched.kappa(TIMESTEPS_TENSOR)
        torch.testing.assert_close(meg, ref, atol=TOLERANCE, rtol=TOLERANCE)

    def test_kappa_derivative_tensor(self):
        meg = self.megatron_sched.kappa_derivative(TIMESTEPS_TENSOR)
        ref = self.dllm_sched.kappa_derivative(TIMESTEPS_TENSOR)
        torch.testing.assert_close(meg, ref, atol=TOLERANCE, rtol=TOLERANCE)

    def test_weight_tensor(self):
        meg = self.megatron_sched.weight(TIMESTEPS_TENSOR)
        ref = self.dllm_sched.weight(TIMESTEPS_TENSOR)
        torch.testing.assert_close(meg, ref, atol=TOLERANCE, rtol=TOLERANCE)

    def test_callable(self):
        """Test __call__ matches kappa()."""
        meg_call = self.megatron_sched(TIMESTEPS_TENSOR)
        meg_kappa = self.megatron_sched.kappa(TIMESTEPS_TENSOR)
        torch.testing.assert_close(meg_call, meg_kappa, atol=0, rtol=0)

    def test_kappa_known_values(self):
        """Linear scheduler kappa(t) = t."""
        t = torch.tensor([0.0, 0.25, 0.5, 0.75, 1.0])
        k = self.megatron_sched.kappa(t)
        torch.testing.assert_close(k, t, atol=TOLERANCE, rtol=TOLERANCE)

    def test_kappa_derivative_is_one(self):
        """Linear scheduler kappa'(t) = 1 everywhere."""
        k_prime = self.megatron_sched.kappa_derivative(TIMESTEPS_TENSOR)
        expected = torch.ones_like(TIMESTEPS_TENSOR)
        torch.testing.assert_close(k_prime, expected, atol=TOLERANCE, rtol=TOLERANCE)

    def test_boundary_kappa_0(self):
        """kappa(0) should be 0."""
        assert abs(self.megatron_sched.kappa(0.0) - 0.0) < TOLERANCE

    def test_boundary_kappa_1(self):
        """kappa(1) should be 1."""
        assert abs(self.megatron_sched.kappa(1.0) - 1.0) < TOLERANCE


class TestCubicKappaScheduler:
    """Test CubicKappaScheduler matches dllm reference."""

    def setup_method(self):
        self.megatron_sched = CubicKappaScheduler(a=1.0, b=1.0)
        self.dllm_sched = DllmCubicKappaScheduler(a=1.0, b=1.0)

    def test_kappa_scalar(self):
        for t in TIMESTEPS_SCALAR:
            meg = self.megatron_sched.kappa(t)
            ref = self.dllm_sched.kappa(t).item()
            assert abs(meg - ref) < TOLERANCE, f"kappa({t}): megatron={meg}, dllm={ref}"

    def test_kappa_tensor(self):
        meg = self.megatron_sched.kappa(TIMESTEPS_TENSOR)
        ref = self.dllm_sched.kappa(TIMESTEPS_TENSOR)
        torch.testing.assert_close(meg, ref, atol=TOLERANCE, rtol=TOLERANCE)

    def test_kappa_derivative_tensor(self):
        meg = self.megatron_sched.kappa_derivative(TIMESTEPS_TENSOR)
        ref = self.dllm_sched.kappa_derivative(TIMESTEPS_TENSOR)
        torch.testing.assert_close(meg, ref, atol=TOLERANCE, rtol=TOLERANCE)

    def test_weight_tensor(self):
        meg = self.megatron_sched.weight(TIMESTEPS_TENSOR)
        ref = self.dllm_sched.weight(TIMESTEPS_TENSOR)
        torch.testing.assert_close(meg, ref, atol=TOLERANCE, rtol=TOLERANCE)

    def test_callable(self):
        """Test __call__ matches kappa()."""
        meg_call = self.megatron_sched(TIMESTEPS_TENSOR)
        meg_kappa = self.megatron_sched.kappa(TIMESTEPS_TENSOR)
        torch.testing.assert_close(meg_call, meg_kappa, atol=0, rtol=0)

    def test_boundary_kappa_0(self):
        """kappa(0) should be 0."""
        assert abs(self.megatron_sched.kappa(0.0) - 0.0) < TOLERANCE

    def test_boundary_kappa_1(self):
        """kappa(1) should be 1."""
        assert abs(self.megatron_sched.kappa(1.0) - 1.0) < TOLERANCE

    def test_custom_ab_params(self):
        """Test with non-default a, b parameters."""
        megatron_sched = CubicKappaScheduler(a=2.0, b=0.5)
        dllm_sched = DllmCubicKappaScheduler(a=2.0, b=0.5)
        meg = megatron_sched.kappa(TIMESTEPS_TENSOR)
        ref = dllm_sched.kappa(TIMESTEPS_TENSOR)
        torch.testing.assert_close(meg, ref, atol=TOLERANCE, rtol=TOLERANCE)

    def test_monotonically_increasing(self):
        """kappa(t) with default a=1, b=1 should be monotonically increasing."""
        t = torch.linspace(0, 1, 100)
        kappas = self.megatron_sched.kappa(t)
        diffs = kappas[1:] - kappas[:-1]
        assert torch.all(diffs >= -TOLERANCE), "kappa(t) is not monotonically increasing"


class TestCosineKappaScheduler:
    """Test CosineKappaScheduler matches dllm reference."""

    def setup_method(self):
        self.megatron_sched = CosineKappaScheduler()
        self.dllm_sched = DllmCosineKappaScheduler()

    def test_kappa_scalar(self):
        for t in TIMESTEPS_SCALAR:
            meg = self.megatron_sched.kappa(t)
            ref = self.dllm_sched.kappa(t).item()
            assert abs(meg - ref) < TOLERANCE, f"kappa({t}): megatron={meg}, dllm={ref}"

    def test_kappa_tensor(self):
        meg = self.megatron_sched.kappa(TIMESTEPS_TENSOR)
        ref = self.dllm_sched.kappa(TIMESTEPS_TENSOR)
        torch.testing.assert_close(meg, ref, atol=TOLERANCE, rtol=TOLERANCE)

    def test_kappa_derivative_tensor(self):
        meg = self.megatron_sched.kappa_derivative(TIMESTEPS_TENSOR)
        ref = self.dllm_sched.kappa_derivative(TIMESTEPS_TENSOR)
        torch.testing.assert_close(meg, ref, atol=TOLERANCE, rtol=TOLERANCE)

    def test_weight_tensor(self):
        meg = self.megatron_sched.weight(TIMESTEPS_TENSOR)
        ref = self.dllm_sched.weight(TIMESTEPS_TENSOR)
        torch.testing.assert_close(meg, ref, atol=TOLERANCE, rtol=TOLERANCE)

    def test_callable(self):
        """Test __call__ matches kappa()."""
        meg_call = self.megatron_sched(TIMESTEPS_TENSOR)
        meg_kappa = self.megatron_sched.kappa(TIMESTEPS_TENSOR)
        torch.testing.assert_close(meg_call, meg_kappa, atol=0, rtol=0)

    def test_boundary_kappa_0(self):
        """kappa(0) should be 0."""
        assert abs(self.megatron_sched.kappa(0.0) - 0.0) < TOLERANCE

    def test_boundary_kappa_1(self):
        """kappa(1) should be 1."""
        assert abs(self.megatron_sched.kappa(1.0) - 1.0) < TOLERANCE

    def test_monotonically_increasing(self):
        """kappa(t) should be monotonically increasing."""
        t = torch.linspace(0, 1, 100)
        kappas = self.megatron_sched.kappa(t)
        diffs = kappas[1:] - kappas[:-1]
        assert torch.all(diffs >= -TOLERANCE), "kappa(t) is not monotonically increasing"

    def test_kappa_known_value_half(self):
        """kappa(0.5) = 1 - cos(pi/4) = 1 - sqrt(2)/2."""
        expected = 1.0 - math.cos(math.pi / 4)
        meg = self.megatron_sched.kappa(0.5)
        assert abs(meg - expected) < TOLERANCE, f"kappa(0.5): got {meg}, expected {expected}"


class TestKappaSchedulerRegistry:
    """Test scheduler registry and factory functions."""

    def test_get_linear_class(self):
        cls = get_kappa_scheduler_class("LinearKappaScheduler")
        assert cls is LinearKappaScheduler

    def test_get_cubic_class(self):
        cls = get_kappa_scheduler_class("CubicKappaScheduler")
        assert cls is CubicKappaScheduler

    def test_get_cosine_class(self):
        cls = get_kappa_scheduler_class("CosineKappaScheduler")
        assert cls is CosineKappaScheduler

    def test_case_insensitive(self):
        cls = get_kappa_scheduler_class("linearkappscheduler".replace("kapp", "kappa"))
        assert cls is LinearKappaScheduler

    def test_unknown_raises(self):
        with pytest.raises(ValueError, match="Unknown scheduler"):
            get_kappa_scheduler_class("NonexistentScheduler")

    def test_make_linear(self):
        sched = make_kappa_scheduler("LinearKappaScheduler")
        assert isinstance(sched, LinearKappaScheduler)

    def test_make_cubic_with_kwargs(self):
        sched = make_kappa_scheduler("CubicKappaScheduler", a=2.0, b=0.5)
        assert isinstance(sched, CubicKappaScheduler)
        assert sched.a == 2.0
        assert sched.b == 0.5

    def test_make_cosine(self):
        sched = make_kappa_scheduler("CosineKappaScheduler")
        assert isinstance(sched, CosineKappaScheduler)


class TestKappaSchedulerDeviceConsistency:
    """Test that schedulers produce same results on different devices."""

    def test_cpu_fp32_precision(self):
        sched = LinearKappaScheduler()
        t_cpu = torch.tensor([0.1, 0.5, 0.9])
        kappa_cpu = sched.kappa(t_cpu)
        weight_cpu = sched.weight(t_cpu)

        assert kappa_cpu.dtype == torch.float32
        assert weight_cpu.dtype == torch.float32

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
    def test_cpu_gpu_match(self):
        sched = CosineKappaScheduler()
        t_cpu = torch.tensor([0.1, 0.5, 0.9])
        t_gpu = t_cpu.cuda()

        kappa_cpu = sched.kappa(t_cpu)
        kappa_gpu = sched.kappa(t_gpu)

        torch.testing.assert_close(kappa_cpu, kappa_gpu.cpu(), atol=TOLERANCE, rtol=TOLERANCE)


class TestLinearIsSpecialCaseOfCubic:
    """Verify LinearKappaScheduler is consistent with CubicKappaScheduler(a=-1, b=0)."""

    def test_kappa_matches_cubic(self):
        linear = LinearKappaScheduler()
        cubic = CubicKappaScheduler(a=-1.0, b=0.0)
        meg_lin = linear.kappa(TIMESTEPS_TENSOR)
        meg_cub = cubic.kappa(TIMESTEPS_TENSOR)
        torch.testing.assert_close(meg_lin, meg_cub, atol=TOLERANCE, rtol=TOLERANCE)

    def test_derivative_matches_cubic(self):
        linear = LinearKappaScheduler()
        cubic = CubicKappaScheduler(a=-1.0, b=0.0)
        meg_lin = linear.kappa_derivative(TIMESTEPS_TENSOR)
        meg_cub = cubic.kappa_derivative(TIMESTEPS_TENSOR)
        torch.testing.assert_close(meg_lin, meg_cub, atol=TOLERANCE, rtol=TOLERANCE)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
