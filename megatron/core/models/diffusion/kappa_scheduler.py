# Copyright (c) 2025, NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""
Kappa schedulers for EditFlow diffusion language models.

Defines the interpolation schedule kappa(t) as a function of diffusion time t in [0, 1].
All computations are done in float32 for numerical precision, matching dllm reference.

References:
    - dllm/core/schedulers/kappa.py
"""

import math
from typing import Any, ClassVar, Union

import torch

Number = Union[float, torch.Tensor]


class BaseKappaScheduler:
    """Base class for kappa schedulers in EditFlow diffusion language models.

    Kappa schedulers define the interpolation schedule kappa(t) as a function of
    diffusion time t in [0, 1]. Unlike alpha schedulers (which control masking rates),
    kappa controls the interpolation between source and target in edit flow models.
    Subclasses are automatically registered and can be instantiated by name.
    """

    _registry: ClassVar[dict] = {}

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        BaseKappaScheduler._registry[cls.__name__] = cls
        BaseKappaScheduler._registry[cls.__name__.lower()] = cls

    def __call__(self, t: Number) -> Number:
        return self.kappa(t)

    def kappa(self, t: Number) -> Number:
        """Compute kappa(t) for timestep t in [0, 1]."""
        t_tensor = torch.as_tensor(
            t,
            dtype=torch.float32,
            device=t.device if isinstance(t, torch.Tensor) else None,
        )
        assert torch.all((0.0 <= t_tensor) & (t_tensor <= 1.0)), f"t={t} not in [0,1]"
        out = self._kappa(t_tensor)
        return out.item() if isinstance(t, float) else out

    def kappa_derivative(self, t: Number) -> Number:
        """Compute d(kappa)/dt for timestep t in [0, 1]."""
        t_tensor = torch.as_tensor(
            t,
            dtype=torch.float32,
            device=t.device if isinstance(t, torch.Tensor) else None,
        )
        assert torch.all((0.0 <= t_tensor) & (t_tensor <= 1.0)), f"t={t} not in [0,1]"
        out = self._kappa_derivative(t_tensor)
        return out.item() if isinstance(t, float) else out

    def weight(self, t: Number) -> Number:
        """Compute loss weight w(t) = kappa'(t) / (1 - kappa(t) + 1e-6)."""
        return self.kappa_derivative(t) / (1 - self.kappa(t) + 1e-6)

    def _kappa(self, t: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    def _kappa_derivative(self, t: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError


class CubicKappaScheduler(BaseKappaScheduler):
    """Cubic kappa scheduler: kappa(t) = (a+1)t^3 - (a+b+1)t^2 + (b+1)t.

    Args:
        a: Cubic coefficient parameter (default: 1.0).
        b: Quadratic coefficient parameter (default: 1.0).
    """

    def __init__(self, a: float = 1.0, b: float = 1.0):
        self.a = a
        self.b = b

    def _kappa(self, t: torch.Tensor) -> torch.Tensor:
        # kappa(t) = (a+1) t^3 - (a+b+1) t^2 + (b+1) t
        return (self.a + 1) * (t**3) - (self.a + self.b + 1) * (t**2) + (self.b + 1) * t

    def _kappa_derivative(self, t: torch.Tensor) -> torch.Tensor:
        # kappa'(t) = 3(a+1) t^2 - 2(a+b+1) t + (b+1)
        return 3 * (self.a + 1) * (t**2) - 2 * (self.a + self.b + 1) * t + (self.b + 1)


class LinearKappaScheduler(CubicKappaScheduler):
    """Linear kappa scheduler: kappa(t) = t.

    Special case of CubicKappaScheduler with a=-1, b=0.
    """

    def __init__(self):
        super().__init__(a=-1.0, b=0.0)


class CosineKappaScheduler(BaseKappaScheduler):
    """Cosine kappa scheduler: kappa(t) = 1 - cos(pi/2 * t)."""

    def _kappa(self, t: torch.Tensor) -> torch.Tensor:
        return 1.0 - torch.cos(0.5 * math.pi * t)

    def _kappa_derivative(self, t: torch.Tensor) -> torch.Tensor:
        return 0.5 * math.pi * torch.sin(0.5 * math.pi * t)


def get_kappa_scheduler_class(name: str) -> type:
    """Return the kappa scheduler class by name (case-insensitive)."""
    cls = BaseKappaScheduler._registry.get(name) or BaseKappaScheduler._registry.get(
        name.lower()
    )
    if cls is None:
        available = sorted(k for k in BaseKappaScheduler._registry if k[0].isupper())
        raise ValueError(f"Unknown scheduler '{name}'. Available: {available}")
    return cls


def make_kappa_scheduler(name: str, **kwargs: Any) -> BaseKappaScheduler:
    """Instantiate a kappa scheduler by name with optional kwargs."""
    cls = get_kappa_scheduler_class(name)
    return cls(**kwargs)
