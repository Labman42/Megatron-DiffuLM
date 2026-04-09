# Copyright (c) 2025, NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""
Alpha schedulers for masked diffusion language models.

Defines the masking rate alpha(t) as a function of diffusion time t in [0, 1].
All computations are done in float32 for numerical precision, matching dllm reference.

References:
    - Simple and Effective Masked Diffusion Language Models (https://arxiv.org/abs/2406.07524)
    - Large Language Diffusion Models (https://arxiv.org/abs/2502.09992)
"""

import math
from typing import ClassVar, Union

import torch

Number = Union[float, torch.Tensor]


class BaseAlphaScheduler:
    """Base class for alpha schedulers in diffusion language models.

    Alpha schedulers define the masking rate alpha(t) as a function of diffusion time t in [0,1].
    Subclasses are automatically registered and can be instantiated by name.
    """

    _registry: ClassVar[dict] = {}

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        BaseAlphaScheduler._registry[cls.__name__] = cls
        BaseAlphaScheduler._registry[cls.__name__.lower()] = cls

    def __call__(self, t: Number) -> Number:
        return self.alpha(t)

    def alpha(self, t: Number) -> Number:
        """Compute alpha(t) for timestep t in [0, 1]."""
        t_tensor = torch.as_tensor(
            t,
            dtype=torch.float32,
            device=t.device if isinstance(t, torch.Tensor) else None,
        )
        assert torch.all((0.0 <= t_tensor) & (t_tensor <= 1.0)), f"t={t} not in [0,1]"
        out = self._alpha(t_tensor)
        return out.item() if isinstance(t, float) else out

    def alpha_derivative(self, t: Number) -> Number:
        """Compute d(alpha)/dt for timestep t in [0, 1]."""
        t_tensor = torch.as_tensor(
            t,
            dtype=torch.float32,
            device=t.device if isinstance(t, torch.Tensor) else None,
        )
        assert torch.all((0.0 <= t_tensor) & (t_tensor <= 1.0)), f"t={t} not in [0,1]"
        out = self._alpha_derivative(t_tensor)
        return out.item() if isinstance(t, float) else out

    def weight(self, t: Number) -> Number:
        """Compute loss weight w(t) = -alpha'(t) / (1 - alpha(t) + 1e-6)."""
        return -self.alpha_derivative(t) / (1 - self.alpha(t) + 1e-6)

    def _alpha(self, t: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    def _alpha_derivative(self, t: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError


class LinearAlphaScheduler(BaseAlphaScheduler):
    """Linear alpha scheduler: alpha(t) = 1 - t."""

    def _alpha(self, t: torch.Tensor) -> torch.Tensor:
        return 1 - t

    def _alpha_derivative(self, t: torch.Tensor) -> torch.Tensor:
        return -torch.ones_like(t)


class CosineAlphaScheduler(BaseAlphaScheduler):
    """Cosine alpha scheduler: alpha(t) = 1 - cos(pi/2 * (1 - t))."""

    def _alpha(self, t: torch.Tensor) -> torch.Tensor:
        return 1 - torch.cos((math.pi / 2) * (1 - t))

    def _alpha_derivative(self, t: torch.Tensor) -> torch.Tensor:
        return -(math.pi / 2) * torch.sin((math.pi / 2) * (1 - t))


def get_alpha_scheduler(name: str) -> BaseAlphaScheduler:
    """Instantiate an alpha scheduler by name (case-insensitive)."""
    cls = BaseAlphaScheduler._registry.get(name) or BaseAlphaScheduler._registry.get(name.lower())
    if cls is None:
        available = sorted(k for k in BaseAlphaScheduler._registry if k[0].isupper())
        raise ValueError(f"Unknown scheduler '{name}'. Available: {available}")
    return cls()
