# Copyright (c) 2025, NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""
Utilities for EditFlow training in Megatron-LM.

Ported from dllm/dllm/pipelines/editflow/trainer.py and utils.py.
Provides sequence alignment, edit computation, kappa-mixing, and kappa schedulers.
"""

import math
from dataclasses import dataclass
from typing import ClassVar, List, Optional, Tuple

import torch

BLANK = -1  # sentinel for alignment gaps


# ---------------------------------------------------------------------------
# Needleman–Wunsch alignment
# ---------------------------------------------------------------------------

def align_with_blanks(
    x0: List[int],
    x1: List[int],
    sub_cost: int = 1,
    gap_cost: int = 1,
) -> dict:
    """Needleman–Wunsch global alignment of two integer sequences.

    Uses match cost=0, substitution cost=sub_cost, gap cost=gap_cost.
    Returns aligned sequences (z0, z1) of equal length; BLANK=-1 marks gaps.

    Args:
        x0: Source token list.
        x1: Target token list.
        sub_cost: Cost for substitution (mismatch).
        gap_cost: Cost for gap (insertion/deletion).

    Returns:
        dict with keys 'z0' and 'z1', each a list of ints (BLANK=-1 for gaps).
    """
    n, m = len(x0), len(x1)
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    ptr = [[None] * (m + 1) for _ in range(n + 1)]

    for i in range(1, n + 1):
        dp[i][0] = i * gap_cost
        ptr[i][0] = "up"
    for j in range(1, m + 1):
        dp[0][j] = j * gap_cost
        ptr[0][j] = "left"

    for i in range(1, n + 1):
        for j in range(1, m + 1):
            cost_diag = dp[i - 1][j - 1] + (0 if x0[i - 1] == x1[j - 1] else sub_cost)
            cost_up = dp[i - 1][j] + gap_cost
            cost_left = dp[i][j - 1] + gap_cost
            best = min(cost_diag, cost_up, cost_left)
            dp[i][j] = best
            if best == cost_diag:
                ptr[i][j] = "diag"
            elif best == cost_up:
                ptr[i][j] = "up"
            else:
                ptr[i][j] = "left"

    z0, z1 = [], []
    i, j = n, m
    while i > 0 or j > 0:
        p = ptr[i][j]
        if p == "diag":
            z0.append(x0[i - 1])
            z1.append(x1[j - 1])
            i -= 1
            j -= 1
        elif p == "up":
            z0.append(x0[i - 1])
            z1.append(BLANK)
            i -= 1
        else:  # "left"
            z0.append(BLANK)
            z1.append(x1[j - 1])
            j -= 1

    z0.reverse()
    z1.reverse()
    return dict(z0=z0, z1=z1)


def strip_blanks(z: List[int]) -> List[int]:
    """Remove BLANK=-1 sentinels from an aligned sequence (preserves BOS)."""
    return [t for t in z if t != BLANK]


# ---------------------------------------------------------------------------
# Edit dataclass and remaining-edit computation
# ---------------------------------------------------------------------------

@dataclass
class Edit:
    kind: str             # "SUB" | "DEL" | "INS"
    pos: int              # position in the blank-stripped z_t
    token: Optional[int]  # target token for SUB/INS; None for DEL


def build_remaining_edits(zt: List[int], z1: List[int]) -> List[Edit]:
    """Compute edits still needed to turn z_t into z_1.

    Both zt and z1 are aligned sequences (may contain BLANK=-1).
    Positions are expressed in the blank-stripped z_t coordinate system.

    Args:
        zt: Current intermediate aligned sequence (may contain BLANK).
        z1: Target aligned sequence (may contain BLANK).

    Returns:
        List of Edit objects (SUB/DEL/INS).
    """
    edits: List[Edit] = []

    def count_nonblank_prefix(z: List[int], j: int) -> int:
        c = 0
        for k in range(j):
            if z[k] != BLANK:
                c += 1
        return c

    for j, (a, b) in enumerate(zip(zt, z1)):
        if a == b:
            continue
        nb = count_nonblank_prefix(zt, j)

        if a == BLANK and b != BLANK:
            # INS after position (nb-1); BOS insert: nb=1 -> gap=0
            gap = max(nb - 1, 0)
            edits.append(Edit("INS", gap, b))
        elif a != BLANK and b == BLANK:
            # DEL token at position nb in stripped z_t
            edits.append(Edit("DEL", nb, None))
        else:
            # SUB token at position nb in stripped z_t
            edits.append(Edit("SUB", nb, b))

    return edits


# ---------------------------------------------------------------------------
# κ-mixing: create intermediate z_t from z0 and z1
# ---------------------------------------------------------------------------

def kappa_mix(z0: List[int], z1: List[int], kappa_t: float) -> List[int]:
    """Create intermediate z_t by per-column Bernoulli(κ_t) mixing.

    For each aligned column j, chooses z1[j] with probability kappa_t,
    else z0[j]. BOS is identical in both so it is always preserved.

    Args:
        z0: Source aligned sequence.
        z1: Target aligned sequence.
        kappa_t: Scalar κ(t) value in [0, 1].

    Returns:
        Intermediate aligned sequence z_t (same length as z0/z1).
    """
    choose_target = torch.rand(len(z0)) < kappa_t
    return [b if choose_target[j] else a for j, (a, b) in enumerate(zip(z0, z1))]


# ---------------------------------------------------------------------------
# Padding utility
# ---------------------------------------------------------------------------

def pad_1d(
    batch_lists: List[List[int]],
    pad_val: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Pad a list of variable-length integer lists to a [B, Lmax] tensor.

    Args:
        batch_lists: List of token-id lists.
        pad_val: Value used for padding.

    Returns:
        out:  [B, Lmax] int64 tensor.
        mask: [B, Lmax] int64 tensor (1=real, 0=pad).
    """
    B = len(batch_lists)
    Lmax = max((len(x) for x in batch_lists), default=0)
    out = torch.full((B, Lmax), pad_val, dtype=torch.long)
    mask = torch.zeros((B, Lmax), dtype=torch.long)
    for b, x in enumerate(batch_lists):
        if x:
            L = len(x)
            out[b, :L] = torch.tensor(x, dtype=torch.long)
            mask[b, :L] = 1
    return out, mask


# ---------------------------------------------------------------------------
# Kappa schedulers (self-contained; no dllm dependency)
# ---------------------------------------------------------------------------

class BaseKappaScheduler:
    """Base class for κ(t) schedulers.  w(t) = κ'(t) / (1 - κ(t) + ε)."""

    def kappa(self, t: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    def kappa_derivative(self, t: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    def weight(self, t: torch.Tensor) -> torch.Tensor:
        """Loss weight w(t) = κ'(t) / (1 - κ(t) + ε)."""
        return self.kappa_derivative(t) / (1.0 - self.kappa(t) + 1e-6)


class LinearKappaScheduler(BaseKappaScheduler):
    """κ(t) = t.  Corresponds to CubicKappaScheduler(a=-1, b=0)."""

    def kappa(self, t: torch.Tensor) -> torch.Tensor:
        return t.float()

    def kappa_derivative(self, t: torch.Tensor) -> torch.Tensor:
        return torch.ones_like(t, dtype=torch.float32)


class CubicKappaScheduler(BaseKappaScheduler):
    """κ(t) = (a+1)t^3 - (a+b+1)t^2 + (b+1)t."""

    def __init__(self, a: float = 1.0, b: float = 1.0) -> None:
        self.a = a
        self.b = b

    def kappa(self, t: torch.Tensor) -> torch.Tensor:
        t = t.float()
        return (self.a + 1) * t ** 3 - (self.a + self.b + 1) * t ** 2 + (self.b + 1) * t

    def kappa_derivative(self, t: torch.Tensor) -> torch.Tensor:
        t = t.float()
        return (
            3 * (self.a + 1) * t ** 2
            - 2 * (self.a + self.b + 1) * t
            + (self.b + 1)
        )


class CosineKappaScheduler(BaseKappaScheduler):
    """κ(t) = 1 - cos(π/2 · t)."""

    def kappa(self, t: torch.Tensor) -> torch.Tensor:
        return 1.0 - torch.cos(0.5 * math.pi * t.float())

    def kappa_derivative(self, t: torch.Tensor) -> torch.Tensor:
        return 0.5 * math.pi * torch.sin(0.5 * math.pi * t.float())


_KAPPA_SCHEDULER_REGISTRY = {
    "linear": LinearKappaScheduler,
    "linearkappascheduler": LinearKappaScheduler,
    "cubic": CubicKappaScheduler,
    "cubickappascheduler": CubicKappaScheduler,
    "cosine": CosineKappaScheduler,
    "cosinekappascheduler": CosineKappaScheduler,
}


def get_kappa_scheduler(name: str) -> BaseKappaScheduler:
    """Instantiate a kappa scheduler by name (case-insensitive).

    Accepted names: 'linear', 'LinearKappaScheduler',
                    'cubic', 'CubicKappaScheduler',
                    'cosine', 'CosineKappaScheduler'.
    """
    cls = _KAPPA_SCHEDULER_REGISTRY.get(name.lower())
    if cls is None:
        raise ValueError(
            f"Unknown kappa scheduler '{name}'. "
            "Available: linear (LinearKappaScheduler), "
            "cubic (CubicKappaScheduler), "
            "cosine (CosineKappaScheduler)."
        )
    return cls()
