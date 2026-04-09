"""Standalone kappa scheduler verification — no megatron package init required."""
import importlib.util
import math
import sys

import torch

spec = importlib.util.spec_from_file_location(
    "kappa_scheduler",
    "/mnt/shared-storage-user/liudawei/home/Megatron-LM/megatron/core/models/diffusion/kappa_scheduler.py",
)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)

LinearKappaScheduler = mod.LinearKappaScheduler
CubicKappaScheduler = mod.CubicKappaScheduler
CosineKappaScheduler = mod.CosineKappaScheduler
get_kappa_scheduler_class = mod.get_kappa_scheduler_class
make_kappa_scheduler = mod.make_kappa_scheduler

TIMESTEPS_TENSOR = torch.tensor([0.001, 0.1, 0.25, 0.5, 0.75, 0.9, 0.999])
TOLERANCE = 1e-6
errors = []


# ---- dllm reference implementations (inline) ----
def dllm_linear_kappa(t):
    t = torch.as_tensor(t, dtype=torch.float32)
    a, b = -1.0, 0.0
    return (a + 1) * (t**3) - (a + b + 1) * (t**2) + (b + 1) * t


def dllm_cubic_kappa(t, a=1.0, b=1.0):
    t = torch.as_tensor(t, dtype=torch.float32)
    return (a + 1) * (t**3) - (a + b + 1) * (t**2) + (b + 1) * t


def dllm_cubic_deriv(t, a=1.0, b=1.0):
    t = torch.as_tensor(t, dtype=torch.float32)
    return 3 * (a + 1) * (t**2) - 2 * (a + b + 1) * t + (b + 1)


def dllm_cosine_kappa(t):
    t = torch.as_tensor(t, dtype=torch.float32)
    return 1.0 - torch.cos(0.5 * math.pi * t)


def dllm_cosine_deriv(t):
    t = torch.as_tensor(t, dtype=torch.float32)
    return 0.5 * math.pi * torch.sin(0.5 * math.pi * t)


def dllm_weight(kappa_val, kappa_deriv_val):
    return kappa_deriv_val / (1 - kappa_val + 1e-6)


def check(name, got, expected, tol=TOLERANCE):
    if isinstance(got, torch.Tensor):
        diff = (got - expected).abs().max().item()
    else:
        diff = abs(got - expected)
    status = "PASS" if diff <= tol else "FAIL"
    if status == "FAIL":
        errors.append(f"{name}: diff={diff}")
    print(f"  [{status}] {name} (max_diff={diff:.2e})")


print("=== LinearKappaScheduler ===")
lin = LinearKappaScheduler()
check("kappa tensor vs dllm", lin.kappa(TIMESTEPS_TENSOR), dllm_linear_kappa(TIMESTEPS_TENSOR))
check("kappa_derivative=1", lin.kappa_derivative(TIMESTEPS_TENSOR), torch.ones_like(TIMESTEPS_TENSOR))
ref_w = dllm_weight(dllm_linear_kappa(TIMESTEPS_TENSOR), torch.ones_like(TIMESTEPS_TENSOR))
check("weight tensor vs dllm", lin.weight(TIMESTEPS_TENSOR), ref_w)
check("kappa(0.5)=0.5", lin.kappa(0.5), 0.5)
check("kappa(0)=0", lin.kappa(0.0), 0.0)
check("kappa(1)=1", lin.kappa(1.0), 1.0)
check("callable==kappa", lin(TIMESTEPS_TENSOR), lin.kappa(TIMESTEPS_TENSOR), tol=0)

print("=== CubicKappaScheduler (a=1, b=1) ===")
cub = CubicKappaScheduler(a=1.0, b=1.0)
check("kappa tensor vs dllm", cub.kappa(TIMESTEPS_TENSOR), dllm_cubic_kappa(TIMESTEPS_TENSOR))
check("kappa_deriv tensor vs dllm", cub.kappa_derivative(TIMESTEPS_TENSOR), dllm_cubic_deriv(TIMESTEPS_TENSOR))
ref_w = dllm_weight(dllm_cubic_kappa(TIMESTEPS_TENSOR), dllm_cubic_deriv(TIMESTEPS_TENSOR))
check("weight tensor vs dllm", cub.weight(TIMESTEPS_TENSOR), ref_w)
check("kappa(0)=0", cub.kappa(0.0), 0.0)
check("kappa(1)=1", cub.kappa(1.0), 1.0)
check("callable==kappa", cub(TIMESTEPS_TENSOR), cub.kappa(TIMESTEPS_TENSOR), tol=0)

print("=== CubicKappaScheduler (a=2, b=0.5) ===")
cub2 = CubicKappaScheduler(a=2.0, b=0.5)
check("kappa tensor vs dllm", cub2.kappa(TIMESTEPS_TENSOR), dllm_cubic_kappa(TIMESTEPS_TENSOR, a=2.0, b=0.5))
check("kappa_deriv vs dllm", cub2.kappa_derivative(TIMESTEPS_TENSOR), dllm_cubic_deriv(TIMESTEPS_TENSOR, a=2.0, b=0.5))

print("=== CosineKappaScheduler ===")
cos = CosineKappaScheduler()
check("kappa tensor vs dllm", cos.kappa(TIMESTEPS_TENSOR), dllm_cosine_kappa(TIMESTEPS_TENSOR))
check("kappa_deriv tensor vs dllm", cos.kappa_derivative(TIMESTEPS_TENSOR), dllm_cosine_deriv(TIMESTEPS_TENSOR))
ref_w = dllm_weight(dllm_cosine_kappa(TIMESTEPS_TENSOR), dllm_cosine_deriv(TIMESTEPS_TENSOR))
check("weight tensor vs dllm", cos.weight(TIMESTEPS_TENSOR), ref_w)
check("kappa(0)=0", cos.kappa(0.0), 0.0)
check("kappa(1)=1", cos.kappa(1.0), 1.0)
expected_half = 1.0 - math.cos(math.pi / 4)
check("kappa(0.5)=1-cos(pi/4)", cos.kappa(0.5), expected_half)
check("callable==kappa", cos(TIMESTEPS_TENSOR), cos.kappa(TIMESTEPS_TENSOR), tol=0)

print("=== Factory ===")
assert get_kappa_scheduler_class("LinearKappaScheduler") is LinearKappaScheduler
print("  [PASS] get_kappa_scheduler_class LinearKappaScheduler")
assert get_kappa_scheduler_class("linearkappscheduler".replace("kapp", "kappa")) is LinearKappaScheduler
print("  [PASS] case-insensitive lookup")
assert get_kappa_scheduler_class("CosineKappaScheduler") is CosineKappaScheduler
print("  [PASS] get_kappa_scheduler_class CosineKappaScheduler")
sched = make_kappa_scheduler("CubicKappaScheduler", a=2.0, b=0.5)
assert isinstance(sched, CubicKappaScheduler) and sched.a == 2.0 and sched.b == 0.5
print("  [PASS] make_kappa_scheduler CubicKappaScheduler with kwargs")
try:
    get_kappa_scheduler_class("NonexistentScheduler")
    errors.append("should have raised ValueError for unknown scheduler")
    print("  [FAIL] missing ValueError for unknown scheduler")
except ValueError:
    print("  [PASS] ValueError for unknown scheduler")

print("=== Linear is special case of Cubic(a=-1, b=0) ===")
lin_via_cubic = CubicKappaScheduler(a=-1.0, b=0.0)
check("kappa matches", lin.kappa(TIMESTEPS_TENSOR), lin_via_cubic.kappa(TIMESTEPS_TENSOR))
check("deriv matches", lin.kappa_derivative(TIMESTEPS_TENSOR), lin_via_cubic.kappa_derivative(TIMESTEPS_TENSOR))

print("=== dtype is float32 ===")
t_cpu = torch.tensor([0.1, 0.5, 0.9])
assert lin.kappa(t_cpu).dtype == torch.float32
assert cos.kappa(t_cpu).dtype == torch.float32
print("  [PASS] float32 dtype")

print()
if errors:
    print(f"FAILED: {len(errors)} error(s):")
    for e in errors:
        print(f"  - {e}")
    sys.exit(1)
else:
    print("All tests PASSED")
