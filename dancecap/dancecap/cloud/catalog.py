"""What the router knows about GPUs that is not in a live catalog: memory, compute capability, a rough speed factor, and the
Colab accelerators with their compute-unit rates.

Speed factors are throughput relative to an RTX 4090 (= 1.0) for our workloads (SAM 2.1 / SAM 3.1 video propagation, HMR,
MAMMA fits). They are estimates from the farm drills and E-series runs (4090 vs A100-SXM: SAM 3D Body 0.355 s vs 2.0 s per
person-frame, MAMMA fit 2.4x) plus public FP16 throughput ratios for the cards never measured here; override them in
work/cloud/config.json ("speed": {...}) once a run measures one.

Colab compute-unit rates (units per hour): C. McCormick, "Colab GPUs Features & Pricing", updated 2026-03-10
(https://mccormickml.com/2024/04/23/colab-gpus-features-and-pricing/): T4 1.19, L4 1.71, A100-40 5.40, A100-80 7.52,
G4 (RTX PRO 6000 Blackwell, ~96 GB) 8.71; H100 not measured there (11.0 here is a guess, flagged). Rates move with demand;
`colab usage` prints the live rate of a running session and the router records it (colab_provider.record_rate).
"""
from __future__ import annotations

# Runpod gpuId -> (VRAM GB, compute capability, speed vs 4090)
GPUS: dict[str, tuple[float, float, float]] = {
    "NVIDIA GeForce RTX 4090": (24, 8.9, 1.00),
    "NVIDIA L40S": (48, 8.9, 0.95),
    "NVIDIA RTX 6000 Ada Generation": (48, 8.9, 0.90),
    "NVIDIA L40": (48, 8.9, 0.80),
    "NVIDIA H100 80GB HBM3": (80, 9.0, 1.20),
    "NVIDIA H100 NVL": (94, 9.0, 1.15),
    "NVIDIA H100 PCIe": (80, 9.0, 1.00),
    "NVIDIA A100-SXM4-80GB": (80, 8.0, 0.70),
    "NVIDIA A100 80GB PCIe": (80, 8.0, 0.65),
    "NVIDIA A40": (48, 8.6, 0.50),
    "NVIDIA RTX A6000": (48, 8.6, 0.50),
    "NVIDIA GeForce RTX 3090": (24, 8.6, 0.60),
    "NVIDIA RTX A5000": (24, 8.6, 0.45),
    "NVIDIA RTX 4000 Ada Generation": (20, 8.9, 0.40),
    "NVIDIA RTX 2000 Ada Generation": (16, 8.9, 0.25),
    "NVIDIA L4": (24, 8.9, 0.35),
}


# Colab accelerator name (as `colab new --gpu` takes it, plus the high-mem shape) -> spec
COLAB = {
    # key: (cli gpu, high_mem, VRAM GB usable, compute capability, speed vs 4090, compute units per hour, premium)
    "T4": ("T4", False, 15.0, 7.5, 0.20, 1.19, False),
    "L4": ("L4", False, 22.5, 8.9, 0.35, 1.71, False),
    "A100-40": ("A100", False, 40.0, 8.0, 0.70, 5.40, False),
    "A100-80": ("A100", True, 80.0, 8.0, 0.70, 7.52, False),
    # G4 is selectable on the owner's AI Pro account (Change runtime type, checked in the browser 2026-11-26: CPU, T4, L4,
    # A100, G4, TPUs enabled; only H100 greyed out as premium). "Premium GPU access" (AI Ultra) is the H100 only here.
    "G4": ("G4", False, 96.0, 12.0, 1.10, 8.71, False),
    "H100": ("H100", False, 80.0, 9.0, 1.20, 11.0, True),
}

COLAB_UNIT_USD = 0.10          # Pay As You Go: $9.99 per 100 units (only used when the owner values units at list price)
AI_PRO_UNITS_PER_MONTH = 200   # one.google.com/about/google-ai-plans: "200 compute units per month" (AI Pro)


def spec(gpu: str) -> tuple[float, float, float] | None:
    return GPUS.get(gpu)


def speed(gpu: str, overrides: dict | None = None) -> float:
    if overrides and gpu in overrides:
        return float(overrides[gpu])
    s = GPUS.get(gpu)
    return s[2] if s else 0.5
