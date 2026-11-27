"""python -m dancecap.cloud status | plan [preset | --minutes ...] [--provider P] [--gpu G] | cache-refresh

Read-only: nothing here starts a pod or a Colab VM (sessions are opened by the job drivers through router.session)."""
from __future__ import annotations

import argparse
import dataclasses
import json

from . import cache as C
from .base import CloudJob, load_config
from .router import explain, make_providers, plan

# Typical jobs (estimates on an RTX 4090; refine from ledger rows as runs come in)
PRESETS = {
    # E5 arm A2: SAM 3.1 multiplex over one phone take (sm >= 8.0: forced flash attention; ~20 GB peak)
    "e5-sam31": CloudJob("e5-sam31", est_minutes=20, min_vram_gb=20, min_cc=8.0, setup_min_cold=14, setup_min_warm=3,
                         input_gb=0.6, output_gb=0.2, cache_keys=["env/e5-sam31.tar", "weights/sam3.1/sam3.1_multiplex.pt"]),
    # production masks: SAM 2.1-L with re-anchoring (runs on Turing in fp16, 11 GB fits)
    "sam21-masks": CloudJob("sam21-masks", est_minutes=25, min_vram_gb=11, min_cc=7.5, setup_min_cold=10,
                            setup_min_warm=2, input_gb=0.6, output_gb=0.2,
                            cache_keys=["env/sam21.tar", "weights/sam2.1/sam2.1_hiera_large.pt"]),
    # 8-phone check: SAM masks on 8 phone videos of one take
    "eight-phone": CloudJob("eight-phone", est_minutes=120, min_vram_gb=20, min_cc=8.0, setup_min_cold=14,
                            setup_min_warm=3, input_gb=5.0, output_gb=1.5,
                            cache_keys=["env/e5-sam31.tar", "weights/sam3.1/sam3.1_multiplex.pt"]),
    # MAMMA 3D fit on current torch 2.5.1 / cu124 wheelhouse (max_cc=9.0 excludes Blackwell G4 -> picks Colab A100)
    "mamma-fit": CloudJob("mamma-fit", est_minutes=30, min_vram_gb=20, min_cc=8.0, max_cc=9.0, setup_min_cold=14,
                          setup_min_warm=3, input_gb=0.6, output_gb=0.2,
                          cache_keys=["env/mamma.tar"]),
    # Dual-avatar kinematics / contact IK / PyMomentum / Mink refinement (modern CUDA/PyTorch, runs on Colab G4/A100/L4)
    "kinematics-ik": CloudJob("kinematics-ik", est_minutes=15, min_vram_gb=12, min_cc=7.5, setup_min_cold=8,
                              setup_min_warm=2, input_gb=0.3, output_gb=0.1,
                              cache_keys=["env/kinematics.tar"]),
    # GPU physics tracking / Newton / MuJoCo-Warp / ProtoMotions3 evaluation (runs on Colab G4/A100/L4)
    "physics-sim": CloudJob("physics-sim", est_minutes=45, min_vram_gb=20, min_cc=8.0, setup_min_cold=12,
                            setup_min_warm=3, input_gb=0.5, output_gb=0.2,
                            cache_keys=["env/physics_sim.tar"]),
}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m dancecap.cloud")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("status")
    pp = sub.add_parser("plan")
    pp.add_argument("preset", nargs="?", choices=sorted(PRESETS))
    pp.add_argument("--minutes", type=float)
    pp.add_argument("--vram", type=float)
    pp.add_argument("--cc", type=float)
    pp.add_argument("--input-gb", type=float)
    pp.add_argument("--provider", choices=["auto", "runpod", "colab"])
    pp.add_argument("--gpu")
    pp.add_argument("--time-value", type=float, help="$ per hour of waiting added to the ranking (default 0 = pure cost)")
    pp.add_argument("--json", action="store_true")
    sub.add_parser("cache-refresh")
    a = ap.parse_args(argv)
    cfg = load_config()
    if a.cmd == "status":
        out = {}
        for n, p in make_providers(cfg).items():
            st = p.status(refresh=True) if n == "colab" else p.status()
            out[n] = {k: v for k, v in st.items() if k != "ts"}
        out["cache_index"] = {k: len(v) for k, v in C.load_index().items()}
        print(json.dumps(out, indent=1, default=str))
        return 0
    if a.cmd == "cache-refresh":
        c = cfg["colab"]
        if not C.rclone_ok(c["drive_remote"]):
            print(f"rclone remote {c['drive_remote']}: not configured")
            return 2
        print(f"colab/Drive cache: {len(C.refresh_drive(c['drive_remote'], c['drive_root']))} files")
        return 0
    job = dataclasses.replace(PRESETS[a.preset]) if a.preset else CloudJob("adhoc", est_minutes=a.minutes or 30)
    for attr, v in (("est_minutes", a.minutes), ("min_vram_gb", a.vram), ("min_cc", a.cc), ("input_gb", a.input_gb)):
        if v is not None:
            setattr(job, attr, v)
    if a.time_value is not None:
        cfg["time_value_usd_per_hr"] = a.time_value
    p = plan(job, a.provider, a.gpu, cfg)
    if a.json:
        print(json.dumps({"choice": p.choice.__dict__ if p.choice else None,
                          "offers": [o.__dict__ for o in p.offers]}, indent=1, default=str))
    else:
        print(explain(p))
    return 0 if p.choice else 1


if __name__ == "__main__":
    raise SystemExit(main())
