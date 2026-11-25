"""Repeatable CPU/NumPy performance benchmark suite for dancecap hot paths.

Run from the repository root:
    .venv/bin/python dancecap/benchmarks/bench_pipeline.py
    .venv/bin/python dancecap/benchmarks/bench_pipeline.py --save dancecap/benchmarks/baseline.json
    .venv/bin/python dancecap/benchmarks/bench_pipeline.py --compare dancecap/benchmarks/baseline.json

Every benchmark uses deterministic synthetic data so it runs fast locally without
external footage, model weights, or a GPU pod.
"""
from __future__ import annotations

import argparse
import json
import platform
import statistics
import sys
import time
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
DANCECAP_DIR = REPO_ROOT / "dancecap"
if str(DANCECAP_DIR) not in sys.path:
    sys.path.insert(0, str(DANCECAP_DIR))


def _time_fn(fn, *, warmup: int = 1, repeats: int = 7) -> dict[str, float]:
    for _ in range(warmup):
        fn()
    times = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn()
        times.append((time.perf_counter() - t0) * 1000.0)
    return {
        "median_ms": round(statistics.median(times), 3),
        "min_ms": round(min(times), 3),
        "max_ms": round(max(times), 3),
        "repeats": repeats,
    }


def _make_synthetic_body(n_verts: int = 10475, n_joints: int = 55):
    from dancecap import physics_body as pb

    rng = np.random.default_rng(42)
    # Closed icosphere-like synthetic mesh (20,908 faces scale via grid torus)
    nu, nv = 144, 72  # 10,368 verts, 20,736 triangles (closed manifold)
    u = np.linspace(0, 2 * np.pi, nu, endpoint=False)
    v = np.linspace(0, 2 * np.pi, nv, endpoint=False)
    uu, vv = np.meshgrid(u, v, indexing="ij")
    R0, r0 = 0.4, 0.15
    x = (R0 + r0 * np.cos(vv)) * np.cos(uu)
    y = 0.9 + r0 * np.sin(vv)
    z = (R0 + r0 * np.cos(vv)) * np.sin(uu)
    verts = np.stack([x, y, z], axis=-1).reshape(-1, 3)

    idx = np.arange(nu * nv).reshape(nu, nv)
    i00 = idx
    i10 = np.roll(idx, -1, axis=0)
    i01 = np.roll(idx, -1, axis=1)
    i11 = np.roll(np.roll(idx, -1, axis=0), -1, axis=1)
    f1 = np.stack([i00, i10, i11], axis=-1).reshape(-1, 3)
    f2 = np.stack([i00, i11, i01], axis=-1).reshape(-1, 3)
    faces = np.concatenate([f1, f2], axis=0).astype(np.int64)

    V = len(verts)
    parents = np.array([-1] + [max(0, j - 1) for j in range(1, n_joints)], dtype=np.int64)
    j_rest = rng.normal(0.0, 0.3, size=(n_joints, 3))
    j_rest[:, 1] += 0.9
    weights = rng.dirichlet(np.ones(n_joints) * 0.2, size=V)
    elem_mass = np.full(n_joints, 70.0 / n_joints)
    elem_com = j_rest.copy()
    elem_inertia = np.broadcast_to(np.eye(3) * 0.01, (n_joints, 3, 3)).copy()

    return pb.BodyModel(
        gender="neutral",
        model_path=Path("synthetic"),
        betas=np.zeros(10),
        parents=parents,
        v_rest=verts,
        faces=faces,
        j_rest=j_rest,
        weights=weights,
        volume=0.07,
        stature=1.75,
        elem_mass=elem_mass,
        elem_com=elem_com,
        elem_inertia=elem_inertia,
        mass=70.0,
        mass_source="synthetic",
        mass_rel_sigma=0.02,
        voxel_m=0.007,
        voxel_volume=0.07,
    )


def run_benchmarks() -> dict:
    from dancecap import physics as ph
    from dancecap import physics_body as pb
    from dancecap import pose_quality as pq
    from dancecap.cameras import world as cw

    rng = np.random.default_rng(0)
    body = _make_synthetic_body()
    T = 1800  # 60 seconds @ 30 Hz
    pose = rng.normal(0.0, 0.25, size=(T, 55, 3))
    transl = rng.normal(0.0, 0.5, size=(T, 3))
    R, p = pb.forward_kinematics(body, pose, transl)
    sole_idx = np.arange(0, 180, dtype=np.int64)

    # Physics bootstrap inputs (30 s @ 30 Hz)
    N_boot = 900
    op_boot = rng.normal(0.0, 0.01, size=(N_boot, N_boot))
    resid_3 = rng.normal(0.0, 0.005, size=(N_boot, 3))
    resid_165 = rng.normal(0.0, 0.005, size=(N_boot, 165))

    # Partner connections inputs
    lead_j = rng.normal(0.0, 0.5, size=(T, 55, 3))
    follow_j = rng.normal(0.0, 0.5, size=(T, 55, 3))

    # Signed distance polygon inputs
    angles = np.linspace(0, 2 * np.pi, 10, endpoint=False)
    poly = np.stack([0.2 * np.cos(angles), 0.2 * np.sin(angles)], axis=1)
    pts2d = rng.normal(0.0, 0.3, size=(T, 2))

    # Plane RANSAC + LS refit inputs (8,000 points)
    P_floor = np.column_stack([rng.uniform(-4, 4, 6000), rng.normal(0, 0.01, 6000), rng.uniform(-4, 4, 6000)])
    P_noise = rng.uniform(-4, 4, size=(2000, 3))
    P_cloud = np.vstack([P_floor, P_noise])
    up = np.array([0.0, 1.0, 0.0])

    # DLT triangulation inputs (8 cameras)
    V_cams = 8
    R_cams = pb.axis_angle_to_matrix(rng.normal(0, 0.5, size=(V_cams, 3)))
    t_cams = rng.normal(0, 2.0, size=(V_cams, 3))
    nxy_batch = rng.normal(0, 0.3, size=(400, V_cams, 2))

    # Boolean runs inputs
    mask = rng.random(10_000) > 0.35

    # Contact point speed inputs
    sole_pts = pb.lbs_points(body, R, p, sole_idx)
    k_sole = {
        "t": np.arange(T, dtype=float) / 30.0,
        "pts": {"left": sole_pts},
        "sole": {"left": sole_pts[..., 1].min(1)},
    }

    # Drop one face to create a boundary loop for _closed_body_faces benchmark
    faces_open = body.faces[1:].copy()
    n_verts = len(body.v_rest)

    results = {}
    cases = [
        ("axis_angle_to_matrix_1800x55", lambda: pb.axis_angle_to_matrix(pose)),
        ("forward_kinematics_1800x55", lambda: pb.forward_kinematics(body, pose, transl)),
        ("element_world_1800x55", lambda: pb.element_world(body, R, p)),
        ("lbs_points_fullmesh_64f", lambda: pb.lbs_points(body, R[:64], p[:64], np.arange(n_verts))),
        ("lbs_points_sole_1800f", lambda: pb.lbs_points(body, R, p, sole_idx)),
        ("posed_mesh_com_128f", lambda: pb.posed_mesh_com(body, R[:128], p[:128])),
        ("closed_body_faces_20k", lambda: pb._closed_body_faces(faces_open, n_verts)),
        ("block_bootstrap_900x3_200", lambda: ph.block_bootstrap(op_boot, resid_3, 200, 6, np.random.default_rng(0))),
        ("block_bootstrap_900x165_50", lambda: ph.block_bootstrap(op_boot, resid_165, 50, 6, np.random.default_rng(0))),
        ("partner_connections_1800f", lambda: ph.partner_connections(lead_j, follow_j)),
        ("signed_distance_polygon_1800f", lambda: [ph.signed_distance_polygon(pts2d[i], poly) for i in range(T)]),
        ("fit_plane_ransac_8000pts", lambda: cw.fit_plane(P_cloud, 0.03, prior_n=up, iters=500, seed=0)),
        ("triangulate_400x8cams", lambda: [cw.triangulate(nxy_batch[i], R_cams, t_cams) for i in range(len(nxy_batch))]),
        ("runs_of_10k_x100", lambda: [pq.runs_of(mask, 3) for _ in range(100)]),
        ("contact_point_speed_1800f", lambda: pq.contact_point_speed(k_sole, "left")),
    ]

    for name, fn in cases:
        results[name] = _time_fn(fn, warmup=1, repeats=5)

    return {
        "schema": "dancecap.benchmark/1",
        "python": platform.python_version(),
        "numpy": np.__version__,
        "platform": platform.platform(),
        "benchmarks": results,
    }


def _print_table(report: dict, baseline: dict | None = None) -> None:
    benches = report["benchmarks"]
    base = baseline.get("benchmarks", {}) if baseline else {}
    if base:
        print(f"{'Benchmark':34s} | {'Base ms':>9s} | {'Now ms':>9s} | {'Speedup':>8s}")
        print("-" * 70)
        for name, cur in benches.items():
            b = base.get(name)
            if b:
                sp = b["median_ms"] / max(cur["median_ms"], 1e-6)
                print(f"{name:34s} | {b['median_ms']:9.3f} | {cur['median_ms']:9.3f} | {sp:7.2f}x")
            else:
                print(f"{name:34s} | {'-':>9s} | {cur['median_ms']:9.3f} | {'new':>8s}")
    else:
        print(f"{'Benchmark':34s} | {'Median ms':>9s} | {'Min ms':>9s} | {'Max ms':>9s}")
        print("-" * 70)
        for name, cur in benches.items():
            print(f"{name:34s} | {cur['median_ms']:9.3f} | {cur['min_ms']:9.3f} | {cur['max_ms']:9.3f}")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Run dancecap CPU/NumPy performance benchmarks.")
    ap.add_argument("--save", type=Path, help="Write JSON report to this path.")
    ap.add_argument("--compare", type=Path, help="Compare against a previously saved baseline JSON.")
    args = ap.parse_args(argv)

    report = run_benchmarks()
    baseline = json.loads(args.compare.read_text(encoding="utf-8")) if args.compare and args.compare.exists() else None
    _print_table(report, baseline)
    if args.save:
        args.save.parent.mkdir(parents=True, exist_ok=True)
        args.save.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(f"\nSaved benchmark results to {args.save}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
