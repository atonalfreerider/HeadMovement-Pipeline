"""Reference geometry for the World Tracing track: posed reference meshes, multi-hit ray casting on WT's 504 grid, and a
"perfect World Tracing" stand-in built from them.

- `role_meshes(work, t, smplx_dir)`: closed (watertight) SMPL-X meshes of both dancers at reference times t (nearest grid
  instant within 5 ms; the eyeball shells dropped, the mouth capped: physics_body._closed_body_faces / _cap).
- `layered_hits(verts_by_role, faces, K, R, tvec, H, W)`: every intersection of every 504-grid pixel ray of the phone with
  each dancer's mesh (open3d RaycastingScene.list_intersections), sorted front to back: z (H, W, Lmax) in metres along the
  optical axis (inf = none) and the role index of each hit (-1 = none).
- `fake_pod_output(variant, ...)`: a wt_<variant>.npz in the pod's exact format whose layers ARE the reference hits inside
  the variant's alpha (layer l valid where the ray has more than l hits). It exercises every downstream module end to
  end on known geometry: the geometry benchmark must score ~0 on it, a WT term in MAMMA must leave the reference in place.

    python -m dancecap.mono4d.wt_reference fake [--variants A_couple_s42,...]   # -> mono4d/worldtracing/pod_out_fake/
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from . import cand_worldtracing as WT

ROLES = ("lead", "follow")
POD_OUT_FAKE = WT.OUT / "pod_out_fake"
_FACES_CACHE: dict = {}


def closed_faces(n_verts: int = 10475) -> tuple[np.ndarray, list[np.ndarray]]:
    if n_verts not in _FACES_CACHE:
        from ..avatar_texture import model_dir_for
        from ..physics_body import _closed_body_faces
        md = model_dir_for({"model": "smplx_locked_head"})
        with np.load(Path(md) / "smplx" / "SMPLX_NEUTRAL.npz", allow_pickle=True) as m:
            faces = np.asarray(m["f"], np.int64)
        _FACES_CACHE[n_verts] = _closed_body_faces(faces, n_verts)
    return _FACES_CACHE[n_verts]


def cap(verts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(V, 3) posed SMPL-X vertices -> closed mesh (V + loops, 3), faces."""
    from ..physics_body import _cap
    body, loops = closed_faces(len(verts))
    return _cap(verts, body, loops)


def smplx_slice(npz_path: Path, t: np.ndarray, tol: float = 5e-3) -> dict:
    d = dict(np.load(npz_path, allow_pickle=True))
    tt = np.asarray(d["t"], float)
    k = np.abs(tt[None, :] - np.asarray(t, float)[:, None]).argmin(1)
    if np.abs(tt[k] - t).max() > tol:
        raise ValueError(f"{npz_path}: no grid instant within {tol * 1e3:.0f} ms of every requested time "
                         f"(worst {np.abs(tt[k] - t).max() * 1e3:.1f} ms)")
    T = len(tt)
    return {key: (v[k] if isinstance(v, np.ndarray) and v.ndim and len(v) == T else v) for key, v in d.items()}


def role_verts(smplx_dir: Path, t: np.ndarray) -> dict[str, np.ndarray]:
    """{role: (N, 10475, 3)} world vertices of an SMPL-X result folder (<dir>/{lead,follow}.npz) at times t."""
    from ..avatar_texture import model_dir_for
    from ..avatar_uv import Body
    out = {}
    for r in ROLES:
        sl = smplx_slice(Path(smplx_dir) / f"{r}.npz", t)
        out[r] = Body(sl, model_dir_for(sl)).verts
    return out


def pixel_rays(K: np.ndarray, R: np.ndarray, tvec: np.ndarray, H: int, W: int) -> tuple[np.ndarray, np.ndarray]:
    """Unit world-frame rays (H*W, 3) through the pixel centres (integers, CONTRACTS) and their camera-z component."""
    u, v = np.meshgrid(np.arange(W, dtype=np.float64), np.arange(H, dtype=np.float64))
    d_cam = np.stack([u.ravel(), v.ravel(), np.ones(H * W)], 1) @ np.linalg.inv(K).T
    d_cam /= np.linalg.norm(d_cam, axis=1, keepdims=True)
    return d_cam @ R, d_cam[:, 2]      # world = R^T d (row form: d @ R)


def layered_hits(verts_by_role: dict[str, np.ndarray], K: np.ndarray, R: np.ndarray, tvec: np.ndarray,
                 H: int = WT.IMAGE_SIZE, W: int = WT.IMAGE_SIZE, lmax: int = 8, dedup_m: float = 1e-3) -> dict:
    """All hits of the H x W pixel rays with each role's closed mesh: z (H, W, lmax) sorted (inf = none), role (H, W, lmax)
    int8 (-1 = none), n (H, W) hit count (before the lmax cap)."""
    import open3d as o3d
    C = -R.T @ tvec
    d_w, dz = pixel_rays(K, R, tvec, H, W)
    scene = o3d.t.geometry.RaycastingScene()
    gid = {}
    for r, V in verts_by_role.items():
        Vc, Fc = cap(np.asarray(V, np.float64))
        gid[scene.add_triangles(o3d.core.Tensor(Vc.astype(np.float32)), o3d.core.Tensor(Fc.astype(np.uint32)))] = ROLES.index(r)
    rays = np.concatenate([np.broadcast_to(C, d_w.shape), d_w], 1).astype(np.float32)
    res = scene.list_intersections(o3d.core.Tensor(rays))
    splits = res["ray_splits"].numpy()
    t_hit = res["t_hit"].numpy()
    g = res["geometry_ids"].numpy()
    ray_ids = res["ray_ids"].numpy()
    n_all = np.diff(splits)
    z = np.full((H * W, lmax), np.inf, np.float32)
    role = np.full((H * W, lmax), -1, np.int8)
    if len(t_hit):
        zz = t_hit * dz[ray_ids]
        order = np.lexsort((zz, ray_ids))
        ray_ids, zz, g = ray_ids[order], zz[order], g[order]
        keep = np.ones(len(zz), bool)
        same = ray_ids[1:] == ray_ids[:-1]
        keep[1:] = ~(same & (np.abs(np.diff(zz)) < dedup_m) & (g[1:] == g[:-1]))
        ray_ids, zz, g = ray_ids[keep], zz[keep], g[keep]
        start = np.searchsorted(ray_ids, np.arange(H * W))
        rank = np.arange(len(ray_ids)) - start[ray_ids]
        ok = rank < lmax
        z[ray_ids[ok], rank[ok]] = zz[ok]
        gmap = np.vectorize(lambda x: gid.get(int(x), -1))(g[ok]) if ok.any() else np.zeros(0, int)
        role[ray_ids[ok], rank[ok]] = gmap
        n = np.bincount(ray_ids, minlength=H * W)
    else:
        n = n_all
    return {"z": z.reshape(H, W, lmax), "role": role.reshape(H, W, lmax), "n": n.reshape(H, W)}


def fake_pod_output(variant: str, smplx_dir: Path | None = None, out_dir: Path = POD_OUT_FAKE, L: int = 6) -> Path:
    """A wt_<variant>.npz in the pod format whose layers are the reference mesh hits inside the variant's alpha."""
    import cv2
    win, who, seed = WT.parse_variant(variant)
    prep = json.loads((WT.INPUT / win / "prep.json").read_text())
    frames = np.asarray(prep["frames"])
    t = np.asarray(prep["t_ref"])
    K504 = np.asarray(prep["K504"])
    R, tv = np.asarray(prep["R"]), np.asarray(prep["tvec"])
    S = WT.IMAGE_SIZE
    smplx_dir = smplx_dir or (WT.WORK / "smplx")
    V = role_verts(smplx_dir, t)
    use = list(ROLES) if who == "couple" else [who]
    mask = np.zeros((len(frames), L, S, S), bool)
    xyz_dense = np.zeros((len(frames), L, S, S, 3), np.float32)
    rgb = np.zeros((len(frames), S, S, 3), np.uint8)
    u, v = np.meshgrid(np.arange(S, dtype=np.float64), np.arange(S, dtype=np.float64))
    for n, i in enumerate(frames):
        alpha = cv2.imread(str(WT.INPUT / win / f"alpha_{who}" / f"{int(i):06d}.png"), cv2.IMREAD_GRAYSCALE) > 127
        img = cv2.imread(str(WT.INPUT / win / "rgb" / f"{int(i):06d}.png"))[:, :, ::-1]
        rgb[n] = np.where(alpha[..., None], img, 128)
        hits = layered_hits({r: V[r][n] for r in use}, K504[n], R[n], tv[n], S, S, lmax=L)
        for l in range(L):
            m = alpha & np.isfinite(hits["z"][..., l])
            z = hits["z"][..., l]
            # WT camera convention: pixel centres at +0.5, K_wt = K504 with c + 0.5 (so to_phone is the identity on rays)
            Kw = K504[n].copy()
            Kw[0, 2] += 0.5
            Kw[1, 2] += 0.5
            ray = np.stack([u + 0.5, v + 0.5, np.ones_like(u)], -1) @ np.linalg.inv(Kw).T
            xyz_dense[n, l][m] = (ray * z[..., None])[m]
            mask[n, l] = m
    Kw = K504.copy()
    Kw[:, 0, 2] += 0.5
    Kw[:, 1, 2] += 0.5
    meta = {"schema": "dancecap.mono4d.worldtracing.pod/1", "variant": variant, "config": "FAKE(reference meshes)",
            "ckpt": None, "seed": seed, "window_scale": [1.0], "window_starts": [0], "seconds": {}, "fake": True,
            "smplx_dir": str(smplx_dir)}
    out_dir.mkdir(parents=True, exist_ok=True)
    dst = out_dir / f"wt_{variant}.npz"
    np.savez_compressed(dst, mask_bits=np.packbits(mask.ravel()), mask_shape=np.asarray(mask.shape),
                        xyz=xyz_dense[mask].astype(np.float16), K=Kw, frames=frames,
                        owner_window=np.zeros(len(frames), int), intrinsics_fit_p95_px=np.zeros(len(frames)),
                        rgb=rgb, meta=json.dumps(meta))
    print(f"[wt_reference] {dst}: {int(mask.sum())} points, per-layer mean "
          f"{mask.reshape(len(frames), L, -1).sum(-1).mean(0).astype(int).tolist()}", flush=True)
    return dst


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="python -m dancecap.mono4d.wt_reference")
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("fake")
    a.add_argument("--variants", default="A_couple_s42,A_lead_s42,A_follow_s42")
    args = ap.parse_args(argv)
    if args.cmd == "fake":
        for v in args.variants.split(","):
            fake_pod_output(v)


if __name__ == "__main__":
    main()
