r"""A dependency-free PyTorch 3D Gaussian splatting rasteriser (2026-12-20), for machines where gsplat cannot be compiled
(the workstation has no nvcc: gsplat 1.5.3 is installed but its CUDA extension never builds) and for one renderer that
every splat method of the appearance harness can go through (World Tracing 4DGS, LHM++ posed locally).

What it computes is the 3DGS forward pass (Kerbl et al. 2023) with gsplat's "classic" conventions (one documented
difference: the footprint cut):

    camera          OpenCV pinhole, x_cam = R X + tvec, K with pixel centres at INTEGERS (dancecap CONTRACTS): the pixel
                    (u, v) is evaluated at exactly (u, v). (gsplat's pixel centres are at +0.5, so a gsplat caller passes
                    cx + 0.5; the frustum clamp below uses that cx so the Jacobians agree with gsplat.)
    covariance      per Gaussian: isotropic (scale (N,) or (N,1)), anisotropic (scales (N,3) + quats (N,4) wxyz, the 3DGS
                    PLY convention, Sigma = R S S R^T) or a full 3D covariance (N,3,3)
    projection      EWA (Zwicker et al.): Sigma_2d = J W Sigma W^T J^T with gsplat's persp_proj Jacobian (x/z, y/z clamped
                    to 1.3 x the half field of view), + eps2d (0.3 px^2) on the diagonal - the low-pass of 3DGS ("classic":
                    no opacity compensation); a Gaussian with det(Sigma_2d) <= 0 or z <= near (0.01 m) is dropped
    footprint       pixels whose Mahalanobis distance to the projected centre is <= `extent` (3 sigma by default;
                    the candidate box is the ellipse's exact axis-aligned bound e*sqrt(Sigma_xx), e*sqrt(Sigma_yy)).
                    NOT exactly gsplat: gsplat evaluates every pixel of the tiles its (square, max-eigenvalue) radius
                    touches and cuts only at alpha < 1/255, so at opacity 0.95 it keeps the ring 3 < d <= 3.29 sigma
                    (alpha 0.0105 .. 0.0039) that this cut drops; the stored LHM++ pod renders are matched at 36 dB
                    (wt_4dgs lhmpp validate), and every method compared through this renderer gets the same cut
    alpha           a = min(alpha_max, opacity * exp(-d^2 / 2)), skipped when a < 1/255 (gsplat / 3DGS)
    compositing     front to back by camera depth z of the centre (global sort, stable on index), per pixel
                    T_k = prod_{j<k} (1 - a_j); entry k contributes w_k = a_k T_k; a pixel stops BEFORE the first entry
                    that would bring T to <= 1e-4 (gsplat's exclusive early stop: "next_T <= 1e-4 -> done")
    outputs         rgb premultiplied (over black) (H,W,3), alpha = sum w (H,W), extra feature channels rendered the same
                    way (e.g. a role one-hot) (H,W,F), depth = sum w z / alpha (expected depth of the visible mass; 0
                    where alpha = 0); `straight()` turns premultiplied colour into straight alpha for RGBA PNGs

How it runs without a custom kernel: every Gaussian is expanded to the pixels of its bounded footprint (entries
(pixel, gaussian, alpha)), the Gaussians having been sorted by depth once, so a STABLE sort of the entries by pixel
leaves each pixel's entries in depth order; the transmittance is a segmented exclusive cumulative sum of log(1 - a)
(float64) per pixel, and the colour / alpha / features / depth are index_add'ed per pixel. Memory is bounded by
rendering the image in horizontal bands and expanding the Gaussians of a band in chunks of at most `max_entries`
candidate pixels (a 1080 x 1920 frame with 2 x 160k LHM++ Gaussians fits in ~2 GB of the 11 GB 2080 Ti). Deterministic.
`render_reference` is the brute-force per-pixel loop of the same maths (numpy float64) used by the tests.

Also here: 3DGS PLY read / write (x y z, f_dc_0..2 with SH C0 = 0.28209479177387814 -> colour = 0.5 + C0 f_dc,
opacity logit, scale_0..2 log, rot_0..3 wxyz; the format of docs/SPLAT_AVATAR_FORMAT.md's sources and of LHM++'s saved
*_cano.ply).

    python -m dancecap.mono4d.splat_render ply <file.ply> --cam <views.json> --view <id> --out <png>   # quick look
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np

SH_C0 = 0.28209479177387814
ALPHA_MIN = 1.0 / 255.0
T_MIN = 1e-4
EPS2D = 0.3
NEAR = 0.01
EXTENT = 3.0
ALPHA_MAX = 0.99


def log(msg: str) -> None:
    print(f"[splat_render] {msg}", flush=True)


# ------------------------------------------------------------------------------------------------ covariances


def quat_to_rotmat(q):
    """(N,4) wxyz (any norm) -> (N,3,3); numpy or torch."""
    if isinstance(q, np.ndarray):
        q = q / np.maximum(np.linalg.norm(q, axis=1, keepdims=True), 1e-12)
        w, x, y, z = q.T
        st = np.stack
    else:
        import torch
        q = q / q.norm(dim=1, keepdim=True).clamp_min(1e-12)
        w, x, y, z = q.unbind(1)
        st = torch.stack
    return st([st([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], -1),
               st([2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], -1),
               st([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1)], -2)


def covariance(n: int, scales=None, quats=None, covs=None, xp=np):
    """(N,3,3) 3D covariance from isotropic scales (N,)/(N,1), anisotropic scales (N,3) + quats (N,4 wxyz), or covs."""
    if covs is not None:
        return covs
    if scales is None:
        raise ValueError("give scales (isotropic or with quats) or covs")
    s = scales
    if s.ndim == 1 or (s.ndim == 2 and s.shape[1] == 1):
        s = s.reshape(-1)
        eye = np.eye(3) if xp is np else xp.eye(3, dtype=s.dtype, device=s.device)
        return (s * s)[:, None, None] * eye[None]
    if quats is None:
        raise ValueError("anisotropic scales need quats")
    Rq = quat_to_rotmat(quats)
    M = Rq * s[:, None, :]                      # R S
    return M @ (M.transpose(0, 2, 1) if xp is np else M.transpose(1, 2))


# ------------------------------------------------------------------------------------------------ projection


def project(means, cov3d, K, R, tvec, W: int, H: int, near: float = NEAR, eps2d: float = EPS2D, xp=np):
    """EWA projection (gsplat persp_proj + 'classic' blur). Returns dict of z (N,), uv (N,2), cov2d (N,2,2),
    conic (N,3) = (A, B, C) of d^T Sigma^-1 d = A dx^2 + 2 B dx dy + C dy^2, valid (N,) bool. Works on numpy or torch."""
    Xc = means @ R.T + tvec
    x, y, z = Xc[:, 0], Xc[:, 1], Xc[:, 2]
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    zs = xp.where(z > near, z, xp.ones_like(z)) if xp is np else torch_where(z > near, z, 1.0)
    # gsplat's frustum clamp, with gsplat's own principal point (pixel centres at +0.5 there)
    cxg, cyg = cx + 0.5, cy + 0.5
    tfx, tfy = 0.5 * W / fx, 0.5 * H / fy
    lxp, lxn = (W - cxg) / fx + 0.3 * tfx, cxg / fx + 0.3 * tfx
    lyp, lyn = (H - cyg) / fy + 0.3 * tfy, cyg / fy + 0.3 * tfy
    tx = zs * _clip(x / zs, -lxn, lxp, xp)
    ty = zs * _clip(y / zs, -lyn, lyp, xp)
    rz = 1.0 / zs
    n = len(z)
    if xp is np:
        J = np.zeros((n, 2, 3))
    else:
        J = xp.zeros((n, 2, 3), dtype=means.dtype, device=means.device)
    J[:, 0, 0] = fx * rz
    J[:, 1, 1] = fy * rz
    J[:, 0, 2] = -fx * tx * rz * rz
    J[:, 1, 2] = -fy * ty * rz * rz
    Rb = R[None]
    covc = Rb @ cov3d @ (R.T)[None]
    JT = J.transpose(0, 2, 1) if xp is np else J.transpose(1, 2)
    cov2 = J @ covc @ JT
    a = cov2[:, 0, 0] + eps2d
    b = cov2[:, 0, 1]
    c = cov2[:, 1, 1] + eps2d
    det = a * c - b * b
    valid = (z > near) & (det > 0)
    dets = xp.where(det > 0, det, xp.ones_like(det)) if xp is np else torch_where(det > 0, det, 1.0)
    conic = xp.stack([c / dets, -b / dets, a / dets], 1)
    uv = xp.stack([fx * x * rz + cx, fy * y * rz + cy], 1)
    return {"z": z, "uv": uv, "cov2d_diag": xp.stack([a, c], 1), "conic": conic, "valid": valid}


def torch_where(cond, a, b: float):
    import torch
    return torch.where(cond, a, torch.full_like(a, b))


def _clip(v, lo, hi, xp):
    if xp is np:
        return np.clip(v, lo, hi)
    return v.clamp(min=float(lo), max=float(hi))


# ------------------------------------------------------------------------------------------------ rasteriser


def render(means, rgb, opacity, K, R, tvec, W: int, H: int, *, scales=None, quats=None, covs=None, features=None,
           near: float = NEAR, eps2d: float = EPS2D, extent: float = EXTENT, alpha_max: float = ALPHA_MAX,
           alpha_min: float = ALPHA_MIN, t_min: float = T_MIN, device: str | None = None,
           max_entries: int = 24_000_000, band_rows: int | None = None, as_numpy: bool = True) -> dict:
    """Rasterise N Gaussians into an H x W image (see the module docstring for the exact maths).

    means (N,3) world; rgb (N,3) in [0,1] (any float, not clamped); opacity (N,) in [0,1]; isotropic `scales` (N,) or
    anisotropic `scales` (N,3) + `quats` (N,4 wxyz) or `covs` (N,3,3); `features` (N,F) extra channels (role one-hot ...).
    Returns rgb (H,W,3) PREMULTIPLIED, alpha (H,W), features (H,W,F) premultiplied, depth (H,W) expected depth, stats."""
    import torch
    t0 = time.time()
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    f32 = torch.float32
    T = lambda a: None if a is None else torch.as_tensor(np.asarray(a) if not torch.is_tensor(a) else a,  # noqa: E731
                                                         dtype=f32, device=dev)
    means, rgb, opacity = T(means), T(rgb), T(opacity).reshape(-1)
    scales, quats, covs, features = T(scales), T(quats), T(covs), T(features)
    Kt, Rt, tt = T(K), T(R), T(tvec).reshape(3)
    N = len(means)
    F = 0 if features is None else features.shape[1]
    out_rgb = torch.zeros(H * W, 3, dtype=f32, device=dev)
    out_a = torch.zeros(H * W, dtype=f32, device=dev)
    out_f = torch.zeros(H * W, max(F, 1), dtype=f32, device=dev)
    out_z = torch.zeros(H * W, dtype=f32, device=dev)
    stats = {"gaussians": int(N), "entries": 0, "candidates": 0, "bands": 0}
    if N == 0:
        return _finish(out_rgb, out_a, out_f, out_z, F, H, W, as_numpy, stats, t0)
    with torch.no_grad():
        cov3 = covariance(N, scales, quats, covs, xp=torch)
        P = project(means, cov3, Kt, Rt, tt, W, H, near, eps2d, xp=torch)
        keep = P["valid"] & (opacity >= alpha_min)
        # candidate box: the exact bound of the ellipse d^T Sigma^-1 d <= extent^2
        hx = extent * P["cov2d_diag"][:, 0].clamp_min(0).sqrt()
        hy = extent * P["cov2d_diag"][:, 1].clamp_min(0).sqrt()
        u, v = P["uv"][:, 0], P["uv"][:, 1]
        x0 = torch.ceil(u - hx).clamp(min=0)
        x1 = torch.floor(u + hx).clamp(max=W - 1)
        y0 = torch.ceil(v - hy).clamp(min=0)
        y1 = torch.floor(v + hy).clamp(max=H - 1)
        keep &= (x1 >= x0) & (y1 >= y0) & torch.isfinite(u) & torch.isfinite(v)
        idx = torch.nonzero(keep).reshape(-1)
        if len(idx) == 0:
            return _finish(out_rgb, out_a, out_f, out_z, F, H, W, as_numpy, stats, t0)
        # global depth order (stable on index for equal depths)
        order = torch.sort(P["z"][idx], stable=True).indices
        g = idx[order]
        gx0, gx1, gy0, gy1 = x0[g].long(), x1[g].long(), y0[g].long(), y1[g].long()
        gu, gv, gz = u[g], v[g], P["z"][g]
        gcon = P["conic"][g]
        gop = opacity[g]
        grgb = rgb[g]
        gfeat = features[g] if F else None
        nx = gx1 - gx0 + 1
        if band_rows is None:
            # pick bands so that a band's candidate count stays near max_entries
            tot = float((nx * (gy1 - gy0 + 1)).sum())
            nb = max(1, int(math.ceil(tot / max_entries)))
            band_rows = max(8, int(math.ceil(H / nb)))
        log_tmin = math.log(t_min)
        for b0 in range(0, H, band_rows):
            b1 = min(H, b0 + band_rows)            # rows [b0, b1)
            sel = torch.nonzero((gy1 >= b0) & (gy0 < b1)).reshape(-1)    # still in depth order
            if len(sel) == 0:
                continue
            stats["bands"] += 1
            by0 = gy0[sel].clamp(min=b0)
            by1 = gy1[sel].clamp(max=b1 - 1)
            cnt = nx[sel] * (by1 - by0 + 1)
            csum = torch.cumsum(cnt, 0)
            # chunks of consecutive (depth-ordered) Gaussians with <= max_entries candidates each
            starts = [0]
            if int(csum[-1]) > max_entries:
                cuts = torch.searchsorted(csum, torch.arange(max_entries, int(csum[-1]), max_entries,
                                                             device=dev, dtype=csum.dtype))
                starts += sorted(set(int(c) for c in cuts.tolist()) - {0})
            starts.append(len(sel))
            pix_l, gid_l, al_l = [], [], []
            for s0, s1 in zip(starts[:-1], starts[1:]):
                if s1 <= s0:
                    continue
                ss = sel[s0:s1]
                c = cnt[s0:s1]
                n_ent = int(c.sum())
                stats["candidates"] += n_ent
                loc = torch.repeat_interleave(torch.arange(s1 - s0, device=dev), c)
                first = torch.cumsum(c, 0) - c
                off = torch.arange(n_ent, device=dev) - first[loc]
                w_ = nx[ss][loc]
                px = gx0[ss][loc] + off % w_
                py = by0[s0:s1][loc] + off // w_
                gl = ss[loc]
                dx = px.to(f32) - gu[gl]
                dy = py.to(f32) - gv[gl]
                cn = gcon[gl]
                m2 = cn[:, 0] * dx * dx + 2 * cn[:, 1] * dx * dy + cn[:, 2] * dy * dy
                al = torch.clamp(gop[gl] * torch.exp(-0.5 * m2), max=alpha_max)
                ok = (m2 <= extent * extent) & (al >= alpha_min)
                pix_l.append(((py[ok] - b0) * W + px[ok]).to(torch.int32))
                gid_l.append(gl[ok].to(torch.int32))
                al_l.append(al[ok])
                del loc, first, off, w_, px, py, gl, dx, dy, cn, m2, al, ok
            pix = torch.cat(pix_l)
            if len(pix) == 0:
                continue
            gid = torch.cat(gid_l).long()
            al = torch.cat(al_l)
            del pix_l, gid_l, al_l
            o = torch.sort(pix, stable=True).indices      # stable: depth order kept within each pixel
            pix, gid, al = pix[o].long(), gid[o], al[o]
            del o
            la = torch.log1p(-al.double())
            cs = torch.cumsum(la, 0)
            new = torch.ones(len(pix), dtype=torch.bool, device=dev)
            new[1:] = pix[1:] != pix[:-1]
            seg = torch.cumsum(new.long(), 0) - 1
            st = torch.nonzero(new).reshape(-1)
            base = (cs[st] - la[st])[seg]
            logT_before = cs - la - base
            inc = (logT_before + la) > log_tmin           # exclusive early stop
            w = (al.double() * torch.exp(logT_before)).to(f32) * inc.to(f32)
            del la, cs, new, seg, st, base, logT_before, inc
            gpix = pix + b0 * W
            stats["entries"] += int(len(pix))
            out_a.index_add_(0, gpix, w)
            out_rgb.index_add_(0, gpix, w[:, None] * grgb[gid])
            out_z.index_add_(0, gpix, w * gz[gid])
            if F:
                out_f.index_add_(0, gpix, w[:, None] * gfeat[gid])
            del pix, gid, al, w, gpix
    return _finish(out_rgb, out_a, out_f, out_z, F, H, W, as_numpy, stats, t0)


def _finish(out_rgb, out_a, out_f, out_z, F, H, W, as_numpy, stats, t0):
    import torch
    depth = torch.where(out_a > 0, out_z / out_a.clamp_min(1e-12), torch.zeros_like(out_z))
    res = {"rgb": out_rgb.reshape(H, W, 3), "alpha": out_a.reshape(H, W), "depth": depth.reshape(H, W),
           "features": out_f.reshape(H, W, -1)[..., :F]}
    if as_numpy:
        res = {k: v.cpu().numpy() for k, v in res.items()}
    stats["seconds"] = round(time.time() - t0, 3)
    res["stats"] = stats
    return res


def straight(rgb_prem: np.ndarray, alpha: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """Premultiplied (over black) -> straight colour, clipped to [0, 1]; 0 where alpha = 0."""
    a = np.asarray(alpha)[..., None]
    return np.where(a > eps, np.clip(rgb_prem / np.maximum(a, eps), 0, 1), 0.0).astype(np.float32)


# ------------------------------------------------------------------------------------------------ reference (tests)


def render_reference(means, rgb, opacity, K, R, tvec, W: int, H: int, *, scales=None, quats=None, covs=None,
                     features=None, near: float = NEAR, eps2d: float = EPS2D, extent: float = EXTENT,
                     alpha_max: float = ALPHA_MAX, alpha_min: float = ALPHA_MIN, t_min: float = T_MIN) -> dict:
    """Brute force, numpy float64: every pixel loops over every Gaussian in depth order. Small scenes only."""
    means = np.asarray(means, float)
    N = len(means)
    cov3 = covariance(N, None if scales is None else np.asarray(scales, float),
                      None if quats is None else np.asarray(quats, float),
                      None if covs is None else np.asarray(covs, float))
    P = project(means, cov3, np.asarray(K, float), np.asarray(R, float), np.asarray(tvec, float).reshape(3), W, H,
                near, eps2d)
    op = np.asarray(opacity, float).reshape(-1)
    order = np.argsort(P["z"], kind="stable")
    order = [i for i in order if P["valid"][i] and op[i] >= alpha_min]
    rgb = np.asarray(rgb, float)
    feat = None if features is None else np.asarray(features, float)
    Fd = 0 if feat is None else feat.shape[1]
    o_rgb = np.zeros((H, W, 3))
    o_a = np.zeros((H, W))
    o_f = np.zeros((H, W, Fd))
    o_z = np.zeros((H, W))
    for yy in range(H):
        for xx in range(W):
            Tr = 1.0
            for i in order:
                dx, dy = xx - P["uv"][i, 0], yy - P["uv"][i, 1]
                A, B, C = P["conic"][i]
                m2 = A * dx * dx + 2 * B * dx * dy + C * dy * dy
                if m2 > extent * extent:
                    continue
                a = min(alpha_max, op[i] * math.exp(-0.5 * m2))
                if a < alpha_min:
                    continue
                nT = Tr * (1 - a)
                if nT <= t_min:
                    break
                w = a * Tr
                o_rgb[yy, xx] += w * rgb[i]
                o_a[yy, xx] += w
                o_z[yy, xx] += w * P["z"][i]
                if Fd:
                    o_f[yy, xx] += w * feat[i]
                Tr = nT
    depth = np.where(o_a > 0, o_z / np.maximum(o_a, 1e-12), 0.0)
    return {"rgb": o_rgb, "alpha": o_a, "features": o_f, "depth": depth}


# ------------------------------------------------------------------------------------------------ 3DGS PLY


PLY_PROPS = ("x", "y", "z", "f_dc_0", "f_dc_1", "f_dc_2", "opacity", "scale_0", "scale_1", "scale_2",
             "rot_0", "rot_1", "rot_2", "rot_3")


def write_ply(path: Path, means: np.ndarray, rgb: np.ndarray, opacity: np.ndarray, scales: np.ndarray,
              quats: np.ndarray | None = None) -> Path:
    """Standard 3DGS PLY (binary little endian, float32): f_dc = (rgb - 0.5) / C0, opacity logit, log scales,
    rot wxyz (identity when quats is None). Isotropic scales (N,) are written to all three axes."""
    n = len(means)
    s = np.asarray(scales, np.float64).reshape(n, -1)
    if s.shape[1] == 1:
        s = np.repeat(s, 3, 1)
    q = np.tile([1.0, 0.0, 0.0, 0.0], (n, 1)) if quats is None else np.asarray(quats, np.float64)
    op = np.clip(np.asarray(opacity, np.float64).reshape(n), 1e-6, 1 - 1e-6)
    cols = [np.asarray(means, np.float64), (np.asarray(rgb, np.float64) - 0.5) / SH_C0,
            np.log(op / (1 - op))[:, None], np.log(np.maximum(s, 1e-12)), q]
    a = np.concatenate(cols, 1).astype("<f4")
    assert a.shape[1] == len(PLY_PROPS)
    head = ("ply\nformat binary_little_endian 1.0\n" + f"element vertex {n}\n" +
            "".join(f"property float {p}\n" for p in PLY_PROPS) + "end_header\n").encode()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(head + a.tobytes())
    return path


def read_ply(path: Path) -> dict:
    """3DGS PLY (float32 properties, binary little endian) -> means (N,3), rgb (N,3) = 0.5 + C0 f_dc (not clipped),
    opacity (N,) sigmoid, scales (N,3) exp, quats (N,4) wxyz normalised, raw {prop: array}."""
    raw = Path(path).read_bytes()
    end = raw.index(b"end_header\n") + len(b"end_header\n")
    lines = raw[:end].decode().splitlines()
    if "binary_little_endian" not in lines[1]:
        raise ValueError(f"{path}: binary little endian PLY expected")
    n = int(next(ln for ln in lines if ln.startswith("element vertex")).split()[-1])
    props = [ln.split() for ln in lines if ln.startswith("property")]
    if any(p[1] != "float" for p in props):
        raise ValueError(f"{path}: float properties expected")
    names = [p[-1] for p in props]
    a = np.frombuffer(raw[end:end + n * 4 * len(names)], "<f4").reshape(n, len(names))
    d = {k: a[:, i].astype(np.float64) for i, k in enumerate(names)}
    g = lambda *k: np.stack([d[x] for x in k], 1)  # noqa: E731
    q = g("rot_0", "rot_1", "rot_2", "rot_3")
    return {"means": g("x", "y", "z"), "rgb": 0.5 + SH_C0 * g("f_dc_0", "f_dc_1", "f_dc_2"),
            "opacity": 1 / (1 + np.exp(-d["opacity"])), "scales": np.exp(g("scale_0", "scale_1", "scale_2")),
            "quats": q / np.maximum(np.linalg.norm(q, axis=1, keepdims=True), 1e-12), "raw": d}


def write_rgba(path: Path, rgb_straight: np.ndarray, alpha: np.ndarray) -> None:
    """RGBA PNG, straight alpha, transparent background (the appearance harness's render contract)."""
    import cv2
    im = np.concatenate([np.clip(rgb_straight[..., ::-1], 0, 1), np.clip(alpha, 0, 1)[..., None]], -1)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), np.round(im * 255).astype(np.uint8), [cv2.IMWRITE_PNG_COMPRESSION, 4])


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m dancecap.mono4d.splat_render")
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("ply", help="render one 3DGS PLY at a camera of a views.json")
    a.add_argument("ply")
    a.add_argument("--cam", required=True, help="views.json (real_views)")
    a.add_argument("--view", required=True)
    a.add_argument("--out", required=True)
    a.add_argument("--device", default=None)
    args = ap.parse_args(argv)
    g = read_ply(Path(args.ply))
    spec = json.loads(Path(args.cam).read_text())
    v = next(x for x in spec["real_views"] if x["id"] == args.view)
    r = render(g["means"], np.clip(g["rgb"], 0, None), g["opacity"], np.asarray(v["K"]), np.asarray(v["R"]),
               np.asarray(v["tvec"]), int(v["W"]), int(v["H"]), scales=g["scales"], quats=g["quats"],
               device=args.device)
    write_rgba(Path(args.out), straight(r["rgb"], r["alpha"]), r["alpha"])
    log(f"{args.out}: {r['stats']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
