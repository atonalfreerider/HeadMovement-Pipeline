"""Shared low-level utilities used across dancecap stages.

Zero heavy dependencies (Python standard library + NumPy only) so any module can
import these helpers without pulling in PyTorch, OpenCV, Open3D, or SciPy.
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Sequence

import numpy as np


_RANGE_RE = re.compile(r"\s*bytes\s*=\s*(\d*)\s*-\s*(\d*)\s*")


def runs_of(mask: np.ndarray, min_len: int = 1) -> list[tuple[int, int]]:
    """Return inclusive (start, end) index pairs of contiguous True runs with length >= min_len."""
    m = np.asarray(mask, dtype=bool)
    if m.size == 0 or not m.any():
        return []
    padded = np.empty(m.size + 2, dtype=np.int8)
    padded[0] = 0
    padded[1:-1] = m
    padded[-1] = 0
    d = np.diff(padded)
    starts = np.flatnonzero(d == 1)
    ends = np.flatnonzero(d == -1) - 1
    if min_len > 1:
        keep = (ends - starts + 1) >= min_len
        starts, ends = starts[keep], ends[keep]
    return list(zip(starts.tolist(), ends.tolist()))


def contiguous_segments(t: np.ndarray, gap_frames: float = 1.5) -> list[tuple[int, int]]:
    """Return inclusive (start, end) index pairs splitting time grid `t` where dt > gap_frames * median(dt)."""
    n = len(t)
    if n < 2:
        return [(0, n - 1)]
    d = np.diff(t)
    cut = np.flatnonzero(d > gap_frames * float(np.median(d)))
    if cut.size == 0:
        return [(0, n - 1)]
    starts = np.concatenate(([0], cut + 1))
    ends = np.concatenate((cut, [n - 1]))
    return list(zip(starts.tolist(), ends.tolist()))


def axis_angle_to_matrix(rv: np.ndarray) -> np.ndarray:
    """Rodrigues rotation formula: (..., 3) axis-angle -> (..., 3, 3) rotation matrices."""
    rv = np.asarray(rv, dtype=float)
    th2 = np.sum(rv * rv, axis=-1, keepdims=True)
    th = np.sqrt(th2)
    safe_th = np.maximum(th, 1e-12)
    k = rv / safe_th
    kx, ky, kz = k[..., 0], k[..., 1], k[..., 2]
    s = np.sin(th)[..., 0]
    omc = 1.0 - np.cos(th)[..., 0]

    # Direct closed-form Rodrigues without allocating intermediate skew matrix K and K @ K:
    # R = I + sin(th) * [k]_x + (1 - cos(th)) * (k k^T - I)
    R = np.empty(rv.shape[:-1] + (3, 3), dtype=float)
    c = 1.0 - omc
    R[..., 0, 0] = c + omc * kx * kx
    R[..., 1, 1] = c + omc * ky * ky
    R[..., 2, 2] = c + omc * kz * kz

    txy, txz, tyz = omc * kx * ky, omc * kx * kz, omc * ky * kz
    sx, sy, sz = s * kx, s * ky, s * kz
    R[..., 0, 1] = txy - sz
    R[..., 1, 0] = txy + sz
    R[..., 0, 2] = txz + sy
    R[..., 2, 0] = txz - sy
    R[..., 1, 2] = tyz - sx
    R[..., 2, 1] = tyz + sx
    return R


def captures_for(take: str, streaming: Path) -> list[Path]:
    """Return capture directories under `streaming` whose capture.json has provenance.take == take."""
    root = Path(streaming)
    if not root.exists():
        return []
    out: list[Path] = []
    for d in sorted(root.iterdir()):
        cj = d / "capture.json"
        if d.is_dir() and cj.exists():
            try:
                man = json.loads(cj.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                continue
            if (man.get("provenance") or {}).get("take") == take:
                out.append(d)
    return out


def patch_capture_json(dirs: list[Path], extra_provenance: dict) -> list[str]:
    """Merge `extra_provenance` into capture.json provenance for each existing capture directory."""
    done: list[str] = []
    for d in dirs:
        p = d / "capture.json"
        if p.exists():
            m = json.loads(p.read_text(encoding="utf-8"))
            m.setdefault("provenance", {}).update(extra_provenance)
            p.write_text(json.dumps(m, indent=2), encoding="utf-8")
            done.append(str(p))
    return done


def parse_range(header: str | None, size: int):
    """Parse HTTP Range header -> None (ignore/full), 'unsatisfiable', or (start, end) inclusive."""
    if not header:
        return None
    m = _RANGE_RE.fullmatch(header)
    if not m:
        return None  # multi-range or malformed: a server may ignore Range (RFC 9110 14.2)
    a, b = m.groups()
    if a == "" and b == "":
        return None
    if a == "":
        n = int(b)
        if n == 0 or size == 0:
            return "unsatisfiable"
        return max(0, size - n), size - 1
    start = int(a)
    if start >= size:
        return "unsatisfiable"
    end = int(b) if b else size - 1
    if end < start:
        return None
    return start, min(end, size - 1)


def levenshtein(a: Sequence, b: Sequence) -> int:
    """Levenshtein edit distance between two sequences (strings or word lists)."""
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1]


def write_obj(path: Path, groups: dict, textures: dict) -> None:
    """Write a grouped textured OBJ + MTL (groups: {name: (V (n,3), UV (n,2), F (m,3))})."""
    lines = [f"mtllib {path.stem}.mtl"]
    base = 0
    for name, (V, UV, Fc) in groups.items():
        lines.append(f"o {name}")
        lines.extend(f"v {x:.5f} {y:.5f} {z:.5f}" for x, y, z in V)
        lines.extend(f"vt {u:.6f} {v:.6f}" for u, v in UV)
        lines.append(f"usemtl {name}")
        off = 1 + base
        lines.extend(f"f {a + off}/{a + off} {b + off}/{b + off} {c + off}/{c + off}" for a, b, c in Fc)
        base += len(V)
    path.write_text("\n".join(lines) + "\n")
    path.with_suffix(".mtl").write_text("".join(f"newmtl {n}\nKd 1 1 1\nmap_Kd {tex}\n" for n, tex in textures.items()))
