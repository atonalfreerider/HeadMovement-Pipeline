"""Unit tests for dancecap.common shared utilities."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

DANCECAP_DIR = Path(__file__).resolve().parents[1]
if str(DANCECAP_DIR) not in sys.path:
    sys.path.insert(0, str(DANCECAP_DIR))

from dancecap import common  # noqa: E402


def test_runs_of_basic_and_min_len():
    assert common.runs_of(np.array([], dtype=bool)) == []
    assert common.runs_of(np.array([0, 0, 0], dtype=bool)) == []
    m = np.array([1, 1, 0, 1, 1, 1, 1, 0, 1], dtype=bool)
    assert common.runs_of(m) == [(0, 1), (3, 6), (8, 8)]
    assert common.runs_of(m, min_len=3) == [(3, 6)]
    assert common.runs_of(np.array([1, 1, 1], dtype=bool), min_len=2) == [(0, 2)]


def test_contiguous_segments():
    t = np.array([0.0, 0.1, 0.2, 1.0, 1.1, 1.2, 5.0])
    assert common.contiguous_segments(t, gap_frames=1.5) == [(0, 2), (3, 5), (6, 6)]
    assert common.contiguous_segments(np.array([0.0, 0.1, 0.2])) == [(0, 2)]
    assert common.contiguous_segments(np.array([0.5])) == [(0, 0)]


def test_axis_angle_to_matrix_matches_scipy():
    rng = np.random.default_rng(7)
    rv = rng.normal(0.0, 1.2, size=(50, 5, 3))
    rv[0, 0] = [0.0, 0.0, 0.0]
    rv[1, 0] = [1e-15, -1e-15, 0.0]
    R = common.axis_angle_to_matrix(rv)
    R_ref = Rotation.from_rotvec(rv.reshape(-1, 3)).as_matrix().reshape(50, 5, 3, 3)
    assert np.allclose(R, R_ref, atol=1e-12)
    # Single 1D vector
    R1 = common.axis_angle_to_matrix(np.array([0.3, -0.5, 0.2]))
    assert np.allclose(R1, Rotation.from_rotvec([0.3, -0.5, 0.2]).as_matrix(), atol=1e-12)


def test_parse_range():
    assert common.parse_range(None, 100) is None
    assert common.parse_range("bytes=0-9", 100) == (0, 9)
    assert common.parse_range("bytes=90-", 100) == (90, 99)
    assert common.parse_range("bytes=-10", 100) == (90, 99)
    assert common.parse_range("bytes=-500", 100) == (0, 99)
    assert common.parse_range("bytes=50-5000", 100) == (50, 99)
    assert common.parse_range("bytes=100-", 100) == "unsatisfiable"
    assert common.parse_range("bytes=-0", 100) == "unsatisfiable"
    assert common.parse_range("bytes=0-1,5-6", 100) is None
    assert common.parse_range("bytes=9-3", 100) is None


def test_levenshtein():
    assert common.levenshtein([], []) == 0
    assert common.levenshtein(["a", "b", "c"], ["a", "x", "c", "d"]) == 2
    assert common.levenshtein("kitten", "sitting") == 3


def test_captures_for_and_patch_capture_json(tmp_path):
    c1 = tmp_path / "01_A"
    c2 = tmp_path / "02_B"
    c3 = tmp_path / "03_Bad"
    for d in (c1, c2, c3):
        d.mkdir()
    (c1 / "capture.json").write_text(json.dumps({"provenance": {"take": "demo"}}), encoding="utf-8")
    (c2 / "capture.json").write_text(json.dumps({"provenance": {"take": "other"}}), encoding="utf-8")
    (c3 / "capture.json").write_text("{not-json", encoding="utf-8")

    assert common.captures_for("demo", tmp_path) == [c1]
    assert common.captures_for("demo", tmp_path / "nonexistent") == []

    patched = common.patch_capture_json([c1, tmp_path / "missing"], {"extra": 42})
    assert patched == [str(c1 / "capture.json")]
    doc = json.loads((c1 / "capture.json").read_text(encoding="utf-8"))
    assert doc["provenance"] == {"take": "demo", "extra": 42}


def test_write_obj(tmp_path):
    V = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    UV = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
    F = np.array([[0, 1, 2]])
    obj = tmp_path / "mesh.obj"
    common.write_obj(obj, {"floor": (V, UV, F)}, {"floor": "floor.png"})
    assert obj.exists() and obj.with_suffix(".mtl").exists()
    txt = obj.read_text(encoding="utf-8")
    assert "mtllib mesh.mtl" in txt and "f 1/1 2/2 3/3" in txt
    assert "map_Kd floor.png" in obj.with_suffix(".mtl").read_text(encoding="utf-8")
