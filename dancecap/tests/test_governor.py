"""Tests for failure-proof multi-tier audio_sync and deterministic pipeline governor."""
import numpy as np
import pytest

from dancecap.pipeline import audio_sync, governor


def _synth_music(dur_s: float, sr: int = audio_sync.SR, seed: int = 0) -> np.ndarray:
    """Synthetic rhythmic music track with percussive beats + harmonic melody."""
    rng = np.random.default_rng(seed)
    t = np.arange(int(dur_s * sr)) / sr
    y = np.zeros_like(t, dtype=np.float32)
    # 120 BPM irregular percussive hits (non-periodic accents so offset is unique!)
    beat_times = np.arange(0.5, dur_s - 0.5, 0.5)
    accents = rng.uniform(0.3, 1.5, size=len(beat_times))
    for bt, amp in zip(beat_times, accents):
        i0 = int(bt * sr)
        n = min(int(0.18 * sr), len(t) - i0)
        if n > 0:
            env = np.exp(-np.linspace(0, 8, n))
            y[i0:i0 + n] += (amp * env * rng.normal(0, 1, n)).astype(np.float32)
    # Add melodic sweep
    y += (0.25 * np.sin(2 * np.pi * (440 + 180 * np.sin(0.37 * t)) * t)).astype(np.float32)
    return y


def test_onset_fingerprint_recovers_reverberant_offset():
    """Tier-2 spectral-flux onset fingerprint recovers exact offset even under heavy room reverb + phase scrambling."""
    sr = audio_sync.SR
    ref = _synth_music(35.0, sr=sr, seed=1)
    true_offset = 4.25
    # Slice [4.25, 29.25] and simulate room reverb + AGC distortion
    i0, i1 = int(true_offset * sr), int((true_offset + 25.0) * sr)
    cam = ref[i0:i1].copy()
    # Multi-tap room reverb (destroys fine waveform phase, preserves onset envelope)
    reverb = np.zeros(int(0.12 * sr), dtype=np.float32)
    reverb[0] = 0.5
    reverb[int(0.023 * sr)] = 0.45
    reverb[int(0.057 * sr)] = 0.35
    reverb[int(0.091 * sr)] = 0.25
    cam = np.convolve(cam, reverb, mode="full")[:len(cam)]
    cam = np.tanh(2.5 * cam).astype(np.float32)  # phone AGC soft-clipping

    res = audio_sync.fit_source_onset(cam, ref, sr=sr)
    assert res["accepted"], f"onset sync failed: {res}"
    assert abs(res["offset"] - true_offset) < 0.04
    assert abs(res["slope"] - 1.0) < 0.005


def test_align_cameras_graph_transitive_and_bad_hub_rotation():
    """Graph aligner stitches transitive overlaps (C -> B -> A) and rotates away from a muted/corrupt longest video."""
    sr = audio_sync.SR
    master = _synth_music(60.0, sr=sr, seed=2)
    # Cam 01: longest (55 s) but dead/noise-only audio (simulates broken mic!)
    rng = np.random.default_rng(99)
    cam01 = rng.normal(0, 0.01, size=int(55.0 * sr)).astype(np.float32)
    # Cam 02: covers [0, 38 s]
    cam02 = master[0:int(38.0 * sr)].copy()
    # Cam 03: covers [10, 48 s] (overlaps cam02 by 28 s)
    cam03 = master[int(10.0 * sr):int(48.0 * sr)].copy()
    # Cam 04: covers [30, 58 s] (little overlap with cam02, strong overlap with cam03!)
    cam04 = master[int(30.0 * sr):int(58.0 * sr)].copy()

    hub, aligned = audio_sync.align_cameras_graph({"01": cam01, "02": cam02, "03": cam03, "04": cam04})
    assert hub != "01", "should rotate away from dead-mic longest camera"
    assert not aligned["01"]["accepted"], "dead-mic camera must be quarantined, not accepted"
    assert aligned["02"]["accepted"] and aligned["03"]["accepted"] and aligned["04"]["accepted"]
    # Check relative offsets between 02, 03, 04 match ground truth (+10 s and +30 s)
    o2, o3, o4 = aligned["02"]["offset"], aligned["03"]["offset"], aligned["04"]["offset"]
    assert abs((o3 - o2) - 10.0) < 0.05
    assert abs((o4 - o2) - 30.0) < 0.05


def test_select_cameras_quarantines_and_degrades_to_mono():
    """Multi-cam triage keeps valid overlapping cameras, or cleanly degrades to mono on best camera."""
    # Case 1: 3 cameras, 1 quarantined -> 2-cam multi
    doc = {
        "sources": [
            {"id": "01", "duration": 40.0, "accepted": True, "offset": 0.0, "slope": 1.0},
            {"id": "02", "duration": 38.0, "accepted": True, "offset": 2.0, "slope": 1.0},
            {"id": "03", "duration": 30.0, "accepted": False, "reason": "no audio track"},
        ],
        "intervals": [{"start": 2.0, "end": 40.0, "cameras": ["01", "02"], "count": 2}],
    }
    dec = governor.select_cameras(doc)
    assert dec.effective_route == "multi"
    assert dec.kept_cameras == ["01", "02"]
    assert "03" in dec.quarantined

    # Case 2: only 1 camera aligns -> automatic mono fallback on highest-quality camera
    doc2 = {
        "sources": [
            {"id": "01", "duration": 40.0, "accepted": True, "offset": 0.0, "slope": 1.0},
            {"id": "02", "duration": 35.0, "accepted": False, "reason": "different song"},
        ],
        "intervals": [{"start": 0.0, "end": 40.0, "cameras": ["01"], "count": 1}],
    }
    dec2 = governor.select_cameras(doc2)
    assert dec2.effective_route == "mono"
    assert dec2.kept_cameras == ["01"]
    assert any("degraded multi -> mono" in w for w in dec2.warnings)


def test_governor_retries_resumes_and_degrades_optional_steps(tmp_path):
    """Governor retries transient errors, skips failed optional steps without crashing, and resumes from checkpoints."""
    st = tmp_path / "gov.json"
    gov = governor.DeterministicGovernor(st, sleep_fn=lambda _: None)

    calls = {"fits": 0, "splats": 0}

    def flaky_fits():
        calls["fits"] += 1
        if calls["fits"] < 3:
            raise ConnectionError("Colab VM reclaimed")
        return {"chunks": 2}

    ok, res = gov.run_step("fits", flaky_fits)
    assert ok and res == {"chunks": 2} and calls["fits"] == 3

    # Re-loading governor from disk must skip already-completed `fits` (idempotent resume!)
    gov2 = governor.DeterministicGovernor(st, sleep_fn=lambda _: None)
    ok2, res2 = gov2.run_step("fits", lambda: (_ for _ in ()).throw(AssertionError("should not re-run")))
    assert ok2 and res2 == {"chunks": 2}

    # Optional enhancement (`kinematics_ik`, `splats`) failing must warn & continue, never block Quest delivery
    ok_k, _ = gov2.run_step("kinematics_ik", lambda: (_ for _ in ()).throw(RuntimeError("QP diverged")))
    assert not ok_k
    assert any("kinematics_ik" in w for w in gov2.summary()["warnings"])

    # Required step with working fallback recovers cleanly
    ok_pub, r_pub = gov2.run_step("publish", lambda: (_ for _ in ()).throw(TimeoutError("S3 timeout")),
                                  fallback_fn=lambda: {"published": True})
    assert ok_pub and r_pub == {"published": True}
    assert gov2.summary()["steps"]["publish"] == "degraded"
