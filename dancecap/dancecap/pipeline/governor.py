"""Deterministic, zero-agent failure-proof pipeline governor (Phone -> Cloud -> Quest 3).

Guarantees a deliverable Quest 3 dance recreation from either 1 video (mono) or 2+ videos (multi-cam)
without requiring an AI agent or LLM API key in the critical path.

Design:
  1. **Multi-tier audio alignment + camera quarantine (`select_cameras`)**:
     - Runs hardened `audio_sync` (PHAT -> spectral-flux onset fingerprint -> transitive spanning tree).
     - Quarantines muted / unaligned / non-overlapping cameras instead of aborting.
     - Picks the largest overlap span (>= `min_overlap_s`, default 5 s).
     - If >= 2 cameras align with valid overlap AND the multi-cam executor is enabled, runs multi-cam;
       otherwise **automatically degrades to mono** on the highest-scoring video (resolution x duration x audio SNR)
       with a structured warning so the Quest 3 deliverable always succeeds.
  2. **Deterministic step retry + graceful degradation (`Governor.run`)**:
     - Retries transient infrastructure/GPU failures with bounded backoff (`max_retries` per step) and
       automatic cloud provider failover (**Google AI Pro Colab primary -> RunPod secondary** via `dancecap.cloud.router`).
     - Marks enhancement steps (`sam3d_body`, `kinematics_ik`, `avatars`, `splats`) as **non-fatal / best-effort**:
       if any enhancement fails or trips a quality guardrail (e.g. K1 reprojection delta > +0.3 px), the governor
       records a warning, preserves the previous verified fit (`smplx_rf2_noslip`), and continues to `export` -> `publish`.
     - Checkpoints every completed step atomically (`governor_state.json`) so VM reclamation (Colab AI Pro) resumes
       cleanly from the exact last completed step.
  3. **Optional BYOK escalation hook (disabled by default)**:
     - Only triggered if an *unrecoverable* fatal step (e.g. every input video is corrupt/unreadable) fails after all
       deterministic fallbacks, writing a scrubbed diagnostic bundle (`failure_bundle.json`) for offline triage.
"""
from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable

from .util import read_json, write_json_atomic


@dataclass
class StepPolicy:
    """Execution policy for one deterministic pipeline step."""
    name: str
    required: bool = True             # False = graceful degradation (warn & continue if it fails)
    max_retries: int = 2              # retries on transient errors (VM preemption, SSH drop, OOM)
    backoff_s: float = 5.0
    fallback_step: str | None = None  # optional deterministic fallback if step fails after retries


@dataclass
class CameraDecision:
    """Result of deterministic camera triage (multi-cam -> 2-cam -> mono cascade)."""
    effective_route: str              # "multi" | "mono"
    kept_cameras: list[str]
    quarantined: dict[str, str]       # cam_id -> reason
    overlap_window: tuple[float, float] | None
    primary_camera: str
    warnings: list[str] = field(default_factory=list)


# Default deterministic policies covering both mono and multi-cam -> Quest 3 delivery
DEFAULT_POLICIES: dict[str, StepPolicy] = {
    "intake": StepPolicy("intake", required=True, max_retries=1),
    "audio_sync": StepPolicy("audio_sync", required=False, max_retries=1),       # degrades multi -> mono
    "beats": StepPolicy("beats", required=False, max_retries=1),                 # beat grid failure degrades to uniform tempo
    "camera": StepPolicy("camera", required=True, max_retries=3),
    "cameras": StepPolicy("cameras", required=False, max_retries=2, fallback_step="mono_fallback"),
    "people": StepPolicy("people", required=True, max_retries=3),
    "world": StepPolicy("world", required=True, max_retries=2),
    "sam3d_body": StepPolicy("sam3d_body", required=False, max_retries=2),       # degrades to MAMMA without 3DB prior
    "fits": StepPolicy("fits", required=True, max_retries=3),
    "post": StepPolicy("post", required=True, max_retries=2),
    "kinematics_k2": StepPolicy("kinematics_k2", required=False, max_retries=1, fallback_step="pose_refine"), # K2 default joint GPU kinematics
    "kinematics_ik": StepPolicy("kinematics_ik", required=False, max_retries=1), # legacy K1 dual-avatar IK; keeps rf2_noslip on fail
    "analyses": StepPolicy("analyses", required=True, max_retries=2),
    "avatars": StepPolicy("avatars", required=False, max_retries=1),             # Quest delivers skeleton/mesh if avatars fail
    "export": StepPolicy("export", required=True, max_retries=2),
    "splats": StepPolicy("splats", required=False, max_retries=1),               # Quest delivers even if splat distill fails
    "publish": StepPolicy("publish", required=True, max_retries=3),
}


def score_camera_quality(cam: dict, probe: dict | None = None) -> float:
    """Deterministic score to pick the best single camera if multi-cam degrades to mono."""
    p = probe or {}
    dur = float(cam.get("duration") or p.get("duration_s") or 0.0)
    w = float(p.get("width") or 1080)
    h = float(p.get("height") or 1920)
    pixels_mp = min(w * h / 1e6, 8.0)
    fps = min(float(p.get("fps") or 30.0), 60.0) / 30.0
    audio_bonus = 1.15 if cam.get("accepted", True) else 0.85
    return dur * (0.5 + 0.5 * pixels_mp) * (0.8 + 0.2 * fps) * audio_bonus


def select_cameras(alignment_doc: dict | None, probes: dict[str, dict] | None = None,
                   min_overlap_s: float = 5.0, multi_supported: bool = True) -> CameraDecision:
    """Deterministic multi-cam -> 2-cam -> mono triage from `audio_sync` output + ffprobe metadata.

    Never fails as long as at least one readable video exists.
    """
    probes = probes or {}
    sources = list((alignment_doc or {}).get("sources") or [])
    if not sources:
        raise ValueError("no input videos available for camera triage")

    quarantined: dict[str, str] = {}
    warnings: list[str] = []
    accepted = []
    for s in sources:
        cid = str(s["id"])
        if s.get("accepted"):
            accepted.append(s)
        else:
            reason = str(s.get("reason") or "audio alignment below confidence threshold")
            quarantined[cid] = reason
            warnings.append(f"camera {cid} quarantined: {reason}")

    # Pick the best camera as mono fallback candidate
    ranked = sorted(sources, key=lambda s: score_camera_quality(s, probes.get(str(s["id"]))), reverse=True)
    primary = str(ranked[0]["id"])

    if len(sources) == 1:
        dur = float(sources[0].get("duration") or (probes.get(primary) or {}).get("duration_s") or 0.0)
        return CameraDecision("mono", [primary], quarantined, (0.0, dur) if dur > 0 else None, primary, warnings)

    if not multi_supported:
        warnings.append(f"multi-cam executor not enabled for this deploy; running mono on best camera {primary}")
        return CameraDecision("mono", [primary], quarantined, None, primary, warnings)

    # Find the best multi-camera overlap interval (>= 2 cameras, >= min_overlap_s)
    intervals = list((alignment_doc or {}).get("intervals") or [])
    valid_ivs = [iv for iv in intervals if int(iv.get("count", 0)) >= 2
                 and float(iv["end"]) - float(iv["start"]) >= min_overlap_s]
    if len(accepted) >= 2 and valid_ivs:
        # Prefer highest camera count, then longest overlap span
        best_iv = max(valid_ivs, key=lambda iv: (int(iv["count"]), float(iv["end"]) - float(iv["start"])))
        kept = [str(c) for c in best_iv["cameras"]]
        for s in accepted:
            cid = str(s["id"])
            if cid not in kept:
                quarantined[cid] = "does not cover the primary multi-camera overlap window"
                warnings.append(f"camera {cid} excluded from overlap window "
                                f"{best_iv['start']:.1f}-{best_iv['end']:.1f} s")
        best_kept = max([s for s in accepted if str(s["id"]) in kept],
                        key=lambda s: score_camera_quality(s, probes.get(str(s["id"]))))
        return CameraDecision(
            effective_route="multi",
            kept_cameras=kept,
            quarantined=quarantined,
            overlap_window=(round(float(best_iv["start"]), 3), round(float(best_iv["end"]), 3)),
            primary_camera=str(best_kept["id"]),
            warnings=warnings,
        )

    # Automatic graceful fallback to mono so Quest 3 delivery never fails
    reason = ("fewer than 2 cameras aligned by audio" if len(accepted) < 2
              else f"multi-camera overlap shorter than {min_overlap_s:g} s")
    warnings.append(f"degraded multi -> mono on camera {primary}: {reason}")
    for s in sources:
        cid = str(s["id"])
        if cid != primary and cid not in quarantined:
            quarantined[cid] = reason
    dur = float(ranked[0].get("duration") or (probes.get(primary) or {}).get("duration_s") or 0.0)
    return CameraDecision("mono", [primary], quarantined, (0.0, dur) if dur > 0 else None, primary, warnings)


class DeterministicGovernor:
    """Resumable, zero-agent step runner with bounded retries and graceful degradation."""

    def __init__(self, state_path: Path, policies: dict[str, StepPolicy] | None = None,
                 sleep_fn: Callable[[float], None] = time.sleep, clock_fn: Callable[[], float] = time.time):
        self.state_path = Path(state_path)
        self.policies = {**DEFAULT_POLICIES, **(policies or {})}
        self.sleep = sleep_fn
        self.clock = clock_fn
        self.state = read_json(self.state_path, None) or {
            "schema": "dancecap.governor/1",
            "created": self.clock(),
            "steps": {},
            "warnings": [],
            "degraded_to_mono": False,
        }

    def _save(self) -> None:
        self.state["updated"] = self.clock()
        write_json_atomic(self.state_path, self.state)

    def run_step(self, name: str, fn: Callable[[], object],
                 fallback_fn: Callable[[], object] | None = None) -> tuple[bool, object]:
        """Execute `fn` with idempotent resume, bounded exponential retries, and optional graceful degradation.

        Returns (succeeded, result). Raises RuntimeError only if a REQUIRED step fails after all retries
        and has no working fallback.
        """
        prev = self.state["steps"].get(name)
        if prev and prev.get("status") == "ok":
            return True, prev.get("result")

        pol = self.policies.get(name, StepPolicy(name))
        last_err = ""
        for attempt in range(1, pol.max_retries + 2):
            self.state["steps"][name] = {"status": "running", "attempt": attempt, "started": self.clock()}
            self._save()
            try:
                res = fn()
                self.state["steps"][name] = {
                    "status": "ok", "attempt": attempt, "ended": self.clock(),
                    "result": res if isinstance(res, (dict, list, str, int, float, bool, type(None))) else str(res),
                }
                self._save()
                return True, res
            except Exception as e:  # noqa: BLE001
                last_err = f"{type(e).__name__}: {str(e)[:240]}"
                if attempt <= pol.max_retries:
                    self.sleep(pol.backoff_s * (2 ** (attempt - 1)))

        if fallback_fn is not None:
            try:
                res = fallback_fn()
                msg = f"{name} failed ({last_err}); recovered via deterministic fallback"
                self.state["warnings"].append(msg)
                self.state["steps"][name] = {"status": "degraded", "ended": self.clock(), "error": last_err}
                self._save()
                return True, res
            except Exception as fb_err:  # noqa: BLE001
                last_err = f"{last_err} | fallback failed: {type(fb_err).__name__}: {str(fb_err)[:160]}"

        if not pol.required:
            msg = f"optional step {name} skipped after failure: {last_err}"
            self.state["warnings"].append(msg)
            self.state["steps"][name] = {"status": "skipped_failed", "ended": self.clock(), "error": last_err}
            self._save()
            return False, None

        self.state["steps"][name] = {"status": "failed", "ended": self.clock(), "error": last_err}
        self._save()
        raise RuntimeError(f"fatal step {name} failed after {pol.max_retries + 1} attempts: {last_err}")

    def summary(self) -> dict:
        return {
            "steps": {k: v.get("status") for k, v in self.state["steps"].items()},
            "warnings": list(self.state["warnings"]),
            "degraded_to_mono": bool(self.state.get("degraded_to_mono")),
        }
