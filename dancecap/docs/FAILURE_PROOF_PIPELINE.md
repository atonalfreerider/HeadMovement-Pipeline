# Failure-Proof Deterministic Mono & Multi-Cam Pipeline (Phone → Cloud → Quest 3)

**Date:** 2026-11-27  
**Goal:** Guarantee that any recording launched from the ClassCap phone app (1 phone *or* 2+ phones) processes end-to-end without AI-agent babysitting and delivers a playable 3D dance recreation to the Quest 3 headset—running primarily on **Google AI Pro (Colab)** with **RunPod** as secondary fallback.

---

## 1. Verdict: Deterministic Zero-Agent Governor vs. Agentic Governor

**Recommendation: Use the Deterministic Zero-Agent Governor (`dancecap/pipeline/governor.py` + hardened `audio_sync.py`) as the default — NO AI agent or LLM API key is required in the critical path.**

| Dimension | Deterministic Zero-Agent Governor *(Preferred & Built)* | Agentic LLM Governor *(Optional Post-Failure Triage Only)* |
|---|---|---|
| **Reliability & Determinism** | 100% reproducible state machine, bounded retries, explicit quality guardrails, zero hallucinated commands. | Can loop, hallucinate CLI flags, or misread logs; adds external API latency/failure domain. |
| **Security & Keys** | Zero LLM API keys on phone or pods; only existing Keystore vault credentials (`CREDENTIALS_AND_COLAB_FIRST.md`). | Requires storing an LLM API key on phone/orchestrator pod and granting tool execution rights. |
| **Handles Real-World Failure Modes?** | **Yes** — via the 4-tier audio fingerprint cascade, camera quarantine, multi→2-cam→mono fallback, non-fatal enhancement steps, and Colab→RunPod failover below. | Only adds marginal value on the <1% truly novel/pathological failures (corrupt codecs, unseen container layouts) where a human/offline agent inspects logs anyway. |

---

## 2. How Failure-Proof Completion Is Guaranteed (Zero Agent)

### Layer 1: Multi-Tier Failure-Proof Audio Fingerprint Alignment ([audio_sync.py](../dancecap/pipeline/audio_sync.py))
Multi-camera phone recordings frequently suffer from club/studio bass reverb, phone AGC clipping, muted mics, short clips, or staggered start times. `audio_sync.py` now runs a **4-stage deterministic cascade**:

1. **Tier 1 — Broadband PHAT Cross-Correlation** (`250–3000 Hz`, `|X|^0.7` whitening, 9 anchors, linear clock fit `reference_time = slope * source_time + offset`, `|slope - 1| < 0.005`).
2. **Tier 2 — Reverb-Invariant Spectral-Flux Onset Fingerprint (`fit_source_onset`)**: If PHAT fails (common in reverberant dance studios where raw waveform phase is scrambled), automatically falls back to a 50 Hz 3-band log-compressed spectral-flux onset envelope (`120–500`, `500–1800`, `1800–3800 Hz`) with sub-frame parabolic peak interpolation and MAD z-score gating.
3. **Tier 3 — Automatic Hub Rotation & Transitive Spanning-Tree Stitching (`align_cameras_graph`)**:
   - If camera `C` only overlaps camera `B` (not the reference `A`), composes affine clocks transitively (`C -> B -> A`).
   - If the default longest video has a dead/corrupt mic (0 cameras align), automatically rotates through alternate hub cameras and selects the largest connected component.
4. **Tier 4 — Camera Quarantine**: Any video with no audio, a different song, or insufficient overlap is quarantined with a structured warning instead of aborting the job.

### Layer 2: Guaranteed-Delivery Route Cascade (`Multi-Cam → 2-Cam → Mono`) ([governor.py](../dancecap/pipeline/governor.py))
`select_cameras()` guarantees that **as long as at least one video is readable**, the job ALWAYS produces a Quest 3 deliverable:

```
Phone uploads N videos (N = 1..8)
   │
   ├── N == 1 ──> Mono Route (already verified live end-to-end: j20261127-064529-5d79, 15.1 min, $0.21)
   │
   └── N >= 2 ──> Multi-Tier Audio Fingerprint Alignment (PHAT -> Onset -> Spanning Tree)
                     │
                     ├── >= 2 cameras synced with >= 5 s overlap (and multi executor enabled)
                     │      └──> Multi-Cam Route on synced subset (quarantined cams logged in warnings)
                     │             └── If room/camera calibration drops < 2 valid cameras:
                     │                   AUTOMATIC FALLBACK ──> Mono Route on best camera!
                     │
                     └── < 2 cameras synced (or < 5 s overlap)
                            └──> AUTOMATIC FALLBACK ──> Mono Route on highest-scoring camera
                                 (scored by duration × resolution × fps × audio quality)
```

### Layer 3: Resumable Step Checkpointing, Provider Failover & Non-Fatal Enhancements
Managed by `DeterministicGovernor` (`governor_state.json`, atomic writes):
- **Colab-First with Automatic RunPod Failover:** Every GPU step routes through `dancecap.cloud.router` (`prefer_primary_provider = True`: Google AI Pro Colab `G4 / A100 / L4` first at `$0` marginal cash → automatic fallback to RunPod `EU-RO-1` volume if Colab is out of units, unavailable, >12 h, or reclaimed). Because every completed step is checkpointed atomically, a Colab VM reclamation resumes cleanly from the last completed step rather than restarting from scratch.
- **Required vs. Non-Fatal (Best-Effort) Steps (`DEFAULT_POLICIES`):**
  - **Required (retried 2–3× with exponential backoff):** `intake`, `camera`, `people`, `world`, `fits`, `post`, `analyses`, `export`, `publish`.
  - **Non-Fatal Enhancements (warn & continue if failed, NEVER block Quest 3 delivery):**
    - `beats` (falls back to uniform tempo grid),
    - `sam3d_body` prior (falls back to prior-free MAMMA or ExMR),
    - `kinematics_ik` (K1 dual-avatar MuJoCo+Mink refinement — automatically falls back to `smplx_rf2_noslip` if any guardrail trips!),
    - `avatars` (LHM++) & `splats` (Quest 10k distill — Quest 3 still receives the full animated 3D skeleton/mesh capture if splat build runs out of time/budget).

---

## 3. Remaining Engineering Work to Unlock Full Unattended Multi-Cam from ClassCap

Today's **mono route** already runs 100% unattended from ClassCap → Cloud → Quest 3 (`PHONE_CLOUD_JOBS.md` §10). To run **multi-cam (2–3 phones)** unattended through the same phone button without falling back to mono, the remaining code items are purely deterministic engineering (no AI agent required):

1. **Generic 2–3 phone camera registration** (replacing take-specific `recap_cameras` / `carlos_aline` paths with a unified `cameras/multicam_generic.py` using `twocam_solve` + `HSfM`-style dancer-correspondence alignment when background overlap is low, plus chirality/reprojection quarantine).
2. **Generic multi-view chunk profile** (parameterizing `farm/recap_profile.py` so any take name and synced camera set runs through `mamma_dyn` + `pose_refine` E2b + `kinematics_ik` K1).
3. **CloudJob schema v2 (`dancecap.cloudjob/2`)**: allow `route: "auto" | "multi" | "mono"` and `inputs: [1..8]` in `cloudjob/schema.py`, `cloudjob/entry.py`, and ClassCap's multi-video batch picker.

*(Optional BYOK Diagnostic Escalation: If desired later for offline triage of the <1% unrecoverable failures—e.g., corrupted MP4 headers—a scrubbed `failure_bundle.json` can be sent to a user-supplied `GEMINI_API_KEY` stored only in Android Keystore / RunPod Secrets, never hardcoded or committed to git.)*
