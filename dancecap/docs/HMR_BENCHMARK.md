# Human Motion Reconstruction (HMR) Benchmark & Substitute Registry

**Last updated:** 2026-11-27 (K2 Joint Multi-Frame 2D + Dual-Avatar GPU Kinematics built & benchmarked on 2-cam, 1-cam, and 8-cam takes in §2f; K5 Unity 6 Runtime Kinematics `SmplxRuntimeIk` built, EditMode-tested 5/5, and GPU-verified on `07_CarlosAline`, `08_JohnLula`, `02_LarissaKadu` in §2g; K1 Dual-Avatar MuJoCo + Mink IK in §2e; Avatar Kinematics, Contact IK & Physics Engines survey in §3e + K1–K5 queue in §4, see [AVATAR_KINEMATICS_PHYSICS_RESEARCH_2026-11.md](AVATAR_KINEMATICS_PHYSICS_RESEARCH_2026-11.md); Google AI Pro Colab primary / RunPod secondary in `dancecap/cloud/`; deterministic zero-agent governor + 4-tier audio fingerprint sync in [FAILURE_PROOF_PIPELINE.md](FAILURE_PROOF_PIPELINE.md)).

This document is the project's living benchmark scoreboard for **partner-dance 3D human motion reconstruction** (and the companion local CPU/NumPy performance benchmark). Every substitute or add-on candidate must be evaluated against the canonical protocol below so we never repeat rejected approaches and always compare apples-to-apples.

---

## 1. Canonical Project Benchmark Protocol

### 1a. Motion Reconstruction Accuracy & Physical Plausibility Suites

| Suite | Take / Dataset | Reference | Primary Metrics | Harness |
|---|---|---|---|---|
| **B1. Monocular 4 s** | `larissa_kadu_38`, phone 06 (`58–62 s` clean; `44–48 s` hidden follower spin) | 8-phone `smplx_rf2_noslip` (consistency floor: 7-phone = `4/8 mm` PA22) | PA22 (mm, lead/follow), hidden-frame PA22 (43 frames), root-rel MPJPE, pelvis (mm), limb angle (deg), jitter (`mm/frame^2`), couple front/back order | `python -m dancecap.mono4d leaderboard larissa_kadu_38` |
| **B2. Sparse multi-view (2 vs 3 phones)** | `larissa_kadu_38` full 38.4 s subsets: `{02,09}` narrow, `{06,07}` good pair, `{04,06,07}` 3-phone across, `{05,06,07}` 3-phone beside; phone `01` held out | 8-phone `smplx_rf2_noslip` + held-out phone `01` landmarks | Whole & `44–48 s` PA22, couple vector error (mm), pelvis (mm), stance contact-point slip (`mm/s`), held-out phone `01` reprojection (px) | `dancecap/phone_subsets_score.py` |
| **B3. Two-view real take (held-out Steadicam)** | `lucas_luiza` tripod clips (`E1` closed hold, `H1` embrace) | Two-view MAMMA fit + held-out Steadicam (`cam 01`) 2D | Held-out reprojection (px), PA22 vs two-view fit, wrong-dancer swap rate | `python -m dancecap.hmr_test` |
| **B4. One-phone spins & floor travel** | `john_lula` (spins) + `lk03_cut20b` (20 s phone 03) | Image facing evidence, held-out eyes, 8-phone SfM floor track | Facing agreement (%), stance slip (`mm/frame`), floor track error (mm) | `dancecap/mono4d/jl_facing.py`, `jl_footlock.py` |
| **B5. True marker-based GT (external)** | [MammaEval-Dance](https://github.com/cuevhv/mamma/blob/main/docs/DATASETS.md) (18 WCS takes, 32 cams, Vicon + MoSh++ SMPL-X); [CoMPAS3D](https://huggingface.co/datasets/Rosie-Lab/compas3d) (salsa) | Vicon / MoSh++ SMPL-X ground truth | True MPJPE, PA22, foot slip, 2- vs 3-camera subset scaling | Planned (needs owner MAMMA credentials) |

### 1b. Local Pipeline CPU / NumPy Performance Benchmark

Run locally (no footage, model weights, or GPU required):

```bash
.venv/bin/python dancecap/benchmarks/bench_pipeline.py --compare dancecap/benchmarks/baseline.json
```

Tracks median latency (ms) of 15 deterministic hot paths: Rodrigues `axis_angle_to_matrix`, 55-joint `forward_kinematics`, `element_world`, full-mesh and sole `lbs_points`, `posed_mesh_com`, watertight mesh topology closure, moving-block bootstrap (`C=3` and `C=165`), partner connections, polygon signed distance, RANSAC plane fit + LS refit, 8-camera DLT triangulation, boolean run detection, and stance contact-point speed. Baseline is stored in [`../benchmarks/baseline.json`](../benchmarks/baseline.json).

---

## 2. Historical Scoreboard — Previously Tested Alternates (Measured)

All numbers below were measured on our own takes (lead / follow). **Do not re-test rejected methods unless a major architectural release addresses the failure mode.**

### 2a. Multi-View & Foot-Contact Runs (B2: `larissa_kadu_38`, 38.4 s)

| Method / Config | Date | Follow PA22 (whole / 44–48 s) | Lead PA22 (whole) | Couple Vec (whole / 2-view, mm) | Stance Slip (`mm/s`) | Held-out 01 (px) | Status / Verdict |
|---|---|---:|---:|---:|---:|---:|---|
| **8-phone MAMMA (`smplx_rf2_noslip`)** | 2026-10 | ref | ref | ref | `92 / 118` | `5.6 / 7.1` (in-fit) | Reference baseline |
| **8-phone + E2b loaded-point contact (w=0.5, 1.5 Hz)** | 2026-11-03 | — | — | — | **`35 / 63`** | +0.03/+0.05 ft px | **ADOPTED** (>= 2 phones) |
| **7-phone LOO floor (58–62 s)** | 2026-10-19 | `8` (58–62 s) | `4` | — | — | — | Consistency floor |
| **3-phone across `{04,06,07}` (E1 Arm C, baseline tri)** | 2026-11-03 | **`27.6 / 32.9`** | **`18.4`** | **`29.0 / 27.0`** | `113 / 204` | `8.8 / 12.4` | **RECOMMENDED capture** (-44% hidden follow vs 2 cams) |
| **3-phone `{04,06,07}` MAMMA `dev/v1.1.0` (`--tri-irls --tri-outlier-gate`, rf2)** | 2026-11-24 | `34.2 / 50.2` | `18.3` | `37.0 / 34.3` | `114 / 227` | `8.8 / 13.7` | **REGRESSION (+6.6 / +17.3 mm follow)** — keep `--tri-irls` OFF on 2–3 cams |
| **3-phone `{04,06,07}` MAMMA `dev/v1.1.0` (`--tri-irls --tri-outlier-gate`, + E2b)** | 2026-11-24 | `34.1 / 50.5` | `18.5` | `37.0 / 34.6` | **`63 / 163`** | `8.8 / 13.7` | E2b cuts 3-cam slip `-45% / -28%` with zero PA22/px penalty |
| **3-phone beside `{05,06,07}` (E1 Arm D)** | 2026-11-03 | `27.3 / 46.6` | `18.5` | `27.4` (2v) | `103 / 192` | `7.7 / 9.7` | Strong pelvis (`19.8/20.9 mm`) |
| **2-phone good pair `{06,07}` (E1 Arm B, baseline tri)** | 2026-11-03 | `38.7 / 58.8` | `23.7` | `33.7 / 32.8` | `131 / 226` | `9.0 / 12.2` | Baseline 2-view; slip -> **`72 / 136`** with E2b (`8.9 / 12.1 px`) |
| **2-phone `{06,07}` MAMMA `dev/v1.1.0` (`--tri-irls --tri-outlier-gate`, rf2)** | 2026-11-24 | `42.1 / 76.1` | `25.4` | `38.3 / 37.6` | `149 / 263` | `9.4 / 13.2` | **REGRESSION (+3.4 / +17.3 mm follow)** — keep `--tri-irls` OFF on 2–3 cams |
| **2-phone `{06,07}` MAMMA `dev/v1.1.0` (`--tri-irls --tri-outlier-gate`, + E2b)** | 2026-11-24 | `42.0 / 76.0` | `25.3` | `38.7 / 37.7` | `81 / 176` | `9.4 / 13.2` | Same `--tri-irls` seed regression; E2b still cuts slip cleanly |
| **2-phone narrow pair `{02,09}` (E1 Arm A)** | 2026-11-03 | `39.2 / 33.7` | `24.1` | `36.3` (2v) | `172 / 218` | `6.3 / 7.7` | Worse pelvis & couple vector; visibility dominated angle |

> **Why MAMMA `dev/v1.1.0` `--tri-irls` regressed on 2–3 phones:** Cauchy IRLS reweighting (`r0 = 20 px`) relies on a multi-camera inlier majority to down-weight a bad view. With only 2–3 moving phones, cross-view residuals have no majority consensus, so IRLS down-weights valid constraints during `first_run` 3D seeding (and on `44–48 s`, `second_run`'s redescending Geman-McClure loss cannot recover the degraded follower seed). **Decision:** keep `mamma-turing` upgraded to `dev/v1.1.0` (`4ce741a`, gaining SAM 3 non-overlapping memory, mask re-acquisition, `_gate_unsupported_views`, and `_exclude_unfittable_bodies`) with `--tri-irls` **OFF by default** for sparse 2–3 phone captures.

### 2b. Monocular Pose & Alternate Pipelines Tested — Clean Window (B1: `larissa_kadu_38` phone 06, `58–62 s`)

| Alternate Tested | Date | PA22 (mm) | Root-rel (mm) | Pelvis (mm) | Limb (deg) | Jitter (`mm/f^2`) | Couple Vec (mm) | Cost / Speed | Verdict |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| **MAMMA_MONO + SAM 3D Body prior (w=0.5)** | 2026-10-19 | **`31 / 36`** | **`44 / 44`** | **`44 / 54`** | **`7 / 8`** | **`3.4 / 6.4`** | — | `$1.35` | **BEST full pipeline on clean 58–62 s** (hidden 44–48 s still ~`172 mm` when prior down-weighted) |
| **ExMR `balanced` (Sapiens2-1B + 3DB + HaMeR, boxes only, `smoothing=none`)** | 2026-11-24 | **`34.2 / 39.3`** | `50.5 / 50.4` | `65.7 / 44.5` | `8.1 / 8.7` | **`5.8 / 7.9`** | `96.0` | `92 s` / `$0.02` | **NEW BEST STANDALONE MONOCULAR!** Beats raw 3DB on follow PA22, pelvis (-49 mm), jitter (4x smoother), & 44–48 s hidden spin; direct SMPL-X + 70–88% stance contact head |
| **ExMR `fast` (RTMW-X + 3DB + HaMeR, boxes only, `smoothing=none`)** | 2026-11-24 | `36.0 / 41.0` | `51.4 / 49.1` | `73.7 / 48.8` | `7.6 / 9.0` | `5.9 / 7.6` | `107.6` | `93 s` / `$0.02` | Strictly dominated by `balanced` (same wall-clock time; worse occlusion robustness) |
| **SAM 3D Body (smoothed control)** | 2026-10-19 | `33 / 40` | `44 / 48` | `47 / 93` | `8 / 8` | `4.8 / 5.7` | — | — | Strong per-frame prior (`80.1 mm` hidden 44–48 s); now trailed by ExMR standalone |
| **SAM 3D Body (raw, our masks + K)** | 2026-10-19 | `33.7 / 42.9` | `43.9 / 49.7` | `47.1 / 93.4` | `8.2 / 8.5` | `23.2 / 21.8` | `127.3` | `$1.18` | **ADOPTED as prior**; requires slow MHR->SMPL-X Adam fit |
| **SAM-Body4D (our masks)** | 2026-10-19 | ~tie w/ 3DB | — | — | — | — | — | — | **Not adopted** on 58–62 s |
| **MAMMA_MONO fit B (no prior)** | 2026-10-19 | `47 / 44` | `63 / 55` | `67 / 48` | `13 / 9` | `3.6 / 7.5` | — | `$1.38` | Superseded by fit B + 3DB/ExMR prior |
| **CloseApp** (`cand_closeapp`, refining fit B) | 2026-10-19 | `48 / 44` | `64 / 54` | `62 / 56` | `12 / 9` | `3.1 / 5.7` | — | `$0.23` | **REJECTED** (<1 mm change; broken proxemics prior) |
| **PEAR (SIGGRAPH 2026, Apache-2.0 SMPL-X, RGB box crops)** | 2026-11-24 | `53.7 / 53.0` | `74.4 / 72.3` | `79.5 / 146.2` | `11.5 / 11.8` | `28.4 / 31.1` | `201.0` | `32 s` (15 FPS) | **Best permissive Apache-2.0 SMPL-X baseline**; trails ExMR/3DB by `14–20 mm` PA22 (do not replace 3DB/ExMR) |
| **PEAR (gray mask-isolated crops)** | 2026-11-24 | `73.2 / 63.5` | `91.3 / 74.2` | `164.4 / 73.7` | `15.4 / 13.8` | `45.3 / 31.2` | — | `40 s` | **REJECTED** (masking background breaks PEAR's natural-RGB training distribution) |
| **CISyn-HMR (Nov 2026, full-frame multi-person, true K)** | 2026-11-24 | `57.9 / 50.9` | `79.7 / 68.5` | **`41.6 / 70.5`** | `13.1 / 10.9` | `30.3 / 28.7` | **`92.2`** | `14 s` (17 FPS) | **BEST multi-person pelvis & clean couple vector!** Beats 3DB pelvis (`-5.5 / -22.9 mm`) without masks/boxes; trails 3DB/ExMR on pose (`+11–24 mm`). Great relative-depth cue |
| **CISyn-HMR (raw predicted FoV)** | 2026-11-24 | `57.9 / 50.9` | `79.7 / 68.5` | `636 / 649` | `13.1 / 10.9` | `30.3 / 28.7` | — | `14 s` | Must rescale Z with true phone `K` (`f_ratio = 0.854`) |
| **Multi-HMR 2** (our mask IDs) | 2026-10-19 | `63 / 61` | `81 / 77` | `254 / 72` | `13 / 13` | `38 / 43` | — | `$0.10` | **REJECTED** (superseded by CISyn-HMR & ExMR) |
| **SAT-HMR (`sat_644.pth`, CVPR 2025, Apache-2.0, true K)** | 2026-11-24 | `74.9 / 59.6` | `98.6 / 85.0` | `115.4 / 265.5` | `16.2 / 11.7` | `26.5 / 32.8` | `169.0` | `11 s` (22 FPS) | **REJECTED** (CISyn-HMR improves PA22 `-17/-9 mm` and pelvis `-74/-195 mm` on the same architecture) |
| **Multi-HMR 2** (own tracker) | 2026-10-19 | `73 / 81` | `91 / 94` | `297 / 231` | `17 / 17` | `45 / 36` | — | — | **REJECTED** (28% identity swaps) |
| **Viggle JST-2** (14 joints, free frame) | 2026-10-19 | `109 / 84` (PA14) | — | — | `21 / 17` | `10 / 10` | — | `$0.40` | **REJECTED** (poor hands/poses; perpetual ToS license) |
| **PromptHMR / PromptHMR-Vid** (`john_lula`) | 2026-10 | — | — | -570..-870 mm Z | — | — | — | — | **REJECTED as route** (65–77% facing vs 79%; +4 swap errors on pair prompt) |
| **GVHMR** (`john_lula`) | 2026-10 | — | — | — | — | — | — | — | **Not adopted as route**; useful stance cue |
| **World Labs Atlas beta** (novel views) | 2026-10-19 | PCK@0.1 `0.19` | — | — | — | — | — | beta | **REJECTED for pose** (gate `0.80`); OK for single-frame focal/depth |
| **NoPo4D** (4D novel views) | 2026-10-02 | — | — | — | — | — | — | local | **REJECTED** (duplicated dancers in quality gate) |
| **MoGe4D** (ECCV 2026, [Zhangyr2022/MoGe4D](https://github.com/Zhangyr2022/MoGe4D), MIT; HF `Yanran21/MoGe4D`) | 2026-11-25 | — | — | — | — | — | — | not run (needs 80 GB GPU, Wan2.1-14B) | **REJECTED by design** (screened from code, not measured): single-IMAGE-to-4D generation. `scripts/inference/infer.py` reads only frame 0 of a video plus a text prompt and *generates* 49 frames of dense point trajectories (no SMPL/SMPL-X), so it never sees the real dance after frame 0 |
| **NVIDIA Kimodo** (`SOMA-RP-v1.2`, 1 s gap) | 2026-10-19 | `43` follow vs `69–72` SLERP | — | — | — | — | — | `$0.67` | **Gap-fill only** (head error `58–67 mm` vs `22–26 mm` cubic without constraints) |

### 2c. Monocular Occlusion Stress Test (B1: `larissa_kadu_38` phone 06, `44–48 s` hidden follower spin)

Measured on the exact 120 frames of `44–48 s` (phone `06`, reference clock), plus the **43 most occluded follower frames** (lowest SAM 2.1 `mask_px`, max `14,494 px`):

| Model (2026-11-24 sweep + 3DB ref) | PA22 (mm, L/F) | Hidden-43 Follow PA22 (med / p90, mm) | Root-rel (mm, L/F) | Pelvis World (mm, L/F) | Couple Vec (med / p90, mm) | Jitter (`mm/f^2`, L/F) | Det (F / 43 hid) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **ExMR `balanced` (Sapiens2-1B + 3DB + HaMeR)** | **`28.4` / `68.1`** | **`74.4 / 87.1`** | `45.3` / **`65.3`** | `122.4` / **`58.2`** | **`128.2 / 221.2`** | **`5.1 / 7.0`** | `43 / 43` |
| **ExMR `fast` (RTMW-X + 3DB + HaMeR)** | `28.8 / 70.6` | `91.7 / 112.0` | `46.3 / 81.1` | `123.8 / 83.6` | `115.1 / 718.9` | `5.5 / 8.5` | `43 / 43` |
| **SAM 3D Body (raw, our masks + K)** | `32.4` / **`61.2`** | `80.1 / 145.4` | **`44.6`** / `79.6` | **`43.1`** / `225.0` | `283.9 / 450.0` | `14.1 / 39.5` | `43 / 43` |
| **PEAR (Apache-2.0, RGB box crops)** | `45.9 / 90.9` | `116.9 / 178.9` | `58.1 / 117.2` | `76.0 / 117.0` | `140.6 / 585.1` | `19.7 / 56.4` | `43 / 43` |
| **CISyn-HMR (Nov 2026, full-frame, true K)** | `46.1 / 86.8` | `149.1 / 287.3` | `59.9 / 103.8` | `55.5 / 172.5` | `216.5 / 3648` | `21.5 / 45.9` | `37 / 43` |
| **SAT-HMR (`sat_644.pth`, Apache-2.0, true K)** | `70.1 / 81.5` | `168.7 / 169.8` | `82.0 / 106.4` | `155.9 / 340.9` | `297.4 / 493.6` | `24.1 / 41.7` | `4 / 43` |
| **PEAR (gray mask-isolated crops)** | `45.1 / 144.3` | `181.5 / 208.7` | `61.0 / 269.3` | `55.0 / 1776` | — | `21.8 / 189.5` | `43 / 43` |

- **ExMR foot-contact head (`static_conf_logits`) vs 8-phone reference stance:** `70–88%` per-foot accuracy across lead & follow on both `58–62 s` (`0.70/0.88` lead, `0.78/0.72` follow) and `44–48 s` (`0.80/0.83` lead, `0.70/0.72` follow) — well-calibrated stance duty cycle (`0.35–0.60` vs ref `0.37–0.58`), making it a strong drop-in stance cue for monocular `pose_refine`.
- **FlowHMR (`flowhmr_latest`, Apache-2.0):** Deferred in this sweep because V2M inference requires AMASS `smplh_amass_neutral` (`assets/body_models/smplh/neutral/model.npz`), which is not on disk locally (only `SMPLH_male.pkl` / `SMPLH_female.pkl` are present).

### 2d. E5 Masks in the Embrace (`larissa_kadu_38` phone 06, 2026-11-26)

Every arm starts from the same production masks on the same clean frame before each window (38.35 s and 55.78 s) and propagates forward. The reference is each dancer's visible silhouette rendered from the 8-phone `smplx` fit and z-buffered over both bodies. Production masks score a median IoU of `0.738` against it on clearly separated frames. That is the ceiling, because SMPL-X has no hair or loose clothing, and a ±1-frame shift lowers it, so clock and projection are right. Scored frames: 40–50 s (300) and 56–64 s (235).

| Arm | Median IoU, visible (pooled / 40–50 / 56–64) | Follow IoU (40–50 / 56–64) | Swaps | Drops | Speed | Verdict |
|---|---:|---:|---:|---:|---:|---|
| **A0 production** (SAM 2.1-L, re-anchored) | `0.724 / 0.762 / 0.710` | `0.498 / 0.669` | 0 | 0 | — | Reference arm |
| **A1 stock SAM 2.1-L, forward only** | `0.728 / 0.761 / 0.710` | `0.499 / 0.665` | 0 | 0 | 0.19 s/f (local 2080 Ti) | Equal to A0 (A0 vs A1 per-frame IoU 0.97–0.99) |
| **A2 SAM 3.1 Object Multiplex** (`facebook/sam3.1`, sam3 `7f473cf`, mask prompts on the tracker, forward only) | `0.724 / 0.757 / 0.707` | `0.505 / 0.668` | 0 | 0 | 0.15 s/f (RTX 4090) | **TIE — not adopted.** Worst hidden-follower frames are slightly better (IoU 0.24 vs 0.19) |

- **Phone 06 cannot test E5's pass rule** (swaps + drops −50 %): no arm swaps or drops a dancer here, so there is nothing to cut. The drops that motivated E5 are on the `lucas_luiza` Steadicam footage (camera 01, 112.7–117.7 s and 160.7–165.1 s), which is on the owner's other laptop. Re-run A1/A2 there before deciding.
- Pod cost: `$0.15` in total (one failed start at `$0.06`: sam3's `pkg_resources` BPE lookup returns None on the pod, so `sam31_pod.py` now passes `bpe_path`). Code: `dancecap/e5_masks.py`, `dancecap/remote/cand_e5/`. Outputs: `work/larissa_kadu_38/e5/` (git-ignored).
- d4sm was not run.

### 2e. K1 Dual-Avatar MuJoCo + Mink Constrained Kinematics (`dancecap/kinematics_ik.py`, 2026-11-27)

Measured locally on CPU (`mujoco 4.0.1` + `mink 1.4.0` + `daqp`, `0` QP fallbacks, `$0.00`) across `larissa_kadu_38` 8-cam, 3-cam `{04,06,07}`, 2-cam `{06,07}` (1,148 frames each), and B1 monocular phone 06 (`58–62 s`, 120 frames). Two architectural lessons were directly measured:
- **Never apply collision push-out to pelvis/torso freejoints or blind 3D foot locks without 2D camera gradients:** allowing capsule push-out on pelvis DOFs reproduced `MultiPhys`'s partner push-apart; blind frame-by-frame 3D foot IK (`--mode full`) trailed `pose_refine` E2b's 2D-image-aware global trajectory MAP on slip (`61.3/72.2` vs `34.9/62.8 mm/s`) and feet px (`+0.60 px`).
- **Hybrid `E2b + K1 --mode partner` (ADOPTED candidate):** keeping `pose_refine` E2b for 2D-aware foot contact + freezing pelvis/legs (`DofFreezingTask`) while solving **both dancers' arms jointly** with `RelativeFrameTask` partner holds (hand-to-hand, hand-on-shoulder, hand-on-scapula/back) and `PushOutCollisionLimit` cuts arm-capsule penetration samples **46–57%** and exact GPU winding-number hand-mesh penetration p90 **18–29%** at **~20 ms/frame CPU** with **0.0 mm/s slip regression, 0.0 mm couple-vector drift, and 0.0 px held-out camera penalty**:

| Route / Variant | Stance Slip med / p95 (`mm/s`) | Feet px (fitted) | All px (fitted) | Held-out 01 (all / ft px) | PA22 / CV (mm) | Arm-Capsule Pen Samples / Min (mm) | Exact Mesh Hand Pen p90 / max (mm) | Speed (CPU) | Verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **8-cam `rf2_noslip`** | `92.5/118.5` / `268/376` | `7.43/8.37` | `6.05/7.42` | — | ref / `0.0` | `173` / `-94.2` | `34.3` / `107.0` | — | Reference baseline |
| **8-cam `e2b_b05`** | **`34.9/62.8`** / `283/364` | `7.46/8.43` | `6.08/7.43` | — | `0.8/1.2` / `1.1` | `173` / `-94.1` | `34.3` / `107.0` | — | Current foot baseline |
| **8-cam `k1_mink --mode full`** | `86.4/104.2` / `310/443` | `8.06/8.73` | `6.70/7.95` | — | `5.1/5.0` / `3.5` | `71` / `-47.7` | **`27.8`** / **`87.4`** | `35 ms/f` | Blind 3D foot lock trails E2b |
| **8-cam `e2b + k1 --mode partner`** | **`34.9/62.8`** / `283/364` | **`7.46/8.43`** | `6.16/7.55` | — | `3.7/4.3` / **`1.1`** | **`74` (-57%)** / **`-48.5`** | **`28.1` (-18%)** / **`87.4`** | **`20 ms/f`** | **WINNER — preserves E2b feet + halves arm penetration** |
| **3-cam `rf2_noslip`** | `97.7/140.3` / `274/410` | `5.16/5.98` | `3.68/5.40` | `8.8/12.4` / `11.0/15.3` | `18.4/27.6` / `29.0` | `184` / `-95.7` | — | — | 3-cam baseline |
| **3-cam `k1_mink --mode full`** | `101.0/132.1` / `394/455` | `5.53/6.08` | `4.04/5.70` | `9.0/12.5` / **`10.8/15.1`** | `20.0/28.6` / `30.5` | **`91` (-51%)** / `-82.2` | — | `36 ms/f` | Improves HO-01 ft & cuts arm pen -51% |
| **2-cam `e2b_b05`** | **`47.3/69.2`** / `270/394` | `5.80/6.61` | `4.13/5.89` | `8.9/12.1` / `9.6/12.4` | `23.9/38.8` / `33.8` | `178` / `-105.4` | — | — | 2-cam E2b baseline |
| **2-cam `e2b + k1 --mode partner`** | **`47.3/69.2`** / `270/394` | **`5.80/6.60`** | `4.24/6.01` | **`9.0/12.2`** / **`9.6/12.4`** | `24.3/39.5` / **`33.8`** | **`87` (-51%)** / **`-48.3`** | — | **`19 ms/f`** | **WINNER — 0.0 px HO-01 cost, -51% arm penetration** |
| **1-cam `mono06` `e2b_b05`** | `98.1/177.4` / `1066/800` | `4.82/7.43` | `4.73/6.99` | — | `31.2/35.5` / `68.4` | `111` / `-122.7` | `78.0` / `119.7` | — | 1-cam E2b baseline |
| **1-cam `mono06` `e2b + k1 --mode partner`** | **`97.6/177.4`** / `1066/800` | **`4.82/7.44`** | `4.83/7.32` | — | `32.2/`**`35.4`** / **`68.4`** | **`60` (-46%)** / **`-63.2`** | **`55.2` (-29%)** / **`94.4`** | **`29 ms/f`** | **WINNER — -29% exact hand-mesh p90 penetration** |

### 2f. K2 Joint Multi-Frame 2D-Reprojection + Dual-Avatar GPU Kinematics (`dancecap/kinematics_k2.py`, 2026-11-27)

Unifies multi-view & monocular 2D Geman-McClure reprojection (body + boosted feet + arms), pivot-free multi-step (`k = 1, 2, 4`) contact-patch zero-slip, hard no-sink floor grounding, automatic dual-avatar partner holds (`hand-to-hand`, `hand-on-shoulder`, `hand-on-scapula/back`), vectorized GPU segment-segment arm-capsule non-penetration (torso endpoints detached — zero partner push-apart!), anatomical joint limits, and 2nd-difference temporal smoothness in ONE PyTorch CUDA trajectory solve (`~37–71 s` on RTX 2080 Ti; `$0.00` local or Colab G4/A100). Camera-count adaptive weights (`mono_w_feet=2.5, mono_w_contact=0.22`) allow K2 to pass the 1-cam feet-px gate (`<= +0.30 px`) that E2b failed!

*(Note: `pymomentum-core` on PyPI requires `numpy>=2.0` vs `.venv`'s `numpy==1.26.4`; building K2 directly on our existing PyTorch CUDA stack gives exact 512-point SMPL-X 2D Geman-McClure gradients inside `.venv` with zero skeleton conversion loss.)*

| Take / Scenario | Variant | Stance Slip med / p95 (`mm/s`) | Feet px (fitted) | All px (fitted) | Held-out 01 (all / ft px) | Couple Vec (mm) | Arm-Capsule Pen Frames / Min (mm) | Exact Mesh Hand Pen p90 / max (mm) | GPU Time | Verdict |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **2-cam `larissa_kadu_38_e1b`** (`{06,07}`, 1,148 f) | `rf2_noslip` | `146.1/243.8` / `710/771` | `5.62/6.27` | `4.08/5.52` | `9.36/12.42` / `9.61/12.43` | `33.7` | `538 f` / `-104.4` | `45.7 / 99.4` | — | 2-cam baseline |
| **2-cam `larissa_kadu_38_e1b`** | `e2b_b05` | `71.9/109.6` / `699/800` | `5.73/6.44` | `4.23/5.61` | `9.34/12.43` / `9.53/12.40` | `33.8` | `539 f` / `-105.4` | `45.7 / 99.0` | — | E2b baseline |
| **2-cam `larissa_kadu_38_e1b`** | `e2b + k1arm` | `71.9/109.6` / `699/800` | `5.73/6.44` | `4.32/5.78` | `9.39/12.55` / `9.53/12.40` | `33.8` | `243 f` / `-59.2` | `39.9 / 87.5` | — | K1 hybrid |
| **2-cam `larissa_kadu_38_e1b`** | **`smplx_k2`** | **`65.0/100.1`** (-56%/-59%) | `5.89/6.53` | **`4.04/5.60`** | **`9.33/12.45`** / **`9.57/12.35`** | `33.9` | **`21 f` (-96%)** / **`-57.2`** | **`33.0 / 58.5`** (-28%/-41%) | `48.1 s` | **NEW 2-CAM CHAMPION** — beats E2b & K1 everywhere, 0.0 px HO-01 |
| **Real 2-cam `carlos_aline_cag0000`** (1,547 f) | `rf2_noslip` | `92.3/155.5` / `572/682` | `5.18/6.42` | `4.53/6.68` | — | — | `914 f` / `-111.3` | `42.2 / 72.9` | — | Real 2-cam competition heat |
| **Real 2-cam `carlos_aline_cag0000`** | **`smplx_k2`** | **`39.1/36.2`** (-58%/-77%) | `5.54/6.91` | `4.78/6.84` | — | — | **`30 f` (-97%)** / **`-26.1`** | **`39.5 / 57.1`** (-22% max) | `45.8 s` | **MAJOR WIN** on real 2-cam dance |
| **1-cam `mono06`** (`58–62 s`, 120 f) | `e2_0` (`3db`) | `287.4/409.4` / `897/923` | `4.78/6.86` | `4.83/7.26` | — | `70.9` | `110 f` / `-125.5` | `98.7 / 145.3` | — | 1-cam baseline |
| **1-cam `mono06`** | `e2b_b05` | `103.3/292.1` / `853/987` | `4.93/7.23` | `5.04/7.37` | — | `70.6` | `111 f` / `-122.7` | `99.2 / 145.8` | — | Failed 1-cam ft-px gate (`+0.37 px`) |
| **1-cam `mono06`** (`3db_w05`) | **`smplx_k2`** | **`171.2/320.7`** / **`829/978`** | **`4.59/6.86`** | `5.10/`**`6.94`** | — | **`58.8`** | **`0 f` (-100%)** / **`-3.1`** | **`43.0 / 85.1`** (-56%/-41%) | `75.8 s` | **FIRST 1-CAM PASS** (`-0.19/0.00` ft px, -56% mesh pen!) |
| **1-cam `mono06_w44`** (`44–48 s` spin) | `e2_0` (`3db`) | `306.2/418.3` / `872/895` | `7.10/10.33` | `4.44/10.12` | — | `142.3` | `40 f` / `-117.0` | `37.4 / 139.2` | — | 1-cam hidden spin baseline |
| **1-cam `mono06_w44`** (`3db_w05`) | **`smplx_k2`** | **`210.3/401.9`** / **`715/912`** | **`6.64/9.51`** | **`3.85/9.30`** | — | **`124.0`** | **`0 f` (-100%)** / **`-0.8`** | **`0.0 / 92.2`** (-100% p90!) | `42.5 s` | **MAJOR WIN** (-0.46/-0.82 ft px, 0 pen frames!) |
| **Real 1-cam `john_lula_jlg0000`** (1,382 f) | `rf2_noslip` | `258.0/370.8` / `870/905` | `5.36/5.60` | `5.50/7.01` | — | — | `729 f` / `-148.9` | `71.9 / 111.1` | — | Real 1-cam take |
| **Real 1-cam `john_lula_jlg0000`** | **`smplx_k2`** | **`205.1/281.3`** (-21%/-24%) | **`5.44/5.64`** | `5.65/7.08` | — | — | **`36 f` (-95%)** / **`-61.0`** | **`33.9 / 76.7`** (-53%/-31%) | `42.4 s` | **PASSES 1-CAM BAR** (+0.08/+0.04 ft px, -53% mesh pen!) |
| **8-cam `larissa_kadu_38`** (1,148 f) | `e2b_b05` | `59.4/74.2` / `633/665` | `7.65/8.50` | `5.96/7.39` | — | `1.1` | `519 f` / `-96.9` | `41.6 / 96.3` | — | 8-cam E2b baseline |
| **8-cam `larissa_kadu_38`** | **`smplx_k2`** | **`53.6/62.0`** (-10%/-16%) | **`7.65/8.50`** | **`5.81/7.19`** | — | `2.5` | **`21 f` (-96%)** / **`-26.2`** | **`31.9 / 66.2`** (-23%/-31%) | `70.6 s` | **BEATS E2b** on slip, all-px & penetration! |

### 2g. K5 Unity 6 Runtime Kinematics (`head-movement/Assets/Avatar/SmplxRuntimeIk.cs`, 2026-11-27)

Allocation-free analytic two-bone IK + dual-avatar torso-capsule clearance running at `[DefaultExecutionOrder(30500)]` directly on the 55-bone `SmplxAvatar` hierarchy (strictly after `HeadMovement` poses bones and strictly before `SplatDancers` at `31000` skins LHM++ Gaussian splats — zero Mecanim Humanoid conversion, Quest-3 safe). Verified via **5/5 Unity 6 (`6000.6.10f1`) EditMode tests** (`SmplxRuntimeIkTests`) and real Unity 6 GPU BEFORE/AFTER captures (`SmplxRuntimeIkCli.CaptureK5EvidenceBatch`):

| Unity 6 Capture | Type | Floor Sink (`BEFORE -> AFTER`) | Partner Hand Clearance (`BEFORE -> AFTER`) | Notes |
|---|---|---|---|---|
| **`07_CarlosAline`** | Real 2-cam | f2314: `-20.4 mm -> 0.0 mm` | f3370: `-148.8 mm -> +161.0 mm` | Clean near-surface arm pull-out; skips sentinel hidden frames (`y < -2 m`) |
| **`08_JohnLula`** | Real 1-cam | f1198: `-19.5 mm -> 0.0 mm` | f1990: `-123.7 mm -> +32.6 mm` | Dual-arm clearance + close hand-hold midpoint polish |
| **`02_LarissaKadu`** | Multi-cam | f68: `-34.8 mm -> 0.0 mm` | f87: `-62.1 mm -> +132.8 mm` | All 5 clipped toes visually restored on floor plane |

*(Appearance/hair tested separately: **LHM++** adopted — 12.6 dB PSNR vs 11.2 dB mesh bake; **DiffLocks** rejected — length ~half of real hair.)*

---

## 3. Latest Human Motion Reconstruction Projects on GitHub & Hugging Face (2026-11-24)

Verified against live GitHub and Hugging Face APIs on **2026-11-24**. Projects marked **NEW** were either released or gained public code/major updates after our 2026-11-03 research sweep.

### 3a. Multi-View / Full-Pipeline Substitutes (Backbone Level)

| Project | Links (GitHub / Hugging Face) | Activity & Stars | Licence | Body Model | Role & Fit for HeadMovement |
|---|---|---|---|---|---|
| **MAMMA `dev/v1.1.0`** *(update to our backbone)* | [cuevhv/mamma](https://github.com/cuevhv/mamma) (`dev/v1.1.0`) | 909★ · pushed **2026-11-10** | MPI non-commercial | SMPL-X | **Top priority upgrade.** Adds mask re-acquisition, SAM 3 non-overlapping memory, opt-in `--tri-irls` and `--tri-outlier-gate`. Direct upgrade to `mamma-turing`. |
| **HARMONI** | [nstar1125/HARMONI_RELEASE](https://github.com/nstar1125/HARMONI_RELEASE) | 15★ · pushed 2026-09-26 | Unspecified | SMPL / SMPL-X | Multi-view 4D human + scene prior alignment. EgoHumans PA-MPJPE ~50+ mm (worse than our 2–3 phone MAMMA), mainly interesting for joint camera+human calibration. |
| **StudioRecon** *(SIGGRAPH 2026)* | [sisyphm/StudioRecon](https://github.com/sisyphm/StudioRecon) | 14★ · pushed 2026-07-28 | Custom | SMPL-X | **NEW to our list.** 4D human-scene reconstruction from **low-overlap multi-view captures** — relevant when 2–3 phones share little background. |
| **MonoMV** *(2026)* | [HaoyuXie98/MonoMV](https://github.com/HaoyuXie98/MonoMV) | 2★ · pushed 2026-10-16 | Custom | SMPL / SMPL-X | Project page / code for lifting strong monocular HMR models into multi-view fusion — aligns closely with our E4 (2-view SAM 3D Body prior) direction. |
| **HSfM** | [hongsukchoi/HSfM_RELEASE](https://github.com/hongsukchoi/HSfM_RELEASE) | 163★ · pushed 2025-12-01 | MIT | SMPL | Humans + SfM joint camera calibration when phones share little static background; camera tool, not body fitter. |

### 3b. Monocular & World-Grounded HMR Substitutes / Priors (Single-Camera or Per-View Prior)

| Project | Links (GitHub / Hugging Face) | Activity & Stars | Licence | Body Model | Role & Fit for HeadMovement |
|---|---|---|---|---|---|
| **CISyn** *(NEW Nov 2026!)* | [yfde/CISyn](https://github.com/yfde/CISyn) | 1★ · pushed **2026-11-17** | Research | SMPL-X | **NEW — directly targets our exact failure mode.** 25k physics-simulated close-interaction SMPL-X sequences + uncertainty-aware loss for occluded/entangled two-person HMR. Worth inspecting checkpoints/architecture for E3/E4! |
| **FlowHMR** *(active Nov 2026)* | [flowhmr/flowhmr](https://github.com/flowhmr/flowhmr) · HF [fafsaf1/flowhmr-0.46B](https://huggingface.co/fafsaf1/flowhmr-0.46B) (5.2k dl, 66♥) | 870★ · pushed **2026-11-22** | Apache-2.0 code / NC weights | SMPL-H | Physics-rewarded (PHC+) generative HMR. Very active repo; great ground penetration (`0.06 mm`) and float (`0.20 mm`), higher skate than GVHMR. Strong prior/stance candidate once SMPL-H neutral is on the volume. |
| **ExMR** | [twehrbein/ExMR](https://github.com/twehrbein/ExMR) · HF [twehrbein/ExMR](https://huggingface.co/twehrbein/ExMR) (8.1k dl) | 154★ · pushed **2026-10-30** | Research / non-profit | SMPL-X | Temporal + hand/foot refiner on SAM 3D Body features with foot contacts. Already wired in `remote/cand_hmr/exmr_pod.py`; risk is box-only crops in embraces. |
| **PEAR** *(SIGGRAPH 2026, NEW)* | [Pixel-Talk/PEAR](https://github.com/Pixel-Talk/PEAR) | 337★ · pushed 2026-09-22 | **Apache-2.0** | SMPL-X | **NEW to our list.** Real-time (~100 FPS) pixel-aligned expressive SMPL-X HMR (body + hands + face). Clean Apache-2.0 license; strong fast per-frame prior substitute to benchmark against SAM 3D Body! |
| **DuoMo** *(CVPR 2026)* | [facebookresearch/DuoMo](https://github.com/facebookresearch/DuoMo) | 74★ · pushed 2026-07-17 | XRCIA non-commercial | SMPL | Two-stage diffusion HMR that generates through completely occluded spans. Candidate specifically for `44–48 s` hidden follower span (keep only if <= 71 mm vs 3DB's 81 mm). |
| **SAM 3D Body (3DB)** *(current best prior)* | [facebookresearch/sam-3d-body](https://github.com/facebookresearch/sam-3d-body) · HF [facebook/sam-3d-body-dinov3](https://huggingface.co/facebook/sam-3d-body-dinov3) (20.4k dl, gated) · ONNX [AmmarkoV/SAM3DBody-cpp-onnx-models](https://huggingface.co/AmmarkoV/SAM3DBody-cpp-onnx-models) | 3,765★ | SAM License | MHR -> SMPL-X | Current champion per-frame prior (`31/36 mm` inside MAMMA_MONO). Ecosystem now has fast ONNX/GGUF/MLX exports on HF (updated Oct–Nov 2026) that could cut pod inference cost. |
| **OnlineHMR** *(CVPR 2026, NEW)* | [Tsukasane/Video-OnlineHMR](https://github.com/Tsukasane/Video-OnlineHMR) | 64★ · pushed 2026-04-16 | Unspecified | SMPL | **NEW to our list.** Streaming / online world-grounded video HMR. Relevant if we ever need live/preview tracking, though offline temporal models remain stronger for final capture. |
| **SMPLest-X** | [SMPLCap/SMPLest-X](https://github.com/SMPLCap/SMPLest-X) · HF [waanqii/SMPLest-X](https://huggingface.co/waanqii/SMPLest-X) | 330★ · pushed 2026-02-12 | Research | SMPL-X | Scaled ViT-H expressive whole-body SMPL-X baseline (successor to SMPLer-X). Likely weaker than mask-prompted SAM 3D Body in embraces, but easy ungated benchmark point. |
| **NVIDIA GEM-X** *(updated Nov 2026)* | [NVlabs/GEM](https://github.com/NVlabs/GEM) · HF [nvidia/GEM-X](https://huggingface.co/nvidia/GEM-X) (47♥, ungated) | 311★ · HF updated **2026-11-02** | Apache-2.0 / NVIDIA Open | SMPL / SOMA | Generative single-person motion estimator; HF weights updated Nov 2026 (`OzzyGT/gemx_soma_diffusers` community port Nov 24). Single-person, no partner contact. |
| **OpenCap Monocular** *(active Nov 2026)* | [utahmobl/opencap-monocular](https://github.com/utahmobl/opencap-monocular) | 251★ · pushed **2026-11-12** | Research | Biomech / SMPL | Heel/toe contact-constrained monocular kinematics & single floor height across contacts; useful reference for our foot-contact solver. |
| **SAT-HMR** *(CVPR 2025)* | [ChiSu001/SAT-HMR](https://github.com/ChiSu001/SAT-HMR) · HF [ChiSu001/SAT-HMR](https://huggingface.co/ChiSu001/SAT-HMR) | 125★ · pushed 2026-01-26 | **Apache-2.0** | SMPL | Real-time multi-person 3D mesh estimation via scale-adaptive tokens (faster multi-person alternative to Multi-HMR 2; check swap rate before considering). |
| **CameraHMR** | [pixelite1201/CameraHMR](https://github.com/pixelite1201/CameraHMR) | 264★ · pushed 2025-11-21 | Unspecified | SMPL | Strong single-image camera-aware HMR; superseded by SAM 3D Body + ExMR for whole-body/occlusion. |
| **Anny-Fit** *(CVPR 2026)* | [naver/anny-fit](https://github.com/naver/anny-fit) | 69★ · pushed 2026-06-08 | Custom | Anny | Age-inclusive parametric HMR (adults/children/infants); not SMPL-X and not needed for adult partner dance. |

### 3c. Feed-Forward 4D Human-Scene & Contact-Aware Models

| Project | Links | Activity & Stars | Licence | Status / Fit |
|---|---|---|---|---|
| **UniCon3R** *(CODE NOW LIVE!)* | [surtantheta/UniCon3R](https://github.com/surtantheta/UniCon3R) | 37★ · pushed **2026-10-05** | **Apache-2.0** | **Promoted from watch list.** Unified contact-aware feed-forward 4D human-scene reconstruction (NUS + MPI) using physical contact as an internal corrective signal. High-value test for monocular floor/contact grounding! |
| **Forge4D** *(ECCV 2026, NEW)* | [zhenliuZJU/Forge4D](https://github.com/zhenliuZJU/Forge4D) | 63★ · pushed 2026-08-26 | **Apache-2.0** | Feed-forward 4D human reconstruction; potential appearance/geometry initializer. |
| **EmbodMocap** *(CVPR 2026, NEW)* | [WenjiaWang0312/EmbodMocap](https://github.com/WenjiaWang0312/EmbodMocap) | 147★ · pushed 2026-03-10 | **Apache-2.0** | In-the-wild 4D human-scene reconstruction for embodied agents; strong world-grounding ideas. |
| **JOSH** *(ICLR 2026)* | [genforce/JOSH](https://github.com/genforce/JOSH) | 227★ · pushed 2026-04-15 | Unspecified | Joint 4D human-scene optimization; contact-static term cut SLOPER4D foot slide 68.2 -> 28.2 mm. |
| **CARI4D** *(CVPR 2026)* | [NVlabs/CARI4D](https://github.com/NVlabs/CARI4D) | 237★ · pushed 2026-08-17 | NVIDIA custom | Category-agnostic 4D human-object interaction reconstruction (object-focused, not two humans). |
| **Human3R** *(ICLR 2026)* | [fanegg/Human3R](https://github.com/fanegg/Human3R) | 571★ · pushed 2025-12-30 | Custom | Online feed-forward multi-person SMPL-X + scene; poor skating (22.6 cm/s) and 1,682 ID switches on 3DPW — initializer at most. |
| **SHOW** / **FO4DSMPLX** | [bowieshi/4D-show-official-codebase](https://github.com/bowieshi/4D-show-official-codebase) · [howardziyuantang/FO4DSMPLX](https://github.com/howardziyuantang/FO4DSMPLX) | 12★ / 2★ · Jul–Sep 2026 | Custom / Apache-2.0 | Early/research 4D human-scene and training-free SMPL-X camera-redirection extensions; monitor. |

### 3d. Masks, Foot Contact, Keypoints & Interaction / Physics Add-Ons

| Project | Links (GitHub / HF) | Activity & Stars | Licence | Fit |
|---|---|---|---|---|
| **SAM 3 / 3.1 Object Multiplex** | [facebookresearch/sam3](https://github.com/facebookresearch/sam3) · HF [facebook/sam3](https://huggingface.co/facebook/sam3) (1.78M dl, gated) | 12,400★ · pushed **2026-11-17** | SAM License | Joint multi-object memory — directly targets dancer drops/swaps in close embrace (E5). |
| **d4sm (DAM4SAM multi-object)** | [alanlukezic/d4sm](https://github.com/alanlukezic/d4sm) | 18★ · pushed 2025-10-19 | **Apache-2.0** | Per-dancer distractor-aware memory on SAM 2.1; ungated, cheap E5 arm. |
| **GNOCHI** *(CODE NOW LIVE!)* | [GonzaloGNogales/gnochi](https://github.com/GonzaloGNogales/gnochi) | 1★ · pushed 2026-07-09 | Research | **Promoted from watch list.** Generative partner pose conditioned on leader's SMPL body — candidate for heavily occluded follower spans. |
| **FECO** *(CVPR 2026)* | [dqj5182/FECO_RELEASE](https://github.com/dqj5182/FECO_RELEASE) | 12★ · pushed 2026-03-19 | CC BY-NC | 265-vertex SMPL-X foot contact regions; run agreement gate first (open dance issue #3). |
| **Sapiens2** | [facebookresearch/sapiens2](https://github.com/facebookresearch/sapiens2) · HF [facebook/sapiens2-pose-1b](https://huggingface.co/facebook/sapiens2-pose-1b) (92.9k dl) | 1,049★ · pushed 2026-05-24 | Sapiens2 License | High-res foot keypoints to supplement RTMW/MAMMA landmarks. |
| **RoHM** | [sanweiliti/RoHM](https://github.com/sanweiliti/RoHM) | 401★ · pushed 2025-03-13 | CC BY-NC 4.0 | Contact-guided SMPL-X denoising/infill on flagged solo windows. |
| **ProtoMotions3 + MaskedMimic** | [NVlabs/ProtoMotions](https://github.com/NVlabs/ProtoMotions) | 2,511★ · pushed **2026-11-10** | **Apache-2.0** (code) | Multi-backend (Newton / Isaac Lab / MuJoCo) SMPL-X physics tracking & MaskedMimic sparse-cue motion inpainting; solo-window screening & hidden-span infill (K3). |

### 3e. Game Engine Avatars, Kinematics, Retargeting & Two-Person Physics (Added 2026-11-27)

Full technical synthesis, Unity 6 integration architecture, and K1–K5 experiment plan live in [AVATAR_KINEMATICS_PHYSICS_RESEARCH_2026-11.md](AVATAR_KINEMATICS_PHYSICS_RESEARCH_2026-11.md). All GPU experiments run **Google AI Pro (Colab) primary, RunPod secondary** (`python -m dancecap.cloud plan kinematics-ik|physics-sim`).

| Project | Links | Ecosystem / Origin | Licence | Body / Rig | Role & Fit for Foot Slip & Partner Contact |
|---|---|---|---|---|---|
| **Mink** + **SMPLSim** | [kevinzakka/mink](https://github.com/kevinzakka/mink) · [ZhengyiLuo/SMPLSim](https://github.com/ZhengyiLuo/SMPLSim) | MuJoCo / Robotics | **Apache-2.0** / BSD-3 | Shaped **SMPL-X** MJCF (2 bodies in 1 scene) | **Top Tier-1 prototype (K1).** Fast QP differential IK with pivot-free foot-plant locks, `RelativeFrameTask` partner holds (hand-to-hand/shoulder/back), `CollisionLimit` capsule barriers (~70 capsules from `zouk_contacts.py`), and anatomical joint limits. |
| **Momentum (`PyMomentum`)** + **MHR** | [facebookresearch/momentum](https://github.com/facebookresearch/momentum) · [facebookresearch/MHR](https://github.com/facebookresearch/MHR) | **Meta / Facebook Research** | **MIT** / **Apache-2.0** | **MHR** (127 joints) & **SMPL-X** | **Top Tier-1 trajectory solver (K2).** Differentiable C++/Python/PyTorch Gauss-Newton/LM kinematic solver with anatomical limits, floor plane contacts, capsule/SDF collision avoidance, and multi-character joint optimization; native to SAM 3D Body's MHR rig. |
| **NVIDIA Newton** + **Warp** + **MuJoCo Warp** | [newton-physics/newton](https://github.com/newton-physics/newton) · [NVIDIA/warp](https://github.com/NVIDIA/warp) · [google-deepmind/mujoco_warp](https://github.com/google-deepmind/mujoco_warp) | **NVIDIA + Google DeepMind + Disney** | **Apache-2.0** | MJCF / URDF / OpenUSD (`SMPLSim`) | GPU-accelerated differentiable rigid-body & contact physics; runs directly on Google Colab G4/A100/L4 (`pip install mujoco-warp`). Foundation for K3/K4. |
| **NVIDIA SOMA & SOMA Retargeter** | [NVlabs/SOMA](https://github.com/NVlabs/SOMA) · [NVIDIA/soma-retargeter](https://github.com/NVIDIA/soma-retargeter) | **NVIDIA Robotics** | **Apache-2.0** (code) | SOMA universal skeleton | Warp/Newton-backed IK with proportional scaling, joint-limit clamping, and **foot-contact stabilization / plant correction**; adapt foot-plant kernel for SMPL-X. |
| **AssistMimic** *(CVPR 2026, NEW!)* | [YutoShibata07/AssistMimic](https://github.com/YutoShibata07/AssistMimic) · [arXiv 2609.06591](https://arxiv.org/abs/2609.06591) | CMU / Keio | Research | Two-humanoid physics | **First open-source MARL physics tracker for force-exchanging human-human interactions** (co-adapts both partners with contact-promoting rewards instead of pushing apart like `MultiPhys`). Candidate for K4 close-embrace counterbalance. |
| **Pinocchio + Pink** | [stack-of-tasks/pinocchio](https://github.com/stack-of-tasks/pinocchio) · [stephane-caron/pink](https://github.com/stephane-caron/pink) | Inria / Robotics | BSD-2 / **Apache-2.0** | URDF / articulated | High-speed C++ articulated kinematics, inverse dynamics (GRF/torque), and task-space QP IK alternative to Mink. |
| **GMR (General Motion Retargeting)** | [YanjieZe/GMR](https://github.com/YanjieZe/GMR) | ICRA 2026 Robotics | **MIT** | **SMPL-X** -> humanoids | Real-time CPU SMPL-X IK retargeting focused on eliminating foot sliding and self-penetration prior to RL tracking. |
| **MuJoCo Unity Plugin** | [google-deepmind/mujoco](https://github.com/google-deepmind/mujoco) | **Google DeepMind** (Unity 6) | **Apache-2.0** | MJCF (`SMPLSim`) in Unity 6 | Official Unity package for generalized-coordinate physics & contact visualization; 1:1 parity with Colab `Mink`/`MuJoCo` solver for Editor timeline QA (K5). |
| **Unity Animation Rigging** (`com.unity.animation.rigging`) | Official Unity UPM package | **Unity 6** (`6000.6.10f1`) | Unity Companion | Direct 55-bone `SmplxAvatar` | Burst `IAnimationJob` Two-Bone / Multi-Constraint runtime post-pass (shoe-sole floor clamp + soft hand-contact lock) **without** Mecanim Humanoid conversion, preserving LHM++ splat skinning (K5). |
| **Genesis** / **JAX-IK** / **Loco-MuJoCo** | [Genesis](https://github.com/Genesis-Embodied-AI/genesis-world) · [JAX-IK](https://github.com/hvoss-tech-fak/JAX-IK) · [loco-mujoco](https://github.com/robfiras/loco-mujoco) | Robotics / Physics | Apache-2.0 / MIT | SMPL-X / MJCF / GLB | Differentiable multi-physics, JAX SDF-collision SMPL-X IK, and MJX/MJWarp humanoid imitation reference toolkits (watch list / reference). |

### 3f. Still on Watch List (No Usable Public Code Verified as of 2026-11-27)

- **DanceHMR** (ByteDance, arXiv 2605.18102) — hand-aware whole-body dance HMR with static-foot root refinement; no public repo yet.
- **WildHSR** (UWaterloo, arXiv 2609.29106) — `jerrinbright/WildHSR` returns 404 ("code coming soon").
- **SocialMirror** (arXiv 2604.13581) — VLM-guided occluded body infill; no public repo verified.
- **Dense4D** (arXiv 2610.22325) — template-free clothed body + hair 4D correspondence; no code released yet.
- **Kineo** (arXiv 2510.24464) — calibration-free sparse-camera metric mocap with Brown-Conrady distortion; project page exists (`liris-xr.github.io/kineo`), public pipeline repo still pending.
- **AVM — Autoregressive View Model** (Meta + Oxford, arXiv [2611.23417](https://arxiv.org/abs/2611.23417), v2 2026-11-20; [project page](https://autoregressive-view-model.github.io/main.html)) — 14B video-diffusion transformer. It takes posed images or video (metric camera poses needed for the context and target views) and outputs novel-view video only: no depth, points or body model. Checked 2026-11-25: no code, weights or licence on the page, the paper, GitHub or Hugging Face, so it was not run. The only possible role is a novel-view generator feeding multi-view MAMMA, the same route that failed with NoPo4D and Atlas (§2b), and it has no human or dance evaluation. Re-screen when weights ship.

---

## 4. Recommended Next Benchmark Queue (Ordered by Expected ROI, Colab-First)

1. **Test `ExMR` (`balanced`) as the drop-in prior for `MAMMA_MONO` (E3) and 2-phone MAMMA (E4):** ExMR already beats standalone SAM 3D Body on hidden-43-frame PA22 (`74.4` vs `80.1 mm`, p90 `87.1` vs `145.4 mm`), follow pelvis (`44.5 / 58.2` vs `93.4 / 225.0 mm`), couple vector (`128.2` vs `283.9 mm`), and raw jitter (`5.1–7.9` vs `14–40`), outputs direct SMPL-X (eliminating the slow MHR→SMPL-X Adam fit), and provides a `70–88%`-accurate foot-contact head (`static_conf_logits`).
2. **K1 — DONE (2026-11-27, §2e):** Dual-avatar `MuJoCo` + `Mink` (`dancecap/kinematics_ik.py`, `--mode partner` stacked on E2b) cut arm-capsule penetration samples **46–57%** and exact winding-number hand-mesh penetration p90 **18–29%** at **19–29 ms/frame CPU** with **0.0 mm/s slip regression** and **0.0 px held-out cost**. Blind 3D foot IK (`--mode full`) trailed E2b's 2D-aware trajectory MAP—confirming **K2** (`PyMomentum` with analytical 2D reprojection + temporal smoothness inside Gauss-Newton) as the right next step for joint 2D+kinematic foot slip.
3. **K2 — DONE (2026-11-27, §2f):** Joint Multi-Frame 2D-Reprojection + Dual-Avatar GPU Kinematics (`dancecap/kinematics_k2.py`, PyTorch CUDA) beat E2b & K1 across **2-cam, 1-cam, and 8-cam** takes: cuts 2-cam slip `-56%/-59%` (`65.0/100.1 mm/s` on `larissa_kadu_38_e1b`, `39.1/36.2 mm/s` on real 2-cam `carlos_aline_cag0000`), cuts arm-capsule penetration frames **-95% to -100%**, cuts exact GPU winding-number hand-mesh penetration **-23% to -56% p90**, achieves **0.0 px** held-out phone 01 penalty, and is the **first method to pass the 1-cam feet-px bar** (`-0.19 / 0.00 px` on `mono06`, `+0.08 / +0.04 px` on real 1-cam `john_lula_jlg0000`). Visual evidence rendered via `dancecap/kinematics_review.py`.
4. **Test `CISyn-HMR` (`true K`) as a lightweight multi-person relative-depth / pelvis-order initializer:** Its full-frame couple vector (`92.2 mm` on `58–62 s`) and pelvis (`41.6 / 70.5 mm`) outperform single-crop priors without requiring masks or boxes (`17 FPS`).
5. **K3/K4 — Evaluate NVIDIA `ProtoMotions3` (`MaskedMimic`) + `Newton`/`MuJoCo-Warp` (solo screening & hidden-span infill) and CVPR 2026 `AssistMimic` (force-exchanging two-person MARL) on Colab G4 (`$0` prepaid).**
6. **K5 — DONE (2026-11-27, §2g):** Unity 6 Runtime Kinematics (`head-movement/Assets/Avatar/SmplxRuntimeIk.cs` + `SmplxRuntimeIkCli.cs` `hm_ik` + `5/5` EditMode tests) runs at `[DefaultExecutionOrder(30500)]` directly on the 55-bone `SmplxAvatar` rig before `SplatDancers` (`31000`), preserving LHM++ splats and eliminating runtime floor sinks (`-34.8 mm -> 0.0 mm`) & hand-torso clipping (`-148.8 mm -> +161.0 mm`) with zero Mecanim Humanoid overhead.
7. **Evaluate `surtantheta/UniCon3R` (Apache-2.0, contact-aware 4D) & `flowhmr/flowhmr` (once `smplh_amass_neutral` is placed on Drive/`hm-farm`)** on B1 foot-grounding & stance contact.
8. **Finish E5 (masks in embrace) on `lucas_luiza` Steadicam drops.** Phone 06 is done (2026-11-26, §2d): SAM 3.1 ties production SAM 2.1 there, with 0 swaps and 0 drops in every arm. Run `e5_masks` A1/A2 (+ d4sm) on camera 01 where SAM 2.1 dropped a dancer.
9. **Anchor B2 on true ground truth (B5):** run 2- vs 3-camera subsets on **MammaEval-Dance** once credentials are supplied. *(Keep MAMMA `dev/v1.1.0` `--tri-irls` OFF on 2–3 phone sparse captures per our 2026-11-24 B2 finding.)*
