# Human Motion Reconstruction (HMR) Benchmark & Substitute Registry

**Last updated:** 2026-11-24 (live GitHub + Hugging Face audit; builds on [BODY_TRACKING_RESEARCH_2026-11.md](BODY_TRACKING_RESEARCH_2026-11.md) and [MONO4D_NOVEL_VIEWS.md](MONO4D_NOVEL_VIEWS.md)).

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

| Method / Config | Date | Follow PA22 (whole / 44–48 s) | Lead PA22 (whole) | Couple Vec (mm) | Stance Slip (`mm/s`) | Held-out 01 (px) | Status / Verdict |
|---|---|---:|---:|---:|---:|---:|---|
| **8-phone MAMMA (`smplx_rf2_noslip`)** | 2026-10 | ref | ref | ref | `92 / 118` | `5.6 / 7.1` (in-fit) | Reference baseline |
| **8-phone + E2b loaded-point contact (w=0.5, 1.5 Hz)** | 2026-11-03 | — | — | — | **`35 / 63`** | +0.03/+0.05 ft px | **ADOPTED** (>= 2 phones) |
| **7-phone LOO floor (58–62 s)** | 2026-10-19 | `8` (58–62 s) | `4` | — | — | — | Consistency floor |
| **3-phone across `{04,06,07}` (E1 Arm C)** | 2026-11-03 | **`27.6 / 32.9`** | **`18.4`** | **`27.0`** | `113 / 204` | `8.8 / 12.4` | **RECOMMENDED capture** (-44% hidden follow vs 2 cams) |
| **3-phone beside `{05,06,07}` (E1 Arm D)** | 2026-11-03 | `27.3 / 46.6` | `18.5` | `27.4` | `103 / 192` | `7.7 / 9.7` | Strong pelvis (`19.8/20.9 mm`) |
| **2-phone good pair `{06,07}` (E1 Arm B)** | 2026-11-03 | `38.7 / 58.8` | `23.7` | `32.8` | `131 / 226` | `9.0 / 12.2` | Baseline 2-view; slip -> **`72 / 136`** with E2b contact term |
| **2-phone narrow pair `{02,09}` (E1 Arm A)** | 2026-11-03 | `39.2 / 33.7` | `24.1` | `36.3` | `172 / 218` | `6.3 / 7.7` | Worse pelvis & couple vector; visibility dominated angle |

### 2b. Monocular Pose & Alternate Pipelines Tested (B1: `larissa_kadu_38` phone 06, 58–62 s unless noted)

| Alternate Tested | Date | PA22 (mm) | Root-rel (mm) | Pelvis (mm) | Limb (deg) | Jitter (`mm/f^2`) | Cost | Verdict |
|---|---|---:|---:|---:|---:|---:|---:|---|
| **MAMMA_MONO + SAM 3D Body prior (w=0.5)** | 2026-10-19 | **`31 / 36`** | **`44 / 44`** | **`44 / 54`** | **`7 / 8`** | **`3.4 / 6.4`** | `$1.35` | **BEST monocular** (default w=0.5; hidden 44–48 s still ~`172 mm` because prior down-weighted) |
| **SAM 3D Body (smoothed control)** | 2026-10-19 | `33 / 40` | `44 / 48` | `47 / 93` | `8 / 8` | `4.8 / 5.7` | — | Strongest per-frame prior (`81 mm` on hidden 44–48 s) |
| **SAM 3D Body (raw, our masks + K)** | 2026-10-19 | `34 / 43` | `44 / 50` | `47 / 93` | `8 / 9` | `23 / 22` | `$1.18` | **ADOPTED as prior**; too jittery standalone |
| **SAM-Body4D (our masks)** | 2026-10-19 | ~tie w/ 3DB | — | — | — | — | — | **Not adopted** on 58–62 s (re-test on 44–48 s optional) |
| **MAMMA_MONO fit B (no prior)** | 2026-10-19 | `47 / 44` | `63 / 55` | `67 / 48` | `13 / 9` | `3.6 / 7.5` | `$1.38` | Superseded by fit B + 3DB prior |
| **CloseApp** (`cand_closeapp`, refining fit B) | 2026-10-19 | `48 / 44` | `64 / 54` | `62 / 56` | `12 / 9` | `3.1 / 5.7` | `$0.23` | **REJECTED** (<1 mm change; broken proxemics prior) |
| **Multi-HMR 2** (our mask IDs) | 2026-10-19 | `63 / 61` | `81 / 77` | `254 / 72` | `13 / 13` | `38 / 43` | `$0.10` | **REJECTED** (follow missing ~20% of frames) |
| **Multi-HMR 2** (own tracker) | 2026-10-19 | `73 / 81` | `91 / 94` | `297 / 231` | `17 / 17` | `45 / 36` | — | **REJECTED** (28% identity swaps) |
| **Viggle JST-2** (14 joints, free frame) | 2026-10-19 | `109 / 84` (PA14) | — | — | `21 / 17` | `10 / 10` | `$0.40` | **REJECTED** (poor hands/poses; perpetual ToS license) |
| **PromptHMR / PromptHMR-Vid** (`john_lula`) | 2026-10 | — | — | -570..-870 mm Z | — | — | — | **REJECTED as route** (65–77% facing vs 79%; +4 swap errors on pair prompt) |
| **GVHMR** (`john_lula`) | 2026-10 | — | — | — | — | — | — | **Not adopted as route**; useful stance cue |
| **World Labs Atlas beta** (novel views) | 2026-10-19 | PCK@0.1 `0.19` | — | — | — | — | beta | **REJECTED for pose** (gate `0.80`); OK for single-frame focal/depth |
| **NoPo4D** (4D novel views) | 2026-10-02 | — | — | — | — | — | local | **REJECTED** (duplicated dancers in quality gate) |
| **NVIDIA Kimodo** (`SOMA-RP-v1.2`, 1 s gap) | 2026-10-19 | `43` follow vs `69–72` SLERP | — | — | — | — | `$0.67` | **Gap-fill only** (head error `58–67 mm` vs `22–26 mm` cubic without constraints) |
| **ExMR** (`hmr_test` on `lucas_luiza`) | 2026-11-03 | pending Step 0 sync | — | — | — | — | — | Wired in `remote/cand_hmr/exmr_pod.py`; check laptop score before E3 |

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
| **ProtoMotions3** | [NVlabs/ProtoMotions](https://github.com/NVlabs/ProtoMotions) | 2,511★ · pushed **2026-11-10** | **Apache-2.0** | Modern physics tracking simulator (successor to PHC); solo-window plausibility screening. |

### 3e. Still on Watch List (No Usable Public Code Verified as of 2026-11-24)

- **DanceHMR** (ByteDance, arXiv 2605.18102) — hand-aware whole-body dance HMR with static-foot root refinement; no public repo yet.
- **WildHSR** (UWaterloo, arXiv 2609.29106) — `jerrinbright/WildHSR` returns 404 ("code coming soon").
- **SocialMirror** (arXiv 2604.13581) — VLM-guided occluded body infill; no public repo verified.
- **Dense4D** (arXiv 2610.22325) — template-free clothed body + hair 4D correspondence; no code released yet.
- **Kineo** (arXiv 2510.24464) — calibration-free sparse-camera metric mocap with Brown-Conrady distortion; project page exists (`liris-xr.github.io/kineo`), public pipeline repo still pending.

---

## 4. Recommended Next Benchmark Queue (Ordered by Expected ROI)

1. **Upgrade MAMMA fork to `cuevhv/mamma@dev/v1.1.0`** (`dabbb15a`, 2026-11-10) and benchmark on **B2** (`{06,07}` and `{04,06,07}`): `--tri-irls`, `--tri-outlier-gate`, and mask re-acquisition.
2. **Complete E3 (one-phone hidden follower) + E4 (two-view SAM 3D Body prior)** on **B1/B2** using our existing `cand_fitb` + `sam3d_body` stack, plus check Step 0 **ExMR** score on **B3** (`lucas_luiza`).
3. **Evaluate the 3 strongest NEW released substitutes on B1 (`larissa_kadu_38` phone 06, `58–62 s` + `44–48 s`):**
   - **`Pixel-Talk/PEAR`** (Apache-2.0, 100 FPS SMPL-X): cheap A/B against SAM 3D Body as a fast per-frame prior.
   - **`yfde/CISyn`** (Nov 2026 close-interaction SMPL-X): inspect/test specifically on the `44–48 s` close embrace & hidden spin!
   - **`surtantheta/UniCon3R`** (Apache-2.0, contact-aware 4D) & **`flowhmr/flowhmr`** (Nov 22 update, Apache-2.0): test foot-grounding & stance contact cue quality.
4. **Run E5 (masks in embrace)** comparing **d4sm** and **SAM 3.1** (`facebookresearch/sam3`, Nov 17 update) on `larissa_kadu_38` phone 06 + `lucas_luiza` Steadicam drops.
5. **Anchor B2 on true ground truth (B5):** run 2- vs 3-camera subsets on **MammaEval-Dance** once credentials are supplied.
