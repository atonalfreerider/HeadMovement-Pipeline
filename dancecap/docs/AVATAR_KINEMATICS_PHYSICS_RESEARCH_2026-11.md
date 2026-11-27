# Game Engine Avatars, Well-Governed Kinematics & Two-Dancer Contact Physics (2026-11)

**Date:** 2026-11-27  
**Builds on:** [HMR_BENCHMARK.md](HMR_BENCHMARK.md) (living scoreboard & B1–B5 benchmark protocol), [BODY_TRACKING_RESEARCH_2026-11.md](BODY_TRACKING_RESEARCH_2026-11.md) (E1/E2/E2b results), [CLOUD_ROUTING.md](CLOUD_ROUTING.md) (Google AI Pro Colab-first routing).  
**Scope:** Evaluating Unity 6 avatar/IK/physics systems and open-source robotics, biomechanics, NVIDIA, Meta/Facebook Research, and multi-agent human-motion libraries to refine MAMMA + SAM 3/2.1 3D partner-dance motion — specifically eliminating **foot slip** and enforcing accurate **body-to-body contacts** (hand-to-hand, hand-on-shoulder, hand-on-back, forearm clearance, and shared-weight partner counterbalance) without regressing 2D image reprojection or breaking LHM++ Gaussian splat alignment.

---

## 1. Executive Summary & Architectural Verdict

1. **Keep MAMMA + SAM 3/2.1 as the visual-evidence backbone — do NOT replace it with forward physics ragdolls.**  
   Our benchmark history ([HMR_BENCHMARK.md](HMR_BENCHMARK.md) §2a–2c, [BODY_TRACKING_RESEARCH_2026-11.md](BODY_TRACKING_RESEARCH_2026-11.md) §2 Finding 4 & §6) proved two critical facts:
   - Single-body physics trackers (`PHC/PHC+`) treat partner-supported leans, dips, and counterbalance as falls and shift joints ~35 mm.
   - Naive two-body forward physics (`MultiPhys`) pushes partners apart and *worsened* Lindy-hop aerial accuracy (PA-MPJPE `159.1 -> 164.3 mm`).
2. **Adopt a two-stage "Well-Governed Dual-Avatar Kinematics" layer downstream of MAMMA:**
   - **Stage A — Offline Dual-Avatar Constrained Kinematics & Selective Physics (Google AI Pro Colab primary, RunPod secondary):**
     - **Track 1 (Fastest ROI, Apache-2.0): `ZhengyiLuo/SMPLSim` + `kevinzakka/mink` (MuJoCo QP Differential IK)** running **both shaped SMPL-X dancers inside a single MuJoCo scene**. Supports:
       - Pivot-aware floor contact (`y = 0`, zero horizontal velocity on loaded sole patch with free foot yaw),
       - Partner contact coupling via `RelativeFrameTask` (hand-to-hand, leader-right-palm-on-follower-scapula/shoulder/back, follower-left-forearm-on-leader-shoulder, driven by our existing `dancecap/zouk_contacts.py` Viterbi hold/site graph),
       - Non-penetration velocity-damper barriers (`CollisionLimit`) on our ~70 fitted SMPL-X capsules (inter-dancer + hand-vs-own-forearm),
       - Strict anatomical joint limits (`ConfigurationLimit`, preventing folded wrists and hyperextended elbows/knees),
       - Soft posture regularization back to MAMMA (+ ExMR/3DB prior) gated by `HMR_BENCHMARK.md` B1/B2/B3 reprojection tolerances.
     - **Track 2 (Meta Research native stack, MIT + Apache-2.0): `facebookresearch/momentum` (`PyMomentum`) + `facebookresearch/MHR`.** Differentiable C++/Python/PyTorch kinematic solver with built-in anatomical limits, floor plane constraints, capsule/SDF collision avoidance, and multi-character joint trajectory optimization — and native to **MHR**, the exact representation SAM 3D Body already outputs (eliminating the slow MHR→SMPL-X Adam fit if we ever optimize in MHR space).
     - **Track 3 (NVIDIA Robotics & Physics Verification, Apache-2.0): `NVIDIA/soma-retargeter` + `newton-physics/newton` (`google-deepmind/mujoco_warp`) + `NVlabs/ProtoMotions` (`ProtoMotions3`) + `YutoShibata07/AssistMimic` (CVPR 2026).** Use `soma-retargeter` / `GMR` ideas for foot-plant stabilization, `ProtoMotions3` / `Newton` for solo-window dynamic feasibility screening on Colab G4/A100, and evaluate `AssistMimic` (the first open-source CVPR 2026 multi-agent RL tracker for force-exchanging human-human interactions) as the long-term physics-coupled successor to `MultiPhys`.
   - **Stage B — Unity 6 Runtime Verification & Sub-Frame Polish (`head-movement/`):**
     - Keep `SmplxAvatar.cs`'s exact **55-bone SMPL-X hierarchy** (LHM++ Gaussian splats skin directly onto those 55 bones — retargeting into Unity's lossy Mecanim Humanoid muscle space would degrade finger/clavicle/spine fidelity and break splat binding).
     - Add **`com.unity.animation.rigging`** (or a Burst-compiled `IAnimationJob` two-bone leg + arm IK post-pass) for zero-latency sub-frame floor-plane snapping (respecting shoe sole thickness from `shoe_size.py` / `FootCut`) and subtle partner contact locking during playback/scrubbing.
     - Optionally mount the **official MuJoCo Unity Plugin (`google-deepmind/mujoco`, Apache-2.0)** in an Editor-only physics/contact verification scene so we can visually inspect ground reaction forces, contact patches, and partner capsule clearances directly on Unity's timeline.
3. **Compute Shifted to Google AI Pro Primary (`colab` first, `runpod` secondary):**
   - `dancecap/cloud/base.py` & `router.py` now set `prefer_primary_provider = True` (`providers = ["colab", "runpod"]`). All feasible Colab AI Pro GPUs (**600 prepaid units verified available**, `G4` 96 GB Blackwell / `A100-40` / `A100-80` / `L4` / `T4` + persistent Google Drive rclone cache) are selected ahead of paid RunPod — including `max_cc=9.0` jobs (`mamma-fit` now picks Colab `A100-40` at `$0.00` instead of RunPod `4090`). RunPod remains an automatic secondary fallback when Colab is out of units, unavailable, >12 h, or `interruptible_ok=False`.

---

## 2. Current Baseline in This Repository (Anchored to `HMR_BENCHMARK.md`)

Before adding any external avatar/kinematics library, every candidate must beat or cleanly complement what we already built and measured:

| Layer | Current Implementation | Measured State ([HMR_BENCHMARK.md](HMR_BENCHMARK.md)) | Remaining Failure Modes to Solve |
|---|---|---|---|
| **Isolation / Masks** | SAM 2.1-L re-anchored (`dancers_sam.py`) + SAM 3.1 Object Multiplex (`dancers_sam31.py`) | E5 phone 06: `0.724` visible IoU, `0` swaps/drops (pending `lucas_luiza` cam 01 drops) | Drops in tight embraces on moving Steadicam |
| **Primary 3D Fit** | MAMMA (`mamma-turing`, `dev/v1.1.0`, `--tri-irls` OFF) + SAM 3D Body / ExMR priors | 3-cam `{04,06,07}`: `18.4 / 27.6 mm` PA22 (`32.9` hidden); 2-cam `{06,07}`: `23.7 / 38.7 mm` (`58.8` hidden); 1-cam clean: `31/36 mm` (ExMR standalone `34.2/39.3`, hidden `74.4`) | Awkward hidden limbs in 1–2 cam fits; monocular hidden follower drifts up to ~1 m |
| **Foot Contact & Slip** | `dancecap/pose_refine.py` (E2b: 1.5 Hz loaded-point speed-gated horizontal penalty, `w=0.5`, >=2 cams) | 8-cam slip `92/118 -> 35/63 mm/s`; 3-cam `113/204 -> 63/163`; 2-cam `131/226 -> 72/136`; 1-cam fails feet px bar (`+0.32..+0.42 px`) | Tail slip spikes (p95 up to `1.6 m/s` on 2-cam); 1-cam unresolved; leg-only MAP does not adjust full-body CoM or enforce anatomical knee/ankle/hip limits |
| **Partner Contact** | `dancecap/zouk_contacts.py` (v4: ~70 fitted SMPL-X capsules, named Brazilian Zouk sites & holds, Viterbi hold detector, PyTorch arm optimizer) + `mesh_contact.py` (exact Ericson closest-point + generalized winding numbers) | Built specifically for `larissa_kadu_recap` leader's right arm (hand-on-back/shoulder/forearm collisions & folded wrists) | Take-specific (`larissa_kadu_recap`), single-arm scope (does not jointly solve both dancers' arms, torso posture, and stance feet together) |
| **Unity 6 Viewer** | `head-movement/` (Unity `6000.6.10f1`, URP 17.6, XR/Quest): `SmplxAvatar.cs` (55-bone plain LBS rig driving LHM++ Gaussian splats) + `ContactDetection.cs` (visual orbs/lines only) | Clean 55-bone playback; `com.unity.animation.rigging` is **not** installed yet; zero runtime IK or physics constraints | Plays baked motion verbatim — no floor grounding, no shoe-sole offset IK, no interactive contact/collision solver in Unity |

---

## 3. Comprehensive Survey of Avatar, Kinematics & Physics Libraries (2025–2026)

### 3a. Unity 6 Avatar, IK & Physics Ecosystem

| System / Library | Source & License | Architecture & Capabilities | Floor Slip & Partner Contact Fit | Verdict for `head-movement` (Unity 6) |
|---|---|---|---|---|
| **Unity Animation Rigging** (`com.unity.animation.rigging`) | Official Unity UPM package (Unity Companion License) | PlayableGraph + Burst-compiled `IAnimationJob` constraints: `TwoBoneIKConstraint`, `MultiPositionConstraint`, `MultiRotationConstraint`, `MultiAimConstraint`, `OverrideTransform`, custom C# Burst IK jobs. | Runs directly on our existing **55-bone `SmplxAvatar` Transform hierarchy** (no Mecanim Humanoid conversion needed, zero splat breakage!). Ideal for sub-frame floor-plane foot snapping + soft hand-to-partner target locking with velocity-gated weight ramps. | **ADOPT (Stage B runtime polish).** Lightweight, Quest-safe (Burst), zero commercial dependency. |
| **MuJoCo Unity Plugin** (`google-deepmind/mujoco`) | [GitHub](https://github.com/google-deepmind/mujoco) · **Apache-2.0** | Official DeepMind Unity plugin wrapping MuJoCo's generalized-coordinate rigid-body & contact solver (`MjScene`, `MjActuator`, `MjMocapBody`, capsule/convex collision geoms). | Can load our exact **dual-SMPL-X MJCF** generated by `SMPLSim` inside Unity 6! Lets us inspect ground reaction forces, friction cones, foot contact patches, and partner capsule clearances interactively in the Editor, and guarantees 1:1 physics parity with our offline Colab `Mink`/`MuJoCo` solver. | **ADOPT (Editor verification & dual-avatar physics sandbox).** Keep offline solve in Python/Colab; use Unity plugin for visual QA & interactive tuning. |
| **Unity Humanoid Avatar (`AvatarBuilder.BuildHumanAvatar`)** | Built into Unity 6 (`com.unity.modules.animation`) | Maps a custom skeleton into Mecanim's normalized muscle space (with built-in `Animator.SetIKPosition` / `SetIKRotation` and Avatar Masks). | Muscle-space retargeting compresses SMPL-X's 3 spine joints, collars, and 30 finger joints, introducing subtle drift between the SMPL-X skinning transforms and LHM++ splats. | **DO NOT convert `SmplxAvatar` to Mecanim Humanoid** for splat playback; only use if importing external non-SMPL-X Mixamo/store animations. |
| **RootMotion Final IK** (`FullBodyBipedIK`, `GrounderFBBIK`, `InteractionSystem`) | Commercial Asset Store (~$90, C# source included) | Industry-standard Unity full-body biped IK with `GrounderFBBIK` (pelvis + dual-foot raycast grounding with heel/toe pitch) and `InteractionSystem` (authored hand-on-shoulder / hand-on-back / hand-to-hand effector curves & pull weights). | Strongest off-the-shelf Unity runtime UI for partner holds and foot grounding; works on generic rigs via `BipedReferences` (can bind directly to SMPL-X 55 bones). However, closed-source commercial license conflicts with `head-movement`'s public MIT repo (`docs/GIT.md`). | **OPTIONAL commercial plug-in** (local/private branch only — cannot be committed to the public MIT `head-movement` repo). |
| **RootMotion PuppetMaster** | Commercial Asset Store (~$100) | Active ragdoll (`ConfigurableJoint` PD muscle drives tracking animated poses). | PhysX maximal-coordinate joints stretch under heavy partner forces and lack generalized-coordinate stability; worse than MuJoCo / ArticulationBody for accurate mocap refinement. | **SKIP.** |
| **Unity PhysX 5 `ArticulationBody`** | Built into Unity 6 (`com.unity.modules.physics`) | Featherstone reduced-coordinate solver (no joint stretching, robotics-grade articulation). | Great for single rigid-body robots, but requires high `solverIterations` for non-slipping feet and lacks Python/Colab differentiability or QP task-space IK (unlike MuJoCo + Mink). | **DEFER** in favor of MuJoCo Unity Plugin (same reduced-coordinate benefits + exact parity with Colab Python solvers). |
| **BioIK** (`sebastianstarke/BioIK`) & **AI4Animation / AI4AnimationPy** | [BioIK](https://github.com/sebastianstarke/BioIK) · [AI4AnimationPy](https://github.com/sebastianstarke/AI4Animation) (Research / MIT) | BioIK: evolutionary/memetic multi-objective numerical IK for Unity with joint limits & multi-effector goals. AI4AnimationPy: PyTorch neural motion / contact phase manifold toolkit. | BioIK is heavier CPU-wise on Quest than analytical Two-Bone IK + offline QP IK; AI4AnimationPy's phase-manifold foot-contact ideas are strong references for learned stance estimation. | **REFERENCE / OPTIONAL.** |
| **Meta XR Movement SDK** | Meta Unity UPM package | Live Quest headset/camera body tracking and JSON skeletal retargeting (`MSDKUtilityEditor`). | Designed for live VR self-avatar driving rather than offline high-accuracy 2-person dance video refinement. | **NOT NEEDED** for capture refinement (relevant only if adding live Quest self-practice overlay later). |

---

### 3b. NVIDIA Open-Source Robotics & Human Motion Libraries

NVIDIA's 2025–2026 robotics stack has converged around **Warp -> Newton (with MuJoCo Warp) -> SOMA -> ProtoMotions3**, almost all **Apache-2.0** code and directly runnable on **Google Colab G4 (96 GB Blackwell) / A100 / L4**:

| Project | Links | License | Body Model | Strengths for Foot Slip & Partner Contact | Limitations & Verdict |
|---|---|---|---|---|---|
| **NVIDIA Newton** + **NVIDIA Warp** + **MuJoCo Warp (`mujoco_warp`)** | [newton-physics/newton](https://github.com/newton-physics/newton) · [NVIDIA/warp](https://github.com/NVIDIA/warp) · [google-deepmind/mujoco_warp](https://github.com/google-deepmind/mujoco_warp) | **Apache-2.0** (Linux Foundation — NVIDIA + Google DeepMind + Disney Research) | URDF / MJCF / OpenUSD (via `SMPLSim` SMPL-X MJCF) | GPU-accelerated, differentiable rigid-body & contact physics (`MuJoCo Warp` backend + Featherstone/XPBD/VBD). Scales to thousands of parallel rollouts on Colab G4/A100/L4 (`pip install mujoco-warp`). Enables differentiable trajectory optimization through contact! | Rapidly maturing API; pair with CPU/GPU `MuJoCo + Mink` first, then scale batch optimization/RL on Colab G4 via `mujoco_warp` / `newton`. **HIGH PRIORITY (K3).** |
| **NVIDIA SOMA & SOMA Retargeter** | [NVlabs/SOMA](https://github.com/NVlabs/SOMA) · [NVIDIA/soma-retargeter](https://github.com/NVIDIA/soma-retargeter) | **Apache-2.0** code / NVIDIA Open Model weights | **SOMA** universal skeleton (maps from SMPL-X / GEM-X / BVH) | Built directly on Warp + Newton; solves frame-by-frame IK with proportional scaling, joint-limit clamping, and **dedicated foot-contact stabilization & foot-plant correction**. | Targets human-to-robot retargeting (Unitree G1/H2, etc.) rather than two-human close embrace; borrow/adapt its Newton foot-plant stabilization kernel for SMPL-X! **MEDIUM-HIGH PRIORITY (study & adapt).** |
| **NVIDIA ProtoMotions (`ProtoMotions3`) + MaskedMimic** | [NVlabs/ProtoMotions](https://github.com/NVlabs/ProtoMotions) | **Apache-2.0** code / NVIDIA Open Model weights | **SMPL, SMPL-X**, Unitree H1/G1 | Multi-backend (Newton, Isaac Lab, Isaac Gym, **MuJoCo**) GPU physics tracker & **MaskedMimic** physics motion inpainting (synthesizes physically grounded motion from sparse/unoccluded joints — directly relevant to our 44–48 s hidden follower spin!). Exports ONNX for Unity/runtime. | Single-agent tracking out of the box (partner counterbalance looks like a fall unless coupled). **HIGH PRIORITY for solo screening & MaskedMimic hidden-span infill (K3).** |
| **NVIDIA GEM / GEM-X** | [NVlabs/GEM](https://github.com/NVlabs/GEM) · [HF nvidia/GEM-X](https://huggingface.co/nvidia/GEM-X) | Apache-2.0 / NVIDIA Open | SMPL / SOMA (77 joints: body + hands + face) | Monocular 77-joint full-body+hand+face motion extractor; ungated HF weights updated Nov 2026. | Single-person, no partner contact; already noted in `HMR_BENCHMARK.md` §3b — benchmark only if ExMR stalls. |
| **NVIDIA Kimodo** | `SOMA-RP-v1.2` | R&D only (SMPL-X weights) | SMPL-X / SOMA | Already measured in `HMR_BENCHMARK.md` §2b: `43 mm` follow vs `69–72 mm` SLERP on 1 s gap. | Keep as **gap-fill baseline** to beat with MaskedMimic / DuoMo. |
| **PHC / PHC+ / `PHC_MJX` / `PULSE-X` & `SMPLSim`** | [ZhengyiLuo/SMPLSim](https://github.com/ZhengyiLuo/SMPLSim) · [ZhengyiLuo/PHC_MJX](https://github.com/ZhengyiLuo/PHC_MJX) · [ZhengyiLuo/PULSE](https://github.com/ZhengyiLuo/PULSE) | BSD-3-Clause Clear | SMPL / SMPL-H / **SMPL-X** | **`SMPLSim`** is the gold-standard procedural generator for shaped **SMPL-X MuJoCo MJCF** humanoids (needed by Mink, MuJoCo-Unity, Newton, and ProtoMotions!). `PHC_MJX` runs in JAX/MuJoCo on Colab GPUs/TPUs. | Keep `PHC` as solo screen only; **ADOPT `SMPLSim` immediately** as our shaped SMPL-X -> MuJoCo/Unity XML builder! |
| **GMR (General Motion Retargeting)** | [YanjieZe/GMR](https://github.com/YanjieZe/GMR) (ICRA 2026) | Open-source (MIT) | **SMPL-X**, AMASS, BVH -> robots | Real-time **CPU** IK retargeting explicitly engineered to eliminate foot sliding and self-penetration before physics tracking. | Single-humanoid; clean reference implementation of fast CPU foot-contact IK over SMPL-X. |
| **BeyondMimic** | [HybridRobotics/whole_body_tracking](https://github.com/shanpenghui/whole_body_tracking) · [motion_tracking_controller](https://github.com/HybridRobotics/motion_tracking_controller) | Open-source | Humanoids (ONNX C++ runtime) | Guided diffusion + dynamic whole-body tracking (sprints, spins, dynamic balance) with fast C++/ONNX inference. | Single-agent; useful reference for high-angular-velocity spin tracking. |

---

### 3c. Meta / Facebook Research Open-Source Libraries

Beyond `SAM 3 / 3.1`, `SAM 3D Body`, `Sapiens2`, and `DuoMo` (all already tracked in [HMR_BENCHMARK.md](HMR_BENCHMARK.md)), Meta released a **massive game-changer for our exact kinematics + contact problem**:

| Project | Links | License | Body Model | Why It Directly Solves Our Problem | Verdict |
|---|---|---|---|---|---|
| **Momentum / PyMomentum** | [facebookresearch/momentum](https://github.com/facebookresearch/momentum) (`conda-forge` / `pip install pymomentum-gpu` or `pymomentum-core`) | **MIT License** | **MHR**, SMPL, SMPL-H, **SMPL-X** | Production Meta Reality Labs C++/Python/PyTorch differentiable kinematic & numerical optimization engine (`solver2`). Natively supports **anatomical joint limits**, **floor/plane contact constraints**, **support-contact geometry helpers**, **capsule/distance-field self- and inter-person collision avoidance**, and **joint multi-character trajectory optimization** (solving both dancers simultaneously in one Gauss-Newton / Levenberg-Marquardt graph — orders of magnitude faster than custom Adam loops in `zouk_contacts.py`!). | **TIER-1 CANDIDATE (K2).** MIT license, GPU/CPU wheels, works cleanly on Google Colab! |
| **MHR (Momentum Human Rig)** | [facebookresearch/MHR](https://github.com/facebookresearch/MHR) | **Apache-2.0** | **MHR** (127 joints, 204 pose params, 45 decoupled shape params, 72 face blendshapes, 7 LODs) | Decouples bone lengths from soft-tissue shape (fixing SMPL-X's shape-skeleton coupling) and is the **native output of SAM 3D Body**! Optimizing kinematics in Momentum/MHR avoids slow MHR→SMPL-X conversion loss while providing artist-grade joint articulation. | **STRATEGIC EVALUATION (K2b):** test PyMomentum directly on SMPL-X first (zero pipeline break), then evaluate MHR native rig. |
| **SAM 3.1 / SAM 3D Body / Sapiens2 / DuoMo** | Already indexed in [HMR_BENCHMARK.md](HMR_BENCHMARK.md) §3b & §3d | SAM / Sapiens2 / XRCIA NC | Masks / MHR / 2D / SMPL | Upstream isolation, per-frame pose prior, high-res foot keypoints, and hidden-span infill feeding Stage A kinematics. | Keep per `HMR_BENCHMARK.md` queue. |

---

### 3d. Other Open-Source Kinematics, Robotics, Biomechanics & Two-Person Contact Projects

| Project | Links | License | Category | Strengths for Foot Slip & Partner Contact | Limitations & Verdict |
|---|---|---|---|---|---|
| **Mink** (MuJoCo Differential IK) | [kevinzakka/mink](https://github.com/kevinzakka/mink) | **Apache-2.0** | QP Whole-Body Differential IK (MuJoCo) | **#1 fastest, cleanest dual-dancer prototype!** Loads **two shaped SMPL-X dancers (`SMPLSim`) into ONE MuJoCo XML**, then solves a fast convex QP per frame (1–3 ms on CPU!) with: (1) `FrameTask` foot-plant lock (position locked, yaw free for pivots), (2) `RelativeFrameTask` for hand-to-hand, hand-on-shoulder, hand-on-back, and forearm-on-shoulder holds, (3) `CollisionLimit` velocity dampers on capsule pairs (reusing `zouk_contacts.py`'s ~70 capsules!), (4) `ConfigurationLimit` anatomical joint bounds, (5) `PostureTask` anchored to MAMMA. | Frame-by-frame velocity-level QP (needs bidirectional smoothing or window pass to avoid lag on sudden contact switches). **TIER-1 #1 PROTOTYPE (K1).** |
| **Pinocchio + Pink** | [stack-of-tasks/pinocchio](https://github.com/stack-of-tasks/pinocchio) · [stephane-caron/pink](https://github.com/stephane-caron/pink) | BSD-2 / **Apache-2.0** | C++ Rigid-Body Dynamics + QP IK | Ultra-fast C++ analytical Jacobians, inverse dynamics (joint torque / GRF checks), and task-space QP IK (`Pink`, the predecessor of `Mink`). | Slightly more plumbing than `Mink` for Unity parity (MuJoCo gives us the official Unity plugin for free). **STRONG ALTERNATIVE to K1.** |
| **AssistMimic** *(CVPR 2026, NEW!)* | [YutoShibata07/AssistMimic](https://github.com/YutoShibata07/AssistMimic) · [arXiv 2609.06591](https://arxiv.org/abs/2609.06591) | Research | Two-Person MARL Physics Tracking | **Directly breaks the single-body physics barrier from `BODY_TRACKING_RESEARCH_2026-11.md` Finding 4!** Co-adapts policies for **two interacting humans exchanging physical support forces** via Multi-Agent RL, dynamic reference retargeting from noisy close-range mocap, and contact-promoting rewards (instead of pushing partners apart like `MultiPhys`). | Trained on assistive/caregiving HHI rather than partner dance — requires fine-tuning/adaptation on Colab G4/A100 for Zouk embraces & spins. **TIER-2 R&D BREAKTHROUGH (K4).** |
| **Human-X Interaction** *(ICCV 2025 Highlight)* & **InterMimic** *(CVPR 2025)* | [InterMimic arXiv 2502.20390](https://arxiv.org/abs/2502.20390) | Research | Interaction Physics Tracking | Teacher-student curriculum RL specifically designed to clean noisy mocap contacts (foot/hand artifacts & interpenetration) in physics simulation. | InterMimic targets HOI; Human-X targets reactive single-partner control; inspect reward shaping for K4. |
| **Genesis** | [Genesis-Embodied-AI/genesis-world](https://github.com/Genesis-Embodied-AI/genesis-world) | **Apache-2.0** | Multi-Physics Differentiable GPU Sim | Fast Pythonic GPU rigid + soft-body physics (potentially useful for soft tissue/clothing/hair contact in the future). | Less standardized humanoid/SMPL-X tooling than MuJoCo + Newton right now. **WATCH LIST.** |
| **JAX-IK** | [hvoss-tech-fak/JAX-IK](https://github.com/hvoss-tech-fak/JAX-IK) | Open-source | Differentiable GLB/SMPL-X IK | Native SMPL-X GLTF/GLB IK + SDF collision in JAX (runs on Colab GPUs/TPUs). | Less battle-tested than PyMomentum & Mink. **WATCH LIST.** |
| **Loco-MuJoCo** | [robfiras/loco-mujoco](https://github.com/robfiras/loco-mujoco) | MIT | MuJoCo / MJX / MJWarp Imitation Benchmark | Ready-made MuJoCo/MJWarp humanoid pipelines & AMASS/LAFAN1 retargeting code. | Useful reference for Colab MJWarp scripts. |
| **OpenCap Monocular / OpenSim Batch Dynamics** | [utahmobl/opencap-monocular](https://github.com/utahmobl/opencap-monocular) · [PARCO-LAB/opensim-batch-dynamics](https://github.com/PARCO-LAB/opensim-batch-dynamics) | Research / Apache-2.0 | Biomechanical Contact & Inverse Dynamics | Heel/toe contact-constrained kinematics + single floor plane across contacts + torque/GRF estimation from SMPL-X without force plates. | Already referenced in `HMR_BENCHMARK.md` §3b; borrow heel/ball/toe contact-plane constraints for K1/K2. |

*Previously tested / rejected methods from [HMR_BENCHMARK.md](HMR_BENCHMARK.md) & [BODY_TRACKING_RESEARCH_2026-11.md](BODY_TRACKING_RESEARCH_2026-11.md) (do NOT re-test): `MultiPhys` (no license, broken custom path, worsens dance accuracy), `CloseApp` (tie), `VolumetricSMPL` (duplicates MAMMA SDF), `PromptHMR` (worse facing & swaps), `BUDDI` / `Duolando` (non-dance / non-video), `PhysHMR` (worse skating than GVHMR).*

---

## 4. Recommended "Well-Governed Dual-Avatar Kinematics" Architecture

Why a **hybrid constrained-kinematics + selective-physics** architecture beats both pure 2D-keypoint fitting (MAMMA alone) and pure forward physics ragdolls (PHC / MultiPhys):

```
SAM 3.1 / 2.1 Masks ──> MAMMA 3D Fit (+ ExMR / SAM 3D Body prior)
                             │
                             ├──> Stance Detector (E2b loaded-point + ExMR static_conf_logits + heel/ball patch)
                             ├──> Partner Hold Graph (generalized zouk_contacts.py: Viterbi sites + 2D obs)
                             │
                             ▼
     ┌───────────────────────────────────────────────────────────────────┐
     │ STAGE A (Offline, Google AI Pro Colab G4/A100 primary; CPU Mink) │
     │   Dual-Avatar Constrained Kinematics (SMPLSim + Mink / PyMomentum)│
     │   • Joint state q = [q_lead, q_follow] (2 shaped SMPL-X rigs)     │
     │   • Floor Contact: lock loaded sole patch (heel/ball) to y=0,     │
     │     v_xz=0, YAW FREE (pivots stay natural!), CoM-consistent knees │
     │   • Partner Contacts (RelativeFrameTask):                         │
     │       - Lead L-hand <-> Follow R-hand (coupled midpoint + twist)  │
     │       - Lead R-palm <-> Follow scapula / upper-back / shoulder    │
     │       - Follow L-hand/forearm <-> Lead R-shoulder / upper-arm     │
     │   • Collision Barriers: ~70 SMPL-X capsules (inter-dancer +       │
     │     hand-vs-own-forearm + knees/shins), zero-push repulsion band  │
     │   • Anatomical Limits: wrist fold, elbow hyperextension, knee     │
     │   • 2D Guardrail: reject/relax any window that degrades feet px   │
     │     > +0.3 px or held-out view reprojection (HMR_BENCHMARK B1-B3) │
     └───────────────────────────────┬───────────────────────────────────┘
                                     │ Refined SMPL-X motion (smplx_kin/)
                                     ▼
     ┌───────────────────────────────────────────────────────────────────┐
     │ STAGE B (Unity 6 — head-movement/, 55-bone SmplxAvatar + LHM++)  │
     │   • Keep 55-bone SMPL-X rig verbatim (preserves LHM++ splats!)   │
     │   • Optional Animation Rigging / Burst Two-Bone IK post-pass:     │
     │       - Sub-frame shoe-sole floor clamp (y = 0 + FootCut offset)  │
     │       - Smooth contact-orb / hand-lock micro-polish on playback   │
     │   • Editor-only MuJoCo Unity Plugin QA Scene:                     │
     │       - Load same dual SMPLSim MJCF to inspect floor reaction     │
     │         forces, foot slip trails, and capsule clearances live     │
     └───────────────────────────────────────────────────────────────────┘
```

### Key Design Principles Specific to Partner Dance (Brazilian Zouk)
1. **Never lock foot yaw during stance:** Zouk relies constantly on ball-of-foot pivots and controlled slides. Lock the **3D contact patch centroid** (sole vertices within 1 cm of the lowest point, per `pose_refine.py` E2b) in `(x, y=0, z)` weighted by stance probability, while leaving yaw around the floor normal free.
2. **Use `RelativeFrameTask` (attraction + surface normal alignment) — NOT pure repulsion — for partner holds:** Naive collision solvers (`MultiPhys`, `worldhmr-fastcam`'s 0.2 m repulsion) blow apart close embraces. Every hold pairs a **target site + outward normal** on the partner's local bone frame (already defined in `zouk_contacts.py`: palm, forearm, shoulder top, shoulder blade, upper/mid back, waist) with a **zero-penetration capsule barrier** (`margin = 2–5 mm`, matching our 8-phone reference's physical skin/clothing compression band).
3. **Generalize `zouk_contacts.py` from single-arm recap to both dancers & all routes:** Today `zouk_contacts.py` solves only the leader's right arm on `larissa_kadu_recap`. Moving its ~70 fitted SMPL-X capsules, named contact sites, and Viterbi hold detector into a dual-avatar `Mink` or `PyMomentum` solver lets **both dancers' arms, shoulders, spines, and stance feet co-adapt** (e.g., if the follower's shoulder rotates slightly within 2D reprojection tolerance while the leader's elbow adjusts, the hand lands cleanly on the shoulder blade with zero arm whip!).
4. **Preserve 2D image fidelity via `HMR_BENCHMARK.md` acceptance gates:** Every kinematics/physics pass must be evaluated on suites **B1** (`larissa_kadu_38` phone 06 clean `58–62 s` + hidden `44–48 s`), **B2** (`{06,07}` 2-cam and `{04,06,07}` 3-cam with phone 01 held out), and **B3** (`lucas_luiza` held-out Steadicam). A pass is adopted only if:
   - Stance contact-point slip drops **>= 50%** vs E2b (`35/63` 8-cam, `72/136` 2-cam, `63/163` 3-cam) AND tail p95 slip drops significantly;
   - Exact mesh inter-dancer penetration (generalized winding number via `mesh_contact.py`) drops **>= 70%** with zero new whips (> `0.55 m/s` added velocity);
   - Held-out camera reprojection does **not** worsen (`<= +0.3 px` feet in fitted views, `<= +0.2 px` held-out);
   - PA22 does **not** regress (and improves on hidden/occluded spans).

---

## 5. Compute Routing: Google AI Pro Primary, RunPod Secondary

As requested (2026-11-27), `dancecap/cloud/` is now configured with **Google AI Pro (Colab) as primary** (`prefer_primary_provider = True`, `providers = ["colab", "runpod"]`) and **RunPod as automatic secondary fallback**:

| Workload Preset (`python -m dancecap.cloud plan <preset>`) | Primary Choice (Google AI Pro) | Prepaid Units (of 600.0) | Marginal Cash | Secondary Fallback (RunPod) |
|---|---|---:|---:|---|
| `kinematics-ik` (Mink / PyMomentum dual-avatar IK, modern CUDA) | **Colab G4** (96 GB Blackwell) -> A100-40 -> L4 -> T4 | ~3.4 u (~23 min) | **$0.00** | EU-RO-1 SECURE+VOL -> Community 4090 |
| `physics-sim` (Newton / MuJoCo-Warp / ProtoMotions3 / AssistMimic) | **Colab G4** (96 GB Blackwell) -> A100-40 -> A100-80 -> L4 | ~8.0 u (~55 min) | **$0.00** | EU-RO-1 SECURE+VOL -> Community H100/4090 |
| `mamma-fit` (MAMMA on torch 2.5.1 / cu124, `max_cc=9.0`) | **Colab A100-40** -> A100-80 -> L4 | ~5.3 u (~59 min) | **$0.00** | EU-RO-1 SECURE+VOL -> Community 4090 |
| `e5-sam31` (SAM 3.1 Object Multiplex) | **Colab G4** (96 GB Blackwell) -> A100-40 -> L4 | ~5.0 u (~34 min) | **$0.00** | EU-RO-1 SECURE+VOL -> Community 4090 |

**Note on Google AI Pro environment reuse:** Persistent caches live in Google Drive (`hmdrive:hm-farm/cache` via rclone, zero per-VM click) so `env/kinematics.tar` and `env/physics_sim.tar` unpack in ~2–3 min on every new Colab session. Because modern `PyMomentum`, `Newton`, `MuJoCo-Warp`, and `ProtoMotions3` support PyTorch 2.8+ / CUDA 12.8+, they unlock the **Colab G4 (96 GB Blackwell, ~1.1x RTX 4090 speed)** immediately without the `max_cc=9.0` cap that restricts legacy torch 2.5.1 environments.

---

## 6. Phased Benchmark & Engineering Plan (K1–K5)

Every experiment runs **Colab-first ($0 marginal cash)** and reports directly into [HMR_BENCHMARK.md](HMR_BENCHMARK.md):

| ID | Experiment | Stack | Benchmark Suites | Pass Bar | Compute Target | Est. Cost |
|---|---|---|---|---|---|---|
| **K1** | **Dual-Avatar MuJoCo + Mink Constrained IK** (foot slip + hand-to-hand / hand-on-shoulder / hand-on-back + ~70 capsules + anatomical limits) | `SMPLSim` + `mujoco` + `mink` + `zouk_contacts` sites/holds | B2 (`larissa_kadu_38` 8-cam, 3-cam `{04,06,07}`, 2-cam `{06,07}`) + B1 (`58–62 s`) | Slip `-50%` vs E2b (incl. p95); hand/arm penetration `-70%`; held-out phone 01 `<= +0.2 px`; PA22 no regression | Local CPU / Colab L4 (`kinematics-ik`) | `0–2 u` (`$0`) |
| **K2** | **Meta PyMomentum Dual-Character Trajectory Solver** (A/B vs K1 Mink; adds multi-frame temporal smoothness + analytical 2D reprojection term directly inside Gauss-Newton!) | `facebookresearch/momentum` (`pymomentum-gpu`) on SMPL-X (+ optional MHR test) | Same B1 + B2 + B3 (`lucas_luiza`) | Beats K1 on temporal smoothness (jitter) & held-out 2D px at equal or lower slip & penetration | Colab G4 / A100 (`kinematics-ik`) | `2–4 u` (`$0`) |
| **K3** | **NVIDIA ProtoMotions3 + Newton / MuJoCo-Warp Physics Screening & MaskedMimic Infill** | `NVlabs/ProtoMotions` + `newton-physics/newton` + `mujoco_warp` | B1 `44–48 s` hidden follower spin (43 hidden frames) + solo windows of B2 | Solo physics screen flags implausible poses accurately; MaskedMimic beats Kimodo (`43 mm`) / ExMR (`74.4 mm`) on hidden span without violating partner clearance | Colab G4 (`physics-sim`) | `6–10 u` (`$0`) |
| **K4** | **Two-Person Force-Exchanging MARL Pilot (`AssistMimic`)** | `YutoShibata07/AssistMimic` adapted to SMPL-X dance embraces | B2 close-embrace & counterbalance windows (8-cam & 3-cam) | Tracks partner-supported leans/dips without pushing partners apart (must beat `MultiPhys` and keep PA22 within 10 mm of kinematic ref) | Colab G4 / A100 (`physics-sim`) | `10–20 u` (`$0`) |
| **K5** | **Unity 6 Runtime Polish & MuJoCo Editor QA Scene** | `head-movement/`: `com.unity.animation.rigging` Burst Two-Bone IK (shoe-sole floor clamp + soft contact lock) + optional `com.google-deepmind.mujoco` Editor scene | Visual review + Unity EditMode/PlayMode tests on `06_LarissaKaduRecap` & `larissa_kadu_38` | Zero visual foot floating/sinking with shoes ON/OFF; LHM++ Gaussian splat skinning intact; Quest frame budget `< 0.5 ms` overhead | Local Unity 6 (`6000.6.10f1`) | `$0` |
