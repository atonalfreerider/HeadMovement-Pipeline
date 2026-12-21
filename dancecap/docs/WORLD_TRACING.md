# World Tracing (World Labs) as the one-phone 4D reconstruction: benchmark and decision

**Status 2026-12-21: decided. World Tracing becomes primary nowhere** (section 5). The owner asked to benchmark World
Labs' new open-source World Tracing, use it as the primary system for synthesizing a 4D Gaussian splat, use it to help the
MAMMA 3D pose, and make it primary wherever it beats our current best. This file is the decision record. Section 2 was
written **before** any World Tracing output existed (the pre-registration); the results and the decision follow in
sections 4-6. A side finding (4.4.3): a November merge in mamma-turing disabled the foot-floor contact of every one-camera
MAMMA fit; it is not World Tracing's doing and is left to the owner.

## 1. What World Tracing is (verified 2026-12-20)

- "World Tracing: Generative Pixel-Aligned Geometry Beyond the Visible", Hao Zhang et al., World Labs + UIUC, NeurIPS 2026
  spotlight (arXiv 2606.13652). Code: github.com/haoz19/world-tracing @ `aa38768` (inference only). Licence: **CC BY-NC-ND
  4.0** for code, weights and demo (non-commercial research; no redistribution of derivatives). We call the unmodified
  package on our own pods and keep weights and outputs out of git.
- A flow-matching diffusion transformer (WT-DiT) predicts, per input pixel, a stack of `L = 6` camera-space XYZ maps:
  layer 0 is the visible surface, layers 1..5 the next intersections of the pixel's ray with surfaces behind it. No colour
  or visibility is predicted; validity comes from the input alpha.
- Models used here: **`r91b`** (dynamic, `haoz19/dynamic-model-v2` @ `655f186`, 2.1B parameters, 504 x 504, 24-frame
  clips of RGBA frames on mid-grey, metric units, about 2 min per clip and 44 GB on an A100 by its card; measured here: 4.4 min per clip on an A100-SXM4-80GB). Long videos go through its
  own `wt.long_video.infer_long_video` (windows at stride 16 with shared noise, per-window scale chained on the overlaps,
  every frame mapped to frame 0's intrinsics, edge-flyer cleanup).
- It is **not** a human model, a pose estimator or a splat generator: no joints, no SMPL, no Gaussians, no colour for the
  hidden layers. Everything below builds those on top of its geometry.

## 2. Pre-registration (written before the first result)

Test material: phone 06 of `larissa_kadu_38` (8 phones; the 8-phone MAMMA fit is the reference), window **A = 58-62 s**
(the window of every one-camera candidate so far) and window **B = 44-48 s** (the confirmation window of fit B + SAM 3D
Body, where the follow spins about 630 degrees mostly hidden behind the lead).

**World Tracing inputs** (`mono4d/cand_worldtracing.py`): one square crop per window by WT's own rule, alpha = SAM 2.1
masks. Variants in priority order: `A_couple_s42` (both dancers, the primary), `A_lead_s42`, `A_follow_s42`, the same three
on B, and `A_couple_s43` (a second seed, for sampling variance).

### 2.1 Geometry (no decision; it explains the other two)
Against the reference meshes ray-cast from phone 06 on WT's 504 grid (all hits, per dancer), on pixels inside the SAM
union mask where both have a surface:
- layer-0 depth error (median, p90), raw and after one oracle scale per window (diagnostic only) and the scale itself;
- per-dancer along-ray depth error (median over the dancer's pixels per frame), the analogue of the pelvis depth error;
- couple depth-gap error (follow minus lead);
- first hidden surface (reference 2nd hit) depth and body-thickness error;
- **occluded-partner recall**: where the ray hits the lead and then the follow behind, is there a WT layer within 5 cm of
  the follow's entry depth;
- chamfer accuracy (WT points to the reference surface) and completeness (reference surface to WT points), 3 cm.
The same numbers for fit B, fit B + SAM 3D Body (the current best one-camera pose) and SAM 3D Body meshes. The
reference is an unclothed body, so the signed layer-0 error (clothing in front of skin) is reported too.

### 2.2 Pose: World Tracing inside MAMMA_MONO
A new MAMMA_MONO term (`wt_points_loss`, mamma-turing `optimization/utils/mono.py`): each dancer's World Tracing points
(from that dancer's own WT run, all layers, body mask without hair) pull the dancer's SMPL-X surface, one-sided
point-to-surface, Geman-McClure (sigma 3 cm) beyond a 1.5 cm clothing dead zone, weighted by visible mask area. Fits on
the derived one-phone takes, one after another on one pod:

| tag | recipe | role |
|---|---|---|
| `c3db` | fit B + SAM 3D Body prior w 0.5 (`3db_w05`) re-run on the current code | the control |
| `wt1` | `c3db` + `wt_points_loss` w 1, WT scale refitted per window (only relative depth from WT) | **primary** |
| `wt1raw` | the same with WT's metric scale as predicted | secondary |
| `wtonly` | fit B + `wt_points_loss` w 1 (no SAM 3D Body prior) | ablation |

Window B: `c3db` and `wt1`. **Decision rule:** `wt1` becomes the default one-phone recipe if, on **both** windows, the
mean of the lead and follow PA-MPJPE-22 medians is lower than the control's, the mean pelvis median is not worse by more
than 5 mm, and the jitter (`accel_rr`) stays within 1.2x the control's. Otherwise the current recipe stays primary.
*Addendum, 2026-12-20 21:10, written before any pose fit ran (after the term's review; the first real WT output,
A_couple_s42, had been scored by the geometry benchmark):*
- *Implementation fix:* the builder had clamped the per-window WT scale to [0.8, 1.25]; real WT depth is 2.14x too shallow
  (geometry s* = 2.1395), so `wt1` would have been a no-op. The rule above says "refitted per window" and sets no clamp:
  the clamp is now [0.25, 4] (the scale converges to 2.08-2.13 from 1 on the real data). Correspondences are point to
  surface (closest point on the triangles around the nearest vertex), as written above; the first build used the nearest
  vertex.
- *Replicates:* identical reruns of one recipe differed by up to ~90 mm in pelvis error on the local GPU (review), enough
  to flip the rule. Each decision recipe (`c3db`, `wt1`, both windows) therefore runs **3 times** on the pod. The rule is
  applied twice: (a) to the first run of each recipe, as pre-registered, and (b) to the per-criterion medians over the 3
  runs. `wt1` becomes the default only if **both** pass. `wt1raw` and `wtonly` run once each and are reported only.

### 2.3 4D Gaussian splat
`wt_4dgs` (`mono4d/wt_4dgs.py`): per frame, one isotropic Gaussian per World Tracing point of `A_couple_s42` (all layers,
duplicates merged), size from the pixel footprint, in the world frame by phone 06's track. Colour: layer 0 from the input
pixel; hidden layers by `canon` (**primary**: colours accumulated per SMPL-X vertex over the window from the visible layer,
on the one-phone fit's meshes) or `copy` (the visible pixel's colour). Rendered with one renderer at the appearance
benchmark's views (`mono4d/compare/views.json`, 6 instants x phones 02, 03, 06) and at the other held-out phones 01, 04,
05, 07 at the same instants; scored by the existing harness (PSNR / SSIM with colour correction, LPIPS, IoU, coverage)
plus the Jev defect gate (`judge.PRESETS["real"]`). **Decision rule:** `wt_4dgs` becomes the primary 4D splat if, on
the views held out for both methods, it beats the current best (LHM++ 1-phone skinned splats, posed by the best
available one-phone fit) on both the colour-corrected LPIPS and PSNR medians, and passes the Jev defect gate. LHM++
posed by the 8-phone reference is reported as an oracle row, not as the bar.

### 2.4 Novel views for multi-view MAMMA (the mono4d route of MONO4D_NOVEL_VIEWS.md)
Screen first: WT-4DGS renders at the held-out phones against the real frames (YOLO11x-pose PCK@0.1, mask IoU, extra
people), gate thresholds `holdout.VERDICT` / `gate.GATE` (PCK median >= 0.8, IoU >= 0.6, extra people <= 5 %). The ring
render and the multi-view fit A run only if the screen passes (Atlas scored PCK 0.19 here).
*Clarified before any World Tracing render existed (2026-12-20, after the tool's review):* the screen is read **per held-out
phone**, as `gate.decide` does (every held-out phone must pass on its own); the pooled numbers are reported beside it.

## 3. Compute and cost

World Tracing: one pod job per variant (`remote/cand_worldtracing/jobs/<variant>.json`, written by
`python -m dancecap.mono4d.cand_worldtracing job`), two A100-80GB sessions in parallel (window A: A_couple_s42, A_lead_s42,
A_follow_s42, A_couple_s43; window B: B_lead_s42, B_follow_s42, B_couple_s42). MAMMA fits: one session, run one after
another. Runpod balance at the start: $13.73 ($11.73 usable).

Run log:
- 2026-12-20 19:02, H100 NVL, $0.90: install timed out once, then the checkpoint download was refused (the Hugging Face repo
  is gated "auto": approval on accepting the terms, which the owner did). The job now passes the owner's HF token.
- 2026-12-20 19:51, A100-SXM4-80GB $1.39/h, about $0.5, stopped by hand: the first real timing is **4.4 min per 24-frame
  window** (official settings: bf16, 20 sampling steps, about 42 GB), so a 120-frame variant (7 windows) needs about 32 min,
  not the 2 min per clip of the model card's A100 figure. Every variant had a 22-min limit and would have been killed. The
  limit is now 45 min and every variant is its own job, downloaded when it ends.
- 2026-12-20 20:14-22:34, window A, A100-SXM4-80GB community $1.39/h, **$3.23**: A_couple_s42, A_lead_s42, A_follow_s42,
  A_couple_s43 (1945-2428 s each).
- 2026-12-20 20:14-20:54, window B: 16 launch attempts on community A100s ($0.08 in all); every A100 SXM offer landed on
  one host whose GPU failed CUDA initialisation (error 108), the other A100 / H100 offers were out of stock.
- 2026-12-20 20:57-22:38, window B, A100-SXM4-80GB **secure** cloud $2.19/h, **$3.68**: B_lead_s42, B_follow_s42,
  B_couple_s42 (1985-1996 s each).
- 2026-12-20 22:07-23:32, MAMMA fits, RTX 4090 secure $0.89/h, **$1.26**: smoke, then 3 rounds of the four decision fits,
  then `wt1raw` and `wtonly` (fit times 143-490 s).

**Total Runpod spend: $9.65** (21 pods; every one deleted at its session's end, none left running). Runpod balance after
the work: $3.83 ($1.83 inside the local spend cap).

## 4. Results

Paths are under `dancecap/work/larissa_kadu_38/mono4d/`. Numbers come from the tools' own reports (paths given) and were
re-derived by independent verifiers with their own code (2026-12-20/21), except a few that exist only in the verifiers'
scripts (the tilt, relief and scale-plus-offset numbers of 4.1, the empty render of 4.2, the pose mechanism of 4.4); those
scripts and their outputs are kept in `worldtracing/verify_notes/`. WT = World Tracing r91b, seed 42 unless said otherwise.

### 4.1 Geometry, window A (`geometry/A_couple_s42/metrics.md`)

WT's metric depth is **2.14x too shallow** (s* = 2.1395; WT puts the couple at about 1.75 m from phone 06, the true
distance is 3.1-4.1 m), and its own focal is 18 % short (535.7 px against phone 06's 651.8 px on the 504 grid; the
per-dancer and other runs give 497 / 596 px (A lead / follow) and 551 / 567 / 559 px (B lead / follow / couple) against
508.5 px on B, and 555 px for the second seed on A, so the focal error is not even of one sign). The scale
error is nearly constant (per-frame oracle scale p10-p90 2.09-2.19), and a scale fitted to the one-phone fit alone
(s_fit = 2.1388, no reference data) recovers it to 0.03 %. Fixing the scale does not fix the geometry:

| visible surface along phone 06's rays (mm) | WT raw | WT x s_fit (non-oracle) | WT x s* (oracle) | best one-phone fit (3db_w05) |
|---|---|---|---|---|
| layer-0 depth error, median / p90 | 1884 / 2071 | 96.8 / 245 | 97.0 / 245 | 44.0 / 113 |
| same, one oracle scale per frame | 77.8 | | | 29.9 |
| lead / follow along-ray error | 1908 / 1842 | 70 / 90 | 71 / 90 | 32 / 37 |
| couple depth-gap error | 121 | 102 | 102 | 48 |
| first hidden surface depth error | 1920 | 127 | 127 | 42 |
| body thickness, method / reference | 101 / 128 | 215 / 128 | 215 / 128 | 154 / 131 |
| occluded partner recall 5 cm / 10 cm (pre-registered order) | 0.000 / 0.000 | 0.368 / 0.630 | 0.368 / 0.631 | 0.494 / 0.667 |
| chamfer accuracy median (mm) / completeness 3 cm | 1598 / 0 % | 58 / 42 % | 58 / 42 % | 25 / 62 % |

The scaled rows are post-result diagnostics (the raw row is the pre-registered one). Reading: once scaled, WT is 2-3x
worse than the one-phone fit on depth, hidden-surface and chamfer accuracy, moderately worse on partner recall at 5 cm,
completeness and layer count, and level only on recall at 10 cm. Its depth is distorted in more than one way: the
front-to-back relief is stretched 1.5-1.7x on window A (within-body depth range 1.49x, thickness 1.68x; window B
thickness 1.27x), and each body is tilted the wrong way from top to bottom (heads too far, feet
too near: -29 mm per 100 image rows against the reference's +36; the one-phone fit has +37). No single scale, nor a scale
plus an offset, removes it (best oracle fit about 76 mm). WT's deeper layers mostly repeat the surface in front of them
(75-91 % of the points of layers 2-5 merge into an earlier layer at 1 cm; 70-88 % after scaling). The pre-registered
signed layer-0 error (clothing would make it negative) is -1884 mm raw and -1.2 mm after s_fit, against -8.3 mm for the
one-phone fit, so after scaling there is no clothing offset to read. The second seed (`A_couple_s43`, below) reaches the
fit's partner recall at 5 cm (0.49 against 0.494) but agrees with the reference's layer count less often (0.47; seed 42
0.66, fit 0.84), so "moderately worse on partner recall" holds for seed 42 only.

**Window B and a second seed** (`geometry/compare.md`). Window B (44-48 s, the follow spins about 630 degrees mostly
hidden behind the lead) is much worse for WT: scale 1.88x (s_fit 1.87), and after that scale layer 0 is 188 mm (oracle
194 mm) against 53 mm for the best one-phone fit; lead / follow along-ray error 208 / 278 mm against 37 / 134 mm; gap
393 mm against 110 mm; occluded-partner recall at 5 cm 0.015 against 0.114: on the window where seeing behind the lead
would matter most, WT recovers almost none of the hidden follow. A second seed on window A (`A_couple_s43`) gives scale
2.10 and layer 0 110 mm after scaling (seed 42: 97 mm); the two seeds' visible surfaces differ by a median 37 mm (26 mm
after aligning their scales), which is 0.6-0.84 of the one-phone fit's whole 44 mm error: WT's sampling noise alone is
nearly as large as the fit's total error. More on window B: accuracy 97 mm and completeness 16 % (fit 31 mm / 46 %),
first hidden surface 204 mm (fit 51 mm), signed layer-0 -17 mm after s_fit (fit -19 mm). The window-B scale is not
constant (per-frame oracle scale p10-p90 1.73-2.02, a jump near clip frame 80), so "nearly constant" above holds for
window A only; even one oracle scale per frame leaves 54 mm on B (fit 33 mm). SAM 3D Body meshes were benchmarked on
window A only. The per-dancer runs (`*_lead_s42`, `*_follow_s42`) were not run through the geometry benchmark; their
fit to the reference bodies is in the pose term's prior reports (`work/larissa_kadu_38_mono06{,_w44}/mamma/wt_points_s42.md`).

### 4.2 4D Gaussian splat (rule 2.3): **WT does not become the primary splat**

`compare/wt_4dgs_scores.md`, medians over the 72 dancer-views held out for both methods (phones 02, 03 at the six
instants, and 01, 04, 05, 07):

| method | role | PSNR cc | LPIPS cc | IoU | Jev bad / 36 | rule |
|---|---|---|---|---|---|---|
| LHM++ 1-phone, posed by the one-phone fit (`lhmpp_1phone_mono`) | **the bar** | 15.83 | 0.191 | 0.672 | 5 (ok) | |
| `wt_4dgs_canon` (WT scale, canon colours) | **pre-registered decision** | 14.36 | 0.242 | 0.000 | 27 (FAIL) | loses |
| `wt_4dgs_copy` | secondary colour mode | 14.36 | 0.242 | 0.000 | 28 (FAIL) | loses |
| `wt_4dgs_canon_sfit` (scale fitted to the one-phone fit, s = 2.1905 by the builder's gauge) | post-result diagnostic | 15.30 | 0.202 | 0.429 | 34 (FAIL) | loses |
| `wt_4dgs_copy_sfit` | post-result diagnostic | 15.23 | 0.204 | 0.429 | 30 (FAIL) | loses |
| same at s = 2.1388 (verifier's rebuild) | post-result diagnostic | 15.39 | 0.199 | 0.466 | not judged | loses |
| LHM++ 1-phone, posed by the 8-phone reference | oracle row | 16.71 | 0.167 | 0.785 | | |

The pre-registered splat sits at 0.47x the true distance, so at the held-out phones it is a small couple off to one side
or nothing at all; it scores like an empty render (an all-black render gets 14.34 / 0.243). Scaled to the one-phone fit
it lands in the right place but still loses on both metrics and fails the Jev defect gate: the backs of the bodies show
the front colours (WT predicts no colour for hidden surfaces), side-on surfaces break into stair-stepped stripes, arms
smear, and heads and arms are doubled (seen at phones 01, 05 and 07; Jev flagged a duplicate person at 02, 03 and 05).
SSIM cc and coverage (pre-registered, not in the rule): bar 0.350 / 0.806, `canon` 0.340 / 0.000, `canon_sfit` 0.321 /
0.711. Caveat in the bar's favour: its avatars carry the 8-phone
reference's body shape (`betas[:10]`); it cannot change the decision row. Jev (jev-1.13.0, preset "real"): 180 requests,
558,039 input tokens, $0.023.

### 4.3 Novel views for multi-view MAMMA (2.4): **screen fails; ring render and multi-view fit not run**

Every WT splat fails on every held-out phone (PCK@0.1 median 0.0-0.69, mask IoU 0.0-0.74; the best, `canon_sfit`,
pooled PCK 0.38 on phones 02/03 and 0.46 on 01/04/05/07). The bar passes on all six phones (PCK 0.93-1.0, IoU 0.70-0.82). The extra-people criterion fails too for
`copy_sfit` on phones 01/04/05/07 (0.12 against the 0.05 limit). `compare/views2d/summary_views{,_ext}.md`.

### 4.4 Pose: World Tracing inside MAMMA_MONO (2.2 + addendum): **wt1 fails; the current recipe stays primary**

15 fits on one RTX 4090 (session `20261220-220745-batch`), imported and judged by `python -m dancecap.mono4d.wt_mamma
import` / `decide`; `worldtracing/mamma/decision.{md,json}`. Criteria: the mean of the lead and follow medians (mm;
`accel_rr` in mm/frame^2).

| window | recipe | runs | PA-MPJPE-22 | pelvis | accel_rr |
|---|---|---|---|---|---|
| A | `c3db` (control) | 3, bit-identical | 32.5 | 71.2 | 4.62 |
| A | `wt1` | run 1 / 2 / 3 | 45.0 / 40.9 / 48.3 | 374 / 187 / 327 | 5.21 / 6.44 / 6.29 |
| A | `wt1raw` (reported only) | 1 | 33.5 | 72.9 | 4.63 |
| A | `wtonly` (reported only) | 1 | 53.9 | 236 | 6.22 |
| B | `c3db` (control) | 3, bit-identical | 71.1 | 232.7 | 6.05 |
| B | `wt1` | run 1 / 2 / 3 | 69.2 / 65.0 / 62.1 | 262 / 297 / 129 | 8.12 / 6.85 / 8.57 |

| rule | window | d PA22 (must be < 0) | d pelvis (must be <= +5) | accel ratio (must be <= 1.2) | result |
|---|---|---|---|---|---|
| (a) first runs | A | +12.4 | +303 | 1.13 | fail |
| (a) first runs | B | -2.0 | +28.8 | 1.34 | fail |
| (b) medians of 3 runs | A | +12.4 | +256 | 1.36 | fail |
| (b) medians of 3 runs | B | -6.1 | +28.8 | 1.34 | fail |

**Decision (pre-registered): KEEP CURRENT.** `wt1` fails both rules on both windows; window A alone fails by a wide margin
in every run. The one positive signal: on window B the hidden follow's PA22 improves (95-109 mm against 112), but the
pelvis and the jitter get worse. An independent verifier re-derived every per-run number from the fits' SMPL-X outputs
with its own code (exact match), confirmed from the logs that the term ran with the window scale and point-to-surface
correspondences in every WT fit and not at all in the control, and found no bug that could flip the decision
(`worldtracing/verify_notes/pose_decision/`).

#### 4.4.1 Why it fails: a free scale lets WT pull the bodies toward the camera
- The extra pelvis error is almost all along phone 06's ray, toward the camera (A first run: lead 472 of 473 mm, follow
  275 of 276 mm; sideways 13-40 mm in every run, as in the control). Not a wrong camera (WT's and MAMMA's camera centres
  match), not the partner's points (95-99 % of each dancer's points lie nearer that dancer's reference body), not the
  clamp (final scales 1.65-2.09, inside [0.25, 4]).
- Each dancer has their own WT run with its own metric error: the best window scale on the true bodies is 2.25 / 1.80
  (A lead / follow) and 1.80 / 1.94 (B). The fitted scales end below those by the same fraction as each body's distance
  from the camera (A run 1: lead 0.864x scale with 0.878x distance; follow 0.921x / 0.924x): body and scale shrink together.
- With the scale free and the robust distance thresholds fixed in metres, moving the true bodies toward the camera (scale
  refitted each time) lowers the term: A lead 0.547 at the true distance -> 0.443 at 20 % closer, A follow 0.477 -> 0.362,
  B follow 0.795 -> 0.668. Shrinking everything shrinks WT's 5-15 cm depth errors; only the reprojection term holds the
  bodies back, and they settle 4-12 % too close. The fits drive the term to 0.15-0.25 against 0.48-0.55 at the true
  bodies: they fit WT's distortion. PA22, which ignores position and scale, is 8-16 mm worse in every `wt1` run on A.
- The addendum's remark "the scale converges to 2.08-2.13" came from a stand-in (the couple run masked per dancer); the
  fits used the per-dancer runs, whose scales are those above. The remark is not part of the rule.
- `wt1raw` (WT's metric scale) is a near no-op: the points sit 1.5-1.9 m off, the term saturates at 0.999-1.0 and has no
  gradient. `wtonly` (no SAM 3D Body prior) is worse than either.

#### 4.4.2 Optimiser stall (makes wt1 look better, not worse)
The WT fits stop early: the main stage ends after 42-141 iterations against 278-350 for the control, and in 4 of 6 `wt1`
runs a later stage stops at the minimum (about 10 iterations) with every term unchanged. The term refits its scale and
correspondences on every iteration, so the loss keeps moving by about 0.001 while the body has stopped, and the stage's
no-improvement patience (tolerance 1e-5, 10 iterations) ends it. Longer WT fits ended worse on pelvis on both windows
(A: 159 iterations -> 187 mm, 223 -> 327, 249 -> 374; B: 115 -> 129, 210 -> 262, 236 -> 297), and the stall explains why
`wt1` varies run to run while the control is bit-identical. Excluding the shortest run (`wt1_r3_w44`, 143 s) leaves rule
(b) on B failing (pelvis +46.5 mm, accel 1.24x). The stall can only have flattered `wt1`.

#### 4.4.3 Side finding: the control no longer reproduces the current best (not caused by WT)
`c3db` uses the same configuration as the historical `3db_w05` runs (October 2026) but places the bodies too close to the
camera: pelvis 71.2 against 48.8 mm (A) and 232.7 against 88.8 mm (B, follow 362 against 133 mm). Root cause: the merge of
upstream MAMMA dev/v1.1.0 into mamma-turing (`840acfb`, 2026-11-24) wrapped the fit's triangulation pass in
`if not mono.enabled():` (`optimization/utils/optimization.py`, "skipped in single-camera mono mode"). With one camera the
triangulated points are unused anyway, but the same pass builds the ma_2d **floor-contact and partner-contact maps**, so
every one-camera fit since then has lost the pull of contact feet onto the floor (only the below-floor penalty is left) and,
on the pod, the SDF stage's contact weights. Evidence: the historical logs triangulate and the new ones do not; at the
first iteration of the second stage `floor_loss` is 1.21 / 1.59 (historical) against 0.16 / 0.08 (window A). Local
fits on the 2080 Ti with identical inputs (PA22 / pelvis / accel):

| code | window A | window B |
|---|---|---|
| today (`ed0bb30`) | 32.5 / 71.0 / 4.54 | 70.3 / 241.2 / 6.23 |
| today + triangulate in mono mode again (one line) | 34.0 / 49.0 / 5.00 | 67.7 / 91.0 / 6.35 |
| before the merge (`58ff98a`) | bit-identical to the line above | bit-identical to the line above |

Inputs, environment, GPU and scoring were ruled out (the historical candidates re-score to their stored numbers). The WT
commit `ed0bb30` only adds code and is not involved. The stored leaderboard candidates (fitted in October) stay valid;
any one-camera MAMMA fit run since 2026-11-24 is affected. **It does not change the WT decision:** both arms ran on the
same code, and on the fixed code `wt1` (one local run per window) still fails PA22 and pelvis on both windows (A 39.9 /
220 / 5.59 against 34.0 / 49 / 5.00; B 71.6 / 266 / 7.11 against 67.7 / 91 / 6.35). The fix is not applied: it changes
every one-camera fit, so it is the owner's call; the tested patch and logs are in `worldtracing/verify_notes/control_regression/`.

## 5. Decision

| use | pre-registered rule | result | primary |
|---|---|---|---|
| 4D Gaussian splat (2.3) | beat LHM++ 1-phone (posed by the one-phone fit) on LPIPS cc and PSNR cc, pass Jev | loses on both, fails Jev (27/36 flagged) | **LHM++ 1-phone** (unchanged) |
| novel views for multi-view MAMMA (2.4) | screen passes on every held-out phone | fails on every phone | ring render and multi-view fit not run |
| MAMMA_MONO pose (2.2 + addendum) | `wt1` passes (a) and (b) on both windows | fails all four | **fit B + SAM 3D Body prior w 0.5** (unchanged) |

World Tracing is primary for nothing, and nothing in the pipeline routes through it. The benchmark tools stay in the tree
for a later model: `mono4d/cand_worldtracing.py` (inputs, pod jobs), `wt_geometry.py`, `wt_4dgs.py` + `splat_render.py`,
`wt_views2d.py`, `wt_mamma.py` (prior, configs, replicate job, import, decision) and the mamma-turing term
`wt_points_loss` (off unless `MAMMA_WT_POINTS` is set; existing fits are unchanged with it unset). The decisive problem
is WT's depth: about 2x too shallow with a per-run scale (1.8-2.2), relief stretched 1.5-1.7x, tilted, and seed noise
nearly as large as the one-phone fit's whole error. A fixed (not free) scale would avoid the pull toward the camera of
4.4.1, but it would be a new, post-result recipe and the geometry of 4.1 gives it little room.

## 6. Data handling

- **World Tracing:** weights downloaded on the pods only (the owner accepted the gated repository's terms on Hugging Face;
  the token went to the pods as a runner secret, never into a file or log). Code and weights are CC BY-NC-ND 4.0; the
  repository calls the unmodified package; WT outputs (point maps, splats, renders) stay under `dancecap/work/`, outside git.
- **Footage sent off the PC:** phone 06's crops of the two windows (RGBA, 504 x 504) to Runpod pods, deleted with the pods.
- **TypeSafe (Jev, jev-1.13.0):** 180 requests with renders of the dancers at held-out views (WT splats and the LHM++ bar),
  558,039 input tokens, $0.023.
- **Git:** code, tests, pod job files and this record only; the job files name the key file (`~/.secrets/...`), never a
  key. The mamma-turing term is committed locally there and never pushed (licence).
