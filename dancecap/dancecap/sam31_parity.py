"""SAM 3.1 vs SAM 2.1 parity on all eight phones: both backends with the PRODUCTION re-anchoring logic, the whole take.

Question (owner, 2026-11-26): does SAM 3.1 (dancers_sam31) hold up against SAM 2.1 (dancers_sam, production) well enough to be
the default? E5 (phone 06, two embrace windows, forward only, no re-anchoring) was a tie; this runs the production path on
every phone of larissa_kadu_38 (01-07, 09) over the full take.

Arms (same labels, same re-anchor candidates, same steps 4-5):
    prod   production masks as shipped: work/<take>/dancers/<cam>/masks (re-anchored SAM 2.1, dancers_pod 2026-10-06)
    sam21  SAM 2.1-L re-run now through dancers_sam.propagate + dancers.make_check (the production re-anchor test), then
           dancers.run_camera(reuse_sam=True): identity repair, overlap resolution, stray blobs - the production steps 4-5
    sam31  the same with the SAM 3.1 backend (dancers_sam31.propagate)
Both re-runs on ONE pod on the hm-farm volume (venv + checkpoints + frames cached there: sam_pod / remote/sam_env), the two
backends as two processes sharing the GPU (s/frame is measured under that sharing, for both: not a like-for-like speed
comparison; the sheet reports the solo tail - phones one backend ran after the other had finished - separately).

Reference: each dancer's VISIBLE silhouette from the eight-phone fit (work/<take>/smplx), z-buffered over both bodies -
e5_masks.render_reference generalised to every phone (its camera / clock loading per phone here; e5_masks is only imported).
Every mask is compared on e5_masks.SCORE_WH (an affine resample of each phone: IoU is unchanged by it).

Metrics per phone and pooled (e5_masks.frame_metrics / summarize): median IoU on visible frames, swaps, drops (events), fail
frames, mean recovery; plus re-anchors needed (anchors after the label frame), SAM s/frame, and agreement with prod (median
per-frame IoU of the arm's mask with the production mask, frames where either is non-empty).

    python -m dancecap.sam31_parity plan                   # re-anchor candidates per phone (local, CPU) -> plan.json
    python -m dancecap.sam31_parity stage                  # frames tar -> hm-farm (a CPU pod on the volume)
    python -m dancecap.sam31_parity run-pod [--dry-run]    # one GPU pod: both backends -> runs/<backend>/cache/*.npz
    python -m dancecap.sam31_parity post                   # steps 4-5 locally per backend -> runs/<backend>/work/dancers/<cam>/masks
    python -m dancecap.sam31_parity ref                    # reference silhouettes per phone -> ref/<cam>.npz
    python -m dancecap.sam31_parity score                  # -> score.json
    python -m dancecap.sam31_parity sheet                  # -> sheet.md
    python -m dancecap.sam31_parity pod-run --backend sam31 --plan ... --out ...   # ON THE POD (the SAM venv)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
import tarfile
import time
from pathlib import Path

import numpy as np

from .take import PACKAGE_ROOT

TAKE = "larissa_kadu_38"
CAMS = ("01", "02", "03", "04", "05", "06", "07", "09")
BACKENDS = ("sam21", "sam31")
ARMS = ("prod", "sam21", "sam31")
ARM_LABEL = {"prod": "prod (shipped SAM 2.1 masks)", "sam21": "SAM 2.1-L re-run", "sam31": "SAM 3.1 multiplex"}
ROLES = ("lead", "follow")
PIDS = {"lead": 1, "follow": 2}
POD_GPUS = ["NVIDIA GeForce RTX 4090", "NVIDIA L40S", "NVIDIA RTX 6000 Ada Generation", "NVIDIA L40"]
POD_MAX_COST = 2.5
POD_MAX_MINUTES = 90.0
IOU_TOL = 0.01            # parity: pooled median IoU (visible) within this of the SAM 2.1 re-run
POD_WORK = "/root/hm/dancecap/work"
RUNPOD_KEY_FILE = Path(os.environ.get("DANCECAP_RUNPOD_KEY_FILE", Path.home() / ".secrets" / "api-keys" / "runpod-key.txt"))


def work(take: str = TAKE) -> Path:
    return PACKAGE_ROOT / "work" / take


def pdir(take: str = TAKE) -> Path:
    return work(take) / "sam31_parity"


def log(msg: str) -> None:
    print(f"[parity {time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ------------------------------------------------------------------------------------------------ plan (local)


def dets_to_json(d: dict[int, dict] | None) -> dict | None:
    if d is None:
        return None
    return {str(int(k)): {r: [float(x) for x in np.asarray(v[r], float)] for r in ROLES} for k, v in d.items()}


def dets_from_json(d: dict | None) -> dict[int, dict] | None:
    if d is None:
        return None
    return {int(k): {r: np.asarray(v[r], float) for r in ROLES} for k, v in d.items()}


def cam_plan(take: str, cam: str, cfg=None) -> dict:
    """What dancers.run_camera hands dancers_sam.propagate for this phone: label frame + boxes, the clean-frame re-anchor
    candidates (frame_role_boxes) and - with cfg.reanchor_lost - the lost-role ones."""
    from .dancers import Cam, DancersConfig, frame_role_boxes, labels_for_cam, load_labels, sam_cache_key
    cfg = cfg or DancersConfig()
    w = work(take)
    label = load_labels(w)[cam]
    c = Cam.load(w, cam)
    tracks, ev, _ = labels_for_cam(c, cfg)
    swapped = bool(label.get("auto_swapped_by_override"))
    role_dets = frame_role_boxes(c, tracks, ev, cfg, swapped)
    a = int(label["frame"])
    role_dets[a] = {"lead": np.array(label["lead_box"]), "follow": np.array(label["follow_box"])}
    lost = ({i: d for i, d in frame_role_boxes(c, tracks, ev, cfg, swapped, max_iou=cfg.evidence_iou, edge_ok=True).items()
             if i not in role_dets} if cfg.reanchor_lost else None)
    return {"cam": cam, "frames": len(c.files), "wh": list(c.wh), "files": [r["file"] for r in c.meta["frames"]],
            "anchor": a, "lead_box": [float(x) for x in label["lead_box"]], "follow_box": [float(x) for x in label["follow_box"]],
            "key": [float(x) for x in sam_cache_key(label, cfg.reanchor_lost)],
            "role_dets": dets_to_json(role_dets), "lost_dets": dets_to_json(lost),
            "cfg": {"drift_iou": cfg.drift_iou, "lost_iou": cfg.lost_iou, "reanchor_gap": cfg.reanchor_gap,
                    "reanchor_lost": cfg.reanchor_lost}}


def cmd_plan(args) -> dict:
    from concurrent.futures import ProcessPoolExecutor
    cams = args.cams.split(",") if args.cams else list(CAMS)
    t0 = time.time()
    with ProcessPoolExecutor(min(8, len(cams))) as ex:
        plans = dict(zip(cams, ex.map(cam_plan, [args.take] * len(cams), cams)))
    plan = {"schema": "dancecap.sam31_parity.plan/1", "take": args.take, "cams": plans}
    p = pdir(args.take) / "plan.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(plan))
    for c, cp in plans.items():
        log(f"{c}: {cp['frames']} frames {cp['wh']}, label frame {cp['anchor']}, {len(cp['role_dets'])} clean re-anchor candidates")
    log(f"plan in {time.time() - t0:.0f} s -> {p}")
    return plan


# ------------------------------------------------------------------------------------------------ data on the volume


def frames_tar(take: str, cams: list[str], dst: Path) -> dict:
    """work/<take>/frames/<cam>/ (jpgs + frames.json) -> one uncompressed tar (paths relative to work/), sha256."""
    if not dst.exists():
        tmp = dst.with_suffix(".tmp")
        with tarfile.open(tmp, "w") as tar:
            for c in cams:
                tar.add(work(take) / "frames" / c, arcname=f"{take}/frames/{c}")
        os.replace(tmp, dst)
    h = hashlib.sha256()
    with open(dst, "rb") as fh:
        for blk in iter(lambda: fh.read(1 << 22), b""):
            h.update(blk)
    return {"path": str(dst), "bytes": dst.stat().st_size, "sha256": h.hexdigest()}


def volume_rel(take: str, sha: str) -> str:
    return f"src/{take}/frames-{sha[:12]}.tar"


def _runpod_key() -> None:
    if not os.environ.get("RUNPOD_API_KEY") and RUNPOD_KEY_FILE.exists():
        os.environ["RUNPOD_API_KEY"] = RUNPOD_KEY_FILE.read_text().strip()   # this process only; never printed


def cmd_stage(args) -> dict:
    """Push the frames tar to hm-farm through a CPU pod on the volume (striped, resumable, skipped when the sha256 matches)."""
    from . import remote, sam_pod
    from .farm import volume as fv
    plan = json.loads((pdir(args.take) / "plan.json").read_text())
    ft = frames_tar(args.take, list(plan["cams"]), pdir(args.take) / "frames.tar")
    (pdir(args.take) / "frames_tar.json").write_text(json.dumps(ft, indent=1))
    rel = volume_rel(args.take, ft["sha256"])
    log(f"frames tar {ft['bytes'] / 1e9:.2f} GB sha {ft['sha256'][:12]} -> volume {rel}")
    if args.dry_run:
        return ft
    _runpod_key()
    vol = sam_pod.volume_spec()
    res = {"rel": rel}
    with remote.pod_session("parity_stage", max_minutes=args.max_minutes, cpu={"vcpu": 4}, max_cost=0.5, volume=vol,
                            disk_gb=20) as pod:
        if not getattr(pod, "volume", None):
            raise SystemExit("the staging pod did not get the volume")
        res["pod"] = {"id": pod.id, "gpu": pod.gpu, "cost_per_hr": pod.cost_per_hr}
        link = fv.Link(pod, root=sam_pod.vroot(pod))
        last = [0.0]

        def prog(r, done, size):
            if time.time() - last[0] > 30:
                last[0] = time.time()
                log(f"  {done / 1e6:.0f} / {size / 1e6:.0f} MB")
        res["push"] = link.push_file(Path(ft["path"]), rel, progress=prog, streams=8)
    log(f"staged: {res}")
    (pdir(args.take) / "stage.json").write_text(json.dumps(res, indent=1))
    return res


# ------------------------------------------------------------------------------------------------ pod side


def pod_run(plan: dict, backend: str, out: Path, take_work: Path, cams: list[str] | None = None, smoke: bool = False,
            log_fn=log) -> dict:
    """ON THE POD: one backend over the phones -> out/<cam>_sam.npz (dancers.save_sam_cache, run_camera's cache key) +
    out/run.json. smoke: phone 06, 90 frames, two forced re-anchors (fwd 60, bwd 10) - the re-anchor path end to end."""
    import torch

    from .dancers import DancersConfig, make_check, save_sam_cache
    from .dancers_sam import build_predictor, work_size
    t0 = time.time()
    pred = build_predictor(backend=backend)
    rep = {"backend": backend, "gpu": torch.cuda.get_device_name(0), "torch": torch.__version__,
           "build_s": round(time.time() - t0, 1), "overrides": getattr(pred, "dancecap_overrides", None), "cams": {}}
    if backend == "sam31":
        rep["offload_state"] = pred.offload_state
    out.mkdir(parents=True, exist_ok=True)
    order = sorted(cams or plan["cams"], key=lambda c: -plan["cams"][c]["frames"])
    if smoke:
        order = ["06"]
    for c in order:
        cp = plan["cams"][c]
        cfg = DancersConfig(drift_iou=cp["cfg"]["drift_iou"], lost_iou=cp["cfg"]["lost_iou"],
                            reanchor_gap=cp["cfg"]["reanchor_gap"], reanchor_lost=cp["cfg"]["reanchor_lost"])
        files = [take_work / "frames" / c / f for f in cp["files"]]
        wh = tuple(cp["wh"])
        ww = work_size(*wh)
        anchor = cp["anchor"]
        boxes = {1: np.array(cp["lead_box"]), 2: np.array(cp["follow_box"])}
        if smoke:
            files = files[:90]
            anchor = min(anchor, 30)
            s = ww[0] / wh[0]

            def check(fi, probs):
                if fi not in (60, 10):
                    return None
                from .dancers import mask_box
                bb = {k + 1: mask_box(probs[k] > 127) for k in range(2)}
                return {k: b / s for k, b in bb.items() if b is not None} or None
            check.stats, check.lost_frames = {}, []
        else:
            check = make_check(wh, ww, dets_from_json(cp["role_dets"]), cfg, dets_from_json(cp["lost_dets"]))
        t1 = time.time()
        res = pred_propagate(pred, files, wh, anchor, boxes, check, cfg.reanchor_gap, log_fn)
        res["check_stats"] = {k: v for k, v in dict(check.stats).items()}
        res["lost_frames"] = list(check.lost_frames)
        r = {"frames": len(files), "seconds": round(res["seconds"], 1), "s_per_frame": round(res["seconds"] / len(files), 4),
             "frame_evals": res["frame_evals"], "anchors": sorted(int(k) for k in res["anchors"]),
             "reanchors": len(res["anchors"]) - 1, "lost_reprompts": len(res["lost_frames"]),
             "done_all": bool(res["done"].all()), "work_wh": list(res["work_wh"]),
             "nonempty_frac": [round(float((res["probs"][:, k] > 127).reshape(len(files), -1).any(1).mean()), 4) for k in (0, 1)],
             "peak_gpu_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2)}
        if smoke:
            r["smoke_ok"] = bool(r["done_all"] and {10, 60} <= set(r["anchors"]) and min(r["nonempty_frac"]) > 0.5)
        else:
            t2 = time.time()
            save_sam_cache(out / f"{c}_sam.npz", np.array(cp["key"], float), res)
            r["save_s"] = round(time.time() - t2, 1)
        r["wall_s"] = round(time.time() - t1, 1)
        rep["cams"][c] = r
        log_fn(f"{backend} {c}: {json.dumps(r)}")
        (out / "run.json").write_text(json.dumps(rep, indent=1))
        del res
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    rep["seconds"] = round(time.time() - t0, 1)
    if smoke:
        rep["ok"] = all(v.get("smoke_ok") for v in rep["cams"].values())
    (out / "run.json").write_text(json.dumps(rep, indent=1))
    return rep


def pred_propagate(pred, files, wh, anchor, boxes, check, min_gap, log_fn):
    from .dancers_sam import propagate
    return propagate(pred, files, wh, anchor, boxes, check=check, min_gap=min_gap, log=log_fn)


def cmd_pod_run(args) -> None:
    plan = json.loads(Path(args.plan).read_text())
    rep = pod_run(plan, args.backend, Path(args.out), Path(args.work) / plan["take"],
                  args.cams.split(",") if args.cams else None, smoke=args.smoke)
    if args.smoke and not rep.get("ok"):
        sys.exit(3)


# ------------------------------------------------------------------------------------------------ run-pod (local driver)


POD_SCRIPT = r"""set -uo pipefail
cd /root/hm/dancecap
source {prefix}/env.sh
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4
mkdir -p /root/par/out
SMOKE_OK=""
for off in 1 0; do
  if DANCECAP_SAM31_OFFLOAD=$off $SAM_PY -m dancecap.sam31_parity pod-run --backend sam31 --smoke --plan /root/par/plan.json \
       --work {pod_work} --out /root/par/smoke_off$off > /root/par/smoke_off$off.log 2>&1; then SMOKE_OK=$off; break; fi
  tail -30 /root/par/smoke_off$off.log
done
[ -n "$SMOKE_OK" ] || {{ echo "SMOKE FAILED"; echo fail > /root/par/status; exit 3; }}
echo "smoke ok with DANCECAP_SAM31_OFFLOAD=$SMOKE_OK"
DANCECAP_SAM31_OFFLOAD=$SMOKE_OK $SAM_PY -m dancecap.sam31_parity pod-run --backend sam31 --plan /root/par/plan.json --work {pod_work} \
    --out /root/par/out/sam31 > /root/par/sam31.log 2>&1 &
P31=$!
$SAM_PY -m dancecap.sam31_parity pod-run --backend sam21 --plan /root/par/plan.json --work {pod_work} \
    --out /root/par/out/sam21 > /root/par/sam21.log 2>&1 &
P21=$!
wait $P31; R31=$?
wait $P21; R21=$?
cp /root/par/*.log /root/par/smoke_off*/run.json /root/par/out/ 2>/dev/null
echo "rc sam31 $R31 sam21 $R21" > /root/par/out/rc.txt
cd /root/par && tar cf out.tar out && echo done > /root/par/status
"""


def cmd_run_pod(args) -> dict:
    from . import remote, sam_pod
    from .farm import volume as fv
    take = args.take
    d = pdir(take)
    plan = json.loads((d / "plan.json").read_text())
    ft = json.loads((d / "frames_tar.json").read_text()) if (d / "frames_tar.json").exists() else \
        frames_tar(take, list(plan["cams"]), d / "frames.tar")
    rel = volume_rel(take, ft["sha256"])
    pd = d / "pod"
    pd.mkdir(parents=True, exist_ok=True)
    meta = {"gpus": POD_GPUS, "max_cost": args.max_cost, "max_minutes": args.max_minutes, "frames_rel": rel,
            "env_key": sam_pod.env_key(), "volume": sam_pod.volume_spec()}
    (pd / "plan.json").write_text(json.dumps(meta, indent=1))
    log(f"pod plan: {meta}")
    if args.dry_run:
        return meta
    _runpod_key()
    plog = pd / "pod.log"
    res: dict = {}
    got = pd / "out.tar"
    got.unlink(missing_ok=True)
    t_start = time.time()
    with remote.pod_session("sam31_parity", max_minutes=args.max_minutes, gpus=POD_GPUS, max_cost=args.max_cost,
                            volume=sam_pod.volume_spec(), min_ram_gb=30) as pod:
        res["pod"] = {"id": pod.id, "gpu": pod.gpu, "cost_per_hr": pod.cost_per_hr, "volume": getattr(pod, "volume", None),
                      "choice": getattr(pod, "choice", None)}
        (pd / "result.json").write_text(json.dumps(res, indent=1, default=str))
        t0 = time.time()
        env = sam_pod.setup(pod, log=plog)
        res["setup_min"] = round((time.time() - t0) / 60, 1)
        res["env_key"] = env.get("SAM_ENV_KEY")
        sam_pod.put_code(pod, [take], log=plog)
        pod.run("mkdir -p /root/par", log=plog)
        pod.put(d / "plan.json", "/root/par/plan.json")
        t0 = time.time()
        vr = sam_pod.vroot(pod)
        if vr and fv.Link(pod, root=vr).exists(rel):
            pod.run(f"mkdir -p {POD_WORK} && tar xf {vr}/{rel} -C {POD_WORK}", log=plog, timeout=20 * 60)
            res["frames_from"] = "volume"
        else:
            log("frames not on the volume (or no volume): uploading the tar straight to the pod")
            pod.put(Path(ft["path"]), "/root/frames.tar", timeout=3 * 3600)
            pod.run(f"mkdir -p {POD_WORK} && tar xf /root/frames.tar -C {POD_WORK} && rm /root/frames.tar", log=plog)
            res["frames_from"] = "upload"
        res["frames_min"] = round((time.time() - t0) / 60, 1)
        script = POD_SCRIPT.format(prefix=sam_pod.PREFIX, pod_work=POD_WORK)
        pod.feed("cat > /root/par/run.sh", script.encode())
        # setsid -f: the job leaves the ssh session (a plain `nohup ... &` kept the session open until the job ended)
        pod.run("cd /root/par && setsid -f bash run.sh > run.log 2>&1 < /dev/null; echo started", log=plog, timeout=120)
        t0 = time.time()
        deadline = t_start + (args.max_minutes - 4) * 60
        while time.time() < deadline:
            time.sleep(45)
            try:
                st = pod.output("cat /root/par/status 2>/dev/null; tail -n 2 /root/par/sam31.log /root/par/sam21.log "
                                "/root/par/run.log 2>/dev/null", timeout=60)
            except Exception as e:  # noqa: BLE001 - a dropped ssh: try again
                log(f"poll: {e}")
                continue
            log(st.strip().replace("\n", " | ")[-600:])
            if st.startswith("done") or st.startswith("fail"):
                break
        res["run_min"] = round((time.time() - t0) / 60, 1)
        try:
            pod.get("/root/par/out.tar", got, timeout=30 * 60)
        except Exception as e:  # noqa: BLE001 - the session deletes the pod either way
            res["download_error"] = str(e)[:300]
            try:
                pod.run("cd /root/par && tar cf partial.tar run.log smoke_off*.log sam31.log sam21.log out/*/run.json "
                        "2>/dev/null; true", check=False, log=plog)
                pod.get("/root/par/partial.tar", pd / "partial.tar", timeout=600)
            except Exception:  # noqa: BLE001
                pass
    res["wall_min"] = round((time.time() - t_start) / 60, 1)
    if got.exists():
        res["imported"] = import_out(got, take)
    (pd / "result.json").write_text(json.dumps(res, indent=1, default=str))
    log(f"result: {json.dumps({k: v for k, v in res.items() if k != 'pod'}, default=str)}")
    return res


def run_dir(backend: str, take: str = TAKE) -> Path:
    return pdir(take) / "runs" / backend


def import_out(src: Path, take: str = TAKE) -> dict:
    """out.tar -> runs/<backend>/cache/<cam>_sam.npz + run.json (+ the pod logs into pod/)."""
    tmp = pdir(take) / "pod" / "_out"
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True)
    with tarfile.open(src) as tar:
        tar.extractall(tmp, filter="data")
    got = {}
    for b in BACKENDS:
        s = tmp / "out" / b
        if not s.exists():
            continue
        dst = run_dir(b, take) / "cache"
        dst.mkdir(parents=True, exist_ok=True)
        for f in s.glob("*_sam.npz"):
            shutil.move(str(f), dst / f.name)
        if (s / "run.json").exists():
            shutil.copyfile(s / "run.json", run_dir(b, take) / "run.json")
        got[b] = sorted(p.name for p in dst.glob("*_sam.npz"))
    for f in (tmp / "out").glob("*.*"):
        shutil.copyfile(f, pdir(take) / "pod" / f.name)
    shutil.rmtree(tmp)
    return got


# ------------------------------------------------------------------------------------------------ post (steps 4-5, local)


def link_work(backend: str, take: str = TAKE) -> Path:
    """runs/<backend>/work/<take>: frames + people linked to the real ones, labels copied, the pod's SAM caches in place."""
    w = run_dir(backend, take) / "work" / take
    (w / "dancers" / "cache").mkdir(parents=True, exist_ok=True)
    for sub in ("frames", "people"):
        p = w / sub
        if not p.exists():
            try:   # post runs several phones of one backend in parallel: another worker may win the race
                p.symlink_to(work(take) / sub, target_is_directory=True)
            except FileExistsError:
                pass
    for f in ("labels.json", "labels_override.json"):
        if (work(take) / "dancers" / f).exists():
            shutil.copyfile(work(take) / "dancers" / f, w / "dancers" / f)
    for f in (run_dir(backend, take) / "cache").glob("*_sam.npz"):
        dst = w / "dancers" / "cache" / f.name
        if not dst.exists():
            try:
                os.link(f, dst)
            except FileExistsError:
                pass
    return w


def post_one(backend: str, cam: str, take: str = TAKE) -> dict:
    os.environ["DANCECAP_SAM_BACKEND"] = backend
    from .dancers import Cam, DancersConfig, load_labels, run_camera
    w = link_work(backend, take)
    t0 = time.time()
    r = run_camera(Cam.load(w, cam), load_labels(w)[cam], None, DancersConfig(), reuse_sam=True,
                   log=lambda m: print(f"[{backend} {cam}] {m}", flush=True))
    r["report"]["post_s"] = round(time.time() - t0, 1)
    return r["report"]


def cmd_post(args) -> dict:
    from concurrent.futures import ProcessPoolExecutor
    plan = json.loads((pdir(args.take) / "plan.json").read_text())
    cams = args.cams.split(",") if args.cams else list(plan["cams"])
    jobs = [(b, c) for b in BACKENDS for c in cams if (run_dir(b, args.take) / "cache" / f"{c}_sam.npz").exists()]
    big = [j for j in jobs if plan["cams"][j[1]]["frames"] * np.prod(plan["cams"][j[1]]["wh"]) > 1.5e9]
    small = [j for j in jobs if j not in big]
    out: dict = {b: {} for b in BACKENDS}
    for group, workers in ((small, args.workers), (big, 1)):   # a 1080p phone holds ~15-30 GB while it runs
        if not group:
            continue
        with ProcessPoolExecutor(workers) as ex:
            for (b, c), rep in zip(group, ex.map(post_one, [g[0] for g in group], [g[1] for g in group],
                                                 [args.take] * len(group))):
                out[b][c] = rep
                log(f"{b} {c}: anchors {rep['anchors']}, swaps repaired {rep['swaps_repaired']}, identity flags "
                    f"{rep['identity_flags']}, post {rep['post_s']} s")
    for b in BACKENDS:
        p = run_dir(b, args.take) / "post_report.json"
        old = json.loads(p.read_text()) if p.exists() else {}
        old.update(out[b])
        if old:
            p.write_text(json.dumps(old, indent=1, default=float))
    return out


# ------------------------------------------------------------------------------------------------ reference (local)


def ref_path(cam: str, fit: str = "smplx", take: str = TAKE) -> Path:
    return pdir(take) / "ref" / fit / f"{cam}.npz"


def load_cams(take: str, cam: str) -> dict:
    """cameras/<cam>.npz in the fit's world frame (as e5_masks.cmd_ref does for phone 06)."""
    from .mamma_dyn import world_cameras
    z = np.load(work(take) / "cameras" / f"{cam}.npz")
    sim3_p = work(take) / "cameras" / "world_from_sfm.json"
    Rw, tw = world_cameras(z["R"], z["tvec"], json.loads(sim3_p.read_text()) if sim3_p.exists() else None)
    return {"K": z["K"], "R": Rw, "t": tw, "k1": z["dist"] if "dist" in z.files else np.zeros(len(Rw)),
            "ok": z["ok"] if "ok" in z.files else np.ones(len(Rw), bool)}


def cam_times(take: str, cam: str) -> tuple[np.ndarray, np.ndarray, int, int]:
    from .mono4d.candidates import frame_to_ref
    meta = json.loads((work(take) / "frames" / cam / "frames.json").read_text())
    t = np.array([float(f["t"]) for f in meta["frames"]])
    return t, frame_to_ref(take, cam, t), int(meta["width"]), int(meta["height"])


def cmd_ref(args) -> dict:
    import torch

    from .e5_masks import SCORE_WH, load_fit_bodies, render_reference, smplx_faces
    take = args.take
    cams = args.cams.split(",") if args.cams else list(CAMS)
    fit_dir = work(take) / args.fit
    device = "cuda" if torch.cuda.is_available() else "cpu"
    bodies = load_fit_bodies(fit_dir)
    faces = smplx_faces(fit_dir)
    rep = {}
    for cam in cams:
        p = ref_path(cam, args.fit, take)
        if p.exists() and not args.force:
            rep[cam] = "exists"
            continue
        t0 = time.time()
        _, t_ref, W, H = cam_times(take, cam)
        cams_d = load_cams(take, cam)
        if len(cams_d["R"]) != len(t_ref):
            raise ValueError(f"cameras/{cam}.npz has {len(cams_d['R'])} frames, frames.json {len(t_ref)}")
        frames = list(range(len(t_ref)))
        vis, full, ok = render_reference(bodies, faces, cams_d, frames, t_ref, H, W, device)
        p.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(p, frames=np.array(frames), t_ref=t_ref, ok=np.array(ok), vis=np.packbits(vis, axis=-1),
                            full=np.packbits(full, axis=-1), wh=np.array(SCORE_WH), native_wh=np.array([W, H]), fit=args.fit)
        rep[cam] = {"frames": len(frames), "ok": int(sum(ok)), "seconds": round(time.time() - t0, 1)}
        log(f"ref {cam}: {len(frames)} frames ({sum(ok)} ok) in {time.time() - t0:.0f} s ({W}x{H})")
    return rep


def load_ref(cam: str, fit: str = "smplx", take: str = TAKE) -> dict:
    z = np.load(ref_path(cam, fit, take))
    W = int(z["wh"][0])
    return {"frames": z["frames"].tolist(), "t_ref": z["t_ref"], "ok": z["ok"],
            "vis": np.unpackbits(z["vis"], axis=-1, count=W).astype(bool),
            "full": np.unpackbits(z["full"], axis=-1, count=W).astype(bool)}


# ------------------------------------------------------------------------------------------------ score


def mask_dir(arm: str, cam: str, take: str = TAKE) -> Path:
    if arm == "prod":
        return work(take) / "dancers" / cam / "masks"
    return run_dir(arm, take) / "work" / take / "dancers" / cam / "masks"


def load_masks(arm: str, cam: str, n: int, take: str = TAKE) -> np.ndarray | None:
    """(F, 2, h, w) bool on the score grid, frames 0..n-1; None when the arm has no masks for this phone."""
    from concurrent.futures import ThreadPoolExecutor

    from .e5_masks import SCORE_WH, read_mask, to_grid
    d = mask_dir(arm, cam, take)
    if not d.exists() or not (d / f"mask_{n - 1:04d}_02.png").exists():
        return None
    out = np.zeros((n, 2, SCORE_WH[1], SCORE_WH[0]), bool)

    def one(i):
        for k, role in enumerate(ROLES):
            m = read_mask(d / f"mask_{i:04d}_{PIDS[role]:02d}.png")
            if m is not None:
                out[i, k] = to_grid(m)
    with ThreadPoolExecutor(16) as ex:
        list(ex.map(one, range(n)))
    return out


def agreement(a: np.ndarray, b: np.ndarray) -> dict:
    """Per role: median / p10 per-frame IoU of two mask series over frames where either is non-empty."""
    from .e5_masks import iou
    out = {}
    for k, role in enumerate(ROLES):
        v = [iou(a[i, k], b[i, k]) for i in range(len(a)) if a[i, k].any() or b[i, k].any()]
        out[role] = {"median": round(float(np.median(v)), 4) if v else None,
                     "p10": round(float(np.percentile(v, 10)), 4) if v else None, "frames": len(v)}
    return out


def pool(parts: list[dict], rows_all: list[list]) -> dict:
    """Pooled summary over phones: event / frame counts summed, median IoU over every visible dancer-frame."""
    ivs = [r[k]["iou"] for rows in rows_all for r in rows for k in range(2) if r[k]["visible"]]
    recs = [e["frames"] for s in parts for role in ROLES for e in s["per_role"][role]["events"] if e["recovered"]]
    s = {k: int(sum(p[k] for p in parts)) for k in ("frames", "swaps", "drops", "fail_frames", "unrecovered")}
    s.update({"swaps_plus_drops": s["swaps"] + s["drops"], "visible_dancer_frames": len(ivs),
              "median_iou_visible": float(np.median(ivs)) if ivs else None,
              "mean_recovery_frames": float(np.mean(recs)) if recs else None})
    return s


def parity_verdict(pooled: dict, iou_tol: float = IOU_TOL) -> dict:
    """SAM 3.1 holds up when, pooled over the phones, its median IoU (visible) is within iou_tol of the SAM 2.1 re-run AND of
    prod, and its swaps + drops are not more than either's."""
    t = pooled.get("sam31")
    if t is None:
        return {"pass": None, "why": ["no SAM 3.1 arm"]}
    why, ok = [], True
    for b in ("sam21", "prod"):
        s = pooled.get(b)
        if s is None:
            continue
        if t["swaps_plus_drops"] > s["swaps_plus_drops"]:
            ok = False
            why.append(f"swaps+drops {t['swaps_plus_drops']} > {b} {s['swaps_plus_drops']}")
        if t["median_iou_visible"] is None or s["median_iou_visible"] is None or \
                t["median_iou_visible"] < s["median_iou_visible"] - iou_tol:
            ok = False
            why.append(f"median IoU {t['median_iou_visible']} < {b} {s['median_iou_visible']} - {iou_tol}")
    return {"pass": ok, "why": why}


def cmd_score(args) -> dict:
    from .e5_masks import DROP_FRAC, SCORE_WH, SWAP_MIN_IOU, VIS_MIN, frame_metrics, summarize
    take = args.take
    plan = json.loads((pdir(take) / "plan.json").read_text())
    cams = args.cams.split(",") if args.cams else list(plan["cams"])
    runs = {b: json.loads((run_dir(b, take) / "run.json").read_text()) if (run_dir(b, take) / "run.json").exists() else {}
            for b in BACKENDS}
    posts = {b: json.loads((run_dir(b, take) / "post_report.json").read_text())
             if (run_dir(b, take) / "post_report.json").exists() else {} for b in BACKENDS}
    prod_rep = json.loads((work(take) / "dancers" / "report.json").read_text())["cams"]
    out = {"schema": "dancecap.sam31_parity.score/1", "take": take, "fit": args.fit,
           "params": {"score_wh": SCORE_WH, "vis_min": VIS_MIN, "drop_frac": DROP_FRAC, "swap_min_iou": SWAP_MIN_IOU,
                      "iou_tol": IOU_TOL},
           "pod": {b: {k: runs[b].get(k) for k in ("gpu", "torch", "build_s", "overrides", "offload_state", "seconds")}
                   for b in BACKENDS},
           "cams": {}, "pooled": {}}
    parts: dict = {a: [] for a in ARMS}
    rows_all: dict = {a: [] for a in ARMS}
    sam_s: dict = {b: [0.0, 0] for b in BACKENDS}
    reanch: dict = {a: 0 for a in ARMS}
    for cam in cams:
        ref = load_ref(cam, args.fit, take)
        n = len(ref["frames"])
        oc: dict = {"frames": n, "ref_ok_frames": int(ref["ok"].sum()), "arms": {}}
        masks = {a: load_masks(a, cam, n, take) for a in ARMS}
        for arm, m in masks.items():
            if m is None:
                continue
            idx = [i for i in range(n) if ref["ok"][i]]
            rows = [frame_metrics(m[i], ref["vis"][i], ref["full"][i]) for i in idx]
            s = summarize(rows)
            if arm == "prod":
                pr = prod_rep.get(cam, {})
                s["reanchors"] = max(0, len(pr.get("anchors", [])) - 1)
                s["sam_s_per_frame"] = pr.get("sam_s_per_frame")
                s["sam_note"] = "production pod run 2026-10-06 (8 phones under MPS on one GPU)"
            else:
                rr = runs[arm].get("cams", {}).get(cam, {})
                pp = posts[arm].get(cam, {})
                s["reanchors"] = rr.get("reanchors", max(0, len(pp.get("anchors", [])) - 1))
                s["anchors"] = rr.get("anchors", pp.get("anchors"))
                s["lost_reprompts"] = rr.get("lost_reprompts")
                s["sam_s_per_frame"] = rr.get("s_per_frame")
                s["peak_gpu_gb"] = rr.get("peak_gpu_gb")
                s["swaps_repaired"] = pp.get("swaps_repaired")
                s["identity_flags"] = pp.get("identity_flags")
                if rr:
                    sam_s[arm][0] += rr["seconds"]
                    sam_s[arm][1] += rr["frames"]
                if masks.get("prod") is not None:
                    s["agreement_with_prod"] = agreement(m, masks["prod"])
            reanch[arm] += s["reanchors"] or 0
            oc["arms"][arm] = s
            parts[arm].append(s)
            rows_all[arm].append(rows)
        out["cams"][cam] = oc
        log(f"{cam}: " + ", ".join(f"{a} IoU {v['median_iou_visible']:.3f} s+d {v['swaps_plus_drops']} re-anchors {v['reanchors']}"
                                    for a, v in oc["arms"].items() if v["median_iou_visible"] is not None))
    for arm in ARMS:
        if len(parts[arm]) == len(cams):
            s = pool(parts[arm], rows_all[arm])
            s["reanchors"] = reanch[arm]
            if arm in sam_s and sam_s[arm][1]:
                s["sam_s_per_frame"] = round(sam_s[arm][0] / sam_s[arm][1], 4)
            out["pooled"][arm] = s
    out["verdict_sam31"] = parity_verdict(out["pooled"])
    p = pdir(take) / "score.json"
    p.write_text(json.dumps(out, indent=1, default=float))
    for arm, s in out["pooled"].items():
        log(f"pooled {arm}: median IoU {s['median_iou_visible']:.3f}, swaps {s['swaps']}, drops {s['drops']}, re-anchors "
            f"{s['reanchors']}, s/frame {s.get('sam_s_per_frame')}")
    log(f"verdict SAM 3.1: {out['verdict_sam31']} -> {p}")
    return out


def _f(v, nd=3):
    return "-" if v is None else (f"{v:.{nd}f}" if isinstance(v, float) else str(v))


def solo_speed(pod_dir: Path, backends=("sam21", "sam31")) -> dict:
    """Per backend, the phones that ran while the OTHER backend's process was already done (the solo tail of the shared
    pod), from pod/<backend>.log lines "[parity HH:MM:SS] <backend> <cam>: {json with seconds, frames, wall_s}" ->
    {backend: {"cams": [...], "s_per_frame": pooled seconds / frames or None}}. The only like-for-like timing the run has:
    everything else ran with both backends on the one GPU."""
    import re
    spans: dict = {}
    pat = re.compile(r"^\[parity (\d\d):(\d\d):(\d\d)\] (\w+) (\w+): (\{.*\})\s*$")
    for b in backends:
        f = Path(pod_dir) / f"{b}.log"
        rows = []
        for ln in (f.read_text(errors="replace").splitlines() if f.exists() else []):
            m = pat.match(ln)
            if not m or m.group(4) != b:
                continue
            try:
                d = json.loads(m.group(6))
            except ValueError:
                continue
            end = int(m.group(1)) * 3600 + int(m.group(2)) * 60 + int(m.group(3))
            rows.append((m.group(5), end - float(d.get("wall_s") or d.get("seconds") or 0), end, d))
        spans[b] = rows
    t0 = min((r[1] for rows in spans.values() for r in rows), default=0)
    out = {}
    for b in backends:
        # clock wrap past midnight (the log has no date): times before the run's start are the next day
        fix = lambda t: t + 86400 if t < t0 - 3600 else t  # noqa: E731
        others = [r for o in backends if o != b for r in spans.get(o, [])]
        other_end = max((fix(r[2]) for r in others), default=None)
        solo = [r for r in spans.get(b, []) if other_end is not None and fix(r[1]) >= other_end]
        fr = sum(int(r[3].get("frames") or 0) for r in solo)
        out[b] = {"cams": [r[0] for r in solo],
                  "s_per_frame": round(sum(float(r[3].get("seconds") or 0) for r in solo) / fr, 4) if fr else None}
    return out


def cmd_sheet(args) -> Path:
    take = args.take
    sc = json.loads((pdir(take) / "score.json").read_text())
    res = json.loads((pdir(take) / "pod" / "result.json").read_text()) if (pdir(take) / "pod" / "result.json").exists() else {}
    L = [f"# SAM 3.1 vs SAM 2.1 parity: {take}, eight phones, full take", "",
         "Both backends with the production re-anchoring (dancers.make_check) and the production steps 4-5 (dancers.run_camera, "
         "reuse of the pod's SAM caches); prod = the shipped masks. Reference = the eight-phone fit's visible silhouettes "
         f"(`{sc['fit']}`, z-buffered over both bodies, e5_masks.render_reference) on a {sc['params']['score_wh'][0]}x"
         f"{sc['params']['score_wh'][1]} grid. Swaps / drops are events (a run of failing frames = one), as in E5.", ""]
    if res.get("pod"):
        p = res["pod"]
        runs = " + ".join(f"{b} {v['seconds'] / 60:.1f} min" for b, v in sc["pod"].items() if v.get("seconds"))
        L += [f"Pod: {p.get('gpu')} ${p.get('cost_per_hr')}/h, volume {'yes' if p.get('volume') else 'no'}; setup "
              f"{res.get('setup_min')} min (env {res.get('env_key')}), frames from {res.get('frames_from')} in {res.get('frames_min')} "
              f"min, backend processes {runs} (in parallel), pod wall {res.get('wall_min')} min. Both backends ran at the same "
              "time on the one GPU, so the s/frame columns below are NOT a like-for-like speed comparison (each backend's "
              "number depends on how much of its run overlapped the other's).", ""]
        solo = solo_speed(pdir(take) / "pod")
        parts = [f"{b} phones {', '.join(v['cams'])}: {v['s_per_frame']:.3f} s/frame" if v["s_per_frame"] else
                 f"{b}: none (it never ran alone)" for b, v in solo.items()]
        L += ["Solo tail (phones a backend ran after the other process had finished = the only unshared timing): "
              + "; ".join(parts) + ". No speed verdict is drawn "
              "from this run.", ""]
    for b, v in sc["pod"].items():
        if v.get("gpu"):
            L.append(f"- {b}: {v['gpu']}, torch {v['torch']}, overrides {v['overrides']}"
                     + (f", state offload {v['offload_state']}" if v.get("offload_state") is not None else ""))
    bk = work(take) / "dancers" / "geo_veto_backup"
    if bk.is_dir() and any(bk.iterdir()):
        L += ["", f"prod's drops are not SAM failures: on phones {', '.join(sorted(x.name for x in bk.iterdir()))} the shipped masks "
              "were edited after SAM by dancers_geoveto (frames the multi-view geometry contradicts are blanked; the pre-veto masks "
              "are in dancers/geo_veto_backup/). The two re-runs stop before that stage, so the SAM comparison is sam21 vs sam31."]
    v = sc["verdict_sam31"]
    L += ["", f"**SAM 3.1 parity verdict: {'PASS' if v['pass'] else ('FAIL' if v['pass'] is False else 'n/a')}**"
          + (" - " + "; ".join(v["why"]) if v["why"] else " (pooled median IoU within "
             f"{sc['params']['iou_tol']} of both SAM 2.1 arms, no more swaps + drops)"), "",
          "| phone | arm | median IoU (visible) | swaps | drops | fail frames | re-anchors | SAM s/frame (shared GPU) | agreement w/ prod (lead / follow) |",
          "|---|---|---|---|---|---|---|---|---|"]
    for cam, oc in sc["cams"].items():
        for arm, s in oc["arms"].items():
            ag = s.get("agreement_with_prod")
            ags = f"{_f(ag['lead']['median'])} / {_f(ag['follow']['median'])}" if ag else "-"
            L.append(f"| {cam} | {arm} | {_f(s['median_iou_visible'])} | {s['swaps']} | {s['drops']} | {s['fail_frames']} | "
                     f"{s['reanchors']} | {_f(s.get('sam_s_per_frame'))} | {ags} |")
    L += ["", "Pooled over the eight phones:", "",
          "| arm | median IoU (visible) | visible dancer-frames | swaps | drops | swaps+drops | fail frames | re-anchors | SAM s/frame (shared GPU) |",
          "|---|---|---|---|---|---|---|---|---|"]
    for arm, s in sc["pooled"].items():
        L.append(f"| {ARM_LABEL[arm]} | {_f(s['median_iou_visible'])} | {s['visible_dancer_frames']} | {s['swaps']} | {s['drops']} | "
                 f"{s['swaps_plus_drops']} | {s['fail_frames']} | {s['reanchors']} | {_f(s.get('sam_s_per_frame'))} |")
    L += ["", "prod's SAM s/frame is the production pod run (eight phones at once under MPS), not comparable with the two re-runs."]
    p = pdir(take) / "sheet.md"
    p.write_text("\n".join(L) + "\n")
    log(f"-> {p}")
    return p


# ------------------------------------------------------------------------------------------------ cli


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--take", default=TAKE)
    ap.add_argument("--cams", help="comma-separated phones (default: all eight)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("plan")
    p = sub.add_parser("stage")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--max-minutes", type=float, default=60)
    p = sub.add_parser("run-pod")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--max-cost", type=float, default=POD_MAX_COST)
    p.add_argument("--max-minutes", type=float, default=POD_MAX_MINUTES)
    p = sub.add_parser("pod-run")
    p.add_argument("--backend", required=True, choices=BACKENDS)
    p.add_argument("--plan", required=True)
    p.add_argument("--work", required=True, help="the work/ directory holding <take>/frames")
    p.add_argument("--out", required=True)
    p.add_argument("--smoke", action="store_true")
    p = sub.add_parser("post")
    p.add_argument("--workers", type=int, default=4)
    p = sub.add_parser("ref")
    p.add_argument("--fit", default="smplx")
    p.add_argument("--force", action="store_true")
    p = sub.add_parser("score")
    p.add_argument("--fit", default="smplx")
    sub.add_parser("sheet")
    a = ap.parse_args(argv)
    fn = {"plan": cmd_plan, "stage": cmd_stage, "run-pod": cmd_run_pod, "pod-run": cmd_pod_run, "post": cmd_post,
          "ref": cmd_ref, "score": cmd_score, "sheet": cmd_sheet}[a.cmd]
    fn(a)


if __name__ == "__main__":
    main()
