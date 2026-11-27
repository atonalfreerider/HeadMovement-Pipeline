"""Phone cloud jobs, the pod side and the deploy (docs/PHONE_CLOUD_JOBS.md, the shared contract is section 9).

ClassCap (the Pixel app) uploads one video to the hm-farm network volume over the Runpod S3 API, writes
hm/jobs/<job_id>/spec.json and starts ONE pod whose container command is hm/bin/cloudjob_entry.sh. That pod:

    cloudjob_entry.sh   hard stop armed first (HM_HARD_CEIL), the pinned env / code tars unpacked to local disk, then
    entry.py            `python -m dancecap.cloudjob run`: spec checked, video copied + sha256-checked, the mono route run
                        by `pipeline analyze` with every pod step run IN this pod (inpod.py), splats + publish, the class
                        copied to hm/shelf/ (publish_shelf.py), status.json every 15 s (status.py), the final status last
    deploy.py           (PC, once per release) `python -m dancecap.cloudjob deploy`: code, env / venv / weight tars and
                        CURRENT.json on the volume

Every module takes the volume root as an argument (default $HM_ROOT, else /hmvol/hm) so the tests run on a folder.
"""
from __future__ import annotations

import os
from pathlib import Path

VOLUME_ID = "8ncxy247rb"
DATA_CENTER = "EU-RO-1"
MOUNT = "/hmvol"
HM_ROOT_DEFAULT = f"{MOUNT}/hm"
S3_ENDPOINT = "https://s3api-eu-ro-1.runpod.io"
S3_BUCKET = VOLUME_ID
POD_WS = "/workspace/HeadMovement"
ENTRY = ["bash", f"{MOUNT}/hm/bin/cloudjob_entry.sh"]
LOCAL_OPT = "/opt/hm"          # local disk: env/, sam3d/, lhmpp/, weights/ (unpacked from the volume tars)

# the mono route's steps as status.json names them (section 9.5), in order
STEP_NAMES = ("intake", "beats", "camera", "people", "world", "sam3d_body", "fits", "post", "analyses", "avatars", "export",
              "splats", "publish")
STATES = ("preparing", "running", "publishing", "done", "failed", "cancelled")
FINAL_STATES = ("done", "failed", "cancelled")
REASONS = ("route", "inputs", "prepare", "timeout", "budget", "cancel", "publish", "internal")   # + "step:<name>"
STATUS_EVERY_S = 15.0
SELF_DELETE_AFTER_S = 20


def hm_root(root: str | os.PathLike | None = None) -> Path:
    """The volume's hm/ folder: the argument, else $HM_ROOT, else /hmvol/hm."""
    return Path(root or os.environ.get("HM_ROOT") or HM_ROOT_DEFAULT)


def job_dir(job_id: str, root: str | os.PathLike | None = None) -> Path:
    from .schema import JOB_ID_RE
    if not JOB_ID_RE.match(job_id or ""):
        raise ValueError(f"bad job id {job_id!r}")
    return hm_root(root) / "jobs" / job_id


def is_inpod() -> bool:
    return os.environ.get("DANCECAP_INPOD") == "1"
