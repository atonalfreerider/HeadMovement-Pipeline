"""Shared pod setup for SAM jobs (SAM 2.1 and SAM 3.1 in one venv), cached on the hm-farm network volume.

Factored from remote/cand_e5 (E5's SAM 3.1 pod) for production pod jobs (dancers with backend sam31) and
dancecap.sam31_parity. Owner rule (2026-11-26): cloud models use the persistent volume - the venv (as one tar, unpacked to the
pod's local disk: MooseFS reads small files slowly, FARM.md section 4), the checkpoints (SAM 3.1 multiplex, SAM 2.1-L) and the
job's code/data live on hm-farm instead of being reinstalled or re-uploaded each pod.

    from dancecap import remote, sam_pod
    with remote.pod_session("job", max_minutes=60, gpus=sam_pod.GPUS, max_cost=2.0, volume=sam_pod.volume_spec()) as pod:
        env = sam_pod.setup(pod, log=Path("pod.log"))     # -> {"SAM_PY": ..., "DANCECAP_SAM31_CKPT": ..., ...}
        sam_pod.put_code(pod)                             # dancecap package + takes -> /root/hm (local disk)
        pod.run(sam_pod.env_prefix(env) + "cd /root/hm/dancecap && $SAM_PY -m dancecap.dancers_pod run <take> --sam-backend sam31")

Without the volume (no stock in its data center: pod_session's plain options) setup() builds the venv on the pod (~3 min) and
fetches the checkpoints there; nothing is stored. Secrets: HF_TOKEN goes up with Pod.put_secret (ssh stdin, mode 600, the pod's
own disk - never the volume) and is read by install.sh from the environment; it is never printed or logged.
"""
from __future__ import annotations

import hashlib
import io
import os
import shlex
import tarfile
import time
from pathlib import Path

from .take import PACKAGE_ROOT, WORKSPACE

ENV_DIR = PACKAGE_ROOT / "remote" / "sam_env"
POD_ENV_DIR = "/root/sam_env"
PREFIX = "/opt/hmsam"
POD_WS = "/root/hm"      # = WORKSPACE on the pod (local disk): dancecap/ below it
HF_KEY_FILE = Path(os.environ.get("DANCECAP_HF_KEY_FILE", Path.home() / ".secrets" / "api-keys" / "sam3d-body-key-hf.txt"))
# SAM 3.1 needs sm80+ (FLASH attention) and ~10 GB; the volume's data center (EU-RO-1) is tried first for each type
GPUS = ["NVIDIA GeForce RTX 4090", "NVIDIA L40S", "NVIDIA RTX 6000 Ada Generation", "NVIDIA L40", "NVIDIA RTX A6000",
        "NVIDIA A40"]


def volume_spec() -> dict | None:
    """{id, dc, mount, root} of hm-farm for a pod session (remote_jobs.runner_volume: mounted at remote.VOL_MOUNT)."""
    from .remote_jobs import runner_volume
    return runner_volume()


def vroot(pod) -> str:
    """The farm root on this pod ('' when the pod did not get the volume)."""
    v = getattr(pod, "volume", None)
    if not v:
        return ""
    root = v.get("root") or "hm"
    return f"{v['mount'].rstrip('/')}/{root}"


def env_key() -> str:
    return hashlib.sha256((ENV_DIR / "install.sh").read_bytes()).hexdigest()[:12]


def env_prefix(env: dict) -> str:
    """Shell prefix exporting the setup's variables (no secrets in it)."""
    return "export " + " ".join(f"{k}={shlex.quote(str(v))}" for k, v in env.items()) + "; "


def setup(pod, log: Path | None = None, hf_token: str | None = None, timeout_min: float = 25) -> dict:
    """install.sh on the pod (volume tar or build; checkpoints from / to the volume) -> the variables of its env.sh."""
    from .front_pod import SAM2_SHA256, SAM2_URL
    pod.run(f"mkdir -p {POD_ENV_DIR}", log=log)
    pod.put(ENV_DIR / "install.sh", f"{POD_ENV_DIR}/install.sh")
    token = hf_token or (HF_KEY_FILE.read_text().strip() if HF_KEY_FILE.exists() else "")
    if token:
        pod.put_secret("HF_TOKEN", token)
    vr = vroot(pod)
    cmd = ((f'export HF_TOKEN="$(cat /workspace/.secrets/HF_TOKEN)"; ' if token else "")
           + f"export VROOT={shlex.quote(vr)} SAM2_URL={shlex.quote(SAM2_URL)} SAM2_SHA256={SAM2_SHA256}; "
           f"bash {POD_ENV_DIR}/install.sh")
    t0 = time.time()
    pod.run(cmd, log=log, timeout=timeout_min * 60)
    env = {}
    for line in pod.output(f"cat {PREFIX}/env.sh").splitlines():
        line = line.strip()
        if line.startswith("export "):
            for kv in shlex.split(line[len("export "):]):
                k, _, v = kv.partition("=")
                env[k] = v
    env["SAM_SETUP_S"] = str(round(time.time() - t0, 1))
    return env


def code_tar(dst: Path, takes: list[str] = ()) -> Path:
    """dancecap package (no __pycache__) + takes/<take>.toml + their alignment files, at their WORKSPACE-relative paths."""
    from .take import Take
    items: list[Path] = [p for p in (PACKAGE_ROOT / "dancecap").rglob("*")
                         if p.is_file() and "__pycache__" not in p.parts and p.suffix in (".py", ".json", ".toml", ".txt", ".yaml")]
    for t in takes:
        items.append(PACKAGE_ROOT / "takes" / f"{t}.toml")
        tk = Take.load(t)
        al = tk.cfg.get("alignment")
        if al:
            ap = (PACKAGE_ROOT / "takes" / al).resolve()
            if ap.exists():
                items.append(ap)
    dst.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(dst, "w:gz") as tar:
        for p in items:
            tar.add(p, arcname=p.resolve().relative_to(WORKSPACE).as_posix())
        info = tarfile.TarInfo("dancecap/work/.keep")
        tar.addfile(info, io.BytesIO(b""))
    return dst


def put_code(pod, takes: list[str] = (), log: Path | None = None, tmp: Path | None = None) -> None:
    tmp = tmp or (PACKAGE_ROOT / "work" / "runpod" / "bundles" / "sam_code.tar.gz")
    code_tar(tmp, takes)
    pod.run(f"mkdir -p {POD_WS}", log=log)
    pod.put(tmp, f"{POD_WS}/code.tar.gz")
    pod.run(f"cd {POD_WS} && tar xzf code.tar.gz && rm code.tar.gz", log=log)
