"""Google Colab (the owner's Google AI Pro plan: 200 compute units / month) as a cloud provider.

Two transports, both legitimate uses of the owner's own paid Colab account:

  cli    the official Google Colab CLI (github.com/googlecolab/google-colab-cli, `uv tool install google-colab-cli`,
         Linux/macOS, Python >= 3.12). One-time: the owner signs in once with `colab whoami` (copy-paste OAuth: open the
         printed URL, paste the code back); the refresh token lives in the OS keyring. After that `colab new --gpu ...`,
         `colab ssh -- CMD`, `colab upload/download`, `colab stop` and `colab usage` run headless from this PC.
  queue  a runner notebook (remote/colab/runner.ipynb) that the owner starts in a browser tab: it mounts Drive, heartbeats
         to hm-farm/colab/heartbeat.json, runs job specs dropped into hm-farm/colab/queue/ and writes results back. The PC
         side talks to Drive through rclone. Available only while the heartbeat is fresh.

Marginal cost: units are prepaid by the subscription, so a run costs $0 (cfg colab.unit_value_usd) as long as the balance
minus a reserve covers it; beyond that Colab is infeasible (the router never buys units). Runtime is capped at 12 h
(Colab FAQ) and the GPU is not guaranteed: a failed assignment raises ProviderUnavailable and the router falls back.

Persistent cache: Drive (2 TB on AI Pro) through rclone (cache.py) - headless on the VM, unlike `colab drivemount` /
drive.mount, which ask for a consent click on every new VM.
"""
from __future__ import annotations

import contextlib
import json
import os
import re
import secrets
import shlex
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

from . import cache as C
from .base import STATE_DIR, CloudJob, Offer, ProviderUnavailable, state_dir, transfer_minutes
from .catalog import COLAB

NAME = "colab"
STATUS_FILE = STATE_DIR / "colab_status.json"
LEDGER = STATE_DIR / "colab_ledger.json"
RATES_FILE = STATE_DIR / "colab_rates.json"


def _state_file(mod_val: Path, name: str, override: Path | None = None) -> Path:
    if override is not None:
        return Path(override)
    return (state_dir() / name) if mod_val == STATE_DIR / name else Path(mod_val)


def cli_args(cfg: dict | None = None) -> list[str]:
    """Extra arguments prepended to every `colab` CLI invocation (e.g. ['--auth', 'adc'] on headless pods)."""
    want = ((cfg or {}).get(NAME) or {}).get("cli_args")
    if isinstance(want, str):
        args = shlex.split(want)
    elif isinstance(want, (list, tuple)):
        args = [str(x) for x in want if str(x)]
    else:
        args = []
    if not args and os.environ.get("HM_COLAB_CLI_ARGS"):
        args = shlex.split(os.environ["HM_COLAB_CLI_ARGS"])
    elif not args and os.environ.get("GOOGLE_APPLICATION_CREDENTIALS"):
        args = ["--auth", "adc"]
    return args


def _default_sh(args: list[str], timeout: float = 60, input: str | None = None) -> subprocess.CompletedProcess:
    return subprocess.run(args, capture_output=True, text=True, timeout=timeout, input=input)


def colab_bin() -> str | None:
    return shutil.which("colab") or (str(Path.home() / ".local/bin/colab")
                                     if (Path.home() / ".local/bin/colab").exists() else None)


SSH_KEYS = ("id_ed25519", "id_ecdsa", "id_rsa", "runpod_dancecap")


def ssh_identity(cfg: dict) -> str | None:
    """The key `colab ssh` sends: colab.ssh_identity in the config, else the first of ~/.ssh/{SSH_KEYS} with a .pub.
    The CLI itself only tries the default names, and this PC's only key is runpod_dancecap (2026-11-26: without -i,
    every `colab ssh` failed with rc 255, "no SSH public key found in ~/.ssh/")."""
    want = ((cfg or {}).get(NAME) or {}).get("ssh_identity")
    if want:
        return str(Path(want).expanduser())
    for k in SSH_KEYS:
        p = Path.home() / ".ssh" / k
        if p.is_file() and p.with_suffix(".pub").is_file():
            return str(p)
    return None


def parse_usage(text: str) -> dict:
    """`colab usage` -> {balance, rate, active} (the CLI prints 'Current balance: N compute units', 'Usage rate: R/hr',
    'Active assignments: N')."""
    out: dict = {}
    for key, pat in (("balance", r"Current balance:\s*([\d.,]+)"), ("rate", r"Usage rate:\s*([\d.,]+)"),
                     ("active", r"Active assignments:\s*(\d+)")):
        m = re.search(pat, text or "")
        if m:
            out[key] = float(m.group(1).replace(",", ""))
    return out


def _append_ledger(row: dict, path: Path | None = None) -> None:
    p = _state_file(LEDGER, "colab_ledger.json", path)
    p.parent.mkdir(parents=True, exist_ok=True)
    try:
        rows = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        rows = []
    rows.append(row)
    p.write_text(json.dumps(rows, indent=1), encoding="utf-8")


def record_rate(accel: str, rate: float, path: Path | None = None) -> None:
    """Remember a measured units/h for an accelerator (from `colab usage` during a run): it replaces the catalog guess."""
    p = _state_file(RATES_FILE, "colab_rates.json", path)
    try:
        d = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        d = {}
    d[accel] = {"rate": rate, "ts": time.time()}
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(d, indent=1), encoding="utf-8")


def measured_rates(path: Path | None = None) -> dict[str, float]:
    try:
        return {k: float(v["rate"]) for k, v in json.loads(_state_file(RATES_FILE, "colab_rates.json", path).read_text(encoding="utf-8")).items()}
    except (OSError, ValueError, KeyError, TypeError):
        return {}


class ColabProvider:
    name = NAME

    def __init__(self, cfg: dict, sh=None, cache_index: dict | None = None, now=time.time, status_file: Path | None = None,
                 use_cached_status: bool = True):
        self.cfg, self.c = cfg, cfg["colab"]
        self.sh = sh or _default_sh
        self._idx = cache_index
        self.now = now
        self.status_file = _state_file(STATUS_FILE, "colab_status.json", status_file)
        self.use_cached_status = use_cached_status
        self._status: dict | None = None

    def _colab_cmd(self, b: str, *rest: str) -> list[str]:
        return [b, *cli_args(self.cfg), *rest]

    # ------------------------------------------------------------------ availability
    def _cli_status(self) -> dict:
        b = colab_bin() if self.sh is _default_sh else "colab"
        if not b:
            return {"ok": False, "why": "google-colab-cli not installed (uv tool install google-colab-cli)"}
        try:
            who = self.sh(self._colab_cmd(b, "whoami"), timeout=60)
        except (OSError, subprocess.TimeoutExpired) as e:
            return {"ok": False, "why": f"colab whoami failed: {e}"}
        if who.returncode != 0:   # output (may hold the account email) is never printed or stored
            return {"ok": False, "why": "colab CLI not signed in (run `colab whoami` once and finish the OAuth paste)"}
        try:
            us = self.sh(self._colab_cmd(b, "usage"), timeout=60)
        except (OSError, subprocess.TimeoutExpired) as e:
            return {"ok": False, "why": f"colab usage failed: {e}"}
        u = parse_usage(us.stdout if us.returncode == 0 else "")
        if "balance" not in u:
            return {"ok": False, "why": "colab usage gave no compute-unit balance"}
        return {"ok": True, "bin": b, **u}

    def _queue_status(self) -> dict:
        remote, root = self.c["drive_remote"], self.c["drive_root"]
        try:
            p = self.sh(["rclone", "cat", f"{remote}:{root}/colab/heartbeat.json"], timeout=60)
        except (OSError, subprocess.TimeoutExpired) as e:
            return {"ok": False, "why": f"rclone: {e}"}
        if p.returncode != 0:
            return {"ok": False, "why": "no runner heartbeat on Drive (start remote/colab/runner.ipynb)"}
        try:
            hb = json.loads(p.stdout)
        except ValueError:
            return {"ok": False, "why": "runner heartbeat unreadable"}
        age = self.now() - float(hb.get("ts") or 0)
        if age > float(self.c["heartbeat_fresh_s"]):
            return {"ok": False, "why": f"runner heartbeat is {age / 60:.0f} min old (runner stopped)"}
        if hb.get("stopping"):
            return {"ok": False, "why": "runner is releasing its runtime (idle stop)"}
        if hb.get("busy"):
            return {"ok": False, "why": "runner busy with another job"}
        return {"ok": True, "accelerator": hb.get("accelerator"), "balance": hb.get("balance"), "age_s": round(age)}

    def _drive_ok(self) -> bool:
        if self.sh is _default_sh:
            return C.rclone_ok(self.c["drive_remote"])
        try:
            p = self.sh(["rclone", "listremotes"], timeout=20)
        except (OSError, subprocess.TimeoutExpired):
            return False
        return p.returncode == 0 and f"{self.c['drive_remote']}:" in p.stdout.split()

    def status(self, refresh: bool = False) -> dict:
        """{available, transport, balance, accelerators, drive_cache, why} - cached in work/cloud for status_ttl_s when
        available, status_neg_ttl_s (60 s) when not; refresh=True (`python -m dancecap.cloud status`) always re-probes."""
        if self._status is not None and not refresh:
            return self._status
        if self.use_cached_status and not refresh:
            try:
                st = json.loads(Path(self.status_file).read_text(encoding="utf-8"))
                # a negative result is kept only briefly: once the owner signs in / starts the runner, the next plan
                # sees it (a positive one for status_ttl_s)
                ttl = self.c["status_ttl_s"] if st.get("available") else self.c.get("status_neg_ttl_s", 60)
                if self.now() - float(st.get("ts", 0)) < float(ttl):
                    self._status = st
                    return st
            except (OSError, ValueError):
                pass
        mode = self.c["transport"]
        drive = self._drive_ok()
        st: dict = {"ts": self.now(), "drive_cache": drive, "available": False, "why": []}
        if mode in ("cli", "auto"):
            cli = self._cli_status()
            if cli["ok"]:
                st.update(available=True, transport="cli", balance=cli["balance"], rate_now=cli.get("rate"),
                          accelerators=list(self.c["accelerators"]))
            else:
                st["why"].append(cli["why"])
        if not st["available"] and mode in ("queue", "auto"):
            if not drive:
                st["why"].append(f"rclone remote '{self.c['drive_remote']}:' not configured (queue + Drive cache need it)")
            else:
                q = self._queue_status()
                if q["ok"]:
                    acc = q.get("accelerator")
                    st.update(available=True, transport="queue", balance=q.get("balance"),
                              accelerators=[acc] if acc in COLAB else [])
                else:
                    st["why"].append(q["why"])
        st["why"] = "; ".join(st["why"])
        self._status = st
        if self.use_cached_status:
            try:
                Path(self.status_file).parent.mkdir(parents=True, exist_ok=True)
                Path(self.status_file).write_text(json.dumps(st, indent=1), encoding="utf-8")
            except OSError:
                pass
        return st

    # ------------------------------------------------------------------ pricing
    def offers(self, job: CloudJob) -> list[Offer]:
        st = self.status()
        c = self.c
        if not st.get("available"):
            return [Offer(NAME, "colab", "-", 0, 0, 0, feasible=False, why=st.get("why") or "unavailable")]
        idx = self._idx if self._idx is not None else C.load_index()
        warm = st.get("drive_cache") and C.warm(NAME, job.cache_keys, idx)
        rates = measured_rates() if self._idx is None else {}
        balance = st.get("balance")
        xfer = transfer_minutes(job, self.cfg, NAME)
        out = []
        for acc in st.get("accelerators") or []:
            if acc not in COLAB:
                continue
            _, _, gb, cc, spd, rate, premium = COLAB[acc]
            rate = rates.get(acc, rate)
            setup = job.setup_min_warm if warm else job.setup_min_cold
            minutes = c["assign_min"] + setup + job.est_minutes / max(spd, 0.05) + xfer
            units = rate * minutes / 60.0
            why = []
            if premium and c.get("plan") != "ai_ultra":
                why.append("premium GPU (AI Ultra only)")
            if gb < job.min_vram_gb:
                why.append(f"{gb:.0f} GB < {job.min_vram_gb:.0f} GB")
            if cc < job.min_cc or (job.max_cc is not None and cc > job.max_cc):
                why.append(f"sm {cc} outside the job's range")
            if not job.interruptible_ok and c.get("plan") != "ai_ultra":
                why.append("job cannot resume and a Colab VM can be reclaimed (no background execution on AI Pro)")
            if minutes > float(c["max_runtime_h"]) * 60:
                why.append(f"{minutes / 60:.1f} h over the {c['max_runtime_h']} h runtime cap")
            if balance is None and st.get("transport") != "queue":
                why.append("compute-unit balance unknown")
            elif balance is not None and units + float(c["reserve_units"]) > float(balance):
                why.append(f"needs {units:.1f} units, balance {balance:.1f} (reserve {c['reserve_units']})")
            note = "Drive cache warm" if warm else ("Drive cache cold (fills it)" if st.get("drive_cache")
                                                     else "no Drive cache (rclone remote missing)")
            if balance is None:   # queue: the runner's runtime is already assigned and spending; its heartbeat has no balance
                note += "; balance unknown (runner runtime already assigned)"
            out.append(Offer(NAME, f"colab ({st['transport']})", acc, rate, round(minutes, 1),
                             round(units * float(c["unit_value_usd"]), 3), units=round(units, 2), feasible=not why,
                             why="; ".join(why) or note, warm_cache=bool(warm),
                             extra={"transport": st["transport"], "balance": balance,
                                    "persistent": bool(st.get("drive_cache"))}))
        return out

    # ------------------------------------------------------------------ sessions
    @contextlib.contextmanager
    def session(self, job: CloudJob, offer: Offer):
        if offer.extra.get("transport") == "queue":
            sess = QueueSession(self, job, offer)
            yield sess
            return
        b = colab_bin() if self.sh is _default_sh else "colab"
        if not b:
            raise ProviderUnavailable("google-colab-cli not installed")
        gpu, high_mem = COLAB[offer.gpu][0], COLAB[offer.gpu][1]
        name = f"hm-{re.sub(r'[^a-z0-9-]', '-', job.name.lower())[:24]}-{secrets.token_hex(3)}"
        before = self._usage(b).get("balance")
        args = self._colab_cmd(b, "new", "-s", name, "--gpu", gpu, *(["--high-mem"] if high_mem else []))
        try:
            p = self.sh(args, timeout=600)
        except (OSError, subprocess.TimeoutExpired) as e:
            # allocation may have gone through (the CLI reconciles uncertain POSTs): never leave a VM spending units
            self._stop(b, name)
            raise ProviderUnavailable(f"colab new --gpu {gpu} did not finish: {str(e)[:160]}") from e
        if p.returncode != 0:
            self._stop(b, name, tries=1, warn=False)   # normally nothing was assigned; cheap insurance if it was
            raise ProviderUnavailable(f"colab new --gpu {gpu} failed (rc {p.returncode}): {(p.stderr or '')[-200:]}")
        t0 = self.now()
        sess = ColabCliSession(self, b, name, C.env_for(NAME, self.cfg))
        u: dict = {}
        try:
            # the live units/h while this VM is assigned, read once at the start (not in the cleanup: there `colab stop`
            # goes first, so nothing - a hung or failing `colab usage`, an interrupt - can leave the VM spending units)
            u = self._usage(b, timeout=30)
            if self.status().get("drive_cache"):
                sess.setup_drive_cache()
            yield sess
        finally:
            stopped = self._stop(b, name)   # FIRST and always; never raises
            try:
                if u.get("rate") and u.get("active") == 1:   # this session's live rate (the only assignment)
                    record_rate(offer.gpu, u["rate"])
                after = self._usage(b).get("balance")
                _append_ledger({"session": name, "job": job.name, "accelerator": offer.gpu, "start_ts": t0,
                                "end_ts": self.now(), "units_before": before, "units_after": after, "stopped": stopped,
                                "units_used": round(before - after, 3) if before is not None and after is not None
                                else None, "est_units": offer.units})
            except Exception as e:  # noqa: BLE001 - bookkeeping must not mask the job's own result
                print(f"[colab] ledger not written for {name}: {str(e)[:160]}")

    def _usage(self, b: str, timeout: float = 60) -> dict:
        """`colab usage` parsed; {} when it fails or times out (never raises)."""
        try:
            p = self.sh(self._colab_cmd(b, "usage"), timeout=timeout)
        except (OSError, subprocess.TimeoutExpired):
            return {}
        return parse_usage(p.stdout if p.returncode == 0 else "")

    def _stop(self, b: str, name: str, tries: int = 3, warn: bool = True) -> bool:
        """`colab stop -s NAME`, retried; True once it returns 0. Never raises (runs in finally / error paths)."""
        for i in range(tries):
            try:
                if self.sh(self._colab_cmd(b, "stop", "-s", name), timeout=300).returncode == 0:
                    return True
            except (OSError, subprocess.TimeoutExpired) as e:
                print(f"[colab] stop {name} attempt {i + 1} failed: {str(e)[:120]}")
        if warn:
            print(f"[colab] WARNING: could not confirm `colab stop -s {name}`; stop it by hand (`colab stop -s {name}`)")
        return False


class ColabCliSession:
    """A Colab VM through the official CLI: run = `colab ssh -s NAME -- bash -lc CMD`, put/get = colab upload/download."""
    provider = NAME

    def __init__(self, prov: ColabProvider, b: str, name: str, env: dict):
        self.prov, self.b, self.name, self.env = prov, b, name, env
        self.workdir = "/content/job"

    def _wrap(self, cmd: str) -> str:
        exports = " ".join(f"{k}={shlex.quote(v)}" for k, v in self.env.items())
        return f"export {exports} HM_WORK={self.workdir}; mkdir -p {self.workdir}; {cmd}"

    def _ssh_args(self, cmd: str) -> list[str]:
        ident = ssh_identity(self.prov.cfg)
        return self.prov._colab_cmd(self.b, "ssh", "-s", self.name, *(["-i", ident] if ident else []),
                                    "--", "bash", "-lc", self._wrap(cmd))

    def run(self, cmd: str, check: bool = True, timeout: float | None = None, on_line=None, log: Path | None = None, **_) -> int:
        args = self._ssh_args(cmd)
        if self.prov.sh is _default_sh:
            if on_line or log:
                proc = subprocess.Popen(args, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
                lf = open(log, "a", encoding="utf-8") if log else None
                try:
                    for raw in proc.stdout:
                        line = raw.rstrip("\n")
                        if lf:
                            lf.write(line + "\n")
                        if on_line:
                            on_line(line)
                    rc = proc.wait(timeout=timeout)
                finally:
                    if lf:
                        lf.close()
            else:
                rc = subprocess.run(args, timeout=timeout).returncode
        else:
            rc = self.prov.sh(args, timeout=timeout or 3600).returncode
        if check and rc != 0:
            raise RuntimeError(f"colab command failed ({rc}): {cmd[:200]}")
        return rc

    def output(self, cmd: str, timeout: float = 300) -> str:
        p = self.prov.sh(self._ssh_args(cmd), timeout=timeout)
        if p.returncode != 0:
            raise RuntimeError(f"colab output failed ({p.returncode}): {(p.stderr or '')[-200:]}")
        return p.stdout

    def feed(self, cmd: str, data: bytes, timeout: float = 120) -> str:
        p = subprocess.run(self._ssh_args(cmd), input=data, capture_output=True, timeout=timeout)
        if p.returncode != 0:
            raise RuntimeError(f"colab feed failed ({p.returncode}): {p.stderr.decode('utf-8', 'replace')[-200:]}")
        return p.stdout.decode("utf-8", "replace")

    def put(self, local: Path, remote: str, **_) -> None:
        p = self.prov.sh(self.prov._colab_cmd(self.b, "upload", "-s", self.name, str(local), remote), timeout=7200)
        if p.returncode != 0:
            raise RuntimeError(f"colab upload {local} failed (rc {p.returncode})")

    def get(self, remote: str, local: Path, **_) -> None:
        Path(local).parent.mkdir(parents=True, exist_ok=True)
        p = self.prov.sh(self.prov._colab_cmd(self.b, "download", "-s", self.name, remote, str(local)), timeout=7200)
        if p.returncode != 0:
            raise RuntimeError(f"colab download {remote} failed (rc {p.returncode})")

    def put_secret(self, name: str, value: str) -> None:
        """/root/.secrets/<name> (mode 600) via a 0600 temp file that is deleted at once; the value is never printed."""
        if not name.replace("_", "").isalnum() or not name[0].isalpha():
            raise ValueError(f"bad secret name {name!r}")
        with tempfile.TemporaryDirectory() as d:
            f = Path(d) / name
            fd = os.open(f, os.O_WRONLY | os.O_CREAT, 0o600)
            with os.fdopen(fd, "w") as fh:
                fh.write(value)
            self.run("umask 077; mkdir -p /root/.secrets", check=True)
            self.put(f, f"/root/.secrets/{name}")
        self.run(f"chmod 600 /root/.secrets/{name}")

    def setup_drive_cache(self) -> None:
        """Install rclone on the VM and give it ONLY the Drive remote's section of the local rclone.conf (as a secret)."""
        remote = self.prov.c["drive_remote"]
        p = self.prov.sh(["rclone", "config", "show", remote], timeout=30)
        if p.returncode != 0 or not p.stdout.strip():
            return
        self.run("command -v rclone >/dev/null || (apt-get -qq update && apt-get -qq install -y rclone) >/dev/null",
                 check=False)
        self.put_secret("rclone_conf", p.stdout)
        self.run("mkdir -p /root/.config/rclone && install -m 600 /root/.secrets/rclone_conf "
                 "/root/.config/rclone/rclone.conf")


class QueueSession:
    """The runner-notebook transport: each run() is one job spec on Drive (hm-farm/colab/queue/<id>.json), executed by
    the runner, whose result lands in hm-farm/colab/done/<id>.json. Files travel through hm-farm/colab/xfer/<sid>/."""
    provider = NAME

    def __init__(self, prov: ColabProvider, job: CloudJob, offer: Offer, poll_s: float = 10.0):
        self.prov, self.job, self.offer, self.poll_s = prov, job, offer, poll_s
        c = prov.c
        self.base = f"{c['drive_remote']}:{c['drive_root']}/colab"
        self.sid = f"{job.name}-{secrets.token_hex(3)}"
        self.drive_dir = "/content/drive/MyDrive/" + c["drive_root"]
        # the runner has Drive mounted: the cache is a plain directory there (no rclone on the VM)
        self.env = {"HM_CACHE_MODE": "dir", "HM_CACHE_DIR": f"{self.drive_dir}/cache", "HM_DRIVE": self.drive_dir}
        self.workdir = "/content/job"

    def _rclone(self, *args: str, input: str | None = None, timeout: float = 7200) -> subprocess.CompletedProcess:
        p = self.prov.sh(["rclone", *args], timeout=timeout, input=input)
        if p.returncode != 0:
            raise RuntimeError(f"rclone {args[0]} failed (rc {p.returncode})")
        return p

    def run(self, cmd: str, check: bool = True, timeout: float | None = None, **_) -> int:
        jid = f"{self.sid}-{secrets.token_hex(2)}"
        spec = {"id": jid, "cmd": cmd, "env": {**self.env, "HM_WORK": self.workdir}, "timeout_s": timeout or 6 * 3600,
                "submitted": self.prov.now()}
        self._rclone("rcat", f"{self.base}/queue/{jid}.json", input=json.dumps(spec))
        deadline = self.prov.now() + (timeout or 6 * 3600) + 600
        while self.prov.now() < deadline:
            p = self.prov.sh(["rclone", "cat", f"{self.base}/done/{jid}.json"], timeout=60)
            if p.returncode == 0 and p.stdout.strip():
                res = json.loads(p.stdout)
                for line in (res.get("tail") or "").splitlines():
                    print(f"[colab] {line}")
                rc = int(res.get("rc", 1))
                if check and rc != 0:
                    raise RuntimeError(f"colab runner job failed ({rc}): {cmd[:200]}")
                return rc
            time.sleep(self.poll_s)
        raise TimeoutError(f"colab runner gave no result for {jid}")

    def put(self, local: Path, remote: str, **_) -> None:
        name = Path(local).name
        self._rclone("copyto", str(local), f"{self.base}/xfer/{self.sid}/{name}")
        self.run(f"mkdir -p $(dirname {shlex.quote(remote)}) && cp {shlex.quote(self.drive_dir)}/colab/xfer/"
                 f"{self.sid}/{shlex.quote(name)} {shlex.quote(remote)}")

    def get(self, remote: str, local: Path, **_) -> None:
        name = Path(remote).name
        self.run(f"mkdir -p {shlex.quote(self.drive_dir)}/colab/xfer/{self.sid} && cp {shlex.quote(remote)} "
                 f"{shlex.quote(self.drive_dir)}/colab/xfer/{self.sid}/{shlex.quote(name)}")
        Path(local).parent.mkdir(parents=True, exist_ok=True)
        self._rclone("copyto", f"{self.base}/xfer/{self.sid}/{name}", str(local))

    def put_secret(self, name: str, value: str) -> None:
        raise ProviderUnavailable("the queue transport does not carry secrets: store them in Colab's Secrets panel "
                                  "(google.colab.userdata) and let the runner export them")
