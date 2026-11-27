"""Shared types of the cloud package: a job's needs (CloudJob), one way to run it (Offer), the settings, and errors."""
from __future__ import annotations

import copy
import json
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path

from ..take import PACKAGE_ROOT

STATE_DIR = PACKAGE_ROOT / "work" / "cloud"          # git-ignored
CONFIG_PATH = STATE_DIR / "config.json"


def state_dir() -> Path:
    """State folder for cloud ledgers/caches/config: DANCECAP_CLOUD_STATE env override, else STATE_DIR."""
    env_dir = os.environ.get("DANCECAP_CLOUD_STATE", "").strip()
    return Path(env_dir) if env_dir else STATE_DIR


class ProviderUnavailable(RuntimeError):
    """This provider cannot run the job right now (no runner / no stock / not signed in): the router tries the next offer."""


@dataclass
class CloudJob:
    """What a job needs, independent of where it runs.

    est_minutes: GPU minutes on an RTX 4090 (catalog speed 1.0); other GPUs scale by their speed factor.
    min_cc: lowest CUDA compute capability (SAM 3.1 multiplex needs >= 8.0: forced flash attention, no Turing / T4).
    max_cc: highest one the job's wheels have kernels for (torch 2.5.1 / cu124 has no sm_120 = Blackwell); None = any.
    cache_keys: what the persistent volume holds for it (venv tars, checkpoints) - a warm cache makes setup_min_warm apply.
    input_gb / output_gb: what crosses the home uplink / downlink either way (the router adds it to every option alike,
    except when the inputs already sit on that provider's volume: inputs_on).
    """
    name: str
    est_minutes: float
    min_vram_gb: float = 16.0
    min_cc: float = 7.5
    max_cc: float | None = None
    setup_min_cold: float = 15.0
    setup_min_warm: float = 3.0
    input_gb: float = 0.0
    output_gb: float = 0.0
    cache_keys: list[str] = field(default_factory=list)
    inputs_on: list[str] = field(default_factory=list)   # provider names whose volume already holds the inputs
    max_cost: float | None = None                         # $ ceiling for a paid option
    interruptible_ok: bool = True                         # False = cannot resume: no Colab VM (AI Pro has no
                                                          # background execution; the VM can be reclaimed)

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class Offer:
    """One concrete place to run a job, with its estimate. cost_usd is the marginal cash cost (what this run adds to a
    bill); units is Colab compute units consumed (prepaid). feasible=False rows stay in the table with `why`."""
    provider: str
    location: str             # "EU-RO-1 SECURE+VOL", "COMMUNITY", "colab"
    gpu: str
    price_per_hr: float       # $ / h (Runpod) or units / h (Colab)
    minutes: float            # setup + transfer + compute
    cost_usd: float
    units: float = 0.0
    feasible: bool = True
    why: str = ""
    warm_cache: bool = False
    extra: dict = field(default_factory=dict)

    def score(self, time_value_per_hr: float = 0.0) -> tuple:
        """Sort key: marginal $ (+ the owner's value of an hour of waiting), then prepaid Colab units (all Colab offers cost
        $0, so without this the fastest - most unit-hungry - accelerator would win: A100 at 5.4 u/h over L4 at 1.7 u/h
        spends the 200-unit AI Pro month about twice as fast per job), then minutes."""
        return (round(self.cost_usd + time_value_per_hr * self.minutes / 60.0, 2), round(self.units, 2),
                round(self.minutes, 1))

    @property
    def persistent(self) -> bool:
        """Runs on a persistent cache (Runpod network volume / Colab Drive): what the router prefers for cached jobs."""
        return bool(self.extra.get("persistent"))


DEFAULTS: dict = {
    "providers": ["colab", "runpod"],       # primary first (Google AI Pro Colab), secondary fallback (Runpod)
    # owner 2026-11-27: primarily shift computation to Google services (AI Pro / Colab) and use Runpod as a
    # secondary fallback when Colab is unavailable, out of units, or cannot run a job. Within each provider,
    # offers still rank speed-first balanced with cost (time_value_usd_per_hr = 20).
    "prefer_primary_provider": True,
    # owner 2026-11-26 (later the same day, replaces "most cost effective"): "priority for speed, balanced slightly with
    # cost, and all pending availability of resources". An hour of waiting is worth $20, so a minute saved outweighs up to
    # ~$0.33 of GPU cost: the fastest available card wins unless a near-equal one is much cheaper.
    "time_value_usd_per_hr": 20.0,
    "max_tries": 0,                         # router.session tries every feasible offer in rank order (0 = all)
    "uplink_mb_s": 20.0,                    # home uplink, for input transfer minutes
    "downlink_mb_s": 50.0,
    "runpod": {
        "boot_min": 3.0,
        "clouds": ["COMMUNITY", "SECURE"],
        "volume_file": str(PACKAGE_ROOT / "farm_volume.json"),
        "volume_mount": "/hmvol",
    },
    "colab": {
        # Google AI Pro: 200 units / month, priority access, G4 included; NO background execution / H100 (those are Ultra)
        "plan": "ai_pro",
        "accelerators": ["T4", "L4", "A100-40", "A100-80", "G4"],
        "unit_value_usd": 0.0,              # prepaid by the subscription: marginal $0 while units remain
        "reserve_units": 10.0,              # never plan a job into the last units
        "max_runtime_h": 12.0,              # FAQ: "notebooks can run for at most 12 hours" (24 h is Pro+)
        "assign_min": 1.5,
        "transport": "auto",                # "cli" (official google-colab-cli), "queue" (runner notebook), "auto"
        "heartbeat_fresh_s": 180,
        "status_ttl_s": 600,                # an available status is reused this long (work/cloud/colab_status.json)
        "status_neg_ttl_s": 60,             # an unavailable one only this long (owner may be signing in right now)
        "drive_remote": "hmdrive",          # rclone remote name of the owner's Google Drive
        "drive_root": "hm-farm",            # folder on Drive = the Colab persistent volume
        "cli_args": [],                     # extra args passed to `colab` (e.g. ["--auth", "adc"] on headless pods)
    },
}


def _merge(a: dict, b: dict) -> dict:
    out = dict(a)
    for k, v in (b or {}).items():
        out[k] = _merge(a[k], v) if isinstance(v, dict) and isinstance(a.get(k), dict) else v
    return out


def load_config(path: Path | None = None, override: dict | None = None) -> dict:
    """DEFAULTS < work/cloud/config.json < `override`; env DANCECAP_CLOUD_TIME_VALUE sets time_value_usd_per_hr."""
    cfg = copy.deepcopy(DEFAULTS)   # callers may edit their copy
    p = Path(path) if path else (state_dir() / "config.json")
    if p.exists():
        try:
            cfg = _merge(cfg, json.loads(p.read_text(encoding="utf-8")))
        except (OSError, ValueError):
            pass
    if os.environ.get("DANCECAP_CLOUD_TIME_VALUE"):
        cfg["time_value_usd_per_hr"] = float(os.environ["DANCECAP_CLOUD_TIME_VALUE"])
    return _merge(cfg, copy.deepcopy(override or {}))


def transfer_minutes(job: CloudJob, cfg: dict, provider: str) -> float:
    up = 0.0 if provider in job.inputs_on else job.input_gb * 1024 / max(cfg["uplink_mb_s"], 0.1) / 60
    down = job.output_gb * 1024 / max(cfg["downlink_mb_s"], 0.1) / 60
    return up + down
