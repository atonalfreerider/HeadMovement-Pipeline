"""The four documents of the phone cloud jobs (docs/PHONE_CLOUD_JOBS.md 9.2, 9.3, 9.5, 9.6): builders and validators.

    validate_deploy(d) / validate_spec(d) / validate_status(d) / validate_result(d) -> [error, ...]   ([] = valid)
    check_*(d) raise SchemaError with every error

Validators accept extra keys (the documents are additive) but every key the contract names must have its type and range.
`python -m dancecap.cloudjob fixtures` (re)writes tests/fixtures/cloudjob/: valid and invalid examples of each schema that the
app's builder copies into its own tests by hand, so they are generated from fixed inputs and stay byte-stable.
"""
from __future__ import annotations

import json
import math
import re
from pathlib import Path

from . import DATA_CENTER, ENTRY, MOUNT, REASONS, STATES, STEP_NAMES, VOLUME_ID

DEPLOY_SCHEMA = "dancecap.cloudjob.deploy/1"
SPEC_SCHEMA = "dancecap.cloudjob/1"
STATUS_SCHEMA = "dancecap.cloudjob.status/1"
RESULT_SCHEMA = "dancecap.cloudjob.result/1"

JOB_ID_RE = re.compile(r"^j\d{8}-\d{6}-[0-9a-f]{4}\Z")
TAKE_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{2,40}\Z")
HEADSET_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,31}\Z")
DEPLOY_ID_RE = re.compile(r"^d\d{8}-\d{6}\Z")
CODE_KEY_RE = re.compile(r"^[A-Za-z0-9_.-]{4,64}\Z")
SHA_RE = re.compile(r"^[0-9a-f]{64}\Z")
TIER_RE = re.compile(r"^quest_[0-9]{1,3}k\Z")
CLASS_RE = re.compile(r"^[a-z0-9_-]{1,64}\Z")
VERSION_RE = re.compile(r"^[0-9a-f]{12}\Z")
ENV_KEY_RE = re.compile(r"^hm/env/[A-Za-z0-9_.-]+\.tar\Z")
INPUT_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9 _.()-]{0,120}\Z")
INPUT_KEY_RE = re.compile(r"^hm/jobs/(j\d{8}-\d{6}-[0-9a-f]{4})/in/([^/]+)\Z")
LEVELS = ("professional", "intermediate", "novice")
CATEGORIES = ("demo", "lesson", "jack_and_jill")
STATURE_RANGE = (1.2, 2.2)
STEP_STATES = ("pending", "running", "ok", "skipped", "failed", "blocked", "waiting", "cancelled")

# the five GPU types of the allowlist (no Blackwell: the environments have no sm_100/120 kernels)
GPU_TYPES = {
    "NVIDIA GeForce RTX 4090": "RTX 4090",
    "NVIDIA L40S": "L40S",
    "NVIDIA RTX 6000 Ada Generation": "RTX 6000 Ada",
    "NVIDIA RTX A6000": "RTX A6000",
    "NVIDIA H100 80GB HBM3": "H100",
}
MAX_GPUS, MAX_HOURS, MAX_USD_PER_JOB = 4, 6, 15
CHUNK_S = 26.0
ENV_NAMES = ("main", "sam3d", "lhmpp")
ESTIMATE_KEYS = ("fixed_min", "gpu_min_per_video_s", "chunk_s", "splat_min", "avatars_min")


class SchemaError(ValueError):
    def __init__(self, what: str, errors: list[str]):
        super().__init__(f"{what}: " + "; ".join(errors))
        self.errors = errors


# ------------------------------------------------------------------------------------------------ small checks

def _num(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v))


def _int(v) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def _str(v) -> bool:
    return isinstance(v, str) and v != ""


class _E:
    def __init__(self, d):
        self.d, self.errs = d, []

    def err(self, msg: str) -> None:
        self.errs.append(msg)

    def need(self, key: str, ok, what: str, d: dict | None = None, path: str = "") -> object:
        d = self.d if d is None else d
        name = f"{path}{key}"
        if not isinstance(d, dict) or key not in d:
            self.err(f"{name} missing")
            return None
        v = d[key]
        if not ok(v):
            self.err(f"{name}: {what} (got {json.dumps(v, default=str)[:60]})")
        return v

    def opt(self, key: str, ok, what: str, d: dict | None = None, path: str = "") -> object:
        d = self.d if d is None else d
        if isinstance(d, dict) and key in d and d[key] is not None:
            return self.need(key, ok, what, d, path)
        return None


def is_reason(r) -> bool:
    return isinstance(r, str) and (r in REASONS or (r.startswith("step:") and r[5:] in STEP_NAMES))


# ------------------------------------------------------------------------------------------------ CURRENT.json

def validate_deploy(d) -> list[str]:
    e = _E(d)
    if not isinstance(d, dict):
        return ["not an object"]
    e.need("schema", lambda v: v == DEPLOY_SCHEMA, DEPLOY_SCHEMA)
    e.need("deploy_id", lambda v: isinstance(v, str) and bool(DEPLOY_ID_RE.match(v)), "d<YYYYMMDD>-<HHMMSS>")
    e.need("created", _int, "unix seconds")
    e.need("code_key", lambda v: isinstance(v, str) and bool(CODE_KEY_RE.match(v)) and ".." not in v, "a code key")
    e.need("image", _str, "a docker image")
    e.need("entry", lambda v: v == ENTRY, json.dumps(ENTRY))
    e.need("mount", lambda v: v == MOUNT, MOUNT)
    e.need("data_center", lambda v: v == DATA_CENTER, DATA_CENTER)
    e.need("volume_id", lambda v: v == VOLUME_ID, VOLUME_ID)
    e.need("disk_gb", lambda v: _int(v) and 40 <= v <= 200, "40..200")
    e.need("min_cuda", lambda v: isinstance(v, str) and bool(re.match(r"^\d+\.\d+\Z", v)), "like 12.4")
    env = e.need("env", lambda v: isinstance(v, dict), "an object")
    if isinstance(env, dict):
        for n in ENV_NAMES:
            x = e.need(n, lambda v: isinstance(v, dict), "an object", env, "env.")
            if isinstance(x, dict):
                e.need("key", lambda v: isinstance(v, str) and bool(ENV_KEY_RE.match(v)) and ".." not in v, "hm/env/<name>.tar", x, f"env.{n}.")
                e.need("sha256", lambda v: isinstance(v, str) and bool(SHA_RE.match(v)), "64 lowercase hex", x, f"env.{n}.")
    al = e.need("gpu_allowlist", lambda v: isinstance(v, list) and 0 < len(v) <= len(GPU_TYPES), "1..5 GPU types")
    if isinstance(al, list):
        seen = set()
        for i, g in enumerate(al):
            p = f"gpu_allowlist[{i}]."
            if not isinstance(g, dict):
                e.err(f"gpu_allowlist[{i}] not an object")
                continue
            gid = e.need("id", lambda v: v in GPU_TYPES, "one of the five allowlisted GPU ids", g, p)
            if gid in seen:
                e.err(f"{p}id repeated")
            seen.add(gid)
            e.need("label", _str, "a label", g, p)
            e.need("speed", lambda v: _num(v) and 0 < v <= 5, "0 < speed <= 5", g, p)
            e.need("max_count", lambda v: _int(v) and 1 <= v <= MAX_GPUS, f"1..{MAX_GPUS}", g, p)
            e.need("vram_gb", lambda v: _num(v) and v > 0, "> 0", g, p)
    est = e.need("estimate", lambda v: isinstance(v, dict), "an object")
    if isinstance(est, dict):
        for k in ESTIMATE_KEYS:
            e.need(k, lambda v: _num(v) and v >= 0, ">= 0", est, "estimate.")
        e.need("chunk_s", lambda v: _num(v) and v > 0, "> 0", est, "estimate.")
    lim = e.need("limits", lambda v: isinstance(v, dict), "an object")
    if isinstance(lim, dict):
        e.need("max_gpus", lambda v: _int(v) and 1 <= v <= MAX_GPUS, f"1..{MAX_GPUS}", lim, "limits.")
        e.need("max_hours", lambda v: _num(v) and 0 < v <= MAX_HOURS, f"0 < h <= {MAX_HOURS}", lim, "limits.")
        e.need("max_usd_per_job", lambda v: _num(v) and 0 < v <= MAX_USD_PER_JOB, f"0 < $ <= {MAX_USD_PER_JOB}", lim, "limits.")
    return e.errs


# ------------------------------------------------------------------------------------------------ spec.json

def gpu_count_for(duration_s: float, chunk_s: float = CHUNK_S, max_gpus: int = MAX_GPUS) -> int:
    """count = min(ceil(duration / 26 s), 4), at least 1."""
    return max(1, min(int(math.ceil(max(0.0, float(duration_s)) / float(chunk_s))), int(max_gpus)))


def hard_ceil_for(start: float, max_minutes: float, max_usd: float, price_hr: float) -> int:
    """min(start + max_minutes, start + max_usd / price_hr x 60 min) + 10 min for the final upload (section 9.3)."""
    by_time = float(start) + float(max_minutes) * 60.0
    by_cost = float(start) + float(max_usd) / float(price_hr) * 3600.0 if price_hr and price_hr > 0 else by_time
    return int(math.floor(min(by_time, by_cost) + 600.0))


def validate_spec(d) -> list[str]:
    e = _E(d)
    if not isinstance(d, dict):
        return ["not an object"]
    e.need("schema", lambda v: v == SPEC_SCHEMA, SPEC_SCHEMA)
    jid = e.need("job_id", lambda v: isinstance(v, str) and bool(JOB_ID_RE.match(v)), "j<YYYYMMDD>-<HHMMSS>-<4 hex>")
    e.need("created", _int, "unix seconds")
    e.need("created_by", _str, "the app and its version")
    e.need("deploy_id", lambda v: isinstance(v, str) and bool(DEPLOY_ID_RE.match(v)), "a deploy id")
    e.need("code_key", lambda v: isinstance(v, str) and bool(CODE_KEY_RE.match(v)) and ".." not in v, "a code key")
    e.need("route", lambda v: v == "mono", '"mono" (schema 1)')
    e.need("take", lambda v: isinstance(v, str) and bool(TAKE_RE.match(v)), "^[a-z0-9][a-z0-9_-]{2,40}$")
    e.need("title", lambda v: isinstance(v, str) and 0 < len(v.strip()) <= 120, "1..120 characters")
    e.opt("subtitle", lambda v: isinstance(v, str) and len(v) <= 200, "<= 200 characters")
    ins = e.need("inputs", lambda v: isinstance(v, list) and len(v) == 1, "exactly one input")
    if isinstance(ins, list):
        for i, x in enumerate(ins):
            p = f"inputs[{i}]."
            if not isinstance(x, dict):
                e.err(f"inputs[{i}] not an object")
                continue
            name = e.need("name", lambda v: isinstance(v, str) and bool(INPUT_NAME_RE.match(v)) and ".." not in v,
                          "a plain file name", x, p)
            known = isinstance(jid, str) and bool(JOB_ID_RE.match(jid)) and isinstance(name, str)   # else reported above

            def _valid_input_key(v, _name=name):
                if not isinstance(v, str) or ".." in v:
                    return False
                if not known:
                    return True
                m = INPUT_KEY_RE.match(v)
                return bool(m) and m.group(2) == _name

            e.need("key", _valid_input_key, "hm/jobs/<job_id>/in/<name>", x, p)
            e.need("bytes", lambda v: _int(v) and v > 0, "> 0", x, p)
            e.need("sha256", lambda v: isinstance(v, str) and bool(SHA_RE.match(v)), "64 lowercase hex", x, p)
    ds = e.need("dancers", lambda v: isinstance(v, dict), "an object")
    if isinstance(ds, dict):
        for role in ("lead", "follow"):
            r = e.need(role, lambda v: isinstance(v, dict), "an object", ds, "dancers.")
            if isinstance(r, dict):
                e.need("name", lambda v: isinstance(v, str) and 0 < len(v.strip()) <= 60, "1..60 characters", r, f"dancers.{role}.")
                e.need("stature_m", lambda v: _num(v) and STATURE_RANGE[0] <= v <= STATURE_RANGE[1],
                       f"{STATURE_RANGE[0]}..{STATURE_RANGE[1]} m", r, f"dancers.{role}.")
    dn = e.need("dance", lambda v: isinstance(v, dict), "an object")
    if isinstance(dn, dict):
        e.need("level", lambda v: v in LEVELS, "|".join(LEVELS), dn, "dance.")
        e.need("category", lambda v: v in CATEGORIES, "|".join(CATEGORIES), dn, "dance.")
    op = e.need("options", lambda v: isinstance(v, dict), "an object")
    if isinstance(op, dict):
        e.need("avatars", lambda v: isinstance(v, bool), "true|false", op, "options.")
        e.need("splats", lambda v: isinstance(v, bool), "true|false", op, "options.")
    pb = e.need("publish", lambda v: isinstance(v, dict), "an object")
    if isinstance(pb, dict):
        e.need("headset", lambda v: isinstance(v, str) and bool(HEADSET_RE.match(v)), "^[a-z0-9][a-z0-9_-]{0,31}$", pb, "publish.")
        e.need("tier", lambda v: isinstance(v, str) and bool(TIER_RE.match(v)), "quest_<N>k", pb, "publish.")
    g = e.need("gpu", lambda v: isinstance(v, dict), "an object")
    if isinstance(g, dict):
        e.need("id", lambda v: v in GPU_TYPES, "an allowlisted GPU id", g, "gpu.")
        e.need("count", lambda v: _int(v) and 1 <= v <= MAX_GPUS, f"1..{MAX_GPUS}", g, "gpu.")
    lim = e.need("limits", lambda v: isinstance(v, dict), "an object")
    if isinstance(lim, dict):
        mm = e.need("max_minutes", lambda v: _num(v) and 0 < v <= MAX_HOURS * 60, f"0 < min <= {MAX_HOURS * 60}", lim, "limits.")
        mu = e.need("max_usd", lambda v: _num(v) and 0 < v <= MAX_USD_PER_JOB, f"0 < $ <= {MAX_USD_PER_JOB}", lim, "limits.")
        ph = e.need("price_hr", lambda v: _num(v) and 0 < v <= 50, "0 < $/h <= 50", lim, "limits.")
        hc = e.need("hard_ceil", _int, "unix seconds", lim, "limits.")
        cr = d.get("created")
        if all(_num(x) for x in (mm, mu, ph, hc, cr)) and _int(cr):
            # the phone computes it from the create time (a little after `created`, the spec is written just before it):
            # never past created + 6 h + 10 min, with an hour of slack for a slow create / retries
            latest = cr + MAX_HOURS * 3600 + 600 + 3600
            if hc <= cr:
                e.err("limits.hard_ceil: before the job was created")
            elif hc > latest:
                e.err("limits.hard_ceil: past the 6 h job ceiling")
    return e.errs


# ------------------------------------------------------------------------------------------------ status.json

def validate_status(d) -> list[str]:
    e = _E(d)
    if not isinstance(d, dict):
        return ["not an object"]
    e.need("schema", lambda v: v == STATUS_SCHEMA, STATUS_SCHEMA)
    e.need("job_id", lambda v: isinstance(v, str) and bool(JOB_ID_RE.match(v)), "a job id")
    st = e.need("state", lambda v: v in STATES, "|".join(STATES))
    reason = d.get("reason")
    if st in ("failed", "cancelled"):
        if not is_reason(reason):
            e.err(f"reason: one of {', '.join(REASONS)} or step:<name> when {st}")
        e.need("message", lambda v: isinstance(v, str) and v.strip() != "" and "\n" not in v, "one line", d)
    elif reason is not None:
        e.err("reason: null unless failed / cancelled")
    e.need("step", lambda v: v is None or v in STEP_NAMES, "a step name or null")
    steps = e.need("steps", lambda v: isinstance(v, list), "a list")
    if isinstance(steps, list):
        for i, s in enumerate(steps):
            p = f"steps[{i}]."
            if not isinstance(s, dict):
                e.err(f"steps[{i}] not an object")
                continue
            e.need("name", lambda v: v in STEP_NAMES, "a step name", s, p)
            e.need("state", lambda v: v in STEP_STATES, "|".join(STEP_STATES), s, p)
            e.opt("started", _num, "unix seconds", s, p)
            e.opt("ended", _num, "unix seconds", s, p)
            e.opt("progress", lambda v: _num(v) and 0 <= v <= 1, "0..1", s, p)
            e.opt("eta_s", lambda v: _num(v) and v >= 0, ">= 0", s, p)
    e.need("progress", lambda v: _num(v) and 0 <= v <= 1, "0..1")
    e.need("eta_s", lambda v: v is None or (_num(v) and v >= 0), ">= 0 or null")
    e.need("pod_id", lambda v: v is None or isinstance(v, str), "a pod id or null")
    e.need("gpu", lambda v: v is None or isinstance(v, str), "a GPU label or null")
    e.need("gpu_count", lambda v: v is None or (_int(v) and 0 <= v <= MAX_GPUS), f"0..{MAX_GPUS}")
    e.need("price_hr", lambda v: v is None or (_num(v) and v >= 0), ">= 0")
    e.need("started", _num, "unix seconds")
    e.need("heartbeat", _num, "unix seconds")
    e.need("hard_ceil", lambda v: v is None or _num(v), "unix seconds")
    e.need("cost_usd", lambda v: _num(v) and v >= 0, ">= 0")
    e.need("log_tail", lambda v: isinstance(v, list) and len(v) <= 60 and all(isinstance(x, str) for x in v), "<= 60 lines")
    res = e.need("result", lambda v: v is None or isinstance(v, dict), "an object or null")
    if st == "done" and not isinstance(res, dict):
        e.err("result: the result.json object when done")
    return e.errs


# ------------------------------------------------------------------------------------------------ result.json

def validate_result(d) -> list[str]:
    e = _E(d)
    if not isinstance(d, dict):
        return ["not an object"]
    e.need("schema", lambda v: v == RESULT_SCHEMA, RESULT_SCHEMA)
    e.need("job_id", lambda v: isinstance(v, str) and bool(JOB_ID_RE.match(v)), "a job id")
    cid = e.need("class_id", lambda v: isinstance(v, str) and bool(CLASS_RE.match(v)), "[a-z0-9_-]{1,64}")
    ver = e.need("version", lambda v: isinstance(v, str) and bool(VERSION_RE.match(v)), "12 lowercase hex")
    tier = e.need("tier", lambda v: isinstance(v, str) and bool(TIER_RE.match(v)), "quest_<N>k")
    e.need("manifest_key", lambda v: v == f"hm/shelf/classes/{cid}/{tier}/{ver}/manifest.json",
           "hm/shelf/classes/<class_id>/<tier>/<version>/manifest.json")
    e.need("manifest_sha256", lambda v: isinstance(v, str) and bool(SHA_RE.match(v)), "64 lowercase hex")
    e.need("bytes", lambda v: _int(v) and v > 0, "> 0")
    e.need("title", lambda v: isinstance(v, str), "a string")
    e.need("subtitle", lambda v: isinstance(v, str), "a string")
    e.need("capture", lambda v: isinstance(v, str) and v != "", "the capture name")
    e.need("warnings", lambda v: isinstance(v, list) and all(isinstance(x, str) for x in v), "a list of strings")
    return e.errs


def entry_doc(result: dict, created: int) -> dict:
    """entry.json beside the manifest: the catalog fields (section 9.6)."""
    return {k: result[k] for k in ("class_id", "version", "title", "subtitle", "capture", "bytes", "manifest_sha256", "tier")} | {
        "created": int(created)}


def validate_entry(d) -> list[str]:
    e = _E(d)
    if not isinstance(d, dict):
        return ["not an object"]
    for k, ok in (("class_id", lambda v: isinstance(v, str) and bool(CLASS_RE.match(v))),
                  ("version", lambda v: isinstance(v, str) and bool(VERSION_RE.match(v))),
                  ("title", lambda v: isinstance(v, str)), ("subtitle", lambda v: isinstance(v, str)),
                  ("capture", _str), ("bytes", lambda v: _int(v) and v > 0),
                  ("manifest_sha256", lambda v: isinstance(v, str) and bool(SHA_RE.match(v))),
                  ("tier", lambda v: isinstance(v, str) and bool(TIER_RE.match(v))), ("created", _int)):
        e.need(k, ok, "see PHONE_CLOUD_JOBS.md 9.6")
    return e.errs


def _check(what: str, errs: list[str]) -> None:
    if errs:
        raise SchemaError(what, errs)


def check_deploy(d) -> dict:
    _check("CURRENT.json", validate_deploy(d))
    return d


def check_spec(d) -> dict:
    _check("spec.json", validate_spec(d))
    return d


def check_status(d) -> dict:
    _check("status.json", validate_status(d))
    return d


def check_result(d) -> dict:
    _check("result.json", validate_result(d))
    return d


# ------------------------------------------------------------------------------------------------ builders

def gpu_allowlist(prices: dict | None = None) -> list[dict]:
    """The five types, ordered as the phone tries them: the router's speed-first score (cloud/base.py: cost + 20 $/h of
    waiting) for one hour of 4090 work at `prices` ($/h, EU-RO-1 Secure; a type with no price keeps its catalogue rank)."""
    from ..cloud import catalog
    tv = 20.0
    rows = []
    for gid, label in GPU_TYPES.items():
        vram, _cc, speed = catalog.GPUS[gid]
        rows.append({"id": gid, "label": label, "speed": float(speed), "max_count": MAX_GPUS, "vram_gb": float(vram)})
    p = prices or {}

    def score(r):
        hours = 1.0 / r["speed"]
        price = p.get(r["id"])
        return (0 if price else 1, (float(price) * hours + tv * hours) if price else -r["speed"])
    return sorted(rows, key=score)


def deploy_doc(deploy_id: str, created: int, code_key: str, image: str, env: dict, prices: dict | None = None,
               estimate: dict | None = None) -> dict:
    return {"schema": DEPLOY_SCHEMA, "deploy_id": deploy_id, "created": int(created), "code_key": code_key, "image": image,
            "entry": list(ENTRY), "mount": MOUNT, "data_center": DATA_CENTER, "volume_id": VOLUME_ID, "disk_gb": 80,
            "min_cuda": "12.4", "env": {n: {"key": env[n]["key"], "sha256": env[n]["sha256"]} for n in ENV_NAMES},
            "gpu_allowlist": gpu_allowlist(prices),
            "estimate": estimate or {"fixed_min": 30, "gpu_min_per_video_s": 1.3, "chunk_s": CHUNK_S, "splat_min": 45,
                                     "avatars_min": 12},
            "limits": {"max_gpus": MAX_GPUS, "max_hours": MAX_HOURS, "max_usd_per_job": MAX_USD_PER_JOB}}


def status_doc(job_id: str, state: str, started: float, heartbeat: float, *, reason: str | None = None,
               message: str | None = None, step: str | None = None, steps: list | None = None, progress: float = 0.0,
               eta_s: float | None = None, pod_id: str | None = None, gpu: str | None = None, gpu_count: int | None = None,
               price_hr: float | None = None, hard_ceil: float | None = None, cost_usd: float = 0.0,
               log_tail: list | None = None, result: dict | None = None) -> dict:
    from .status import scrub
    d = {"schema": STATUS_SCHEMA, "job_id": job_id, "state": state, "reason": reason, "step": step, "steps": steps or [],
         "progress": round(min(1.0, max(0.0, float(progress))), 4), "eta_s": None if eta_s is None else int(max(0, eta_s)),
         "pod_id": pod_id, "gpu": gpu, "gpu_count": gpu_count, "price_hr": price_hr, "started": int(started),
         "heartbeat": int(heartbeat), "hard_ceil": None if hard_ceil is None else int(hard_ceil),
         "cost_usd": round(max(0.0, float(cost_usd)), 4),
         "log_tail": [scrub(x) for x in list(log_tail or [])[-60:]], "result": result}
    if message is not None or state in ("failed", "cancelled"):
        d["message"] = scrub(" ".join(str(message or reason or state).split()))[:300]
    return d


def result_doc(job_id: str, class_id: str, version: str, tier: str, manifest_sha256: str, nbytes: int, title: str,
               subtitle: str, capture: str, warnings: list[str]) -> dict:
    from .status import scrub
    return {"schema": RESULT_SCHEMA, "job_id": job_id, "class_id": class_id, "version": version, "tier": tier,
            "manifest_key": f"hm/shelf/classes/{class_id}/{tier}/{version}/manifest.json",
            "manifest_sha256": manifest_sha256, "bytes": int(nbytes), "title": title, "subtitle": subtitle,
            "capture": capture, "warnings": [scrub(w) for w in warnings]}


# ------------------------------------------------------------------------------------------------ fixtures

FIXTURES_DIR = Path(__file__).resolve().parents[2] / "tests" / "fixtures" / "cloudjob"
_H = "0123456789abcdef" * 4


def fixture_set() -> dict[str, dict]:
    """name -> document. valid_* validate, invalid_* each break exactly the rule their name says."""
    jid = "j20261126-140501-3fa2"
    dep = deploy_doc("d20261126-120000", 1795000000, "3c1f0a9b2e7d",
                     "runpod/pytorch:2.4.0-py3.11-cuda12.4.1-devel-ubuntu22.04",
                     {n: {"key": f"hm/env/cloudjob-{n}-3c1f0a9b2e7d.tar", "sha256": _H} for n in ENV_NAMES})
    spec = {"schema": SPEC_SCHEMA, "job_id": jid, "created": 1795010000, "created_by": "classcap/1.4.0",
            "deploy_id": "d20261126-120000", "code_key": "3c1f0a9b2e7d", "route": "mono", "take": "ph-20261126-a3f2",
            "title": "Zouk lesson", "subtitle": "optional",
            "inputs": [{"key": f"hm/jobs/{jid}/in/IMG_0412.MOV", "name": "IMG_0412.MOV", "bytes": 1234, "sha256": _H}],
            "dancers": {"lead": {"name": "lead", "stature_m": 1.80}, "follow": {"name": "follow", "stature_m": 1.65}},
            "dance": {"level": "intermediate", "category": "lesson"}, "options": {"avatars": True, "splats": True},
            "publish": {"headset": "quest3", "tier": "quest_10k"}, "gpu": {"id": "NVIDIA GeForce RTX 4090", "count": 1},
            "limits": {"max_minutes": 90, "max_usd": 2.5, "price_hr": 0.89, "hard_ceil": 1795016000}}
    steps = [{"name": "intake", "state": "ok", "started": 1795010100, "ended": 1795010110},
             {"name": "beats", "state": "ok", "started": 1795010110, "ended": 1795010140},
             {"name": "fits", "state": "running", "started": 1795010500, "progress": 0.42, "eta_s": 900}]
    running = status_doc(jid, "running", 1795010100, 1795011000, step="fits", steps=steps, progress=0.55, eta_s=1500,
                         pod_id="abc123xyz", gpu="RTX 4090", gpu_count=1, price_hr=0.89, hard_ceil=1795016000, cost_usd=0.22,
                         log_tail=["[mono_route 14:01:02] fits: chunk g0000 front ...", "Iter. 120 of 500"])
    res = result_doc(jid, "ph_20261126_a3f2", "4ae5f763e6d2", "quest_10k", _H, 812345678, "Zouk lesson", "optional",
                     "Mono_Ph20261126A3f2", ["no splats: the splat step failed (mesh avatars)"])
    done = status_doc(jid, "done", 1795010100, 1795013000, step="publish", steps=steps[:2], progress=1.0, eta_s=0,
                      pod_id="abc123xyz", gpu="RTX 4090", gpu_count=1, price_hr=0.89, hard_ceil=1795016000, cost_usd=0.72,
                      result=res)
    failed = status_doc(jid, "failed", 1795010100, 1795011200, reason="step:people", message="people: rc=1: no couple found",
                        step="people", steps=steps[:2], progress=0.3, pod_id="abc123xyz", gpu="RTX 4090", gpu_count=1,
                        price_hr=0.89, hard_ceil=1795016000, cost_usd=0.3)
    cancelled = status_doc(jid, "cancelled", 1795010100, 1795010700, reason="cancel", message="cancelled from the phone",
                           step="camera", progress=0.1, pod_id="abc123xyz", gpu="RTX 4090", gpu_count=1, price_hr=0.89,
                           hard_ceil=1795016000, cost_usd=0.15)
    entry = entry_doc(res, 1795013000)

    def mut(doc, fn):
        d = json.loads(json.dumps(doc))
        fn(d)
        return d
    fx = {"valid_current": dep, "valid_spec": spec, "valid_status_running": running, "valid_status_done": done,
          "valid_status_failed": failed, "valid_status_cancelled": cancelled, "valid_result": res, "valid_entry": entry}
    fx.update({
        "invalid_current_gpu_not_allowlisted": mut(dep, lambda d: d["gpu_allowlist"].__setitem__(
            -1, {"id": "NVIDIA GeForce RTX 5090", "label": "RTX 5090", "speed": 1.5, "max_count": 4, "vram_gb": 32})),
        "invalid_current_max_count_5": mut(dep, lambda d: d["gpu_allowlist"][0].update(max_count=5)),
        "invalid_current_limits_over_ceiling": mut(dep, lambda d: d["limits"].update(max_usd_per_job=20)),
        "invalid_current_env_missing_lhmpp": mut(dep, lambda d: d["env"].pop("lhmpp")),
        "invalid_spec_route_multi": mut(spec, lambda d: d.update(route="multi")),
        "invalid_spec_two_inputs": mut(spec, lambda d: d["inputs"].append(dict(d["inputs"][0], name="B.MOV",
                                                                               key=f"hm/jobs/{jid}/in/B.MOV"))),
        "invalid_spec_job_id": mut(spec, lambda d: d.update(job_id="j2026-11-26-3fa2")),
        "invalid_spec_take_uppercase": mut(spec, lambda d: d.update(take="Ph-Lesson")),
        "invalid_spec_stature_low": mut(spec, lambda d: d["dancers"]["follow"].update(stature_m=1.1)),
        "invalid_spec_level": mut(spec, lambda d: d["dance"].update(level="expert")),
        "invalid_spec_category": mut(spec, lambda d: d["dance"].update(category="social")),
        "invalid_spec_headset": mut(spec, lambda d: d["publish"].update(headset="Quest 3")),
        "invalid_spec_gpu_count_5": mut(spec, lambda d: d["gpu"].update(count=5)),
        "invalid_spec_input_key_outside_job": mut(spec, lambda d: d["inputs"][0].update(key="hm/jobs/other/in/IMG_0412.MOV")),
        "invalid_status_state": mut(running, lambda d: d.update(state="queued")),
        "invalid_status_failed_without_reason": mut(failed, lambda d: d.update(reason=None)),
        "invalid_status_reason_unknown": mut(failed, lambda d: d.update(reason="oops")),
        "invalid_status_log_tail_61": mut(running, lambda d: d.update(log_tail=["x"] * 61)),
        "invalid_status_done_without_result": mut(done, lambda d: d.update(result=None)),
        "invalid_result_manifest_key": mut(res, lambda d: d.update(manifest_key="hm/shelf/manifest.json")),
        "invalid_result_version": mut(res, lambda d: d.update(
            version="XYZ", manifest_key=f"hm/shelf/classes/{d['class_id']}/{d['tier']}/XYZ/manifest.json")),
    })
    return fx


VALIDATORS = {"current": validate_deploy, "spec": validate_spec, "status": validate_status, "result": validate_result,
              "entry": validate_entry}


def fixture_kind(name: str) -> str:
    return name.split("_")[1]


def write_fixtures(out: Path | None = None) -> list[Path]:
    out = Path(out or FIXTURES_DIR)
    out.mkdir(parents=True, exist_ok=True)
    written = []
    for name, doc in fixture_set().items():
        p = out / f"{name}.json"
        p.write_text(json.dumps(doc, indent=1, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
        written.append(p)
    return written
