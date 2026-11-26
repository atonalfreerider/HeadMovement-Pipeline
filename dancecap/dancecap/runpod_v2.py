"""Runpod REST v1 <-> v2 translation (pure functions, no I/O). REST v1 (rest.runpod.io/v1) was retired in November 2026
and runpodctl 2.15's pod commands went with it; dancecap's callers still speak the v1 / runpodctl -o json shapes, so
remote.rest() and remote._ctl() translate at the edge with the tables below (docs/RUNPOD_REST_V2.md has the full mapping).

Every translation is ADDITIVE on the way back: a v2 record keeps its own keys and gains the v1 names, so a reader of
either shape works, and a record that is already v1-shaped passes through unchanged."""
from __future__ import annotations

import base64
import hashlib
import ipaddress
import re

# ------------------------------------------------------------------------------------------------ create body (v1 -> v2)
# v1 key -> v2 dotted path; None = no v2 field (dropped). Keys handled structurally below are not listed here:
# gpuTypeIds / cpuFlavorIds (one id per create), computeType (chooses gpu{} or cpu{}), vcpuCount (cpu{} only),
# networkVolumeId / volumeMountPath / volumeInGb (mounts{}), dockerStartCmd (cmd[] or args).
CREATE_V1_TO_V2 = {
    "name": "name", "imageName": "image", "cloudType": "cloud", "containerDiskInGb": "disk",
    "dataCenterIds": "dataCenterIds", "ports": "ports", "env": "env", "templateId": "templateId",
    "dockerArgs": "args", "dockerEntrypoint": "entrypoint",
    "gpuCount": "gpu.count", "minRAMPerGPU": "gpu.minRamPerGpu", "minVCPUPerGPU": "gpu.minVcpuCountPerGpu",
    "allowedCudaVersions": "gpu.allowedCudaVersions", "minCudaVersion": "gpu.minCudaVersion",
    "startSsh": "startSsh", "startJupyter": "startJupyter", "globalNetworking": "globalNetworking",
    # no v2 field: a community pod gets ssh.direct only when its host has a public IP (the caller checks ssh.direct and
    # moves on), and v2 has no spot pods
    "supportPublicIp": None, "interruptible": None, "computeType": None,
}
# v2-only keys a caller may already send; they pass through untouched
_V2_CREATE_KEYS = {"image", "cloud", "disk", "gpu", "cpu", "mounts", "cmd", "entrypoint", "args", "queue", "registry"}

# ------------------------------------------------------------------------------------------------ pod record (v2 -> v1)
# v1 key -> v2 dotted path(s), first non-None wins. desiredStatus, runtime ports, publicIp/portMappings are structural.
POD_V2_TO_V1 = {
    "costPerHr": ("cost",), "imageName": ("image",), "containerDiskInGb": ("disk",), "cloudType": ("cloud",),
    "gpuTypeId": ("gpu.id",), "gpuCount": ("gpu.count",),
    "vcpuCount": ("gpu.vcpuCount", "cpu.vcpuCount"), "memoryInGb": ("gpu.memory", "cpu.memory"),
    "cpuFlavorId": ("cpu.id",), "lastStartedAt": ("startedAt",), "uptimeSeconds": ("runtime.uptime",),
    "dockerArgs": ("args",), "templateId": ("template",),
    "networkVolumeId": ("mounts.network.0.volumeId",),
    "volumeMountPath": ("mounts.network.0.path", "mounts.persistent.path"),
    "volumeInGb": ("mounts.persistent.size",),
}
# v2 status -> v1 desiredStatus (runpodctl v3 maps the same way: a pod on its way up is "RUNNING")
STATUS_V2_TO_V1 = {"PROVISIONING": "RUNNING", "STARTING": "RUNNING", "RUNNING": "RUNNING",
                   "EXITED": "EXITED", "TERMINATED": "TERMINATED", "ERROR": "ERROR"}

# ------------------------------------------------------------------------------------------------ GPU catalog (v2 -> runpodctl 2.15)
GPU_V2_TO_V1 = {
    "gpuId": ("id",), "displayName": ("name",), "memoryInGb": ("memory",),
    "secureCloud": ("secure",), "communityCloud": ("community",),
    "securePricePerHr": ("price.secure",), "communityPricePerHr": ("price.community",),
}

SSH_KEY_RE = re.compile(r"^(ssh|ecdsa|sk)-\S+ \S+( .*)?$")   # what PUT /v2/account/ssh-keys accepts per entry


def dig(d, path: str):
    """d["a"]["b"][0]... along a dotted path; None when any step is missing."""
    cur = d
    for part in path.split("."):
        if isinstance(cur, list):
            try:
                cur = cur[int(part)]
            except (ValueError, IndexError):
                return None
        elif isinstance(cur, dict):
            cur = cur.get(part)
        else:
            return None
        if cur is None:
            return None
    return cur


def _put(d: dict, path: str, value) -> None:
    parts = path.split(".")
    for p in parts[:-1]:
        d = d.setdefault(p, {})
    d[parts[-1]] = value


def _first(d: dict, paths: tuple[str, ...]):
    for p in paths:
        v = dig(d, p)
        if v is not None:
            return v
    return None


def is_v1_create(body: dict | None) -> bool:
    return isinstance(body, dict) and any(k in body for k in ("imageName", "computeType", "gpuTypeIds", "cpuFlavorIds",
                                                              "cloudType", "containerDiskInGb", "networkVolumeId"))


def create_body(v1: dict) -> dict:
    """A v1 POST /pods body -> the v2 CreatePodRequest. Raises ValueError for a body v2 cannot express."""
    out: dict = {}
    for k, v in v1.items():
        if k in CREATE_V1_TO_V2:
            if CREATE_V1_TO_V2[k] and v is not None:
                _put(out, CREATE_V1_TO_V2[k], v)
        elif k in _V2_CREATE_KEYS:
            if isinstance(v, dict) and isinstance(out.get(k), dict):
                out[k].update(v)
            else:
                out[k] = v
    is_cpu = str(v1.get("computeType") or "").upper() == "CPU" or bool(v1.get("cpuFlavorIds")) or "cpu" in v1
    if is_cpu:
        flavors = v1.get("cpuFlavorIds") or []
        cpu = out.setdefault("cpu", {})
        if flavors:
            cpu.setdefault("id", flavors[0])   # one flavor per create in v2
        if v1.get("vcpuCount") is not None:
            cpu.setdefault("vcpuCount", int(v1["vcpuCount"]))
        for k in [k for k in out.get("gpu", {}) if k != "id"]:   # per-GPU host minimums mean nothing on a CPU pod
            out["gpu"].pop(k)
        if not out.get("gpu"):
            out.pop("gpu", None)
    else:
        ids = v1.get("gpuTypeIds") or []
        gpu = out.setdefault("gpu", {})
        if ids:
            gpu.setdefault("id", ids[0])       # one GPU type per create in v2 (dancecap always sends one)
        gpu.setdefault("count", 1)
        if not gpu.get("id"):
            raise ValueError("v2 create needs a GPU type (gpuTypeIds) or a CPU flavor (cpuFlavorIds)")
    start = v1.get("dockerStartCmd")
    if start:
        if isinstance(start, (list, tuple)):
            out["cmd"] = [str(x) for x in start]
        else:
            out["args"] = str(start)
    mounts = out.setdefault("mounts", {})
    if v1.get("networkVolumeId"):
        mounts["network"] = [{"volumeId": v1["networkVolumeId"], "path": v1.get("volumeMountPath") or "/workspace"}]
    elif float(v1.get("volumeInGb") or 0) > 0:
        mounts["persistent"] = {"size": max(10, int(v1["volumeInGb"])), "path": v1.get("volumeMountPath") or "/workspace"}
    if not mounts:
        out.pop("mounts")
    if isinstance(out.get("env"), list):   # v1 also took [{key, value}]
        out["env"] = {e["key"]: e["value"] for e in out["env"] if isinstance(e, dict) and "key" in e}
    # v1 always injected the account's PUBLIC_KEY; v2 does so only with startSsh (default false), and without it the pod
    # has no authorized key at all even though ssh.direct is reported. Every dancecap pod is driven over ssh/scp.
    out.setdefault("startSsh", True)
    return out


_NOT_PUBLIC = [ipaddress.ip_network(n) for n in ("10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16", "100.64.0.0/10",
                                                   "127.0.0.0/8", "169.254.0.0/16")]


def _private_ip(ip) -> bool:
    """RFC 1918, carrier-grade NAT (Runpod's internal 100.64/10), loopback and link-local: not a direct-ssh address."""
    try:
        a = ipaddress.ip_address(str(ip))
    except ValueError:
        return True
    return any(a in n for n in _NOT_PUBLIC if n.version == a.version)


def pod(p):
    """A v2 Pod (or a v1 one) -> the same dict with the v1 / runpodctl names added. Non-dicts pass through."""
    if not isinstance(p, dict):
        return p
    out = dict(p)
    for k, paths in POD_V2_TO_V1.items():
        if out.get(k) is None:
            v = _first(p, paths)
            if v is not None:
                out[k] = v
    st = str(p.get("status") or "").upper()
    if out.get("desiredStatus") is None and st:
        out["desiredStatus"] = STATUS_V2_TO_V1.get(st, st)
    rt = p.get("runtime")
    if isinstance(rt, dict):
        rt = dict(rt)
        if rt.get("uptime") is not None:
            rt.setdefault("uptimeInSeconds", rt["uptime"])
        ports = []
        for x in rt.get("ports") or []:
            if isinstance(x, dict):
                x = dict(x)
                if "private" in x:
                    x.setdefault("privatePort", x["private"])
                if "public" in x:
                    x.setdefault("publicPort", x["public"])
                if "isIpPublic" not in x and "private" in x:
                    x["isIpPublic"] = bool(x.get("public")) and bool(x.get("ip")) and not _private_ip(x.get("ip"))
            ports.append(x)
        if rt.get("ports") is not None:
            rt["ports"] = ports
        out["runtime"] = rt
    direct = dig(p, "ssh.direct")
    if isinstance(direct, dict) and direct.get("host") and direct.get("port"):
        out.setdefault("publicIp", direct["host"])
        out.setdefault("portMappings", {"22": int(direct["port"])})
    return out


def _stock(level) -> str | None:
    """v2 availability HIGH/MEDIUM/LOW/NONE -> runpodctl's High/Medium/Low (None for no stock)."""
    s = str(level or "").upper()
    return s.title() if s in ("HIGH", "MEDIUM", "LOW") else None


def gpu(g):
    """A v2 catalog GPU -> the same dict with runpodctl 2.15 `gpu list` names added."""
    if not isinstance(g, dict):
        return g
    out = dict(g)
    for k, paths in GPU_V2_TO_V1.items():
        if out.get(k) is None:
            v = _first(g, paths)
            if v is not None:
                out[k] = v
    if "availability" in g:
        out.setdefault("stockStatus", _stock(g.get("availability")))
        out.setdefault("available", _stock(g.get("availability")) is not None)
    if "dataCenters" in g and "dataCenterAvailability" not in g:
        out["dataCenterAvailability"] = [{"dataCenterId": d.get("id"), "stockStatus": _stock(d.get("availability")) or "none"}
                                         for d in g.get("dataCenters") or [] if isinstance(d, dict)]
    return out


def user(balance: dict | None, limits: dict | None) -> dict:
    """/v2/billing/balance + /v2/account/limits -> runpodctl `user`'s {clientBalance, currentSpendPerHr, spendLimit}."""
    out: dict = {}
    if isinstance(balance, dict):
        if balance.get("balanceAmount") is not None:
            out["clientBalance"] = balance["balanceAmount"]
        if balance.get("billingMode"):
            out["billingMode"] = balance["billingMode"]
    if isinstance(limits, dict):
        for k, path in (("currentSpendPerHr", "spendRate.current"), ("spendLimit", "spendRate.limit")):
            v = dig(limits, path)
            if v is not None:
                out[k] = v
    return out


def ssh_key_row(line: str) -> dict:
    """One authorized_keys line -> runpodctl `ssh list-keys`' {name, type, key, fingerprint}."""
    parts = str(line).strip().split(None, 2)
    row = {"type": parts[0] if parts else "", "key": parts[1] if len(parts) > 1 else "",
           "name": parts[2] if len(parts) > 2 else "", "line": str(line).strip()}
    try:
        digest = hashlib.sha256(base64.b64decode(row["key"])).digest()
        row["fingerprint"] = "SHA256:" + base64.b64encode(digest).decode().rstrip("=")
    except (ValueError, TypeError):
        row["fingerprint"] = ""
    return row


def network_volume(v):
    """v2 NetworkVolume -> plus the v1 name dataCenterId."""
    if not isinstance(v, dict):
        return v
    out = dict(v)
    if out.get("dataCenterId") is None and v.get("dataCenter") is not None:
        out["dataCenterId"] = v["dataCenter"]
    return out
