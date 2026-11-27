"""Runpod as a cloud provider: live prices and stock from the v2 GPU catalog (remote.gpu_list), the hm-farm network volume
as the persistent cache (its data center only, Secure Cloud only), sessions through remote.pod_session (budget ledger,
kill switch, always deleted). Nothing here creates a pod except RunpodProvider.session."""
from __future__ import annotations

import contextlib
import json
from pathlib import Path

from . import cache as C
from .base import CloudJob, Offer, ProviderUnavailable, transfer_minutes
from .catalog import GPUS, speed

NAME = "runpod"
START_TIMEOUT_MIN = 6.0     # remote.pod_session's start_timeout_min default (its worst case adds it to max_minutes)


def session_minutes(minutes: float) -> float:
    """The max_minutes a session asks pod_session for (kill-switch horizon): the estimate with headroom."""
    return max(20.0, minutes * 1.5 + 10)


def worst_cost(price_per_hr: float, minutes: float) -> float:
    """pod_session's own budget test: price x (max_minutes + start timeout) - what the session cap must cover."""
    return price_per_hr * (session_minutes(minutes) + START_TIMEOUT_MIN) / 60.0


def load_volume(cfg: dict) -> dict | None:
    """{id, dc, mount} of the farm volume, or None without farm_volume.json."""
    p = Path(cfg["runpod"]["volume_file"])
    try:
        v = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return {"id": v["id"], "dc": v["dc"], "mount": cfg["runpod"].get("volume_mount") or "/hmvol", "name": v.get("name")}


def _stocked(row: dict) -> bool:
    return str(row.get("stockStatus") or "none").lower() not in ("none", "")


def _stock_in(row: dict, dc: str) -> bool:
    return any(d.get("dataCenterId") == dc and str(d.get("stockStatus") or "none").lower() not in ("none", "")
               for d in row.get("dataCenterAvailability") or [])


class RunpodProvider:
    name = NAME

    def __init__(self, cfg: dict, catalog=None, cache_index: dict | None = None):
        """catalog: a function returning the GPU rows (default remote.gpu_list, the live v2 catalog)."""
        self.cfg = cfg
        self._catalog = catalog
        self._idx = cache_index

    def rows(self) -> list[dict]:
        if self._catalog is not None:
            return list(self._catalog())
        from .. import remote
        return remote.gpu_list()

    def status(self) -> dict:
        try:
            rows = self.rows()
        except Exception as e:  # noqa: BLE001 - no key / network: the provider is just unavailable
            return {"available": False, "why": f"GPU catalog unreadable: {str(e)[:120]}"}
        return {"available": True, "gpus_listed": len(rows), "volume": load_volume(self.cfg)}

    def offers(self, job: CloudJob) -> list[Offer]:
        cfg, rp = self.cfg, self.cfg["runpod"]
        try:
            rows = {r.get("gpuId"): r for r in self.rows()}
        except Exception as e:  # noqa: BLE001
            return [Offer(NAME, "-", "-", 0, 0, 0, feasible=False, why=f"catalog unreadable: {str(e)[:100]}")]
        vol = load_volume(cfg)
        idx = self._idx if self._idx is not None else C.load_index()
        warm = C.warm(NAME, job.cache_keys, idx)
        xfer = transfer_minutes(job, cfg, NAME)
        out: list[Offer] = []
        for gpu, (gb, cc, _) in GPUS.items():
            row = rows.get(gpu)
            if row is None:
                continue
            gb = float(row.get("memoryInGb") or gb)
            bad = []
            if gb < job.min_vram_gb:
                bad.append(f"{gb:.0f} GB < {job.min_vram_gb:.0f} GB")
            if cc < job.min_cc or (job.max_cc is not None and cc > job.max_cc):
                bad.append(f"sm {cc} outside the job's range")
            compute = job.est_minutes / max(speed(gpu, cfg.get("speed")), 0.05)
            opts = []
            if vol and row.get("secureCloud", True) and row.get("securePricePerHr"):
                opts.append((f"{vol['dc']} SECURE+VOL", float(row["securePricePerHr"]), _stock_in(row, vol["dc"]), True))
            for cloud in rp["clouds"]:
                key = "communityPricePerHr" if cloud == "COMMUNITY" else "securePricePerHr"
                allowed = row.get("communityCloud" if cloud == "COMMUNITY" else "secureCloud", True)
                if allowed and row.get(key):
                    opts.append((cloud, float(row[key]), _stocked(row), False))
            for loc, price, stock, on_vol in opts:
                hot = on_vol and warm
                setup = job.setup_min_warm if hot else job.setup_min_cold
                # rounded here, as the Offer stores it: session() sizes pod_session from offer.minutes, so the worst case
                # tested below must come from the same number (an unrounded one could pass here and fail at create)
                minutes = round(rp["boot_min"] + setup + compute + (0.0 if on_vol and NAME in job.inputs_on else xfer), 1)
                cost = price * minutes / 60.0
                why = list(bad)
                if not stock:
                    why.append("no stock" + (f" in {vol['dc']}" if on_vol else ""))
                worst = worst_cost(price, minutes)
                if job.max_cost is not None and worst > job.max_cost:   # = the test pod_session applies at create
                    why.append(f"worst case ${worst:.2f} (est ${cost:.2f}) over max_cost ${job.max_cost:.2f}")
                out.append(Offer(NAME, loc, gpu, price, minutes, round(cost, 3), feasible=not why,
                                 why="; ".join(why) or ("volume cache warm" if hot else
                                                        "volume, cache cold (fills it)" if on_vol else
                                                        "fresh disk (nothing cached)" if job.cache_keys else "fresh disk"),
                                 warm_cache=hot, extra={"cloud": "SECURE" if on_vol else loc, "volume": on_vol,
                                                        "persistent": on_vol, "worst_usd": round(worst, 3)}))
        return out

    @contextlib.contextmanager
    def session(self, job: CloudJob, offer: Offer):
        """A pod for this offer (remote.pod_session: ledger, budget cap, kill switch, always deleted). Raises
        ProviderUnavailable when no pod could be created, so the router can try the next offer."""
        from .. import remote
        vol = load_volume(self.cfg) if offer.extra.get("volume") else None
        if offer.extra.get("volume") and not vol:
            raise ProviderUnavailable("runpod volume offer but farm_volume.json is gone")
        max_minutes = session_minutes(offer.minutes)
        max_cost = job.max_cost if job.max_cost is not None else \
            round(worst_cost(offer.price_per_hr, offer.minutes) + 0.5, 2)
        with contextlib.ExitStack() as stack:
            try:
                # a volume offer launches ONLY through the volume route (its data center, volume mounted), as quoted:
                # clouds=[VOL_CLOUD] keeps pod_session from falling back to a plain SECURE pod in any data center
                clouds = [remote.VOL_CLOUD] if vol else [offer.extra["cloud"]]
                pod = stack.enter_context(remote.pod_session(
                    f"cloud-{job.name}", max_minutes=max_minutes, gpus=[offer.gpu], clouds=clouds,
                    max_cost=max_cost, start_timeout_min=START_TIMEOUT_MIN,
                    volume={k: vol[k] for k in ("id", "dc", "mount")} if vol else None))
            except Exception as e:  # noqa: BLE001 - creation failed: nothing ran, the next offer may work
                raise ProviderUnavailable(f"runpod {offer.gpu} {offer.location}: {str(e)[:200]}") from e
            got_vol = getattr(pod, "volume", None)
            sess = RunpodSession(pod, C.env_for(NAME, self.cfg, got_vol["mount"] if got_vol else None), offer)
            try:
                yield sess
            finally:
                if got_vol:   # before the pod is deleted: the router prices the next run warm from this
                    sess.record_cache(job.cache_keys)


class RunpodSession:
    provider = NAME

    def __init__(self, pod, env: dict, offer: Offer):
        self.pod, self.env, self.offer = pod, env, offer
        self.workdir = "/workspace/job"

    def _wrap(self, cmd: str) -> str:
        exports = " ".join(f"{k}={v}" for k, v in self.env.items())
        return f"export {exports} HM_WORK={self.workdir}; mkdir -p {self.workdir}; {cmd}"

    def run(self, cmd: str, **kw) -> int:
        return self.pod.run(self._wrap(cmd), **kw)

    def put(self, local: Path, remote: str, **kw) -> None:
        self.pod.put(local, remote, **kw)

    def get(self, remote: str, local: Path, **kw) -> None:
        self.pod.get(remote, local, **kw)

    def put_secret(self, name: str, value: str) -> None:
        self.pod.put_secret(name, value)

    def record_cache(self, keys: list[str], index_path: Path | None = None) -> list[str]:
        """Which of `keys` the volume holds now (hm_cache_has semantics: a file under HM_CACHE_DIR) -> the local cache
        index (cache.note), so the next plan prices the volume warm. Best effort: never raises (runs in a finally)."""
        if not keys or self.env.get("HM_CACHE_MODE") != "dir":
            return []
        probe = "; ".join(f'[ -f "$HM_CACHE_DIR/{k}" ] && echo "HM_HAS {k}"' for k in keys) + "; true"
        try:
            out = self.pod.output(self._wrap(probe), timeout=120)
        except Exception as e:  # noqa: BLE001 - a dropped ssh must not mask the job's own result
            print(f"[cloud] cache index not refreshed: {str(e)[:120]}")
            return []
        have = [ln.split(" ", 1)[1].strip() for ln in (out or "").splitlines() if ln.startswith("HM_HAS ")]
        for k in have:
            if k in keys:
                C.note(NAME, k, path=index_path)
        return have
