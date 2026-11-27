"""Cost-aware routing: price a job at every provider / GPU / location, pick the cheapest feasible one, explain why.

    from dancecap.cloud import CloudJob, router
    job = CloudJob("e5-sam31", est_minutes=25, min_vram_gb=20, min_cc=8.0, cache_keys=["env/e5-sam31.tar"])
    plan = router.plan(job)                      # every offer, ranked; plan.choice = the default
    print(router.explain(plan))
    with router.session(job) as s:               # cheapest first, the next one when a provider can't deliver
        s.put(...); s.run("bash $HM_WORK/install.sh && ..."); s.get(...)

Override: provider="runpod" | "colab" (or env DANCECAP_CLOUD_PROVIDER), gpu="..." to pin a GPU / accelerator.
Default policy (owner 2026-11-27): Google AI Pro (Colab) primary, Runpod secondary fallback (`prefer_primary_provider = True`),
with speed-first ranking (`time_value_usd_per_hr = 20`) inside each provider, and every feasible offer tried in turn when
a provider cannot deliver. Within each provider, a job with `cache_keys` prefers offers on a persistent cache (Colab Drive
cache / Runpod hm-farm network volume; owner rule 2026-11-26: "use persistent volumes when dealing with these cloud models")
before fresh-disk ones; then marginal cash cost (+ `time_value_usd_per_hr` x hours), then Colab units, then minutes.
Colab units are prepaid by the AI Pro subscription, so any feasible Colab offer ($0 marginal cash) is tried before Runpod
(including `max_cc=9.0` jobs where Colab A100/L4 run while Blackwell G4 is excluded); Runpod kicks in automatically when
Colab is out of units, unavailable, >12 h, or `interruptible_ok=False` (or when `prefer_primary_provider=False`).
"""
from __future__ import annotations

import contextlib
import os
from dataclasses import dataclass, field

from .base import CloudJob, Offer, ProviderUnavailable, load_config


@dataclass
class Plan:
    job: CloudJob
    offers: list[Offer]                       # feasible first, by score
    choice: Offer | None
    forced: str | None = None
    time_value: float = 0.0
    notes: list[str] = field(default_factory=list)


def make_providers(cfg: dict, names: list[str] | None = None) -> dict:
    from .colab_provider import ColabProvider
    from .runpod_provider import RunpodProvider
    table = {"runpod": RunpodProvider, "colab": ColabProvider}
    return {n: table[n](cfg) for n in (names or cfg["providers"]) if n in table}


def tier(job: CloudJob, o: Offer) -> int:
    """0 = preferred. A job with cache_keys prefers a persistent cache (it warms for the next run); without keys, no tier."""
    return 1 if job.cache_keys and not o.persistent else 0


def plan(job: CloudJob, provider: str | None = None, gpu: str | None = None, cfg: dict | None = None,
         providers: dict | None = None) -> Plan:
    cfg = cfg or load_config()
    forced = provider or os.environ.get("DANCECAP_CLOUD_PROVIDER") or None
    if forced == "auto":
        forced = None
    provs = providers if providers is not None else make_providers(cfg)
    offers: list[Offer] = []
    notes = []
    for name, p in provs.items():
        try:
            offers += p.offers(job)
        except Exception as e:  # noqa: BLE001 - one provider failing must not hide the others
            offers.append(Offer(name, "-", "-", 0, 0, 0, feasible=False, why=f"error: {str(e)[:120]}"))
    if forced:
        for o in offers:
            if o.provider != forced and o.feasible:
                o.feasible, o.why = False, f"override: provider={forced}"
    if gpu:
        for o in offers:
            if o.feasible and o.gpu != gpu:
                o.feasible, o.why = False, f"override: gpu={gpu}"
    tv = float(cfg.get("time_value_usd_per_hr") or 0)
    prefer_primary = bool(cfg.get("prefer_primary_provider", True)) and not forced
    order = {n: i for i, n in enumerate(cfg["providers"])}
    offers.sort(key=lambda o: (not o.feasible, order.get(o.provider, 9) if prefer_primary else 0,
                               tier(job, o), *o.score(tv), order.get(o.provider, 9)))
    choice = offers[0] if offers and offers[0].feasible else None
    if choice is None:
        notes.append("no feasible offer: " + "; ".join(sorted({f"{o.provider}: {o.why}" for o in offers}))[:400])
    return Plan(job, offers, choice, forced, tv, notes)


def explain(p: Plan, top: int = 12) -> str:
    j = p.job
    lines = [f"job {j.name}: ~{j.est_minutes:g} min on a 4090, >= {j.min_vram_gb:g} GB, sm >= {j.min_cc:g}"
             + (f" (<= {j.max_cc:g})" if j.max_cc else "") + (f", cache {', '.join(j.cache_keys)}" if j.cache_keys else "")]
    lines.append(f"{'':2}{'provider':8} {'location':22} {'gpu':30} {'price':>9} {'min':>6} {'$':>7} {'units':>6}  note")
    shown = [o for o in p.offers if o.feasible][:top] + [o for o in p.offers if not o.feasible][:max(0, top // 2)]
    for o in shown:
        mark = "->" if o is p.choice else ("  " if o.feasible else "x ")
        price = f"{o.price_per_hr:.2f}u/h" if o.provider == "colab" else f"${o.price_per_hr:.2f}/h"
        lines.append(f"{mark}{o.provider:8} {o.location[:22]:22} {o.gpu.replace('NVIDIA ', '')[:30]:30} {price:>9} "
                     f"{o.minutes:6.1f} {o.cost_usd:7.2f} {o.units:6.1f}  {o.why}")
    hidden = len(p.offers) - len(shown)
    if hidden > 0:
        lines.append(f"  (+{hidden} more offers)")
    if p.choice:
        c = p.choice
        cheapest_paid = next((o for o in p.offers if o.feasible and o.provider != "colab"), None)
        why = f"default: {c.provider} {c.gpu.replace('NVIDIA ', '')} @ {c.location}: ${c.cost_usd:.2f}, ~{c.minutes:.0f} min"
        if c.provider == "colab":
            why += f", {c.units:.1f} prepaid units of {c.extra.get('balance')}"
            if cheapest_paid:
                why += (f" (cheapest paid option: {cheapest_paid.provider} {cheapest_paid.gpu.replace('NVIDIA ', '')} "
                        f"${cheapest_paid.cost_usd:.2f}, ~{cheapest_paid.minutes:.0f} min)")
        if j.cache_keys and c.persistent:
            why += " [persistent cache preferred]"
        elif j.cache_keys:
            why += " [no persistent-cache offer feasible: fresh disk, nothing cached]"
        if p.forced:
            why += f" [forced provider={p.forced}]"
        if p.time_value:
            why += f" [time valued at ${p.time_value:g}/h]"
        lines.append(why)
    lines += p.notes
    return "\n".join(lines)


@contextlib.contextmanager
def session(job: CloudJob, provider: str | None = None, gpu: str | None = None, cfg: dict | None = None,
            providers: dict | None = None, max_tries: int | None = None, echo=print):
    """Open a session at the best-ranked feasible offer; on ProviderUnavailable (no GPU assigned, no stock, runner gone)
    the next offer is tried, down the whole ranked list by default (cfg "max_tries", 0 = all). Errors raised inside the
    `with` body are not retried."""
    cfg = cfg or load_config()
    if max_tries is None:
        max_tries = int(cfg.get("max_tries") or 0) or 10_000
    provs = providers if providers is not None else make_providers(cfg)
    p = plan(job, provider, gpu, cfg, provs)
    echo(explain(p))
    tried = []
    for o in [o for o in p.offers if o.feasible][:max_tries]:
        cm = provs[o.provider].session(job, o)
        try:
            s = cm.__enter__()
        except ProviderUnavailable as e:
            tried.append(f"{o.provider}/{o.gpu}: {e}")
            echo(f"[cloud] {o.provider} {o.gpu} unavailable, next offer: {str(e)[:160]}")
            continue
        s.offer = o
        exc = (None, None, None)
        try:
            yield s
        except BaseException as e:
            exc = (type(e), e, e.__traceback__)
            if not cm.__exit__(*exc):
                raise
        else:
            cm.__exit__(*exc)
        return
    raise ProviderUnavailable("no offer could be started: " + " | ".join(tried or p.notes or ["no feasible offer"]))
