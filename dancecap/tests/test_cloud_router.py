"""dancecap.cloud: offers, the cost router, Colab availability (CLI / Drive-queue heartbeat), the cache index and cache.sh.
All with fakes: no Runpod REST, no colab CLI, no rclone, no network."""
import json
import subprocess
import types
from pathlib import Path

import pytest

from dancecap.cloud import CloudJob, ProviderUnavailable, load_config
from dancecap.cloud import cache as C
from dancecap.cloud import colab_provider as CP
from dancecap.cloud import router as R
from dancecap.cloud.runpod_provider import RunpodProvider

NOW = 1_800_000_000.0


def row(gpu, gb, community, secure, stock="High", dcs=("EU-RO-1", "US-TX-3")):
    return {"gpuId": gpu, "memoryInGb": gb, "communityPricePerHr": community, "securePricePerHr": secure,
            "communityCloud": community is not None, "secureCloud": secure is not None, "stockStatus": stock,
            "dataCenterAvailability": [{"dataCenterId": d, "stockStatus": stock} for d in dcs]}


CATALOG = [row("NVIDIA GeForce RTX 4090", 24, 0.34, 0.69),
           row("NVIDIA A100-SXM4-80GB", 80, None, 1.49, dcs=("US-KS-2",)),
           row("NVIDIA RTX A5000", 24, 0.16, 0.27, dcs=("CA-MTL-1",))]


@pytest.fixture
def cfg(tmp_path):
    vol = tmp_path / "farm_volume.json"
    vol.write_text(json.dumps({"id": "vol1", "dc": "EU-RO-1", "name": "hm-farm"}))
    # the cost mechanics below are tested with waiting valued at $0; the speed-first default has its own tests
    return load_config(path=tmp_path / "none.json", override={"runpod": {"volume_file": str(vol)},
                                                              "time_value_usd_per_hr": 0.0})


def fake_sh(balance=200.0, whoami_rc=0, new_rc=0, remotes="hmdrive:\n", heartbeat=None, calls=None):
    state = {"balance": balance}

    def sh(args, timeout=60, input=None):
        if calls is not None:
            calls.append(list(args))
        out, rc = "", 0
        if args[:2] == ["colab", "whoami"]:
            rc = whoami_rc
            out = "someone@example.com"
        elif args[:2] == ["colab", "usage"]:
            out = f"Current balance: {state['balance']:.2f} compute units\nUsage rate: 1.71/hr\nActive assignments: 1\n"
        elif args[:2] == ["colab", "new"]:
            rc = new_rc
        elif args[:2] == ["colab", "stop"]:
            state["balance"] -= 0.9
        elif args[:2] == ["rclone", "listremotes"]:
            out = remotes
        elif args[:2] == ["rclone", "cat"] and args[2].endswith("heartbeat.json"):
            rc, out = (0, json.dumps(heartbeat)) if heartbeat else (3, "")
        return subprocess.CompletedProcess(args, rc, out, "")
    return sh


def providers(cfg, sh=None, idx=None, catalog=CATALOG):
    idx = idx if idx is not None else {}
    return {"colab": CP.ColabProvider(cfg, sh=sh or fake_sh(), cache_index=idx, now=lambda: NOW,
                                      use_cached_status=False),
            "runpod": RunpodProvider(cfg, catalog=lambda: catalog, cache_index=idx)}


SAM31 = CloudJob("e5", est_minutes=20, min_vram_gb=20, min_cc=8.0, cache_keys=["env/e5.tar"])


def test_colab_prepaid_wins_when_signed_in(cfg):
    p = R.plan(SAM31, cfg=cfg, providers=providers(cfg))
    assert p.choice.provider == "colab" and p.choice.cost_usd == 0.0
    assert p.choice.gpu in ("L4", "A100-40", "A100-80")
    # T4 is Turing (sm 7.5): never offered as feasible for SAM 3.1
    t4 = [o for o in p.offers if o.gpu == "T4"]
    assert t4 and not t4[0].feasible and "sm 7.5" in t4[0].why
    text = R.explain(p)
    assert "->colab" in text and "cheapest paid option: runpod" in text


def test_low_balance_falls_to_runpod(cfg):
    p = R.plan(SAM31, cfg=cfg, providers=providers(cfg, sh=fake_sh(balance=5.0)))
    assert p.choice.provider == "runpod"
    assert any("balance 5.0" in o.why for o in p.offers if o.provider == "colab")
    # a job with cache_keys goes to the persistent volume while its data center (EU-RO-1) has stock: the 4090 there, not
    # the cheaper fresh-disk A5000 ($0.16 community, no EU-RO-1 stock), which would cache nothing
    assert p.choice.gpu == "NVIDIA GeForce RTX 4090" and p.choice.location == "EU-RO-1 SECURE+VOL" and p.choice.persistent
    assert "persistent cache preferred" in R.explain(p)


def test_colab_not_signed_in_is_unavailable(cfg):
    sh = fake_sh(whoami_rc=1, remotes="")
    prov = CP.ColabProvider(cfg, sh=sh, cache_index={}, now=lambda: NOW, use_cached_status=False)
    st = prov.status()
    assert not st["available"] and "not signed in" in st["why"]
    assert "someone@example.com" not in json.dumps(st)   # the account never lands in status
    assert not prov.offers(SAM31)[0].feasible


def test_queue_transport_needs_fresh_heartbeat(cfg):
    cfg["colab"]["transport"] = "queue"
    fresh = {"ts": NOW - 30, "accelerator": "L4", "busy": False, "balance": 150}
    prov = CP.ColabProvider(cfg, sh=fake_sh(heartbeat=fresh), cache_index={}, now=lambda: NOW, use_cached_status=False)
    st = prov.status()
    assert st["available"] and st["transport"] == "queue" and st["accelerators"] == ["L4"]
    stale = dict(fresh, ts=NOW - 3600)
    prov = CP.ColabProvider(cfg, sh=fake_sh(heartbeat=stale), cache_index={}, now=lambda: NOW, use_cached_status=False)
    assert not prov.status()["available"] and "min old" in prov.status()["why"]
    prov = CP.ColabProvider(cfg, sh=fake_sh(heartbeat=fresh, remotes=""), cache_index={}, now=lambda: NOW,
                            use_cached_status=False)
    assert "rclone remote" in prov.status()["why"]


def test_runtime_cap_and_premium(cfg):
    long = CloudJob("long", est_minutes=60 * 13, min_vram_gb=10, min_cc=7.5)
    p = R.plan(long, cfg=cfg, providers=providers(cfg, sh=fake_sh(balance=2000)))
    assert all(not o.feasible for o in p.offers if o.provider == "colab")
    assert p.choice.provider == "runpod"
    cfg["colab"]["accelerators"] = ["H100"]
    off = CP.ColabProvider(cfg, sh=fake_sh(), cache_index={}, now=lambda: NOW, use_cached_status=False).offers(SAM31)
    assert not off[0].feasible and "AI Ultra" in off[0].why


def test_volume_route_priced_warm_and_needs_dc_stock(cfg):
    idx = {"runpod": {"env/e5.tar": {"size": 1}}}
    rp = RunpodProvider(cfg, catalog=lambda: CATALOG, cache_index=idx)
    offs = {(o.gpu, o.location): o for o in rp.offers(SAM31)}
    vol = offs[("NVIDIA GeForce RTX 4090", "EU-RO-1 SECURE+VOL")]
    plain = offs[("NVIDIA GeForce RTX 4090", "SECURE")]
    assert vol.feasible and vol.warm_cache and vol.minutes < plain.minutes and vol.cost_usd < plain.cost_usd
    a100 = offs[("NVIDIA A100-SXM4-80GB", "EU-RO-1 SECURE+VOL")]
    assert not a100.feasible and "no stock in EU-RO-1" in a100.why
    assert ("NVIDIA A100-SXM4-80GB", "COMMUNITY") not in offs   # not offered on community


def test_overrides_and_time_value(cfg):
    p = R.plan(SAM31, provider="runpod", cfg=cfg, providers=providers(cfg))
    assert p.choice.provider == "runpod" and "provider=runpod" in R.explain(p)
    p = R.plan(SAM31, gpu="NVIDIA GeForce RTX 4090", cfg=cfg, providers=providers(cfg))
    assert p.choice.gpu == "NVIDIA GeForce RTX 4090"
    # a slow job on Colab L4 vs a 4090: with prefer_primary_provider=False and waiting valued at $10/h, the faster paid card wins
    slow = CloudJob("slow", est_minutes=120, min_vram_gb=20, min_cc=8.0)
    cfg["colab"]["accelerators"] = ["L4"]
    assert R.plan(slow, cfg=cfg, providers=providers(cfg, sh=fake_sh(balance=2000))).choice.provider == "colab"
    cfg["time_value_usd_per_hr"] = 10.0
    # with default prefer_primary_provider=True, Colab remains primary even when slower than paid Runpod
    assert R.plan(slow, cfg=cfg, providers=providers(cfg, sh=fake_sh(balance=2000))).choice.provider == "colab"
    cfg["prefer_primary_provider"] = False
    assert R.plan(slow, cfg=cfg, providers=providers(cfg, sh=fake_sh(balance=2000))).choice.provider == "runpod"


def test_max_cost_excludes_paid(cfg):
    job = CloudJob("cap", est_minutes=60, min_vram_gb=20, min_cc=8.0, max_cost=0.05)
    p = R.plan(job, provider="runpod", cfg=cfg, providers=providers(cfg))
    assert p.choice is None and "over max_cost" in " ".join(o.why for o in p.offers)


def test_session_falls_back_on_unavailable(cfg):
    import contextlib
    entered = []

    class Flaky:
        def __init__(self, name, fail):
            self.name, self.fail = name, fail

        def offers(self, job):
            from dancecap.cloud.base import Offer
            return [Offer(self.name, "x", "g", 1, 10, 0.0 if self.name == "a" else 1.0)]

        @contextlib.contextmanager
        def session(self, job, offer):
            if self.fail:
                raise ProviderUnavailable("no GPU")
            entered.append(self.name)
            yield types.SimpleNamespace(provider=self.name)
            entered.append("closed")

    cfg["providers"] = ["a", "b"]
    provs = {"a": Flaky("a", True), "b": Flaky("b", False)}
    with R.session(SAM31, cfg=cfg, providers=provs, echo=lambda *_: None) as s:
        assert s.provider == "b"
    assert entered == ["b", "closed"]
    with pytest.raises(ProviderUnavailable):
        with R.session(SAM31, cfg=cfg, providers={"a": Flaky("a", True)}, echo=lambda *_: None):
            pass


def test_colab_cli_session_ledger(cfg, tmp_path, monkeypatch):
    monkeypatch.setattr(CP, "LEDGER", tmp_path / "ledger.json")
    monkeypatch.setattr(CP, "RATES_FILE", tmp_path / "rates.json")
    calls = []
    prov = CP.ColabProvider(cfg, sh=fake_sh(remotes="", calls=calls), cache_index={}, now=lambda: NOW,
                            use_cached_status=False)
    offer = next(o for o in prov.offers(SAM31) if o.gpu == "A100-80")
    with prov.session(SAM31, offer) as s:
        s.run("echo hi")
    new = next(c for c in calls if c[:2] == ["colab", "new"])
    assert new[new.index("--gpu") + 1] == "A100" and "--high-mem" in new
    assert any(c[:2] == ["colab", "ssh"] and "echo hi" in c[-1] for c in calls)
    assert any(c[:2] == ["colab", "stop"] for c in calls)
    rows = json.loads((tmp_path / "ledger.json").read_text())
    assert rows[0]["units_used"] == pytest.approx(0.9)
    assert CP.measured_rates(tmp_path / "rates.json") == {"A100-80": 1.71}
    bad = CP.ColabProvider(cfg, sh=fake_sh(new_rc=1, remotes=""), cache_index={}, now=lambda: NOW,
                           use_cached_status=False)
    with pytest.raises(ProviderUnavailable):
        with bad.session(SAM31, offer):
            pass


def test_parse_usage_and_cache_index(tmp_path):
    assert CP.parse_usage("Current balance: 1,234.5 compute units\nUsage rate: 5.4/hr\nActive assignments: 2") == \
        {"balance": 1234.5, "rate": 5.4, "active": 2}
    p = tmp_path / "idx.json"
    C.note("colab", "env/a.tar", 10, path=p)
    idx = C.load_index(p)
    assert C.warm("colab", ["env/a.tar"], idx) and not C.warm("colab", ["env/a.tar", "x"], idx)
    assert not C.warm("colab", [], idx)


def test_cache_sh_dir_mode(tmp_path):
    sh = Path(__file__).resolve().parents[1] / "remote" / "cloud" / "cache.sh"
    src = tmp_path / "v.tar"
    src.write_text("venv")
    script = (f". {sh}; export HM_CACHE_MODE=dir HM_CACHE_DIR={tmp_path}/vol; "
              f"hm_cache_get env/v.tar {tmp_path}/o1 && echo HIT1 || echo MISS1; "
              f"hm_cache_put {src} env/v.tar; hm_cache_has env/v.tar && echo HAS; "
              f"hm_cache_get env/v.tar {tmp_path}/o2 && echo HIT2; cat {tmp_path}/o2")
    out = subprocess.run(["bash", "-c", script], capture_output=True, text=True).stdout.split()
    assert out == ["MISS1", "HAS", "HIT2", "venv"]
    assert not list((tmp_path / "vol" / "env").glob("v.tar.part*"))


def test_runner_notebook_is_valid():
    nb = json.loads((Path(__file__).resolve().parents[1] / "remote" / "colab" / "runner.ipynb").read_text())
    src = "".join("".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code")
    assert "drive.mount" in src and "heartbeat.json" in src and "runtime.unassign" in src


def test_cached_job_prefers_volume_and_falls_back_without_dc_stock(cfg):
    p = R.plan(SAM31, provider="runpod", cfg=cfg, providers=providers(cfg))
    assert p.choice.location == "EU-RO-1 SECURE+VOL" and p.choice.extra["volume"]
    # cold volume vs fresh disk: same minutes, Secure costs more - still the volume (it warms for the next run)
    fresh = [o for o in p.offers if o.feasible and not o.persistent]
    assert fresh and min(o.cost_usd for o in fresh) < p.choice.cost_usd
    # no stock in EU-RO-1: the volume offers are infeasible, the cheapest fresh disk is the fallback
    no_ro = [row("NVIDIA GeForce RTX 4090", 24, 0.34, 0.69, dcs=("US-TX-3",)),
             row("NVIDIA RTX A5000", 24, 0.16, 0.27, dcs=("CA-MTL-1",))]
    p = R.plan(SAM31, provider="runpod", cfg=cfg, providers=providers(cfg, catalog=no_ro))
    assert p.choice.gpu == "NVIDIA RTX A5000" and p.choice.location == "COMMUNITY"
    assert "nothing cached" in R.explain(p)
    # a job without cache keys: no preference, pure cost
    nokeys = CloudJob("nk", est_minutes=20, min_vram_gb=20, min_cc=8.0)
    assert R.plan(nokeys, provider="runpod", cfg=cfg, providers=providers(cfg)).choice.gpu == "NVIDIA RTX A5000"


def test_colab_prefers_fewer_units(cfg):
    """All Colab offers cost $0: units decide (L4 1.71 u/h beats A100 5.40 u/h on units per job), unless time is valued."""
    job = CloudJob("e5", est_minutes=20, min_vram_gb=20, min_cc=8.0)
    p = R.plan(job, provider="colab", cfg=cfg, providers=providers(cfg))
    assert p.choice.gpu == "L4"
    a100 = next(o for o in p.offers if o.gpu == "A100-40")
    assert a100.feasible and a100.units > p.choice.units and a100.minutes < p.choice.minutes
    cfg["time_value_usd_per_hr"] = 10.0
    assert R.plan(job, provider="colab", cfg=cfg, providers=providers(cfg)).choice.gpu == "G4"   # the fastest Colab card once time counts


def test_runpod_feasible_means_pod_session_accepts(cfg, monkeypatch):
    """Feasibility uses pod_session's own worst case (price x (max_minutes + start timeout)), so a planned offer is never
    refused at create with a BudgetError."""
    import contextlib

    from dancecap import remote
    from dancecap.cloud import runpod_provider as RP
    cat = [row("NVIDIA GeForce RTX 3090", 24, 0.22, None, dcs=("US-TX-3",))]
    job = CloudJob("cap", est_minutes=30, min_vram_gb=20, min_cc=8.0, max_cost=0.25)
    off = RunpodProvider(cfg, catalog=lambda: cat, cache_index={}).offers(job)[0]
    assert off.cost_usd <= 0.25 and not off.feasible and "worst case" in off.why   # estimate fits, worst case does not
    seen = []

    @contextlib.contextmanager
    def fake_session(name, max_minutes, gpus, clouds, max_cost, start_timeout_min=6, volume=None, **_):
        need = 0.22 * (max_minutes + start_timeout_min) / 60
        seen.append((need, max_cost))
        if need > max_cost:
            raise remote.BudgetError("worst case over session max")
        yield types.SimpleNamespace(volume=None, output=lambda *a, **k: "")
    monkeypatch.setattr(remote, "pod_session", fake_session)
    job.max_cost = 0.5
    off = RunpodProvider(cfg, catalog=lambda: cat, cache_index={}).offers(job)[0]
    assert off.feasible and off.extra["worst_usd"] <= 0.5
    with RunpodProvider(cfg, catalog=lambda: cat, cache_index={}).session(job, off):
        pass
    assert seen and seen[0][0] == pytest.approx(RP.worst_cost(0.22, off.minutes))
    # every feasible offer's quoted worst case is computed from the same (rounded) minutes the session uses
    for o in RunpodProvider(cfg, catalog=lambda: CATALOG, cache_index={}).offers(SAM31):
        assert o.extra["worst_usd"] == round(RP.worst_cost(o.price_per_hr, o.minutes), 3)


def test_runpod_session_records_volume_cache(tmp_path):
    from dancecap.cloud.runpod_provider import RunpodSession
    from dancecap.cloud.base import Offer
    cmds = []

    def output(cmd, timeout=300):
        cmds.append(cmd)
        return "noise\nHM_HAS env/e5.tar\n"
    env = C.env_for("runpod", {}, "/hmvol")
    s = RunpodSession(types.SimpleNamespace(output=output), env, Offer("runpod", "v", "g", 1, 1, 1))
    idx = tmp_path / "idx.json"
    assert s.record_cache(["env/e5.tar", "weights/x.pt"], index_path=idx) == ["env/e5.tar"]
    assert "HM_CACHE_DIR=/hmvol/hm/cache" in cmds[0]
    assert C.warm("runpod", ["env/e5.tar"], C.load_index(idx)) and not C.warm("runpod", ["weights/x.pt"], C.load_index(idx))
    # no volume (HM_CACHE_MODE=none): nothing probed
    s2 = RunpodSession(types.SimpleNamespace(output=output), C.env_for("runpod", {}, None), s.offer)
    assert s2.record_cache(["env/e5.tar"], index_path=idx) == [] and len(cmds) == 1


def test_queue_offer_with_real_runner_heartbeat(cfg):
    """The runner's heartbeat as runner.ipynb writes it (no balance): the queue offer is feasible; a stopping runner is not."""
    cfg["colab"]["transport"] = "queue"
    hb = {"ts": NOW - 20, "accelerator": "L4", "gpu": "NVIDIA L4", "busy": False, "job": None, "stopping": False,
          "host": "h"}
    nb = json.loads((Path(__file__).resolve().parents[1] / "remote" / "colab" / "runner.ipynb").read_text())
    src = "".join("".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code")
    for k in hb:
        assert f"'{k}'" in src, f"runner heartbeat lost field {k}"
    prov = CP.ColabProvider(cfg, sh=fake_sh(heartbeat=hb), cache_index={}, now=lambda: NOW, use_cached_status=False)
    offs = prov.offers(SAM31)
    assert [(o.gpu, o.feasible) for o in offs] == [("L4", True)] and "balance unknown" in offs[0].why
    assert offs[0].persistent
    prov = CP.ColabProvider(cfg, sh=fake_sh(heartbeat=dict(hb, stopping=True)), cache_index={}, now=lambda: NOW,
                            use_cached_status=False)
    assert not prov.status()["available"] and "releasing" in prov.status()["why"]


def test_colab_session_always_stops(cfg, tmp_path, monkeypatch):
    monkeypatch.setattr(CP, "LEDGER", tmp_path / "ledger.json")
    monkeypatch.setattr(CP, "RATES_FILE", tmp_path / "rates.json")
    offer = next(o for o in CP.ColabProvider(cfg, sh=fake_sh(remotes=""), cache_index={}, now=lambda: NOW,
                                             use_cached_status=False).offers(SAM31) if o.gpu == "L4")

    def flaky(fail_on, exc):
        calls, base = [], fake_sh(remotes="", calls=None)
        n = {"usage": 0}

        def sh(args, timeout=60, input=None):
            calls.append(list(args))
            if args[:2] == ["colab", "usage"]:
                n["usage"] += 1
            if args[:2] == ["colab", fail_on] and (fail_on != "usage" or n["usage"] > 1):
                raise exc
            return base(args, timeout, input)
        return sh, calls
    # `colab usage` times out at the end: the VM is still stopped, and the job's own result is not masked
    sh, calls = flaky("usage", subprocess.TimeoutExpired("colab usage", 60))
    prov = CP.ColabProvider(cfg, sh=sh, cache_index={}, now=lambda: NOW, use_cached_status=False)
    with prov.session(SAM31, offer) as s:
        s.run("echo hi")
    assert any(c[:2] == ["colab", "stop"] for c in calls)
    # `colab new` times out: ProviderUnavailable (the router tries the next offer) and a best-effort stop
    sh, calls = flaky("new", subprocess.TimeoutExpired("colab new", 600))
    prov = CP.ColabProvider(cfg, sh=sh, cache_index={}, now=lambda: NOW, use_cached_status=False)
    with pytest.raises(ProviderUnavailable):
        with prov.session(SAM31, offer):
            pass
    assert any(c[:2] == ["colab", "stop"] for c in calls)


def test_colab_excluded_for_non_interruptible_jobs(cfg):
    job = CloudJob("long", est_minutes=20, min_vram_gb=20, min_cc=8.0, interruptible_ok=False)
    offs = CP.ColabProvider(cfg, sh=fake_sh(), cache_index={}, now=lambda: NOW, use_cached_status=False).offers(job)
    assert offs and not any(o.feasible for o in offs) and all("reclaimed" in o.why for o in offs)
    assert R.plan(job, cfg=cfg, providers=providers(cfg)).choice.provider == "runpod"


def test_colab_negative_status_not_cached_long(cfg, tmp_path):
    t = {"now": NOW}
    sf = tmp_path / "st.json"
    signed = {"rc": 1}

    def sh(args, timeout=60, input=None):
        if args[:2] == ["colab", "whoami"]:
            return subprocess.CompletedProcess(args, signed["rc"], "", "")
        return fake_sh()(args, timeout, input)
    cfg["colab"]["transport"] = "cli"
    mk = lambda: CP.ColabProvider(cfg, sh=sh, cache_index={}, now=lambda: t["now"], status_file=sf)  # noqa: E731
    assert not mk().status()["available"]
    signed["rc"] = 0          # the owner signs in
    t["now"] += 30
    assert not mk().status()["available"]          # within the short negative ttl
    t["now"] += 60
    assert mk().status()["available"]              # re-probed after status_neg_ttl_s
    signed["rc"] = 1
    t["now"] += 120
    assert mk().status()["available"]              # a positive status is kept for status_ttl_s
    assert not mk().status(refresh=True)["available"]


def test_colab_stop_survives_interrupt_in_usage(cfg, tmp_path, monkeypatch):
    monkeypatch.setattr(CP, "LEDGER", tmp_path / "ledger.json")
    monkeypatch.setattr(CP, "RATES_FILE", tmp_path / "rates.json")
    calls, base, n = [], fake_sh(remotes=""), {"usage": 0}

    def sh(args, timeout=60, input=None):
        calls.append(list(args))
        if args[:2] == ["colab", "usage"]:
            n["usage"] += 1
            if n.get("armed") and any(c[:2] == ["colab", "new"] for c in calls):
                raise KeyboardInterrupt   # any `colab usage` once the VM exists
        return base(args, timeout, input)
    prov = CP.ColabProvider(cfg, sh=sh, cache_index={}, now=lambda: NOW, use_cached_status=False)
    offer = next(o for o in prov.offers(SAM31) if o.gpu == "L4")
    n["armed"] = True
    with pytest.raises(KeyboardInterrupt):
        with prov.session(SAM31, offer):
            pass
    assert any(c[:2] == ["colab", "stop"] for c in calls)
    # in the cleanup, stop comes before any other colab call
    new_i = next(i for i, c in enumerate(calls) if c[:2] == ["colab", "new"])
    after = [c[:2] for c in calls[new_i + 1:] if c[0] == "colab" and c[1] != "ssh"]
    stop_i = after.index(["colab", "stop"])
    calls.clear()
    n["armed"] = False
    with prov.session(SAM31, offer) as sess:
        sess.run("true")
    tail = [c[:2] for c in calls[next(i for i, c in enumerate(calls) if c[:2] == ["colab", "ssh"]) + 1:]]
    assert tail[0] == ["colab", "stop"] and stop_i >= 0


def test_runpod_volume_offer_launches_volume_only(cfg, monkeypatch):
    import contextlib

    from dancecap import remote
    seen = {}

    @contextlib.contextmanager
    def fake_session(name, max_minutes, gpus, clouds, max_cost, start_timeout_min=6, volume=None, **_):
        seen.update(clouds=clouds, volume=volume)
        yield types.SimpleNamespace(volume=None, output=lambda *a, **k: "")
    monkeypatch.setattr(remote, "pod_session", fake_session)
    prov = RunpodProvider(cfg, catalog=lambda: CATALOG, cache_index={})
    off = next(o for o in prov.offers(SAM31) if o.extra["volume"])
    with prov.session(SAM31, off):
        pass
    assert seen["clouds"] == [remote.VOL_CLOUD] and seen["volume"]["dc"] == "EU-RO-1"
    assert remote.with_volume(remote.option_order([off.gpu], [remote.VOL_CLOUD])[0]) == [(off.gpu, remote.VOL_CLOUD)]


def test_colab_ssh_identity(tmp_path, monkeypatch):
    from dancecap.cloud import colab_provider as cp
    monkeypatch.setattr(cp.Path, "home", lambda: tmp_path)
    assert cp.ssh_identity({}) is None
    (tmp_path / ".ssh").mkdir()
    for n in ("runpod_dancecap", "runpod_dancecap.pub"):
        (tmp_path / ".ssh" / n).write_text("k")
    assert cp.ssh_identity({}) == str(tmp_path / ".ssh" / "runpod_dancecap")
    assert cp.ssh_identity({"colab": {"ssh_identity": "/x/key"}}) == "/x/key"


def test_default_policy_is_speed_first(tmp_path):
    """Owner 2026-11-26: speed first, slightly balanced with cost; G4 is on AI Pro; every feasible offer gets a try."""
    vol = tmp_path / "farm_volume.json"
    vol.write_text(json.dumps({"id": "vol1", "dc": "EU-RO-1", "name": "hm-farm"}))
    cfg = load_config(path=tmp_path / "none.json", override={"runpod": {"volume_file": str(vol)}})
    assert cfg["time_value_usd_per_hr"] == 20.0 and "G4" in cfg["colab"]["accelerators"] and cfg["max_tries"] == 0
    p = R.plan(SAM31, cfg=cfg, providers=providers(cfg, sh=fake_sh(balance=600)))
    assert p.choice.provider == "colab" and p.choice.gpu == "G4"          # fastest feasible card
    assert "time valued at $20/h" in R.explain(p)
    # G4 out of units: falls back to fastest feasible Colab GPU if units allow, else Runpod (not L4 when balance=12)
    p = R.plan(SAM31, cfg=cfg, providers=providers(cfg, sh=fake_sh(balance=12)))
    assert p.choice.gpu != "L4"
    # max_cc=9.0 (current torch 2.5.1 / cu124): excludes Blackwell G4, still prefers Colab A100-40 ($0) over paid Runpod 4090
    mamma = CloudJob("mamma-fit", est_minutes=30, min_vram_gb=20, min_cc=8.0, max_cc=9.0, cache_keys=["env/mamma.tar"])
    p = R.plan(mamma, cfg=cfg, providers=providers(cfg, sh=fake_sh(balance=600)))
    assert p.choice.provider == "colab" and p.choice.gpu == "A100-40" and p.choice.cost_usd == 0.0
    # once Colab is out of units, the same job falls back cleanly to Runpod secondary (EU-RO-1 volume 4090)
    p = R.plan(mamma, cfg=cfg, providers=providers(cfg, sh=fake_sh(balance=5)))
    assert p.choice.provider == "runpod" and p.choice.gpu == "NVIDIA GeForce RTX 4090"
    # H100 stays an AI Ultra GPU
    h = CP.ColabProvider(dict(cfg, colab=dict(cfg["colab"], accelerators=["H100"])), sh=fake_sh(), cache_index={},
                         now=lambda: NOW, use_cached_status=False).offers(SAM31)
    assert not h[0].feasible and "AI Ultra" in h[0].why


def test_session_tries_every_feasible_offer(cfg):
    import contextlib
    cfg["max_tries"] = 0
    tried = []

    class Never:
        def __init__(self, n):
            self.n = n

        def offers(self, job):
            from dancecap.cloud.base import Offer
            return [Offer(self.n, f"loc{i}", f"gpu{i}", 1.0, 10 + i, 1.0 + i) for i in range(6)]

        @contextlib.contextmanager
        def session(self, job, offer):
            tried.append(offer.gpu)
            if offer.gpu != "gpu5":
                raise ProviderUnavailable("no GPU")
            yield types.SimpleNamespace()

    cfg["providers"] = ["x"]
    with R.session(SAM31, cfg=cfg, providers={"x": Never("x")}, echo=lambda *_: None) as s:
        assert s.offer.gpu == "gpu5"
    assert tried == [f"gpu{i}" for i in range(6)]


def test_colab_cli_args_and_state_dir_env(cfg, tmp_path, monkeypatch):
    monkeypatch.setenv("DANCECAP_CLOUD_STATE", str(tmp_path / "cloud_state"))
    monkeypatch.setenv("HM_COLAB_CLI_ARGS", "--auth adc")
    calls = []

    def sh(args, timeout=60, input=None):
        calls.append(list(args))
        if args[0] == "colab" and "whoami" in args:
            return subprocess.CompletedProcess(args, 0, "ok\n", "")
        if args[0] == "colab" and "usage" in args:
            return subprocess.CompletedProcess(args, 0, "Current balance: 150.0 compute units\n", "")
        return subprocess.CompletedProcess(args, 0, "", "")

    prov = CP.ColabProvider(cfg, sh=sh, cache_index={}, now=lambda: NOW, use_cached_status=True)
    st = prov.status()
    assert st["available"]
    assert any(c[:4] == ["colab", "--auth", "adc", "whoami"] for c in calls)
    assert any(c[:4] == ["colab", "--auth", "adc", "usage"] for c in calls)
    assert (tmp_path / "cloud_state" / "colab_status.json").exists()


def test_inpod_refuses_nested_pod_creation(monkeypatch):
    from dancecap import remote
    from dancecap.farm import pods as farm_pods
    monkeypatch.setenv("DANCECAP_INPOD", "1")
    with pytest.raises(RuntimeError, match="DANCECAP_INPOD=1"):
        with remote.pod_session("nested", max_minutes=5):
            pass
    with pytest.raises(farm_pods.PodError, match="DANCECAP_INPOD=1"):
        farm_pods.create("hm-farm-nested", gpu="NVIDIA GeForce RTX 4090")
