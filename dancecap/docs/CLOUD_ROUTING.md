# Cloud routing: Runpod + Google Colab (AI Pro)

`dancecap/cloud/` prices every job at every place it can run, picks the cheapest feasible one by default, and explains
the choice. Providers: `runpod` (remote.pod_session + the hm-farm network volume) and `colab` (the owner's Google AI Pro
compute units). Nothing in `python -m dancecap.cloud status|plan` starts a pod or a VM.

```
python -m dancecap.cloud status                    # what is available (Colab signed in? balance? Drive cache?)
python -m dancecap.cloud plan e5-sam31             # ranked offers + the default
python -m dancecap.cloud plan e5-sam31 --provider runpod --gpu "NVIDIA GeForce RTX 4090"
python -m dancecap.cloud plan --minutes 90 --vram 20 --cc 8.0 --time-value 5
DANCECAP_CLOUD_PROVIDER=runpod ...                 # override for any driver that routes through router.session
```

## How a job is priced

* **Runpod**: live $/h and stock from the v2 GPU catalog, per GPU x {COMMUNITY, SECURE, EU-RO-1 SECURE+VOL}. The volume
  route needs stock in the volume's data center (EU-RO-1, Secure Cloud only); with a warm cache its setup is
  `setup_min_warm` instead of `setup_min_cold`. Minutes = boot + setup + compute / speed factor + transfer. A volume offer
  launches only through the volume route (`pod_session(clouds=["SECURE+VOL"])`: that data center, volume mounted), so
  the pod is the one quoted; without stock there it is unavailable and the router tries the next offer.
* **Colab**: compute units are prepaid by the subscription, so the marginal cost is $0 (`colab.unit_value_usd`) while the
  balance minus a 10-unit reserve covers the estimate (units = units/h x minutes). Infeasible when: no transport attached,
  balance too low, > 12 h, VRAM / compute capability out of range (T4 is Turing: never for SAM 3.1), or a premium GPU
  (H100) that AI Pro does not include, or the job sets `interruptible_ok=False` (AI Pro has no background execution: a
  Colab VM can be reclaimed mid-run). G4 (RTX PRO 6000 Blackwell, 96 GB) IS selectable on the owner's AI Pro account
  (runtime picker, 2026-11-26), as is A100 80 GB (High-RAM). A failed GPU assignment falls through to the next offer.
  Colab status is cached in `work/cloud/colab_status.json`: 10 min when available, 60 s when not (so signing in or
  starting the runner shows up on the next plan); `python -m dancecap.cloud status` always re-probes.
* Runpod feasibility under a job's `max_cost` uses `remote.pod_session`'s own worst case, price x (max_minutes + 6 min
  start timeout), with max_minutes = 1.5 x estimate + 10: an offer the plan calls feasible is never refused at create.
* Rank = (1) **primary provider first** (`prefer_primary_provider = true`, owner 2026-11-27: Google AI Pro Colab primary,
  Runpod secondary fallback when Colab is unavailable, out of units, > 12 h, or `interruptible_ok=False`); (2) inside each
  provider, for a job with `cache_keys`, offers on a persistent cache first (Colab Drive cache / EU-RO-1 volume route),
  fresh disks after them as fallback; (3) `$` + `time_value_usd_per_hr` x hours; (4) Colab units (fewer wins); (5) minutes.
  **Default policy**: Google AI Pro (Colab) primary, speed-first (`$20/h`) inside each provider so Colab G4 beats A100 beats
  L4, and `max_cc=9.0` jobs (current torch 2.5.1 / cu124) pick Colab A100-40 ($0 prepaid) ahead of Runpod 4090 instead of
  falling straight to paid Runpod. Set `"prefer_primary_provider": false` in `work/cloud/config.json` to let Runpod outrank
  slower Colab GPUs on wall-clock speed, or `"time_value_usd_per_hr": 0` (`--time-value 0`) for pure unit/cost ranking.
* **Availability:** `router.session` walks the whole ranked list (`max_tries` 0 = all): when the best offer cannot start
  (no GPU assigned, no stock, runner gone) the next one is tried, until one starts.

## Persistent volumes (owner rule 2026-11-26)

One cache layout (`cache/env/*.tar`, `cache/weights/...`, `cache/code/...`) on two backends, used through
`remote/cloud/cache.sh` (`hm_cache_get` / `hm_cache_put` / `hm_cache_has`):

| provider | backend | VM path |
|---|---|---|
| Runpod | network volume hm-farm (8ncxy247rb, EU-RO-1) at /hmvol | `/hmvol/hm/cache` (`HM_CACHE_MODE=dir`) |
| Colab CLI | Google Drive folder `hm-farm/` via rclone (no per-VM consent click) | `hmdrive:hm-farm/cache` (`HM_CACHE_MODE=rclone`) |
| Colab runner | the same Drive folder, mounted by the notebook | `/content/drive/MyDrive/hm-farm/cache` (`dir`) |

A job's install script restores its venv tar and checkpoints from the cache and pushes them back after a cold build.
`work/cloud/cache_index.json` tells the router which keys each backend holds: a Runpod volume session checks the job's
`cache_keys` on the volume before the pod is deleted and records them; `cache-refresh` lists Drive. A fresh-disk pod
gets `HM_CACHE_MODE=none` (nothing cached), which is why cached jobs prefer the volume.

## Colab transports

1. **cli** (preferred, headless after one sign-in): the official Google Colab CLI (`colab new --gpu L4|A100 [--high-mem]`,
   `colab ssh -- CMD`, `colab upload/download`, `colab usage`, `colab stop`). Every session records units before/after in
   `work/cloud/colab_ledger.json` and the measured units/h in `work/cloud/colab_rates.json`.
2. **queue** (fallback): `remote/colab/runner.ipynb`, opened by the owner in a browser tab. It mounts Drive, heartbeats,
   runs job specs from `hm-farm/colab/queue/`, writes `done/<id>.json`, and releases the GPU after 10 idle minutes.
   Colab counts as available only while the heartbeat is < 3 min old and not `stopping`. The heartbeat carries no
   compute-unit balance; a queue offer is still feasible (the runtime is already assigned), marked "balance unknown".
   CLI sessions always run `colab stop` first in their cleanup (bookkeeping after it; the live units/h is read right
   after the VM is assigned, not at the end), and a `colab new` that times out is stopped best-effort and reported as
   unavailable so the router moves on.

## One-time owner steps

1. `uv tool install google-colab-cli` (Python >= 3.12), then `colab whoami` and finish the copy-paste OAuth sign-in
   with the Google account that holds AI Pro. Check with `colab usage` (should show ~200 units).
2. `sudo apt install rclone` (or rclone.org), `rclone config` -> new remote **hmdrive**, type `drive`, scope `drive`
   (browser sign-in once). Optional: own OAuth client id for higher Drive quotas.
3. (queue fallback only) open `remote/colab/runner.ipynb` in Colab, add `HF_TOKEN` in the Secrets panel, Run all.

Sources (checked 2026-11-26): AI Pro = 200 units/month (one.google.com/about/google-ai-plans); Colab in AI plans,
background execution + premium GPUs for Ultra (developers.googleblog.com/colab-is-now-part-of-your-google-ai-plan,
2026-09-22); Colab CLI (github.com/googlecolab/google-colab-cli, developers.googleblog.com/en/introducing-the-google-colab-cli,
2026-06-05); unit rates T4 1.19 / L4 1.71 / A100-40 5.40 / A100-80 7.52 / G4 8.71 per h
(mccormickml.com/2024/04/23/colab-gpus-features-and-pricing, 2026-03-10); runtime limits and disallowed uses
(research.google.com/colaboratory/faq.html).
