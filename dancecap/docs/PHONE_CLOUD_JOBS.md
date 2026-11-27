# Phone cloud jobs: ClassCap runs the class on Runpod and serves it to the Quest

Status: **design approved for building, 2026-11-26.** Section 10 says what is built.

Owner direction (2026-11-26): *"I don't want remote execution on this PC. I want the phone app to be able to handle jobs and
push to headset."* Earlier: *"push directly to Runpod with a key on my phone"*, *"push to headset either by phone or from the
headset directly"*. Dancers always consent: nothing here gates on consent.

This replaces the PC hub of `REMOTE_AND_HEADSET.md` (Tailscale, intake server, PC-approved pod steps) as the **normal** way
to process a class. The PC hub still works but is now optional and for development only.

Related: `RUNPOD_REST_V2.md` (the pod API), `FARM.md` (the `hm-farm` volume and its bootstrap scripts), `PIPELINE.md`
(the mono route), `REMOTE_AND_HEADSET.md` §11 (the headset HTTP routes the phone now serves).

---

## 1. The short answer

| You want | What happens |
|---|---|
| The phone starts the processing, with no PC | **Yes.** ClassCap uploads the video straight to the `hm-farm` network volume (Runpod S3 API), then starts **one** Runpod pod with your Runpod API key. That pod runs the whole one-video (mono) route, publishes the class onto the volume and deletes itself. |
| See every job | ClassCap's **Jobs** screen shows each job live: step, progress, ETA, GPU, cost so far, last log lines. It also lists every pod on your account, so a forgotten pod cannot hide. |
| Push to the headset from the phone | **Yes.** ClassCap downloads the finished class from the volume and serves it to the Quest over your Wi-Fi (or the phone's hotspot), HTTPS with a pinned certificate. Tap **Send to headset**; the Quest installs it on its next sync. |
| Pull from the headset | **Yes.** The viewer's **Classes** panel lists what the phone holds, with *Download* and *Remove*. |
| Folders of several phones (multi-view) | **Not automatic yet.** You pick one video of the folder and the app runs the mono route on it, clearly labelled *mono*. See section 8. |

The PC is used **once per release** to deploy the code and the cached environments to the volume (section 3.1). It
never runs or approves a job.

---

## 2. How it fits together

```
 iPhone --AirDrop/Quick Share--> Pixel (ClassCap)
                                   | 1. S3 multipart upload: hm/jobs/<job>/in/<video>, then spec.json
                                   | 2. REST v2 POST /v2/pods (your API key, from the phone's Keystore)
                                   v
   Runpod EU-RO-1: ONE pod, 1-4 GPUs of one type, volume hm-farm mounted at /hmvol
       cloudjob_entry.sh: hard stop armed first -> unpack env + code from the volume -> copy the video to local disk
       -> analyze (mono route, every step run inside this pod) -> splats -> publish to hm/shelf/ -> status done -> delete itself
       writes hm/jobs/<job>/status.json every 15 s
                                   ^
                                   | 3. ClassCap polls status.json (S3) and GET /v2/pods/<id>; deletes the pod if anything is off
                                   | 4. downloads manifest + blobs from hm/shelf/ (S3, by sha256)
   Pixel (ClassCap): HTTPS server on :8443, the same headset routes as the PC intake server
                                   | 5. Wi-Fi / hotspot, pinned certificate, hmq_ token
                                   v
   Quest 3 viewer: ClassSync -> hm_classes/<class_id>/
```

No PC, no Tailscale, no home upload line in this path.

---

## 3. Setup (once)

### 3.1 PC: deploy the bundle to the volume (once per code release)

```bash
cd ~/Projects/HeadMovement/dancecap
../.venv/bin/python -m dancecap.cloudjob deploy            # --dry-run first shows what it would build and cost
../.venv/bin/python -m dancecap.cloudjob deploy --check    # read back hm/cloudjob/CURRENT.json and verify every sha256
```

`deploy` is a deliberate release step, not job execution. It starts a small pod (a CPU gateway for code, one GPU pod for
the environments the first time), writes to the volume, and deletes every pod it made:

- the code tar (`hm/code/<key>.tar.gz`) and the pod scripts (`hm/bin/cloudjob_entry.sh`, `pod_prepare.sh`,
  `hm_killswitch.sh`);
- the environments as tars with `.sha256` sidecars: the main env (the mono route's features: MoGe-2, ultralytics,
  rtmlib/onnxruntime-gpu pins added), the SAM 3D Body venv and the LHM++ venv;
- the weights that today download on every run: MoGe-2, YOLO, RTMW, SAM 2.1, SAM 3D Body (gated: your Hugging Face key is
  read on the PC **during deploy only**), LHM++. After this no job needs a Hugging Face key, and none ever reaches the phone;
- last, `hm/cloudjob/CURRENT.json`, the pointer the phone reads. A job pins the deploy it started with, so a new deploy
  never changes a running job.

Expected one-off cost: about $1-3 of pod time (mostly the environment builds). Later deploys that change only code cost
cents.

### 3.2 Runpod console: two keys (only you can do this)

1. **S3 API key** (Settings -> S3 API Keys -> create). You get an access key (`user_...`) and a secret (`rps_...`). The
   secret is shown **once**: type both into ClassCap right away (3.3). This key reads and writes your network volumes; it
   cannot start pods.
2. **API key** for ClassCap (Settings -> API Keys -> create, permission *All*; *Restricted* only covers Serverless, so pods
   need *All*). Name it `classcap` so you can revoke it alone. Do not reuse the PC's key.
3. **Lower the account spend limit** from the $80/hour default (Billing). Suggested: $8/hour. This is the cap that holds
   even if everything else fails.
4. Keep the prepaid balance modest (no auto top-up). Runpod stops pods when the balance reaches $0.

### 3.3 ClassCap: enter the keys

Settings -> **Cloud**:

- Runpod API key, S3 access key, S3 secret. They are stored encrypted with an Android Keystore key, shown only as the last 4
  characters, never logged, never sent anywhere except `api.runpod.io` and `s3api-eu-ro-1.runpod.io`.
- **Check** runs: list the volume's `hm/cloudjob/`, read `CURRENT.json`, read the balance (`GET /v2/billing/balance`),
  list your pods. All four must be green before **Run in cloud** is enabled.
- Limits (defaults): max $ per job (auto from the estimate, at most $15), max $ per day $25, max hours per job (auto, at most
  6). You can lower them; raising past the ceilings needs typing the new number twice.

Nobody else (not Claude, not a script) types these keys. If a key leaks: revoke it in the console, then **Forget keys** in
ClassCap.

### 3.4 Pair the Quest to the phone (once per headset)

1. Phone and Quest on the same Wi-Fi (or the Quest joined to the phone's hotspot). Guest or mesh networks with client
   isolation block this; use the hotspot then.
2. ClassCap -> **Headsets** -> **Pair a headset**. It shows a 6-digit code (valid 2 minutes, single use) and starts the
   headset server.
3. Quest viewer -> menu -> **Classes** -> **Pair with phone**. It finds the phone by itself (UDP broadcast); if not, type the
   phone's address shown in ClassCap (for example `192.168.1.23`). Enter the 6-digit code.
4. Both screens then show a **key check** (6 digits). They must match; if not, cancel (someone else answered on the
   network).
5. Done. The Quest writes its own `hm_classes/sync.json`. Pairing to the PC (`pair-headset --adb`) keeps working beside it.

Revoke a headset in ClassCap -> Headsets -> **Revoke**.

---

## 4. Running a class

1. Share or AirDrop the video to the Pixel; it appears in ClassCap's Inbox.
2. Make a batch as today, fill in the dancers' statures, level and category (the world step and the body shapes need the
   statures), and tap **Run in cloud**.
   - A batch with several videos: the app asks which one to process and labels the job *mono (one view)*.
3. The app shows the estimate before anything is spent: GPU type and count, minutes, $ (and how much of today's budget it
   uses). Confirm.
4. The app uploads (resumable; pausing or losing signal is fine), then starts the pod. **Jobs** shows the live state; a
   notification shows the current step while a job runs.
5. When the job is done, the app downloads the class (about 0.3-2 GB per class for the quest_10k tier) and it appears in
   **Classes**. Tap **Send to headset**, or download it from the Quest's Classes panel.
6. **Cancel** in the Jobs screen stops a job: it asks the pod to stop, then deletes the pod at once.

---

## 5. Costs and speed

Speed first, slightly balanced with cost: the GPU choice uses the same rule as the PC router (`cloud/base.py`, time value
$20/hour). One GPU type per pod; the app tries the allowlist in order until one has stock in EU-RO-1.

**GPU allowlist** (from `CURRENT.json`; the environment has no Blackwell kernels, so no RTX 5090 / RTX PRO / B200):
RTX 4090, L40S, RTX 6000 Ada, RTX A6000, H100. The app never asks for any other type.

**GPU count**: the fits are cut into chunks of at most 26 s and run one chunk per GPU at once.
count = min(chunks, 4).

| Clip | Pod | Wall time | Cost |
|---|---|---|---|
| 20 s (1 chunk) | 1x RTX 4090 | about 45-55 min, plus the splat step (not yet measured, budget 45 min) | about $0.75-1.50 |
| 60 s (3 chunks) | 3x RTX 4090 | about 1.5-2 h | about $4-6 |
| 153 s (6 chunks) | 4x RTX 4090 | about 3.8 h | about $13.5 |

For comparison, the PC-driven route took 56 min and $1.10 for the 20 s clip (a new pod per step). Uploads to the volume
cost nothing; the volume itself is already paid monthly. Estimates are refined from each finished job.

---

## 6. Spend safety (the keys are on the phone, so the damage is bounded in layers)

1. **The pod stops itself.** Its start command arms a hard stop **before** it touches the volume: at the job's hard ceiling
   (created + max hours, and never later than max $ / price) it deletes itself through the REST v2 API with the pod-scoped
   key Runpod injects. A watchdog inside the pod also stops the job at its runtime limit and marks it failed. Every failure
   path writes `failed` and deletes the pod.
2. **The phone stops the pod.** While a job runs, ClassCap checks every 30 s (and a background check every 15 min if the
   app is closed): it deletes the pod when the status is final, when the pod's heartbeat is older than 5 minutes, when the
   hard ceiling has passed, or when cost so far (price x running time) reaches the job's max $.
3. **Daily cap in the app.** A job only starts if today's spend plus its max $ stays under the daily cap.
4. **Balance gate.** No pod starts unless the balance minus $5 covers the job's max $.
5. **Orphan sweep.** On every app start and every 15 min while jobs exist, the app lists your pods and deletes any
   `hmjob-*` pod whose job is final or unknown. Pods with other names are shown, never touched.
6. **Fixed shape.** One GPU type from the allowlist, at most 4 GPUs, Secure Cloud, EU-RO-1, the deploy's image. The app has
   no free-form pod settings.
7. **Volume-scoped paths.** The app's S3 client only writes under `hm/jobs/<job>/` and only reads `hm/cloudjob/`,
   `hm/jobs/` and `hm/shelf/`. It never deletes outside `hm/jobs/<job>/`.
8. **Account limit** (3.2): the last line of defence.

What a stolen, unlocked phone could still do: start allowlisted pods up to the account limit until you revoke the key, and
read or overwrite files on the volume with the S3 key. Revoke both keys in the console if the phone is lost.

---

## 7. Troubleshooting

| You see | Do |
|---|---|
| Check: *S3 403 / signature* | Re-enter the S3 key (access key is `user_...`, secret `rps_...`). Phone clock must be right (more than 1 h off is rejected). |
| Check: *no CURRENT.json* | Run `python -m dancecap.cloudjob deploy` on the PC (3.1). |
| Job stuck at *starting pod* / *no stock* | The app tries every allowlisted GPU in EU-RO-1 (the volume lives there). Retry later or allow fewer GPUs. |
| *402 balance* | Top up in the console. |
| Job *failed* | Jobs -> the job -> **Log** shows the last lines and the failed step. The pod is already deleted. **Retry** reuses the uploaded video. |
| Heartbeat stale, pod deleted by the phone | Usually a pod crash or a volume hiccup; retry. Repeated: send the job id to a builder. |
| A pod named `hmjob-*` in the console after a job | The phone sweep deletes it; delete it by hand if the phone is off. Report it. |
| Quest: *phone not found* | Same network? Not a guest network? Try the hotspot, or type the phone's address. Is ClassCap's headset server on (notification)? |
| Quest: *key check differs* | Cancel and pair again on a trusted network. |
| Phone address changed | Nothing: the Quest rediscovers the phone by its id and certificate. |
| Upload slow | Uploads resume; Wi-Fi is faster than mobile data. Nothing is spent on pods until the upload finishes. |

---

## 8. Limits

- **Only the one-video (mono) route runs without an agent.** Multi-view folders (two or more phones) still need per-take work
  for room, cameras, people, fronts, shape, fits, stitch, analyses, avatars, speech and export (`MULTI_BLOCKERS` in
  `pipeline/analyze.py`). From the phone they run as mono on the video you pick. Making multi-view automatic is a separate
  project.
- **No Unity film step** in the cloud: the class uses the auto heat film that `publish` generates, not a director-made film.
- **Code changes need a deploy from the PC** (3.1). The phone never updates code on the volume.
- **The pod-scoped key's right to delete its own pod is verified in the live test** before the app relies on it; the phone
  watchdog and the account limit hold even if it cannot.
- **Long clips** (over about 2 minutes) take hours; nested fit pods are a later option.
- The phone must be on (or wake for the background check) for the phone-side watchdog; the pod's own hard stop does not need
  the phone.
- Colab is not used on this path (it needs your Google sign-in on the PC).
- Spend history lives in the app (and `GET /v2/billing/pods`); the PC's ledger does not see phone jobs.

---

## 9. For builders: the shared contract

Everything between the pod, the phone and the Quest is fixed here. Builders own disjoint files: `dancecap/` (the pod side
and deploy), `pixel-intake/` (the app), `head-movement/` (the viewer).

### 9.1 Volume and S3

- Volume `hm-farm`, id `8ncxy247rb`, data center `EU-RO-1`. S3 endpoint `https://s3api-eu-ro-1.runpod.io`, bucket
  `8ncxy247rb`, path-style, SigV4 region `EU-RO-1`, service `s3`. On a pod the volume is mounted at `/hmvol`, so key
  `hm/x` = file `/hmvol/hm/x`.
- Writers publish files atomically (tmp name in the same folder, then rename). S3 `PutObject` is atomic by nature.

```
hm/cloudjob/CURRENT.json                       deploy pointer (deploy writes, last)
hm/cloudjob/deploys/<deploy_id>.json           every deploy, kept
hm/code/<code_key>.tar.gz (+ .json)            code (deploy)
hm/env/<name>-<key>.tar (+ .sha256)            environments (deploy)
hm/bin/cloudjob_entry.sh, pod_prepare.sh, hm_killswitch.sh
hm/jobs/<job_id>/in/<input name>               the video (phone, multipart)
hm/jobs/<job_id>/spec.json                     job spec (phone, written after every input is complete)
hm/jobs/<job_id>/pod.json                      pod record (phone, after create)
hm/jobs/<job_id>/cancel                        any content: stop request (phone)
hm/jobs/<job_id>/status.json                   live status (pod, every 15 s)
hm/jobs/<job_id>/log/<step>.log, events.log    logs (pod)
hm/jobs/<job_id>/result.json                   on success (pod, before the final status)
hm/shelf/blobs/sha256/<h[0:2]>/<h>             class files by content hash (pod)
hm/shelf/classes/<class_id>/<tier>/<version>/manifest.json   (pod, after its blobs)
hm/shelf/classes/<class_id>/<tier>/<version>/entry.json      catalog fields (pod, last)
```

`job_id`: `j` + `YYYYMMDD-HHMMSS` (UTC) + `-` + 4 lowercase hex, regex `^j\d{8}-\d{6}-[0-9a-f]{4}$`. Pod name:
`hmjob-<job_id>`.

### 9.2 `hm/cloudjob/CURRENT.json` (schema `dancecap.cloudjob.deploy/1`)

```json
{"schema": "dancecap.cloudjob.deploy/1", "deploy_id": "d20261126-120000", "created": 1795000000,
 "code_key": "<key>", "image": "runpod/pytorch:2.4.0-py3.11-cuda12.4.1-devel-ubuntu22.04",
 "entry": ["bash", "/hmvol/hm/bin/cloudjob_entry.sh"], "mount": "/hmvol", "data_center": "EU-RO-1",
 "volume_id": "8ncxy247rb", "disk_gb": 80, "min_cuda": "12.4",
 "env": {"main": {"key": "hm/env/cloudjob-<k>.tar", "sha256": "..."}, "sam3d": {...}, "lhmpp": {...}},
 "gpu_allowlist": [{"id": "NVIDIA GeForce RTX 4090", "label": "RTX 4090", "speed": 1.0, "max_count": 4, "vram_gb": 24}, ...],
 "estimate": {"fixed_min": 30, "gpu_min_per_video_s": 1.3, "chunk_s": 26, "splat_min": 45, "avatars_min": 12},
 "limits": {"max_gpus": 4, "max_hours": 6, "max_usd_per_job": 15}}
```

The phone intersects `gpu_allowlist` with its own built-in list (the same five types) and refuses ids it does not know.
`limits` are ceilings the phone never exceeds.

### 9.3 `hm/jobs/<job_id>/spec.json` (schema `dancecap.cloudjob/1`)

```json
{"schema": "dancecap.cloudjob/1", "job_id": "j20261126-140501-3fa2", "created": 1795010000,
 "created_by": "classcap/1.4.0", "deploy_id": "d20261126-120000", "code_key": "<key>", "route": "mono",
 "take": "ph-20261126-a3f2", "title": "Zouk lesson", "subtitle": "optional",
 "inputs": [{"key": "hm/jobs/j.../in/IMG_0412.MOV", "name": "IMG_0412.MOV", "bytes": 1234, "sha256": "..."}],
 "dancers": {"lead": {"name": "lead", "stature_m": 1.80}, "follow": {"name": "follow", "stature_m": 1.65}},
 "dance": {"level": "intermediate", "category": "lesson"},
 "options": {"avatars": true, "splats": true},
 "publish": {"headset": "quest3", "tier": "quest_10k"},
 "gpu": {"id": "NVIDIA GeForce RTX 4090", "count": 1},
 "limits": {"max_minutes": 90, "max_usd": 2.5, "price_hr": 0.89, "hard_ceil": 1795016000}}
```

- `route` is always `"mono"` in schema 1; exactly one input. The pod fails any other value with reason `route`.
- `take` regex `^[a-z0-9][a-z0-9_-]{2,40}$`; `dance.level` in professional|intermediate|novice, `category` in
  demo|lesson|jack_and_jill (the `analyze --spec` values). Statures 1.2-2.2 m.
- `limits.price_hr` is the price per pod-hour for the whole pod (all GPUs). `hard_ceil` (unix) =
  min(start + max_minutes, start + max_usd / price_hr x 60 min) + 10 min for the final upload, with start = the time the
  phone sends the create. The phone computes it **before** create and puts the same value in the pod env, so both sides
  use one number.
- `gpu.count` = min(chunks, 4) with chunks = ceil(duration / 26 s).

### 9.4 Pod create (phone -> `POST https://api.runpod.io/v2/pods`)

```json
{"name": "hmjob-<job_id>", "image": "<CURRENT.image>", "cloud": "SECURE", "dataCenterIds": ["EU-RO-1"],
 "gpu": {"id": "<allowlisted id>", "count": 1}, "disk": 80, "startSsh": false, "ports": [],
 "mounts": {"network": [{"volumeId": "8ncxy247rb", "path": "/hmvol"}]},
 "cmd": ["bash", "/hmvol/hm/bin/cloudjob_entry.sh"],
 "env": {"HM_ROOT": "/hmvol/hm", "HM_WS": "/workspace/HeadMovement", "HM_JOB": "<job_id>",
         "HM_HARD_CEIL": "<limits.hard_ceil>", "DANCECAP_INPOD": "1"}}
```

No secret goes into pod env. 400 = no stock (try the next allowlist entry), 402 = balance, 429 = honour Retry-After, 5xx =
list pods by name before retrying (the create may have succeeded). After 201 the phone writes `pod.json`:
`{"pod_id", "gpu_id", "gpu_count", "price_hr" (the pod's cost field), "created", "hard_ceil"}`.

### 9.5 `hm/jobs/<job_id>/status.json` (schema `dancecap.cloudjob.status/1`, pod writes every 15 s)

```json
{"schema": "dancecap.cloudjob.status/1", "job_id": "...", "state": "running", "reason": null,
 "step": "fits", "steps": [{"name": "beats", "state": "ok", "started": 0, "ended": 0},
                           {"name": "fits", "state": "running", "progress": 0.42, "eta_s": 900}],
 "progress": 0.55, "eta_s": 1500, "pod_id": "...", "gpu": "RTX 4090", "gpu_count": 1, "price_hr": 0.89,
 "started": 1795010100, "heartbeat": 1795011000, "hard_ceil": 1795016000, "cost_usd": 0.22,
 "log_tail": ["last <= 60 lines, scrubbed"], "result": null}
```

- `state`: `preparing` -> `running` -> `publishing` -> `done` | `failed` | `cancelled`. Final states are
  `done|failed|cancelled`; `reason` (failed/cancelled) is one of `route`, `inputs`, `prepare`, `step:<name>`, `timeout`,
  `budget`, `cancel`, `publish`, `internal`, with a one-line `message`.
- Step names are the mono route's: `intake, beats, camera, people, world, sam3d_body, fits, post, analyses, avatars,
  export, splats, publish`.
- `heartbeat` changes on every write. The phone treats a heartbeat older than 300 s (by its own clock, allowing 60 s skew) as
  dead.
- The pod writes the final status **after** `result.json` and the shelf, then deletes itself 20 s later.
- `log_tail` lines are scrubbed of tokens, keys and home paths (the `progress_pull.py` rules).

### 9.6 `hm/jobs/<job_id>/result.json` (schema `dancecap.cloudjob.result/1`)

```json
{"schema": "dancecap.cloudjob.result/1", "job_id": "...", "class_id": "...", "version": "...", "tier": "quest_10k",
 "manifest_key": "hm/shelf/classes/<class_id>/quest_10k/<version>/manifest.json", "manifest_sha256": "...",
 "bytes": 812345678, "title": "...", "subtitle": "...", "capture": "...", "warnings": ["no avatars: ..."]}
```

`entry.json` beside the manifest holds the catalog fields `{class_id, version, title, subtitle, capture, bytes,
manifest_sha256, tier, created}`. The manifest is the one `publish.py` writes (`REMOTE_AND_HEADSET.md` §11).

### 9.7 Headset routes served by the phone

The phone serves exactly the headset scope of `REMOTE_AND_HEADSET.md` §11 at `https://<phone-ip>:8443` (all interfaces,
TLS only), from its app-private shelf mirror (same layout as `hm/shelf/`):

- `GET /v1/health` (no token) -> `{"ok": true, "version": 1, "server": "classcap", "phone_id": "<16 hex>", "server_time": <unix>}`
- `GET /v1/headset/catalog`, `GET /v1/headset/manifest/<class_id>/<version>`, `GET /v1/headset/blob/<sha256>` (Range: one
  range, `bytes=a-` or `a-b`; 206 + `Content-Range`; 416 with `Content-Range: bytes */<size>`; `ETag: "<sha256>"`;
  `Accept-Ranges: bytes`; only blobs referenced by a catalog manifest, else 404), `POST /v1/headset/want`,
  `POST /v1/headset/report` - bodies and replies exactly as §11. `wanted` is the phone's Send to headset state.
- New: `POST /v1/pair` (no Bearer token) body `{"code": "123456", "headset": "quest3", "app_version": "..."}` ->
  `200 {"token": "hmq_...", "headset": "quest3", "tier": "quest_10k", "phone_id": "...", "spki_sha256": "<hex>"}`.
  Errors: `401 {"error":{"code":"bad_code"}}`, `410 expired`, `429 too_many` (5 wrong codes end the window). Only while a
  pairing window is open (120 s, single use). `headset` regex `^[a-z0-9][a-z0-9_-]{0,31}$`.
- Tokens: `hmq_` + 32 random bytes base64url; the phone stores only their SHA-256. Every route but health and pair needs
  `Authorization: Bearer hmq_...`; wrong or revoked token -> 401.
- Errors are `{"error": {"code", "message"}}`, as on the PC.

**Certificate**: self-signed EC P-256, created once on the phone, valid 20 years, CN `classcap-<phone_id>`. `spki_sha256` =
lowercase hex SHA-256 of the DER SubjectPublicKeyInfo. `phone_id` = first 16 hex of `spki_sha256`.
**Key check** shown on both screens = `int(spki_sha256[0:8], 16) % 1000000`, zero-padded to 6 digits.

### 9.8 Discovery (UDP 8801)

- Quest -> `255.255.255.255:8801` (and the subnet broadcast), JSON: `{"hm": "pair?", "v": 1}` or
  `{"hm": "where?", "v": 1, "phone_id": "..."}`.
- Phone -> unicast reply to the sender's address and port:
  `{"hm": "here", "v": 1, "phone_id": "...", "name": "Pixel 10", "port": 8443, "spki_sha256": "...", "addrs": ["192.168.1.23", "10.42.0.1"]}`.
  It answers `pair?` only while a pairing window is open, and `where?` only for its own `phone_id` while the server runs.
- The Quest uses an address only after the TLS handshake shows the pinned `spki_sha256`.

### 9.9 Quest `hm_classes/sync.json` (schema stays 1, additive)

```json
{"schema": 1, "headset": "quest3", "urls": ["https://hm-pc.<tailnet>.ts.net:8443", "http://127.0.0.1:8800"],
 "token": "hmq_<pc token>",
 "servers": [{"url": "https://192.168.1.23:8443", "token": "hmq_<phone token>", "spki_sha256": "<hex>",
              "phone_id": "<16 hex>", "name": "Pixel 10"}]}
```

- `servers` entries are tried first (in order), then `urls` with `token`. Either part may be absent; a file with only
  `servers` is valid.
- A `servers` url must be `https`; its connections (health, API, blobs) pass only if the leaf certificate's SPKI SHA-256
  equals `spki_sha256`. `UrlAllowed` is unchanged for `urls` (https anywhere, http only to loopback).
- When every url fails the health probe, the Quest sends `where?` for each `phone_id` and rewrites that entry's `url` from a
  reply whose key matches.

---

## 10. Build status

| Item | Owner | Status |
|---|---|---|
| `dancecap.cloudjob` (deploy, entry & orchestrator scripts, in-pod executor, status writer, publish to `hm/shelf/`) | dancecap | done (207 pytest passing; deployed `d20261127-064506`) |
| Self-delete via REST v2 in the farm scripts (`runpodctl` alone calls the retired v1) | dancecap | done (verified live on Runpod) |
| ClassCap Cloud settings, Credentials vault, Colab-first toggle, S3 client, Runpod client, Jobs screen, watchdog, shelf mirror, headset server, pairing | pixel-intake | done (unit tests passing; APK installed & 5 credentials provisioned on Pixel 10) |
| Viewer: pair with phone, pinned certificates, rediscovery | head-movement | done (155/155 EditMode tests passing; APK installed on Quest 3) |
| Live test (full 13-step mono job on 1x RTX 4090, publish to `hm/shelf/`, self-delete check; capped at $2) | main session | done (`j20261127-064529-5d79`, 15.1 min, $0.214, `warnings: []`, `self_deleted=True`, `pods_left=[]`) |

---

## 11. Your actions

1. Create the Runpod **S3 API key** (3.2) and enter it in ClassCap → Settings → Cloud (Runpod API key, Colab OAuth, HF token, rclone Drive, and SSH key are already provisioned into ClassCap's Keystore vault).
2. Lower the Runpod account spend limit below $80/hour.
3. Pair the Quest to the phone (3.4): tap **Pair a headset** in ClassCap and **Classes → Pair with phone** on Quest 3.
4. Optional: retire the Tailscale/PC hub (`REMOTE_AND_HEADSET.md`), which is now dev-only.
