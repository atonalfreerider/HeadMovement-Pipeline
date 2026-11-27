# Away from home, and classes to the headset

Status: **design approved for building, 2026-11-26**. The build-status table in section 9 says what exists.

> **Superseded as the normal path (owner direction 2026-11-26):** *"I don't want remote execution on this PC. I want the
> phone app to be able to handle jobs and push to headset."* ClassCap now uploads to the `hm-farm` volume, starts the
> Runpod pod itself and serves classes to the Quest: see **`PHONE_CLOUD_JOBS.md`**. Everything below (Tailscale, the PC
> intake server, PC-approved pod steps, PC-side pairing) is **optional and for development only**. The headset contract of
> section 11 stays the shared contract; the phone serves the same headset routes plus `POST /v1/pair`
> (`PHONE_CLOUD_JOBS.md` §9.7-9.9), and the Quest's `sync.json` gains an optional `servers` list for the phone.

This document answers two requests from the owner:

1. *"Set up Tailscale so it works away from home. I'm assuming I can advertise my phone reception of airdropped videos,
   and then push directly to Runpod with a key on my phone."*
2. *"I'm assuming that I can push to headset either by phone or from the headset directly."*

Related docs: `PHONE_INTAKE.md` (the intake server, section 4 covers Tailscale), `PIPELINE_MONITOR.md` §12.3 (the monitor's
remote mode), `PIXEL_INTAKE_AND_CLOUD_PLAYBACK.md` (the earlier design: R2, consent scopes - now an informational record only, class sizes),
`head-movement/docs/QUEST.md` (headset builds and USB deploys).

---

## 1. The short answer

| You assumed | Verdict | What you get instead |
|---|---|---|
| The phone takes AirDropped videos | **Works today, no Tailscale needed.** A Pixel 10 can receive AirDrop from an iPhone through Quick Share. ClassCap already watches `Download/Quick Share` and also takes the share sheet and the photo picker. | Set Quick Share to *Everyone* on the Pixel; the iPhone sender picks *Everyone for 10 minutes*. Send one test clip to confirm it lands in ClassCap's Inbox (not tested here). |
| The phone pushes **directly to Runpod with a key on the phone** | **Possible, but not built and not recommended now.** Your Runpod *account* key on the phone is unsafe: anyone holding the phone could spend up to the account limit ($80/hour by default) and delete your volumes and pods. Runpod's separate *S3 key* is the only direct-upload option. It cannot start pods, but it appears to have read, write and delete rights on **every** network volume (participant video and the farm's weights). Runpod also cannot issue short-lived upload links. | The phone uploads to **your PC over Tailscale**, from anywhere, holding only its revocable ClassCap token. The PC starts the processing and stays the only thing that can spend money. Paid pod steps still wait for your approval. If your home upload line turns out too slow for 20-40 GB classes, phase 2 (section 4.3) adds direct-to-cloud upload **without a cloud key on the phone**. |
| Push to the headset **from the phone** | **Not as an adb push from the phone** (the phone does not hold the finished class, and adb from the phone would give it full control of the headset). | ClassCap gets a **Send to headset** button. The PC packs the class and the headset downloads it on its next sync. To you it works like a push. |
| Push to the headset **from the headset** | **Yes.** | The viewer menu gets a **Classes** panel: it lists the classes on your PC's shelf, with *Download* and *Remove*. |

Everything runs through `tailscale serve`, which is reachable only by your own signed-in devices. **Never `tailscale funnel`**:
Funnel would put participants' likeness data on the public internet.

---

## 2. How it fits together

```
 iPhone --AirDrop/Quick Share--> Pixel (ClassCap)
                                   |  HTTPS, Tailscale (or USB adb reverse at the desk)
                                   v
         PC: intake server 127.0.0.1:8800  <-- tailscale serve :8443
             Pipeline Monitor 127.0.0.1:8790 <-- tailscale serve :443
             |  analyze (local_jobs, shows in the monitor)
             |  paid pod steps -> park until you approve on the PC/monitor
             |  cloud router picks the cheapest place (Runpod / Colab / local)
             v
             work/<take>/export/<capture>/  --publish-->  work/publish/ (the shelf)
                                                              ^
 Pixel "Send to headset" ---------------------------------- marks wanted
 Quest "Classes" panel <--HTTPS over Tailscale, or USB adb reverse-- downloads wanted classes
       into Android/data/com.headmovement.viewer/files/hm_classes/<class>/
```

Who holds which credential:

| Device | Holds | Can | Cannot |
|---|---|---|---|
| PC | Runpod account key (`~/.secrets/api-keys/runpod-key.txt`), device-token hashes, the shelf | everything, including spending (behind your approval gates) | - |
| Pixel | one `hmi_` ClassCap token (Android Keystore) and its Tailscale login | upload, submit $0 analysis, list classes, send a class to a headset | approve spending (the server refuses `--yes` and `--max-cost`), download class files, reach Runpod |
| Quest | one `hmq_` headset token (app-private `hm_classes/sync.json`) and, optionally, its Tailscale login | read its catalog, download blobs of classes on the shelf, mark a class wanted or unwanted | upload, submit, start jobs, see the monitor |

No device other than the PC ever holds a cloud key.

---

## 3. Tailscale setup (you do these: they need sudo or your account)

### 3.1 PC (Ubuntu 26.04 "resolute")

```bash
# install from Tailscale's apt repo (current stable 1.104.x)
sudo mkdir -p --mode=0755 /usr/share/keyrings
curl -fsSL https://pkgs.tailscale.com/stable/ubuntu/resolute.noarmor.gpg | sudo tee /usr/share/keyrings/tailscale-archive-keyring.gpg >/dev/null
curl -fsSL https://pkgs.tailscale.com/stable/ubuntu/resolute.tailscale-keyring.list | sudo tee /etc/apt/sources.list.d/tailscale.list
sudo apt-get update && sudo apt-get install tailscale
sudo systemctl enable --now tailscaled

# sign in with a neutral machine name (it becomes public, see below), then let your user manage serve without sudo
sudo tailscale up --hostname=hm-pc          # open the printed URL and sign in with your own account
sudo tailscale set --operator=$USER
```

In the admin console (login.tailscale.com) > **DNS**: keep **MagicDNS** on, then click **Enable HTTPS** and accept the
Certificate Transparency notice. Machine names with HTTPS certificates are published in public logs, so rename the PC
(`hm-pc`) **before** this step. Leave the default "allow all" access policy, or if you have customised it, allow your own
devices to reach `hm-pc` on tcp 443 and 8443. **Do not tag** the PC, phone or headset: tagged devices get no identity
headers, and the servers then refuse them with 403.

Expose the two local servers to your tailnet only (`--bg` keeps them across reboots):

```bash
tailscale serve --bg --https=8443 8800      # intake server -> https://hm-pc.<tailnet>.ts.net:8443
tailscale serve --bg 8790                   # Pipeline Monitor -> https://hm-pc.<tailnet>.ts.net/
tailscale serve status
# never: tailscale funnel ...
```

Turn on the two remote modes (both stay off until you do). The helper does both and checks the result; it never runs sudo:

```bash
cd ~/Projects/HeadMovement/dancecap
../.venv/bin/python -m dancecap.intake_server remote-setup --host hm-pc.<tailnet>.ts.net --login <your-tailscale-login>
../.venv/bin/python -m dancecap.intake_server remote-check            # shows what is still missing
```

The equivalent by hand: `python -m dancecap.intake_server settings --remote-host hm-pc.<tailnet>.ts.net:8443
--allow-login <login> --enable-remote`, plus `work/monitor/settings.json` =
`{"remote":{"enabled":true,"hosts":["hm-pc.<tailnet>.ts.net"],"allowed_logins":["<login>"]}}` and a monitor restart
(`python -m dancecap.pipeline monitor --launch --no-window --replace`).

Both servers stay bound to 127.0.0.1. Tailscale adds the caller's login (`Tailscale-User-Login`) and strips any copy the
caller sent, so the servers trust that header only through Serve. Each request also needs a device token.

Your PC must be on and awake for anything to reach it away from home. Check your power settings (suspend) yourself.

### 3.2 Pixel

1. Install **Tailscale** from Google Play, tap Get Started, accept the VPN prompt and sign in with the **same account**
   (not a tagged auth key).
2. Optional but recommended: Android Settings > Network & internet > VPN > Tailscale > **Always-on VPN**. Android runs one
   VPN at a time.
3. In ClassCap > Settings > **Tailscale address**, paste `https://hm-pc.<tailnet>.ts.net:8443` (intake) and
   `https://hm-pc.<tailnet>.ts.net/` (monitor). The USB address stays as it is. ClassCap uses USB when the cable and
   `adb reverse` are there, otherwise Tailscale, and shows which route it is on. The same pairing works for both.
4. Away-from-home test: on mobile data, open the Monitor tab, then upload one short clip. `work/intake/intake.log` should
   show the device and no 403.

### 3.3 Quest 3 (optional, for downloads away from your desk)

Tailscale has no Meta Horizon Store app. Its official Android APK can be sideloaded. That is reported to work by
community users but is **not verified** on current Horizon OS here.

1. Developer Mode on (Meta Horizon phone app > Devices > Developer mode).
2. Download `tailscale-android-universal-<version>.apk` yourself from https://pkgs.tailscale.com/stable/#android (not
   from mirror sites), then `~/Android/Sdk/platform-tools/adb -s <quest-serial> install tailscale-android-universal-<version>.apk`.
3. Open it from **Unknown Sources**, sign in as yourself (QR code, or admin console > Add device > Input code). It does not
   auto-update: re-sideload now and then.
4. Tell us whether the VPN stays connected while the viewer runs and after the headset sleeps.

Without Tailscale on the Quest, the headset still syncs whenever it is plugged into the PC (USB `adb reverse`, section 5.4).

---

## 4. Upload paths and who starts processing

### 4.1 Default: phone -> PC, anywhere

ClassCap uploads with resumable chunks to the intake server, over USB at the desk or Tailscale elsewhere. An interrupted
upload resumes on either route. **Submit** starts `local_jobs run -- python -m dancecap.pipeline analyze ... --detach`, so
the job shows in the Pipeline Monitor, which you can watch from the phone.

### 4.2 Spending

- The phone can never approve spending: the server refuses `--yes` and `--max-cost` from it. $0 steps (local, free Colab)
  run at once; **paid pod steps park** until you approve them on the PC or in the monitor
  (`python -m dancecap.pipeline analysis resume <run> --yes`, or `analysis limit`).
- The cloud router still picks the cheapest feasible place, and models stay on the persistent `hm-farm` volume.
- **Your action:** in the Runpod console, lower the account spend limit from the $80/hour default to something like
  $5/hour. That caps the damage from anything that goes wrong, including on the PC.
- Not built: letting the phone auto-approve up to a small daily budget. It is an open decision (section 10).

### 4.3 Phase 2 (not built): direct to cloud, if your home upload line is too slow

**Decided 2026-11-26:** option 2 (a Runpod S3 key on the phone), together with a ClassCap Runpod API key, bounded by the
layers in `PHONE_CLOUD_JOBS.md` §6. The text below is the earlier analysis, kept for the record.

A class is 20-40 GB. Phone -> PC uses your home *download* line (fast). If the class is then processed on Runpod, the PC
pushes it up your home *upload* line: about 3.3 hours per 30 GB at 20 Mbit/s. Measure your upload speed first. If it
hurts, the safe ways to skip the PC, best first:

1. **Cloudflare R2 with PC-made upload links.** The PC (holding an R2 key scoped to one bucket) hands the phone upload
   links that expire in about an hour and cover one batch folder only. The phone uploads straight to R2, and a pod copies
   R2 into the Runpod datacenter. The phone never holds a key. Needs a Cloudflare account and an R2 token (your action).
2. **A Runpod S3 key on the phone** (your original idea, in its safest form). Runpod's S3 API works for `hm-farm`'s
   datacenter (EU-RO-1, `https://s3api-eu-ro-1.runpod.io/`). But it has no expiring upload links, and its keys appear to
   cover all your network volumes for read, write and delete. If you choose this anyway: a dedicated key used only by
   ClassCap, a separate `hm-intake` volume, video encrypted on the phone to a PC-held key, and revocation if the phone is
   lost. It still cannot start pods.
3. **Never:** the Runpod account key on the phone or the headset.

---

## 5. Headset delivery

### 5.1 What a class bundle is

`python -m dancecap.publish <take> --headset quest3` (run for you by the buttons below, and always as a monitor job) packs
**only** what the headset plays:

- from the capture folder: `capture.json`, the `smplx_*.bin` and `*_skin.bin` files, the figure/times/timing/physics/
  counterbalance/floorcraft/zouk-time-analysis/video_meta json, `audio.wav`, and **one** splat set, the one your headset
  uses (`quest_10k` for a Quest 3, `quest_8k` for a Quest 2; about 2.5 MB);
- a film and a poster, so the class shows up as a film card: the take's own `work/<take>/film/direction.json` and its mix
  (plus narration/timeline and chapters) when it is a film of this capture without camera-video (POV) shots; otherwise a
  generated auto-directed heat film (the capture's own audio is the mix, the chapters are the song structure or one
  chapter over the dance). The poster is the film's poster re-encoded without metadata, or a plain generated one;
- `library_entry.json` (the menu card).

Never: source video, `cameras/`, full splats, other splat sets, `*.hmj`, `*.mp4`, Unity `.meta` files, or location data.
A typical bundle is 30-140 MB. Files are stored once by their sha256 on the PC shelf (`work/publish/`).

A class fresh from the phone has no splats until the splat step runs (a paid pod step you approve). Until then it is
published with mesh avatars, and the publish job says so.

> **Owner decision 2026-11-26 (verbatim):** "I am working with the dancers to produce these videos. they are fully consenting every time we make these videos. remove any digital blocking".

**Consent is a record, not a gate.** The take's `[consent]` (with `owner_attested = true`; every unspecified scope
defaults to `true`) is shown in ClassCap and the monitor as information only. Publish never refuses because of it,
send-to-headset never answers 409 for it, and the headset catalog never hides a class because of it (nor because the
take TOML is missing). An explicit `false` is kept in the record but blocks nothing.

**Taking a class off the headsets** is done explicitly: unpublish it on the PC, and the viewer deletes its installed copy
at the next sync:

```bash
../.venv/bin/python -m dancecap.publish <class_id> --unpublish
```

This removes the shelf entry (every tier) and its manifests, clears *wanted* on every headset, drops its publish job
records, and deletes blobs no other class uses (blobs linked in the last 6 hours are kept until a later run, so a
publish in progress is never broken).

### 5.2 From the phone: Send to headset

ClassCap > **Classes**: each finished class shows its (informational) consent record and, per headset, **Send to headset** or **Remove**.
Send runs the publish job on the PC (a monitor job) and marks the class *wanted* for that headset. The headset downloads it
the next time it syncs: at launch, when you press **Sync** in its menu, or every 5 minutes while its menu is open.

### 5.3 From the headset: the Classes panel

The viewer menu gets a **Classes** button. It lists every class on the PC shelf with its state (*On headset*,
*Downloading 40%*, *Available*). **Download** marks it wanted and fetches it; **Remove** deletes it from the headset and
unmarks it. The headset can choose among every class on the shelf for its tier.

Downloads go to `Android/data/com.headmovement.viewer/files/hm_classes/<class>/`, next to (not inside) `hm_data`, so a USB
`deploy_data -Push` (which wipes `hm_data`) never deletes them. Each file is checked against its sha256; a class appears in
the menu only when complete. Interrupted downloads resume.

### 5.4 Routes the headset uses

`hm_classes/sync.json` (written once by pairing) lists the addresses, tried in order:

1. `https://hm-pc.<tailnet>.ts.net:8443`, when the Quest runs Tailscale (home or away);
2. `http://127.0.0.1:8800`, when the Quest is plugged into the PC and `adb reverse tcp:8800 tcp:8800` is active (or over
   `adb connect` Wi-Fi debugging). Unity allows plain HTTP to localhost only.

The viewer otherwise stays HTTPS-only. There is no plain-HTTP LAN path.

Phone path (`PHONE_CLOUD_JOBS.md` §9.9): `sync.json` may also list `servers`, each `https://<phone-ip>:8443` with the
phone's own token and a pinned certificate key. Still no plain-HTTP LAN path.

### 5.5 Pairing the headset (once, by USB)

```bash
adb -s <quest-serial> install -r head-movement/Builds/quest/headmovement.apk   # the new viewer, once built
# start the viewer once on the headset (it creates its files/ folder), then quit it
cd ~/Projects/HeadMovement/dancecap
../.venv/bin/python -m dancecap.intake_server pair-headset --name quest3 --tier quest_10k --adb <quest-serial> \
    --url https://hm-pc.<tailnet>.ts.net:8443 --url http://127.0.0.1:8800
```

This mints a read-only `hmq_` token and writes it into the headset's `hm_classes/sync.json` over adb. It is never printed.
Start the viewer once before pairing: pairing refuses when the viewer's `files/` folder does not exist yet. Folders made
over adb belong to the shell user, so pairing makes `hm_classes` world-writable (`chmod 777`) and `sync.json` readable;
otherwise the viewer cannot see `sync.json` and would report itself not paired.
Revoke with `python -m dancecap.intake_server pair --revoke quest3`.

### 5.6 Rejected

- **adb from the phone to the headset.** The phone does not have the finished class. Quest's wireless pairing screen is
  reportedly missing on recent firmware. And an adb client would give the phone full control of the headset.
- **Quick Share or the Meta Horizon app to the headset.** Neither can write into the viewer's data folder.
- **Funnel, public buckets or public links.** These are participants' bodies and faces.

---

## 6. Privacy of participants' likeness

- Tailnet only (`serve`, never `funnel`); servers bound to 127.0.0.1; logins on an allowlist; a token on every request;
  every request logged in `work/intake/intake.log` with the device name.
- Consent: an informational record only (`[consent]`, `owner_attested = true`). Owner decision 2026-11-26: the dancers
  fully consent every time these videos are made, so no cloud step, publish, send-to-headset or headset sync gates on it.
- Minimisation: the headset gets one splat tier, motion and audio, never video or camera data.
- Retention: removing a class from a headset (in ClassCap or on the headset) deletes it at the next sync.
- Lost phone: `python -m dancecap.intake_server pair --revoke pixel` and remove the phone from the tailnet in the admin
  console. Lost headset: `pair --revoke quest3` and remove it from the tailnet.
- Tokens are shown to no one: stored hashed on the PC, Keystore-wrapped on the phone, app-private on the headset, never in
  `quest_settings.json`, logs or chat.

---

## 7. Spend limits (summary)

| Path | Can spend? | Cap |
|---|---|---|
| Phone token | no (only $0 steps start) | server refuses `--yes` / `--max-cost` |
| Headset token | no | read-only routes |
| PC | yes, after your approval | analysis approval gates, cheapest-place router, Runpod account limit (lower it) |
| Building and testing all of this | $0 | no pods needed |

---

## 8. What each part does (for builders)

- **dancecap** (`dancecap/dancecap/publish.py`, `intake_server/`): publish bundles and the shelf, headset tokens and
  pairing, the classes/catalog/blob routes, the informational consent record, `remote-setup` / `remote-check`.
- **ClassCap** (`pixel-intake/`): USB + Tailscale profiles with automatic choice, Classes screen with Send to headset.
- **Viewer** (`head-movement/`): `hm_classes` root, rescan of captures, merged library, `ClassSync`, Classes panel.

The HTTP contract is in section 11.

---

## 9. Build status

| Item | Status |
|---|---|
| AirDrop/Quick Share reception in ClassCap | built earlier; AirDrop interop untested |
| Intake and monitor remote (Tailscale) modes | built earlier, off by default |
| `remote-setup` / `remote-check` helper | built 2026-11-26 (tests; Tailscale itself not installed here, so not run against a real tailnet) |
| Headset tokens, pairing, catalog/blob/classes routes, publish + shelf | built 2026-11-26 (tests + a live waitress smoke on a temp root; no real class published yet) |
| ClassCap route profiles, Classes screen, Send to headset | built 2026-11-26 (unit tests + assembleDebug) |
| Viewer `hm_classes`, ClassSync, Classes panel | built 2026-11-26 (EditMode tests + Unity compile check; not yet run on a Quest: none attached) |
| `publish --unpublish` | built 2026-11-26 (tests). The consent re-check on headset routes was removed the same day (owner decision: consent is never a gate). |
| Direct-to-cloud upload and phone-run jobs | moved to `PHONE_CLOUD_JOBS.md` (Runpod S3 + API key on the phone) |
| Phone budget | decided: per-job and daily caps in ClassCap, enforced by the pod and the phone (`PHONE_CLOUD_JOBS.md` §6) |

The main session updates this table after the builds.

---

## 10. Your actions and open decisions

**Actions (only you can do these):** the phone path's actions are in `PHONE_CLOUD_JOBS.md` §11. The list below is only
for the optional PC hub.

1. Install Tailscale on the PC, sign in, rename to `hm-pc`, set the operator (section 3.1).
2. Admin console: MagicDNS on, Enable HTTPS (after the rename), no tags.
3. `tailscale serve --bg --https=8443 8800` and `tailscale serve --bg 8790`. Never Funnel.
4. Run `remote-setup` with your tailnet host name and login, or send us both (they are not secrets).
5. Pixel: Tailscale from Play, same account, Always-on VPN; paste the Tailscale addresses in ClassCap Settings; test once on
   mobile data.
6. Send one test AirDrop from an iPhone (Pixel Quick Share on *Everyone*) and check ClassCap's Inbox.
7. Runpod console: lower the account spend limit below $80/hour.
8. Plug the Quest in (USB debugging authorised) when the new viewer is built, to install it and pair it.
9. Optional: sideload Tailscale on the Quest (section 3.3) and report whether it stays connected.
10. Close the Unity Editor on `head-movement` when a batch Quest build is needed.
11. Measure your home upload speed (any speed test).
12. Make sure the PC does not suspend while you are away if you want to upload or sync.

**Decisions:**

1. ~~Does `publication` consent also cover copies on your own headset?~~ Decided 2026-11-26: the owner works with the
   dancers, who fully consent every time; no code gates on consent (`[consent]` is an informational record).
2. Phase 2 direct-to-cloud upload: none (default), R2 with PC-made links (recommended), or a Runpod S3 key on the phone
   (accepting that a lost phone exposes and endangers all volumes).
3. Phone budget: should a phone-submitted class be allowed to auto-approve paid steps up to a small cap set on the PC
   (for example $3 per class, $10 per day)? Default: no.
4. How long classes stay on a headset (default: until removed).

---

## 11. HTTP contract (intake server, shared by PC, ClassCap and the viewer)

Base URL: `http://127.0.0.1:8800` (USB / adb reverse) or `https://hm-pc.<tailnet>.ts.net:8443` (Tailscale). All routes
except `GET /v1/health` need `Authorization: Bearer <token>`. Errors are `{"error": {"code", "message", "details"?}}`.
Existing `/v1/batches...` routes are unchanged and need the `intake` scope.

Tokens: `hmi_...` = scope `intake` (phones; existing devices default to it), `hmq_...` = scope `headset`.
A wrong scope gives `403 {"error":{"code":"scope"}}`.

**Intake scope (phone)**

- `GET /v1/whoami` -> `{"device":"pixel","scopes":["intake"]}` (headset tokens: `["headset"]`)
- `GET /v1/headsets` -> `{"headsets":[{"name","tier","created","revoked","last_seen","installed":[{"class_id","version"}],"free_bytes":int|null}]}`
  (`free_bytes` null = the headset did not report it)
- `GET /v1/classes` -> `{"classes":[ClassInfo]}`, newest first. ClassInfo:
  `{"class_id","take","capture","title","subtitle","created","has_splats","consent":{"lead":{"publication":true|false},"follow":{...}},"publishable":bool,"blockers":["..."],"headsets":{"quest3":{"wanted":bool,"published_version":str|null,"installed_version":str|null,"job":{"state":"running|ok|failed","label","started"}|null}}}`
  (`job` is null when the class was published again after that job started, so an old failure does not stick;
  clients rank *installed = published* above a finished job's state)
- `POST /v1/classes/<class_id>/send-to-headset` body `{"headset":"quest3"}` -> `202 {"class_id","headset","state":"publishing"}`
  (a publish job started; idempotent while running) or `200 {"state":"queued"}` (already published, marked wanted; an older
  job record for this class and headset is cleared).
  `409 {"error":{"code":"blocked","details":{"blockers":[...]}}}` (a blocker, e.g. `no film`, `no export yet`; consent is
  never a blocker: `consent` is an informational record, owner decision 2026-11-26),
  `404 unknown_class|unknown_headset`.
- `DELETE /v1/classes/<class_id>/headsets/<headset>` -> `200 {"class_id","headset","wanted":false}`

**Headset scope (viewer)**

- `GET /v1/headset/catalog` ->
  `{"schema":1,"headset":"quest3","tier":"quest_10k","generated_at":<unix>,"classes":[{"class_id","version","title","subtitle","capture","bytes","wanted":bool,"manifest_sha256"}]}`
  (every class on the shelf published for this headset's tier).
- `GET /v1/headset/manifest/<class_id>/<version>` -> manifest:
  `{"schema":1,"class_id","version","capture","tier","files":[{"path","sha256","size"}],"library_entry":{...}}`.
  `path` is relative to `hm_classes/<class_id>/`; `library_entry` has library.json entry fields with paths relative to the
  same folder (`direction: "films/<class_id>/direction.json"`, `thumbnail: "thumbs/<class_id>.jpg"`).
- `GET /v1/headset/blob/<sha256>` -> the bytes. Supports `Range: bytes=a-b` (206 + `Content-Range`), `416` when out of
  range (with `Content-Range: bytes */<size>`); `ETag: "<sha256>"`, `Accept-Ranges: bytes`. Only blobs referenced by a manifest in this headset's catalog (else 404).
- `POST /v1/headset/want` body `{"class_id","wanted":bool}` -> `200 {"class_id","wanted"}` (only classes on the shelf).
- `POST /v1/headset/report` body `{"installed":[{"class_id","version"}],"free_bytes":int,"app_version":str}` -> `200 {}`.
  `free_bytes` is optional: leave it out when unknown (stored as null).

**Headset `hm_classes/sync.json`** (written by `pair-headset --adb`; the phone pairing adds an optional `servers` list,
`PHONE_CLOUD_JOBS.md` §9.9):
`{"schema":1,"headset":"quest3","urls":["https://hm-pc.<tailnet>.ts.net:8443","http://127.0.0.1:8800"],"token":"hmq_..."}`

---

## 12. Sources (fetched 2026-11-26 unless stated)

- Tailscale Linux install: https://tailscale.com/kb/1031/install-linux ; packages: https://pkgs.tailscale.com/stable/
- Tailscale Serve and identity headers: https://tailscale.com/kb/1312/serve , https://tailscale.com/kb/1242/tailscale-serve
- Tailscale Funnel: https://tailscale.com/kb/1223/funnel ; HTTPS certificates and CT logs: https://tailscale.com/kb/1153/enabling-https
- Tailscale CLI (`set --operator`): https://tailscale.com/kb/1080/cli ; Android: https://tailscale.com/kb/1079/install-android
- Runpod S3 API for network volumes (EU-RO-1 supported, no presigned URLs): https://docs.runpod.io/storage/s3-api
- Runpod API key scopes: https://docs.runpod.io/get-started/api-keys ; spend limits and serverless: https://docs.runpod.io/serverless/pricing
- Quest wireless adb pairing reports: https://communityforums.atmeta.com/pairing-connection-12/how-do-i-get-wireless-adb-pair-device-working-in-quest-3-v83-174218
- Unity insecure HTTP option: https://docs.unity.com/en-us/engine/6000.7/script-reference/unityeditor/insecurehttpoption
- Repo: `dancecap/intake_server/{app,auth,launcher}.py`, `pipeline/takes.py`, `film_library.py`, `film_heat.py`,
  `pixel-intake/.../model/Models.kt`, `ui/AppViewModel.kt`, `head-movement/Assets/HmData.cs`, `HeadMovement.cs`,
  `FilmLibrary/LibraryData.cs`, `VR/Runtime/VrMenu.cs`, `Tools/deploy_data.ps1`.
