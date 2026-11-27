# Pixel intake and cloud playback

Status: design, 2026-11-26. Round 1 builds the phone app and the PC intake server, and both can be tested on this PC
without any account, device or spending. Cloud hosting for the Quest is researched here, but nothing is built or
bought in this round.

What you asked for:

1. An app on the Pixel that collects the class videos from everyone's phones (AirDrop from iPhones, Quick Share from
   Androids). One button sends them as a pipeline job.
2. The Pipeline Monitor running on the Pixel as well.
3. A path from class recording to cloud processing to hosted 3D playback to the Quest 3 headset.

## 1. The chosen design

The PC stays the hub. It already has the pipeline, the monitor, `local_jobs` and the cloud router (Colab first, Runpod
only when you approve it), so v1 adds three thin pieces around it:

- **ClassCap**: a native Android app on the Pixel (`/home/john/Projects/HeadMovement/pixel-intake`).
- **Intake server**: a small separate server on the PC (`python -m dancecap.intake_server`, 127.0.0.1:8800) that
  receives the uploads and starts the job.
- **Publish step** for the Quest. v1 pushes over adb, and a private Cloudflare R2 bucket comes later.

Two other designs were scored lower and are not being built:

- **Cloud-first**: a Cloudflare Worker queues the jobs and starts Runpod pods itself. This moved spending decisions out
  of the reviewed Python gates. It also depended on unattended cloud runs, which cannot finish yet because some
  multi-view steps still wait for an agent.
- **Relay**: every clip goes through the cloud, even at home. That uploads 20-40 GB per class twice over the home line
  and keeps raw participant video on a third-party cloud for weeks.

Ideas taken from those two designs: grouping clips by recording time, the Pixel acting as a durable buffer, re-encode
warnings, a server-checked sha256 before anything is deleted, a local server built to the same contract so everything
is testable now, per-participant consent records, Ogg (not Opus) audio for the Quest, a 6-digit headset pairing code,
a content-addressed publish layout, and a catalog that is written last.

### End-to-end flow

```
 participants' phones                Pixel (ClassCap)                       PC (RTX 2080 Ti)                         Quest 3
 --------------------                ----------------                       ----------------                         -------
 iPhone --AirDrop------\
 Android --Quick Share--> Download/Quick Share/ --> Inbox --> batch + form
 any phone --share/QR---/                             |
                                                      | "Send to pipeline"  (resumable 8 MiB chunks, sha256)
                                                      v
                                  USB (adb reverse) / home Wi-Fi / Tailscale
                                                      v
                                        intake server 127.0.0.1:8800
                                          work/intake/<batch>/media/01_..NN_
                                          ffprobe + sha256 check
                                          analyze <batch>/media --spec  (local_jobs, $0: no --yes)
                                                      v
                                        Pipeline Monitor shows the job (also on the Pixel)
                                        GPU steps: Colab ($0) / Runpod (only after you approve on the PC)
                                                      v
                                        pipeline export -> quest_distill (quest_25k)
                                                      v
                                        publish --target adb  (v1, not built yet) ----------------------->  hm_data/
                                        publish --target r2   (later: private bucket + Worker) --> catalog --> ClassSync
```

Step by step:

1. **At the class (no internet needed).** You open ClassCap's "Receive mode", which takes you to Quick Share
   settings, sets "Everyone for 10 minutes" and shows a countdown with a reminder to renew it. iPhones AirDrop their
   clips and Androids use Quick Share. Ask each person to send all their clips in one go. Files land in
   `/sdcard/Download/Quick Share/`. Phones that cannot do either can use the share sheet into ClassCap or LocalSend's
   "Receive via link" QR page.
2. **The Pixel groups the clips into takes.** Clips whose recording windows (creation time + duration) overlap by
   at least 5 s are one take. When a clip has no creation time, arrival time is used instead, with a new take after a
   10-minute gap. You can merge, split, reorder (camera order 01..NN) and exclude clips. The Pixel keeps every file
   until the PC confirms its sha256.
3. **You fill in the short form**: take name, lead and follow (name and height), level, category, an optional
   consent record (informational, owner-attested by default), and an optional song. Then you tap **Send to pipeline**. The upload runs in the background with a notification and
   resumes after a lost connection, app kill or reboot.
4. **The PC checks and starts the job.** The intake server stores the files as `01_..NN_`, checks each sha256,
   runs ffprobe, then starts `python -m dancecap.pipeline analyze` wrapped in `local_jobs`, so the Pipeline Monitor
   shows it. It never passes `--yes` or `--max-cost`. Local and free stages run, and any step that would start a pod
   parks as "needs --yes" until you approve it on the PC.
5. **Processing** uses the existing router: CPU and local work on the PC, GPU steps on Colab first ($0 within AI Pro),
   and Runpod only after you approve the cost.
6. **Export and distill**: `pipeline export <take> --capture <Name>`, then `mono4d.quest_distill` makes the
   quest_25k splat set.
7. **Getting it onto the Quest.** v1 will use `publish --target adb` over USB or Wi-Fi adb (planned: there is no
   `dancecap.publish` module yet; until then `head-movement/Tools/deploy_data.ps1` is the way). Later it can go to a private
   R2 bucket, where the Quest app checks a catalog at launch and downloads new classes.

## 2. Getting videos onto the Pixel

| Path | Works with | Notes |
|---|---|---|
| AirDrop to Pixel (Quick Share interop) | iPhone, iPad, Mac | Google says receiving works on Pixel 9 and later except the 9a. 9to5Google includes the 9a and 8a. Pixel 7/8 support is rumoured but unconfirmed. Both phones should use "Everyone for 10 minutes", and you accept each transfer. |
| Quick Share | any Android with Play services | No published size or count limit. Several senders queue up, and only some models receive in parallel. |
| Share sheet into ClassCap | anything already on the Pixel (Photos, WhatsApp, Files, LocalSend) | ClassCap copies shared files into its own storage right away, because shared links expire. |
| LocalSend "Receive via link" (v1.18+) | any phone browser on the same Wi-Fi or the Pixel's hotspot | Fallback. Tell iPhone users to pick the file from Files ("Choose File"), not from Photos, because Photos may re-encode. |

Unknowns to test before a real class:

- **Which Pixel?** The model decides whether AirDrop works at all.
- **Are files sent untouched?** Whether AirDrop or Quick Share delivers the original HEVC `.MOV` or a re-encoded copy
  is not documented. Multi-camera sync needs the original audio, frame rate and creation time.
- **How to test:** send one 4K HEVC clip from an iPhone and one clip from an Android, `adb pull` them, and compare
  them with ffprobe against the originals.

## 3. The Pixel app (ClassCap)

It is a native Kotlin + Jetpack Compose app, sideloaded with adb. It is native rather than a web app because a web app
cannot watch the Quick Share folder or keep uploading in the background. The build stack (Gradle 8.13, AGP 8.13.2,
Kotlin 2.3.21, Compose BOM 2026.06.01, SDK 36, JDK 21) was proven on this PC with a test build on 2026-11-26.

| Screen | What it does |
|---|---|
| Inbox | Shows new videos as they arrive (from Download/Quick Share, the share sheet and the photo picker). Each card has a thumbnail, duration, size (W×H), fps, rotation, codec, sender filename and arrival time. Cards warn about clips under 5 s, clips without audio, likely re-encodes and duplicates. |
| Takes | Clips grouped automatically by recording-time overlap, which you can merge, split, reorder or exclude from. |
| Send | The take form, a Wi-Fi-only switch and **Send to pipeline**. Afterwards the screen shows the job state. |
| Uploads | Progress for each file, with pause and retry. Local copies can be deleted only after the PC has verified them and you confirm. |
| Monitor | The Pipeline Monitor in a WebView, plus "Open in Chrome". |
| Settings | Server URL, pairing (paste the link from `pair`, or use the adb deep link; there is no QR scanner), batch gap and Wi-Fi-only default. |

## 4. Pipeline Monitor on the Pixel

- **For testing, over USB:** with `adb reverse tcp:8790 tcp:8790`, the Pixel opens `http://127.0.0.1:8790/` and the
  monitor works unchanged.
- **For real use, at home and away:** Tailscale (free Personal plan). The PC runs `tailscale serve --bg 8790`, and
  the monitor stays bound to 127.0.0.1. The Pixel opens `https://<pc>.<tailnet>.ts.net/`, which is real HTTPS, so it
  can be installed as an app.
  - A new trusted-proxy mode in the monitor accepts only that hostname, and only when the request carries your
    Tailscale login (`Tailscale-User-Login`). It checks this before the page hands out its write token.
  - The mode is off by default. Turning it on is your security decision.
- **Phone layout** (760 px wide or less): the sidebar becomes a drawer and tap targets are 44 px. Installing as an app
  needs PNG icons and a shell-only service worker, which never caches `/api/*`.
- **Paid approvals stay on the monitor and PC.** The phone app's token can upload and start $0 analyses only. It can
  never approve pod spending. To allow pods for a parked run:
  `python -m dancecap.pipeline analysis resume <run> --yes`, plus `analysis limit <run> <usd>`. A monitor button for
  this can come later, behind the monitor's own token.
- **Limit:** when the PC is off, uploads wait on the Pixel ("PC offline, uploads queued"). A cloud mirror of job status
  is deferred.

## 5. Intake API contract (v1)

The intake server is its own process, `python -m dancecap.intake_server serve`. It binds 127.0.0.1:8800 only, using
Flask + waitress with 8 threads. It is separate from the monitor so that multi-GB uploads cannot freeze the monitor or
loosen its guard, and so that it does not exit when the monitor idles out.

How the phone reaches it:

- `adb reverse tcp:8800 tcp:8800` over USB (MVP);
- `tailscale serve --bg --https=8443 8800` (later).

Rules for every route except `/v1/health`:

- `Authorization: Bearer <device token>`.
- Host header must be `127.0.0.1:8800`, `localhost:8800`, `[::1]:8800`, or a host listed in `settings.remote.hosts`.
- Requests to a remote host must also carry a `Tailscale-User-Login` that is in `settings.remote.allowed_logins`,
  otherwise they get 403.
- JSON bodies, except the chunk PUT. Errors look like `{"error": {"code", "message", "details"}}`.

| Method + path | Request | Response |
|---|---|---|
| `GET /v1/health` | (no auth) | `{"ok": true, "version": 1, "chunk_bytes": 8388608, "server_time": <unix>}` |
| `GET /v1/whoami` | | `{"device": "pixel", "scopes": ["intake"]}` |
| `POST /v1/batches` | `{"batch_id": "<client uuid>", "label", "device", "files": [{"file_id", "name", "size", "sha256", "mtime", "duration_s", "width", "height", "fps", "rotation", "codec", "creation_time", "received_via": "quickshare"\|"share"\|"picker"\|"hotspot"}]}`. `files` is in camera order. | 201 on create, 200 if it already exists with the same files: `{"batch_id", "chunk_bytes", "files": [{"file_id", "idx", "stored_as": "01_IMG_4821.mov", "received": 0, "done": false}]}`. 422 for a bad extension, more than 24 files, more than 64 GiB, or a bad id. 507 if free disk is below 1.2 × the total size. 409 if the same batch_id comes with different files. |
| `GET /v1/batches/<b>/files/<file_id>` | | `{"received", "size", "done", "verified"}` |
| `PUT /v1/batches/<b>/files/<file_id>` | Body: raw bytes, at most 8 MiB. Headers: `Content-Type: application/octet-stream`, `Content-Range: bytes <start>-<end>/<size>` | 200 `{"received", "done", "verified"}`. 409 `{"received"}` if `start` is not the received offset; the client re-syncs. 416 if the range is out of bounds. On the last byte the server checks the sha256. A mismatch gives 422 `sha256_mismatch`, the file is reset to 0, and the client uploads it again. |
| `POST /v1/batches/<b>/complete` | | 200 `{"files": [{"file_id", "idx", "ok", "codec", "fps", "has_audio", "duration_s", "model", "creation_time"}], "warnings": [...]}`. 409 `{"missing": [file_id]}` if any file is not verified. |
| `POST /v1/batches/<b>/submit` | `{"take", "dancers": {"lead": {"name", "stature_m"}, "follow": {...}}, "dance": {"level", "category", "date"?}, "consent"?: {"lead": {"cloud_processing": bool, "publication": bool}, "follow": {...}, "confirmed_by", "confirmed_at"} (optional, informational: missing values are recorded as true / `owner_attested`; never a 422), "song": {"title", "artist"}?, "options": {"speech": bool}?}` | 202 `{"take", "job_id", "state": "submitted", "warnings"}`. 422 `{"problems": [...]}` from `intake.validate`. 409 if the batch is not complete, or the take name is already used by another batch. Submitting the same batch again returns the same answer. |
| `GET /v1/batches` | `?limit=50` | `{"batches": [{"batch_id", "label", "state", "take", "job_id", "analysis_run", "bytes", "received", "created", "updated"}]}` |
| `GET /v1/batches/<b>` | | the full `batch.json` plus `job` (the local_jobs record: state, phase, last_line), `analysis_run`, `monitor_route` (`#/analysis/<run>`) |
| `DELETE /v1/batches/<b>` | | 200 if the state is `uploading` or `complete` (files removed). 409 once submitted: a take references the files, so delete it on the PC. |

Batch states: `uploading` → `complete` → `submitted` → `running` → `done` | `failed`. The last three come from the
local_jobs record and the analysis run.

On the PC:

- **Storage.** Everything goes under `dancecap/work/intake/<batch_id>/`: `batch.json`, `media/NN_<safe name>.<ext>`,
  `media/.parts/`, `probe/<file_id>.json`, `spec.json` and `submit.json`. `media/` holds only the batch's videos and the
  optional song, so `analyze.classify` sees exactly cameras 01..NN plus at most one audio file.
- **What submit does.** It runs `intake.create(req, dry_run=True)` to validate, writes `spec.json`, then starts:
  `python -m dancecap.pipeline.local_jobs run --label "class <take>" --take <take> -- python -m dancecap.pipeline
  analyze work/intake/<b>/media --take <take> --spec work/intake/<b>/spec.json --detach`
  - There is no `--yes`. Pod steps park until you approve them on the PC.
  - There is no `--max-cost`. `--max-cost 0` is rejected by analyze.
  - `analyze` creates the take itself (`_intake`).
- **Monitor visibility.** Each uploading batch has a local_jobs record ("phone upload <batch>", MB done/total), and
  the analyze run has its own. Both show on the monitor.
- **Pairing.** `python -m dancecap.intake_server pair --device pixel [--url URL]` prints a one-time pairing link
  `hmintake://pair?u=<url>&t=<token>&d=pixel` and the `adb shell "am start ... -d '<link>' dev.hm.intake"` command that opens it on the phone (the
  outer double quotes keep the phone's shell from cutting the link at `&`). The app asks before it pairs, and a deep
  link may only pair to a loopback URL; an HTTPS tailnet link is pasted in Settings.
  Only `sha256(token)` is stored, in `work/intake/devices.json`. `pair --revoke pixel` revokes it.
- **Audit log.** Writes go to `work/intake/intake.log` (method, path, device, status, never the token). Chunk PUTs are
  limited to 600 a minute per device.

## 6. Hosting the class for the Quest 3

> **Built 2026-11-26 (no cloud):** `python -m dancecap.publish <take> --headset quest3 [--want] [--target
> shelf|dir|adb]` (docs/REMOTE_AND_HEADSET.md 5). The PC itself is the host: the intake server serves the shelf to
> paired headsets over Tailscale or USB `adb reverse`, so R2 below is not needed for one owner's headsets. What was
> built differs from the plan below in these points:
>
> - **One splat tier per headset** (`quest_10k` for a Quest 3 by default, from the headset's pairing), not quest_25k.
>   A class is about 30-140 MB (the gui_julissa_h class: 24 files, 64 MB, WAV audio kept).
> - **The shelf** (`work/publish/`, content-addressed like the R2 layout planned here):
>   `blobs/sha256/<h[:2]>/<h>` (hard links or copies, stored once), `classes/<class_id>/<tier>/<version>/manifest.json`
>   (`version` = first 12 hex of sha256 of the canonical files list), `shelf.json` (written last),
>   `headsets/<name>.json` (`{"wanted": {...}}`), `jobs.json` (the send-to-headset publish jobs).
> - **Headset install folder:** `Android/data/com.headmovement.viewer/files/hm_classes/<class_id>/`, next to `hm_data`
>   (so a USB `deploy_data -Push` never deletes a class).
> - **A film per class:** the take's own film when it has no camera-video shots, else a generated auto-directed heat
>   film (`film_heat.build_direction`), plus a poster re-encoded without metadata.
> - **Runpod S3 is not a host for this:** its S3 API (EU-RO-1 works) has no presigned URLs, so a headset or phone
>   would need a key that reads, writes and deletes every network volume. Rejected (REMOTE_AND_HEADSET.md 4.3).
> - R2 + a Worker (option A) stays the recommendation if classes must reach headsets while the PC is off.

What the headset needs per class:

- One 2-dancer capture measures 90-205 MB today (`head-movement/Builds/data`).
- With only the quest_25k splats (3.0 MB per dancer instead of 19.2 MB) and Ogg audio instead of WAV, that drops to
  about 25-60 MB. This is an estimate.
- Assuming about 4-10 captures (couples) per class, one class is about 0.1-0.6 GB, so at about 10 classes a month
  1-6 GB a month gets published. The couples-per-class figure is an assumption, not a measurement.
- Raw phone video is far larger, about 120-240 GB a month, and stays on the PC and Drive.

Monthly cost for about 10 classes a month. Prices were fetched on 2026-11-26 unless marked.

| Option | How the Quest gets it | New account | Monthly cost (~10 classes) | Fit |
|---|---|---|---|---|
| **A. Cloudflare R2, private bucket + small Worker (recommended)** | Worker on workers.dev checks the headset token and serves a catalog and blobs with Range resume | Cloudflare (free plan; may ask for a card, unverified) | $0 in the first months (10 GB free), about $0.03-0.93 after a year. Egress $0. Workers free plan (limits unverified). | Free egress, S3 API from PC, Colab and pods, private, token per headset or group |
| B. Backblaze B2 behind Cloudflare | same, with two vendors | Backblaze + Cloudflare | < $0.50 (10 GB free, $6.95/TB) | Cheapest cold archive, but more parts to run |
| C. Google Cloud Storage + signed URLs | signed URLs | GCP billing | about $1-3 (egress $0.12/GB) | Same Google account family, but egress grows with headsets |
| D. AWS S3 + CloudFront free plan | CloudFront | AWS | $0 within 100 GB transfer | The free plan has no private origins, so private access costs money |
| E. Hugging Face private dataset | HF token on each headset | HF | $0 (100 GB private) | Not for participant likeness; public is ruled out |
| F. Google Drive (AI Pro, 2-5 TB) | not suitable for headset downloads (quotas, interstitial pages, OAuth) | none | $0 | Good for raw video and the Colab working cache only |
| **G. No cloud: the PC's shelf over Tailscale / USB, or adb push (v1, built)** | the intake server's `/v1/headset/*` routes, or `publish --target adb` into `/sdcard/Android/data/com.headmovement.viewer/files/hm_classes/<class>` | none | $0 | Built 2026-11-26, best privacy; needs the PC on (or the headset near it for adb) |

Recommendation for splat playback hosting and "push to headset":

1. **v1, no cloud.** Write `python -m dancecap.publish <capture> --target dir|adb`, a Python port of
   `Tools/deploy_data.ps1`'s layout (pwsh is not installed on this Linux PC), shared by every target. It sends only the
   headset files:
   - capture.json, the motion and skin bins, physics and figure JSON, and audio;
   - `splats/quest_25k`;
   - never the full splats, `cameras/`, `*.hmj` or `*.mp4`.
2. **Next: a private R2 bucket `hm-classes` + a Worker on workers.dev.**
   - Bucket layout:
     - `blobs/sha256/<hash>.<ext>`: immutable, so a file shared by several versions is stored once.
     - `classes/<class_id>/<ver>/manifest.json`: maps each hm_data path to its sha256 and size.
     - `catalog.json`: the only file that changes, written last after the Worker has checked that every blob in the
       manifest exists.
   - Security: r2.dev stays off and nothing is public. Each headset or class group has its own revocable token.
   - Lifecycle rule: abort unfinished multipart uploads after 7 days.
3. **Quest app.** A new HmVr `ClassSync` component and a "Classes" menu.
   - When it runs: at launch and from "Sync now", it fetches the catalog.
   - How it downloads: missing blobs go into `hm_data/.tmp_<capture>/` (UnityWebRequest + DownloadHandlerFile,
     Range resume). It checks each sha256, then moves the folder into place.
   - What stays the same: `HmData.Root` and the capture scan.
   - Pairing: the headset enters a 6-digit code shown on the Pixel.
   - Build changes: it needs the INTERNET permission (`ForceInternetPermission`). Audio moves to Ogg Vorbis, which
     UnityWebRequest supports on Android; keep WAV until the viewer is checked.
4. **What "push" means.** The headset picks up new classes when it starts or when you press Sync. Meta's push
   notifications need a Developer Center app and a Data Use Checkup approval, so they are skipped. adb push stays as the
   offline path.

## 7. Consent and privacy

> **Owner decision 2026-11-26 (verbatim):** "I am working with the dancers to produce these videos. they are fully consenting every time we make these videos. remove any digital blocking".

- Consent is an informational record, never a gate. Every take's `[consent]` carries `owner_attested = true`, and every
  scope not written down defaults to `true`. No pod step, publish (any target), send-to-headset or headset sync refuses,
  waits or hides anything because of it. The form may still record who confirmed and when (`consent.confirmed_by`,
  `confirmed_at`, default `owner_attested`), but none of the consent fields are required.
- Who may see a class (only you, the class group, or each couple) is set by headset token groups and is still to be
  decided.
- Raw participant videos stay on the Pixel and the PC, plus Drive if you choose. None of them go to Cloudflare.
- Publishing never ships video, `cameras/` or the room model, re-encodes posters without metadata and drops location
  fields from `video_meta.json`. The bucket stays private, and tokens are revocable.
- Opening the monitor to your tailnet weakens today's localhost-only design. It stays off by default, checks your
  Tailscale login before handing out the token, and has unit tests. The phone's device token can never start paid work.

## 8. Setup steps for you

1. Find the **Pixel model and Android version** (Settings > About phone) and tell me.
2. On the Pixel, update **Quick Share Extension** (Settings > Google > All services > Privacy & security >
   System services) and Google Play services, then reboot.
3. **Fidelity test (10 minutes):**
   1. AirDrop a 4K HEVC clip from an iPhone, with both phones on "Everyone for 10 minutes".
   2. Quick Share a clip from an Android phone.
   3. `adb pull "/sdcard/Download/Quick Share/"` so I can compare both with ffprobe.
4. Enable **Developer options + USB debugging** on the Pixel, plug it in, and accept the RSA prompt. Then install with
   `adb install -r pixel-intake/app/build/outputs/apk/debug/app-debug.apk`, run `adb reverse tcp:8800 tcp:8800` and
   `adb reverse tcp:8790 tcp:8790`, then run `python -m dancecap.intake_server pair --device pixel`, run the printed
   adb command (with its double quotes) and tap **Pair** in the dialog on the phone.
5. Allow ClassCap to read videos when it asks ("Allow all", not "Select photos").
6. **Remote access (optional, later):**
   1. Install Tailscale on the PC (needs sudo) and on the Pixel, signed in to the same account.
   2. Turn on MagicDNS and HTTPS certificates. Machine names appear in public certificate logs, so rename the PC first
      if its name is sensitive.
   3. Run `tailscale serve --bg 8790` and `tailscale serve --bg --https=8443 8800`.
   4. Run `python -m dancecap.intake_server remote-setup --host <pc>.<tailnet>.ts.net --login <you>` and
      `remote-check` (or send me the ts.net hostname and your Tailscale login). Full steps: REMOTE_AND_HEADSET.md 3.
7. Keep the intake server running during class evenings: `python -m dancecap.intake_server serve`. A systemd
   `--user` unit is offered in the docs, and you install it yourself.
8. **Cloud hosting (later):**
   1. Create a free Cloudflare account and enable R2.
   2. Create a bucket `hm-classes` and an R2 API token scoped to it, saved in `~/.secrets/api-keys/r2.env`.
   3. Run `npx wrangler login` yourself.
9. Approve the Quest app changes (INTERNET permission, ClassSync, Classes panel). Pair the headset once by USB with
   `python -m dancecap.intake_server pair-headset --name quest3 --adb <serial> --url https://<pc>.<tailnet>.ts.net:8443
   --url http://127.0.0.1:8800` (REMOTE_AND_HEADSET.md 5.5). `publish --target adb` (built) is the offline path.
10. Finish the Colab setup and confirm your Drive quota at one.google.com/storage.

## 9. Open decisions

- Pixel model and Android version: whether AirDrop receiving works, and whether the uploader can use Android 14
  user-initiated transfer jobs.
- Whether to turn on Tailscale and the monitor's trusted-proxy mode.
- Whether to install the intake server as an always-on systemd `--user` service.
- Hosted classes: who sees what and how long classes are kept (consent itself is decided: owner-attested, 2026-11-26).
- R2 + Worker versus staying on adb only. And if R2: workers.dev or your own domain.
- WAV → Ogg Vorbis in the Quest viewer.
- Later, a read-only cloud status mirror so the Pixel sees job state while the PC is off. No control or spending
  moves to the cloud.

## 10. Sources

- Google, Quick Share help: https://support.google.com/android/answer/9286773 (fetched 2026-11-26)
- Google blog, Quick Share works with AirDrop (2025-11-20): https://blog.google/products/android/quick-share-airdrop/
- 9to5Google, AirDrop on Android device list (2026-06-03): https://9to5google.com/2026/06/03/android-airdrop-list-of-supported-devices/
- MacRumors, Pixel 9 support (2026-02-17): https://www.macrumors.com/2026/02/17/android-iphone-airdrop-pixel-9-support/
- Android Headlines, Pixel 7/8 reports (2026-09, unverified): https://www.androidheadlines.com/2026/09/quick-shares-airdrop-support-is-starting-to-hit-the-pixel-7-and-pixel-8.html
- LocalSend changelog: https://localsend.org/changelog
- Android, partial photo/video access: https://developer.android.com/about/versions/14/changes/partial-photo-video-access
- Android, user-initiated data transfer jobs: https://developer.android.com/develop/background-work/background-tasks/uidt
- Chrome, Web Share Target: https://developer.chrome.com/docs/capabilities/web-apis/web-share-target ; install criteria: https://web.dev/articles/install-criteria
- Tailscale Serve: https://tailscale.com/kb/1312/serve ; HTTPS: https://tailscale.com/kb/1153/enabling-https ; pricing: https://tailscale.com/pricing
- Cloudflare R2 pricing: https://developers.cloudflare.com/r2/pricing/ ; public buckets: https://developers.cloudflare.com/r2/buckets/public-buckets/ ; presigned URLs: https://developers.cloudflare.com/r2/api/s3/presigned-urls/
- Backblaze B2 pricing: https://www.backblaze.com/cloud-storage/pricing
- AWS CloudFront pricing: https://aws.amazon.com/cloudfront/pricing/
- Hugging Face storage limits: https://huggingface.co/docs/hub/storage-limits
- Meta Horizon user notifications: https://developers.meta.com/horizon/documentation/unity/ps-user-notifications-event/
- Repo:
  - `dancecap/pipeline/analyze.py` (`make_run`, `_intake`, `--dry-run` returns before save; `--max-cost` must be > 0)
  - `dancecap/pipeline/intake.py` (`validate`, `create`)
  - `dancecap/pipeline/local_jobs.py`
  - `dancecap/pipeline/monitor/server.py` (`guard`, 4 MiB body limit, plan/runs routes)
  - `head-movement/Assets/HmData.cs`
  - `head-movement/Tools/deploy_data.ps1`
  - `docs/SPLAT_AVATAR_FORMAT.md` §10
