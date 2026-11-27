# Phone intake server (Intake API v1)

The PC side of the Pixel intake flow. The phone app (ClassCap, `pixel-intake/`) uploads one class's videos to the PC and
submits them; the PC turns them into a take and an analysis that you watch on the Pipeline Monitor.

- Design and contract (source of truth): `docs/PIXEL_INTAKE_AND_CLOUD_PLAYBACK.md` section 5.
- Code: `dancecap/intake_server/` (Flask + waitress, no new dependencies). Tests: `tests/test_intake_server.py`.
- It is a separate process from the monitor, bound to **127.0.0.1:8800 only**. It never binds to another interface: the
  phone reaches it over USB (`adb reverse`) or, later, through `tailscale serve`.

## 1. Run it

```bash
cd ~/Projects/HeadMovement/dancecap
../.venv/bin/python -m dancecap.intake_server serve              # 127.0.0.1:8800
../.venv/bin/python -m dancecap.intake_server serve --no-launch  # dry run: submit records the argv, starts nothing
```

State lives in `work/intake/`:

| Path | What |
|---|---|
| `devices.json` | paired devices `{name: {sha256, created, revoked}}`: only sha256(token) is stored |
| `settings.json` | `{remote: {enabled, hosts, allowed_logins}}` (section 4) |
| `intake.log` | audit: one line per write (time, method, path, device, status, bytes). Tokens are never logged |
| `<batch>/batch.json` | batch state (written atomically) |
| `<batch>/media/NN_<name>.<ext>` | verified videos in camera order (`01`, `02`, ...); `media/song.<ext>` is the optional soundtrack |
| `<batch>/media/.parts/<file>.part` | the file being received (its size is the resume offset) |
| `<batch>/probe/<file>.json` | ffprobe facts plus the phone model tag and creation time |
| `<batch>/spec.json`, `submit.json`, `submit.log` | what submit wrote, who confirmed consent (optional record, default `owner_attested`), the analyze output |

While a batch uploads, the monitor's Farm view shows a "Phone intake" card and a `phone upload <label>` local job (MB
done / total). The job ends `ok` on complete and `failed` on DELETE or after an hour without a chunk (the batch itself
stays resumable).

## 2. Pair the phone

```bash
../.venv/bin/python -m dancecap.intake_server pair --device pixel [--url http://127.0.0.1:8800]
```

It prints two lines, once:

1. `hmintake://pair?u=<url>&t=<token>&d=pixel`, the pairing link.
2. `adb shell "am start -a android.intent.action.VIEW -d '<link>' dev.hm.intake"`, which opens that link in ClassCap.
   The outer double quotes matter: adb runs the rest through the phone's shell, which would otherwise cut the link at
   `&` and drop the token.

Run the second line with the Pixel plugged in, then tap **Pair** in the dialog, which names the host. ClassCap never
pairs silently from a link, and a deep link may only pair to `127.0.0.1`, `localhost` or `10.0.2.2` (the `adb reverse`
/ emulator path). For any other `--url` (an HTTPS tailnet URL) `pair` prints a reminder instead of the adb line, and
you paste the link into Settings -> Pairing. The token is not stored anywhere on the PC (only its sha256), so if it
is lost, pair again (that replaces the old token). Other commands:

```bash
../.venv/bin/python -m dancecap.intake_server devices              # list paired devices
../.venv/bin/python -m dancecap.intake_server pair --revoke pixel  # the token stops working at once
```

## 3. Over USB: `adb reverse`

With USB debugging on and the RSA prompt accepted:

```bash
adb reverse tcp:8800 tcp:8800   # intake: the phone's 127.0.0.1:8800 is the PC's
adb reverse tcp:8790 tcp:8790   # Pipeline Monitor, if you also want it on the phone
```

The reverse lasts until the cable is unplugged or adb restarts; run it again after that.

## 4. Away from home: Tailscale (optional, later)

Tailscale and its certificates are your setup steps (installing it needs sudo). Then:

```bash
tailscale serve --bg --https=8443 8800   # intake:  https://<pc>.<tailnet>.ts.net:8443
tailscale serve --bg 8790                # monitor: https://<pc>.<tailnet>.ts.net/
```

`tailscale serve` forwards requests with the tailnet Host and adds the caller's `Tailscale-User-Login`. The intake
server accepts such a request only when remote mode is on, the Host is in the allowlist, and the login is allowed:

```bash
../.venv/bin/python -m dancecap.intake_server settings \
    --remote-host <pc>.<tailnet>.ts.net:8443 --allow-login you@example.com --enable-remote
../.venv/bin/python -m dancecap.intake_server settings --disable-remote   # off again
```

A host given with a port matches only that port; one without a port matches that name on any port. The device token is
still required on every request. Pair the phone with `--url https://<pc>.<tailnet>.ts.net:8443` to use this address.
The monitor has its own, separate remote setting (`docs/PIPELINE_MONITOR.md`, "Linux, phone and remote access").

**The whole setup, and the headset, are in `docs/REMOTE_AND_HEADSET.md`** (the owner steps, why the phone never holds a
cloud key, and the HTTP contract in its section 11). Two helpers do the settings above for both servers and check what
is still missing; neither runs sudo or `tailscale funnel`:

```bash
../.venv/bin/python -m dancecap.intake_server remote-setup --host <pc>.<tailnet>.ts.net --login you@example.com \
    [--apply-serve]          # intake + work/monitor/settings.json; --apply-serve also runs the two serve commands
../.venv/bin/python -m dancecap.intake_server remote-check [--probe]   # tailscale, serve handlers, funnel (warns),
                                                                       # both remote modes; exit 0 when complete
```

Since 2026-11-26 tokens carry a scope. `hmi_` tokens (phones, and every device paired before) have `intake`: the
`/v1/batches` routes plus `GET /v1/classes`, `GET /v1/headsets`, `POST /v1/classes/<class>/send-to-headset` and
`DELETE /v1/classes/<class>/headsets/<headset>`. `hmq_` tokens (a Quest, made by `pair-headset`) have `headset`: only
`/v1/headset/{catalog,manifest,blob,want,report}`. A token used on a route outside its scope gets 403 `scope`. The
headset reads the class shelf `work/publish/` that `python -m dancecap.publish` writes (REMOTE_AND_HEADSET.md 5).

## 5. What submit runs

> **Owner decision 2026-11-26 (verbatim):** "I am working with the dancers to produce these videos. they are fully consenting every time we make these videos. remove any digital blocking".

After the batch is uploaded and completed, the phone submits the take name, dancers, dance and (optionally) a consent
record. Consent is informational only: no consent field is required, missing scopes are recorded as `true` (owner
attestation), and nothing downstream (pod steps, publish, headsets) gates on it. The server:

1. Validates it with `pipeline.intake.create(req, dry_run=True)` (422 with the problems if not valid). Takes are unique:
   a take already in `takes/<take>.toml`, or used by another batch, is 409.
2. Writes `spec.json` = `{dancers, dance, consent}` (the format `analyze --spec` reads). Who confirmed consent, and when
   (default `owner_attested`), go to `submit.json`, not the spec.
3. Starts, detached (new session, cwd `dancecap/`, output in `work/intake/<b>/submit.log`):

```text
<python> -m dancecap.pipeline.local_jobs run --label "class <take>" --take <take> -- \
    <python> -m dancecap.pipeline analyze <abs work/intake/<b>/media> --take <take> \
    --spec <abs work/intake/<b>/spec.json> --detach [--speech]
```

It **never** passes `--yes` or `--max-cost`: the phone can start $0 work only. A repeat submit returns the stored
answer and starts nothing.

## 6. Approving pods for a parked run

Steps that need a pod park in the analysis run ("needs --yes"). Approve them on the PC, never from the phone:

```bash
../.venv/bin/python -m dancecap.pipeline analysis list                 # find the run id
../.venv/bin/python -m dancecap.pipeline analysis limit <run> <usd>    # optional: cap the pod spend for this run
../.venv/bin/python -m dancecap.pipeline analysis resume <run> --yes   # allow pods from now on and continue
```

The monitor's analysis view (`#/analysis/<run>`, also returned to the phone as `monitor_route`) shows the parked steps.

## 7. Keep it running: a systemd `--user` unit (you install it)

Save as `~/.config/systemd/user/dancecap-intake.service`:

```ini
[Unit]
Description=dancecap phone intake server (127.0.0.1:8800)
After=default.target

[Service]
Type=simple
WorkingDirectory=%h/Projects/HeadMovement/dancecap
ExecStart=%h/Projects/HeadMovement/.venv/bin/python -m dancecap.intake_server serve --port 8800
Restart=on-failure
RestartSec=5

[Install]
WantedBy=default.target
```

Then `systemctl --user daemon-reload && systemctl --user enable --now dancecap-intake`. Logs:
`journalctl --user -u dancecap-intake -f`. Add `--no-launch` to `ExecStart` for a dry-run server.

## 8. Reference client (tests and debugging)

```bash
../.venv/bin/python -m dancecap.intake_server upload --url http://127.0.0.1:8800 --token <token> \
    --label "Tuesday class" --take tuesday_01 --lead Lee:1.80 --follow Fay:1.62 \
    --level intermediate --category demo cam1.mov cam2.mp4 song.m4a
```

(`--consent-cloud` is still accepted by old scripts but changes nothing: consent is owner-attested.) It does what the
phone does: create the batch, upload resumable 8 MiB chunks, complete, then submit when `--take` is
given. Run it against `serve --no-launch` to try the whole flow without starting an analysis.

## 9. Limits and errors

- Chunks up to 8 MiB (bodies over 9 MiB are 413), 600 chunk PUTs a minute per device (429), at most 24 files and
  64 GiB per batch, one audio file. Create fails with 507 when free disk is under 1.2 times the batch size plus the bytes still outstanding for every
  other batch that is uploading (an abandoned batch keeps its reservation until it is deleted). A chunk PUT answers 507
  when the disk is within 256 MiB of full, or when a write hits ENOSPC (the partial chunk is dropped, so the upload
  resumes from the same offset once space is freed).
- A wrong offset gives 409 `offset_mismatch` with `details.received` (resume from there); a bad Content-Range is 416; a
  file whose sha256 does not match is reset to 0 and answered 422 `sha256_mismatch`.
- Errors are `{"error": {"code", "message", "details"}}`. Responses carry `Cache-Control: no-store`, no cookies and no
  CORS headers.
