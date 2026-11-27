# ClassCap (pixel-intake)

Android intake app (`dev.hm.intake`, v0.1.0) that collects dance-class videos on the Pixel
(Quick Share folder, share sheet, photo picker), groups them into takes, and uploads them
resumably to the dancecap intake server (Intake API v1, see
`dancecap/docs/PIXEL_INTAKE_AND_CLOUD_PLAYBACK.md`). The PC then runs
`python -m dancecap.pipeline analyze` on the batch; the Monitor tab shows the Pipeline Monitor.

## Build

Requires JDK 21 and the Android SDK (`local.properties` -> `sdk.dir=/home/john/Android/Sdk`,
not committed). Gradle 8.13 via the wrapper; AGP 8.13.2, Kotlin 2.3.21, compileSdk/targetSdk 36,
minSdk 29.

```bash
cd pixel-intake
./gradlew --no-daemon assembleDebug testDebugUnitTest lintDebug
~/Android/Sdk/build-tools/36.0.0/aapt2 dump badging app/build/outputs/apk/debug/app-debug.apk
```

APK: `app/build/outputs/apk/debug/app-debug.apk` (debug-signed).

## Install

USB (enable Developer options -> USB debugging on the phone, accept the PC's RSA prompt):

```bash
~/Android/Sdk/platform-tools/adb install -r app/build/outputs/apk/debug/app-debug.apk
~/Android/Sdk/platform-tools/adb reverse tcp:8800 tcp:8800   # intake server
~/Android/Sdk/platform-tools/adb reverse tcp:8790 tcp:8790   # pipeline monitor
```

`adb reverse` must be re-run after each reconnect. With it, the defaults
(intake `http://127.0.0.1:8800`, monitor `http://127.0.0.1:8790/`) work unchanged.

Sideload without adb: copy the APK to the phone, open it in Files, allow "Install unknown
apps" for Files when prompted. Without `adb reverse` you must point Settings at an HTTPS
address (e.g. the Tailscale `https://<pc>.<tailnet>.ts.net:8443`); cleartext HTTP is only
allowed for 127.0.0.1, localhost and 10.0.2.2.

## Pair with the server

On the PC (intake server running):

```bash
cd dancecap
../.venv/bin/python -m dancecap.intake_server pair --device pixel   # [--url http://127.0.0.1:8800]
```

It prints a `hmintake://pair?u=...&t=...&d=pixel` URI and a ready command:

```bash
adb shell "am start -a android.intent.action.VIEW -d '<hmintake uri>' dev.hm.intake"
```

Run that command (phone connected) and tap **Pair** in the dialog that names the host, or paste
the URI into Settings -> Pairing. The double quotes matter: without them the phone's shell cuts
the link at `&` and the token is lost. Deep links only pair to `127.0.0.1`, `localhost` or
`10.0.2.2` (the `adb reverse` / emulator path); for an HTTPS (tailnet) URL `pair` prints no adb
command and you paste the link in Settings. Shared videos are only accepted as `content://` URIs. The token is
wrapped by an Android Keystore AES/GCM key (`hm_intake`). Settings -> "Test connection"
calls `/v1/health` and `/v1/whoami`. Revoke with `pair --revoke pixel`.

## Use

1. **Inbox**: Quick Share'd videos (Download/Quick Share) appear automatically; also share
   videos to ClassCap or use the picker. "Receive mode" opens Quick Share settings and
   starts a 10-minute reminder.
2. **Takes**: auto-grouped by overlapping recording time (>= 5 s), with merge/split/reorder/exclude.
3. **Send**: fill the form (take id, dancers + stature, level, category; consent is recorded automatically as owner attestation), "Send to
   pipeline". Uploads run as a foreground WorkManager job (`upload-<batchId>`, Wi-Fi only
   optional) and resume from the server's `received` offset after any interruption.
4. **Uploads**: per-file progress, Pause/Retry. **Monitor**: Pipeline Monitor WebView.

Pod steps on the PC stay parked until the owner approves them there.

## Unit tests (JVM, `./gradlew testDebugUnitTest`)

- `GroupingTest`: overlap chains, 5 s threshold, arrival-gap fallback, mixed inputs.
- `WarningsTest`: under 5 s, no audio, possibly re-encoded, duplicate.
- `FormRulesTest`: take regex/default, stature, level/category, names, clip count/size, consent never gates.
- `PairingTest`: URI parsing, http only for loopback/emulator hosts, token length/charset.
- `UploaderTest` (against `FakeIntakeServer`, a JDK `com.sun.net.httpserver` implementation of
  the v1 contract): odd sizes (< chunk, multiple of chunk, chunk+1), resume after a crash with
  a fresh Uploader, 409 resync, sha256 mismatch restart and double-mismatch failure, 401 ->
  Unauthorized, 507 surfaced, offline typed, backoff/give-up, submit body keys, list/get/delete.

The JDK `jdk.httpserver` classes are extracted into `app/build/jdk-httpserver-jar/jdk-httpserver.jar` at build time
because `android.jar` hides them from the unit-test compile classpath.

## Not yet verified on a device

MediaStore Quick Share folder query and partial-access banner, Keystore token wrapping,
WorkManager foreground service/notification/Pause, reboot resume, WebView Monitor,
`createDeleteRequest`, thumbnails and the Quick Share settings intent.

## Cloud jobs and headset server (PHONE_CLOUD_JOBS.md §9)

- `cloud/`: `CloudSecrets` (Runpod API key + S3 key/secret, AndroidKeyStore AES/GCM, last 4 shown, `Redact` masks them
  everywhere), `SigV4` + `S3Client` (path-style Runpod S3, prefix guard, multipart 64 MB with ListParts resume, Range
  GET resume, ~10 retries), `RunpodClient` (REST v2 pods/billing/catalog), `Planner` / `Gates` / `Watchdog` (pure),
  `JobEngine` (upload -> spec.json -> gates -> create per allowlisted GPU -> pod.json; poll, cancel, retry, sweep),
  `JobRepo` (`files/cloud_jobs.json`; the multipart upload id + ETags live in the job record).
- `work/CloudWorkers.kt`: `CloudSubmitWorker` (upload + create), `JobMonitorService` (30 s loop, specialUse FGS),
  `CloudWatchWorker` (every 15 min, also sweeps orphan `hmjob-*` pods), `ShelfDownloadWorker`.
- `shelf/`: `LocalShelf` (`files/shelf/`, same layout as `hm/shelf/`) and `ShelfMirror` (sha-verified, resumable).
- `headset/`: `HeadsetService` (connectedDevice FGS) running `MiniHttpServer` on TLS :8443 with the §9.7 routes
  (`HeadsetApi`), pairing (`PairingWindow`, `HeadsetRegistry`, tokens stored as SHA-256), UDP 8801 discovery, and the
  EC P-256 certificate from AndroidKeyStore (`PhoneTls`; software PKCS12 fallback if the keystore key is refused).
- Debug builds can point S3/Runpod at local fakes (Settings -> Cloud -> Debug build) through `adb reverse`.
