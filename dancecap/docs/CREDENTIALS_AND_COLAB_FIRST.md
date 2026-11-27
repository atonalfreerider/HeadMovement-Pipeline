# Credentials on the phone, and Colab first

Status: **design, ready to build** (2026-11-26). The Python package `dancecap.credentials` and the
Android package `dev.hm.intake.secrets` are new code. Wiring them into the job engine, settings
screen and cloud router happens after the current cloud/phone work lands (see "Integration" at
the end).

## Why

* Colab is already paid for (prepaid compute units), so its extra cost per job is $0. It should be
  tried first, and Runpod should only be used when Colab is busy, out of units or can't run the step.
* The phone, not this PC, runs and steers jobs and pushes results to the headset. So the phone
  needs the same keys and model access this PC has. They are the owner's own keys; nothing new is
  created except an optional Runpod "secret" entry (below).

## What is shared

Exactly five credentials, read from a fixed allowlist. The exporter never scans
`~/.secrets/api-keys/` (that folder holds many unrelated keys and passwords).

| Name in the bundle | What it is | Source on this PC | Used for |
|---|---|---|---|
| `runpod_api_key` | Runpod account API key | `~/.secrets/api-keys/runpod-key.txt` | phone creates/deletes pods, reads the volume, creates the `hm_hf_token` Runpod secret |
| `hf_token` | Hugging Face token (gated `facebook/sam3.1` access) | `~/.secrets/api-keys/sam3d-body-key-hf.txt` | downloading gated weights when a cache is cold |
| `colab_oauth` | Google Colab CLI sign-in (OAuth refresh token, "authorized_user" JSON) | system keyring, service `google-colab-cli`, user `oauth_token` | the orchestrator pod runs `colab new / ssh / stop` |
| `rclone_drive` | the `[hmdrive]` section of rclone.conf only | `~/.config/rclone/rclone.conf` | Drive cache `hmdrive:hm-farm/cache` and Drive transfer for Colab |
| `ssh_key` | `~/.ssh/runpod_dancecap` + `.pub` (ed25519) | `~/.ssh/` | ssh into Runpod pods; also accepted by `colab ssh` |

Not shared: anything else in `~/.secrets/`, the Runpod S3 key (doesn't exist yet), the Colab
`sessions.json` (short-lived, pods make their own).

## Where it is stored

* **This PC**: unchanged. The bundle exists only in memory while it is being sent to the phone.
  No temp file is written, and no value goes on a command line or is printed.
* **Phone** (`dev.hm.intake`): each secret is its own file in the app's private storage,
  `files/secrets/<name>.bin`, encrypted with AES-256-GCM. The encryption key lives in the Android
  Keystore (`hm_vault_v1`, StrongBox when available), can't be exported, and never leaves the
  phone's secure hardware. `files/secrets/meta.json` lists names, kinds and short fingerprints
  only. App backup is off (`allowBackup=false`), so nothing goes to Google backup. Uninstalling
  the app destroys the Keystore key, so after a reinstall run the provisioning command again.
* **Orchestrator pod** (a small Runpod CPU pod that the phone starts per job): the secrets it
  needs are written to `/root/.config/...` with mode 600 on the pod's own disk, never on the shared
  network volume, and wiped when the pod exits. The pod deletes itself at the end.
* **GPU pods / Colab VMs**: receive only the HF token, and only when a weight cache is cold, through
  ssh stdin to `/tmp` and removed afterwards (today's pattern), or through the Runpod secret reference
  `{{ RUNPOD_SECRET_hm_hf_token }}`.

## Provisioning the phone (one command)

Plug the Pixel in by USB (USB debugging on, the debug ClassCap build installed), then on this PC:

```
cd ~/Projects/HeadMovement/dancecap
../.venv/bin/python -m dancecap.credentials provision-phone            # one phone plugged in
../.venv/bin/python -m dancecap.credentials provision-phone --serial S # pick a phone
../.venv/bin/python -m dancecap.credentials provision-phone --dry-run  # list what would be sent
```

What it does:
1. Reads the five sources above. The Colab sign-in is read from the keyring by the Colab tool's own
   Python. Your login keyring must be unlocked, which it is after a normal desktop login.
2. Builds the bundle in memory and pipes it straight into the app's private folder:
   `adb exec-in run-as dev.hm.intake sh -c 'umask 077; mkdir -p files/secrets-import && cat > files/secrets-import/bundle.json.part && mv ...'`.
   Nothing goes through `/data/local/tmp`, the share sheet or shared storage. If the transfer fails,
   the PC removes `bundle.json.part` straight away. The app also wipes any `.part` file it finds that
   is more than 10 minutes old.
3. Prints one line per credential: name, kind and an 8-character fingerprint, never the value.
4. Starts the app. On start, or from Settings > Credentials > Import, the app encrypts each secret
   into the vault, overwrites the import file and deletes it. This happens even if the import fails.
   Settings shows the same names and fingerprints, so you can check they match.

Re-run it any time a key changes. Re-running replaces credentials with the same name.
`run-as` only works with the debug build. A release build would need another route, such as
scanning a QR code; that isn't built.

## Revoking

| Credential | How to revoke | Effect |
|---|---|---|
| Phone copy of everything | Settings > Credentials > Forget all (or uninstall the app) | phone can no longer start jobs |
| `runpod_api_key` | runpod.io > Settings > API Keys > delete the key, create a new one, update `runpod-key.txt`, re-provision | every copy dies at once |
| `hf_token` | huggingface.co > Settings > Access Tokens > revoke | every copy dies |
| `colab_oauth` | myaccount.google.com/permissions > "Google Cloud SDK" > remove access (or `colab logout` on this PC, then sign in again) | **all** copies die, including this PC's; sign in again with `colab auth` and re-provision |
| `rclone_drive` | myaccount.google.com/permissions > "rclone" > remove access, then `rclone config reconnect hmdrive:` and re-provision | every copy dies |
| `ssh_key` | remove the public key from runpod.io > Settings > SSH Public Keys; make a new key | old copies can't log in to new pods |
| Runpod secret `hm_hf_token` | runpod.io > Secrets > delete | pods stop receiving the HF token |

## Risks (accepted, stated plainly)

* **The phone becomes a full key holder.** Whoever unlocks the phone and can run code as the app
  could use these keys. The Keystore stops the files being copied off and decrypted elsewhere. It
  does not stop the app itself using them.
* **The Colab sign-in is broad.** Its scopes include `cloud-platform` (any Google Cloud project you can
  reach) and `drive.file`. It is the same sign-in the Colab CLI already uses on this PC. Revoking it is
  all or nothing.
* **The rclone Drive token has full Drive scope** (`scope = drive`), not just the `hm-farm` folder.
* **The orchestrator pod holds the account Runpod key while it runs.** It needs the key to create GPU
  pods. The key is passed as a Runpod secret reference where possible, so it never appears in the pod's
  listed settings. If secret references turn out not to work on pod create, it is passed by ssh stdin,
  not as plain env. Either way it is wiped when the pod exits.
* **Colab on AI Pro can reclaim a VM** with no background execution. Only steps that can resume
  (per-command `.done` markers, outputs synced after each command) are sent to Colab; other steps go to
  Runpod.
* **Undocumented Colab interfaces.** The CLI is Google's own, but its backend calls are private and could
  change. If Colab stops working, the router falls back to Runpod automatically.

## Colab-first job flow

```
phone ──(Runpod key)──> CPU orchestrator pod (cpu3c/cpu5c x4, EU-RO-1, hm-farm volume mounted)
   orch: materialize credentials -> colab --auth adc usage
     ├─ Colab has units and the step fits -> colab new --gpu <best> ; inputs via Drive (hmdrive:hm-farm/xfer)
     │       or ssh tar stream ; env/weights from hmdrive:hm-farm/cache ; run ; outputs back ; colab stop
     └─ else / Colab fails to start -> next Runpod offer (GPU pod on the hm-farm volume), as today
   orch: publish shelf -> phone pulls results -> phone pushes to headset
   orch: colab stop any leftover session, wipe secrets, delete itself
```

* **Ranking**: speed first, then cost. Prepaid Colab costs $0 per job, so a Colab GPU at least as fast as
  the Runpod alternative wins.
* **G4 note**: G4 (RTX PRO 6000 Blackwell) ranks first on speed, but the current GPU envs (torch 2.5.1,
  CUDA 12.4) have no Blackwell kernels. Until a Blackwell env is built, routed steps carry
  `max_cc=9.0`, so Colab A100 or L4 is picked instead. Building a cu128 env is a separate task.
* **One Colab at a time**: the account has one quota, so the orchestrator takes a lease file on the
  volume (`hm/orch/colab.lease`) before `colab new`. A second concurrent job goes to Runpod.

### Costs (estimates)

| Item | Rate | Typical per job |
|---|---|---|
| CPU orchestrator, cpu3c/cpu5c x4 | $0.12-0.14 / h | $0.05-0.15 |
| Colab L4 (measured) | ~2.3 units / h | 1-3 units, $0 extra (prepaid) |
| Colab A100 40/80 GB | ~5.4 / 7.5 units / h | prepaid |
| Colab G4 (once the env supports it) | ~8.7 units / h | prepaid |
| Runpod GPU fallback | per offer, as today | as today |
| Drive / volume storage | already paid | none extra |

## Pod side: `materialize`

On the orchestrator pod (or any Linux box):

```
python -m dancecap.credentials materialize --from-env     # values from HM_CRED_* env vars
python -m dancecap.credentials materialize --from-stdin   # one bundle JSON on stdin
python -m dancecap.credentials wipe                       # remove everything it wrote
```

It writes, with mode 600 (directories 700):
* `~/.config/hm/colab_adc.json`: authorized_user JSON. Then commands use
  `GOOGLE_APPLICATION_CREDENTIALS=... colab --auth adc ...`. As a fallback it also writes
  `~/.config/colab-cli/token.json` with `PYTHON_KEYRING_BACKEND=keyring.backends.fail.Keyring`.
* `~/.config/rclone/rclone.conf`: the `[hmdrive]` section.
* `~/.ssh/runpod_dancecap(.pub)`.
* `~/.config/hm/hf_token`.
* `~/.config/hm/cred.env`: shell exports (`RUNPOD_ACCOUNT_KEY_FILE`, `HF_TOKEN_FILE`,
  `GOOGLE_APPLICATION_CREDENTIALS`, `PYTHON_KEYRING_BACKEND`, `RCLONE_CONFIG`). It holds paths only,
  no values.

It prints only names and fingerprints. `wipe` overwrites and deletes each file; the orchestrator calls it
from its EXIT trap. `materialize` will not write through a symlink. `wipe` only deletes files listed in the
manifest that are under `--home`, and for a symlink it removes the link but never touches the file it points
to. `wipe` leaves `~/.config/colab-cli/colab.log` in place. That log holds no tokens, only the CLI's public
OAuth client id.

## Owner to-do

1. Check that the Runpod API key has the **secrets:write** scope (Runpod console > API Keys). If not,
   create a key that has it and save it to `~/.secrets/api-keys/runpod-key.txt`. Without it, the HF token
   goes to pods by ssh stdin instead.
2. Run `provision-phone` once with the Pixel plugged in, then check that the fingerprints in
   Settings > Credentials match.
3. Optional: create a Runpod S3 key, only if we later move job inputs through S3.
