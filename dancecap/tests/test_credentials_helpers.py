"""Fixtures for the dancecap.credentials tests: a fake home under tmp_path, a fake Colab keyring command and a fake
adb on PATH. (Kept in a test_credentials* module because only those names are reserved for this package's tests.)"""
from __future__ import annotations

import json
import os
import stat
import sys
from pathlib import Path

RUNPOD = "rpa_FAKERUNPODKEY0123456789abcdefghijkl"
HF = "hf_FAKEHFTOKENabcdefghijklmnopqrstuv"
REFRESH = "1//fake-refresh-token-ZYXWVUTSRQ"
CLIENT_ID = "123456789-fakeclient.apps.googleusercontent.com"
CLIENT_SECRET = "GOCSPX-fakeClientSecret987"
ACCESS = "ya29.fake-access-token-abcdefghij"
DRIVE_TOKEN = '{"access_token":"ya29.drive-fake-access","token_type":"Bearer","refresh_token":"1//drive-fake-refresh","expiry":"2026-11-26T13:00:00Z"}'
DRIVE_SECRET = "GOCSPX-driveSecret55555"
PRIV_BODY = "b3BlbnNzaC1rZXktdjEAAAAABG5vbmUAAAAEbm9uZQAAAAAAAAABAAAAMwAAAAtzc2gtZW"
PRIV = f"-----BEGIN OPENSSH PRIVATE KEY-----\n{PRIV_BODY}\nFAKEPRIVATEKEYLINE2abcdefghijklmnop\n-----END OPENSSH PRIVATE KEY-----\n"
PUB = "ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAIFAKEPUBLICKEY test@host"
DECOY = "DECOY_SENTINEL_never_read_42424242"

COLAB_RECORD = {"token": ACCESS, "refresh_token": REFRESH, "token_uri": "https://oauth2.googleapis.com/token",
                "client_id": CLIENT_ID, "client_secret": CLIENT_SECRET,
                "scopes": ["https://www.googleapis.com/auth/colaboratory"], "universe_domain": "googleapis.com",
                "account": "owner@example.com", "expiry": "2026-11-26T13:00:00Z"}

SECRET_VALUES = (RUNPOD, HF, REFRESH, CLIENT_SECRET, ACCESS, DRIVE_SECRET, "1//drive-fake-refresh", PRIV_BODY,
                 "FAKEPRIVATEKEYLINE2abcdefghijklmnop", "ya29.drive-fake-access")

RCLONE_CONF = f"""[other]
type = s3
secret_access_key = OTHER_REMOTE_SECRET_777777

[hmdrive]
type = drive
client_id = {CLIENT_ID}
client_secret = {DRIVE_SECRET}
scope = drive
token = {DRIVE_TOKEN}
team_drive =
"""


def _w(p: Path, text: str, mode: int = 0o600) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text)
    os.chmod(p, mode)


def make_home(tmp_path: Path) -> Path:
    home = tmp_path / "_cred" / "home"
    _w(home / ".secrets/api-keys/runpod-key.txt", RUNPOD + "\n")
    _w(home / ".secrets/api-keys/sam3d-body-key-hf.txt", "  " + HF + "\n")
    _w(home / ".secrets/api-keys/aaa-decoy-key.txt", DECOY + "\n")  # never on the allowlist
    _w(home / ".secrets/api-keys/runpod-key.txt.bak", DECOY + "\n")
    _w(home / ".config/rclone/rclone.conf", RCLONE_CONF)
    _w(home / ".ssh/runpod_dancecap", PRIV)
    _w(home / ".ssh/runpod_dancecap.pub", PUB + "\n", 0o644)
    return home


def make_keyring_cmd(tmp_path: Path, record=COLAB_RECORD) -> str:
    """JSON argv for HM_CRED_COLAB_CMD: a script printing the keyring record (and noise on stderr)."""
    d = tmp_path / "_cred" / "bin"
    d.mkdir(parents=True, exist_ok=True)
    rec = d / "record.json"
    rec.write_text(record if isinstance(record, str) else json.dumps(record))
    script = d / "fake_keyring.py"
    script.write_text("import sys\nsys.stderr.write('keyring noise ' + open(sys.argv[1]).read())\n"
                      "sys.stdout.write(open(sys.argv[1]).read())\n")
    return json.dumps([sys.executable, "-I", str(script), str(rec)])


FAKE_ADB = r"""#!/bin/sh
# fake adb: records argv (one arg per line, record separated by ---), saves stdin of exec-in
log="$FAKE_ADB_DIR/argv.log"
for a in "$@"; do printf '%s\n' "$a" >> "$log"; done
printf -- '---\n' >> "$log"
if [ "$1" = "devices" ]; then
  printf 'List of devices attached\n'
  for s in $FAKE_ADB_DEVICES; do printf '%s\tdevice\n' "$s"; done
  printf 'EMU_OFFLINE\toffline\n'
  exit 0
fi
[ "$1" = "-s" ] && shift 2
case "$1" in
  shell)
    if [ "$2" = "-T" ]; then
      case "$*" in
        *"cat >"*) cat > "$FAKE_ADB_DIR/stdin.bin"; [ -n "$FAKE_ADB_FAIL" ] && { echo "run-as: package not debuggable $FAKE_ADB_FAIL" >&2; exit 1; }; exit 0 ;;
        *"stat -c"*) printf '%s\n' "${FAKE_ADB_MODE:-600}"; exit 0 ;;
        *) exit 0 ;;
      esac
    fi
    echo "Starting: Intent"; exit 0 ;;
esac
exit 0
"""


def make_fake_adb(tmp_path: Path) -> Path:
    d = tmp_path / "_cred" / "adbbin"
    d.mkdir(parents=True, exist_ok=True)
    p = d / "adb"
    p.write_text(FAKE_ADB)
    p.chmod(p.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    return d


def cred_env(tmp_path: Path, *, devices: str = "PIXEL123", rclone: str = "/nonexistent/rclone") -> dict:
    home = make_home(tmp_path)
    adb_dir = make_fake_adb(tmp_path)
    env = {k: v for k, v in os.environ.items() if not k.startswith("HM_CRED_") and k != "ANDROID_SERIAL"}
    env.update({
        "HOME": str(home), "HM_CRED_HOME": str(home), "HM_CRED_COLAB_CMD": make_keyring_cmd(tmp_path),
        "HM_CRED_RCLONE": rclone, "PATH": f"{adb_dir}:{env.get('PATH', '')}", "FAKE_ADB_DIR": str(adb_dir),
        "FAKE_ADB_DEVICES": devices, "PYTHONPATH": str(Path(__file__).resolve().parents[1]),
    })
    return env


def test_helpers_build_a_home(tmp_path):
    home = make_home(tmp_path)
    assert (home / ".ssh/runpod_dancecap").read_text() == PRIV
    assert json.loads(make_keyring_cmd(tmp_path))[0] == sys.executable
