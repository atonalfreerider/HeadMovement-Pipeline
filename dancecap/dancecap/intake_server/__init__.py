"""Phone intake server (Intake API v1, docs/PHONE_INTAKE.md and docs/PIXEL_INTAKE_AND_CLOUD_PLAYBACK.md 5).

A separate process from the Pipeline Monitor, bound to 127.0.0.1:8800 only:

    python -m dancecap.intake_server serve [--port 8800] [--no-launch]
    python -m dancecap.intake_server pair --device pixel [--url http://127.0.0.1:8800]
    python -m dancecap.intake_server pair --revoke pixel
    python -m dancecap.intake_server devices
    python -m dancecap.intake_server settings [--remote-host H] [--allow-login L] [--enable-remote|--disable-remote]
    python -m dancecap.intake_server upload --url URL --token T --label L [--take T ...] FILES...

The phone (ClassCap) uploads a class's videos in resumable 8 MiB chunks into work/intake/<batch>/media/, then submits
them: the server validates the take with pipeline.intake (dry run), writes spec.json and starts
`analyze <media> --take <take> --spec spec.json --detach` wrapped in local_jobs (visible on the monitor). It never
passes --yes or --max-cost: pod steps park until the owner approves them on the PC.
"""
from __future__ import annotations

API_VERSION = 1
CHUNK_BYTES = 8 << 20            # 8388608, the contract's chunk_bytes
DEFAULT_PORT = 8800
