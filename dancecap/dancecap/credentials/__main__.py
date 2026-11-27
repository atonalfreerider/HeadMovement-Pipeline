"""python -m dancecap.credentials {check,export,provision-phone,materialize,wipe}

Exit codes: 0 ok, 1 usage/bundle error, 2 missing source, 3 adb error. Every line printed goes through
REDACTOR.scrub; there is no mode that writes a value to plain stdout (export writes only to an explicit fd >= 3).
"""
from __future__ import annotations

import argparse
import logging
import os
import sys

from . import adb, bundle, materialize, sources
from .redact import REDACTOR, install_redacting_handler

EXIT_OK, EXIT_USAGE, EXIT_MISSING, EXIT_ADB = 0, 1, 2, 3


def out(msg: str = "") -> None:
    print(REDACTOR.scrub(msg), flush=True)


def err(msg: str) -> None:
    print(REDACTOR.scrub(msg), file=sys.stderr, flush=True)


def _load(only: str | None, skip_missing: bool):
    specs = sources.select(only)
    loaded, _missing = sources.load(specs, skip_missing=skip_missing, warn=err)
    if not loaded:
        raise sources.MissingSource("all", "no credential source available")
    return bundle.build(loaded)


def _print_summary(d: dict, *, names_only: bool = False) -> None:
    for name, kind, fp in bundle.summary(d):
        out(f"  {name}" if names_only else f"  {name:<16} {kind:<16} fp={fp}")


def cmd_check(a) -> int:
    rc = EXIT_OK
    for spec in sources.select(a.only):
        ok, reason = sources.exists(spec)
        out(f"  {spec.name:<16} {'present' if ok else 'MISSING'}  {spec.source}" + ("" if ok else f"  ({reason})"))
        if not ok:
            rc = EXIT_MISSING
    return rc


def cmd_export(a) -> int:
    d = _load(a.only, a.skip_missing)
    data = bundle.to_bytes(d)
    if a.dry_run:
        out(f"bundle: {len(d['secrets'])} secrets, {len(data)} bytes (dry run, nothing written)")
        _print_summary(d)
        return EXIT_OK
    fd = a.stdout_json_to_fd
    if fd is None or fd < 3:
        err("export needs --dry-run or --stdout-json-to-fd N with N >= 3 (no plain stdout/stderr value mode)")
        return EXIT_USAGE
    view = memoryview(data)
    while view:
        n = os.write(fd, view)
        view = view[n:]
    err(f"wrote {len(d['secrets'])} secrets ({len(data)} bytes) to fd {fd}")
    return EXIT_OK


def cmd_provision_phone(a) -> int:
    d = _load(a.only, a.skip_missing)
    data = bundle.to_bytes(d)
    if a.dry_run:
        out(f"would push {len(d['secrets'])} secrets ({len(data)} bytes) to "
            f"/data/user/0/{adb.PACKAGE}/{adb.IMPORT_PATH}:")
        _print_summary(d, names_only=True)
        return EXIT_OK
    serial = adb.pick_serial(a.serial)
    adb.push_bundle(serial, data)
    out(f"pushed {len(d['secrets'])} secrets to {serial}:{adb.IMPORT_PATH} (mode 600)")
    _print_summary(d)
    if not a.no_launch:
        adb.launch_app(serial)
        out(f"launched {adb.ACTIVITY}; the app imports and deletes the bundle")
    return EXIT_OK


def cmd_materialize(a) -> int:
    d = materialize.load_from_env(warn=err) if a.from_env else materialize.load_from_stdin()
    res = materialize.write_all(d, a.home, force=a.force)
    for r in res:
        out(f"  {r['name']:<16} fp={r['fingerprint']}  " + ", ".join(r["paths"]))
    home = a.home or "~"
    out(f"source {home}/{materialize.CRED_ENV} to use them; `python -m dancecap.credentials wipe` removes them")
    return EXIT_OK


def cmd_wipe(a) -> int:
    removed = materialize.wipe(a.home)
    out(f"wiped {len(removed)} files")
    for p in removed:
        out(f"  {p}")
    return EXIT_OK


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="python -m dancecap.credentials", description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest="cmd", required=True)

    def sel(sp):
        sp.add_argument("--only", help="comma list of source names (default: all of " + ",".join(sources.NAMES) + ")")
        sp.add_argument("--skip-missing", action="store_true", help="warn about a missing source instead of failing")

    c = sub.add_parser("check", help="show which sources exist (names only)")
    c.add_argument("--only")
    c.set_defaults(fn=cmd_check)

    e = sub.add_parser("export", help="bundle the sources (dry run, or JSON to an explicit fd >= 3)")
    sel(e)
    g = e.add_mutually_exclusive_group(required=True)
    g.add_argument("--dry-run", action="store_true")
    g.add_argument("--stdout-json-to-fd", type=int, metavar="N")
    e.set_defaults(fn=cmd_export)

    pp = sub.add_parser("provision-phone", help="push the bundle into the ClassCap app over adb")
    sel(pp)
    pp.add_argument("--serial")
    pp.add_argument("--dry-run", action="store_true", help="list the secret names that would be pushed")
    pp.add_argument("--no-launch", action="store_true")
    pp.set_defaults(fn=cmd_provision_phone)

    m = sub.add_parser("materialize", help="write a bundle from env or stdin to files under --home")
    g = m.add_mutually_exclusive_group(required=True)
    g.add_argument("--from-env", action="store_true")
    g.add_argument("--from-stdin", action="store_true")
    m.add_argument("--home")
    m.add_argument("--force", action="store_true", help="replace existing files with different content")
    m.set_defaults(fn=cmd_materialize)

    w = sub.add_parser("wipe", help="zero and remove every materialized file")
    w.add_argument("--home")
    w.set_defaults(fn=cmd_wipe)
    return p


def main(argv=None) -> int:
    install_redacting_handler(logging.getLogger())
    a = parser().parse_args(argv)
    try:
        return a.fn(a)
    except sources.MissingSource as exc:
        err(f"missing source {exc.name}: {exc.reason}")
        return EXIT_MISSING
    except adb.AdbError as exc:
        err(f"adb error: {exc}")
        return EXIT_ADB
    except ValueError as exc:  # unknown --only name, BundleError
        err(f"error: {exc}")
        return EXIT_USAGE
    except materialize.MaterializeError as exc:
        err(f"error: {exc}")
        return EXIT_USAGE
    except Exception as exc:  # noqa: BLE001 - no raw traceback: its message could carry a value; scrub and exit
        err(f"error: unexpected {type(exc).__name__}: {exc}")
        return EXIT_USAGE


if __name__ == "__main__":
    sys.exit(main())
