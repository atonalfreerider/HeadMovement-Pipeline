"""python -m dancecap.cloudjob <command>

    run        (in the job's pod, from cloudjob_entry.sh) the job named by HM_JOB
    deploy     (PC) code, environments, weights and CURRENT.json onto the volume: --dry-run | --check | [--max-usd 4]
    links      (in a pod) the workspace's model / weight folders as local per-file links (inpod.prepare_links)
    fixtures   rewrite tests/fixtures/cloudjob/ (valid / invalid examples of the four schemas)
    validate   KIND FILE   check a document: KIND = current | spec | status | result | entry
"""
from __future__ import annotations

import json
import sys


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] in ("-h", "--help"):
        print(__doc__)
        return 0
    cmd, rest = argv[0], argv[1:]
    if cmd == "run":
        from .entry import main_run
        return main_run(rest[0] if rest else None)
    if cmd == "deploy":
        from .deploy import main as dmain
        return dmain(rest)
    if cmd == "links":
        from .inpod import prepare_links
        print(json.dumps(prepare_links(), indent=1, default=str))
        return 0
    if cmd == "fixtures":
        from .schema import write_fixtures
        for p in write_fixtures():
            print(p)
        return 0
    if cmd == "validate" and len(rest) == 2:
        from .schema import VALIDATORS
        errs = VALIDATORS[rest[0]](json.loads(open(rest[1], encoding="utf-8").read()))
        print("valid" if not errs else "\n".join(errs))
        return 0 if not errs else 1
    print(__doc__, file=sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
