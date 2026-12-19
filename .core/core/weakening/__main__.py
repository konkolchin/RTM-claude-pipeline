"""`aec core.weakening VERB`: the commands of the weakening package.

    python3.10 -I <core>/bin/aec core.weakening approve --root R --sha256 S --decided-by NAME --rationale TEXT

  approve   the person approves exactly one test-surface change, by its hash (core.weakening.approve)

The gate itself runs as `core.weakening.run`.
"""
from __future__ import annotations

import argparse
import sys


def main(argv: list[str]) -> int:
    if argv and argv[0] == "approve":
        from core.weakening import approve
        return approve.main(argv[1:])
    ap = argparse.ArgumentParser(prog="python3.10 -I <core>/bin/aec core.weakening",
                                 description="the weakening package's commands; the gate is core.weakening.run")
    sub = ap.add_subparsers(dest="verb", required=True)
    sub.add_parser("approve", help="the person approves exactly one test-surface change, by its hash")
    try:
        ap.parse_args(argv)
    except SystemExit as exc:
        return 2 if exc.code else 0
    return 2


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
