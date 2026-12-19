#!/usr/bin/env python3.10
"""The test runner of this project (contract: .core/contracts/README.md, section 1).

    test_runner.py TREE --out FILE [--repeat N] [--target T]

Upstream ships no test suite. The tests are the seven program cases of rtm_cases.CASES
(decision D09), each run on the target card from the hipcc build of TREE. A case passes when the
program exits 0, prints no GPU or I/O error line (upstream's check_gpu_error exits 0 on a GPU
error, so the exit code alone proves nothing), and writes every output file the frozen reference
lists, with the frozen element count and no NaN or Inf. Correctness of the values is the
reference gate's (D08), not this one's.

runner_kind is `none`: no core rule pack fits these tests, so a red test escalates to the human.
Exit 1 when a program started and died before its outputs could be judged (a crash, an error
line, a missing output) in every case of a repeat; 2 when nothing could run.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import build as b  # noqa: E402
import reference as ref  # noqa: E402
import rtm_cases as rc  # noqa: E402


def run_once(bindir: Path, run_root: Path, frozen: dict, env: dict) -> dict:
    results = {}
    for cid, fz in frozen["cases"].items():
        case = rc.CASE_BY_ID[cid]
        rd = run_root / cid
        res = rc.run_program(case, bindir / case["program"], rd, extra_env=env)
        problems = list(res["error_lines"])
        crashed = bool(problems)
        for name, f in fz["files"].items():
            p = rd / name
            if not p.exists():
                problems.append(f"missing output {name}")
                crashed = True
                continue
            st = rc.rtmstat("stats", str(p), *rc.adcig_args(case, name))
            if st["count"] != f["count"]:
                problems.append(f"{name}: {st['count']} values, expected {f['count']}")
            if st["nonfinite"]:
                problems.append(f"{name}: {st['nonfinite']} NaN/Inf values")
        for p in rd.glob("*.dat"):
            p.unlink()
        results[cid] = {"problems": problems, "crashed": crashed}
    return results


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("tree")
    ap.add_argument("--out", required=True)
    ap.add_argument("--repeat", type=int, default=1)
    ap.add_argument("--target", default="gfx1100")
    a = ap.parse_args(argv)
    out = Path(a.out)
    try:
        frozen = json.loads(ref.read_ref("cases.json"))
    except Exception as e:  # noqa: BLE001
        print(f"test_runner: cannot read the frozen refs/cases.json: {e}", file=sys.stderr)
        return 2
    try:
        arch = b.target_arch(a.target)
        bindir, log = b.cached_build(Path(a.tree), arch)
    except FileNotFoundError as e:
        print(f"test_runner: {e}", file=sys.stderr)
        return 2
    if bindir is None:
        print("test_runner: the port does not build; see the build gate\n" + log[-4000:], file=sys.stderr)
        return 2
    env = {}
    if not os.environ.get("ROCR_VISIBLE_DEVICES"):
        uuid = ref.card_uuid(arch)
        if uuid is None:
            print(f"test_runner: cannot name exactly one {arch} card to mask to", file=sys.stderr)
            return 2
        env["ROCR_VISIBLE_DEVICES"] = uuid
    repeats = max(1, a.repeat)
    runs = [run_once(bindir, out.parent / "cases" / f"r{r}", frozen, env) for r in range(repeats)]
    if all(all(c["crashed"] for c in run.values()) for run in runs):
        for cid, c in runs[0].items():
            print(f"test_runner: {cid}: {'; '.join(c['problems'][:5])}", file=sys.stderr)
        return 1
    tests = []
    for cid in frozen["cases"]:
        failed = [run[cid] for run in runs if run[cid]["problems"]]
        tests.append({"id": f"case/{cid}", "outcome": "failed" if failed else "passed",
                      "message": "; ".join(failed[0]["problems"][:10]) if failed else "",
                      "repeats_failed": len(failed)})
    doc = {"schema_version": "test_run.v1", "runner_kind": "none", "executed": len(tests),
           "repeats": repeats, "tests": tests, "diagnostics": []}
    tmp = out.with_suffix(".tmp")
    tmp.write_text(json.dumps(doc, indent=1) + "\n")
    tmp.rename(out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
