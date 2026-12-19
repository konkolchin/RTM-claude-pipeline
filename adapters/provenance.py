#!/usr/bin/env python3.10
"""The provenance adapter of this project (contract: .core/contracts/README.md, section 3).

    provenance.py collect --run-dir DIR --out FILE --target T

DIR is the reference gate's run directory. `reference run` ran every case under
`rocprofv3 --kernel-trace --output-format csv -d DIR/trace/<case> -o run` with the card masked by
UUID, and recorded what it did in DIR/cases_run.json. For each case this adapter reads the kernel
trace (format: notes/captures/rocprofv3/, captured live) and declares three required markers:

  <case>:dispatched-on-target  at least one kernel dispatch, and every dispatch on an agent whose
                               agent_info Name is the target profile's arch (no CPU, no iGPU)
  <case>:time-loop-on-gpu      some kernel dispatched at least as many times as the case has time
                               steps (nt x shots): the solver's loop itself ran on the card
  <case>:program-clean         the program exited 0 with no error line

backend is `hip`, chosen explicitly (the programs are HIP-only after the port: there is no CPU
path to fall back to). device_uuid is the UUID the run was masked to. Exit 0 wrote the report;
2 could not run (no run record).
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import build as b  # noqa: E402

# Time steps per case: nt x shots run (upstream nt; shots per rtm_cases / D07).
STEPS = {"tti2d_acousticFD": 801 * 1, "tti2d_elasticFD": 3501 * 2, "tti2d_acousticRTM": 9001 * 2,
         "vti2d_FD": 2001 * 5, "vti2d_RTM": 2001 * 5, "vti3Dfd": 1501 * 1, "vti3Drtm": 1501 * 1}


def agent_names(trace: Path) -> dict[str, str]:
    """'Agent <Logical_Node_Id>' -> agent Name (gfx1100, CPU model, ...)."""
    out = {}
    with open(trace / "run_agent_info.csv", newline="") as fh:
        for r in csv.DictReader(fh):
            out[f"Agent {r['Logical_Node_Id']}"] = r["Name"]
    return out


def dispatches(trace: Path) -> list[tuple[str, str]]:
    with open(trace / "run_kernel_trace.csv", newline="") as fh:
        return [(r["Agent_Id"], r["Kernel_Name"]) for r in csv.DictReader(fh) if r.get("Kind") == "KERNEL_DISPATCH"]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("verb", choices=["collect"])
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--target", default="gfx1100")
    a = ap.parse_args(argv)
    run_dir = Path(a.run_dir)
    rec = run_dir / "cases_run.json"
    if not rec.is_file():
        print(f"provenance: no run record {rec}", file=sys.stderr)
        return 2
    summary = json.loads(rec.read_text())
    try:
        arch = b.target_arch(a.target)
    except FileNotFoundError as e:
        print(f"provenance: {e}", file=sys.stderr)
        return 2
    mask = summary.get("mask")
    uuid = mask.get("ROCR_VISIBLE_DEVICES") if isinstance(mask, dict) else None
    markers = []
    for cid, c in sorted(summary.get("cases", {}).items()):
        trace = Path(c["trace"])
        try:
            names = agent_names(trace)
            disp = dispatches(trace)
        except (OSError, KeyError) as e:
            names, disp = {}, []
            err = f"trace unreadable: {e}"
        else:
            err = ""
        agents = Counter(names.get(ag, f"unknown:{ag}") for ag, _ in disp)
        on_target = bool(disp) and set(agents) == {arch}
        per_kernel = Counter(k for _, k in disp)
        top = per_kernel.most_common(1)[0] if per_kernel else ("", 0)
        rel = lambda p: str(Path(p).relative_to(run_dir)) if str(p).startswith(str(run_dir)) else str(p)  # noqa: E731
        markers += [
            {"name": f"{cid}:dispatched-on-target", "required": True, "observed": on_target,
             "evidence": err or f"{rel(trace / 'run_kernel_trace.csv')}: {len(disp)} dispatches on {dict(agents)}"},
            {"name": f"{cid}:time-loop-on-gpu", "required": True, "observed": top[1] >= STEPS.get(cid, 1),
             "evidence": err or f"{rel(trace / 'run_kernel_trace.csv')}: '{top[0].split('(')[0]}' x{top[1]} "
                                f">= {STEPS.get(cid)} steps"},
            {"name": f"{cid}:program-clean", "required": True,
             "observed": c.get("exit") == 0 and not c.get("errors") and not c.get("missing"),
             "evidence": f"{rel(c.get('log', ''))}: exit {c.get('exit')}, errors {c.get('errors', [])[:3]}, "
                         f"missing {c.get('missing', [])}"},
        ]
    doc = {"schema_version": "provenance_report.v1",
           "executed_on_gpu": bool(markers) and all(m["observed"] for m in markers),
           "device_uuid": uuid, "backend": "hip", "markers": markers}
    out = Path(a.out)
    tmp = out.with_suffix(".tmp")
    tmp.write_text(json.dumps(doc, indent=1) + "\n")
    tmp.rename(out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
