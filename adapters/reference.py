#!/usr/bin/env python3.10
"""The reference adapter of this project (contract: .core/contracts/README.md, section 2).

    reference.py TREE build --out DIR
    reference.py TREE run --out FILE --target T

build -- the frozen reference, by an independent path with no GPU (decisions D02, D06): the
  PINNED upstream commit (pins.yaml, fetched here, never the patched tree) is rewritten by
  tools/cu2cpu.py, compiled by g++ against tools/cuda_cpu.h and run on the CPU for every case of
  rtm_cases.CASES. For every output file it writes a prime-strided sample to
  DIR/samples/<case>/<file>.bin, the case table to DIR/cases.json, and DIR/expected.json with
  the metrics of D08 under the tolerances of scope correctness.tolerances (D03).
run -- the target computation: the programs built with hipcc from TREE, run on the target card
  under rocprofv3 --kernel-trace (the provenance), and compared with the frozen samples. Writes
  MEASURED values only. Exit 1 when a program started and failed (exit code, an error line, a
  missing output); 2 when it could not run (no build, no refs, no card).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rtm_cases as rc  # noqa: E402

# The tolerances of scope correctness.tolerances (D03), as the metrics of D08.
TOL_L2_REL = 1.0e-4
TOL_RELERR = 1.0e-4
TOL_MAXERR = 1.0e-3
# The RTM images (2D migration images and every angle gather): 3e-2 for l2, relerr_l2 and maxerr,
# the person's decision of 2026-12-19 (kkolchin4). Their cancellation and angle binning make them
# move by up to ~2e-2 under a change of rounding alone (the frozen CPU code rebuilt with FMA).
TOL_RTM_IMAGE = 3.0e-2
RTM_IMAGE_FILES = {
    ("tti2d_acousticRTM", "BP_migration.dat"), ("tti2d_acousticRTM", "BP_adcigs.dat"),
    ("vti2d_RTM", "migration.dat"), ("vti2d_RTM", "adcigs.dat"),
    ("vti2d_RTM", "smiled_adcigs.dat"), ("vti2d_RTM", "stkadcigs.dat"),
    ("vti3Drtm", "waxian_adcigs.dat"),
}


# ---------------------------------------------------------------- build (CPU, no GPU)

def pinned_source() -> tuple[str, str]:
    import yaml
    pins = yaml.safe_load((rc.ROOT / "pins.yaml").read_text())
    src = pins["sources"]["rtm"]
    return src["repo"], src["sha"]


def fetch_pinned(dest: Path) -> Path:
    repo, sha = pinned_source()
    if not (dest / ".git").is_dir():
        if dest.exists():
            shutil.rmtree(dest)
        subprocess.run(["git", "clone", "-q", repo, str(dest)], check=True)
    subprocess.run(["git", "-C", str(dest), "checkout", "-q", "--detach", sha], check=True)
    head = subprocess.run(["git", "-C", str(dest), "rev-parse", "HEAD"], capture_output=True,
                          text=True, check=True).stdout.strip()
    dirty = subprocess.run(["git", "-C", str(dest), "status", "--porcelain"], capture_output=True,
                           text=True, check=True).stdout.strip()
    if head != sha or dirty:
        raise RuntimeError(f"pinned source at {dest} is not clean at {sha} (HEAD {head}, dirty={bool(dirty)})")
    return dest


def build_cpu_programs(src: Path, out: Path) -> dict[str, Path]:
    out.mkdir(parents=True, exist_ok=True)
    bins = {}
    for name, cu in rc.PROGRAMS.items():
        cpp = out / f"{name}.cpp"
        ov = [f"--override={v}={e}" for v, e in rc.OVERRIDES.get(name, {}).items()]
        subprocess.run([sys.executable, "-I", str(rc.TOOLS / "cu2cpu.py"), str(src / cu), str(cpp), *ov],
                       check=True)
        exe = out / name
        subprocess.run(["g++", "-O2", "-std=c++17", "-fopenmp", "-w", f"-I{rc.TOOLS}", "-o", str(exe),
                        str(cpp), "-lm"], check=True)
        bins[name] = exe
    return bins


def do_build(outdir: Path) -> int:
    env_gpu = [k for k in ("ROCR_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES") if os.environ.get(k) not in (None, "")]
    src = fetch_pinned(rc.WORK / "refsrc")
    bins = build_cpu_programs(src, rc.WORK / "refbuild")
    outdir.mkdir(parents=True, exist_ok=True)
    samples = outdir / "samples"
    if samples.exists():
        shutil.rmtree(samples)
    table, metrics = {"schema": "rtm-cases.v1", "source": dict(zip(("repo", "sha"), pinned_source())),
                      "cases": {}}, []
    for case in rc.CASES:
        rd = rc.WORK / "refruns" / case["id"]
        print(f"[reference build] {case['id']} ...", flush=True)
        res = rc.run_program(case, bins[case["program"]], rd, extra_env={"OMP_NUM_THREADS": str(os.cpu_count())},
                             timeout=6 * 3600)
        if res["error_lines"] or not res["outputs"]:
            print(f"[reference build] {case['id']} failed on the CPU: {res['error_lines'][:5]} "
                  f"outputs={res['outputs']}", file=sys.stderr)
            return 2
        files = {}
        for name in res["outputs"]:
            rel = f"samples/{case['id']}/{name}.bin"
            (outdir / rel).parent.mkdir(parents=True, exist_ok=True)
            st = rc.rtmstat("stats", str(rd / name), *rc.adcig_args(case, name), "--sample-out", str(outdir / rel))
            files[name] = {"sample": rel, "stride": st["stride"], "count": st["count"], "judged": st["judged"],
                           "adcig": case["adcig"].get(name), "cpu_stats": st}
            m = lambda s: rc.metric_name(case["id"], name, s)  # noqa: E731
            image = (case["id"], name) in RTM_IMAGE_FILES
            t_l2, t_rel, t_max = (TOL_RTM_IMAGE,) * 3 if image else (TOL_L2_REL, TOL_RELERR, TOL_MAXERR)
            metrics += [
                {"name": m("count"), "reference": st["count"], "tolerance": 0, "kind": "abs"},
                {"name": m("nonfinite"), "reference": 0, "tolerance": 0, "kind": "abs"},
                {"name": m("l2"), "reference": st["l2"], "tolerance": t_l2, "kind": "rel"},
                {"name": m("relerr_l2"), "reference": 0, "tolerance": t_rel, "kind": "abs"},
                {"name": m("maxerr"), "reference": 0, "tolerance": t_max, "kind": "abs"},
            ]
            if st["nonfinite"]:
                print(f"[reference build] note: CPU reference {case['id']}/{name} has {st['nonfinite']} "
                      f"non-finite values", file=sys.stderr)
        table["cases"][case["id"]] = {"program": case["program"], "argv": case["argv"], "env": case["env"],
                                      "files": files}
        print(f"[reference build] {case['id']}: {len(files)} outputs", flush=True)
    (outdir / "cases.json").write_text(json.dumps(table, indent=1, sort_keys=True) + "\n")
    (outdir / "expected.json").write_text(json.dumps(
        {"schema_version": "reference_expected.v1", "metrics": metrics}, indent=1) + "\n")
    if env_gpu:
        print(f"[reference build] note: {env_gpu} set in the environment; the CPU build ignores them", file=sys.stderr)
    return 0


# ---------------------------------------------------------------- run (GPU)

def read_ref(rel: str) -> bytes:
    """refs/<rel>, re-hashed against refs/SHA256SUMS. In the project, through core.frozen.read_ref
    (which also checks SHA256SUMS against the commit); in the isolated delivery copy, where no core
    exists, by hashing the bytes against the copied SHA256SUMS here."""
    core = rc.ROOT / ".core"
    if (core / "core" / "frozen.py").is_file():
        if str(core) not in sys.path:
            sys.path.insert(0, str(core))
        from core.frozen import read_ref as _read_ref
        return _read_ref(rc.ROOT, rel)
    refs = rc.ROOT / "refs"
    sums = {}
    for line in (refs / "SHA256SUMS").read_text().splitlines():
        parts = line.split(None, 1)
        if len(parts) == 2:
            sums[parts[1].lstrip("*").strip()] = parts[0]
    data = (refs / rel).read_bytes()
    want = sums.get(rel) or sums.get(f"refs/{rel}")
    if want is None or hashlib.sha256(data).hexdigest() != want:
        raise RuntimeError(f"refs/{rel} is not listed in refs/SHA256SUMS or does not match it")
    return data


def card_uuid(arch: str) -> str | None:
    """The UUID of the one card of the target architecture, read from KFD's sysfs topology (no
    device is opened). None when there is not exactly one."""
    want = None
    try:
        major, minor, step = arch[3:-2], arch[-2], arch[-1]
        want = int(major) * 10000 + int(minor, 16) * 100 + int(step, 16)
    except (ValueError, IndexError):
        return None
    found = []
    for node in Path("/sys/class/kfd/kfd/topology/nodes").glob("*"):
        try:
            props = dict(ln.split()[:2] for ln in (node / "properties").read_text().splitlines() if ln.strip())
        except OSError:
            continue
        if int(props.get("gfx_target_version", 0)) == want and int(props.get("unique_id", 0)):
            found.append("GPU-%016x" % int(props["unique_id"]))
    return found[0] if len(found) == 1 else None


def do_run(tree: Path, out: Path, target: str) -> int:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import build as b
    run_dir = out.parent
    try:
        table = json.loads(read_ref("cases.json"))
    except Exception as e:  # noqa: BLE001 -- no frozen reference: could not run
        print(f"reference run: cannot read the frozen refs/cases.json: {e}", file=sys.stderr)
        return 2
    try:
        arch = b.target_arch(target)
        bindir, log = b.cached_build(tree, arch)
    except FileNotFoundError as e:
        print(f"reference run: {e}", file=sys.stderr)
        return 2
    if bindir is None:
        print("reference run: the port does not build; see the build gate\n" + log[-4000:], file=sys.stderr)
        return 2
    env = {}
    if not os.environ.get("ROCR_VISIBLE_DEVICES"):
        uuid = card_uuid(arch)
        if uuid is None:
            print(f"reference run: cannot name exactly one {arch} card to mask to", file=sys.stderr)
            return 2
        env["ROCR_VISIBLE_DEVICES"] = uuid
    rocprof = shutil.which("rocprofv3") or "/opt/rocm/bin/rocprofv3"
    # the mask the cases run under, named: set here, or the UUID the core's gate already set
    mask = {"ROCR_VISIBLE_DEVICES": env.get("ROCR_VISIBLE_DEVICES") or os.environ["ROCR_VISIBLE_DEVICES"]}
    # under core.profile the whole adapter already runs inside the core's rocprofv3 trace (it sets
    # ROCPROF_TMPDIR and traces into run_dir/trace): a second, nested rocprofv3 per case would write
    # its own run_*.csv into that same directory and the core's parse refuses two files per process
    # name. So the own per-case trace (the provenance's) is made only when no profiler is around.
    under_profiler = bool(os.environ.get("ROCPROF_TMPDIR"))
    measured, failures, summary = [], [], {"target": target, "arch": arch, "mask": mask,
                                           "bindir": str(bindir), "cases": {},
                                           "own_trace": not under_profiler}
    for cid, frozen in table["cases"].items():
        case = rc.CASE_BY_ID[cid]
        rd = run_dir / "cases" / cid
        trace = run_dir / "trace" / cid
        if under_profiler:
            prefix = []
        else:
            if trace.exists():
                shutil.rmtree(trace)
            prefix = [rocprof, "--kernel-trace", "--output-format", "csv", "-d", str(trace), "-o", "run", "--"]
        res = rc.run_program(case, bindir / case["program"], rd, prefix=prefix, extra_env=env)
        missing = [f for f in frozen["files"] if f not in res["outputs"]]
        summary["cases"][cid] = {"exit": res["exit"], "errors": res["error_lines"][:20],
                                 "outputs": res["outputs"], "missing": missing, "trace": str(trace),
                                 "log": res["log"]}
        if res["error_lines"] or missing:
            failures.append(f"{cid}: " + "; ".join(res["error_lines"][:5] + [f"missing output {m}" for m in missing]))
            continue
        for name, f in frozen["files"].items():
            with tempfile.NamedTemporaryFile(suffix=".bin", dir=run_dir, delete=False) as tmp:
                tmp.write(read_ref(f["sample"]))
            try:
                st = rc.rtmstat("compare", str(rd / name), "--sample", tmp.name, "--stride", str(f["stride"]),
                                *rc.adcig_args(case, name))
            finally:
                os.unlink(tmp.name)
            m = lambda s: rc.metric_name(cid, name, s)  # noqa: E731
            measured += [{"name": m("count"), "measured": st["count"]},
                         {"name": m("nonfinite"), "measured": st["nonfinite"]},
                         {"name": m("l2"), "measured": st["l2"]},
                         {"name": m("relerr_l2"), "measured": st["relerr_l2"]},
                         {"name": m("maxerr"), "measured": st["maxerr"]}]
            summary["cases"][cid].setdefault("stats", {})[name] = st
        # The outputs are judged; drop the big files so runs do not fill the disk.
        for p in rd.glob("*.dat"):
            p.unlink()
    (run_dir / "cases_run.json").write_text(json.dumps(summary, indent=1) + "\n")
    if failures:
        for f in failures:
            print(f"reference run: {f}", file=sys.stderr)
        return 1
    tmp = out.with_suffix(".tmp")
    tmp.write_text(json.dumps({"schema_version": "reference_measured.v1", "metrics": measured}, indent=1) + "\n")
    tmp.rename(out)
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("tree")
    ap.add_argument("verb", choices=["build", "run"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--target", default="gfx1100")
    a = ap.parse_args(argv)
    if a.verb == "build":
        try:
            return do_build(Path(a.out))
        except (subprocess.CalledProcessError, RuntimeError, OSError) as e:
            print(f"reference build: {e}", file=sys.stderr)
            return 2
    return do_run(Path(a.tree), Path(a.out), a.target)


if __name__ == "__main__":
    sys.exit(main())
