"""amd.rocprof: rocprofv3 for core.profile (task P5 of the L2/L3 plan): the argv of the two passes,
the reading of their CSV output, and the counters per architecture.

The core never names this module (tests/unit/check_gates.py TARGET_LAYER): it reaches it through
the `profiler` provider of contracts/gates.yaml, which returns PROFILER below.

Two passes over one run of the reference adapter, each under the target's run_wrapper (which masks
the process tree to the one card by its UUID); core.profile runs the same adapter once more under
the wrapper alone, between them, for the profile's wall:

  * the trace pass times everything: kernel dispatches, memory copies, the HIP runtime API (whose
    first call places the start of init), with kernel names left mangled, so that they are the very
    symbols of the code objects core.profile.own_symbols reads;
  * the counter pass (pmc) is limited to the hot kernels by an anchored regex and to a few
    dispatches each (--kernel-iteration-range, default [1-3]); every counter is collected on
    device 0 only (`NAME:device=0`), because the host's integrated GPU crashes rocprofv3.

rocprofv3 names a kernel by its descriptor symbol, `<symbol>.kd` (`_Z7toy_addPKfS0_Pfi.kd`), and
matches --kernel-include-regex against that name: parse() gives the symbol without `.kd`, which
own_symbols also gives, and kernel_regex() builds a regex that matches the name the tool sees.

The switch spellings are those of `rocprofv3 --help` of rocprofv3 1.0.0 (ROCm 7.0.2) on the
development host; tests/fixtures/amd/gfx1100/rocprofv3/README.md records the capture.

Counters (COUNTERS): FETCH_SIZE and WRITE_SIZE are kilobytes moved by the L2 to and from memory
(the GL2C block); OccupancyPercent is SQ_WAVE_CYCLES over GRBM_GUI_ACTIVE. On gfx1100 all three read
0 at the perf level `auto` (measured, tests/fixtures/amd/gfx1100/rocprofv3/README.md), and a fixed
level needs root; the core has no clock setter (amd/clock_pinning.py is record-only), so at `auto`
they are not collected and are recorded unavailable with that reason: the profile is then the
trace alone. On a card whose level is fixed they are collected. A count the tool did not give is
never 0: core.profile turns a counter that reads 0 on every sampled dispatch into null with its
reason.

One pass may run several HIP processes: a reference adapter whose run is several programs (RTM's
is seven, one per case). Every process rocprofv3 profiles writes its own files when it ends, named
by -o; with one fixed name each process would write over the one before and the pass would hold the
last program alone. So -o carries the process id (PER_PROCESS, rocprofv3's %pid% placeholder, which
its --help names in the default `%hostname%/%pid%`), and parse() reads the files of every process
of the pass, merges their records, marks each record with the process it came from, and counts the
processes. A pass in which no process wrote a kernel trace or a counter collection is refused.

A nested profiler: rocprofv3 hands the profiled program ROCPROF_OUTPUT_PATH and
ROCPROF_OUTPUT_FILE_NAME (its -d and -o), appends its tool library to ROCP_TOOL_LIBRARIES and
LD_PRELOAD, and reads its own -d and -o defaults from the first two (rocprofv3 1.0.0, ROCm 7.0.2,
/opt/rocm/bin/rocprofv3: update_env and the -o/-d defaults). An adapter that runs its own rocprofv3
under the outer pass therefore either writes into the outer pass's directory under the outer
name (with no -d/-o of its own) or moves the program's records into its own directory (with them),
where the outer pass never sees them; and the tool library is loaded twice. So an adapter must
never wrap its program in a profiler of its own when ROCP_TOOL_LIBRARIES or ROCPROF_OUTPUT_PATH is
set: the outer pass is the profile. The second case leaves the outer pass with no process and is
refused here; the first is not told apart from a program of the adapter's own.

parse(out_dir) raises RocprofFormatError on any output it does not know: no CSV, a CSV whose
header lacks a column it reads, a value that is not a number, two files of one kind for one process,
no process at all.
"""
from __future__ import annotations

import csv
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from amd import toolchain

ROCPROF = toolchain.ROCM_ROOT / "bin" / "rocprofv3"
TOOL = "rocprofv3"
DEVICE_INDEX = 0                  # the one device rocprofv3 may count on (the iGPU crashes it)
DEFAULT_ITERATIONS = "[1-3]"
ITERATIONS = re.compile(r"^\[([1-9][0-9]{0,3})-([1-9][0-9]{0,3})\]$")
MAX_SAMPLED = 16                  # dispatches per kernel the counter pass may sample
COUNTER_NAME = re.compile(r"^[A-Za-z][A-Za-z0-9_]*$")
PER_PROCESS = "%pid%"             # rocprofv3's placeholder in -o: each process writes its own files
TRACE_NAME = "trace_" + PER_PROCESS  # -o of the trace pass: <dir>/trace_<pid>_kernel_trace.csv, ...
PMC_NAME = "pmc_" + PER_PROCESS
VERSION_TIMEOUT_S = 60
BLIT_PREFIX = "__amd_rocclr_"     # the HIP runtime's own copy and fill kernels: copies, not kernels
KD_SUFFIX = ".kd"                 # rocprofv3's kernel name: the descriptor symbol, <symbol>.kd
# rocprofv3 1.0.0 writes .rocprofv3/<pid>-<pid>-counter_values.dat into its working directory on
# every counter pass; a profiled adapter runs in the project root, so the file would land there.
# This variable moves it (measured on the card 2026-12-15: nothing left in the cwd).
SCRATCH_ENV = "ROCPROF_TMPDIR"

# What each argv switch is, so a reader of the profile's tool.argv sees why it is there.
TRACE_SWITCHES = (
    "--kernel-trace",             # KERNEL_DISPATCH records: the kernels' intervals
    "--memory-copy-trace",        # MEMORY_COPY records: the copies' intervals
    "--hip-runtime-trace",        # HIP runtime API records: the first one starts init
    "--stats",                    # per-kernel totals beside the trace (kept for a reader)
    "--mangled-kernels",          # names as the code objects' symbols, never demangled
)


class RocprofError(ValueError):
    """An argv the counter pass refuses to build, or a profiler fact that cannot be read."""


class RocprofFormatError(RocprofError):
    """rocprofv3 output this module does not know (core.profile: never a guess)."""


# -- the counters per architecture ------------------------------------------------------------

# field -> (counter, scale to the profile's unit). Bytes: FETCH_SIZE and WRITE_SIZE are kilobytes.
# Occupancy: the counter is a percentage.
COUNTERS: dict[str, dict] = {
    "gfx1100": {
        "fields": {
            "bytes_read": {"counter": "FETCH_SIZE", "scale": 1024.0},
            "bytes_written": {"counter": "WRITE_SIZE", "scale": 1024.0},
            "occupancy": {"counter": "OccupancyPercent", "scale": 0.01},
        },
        # rocprofv3 fails a pass whose counters cannot be collected together: one pass per group.
        # gfx11 has four GL2C counters, so the two byte counts go in passes of their own.
        "passes": (("FETCH_SIZE",), ("WRITE_SIZE",), ("OccupancyPercent",)),
        # Read 0 on every dispatch at perf level auto (rocprofv3 1.0.0, ROCm 7.0.2, 2026-12-15): the
        # GL2C counters, and OccupancyPercent, whose SQ_WAVE_CYCLES and GRBM_GUI_ACTIVE read 0 as
        # well; SQ_WAVES and SQ_BUSY_CYCLES do not. By counter, not by block.
        "zero_at_auto": ("FETCH_SIZE", "WRITE_SIZE", "OccupancyPercent"),
    },
}


def counter_plan(arch: str, perf_level: str | None) -> dict:
    """{"fields": ..., "passes": [[counter, ...], ...], "unavailable": {counter: reason}} for `arch`
    at `perf_level` (None: not read). A counter that reads 0 at `auto` is not collected at `auto`
    or when the level was not read; an arch with no entry collects nothing."""
    plan = COUNTERS.get(arch)
    if plan is None:
        return {"fields": {}, "passes": [], "unavailable": {}}
    zero = set(plan.get("zero_at_auto", ()))
    unavailable: dict[str, str] = {}
    if perf_level is None or perf_level == "auto":
        state = "was not read" if perf_level is None else "is auto"
        for field in plan["fields"].values():
            if field["counter"] in zero:
                unavailable[field["counter"]] = (f"it reads 0 on {arch} at perf level auto, and the card's perf "
                                                 f"level {state}; the core sets no clock (a fixed level needs root)")
    passes = [list(p) for p in plan["passes"] if not set(p) & set(unavailable)]
    return {"fields": {k: dict(v) for k, v in plan["fields"].items()}, "passes": passes,
            "unavailable": unavailable}


# -- argv -------------------------------------------------------------------------------------

def _out(out_dir) -> str:
    return str(Path(out_dir))


def _device(device_index: int) -> int:
    if isinstance(device_index, bool) or not isinstance(device_index, int) or device_index != DEVICE_INDEX:
        raise RocprofError(f"device {device_index!r}: rocprofv3 counts on device {DEVICE_INDEX} only (the "
                           f"integrated GPU crashes it); the run's mask leaves the target card as device 0")
    return DEVICE_INDEX


def trace_argv(out_dir, *, device_index: int) -> list[str]:
    """rocprofv3 and its switches for the trace pass, writing CSV under `out_dir`; the caller puts
    `--` and the program after it."""
    _device(device_index)
    return [str(ROCPROF), *TRACE_SWITCHES, "-f", "csv", "-d", _out(out_dir), "-o", TRACE_NAME]


def pmc_argv(out_dir, *, counters, kernel_regex: str, iterations: str = DEFAULT_ITERATIONS,
             device_index: int) -> list[str]:
    """rocprofv3 and its switches for one counter pass: `counters` on device 0, only the kernels
    `kernel_regex` matches, only the dispatches `iterations` names ([a-b], at most MAX_SAMPLED)."""
    dev = _device(device_index)
    names = list(counters)
    if not names or any(not isinstance(c, str) or not COUNTER_NAME.match(c) for c in names):
        raise RocprofError(f"counters {names!r}: one or more plain counter names")
    if not isinstance(kernel_regex, str) or not kernel_regex.strip():
        raise RocprofError("the counter pass needs a kernel regex: it never counts every kernel")
    try:
        re.compile(kernel_regex)
    except re.error as exc:
        raise RocprofError(f"kernel regex {kernel_regex!r}: {exc}") from None
    m = ITERATIONS.match(iterations if isinstance(iterations, str) else "")
    if not m or not 1 <= int(m.group(1)) <= int(m.group(2)) or int(m.group(2)) - int(m.group(1)) >= MAX_SAMPLED:
        raise RocprofError(f"iterations {iterations!r}: [a-b] with 1 <= a <= b and at most {MAX_SAMPLED} dispatches")
    return [str(ROCPROF), "--pmc", *[f"{c}:device={dev}" for c in names],
            "--kernel-include-regex", kernel_regex, "--kernel-iteration-range", iterations,
            "--mangled-kernels", "-f", "csv", "-d", _out(out_dir), "-o", PMC_NAME]


def kernel_regex(names) -> str:
    """The --kernel-include-regex of a counter pass for exactly the kernel symbols `names`:
    anchored, each name escaped, and the `.kd` of the name rocprofv3 matches against optional."""
    names = sorted(set(names)) if not isinstance(names, str) else [names]
    if not names or any(not isinstance(n, str) or not n for n in names):
        raise RocprofError(f"kernel names {names!r}: one or more non-empty symbols")
    return "^(" + "|".join(re.escape(n) for n in names) + ")(" + re.escape(KD_SUFFIX) + ")?$"


def symbol(name: str) -> str:
    """The code object's kernel symbol of a rocprofv3 kernel name: its `.kd` dropped."""
    return name[:-len(KD_SUFFIX)] if name.endswith(KD_SUFFIX) and len(name) > len(KD_SUFFIX) else name


# -- the output -------------------------------------------------------------------------------

# kind -> (file stem, the columns read). A file of a kind the pass enabled must be there.
KINDS = {
    "kernels": ("kernel_trace", ("Kind", "Agent_Id", "Kernel_Name", "Correlation_Id", "Start_Timestamp",
                                 "End_Timestamp", "Workgroup_Size_X", "Workgroup_Size_Y", "Workgroup_Size_Z",
                                 "Grid_Size_X", "Grid_Size_Y", "Grid_Size_Z")),
    "copies": ("memory_copy_trace", ("Kind", "Direction", "Start_Timestamp", "End_Timestamp")),
    "api": ("hip_api_trace", ("Domain", "Function", "Start_Timestamp", "End_Timestamp")),
    "counters": ("counter_collection", ("Dispatch_Id", "Kernel_Name", "Counter_Name", "Counter_Value")),
}
KNOWN_STEMS = ("kernel_trace", "memory_copy_trace", "hip_api_trace", "counter_collection", "agent_info",
               "kernel_stats", "memory_copy_stats", "hip_api_stats", "domain_stats")


def _files(out_dir: Path, stem: str) -> dict[str, Path]:
    """The pass's `*_<stem>.csv` files by the process that wrote them: the name before `_<stem>.csv`
    (-o with its %pid% filled in). Two files of one kind under one process name are refused."""
    by: dict[str, Path] = {}
    for p in sorted(out_dir.rglob(f"*_{stem}.csv")):
        if not p.is_file() or p.is_symlink():
            continue
        process = p.name[:-len(f"_{stem}.csv")]
        if process in by:
            raise RocprofFormatError(f"{out_dir}: two *_{stem}.csv files of the process {process!r} "
                                     f"({by[process].relative_to(out_dir)}, {p.relative_to(out_dir)}); one "
                                     f"process writes one")
        by[process] = p
    return by


def _rows(path: Path, columns) -> list[dict]:
    try:
        with path.open(newline="", encoding="utf-8") as fh:
            reader = csv.DictReader(fh)
            header = reader.fieldnames or []
            lacking = [c for c in columns if c not in header]
            if lacking:
                raise RocprofFormatError(f"{path.name}: no column {', '.join(lacking)} in its header "
                                         f"({', '.join(header[:8])}{', ...' if len(header) > 8 else ''})")
            return list(reader)
    except (OSError, UnicodeDecodeError, csv.Error) as exc:
        raise RocprofFormatError(f"{path.name}: unreadable ({type(exc).__name__})") from None


def _int(row: dict, key: str, path: Path) -> int:
    text = (row.get(key) or "").strip()
    if not re.fullmatch(r"[0-9]+", text):
        raise RocprofFormatError(f"{path.name}: {key} {text[:40]!r} is not a whole number")
    return int(text)


def _num(row: dict, key: str, path: Path) -> float:
    text = (row.get(key) or "").strip()
    try:
        value = float(text)
    except ValueError:
        raise RocprofFormatError(f"{path.name}: {key} {text[:40]!r} is not a number") from None
    if value != value or value in (float("inf"), float("-inf")):
        raise RocprofFormatError(f"{path.name}: {key} {text[:40]!r} is not a finite number")
    return value


def _interval(row: dict, path: Path) -> tuple[int, int]:
    start, end = _int(row, "Start_Timestamp", path), _int(row, "End_Timestamp", path)
    if end < start:
        raise RocprofFormatError(f"{path.name}: a record ends ({end}) before it starts ({start})")
    return start, end


def parse(out_dir) -> dict:
    """The records of one pass under `out_dir`, of every process the pass ran, merged:
    {"kernels": [{name, start_ns, end_ns, grid, block, agent, process}],
     "copies": [{start_ns, end_ns, kind, process}], "api": [{start_ns, end_ns, function, process}],
     "counters": [{dispatch, kernel, counter, value, process}], "processes": n}.
    `process` names the process a record came from (its file's name before the kind); a dispatch
    number is one process's own. n counts the processes that wrote a kernel trace or a counter
    collection, at least 1.
    grid is in workgroups (CUDA's gridDim), block in work-items (blockDim). A kernel's name is its
    symbol, without the `.kd` the tool writes. The runtime's own blit kernels (__amd_rocclr_*) are
    copies. Raises RocprofFormatError on output it does not know."""
    out_dir = Path(out_dir)
    if not out_dir.is_dir() or out_dir.is_symlink():
        raise RocprofFormatError(f"{out_dir}: no rocprofv3 output directory")
    every = [p for p in out_dir.rglob("*") if p.is_file()]
    csvs = [p for p in every if p.suffix == ".csv"]
    if not csvs:
        kinds = sorted({p.suffix or p.name for p in every})
        raise RocprofFormatError(f"{out_dir}: no CSV output ({', '.join(kinds[:6]) or 'no file at all'}); "
                                 f"the passes write -f csv only")
    unknown = [p.name for p in csvs if not any(p.name.endswith(f"_{s}.csv") for s in KNOWN_STEMS)]
    if unknown:
        raise RocprofFormatError(f"{out_dir}: CSV files of no kind this reader knows: {', '.join(unknown[:4])}")
    found = {kind: [(process, path, _rows(path, columns)) for process, path in _files(out_dir, stem).items()]
             for kind, (stem, columns) in KINDS.items()}
    processes = {process for kind in ("kernels", "counters") for process, _, _ in found[kind]}
    if not processes:
        raise RocprofFormatError(f"{out_dir}: 0 processes: no process of the pass wrote a kernel trace or a "
                                 f"counter collection (a profiler of the adapter's own under this one moves "
                                 f"them elsewhere)")
    result = {"kernels": [], "copies": [], "api": [], "counters": [], "processes": len(processes)}
    for process, path, rows in found["kernels"]:
        for row in rows:
            if row["Kind"] != "KERNEL_DISPATCH":
                raise RocprofFormatError(f"{path.name}: record kind {row['Kind'][:40]!r}, not KERNEL_DISPATCH")
            start, end = _interval(row, path)
            name = symbol(row["Kernel_Name"])
            if not name:
                raise RocprofFormatError(f"{path.name}: a dispatch with no kernel name")
            block = [_int(row, f"Workgroup_Size_{a}", path) for a in "XYZ"]
            size = [_int(row, f"Grid_Size_{a}", path) for a in "XYZ"]
            if min(block) < 1 or min(size) < 1:
                raise RocprofFormatError(f"{path.name}: {name}: a grid or workgroup size under 1")
            grid = [-(-s // b) for s, b in zip(size, block)]
            if name.startswith(BLIT_PREFIX):
                result["copies"].append({"start_ns": start, "end_ns": end, "kind": f"blit {name}",
                                         "process": process})
            else:
                result["kernels"].append({"name": name, "start_ns": start, "end_ns": end, "grid": grid,
                                          "block": block, "agent": row["Agent_Id"], "process": process})
    for process, path, rows in found["copies"]:
        for row in rows:
            if row["Kind"] != "MEMORY_COPY":
                raise RocprofFormatError(f"{path.name}: record kind {row['Kind'][:40]!r}, not MEMORY_COPY")
            start, end = _interval(row, path)
            result["copies"].append({"start_ns": start, "end_ns": end, "kind": row["Direction"], "process": process})
    for process, path, rows in found["api"]:
        for row in rows:
            start, end = _interval(row, path)
            result["api"].append({"start_ns": start, "end_ns": end, "function": row["Function"], "process": process})
    for process, path, rows in found["counters"]:
        for row in rows:
            counter = row["Counter_Name"]
            if not COUNTER_NAME.match(counter or ""):
                raise RocprofFormatError(f"{path.name}: counter name {counter[:40]!r}")
            result["counters"].append({"dispatch": _int(row, "Dispatch_Id", path), "kernel": symbol(row["Kernel_Name"]),
                                       "counter": counter, "value": _num(row, "Counter_Value", path),
                                       "process": process})
    return result


# -- the tool and the card's perf level -------------------------------------------------------

_VERSION_LINE = re.compile(r"^\s*version:\s*(\S+)\s*$", re.MULTILINE)


def version(run: Callable | None = None) -> str:
    """rocprofv3's own version and the ROCm release: "1.0.0 (ROCm 7.0.2)". `rocprofv3 --version`
    starts no program and opens no device."""
    argv = [str(ROCPROF), "--version"]
    try:
        proc = (run or subprocess.run)(argv, capture_output=True, text=True, timeout=VERSION_TIMEOUT_S)
    except (OSError, subprocess.SubprocessError) as exc:
        raise RocprofError(f"{ROCPROF} --version: {exc}") from None
    m = _VERSION_LINE.search(proc.stdout or "")
    if proc.returncode != 0 or not m:
        raise RocprofError(f"{ROCPROF} --version gave no version line (exit {proc.returncode})")
    rocm = toolchain.rocm_version()
    return f"{m.group(1)} (ROCm {rocm})" if rocm else m.group(1)


def perf_level(target_id: str, *, targets_dir: Path | None = None) -> str | None:
    """The card's perf level as rocm-smi reports it (amd/clock_pinning.py, record-only), or None
    when it cannot be read; never set."""
    from amd import clock_pinning, targets
    try:
        state = clock_pinning.read_state(targets.load_target(target_id, targets_dir))
    except Exception:  # noqa: BLE001 - unread is None: the plan then treats it as auto
        return None
    levels = {d.get("perf_level") for d in state.get("devices", [])}
    return levels.pop() if len(levels) == 1 and None not in levels else None


def arch_of(target_id: str, *, targets_dir: Path | None = None) -> str:
    from amd import targets
    return targets.load_target(target_id, targets_dir).arch


def pass_env(scratch: Path) -> dict[str, str]:
    """The environment a profiled pass adds: the tool's scratch files go to `scratch`, which the
    caller creates, never into the working directory of the profiled run."""
    return {SCRATCH_ENV: str(scratch)}


@dataclass(frozen=True)
class Profiler:
    """What core.profile asks of the target layer (the `profiler` provider)."""
    name: str
    trace_argv: Callable
    pmc_argv: Callable
    kernel_regex: Callable
    pass_env: Callable
    parse: Callable
    counter_plan: Callable
    version: Callable
    perf_level: Callable
    arch_of: Callable
    device_index: int
    default_iterations: str


PROFILER = Profiler(name=TOOL, trace_argv=trace_argv, pmc_argv=pmc_argv, kernel_regex=kernel_regex, parse=parse,
                    pass_env=pass_env, counter_plan=counter_plan,
                    version=version, perf_level=perf_level, arch_of=arch_of, device_index=DEVICE_INDEX,
                    default_iterations=DEFAULT_ITERATIONS)


def profiler() -> Profiler:
    """The `profiler` provider (contracts/gates.yaml)."""
    return PROFILER
