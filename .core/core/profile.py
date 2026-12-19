"""core.profile: where the time of one run goes (profile.v1; task P5 of the L2/L3 plan).

`aec core.profile run --level L1 --target T` runs the project's reference adapter once under the
profiler's trace, once without the profiler, and once more per counter group for the hot kernels,
and writes evidence/profiles/<level>-<n>.json (contracts/profile.v1.json), never over an earlier
one.
`aec core.profile show PATH` checks a profile and prints where its time goes.

The run:
  1. the build and reference cells of the target must be green and current for the project's
     recipe (patches/runtime.yaml included): a profile of a build the gates did not pass, or of a
     wrong result, measures nothing;
  2. the card is entered through core.loop.gpu_series.level_entry (task P4: the own-card rule or
     the series cover); without that entry the command uses no card and refuses. On the person's
     own card (no series asked) the card is read again when the passes of step 4 have ended
     (gpu_series.own_card_exit, as after a gate): a foreign holder then, or a card that reads as
     another, voids the profile and nothing is written (exit 1);
  3. the reference adapter runs under the target's run_wrapper (the one card, by UUID), with the
     profiler's trace argv between the two, and patches/runtime.yaml's run.env applied; the
     profiler's own scratch files go to a directory of the run (its pass_env), never into the
     project tree the adapter runs in;
  4. the same run twice more under the run_wrapper, without the profiler: the shorter of the two
     wall times is the profile's wall_s, the run as the bench times it (core.bench), and their
     difference is the noise of a wall on this card;
  5. the kernels at or above `--share` of the wall time (default 0.05, the forecast's hot share)
     run again under the counter passes the target layer plans for the card.

The target layer (the `profiler` provider, contracts/gates.yaml) holds everything about the tool:
its argv, its output, its counters per architecture. This module never names it.

breakdown() is pure and works on the union of intervals, in this order of priority: own kernels,
library kernels (every other kernel), copies (memory copies and the runtime's blit kernels), so
that a kernel inside a library kernel's interval, or a copy under a kernel, counts once.
init_compile is the time inside HIP runtime calls (the union of their spans) from the run's first
call to its first GPU activity: the runtime's start-up and the loading and compiling of code
objects happen inside those calls. The program's own CPU work between them (reading its input,
filling its arrays) is not init: it falls in cpu_other, the rest of the wall time, and so do the
wrapper's and the adapter's own start-up, which lie before the first runtime call and are in the
bench's wall too. None of it is L2-addressable init (core.forecast.ADDRESSABLE), so it cannot
raise an L2 forecast.
The wall is the run without the profiler's (step 4), measured by the core around the whole
wrapped run as the bench measures it, and cpu_other is that wall less what the trace places. The
profiler's own start-up and tear-down lie in the traced run only, outside its records (on the
development card's toy, 0.32 s of a 1.68 s traced wall against 1.35 s without the profiler: the
target layer's rocprofv3 fixture). In cpu_other they would count as L3-addressable CPU-side work
under forecast rule 2 and turn a toy-sized L3 no-go at x1.065 into a go at x1.316 (review 37 of
r356). They are kept out by measuring the run without the profiler, not subtracted by a
calibration: an empty run under the profiler times its start-up on another program and misses
what grows with the run (the per-call cost of tracing the runtime, the buffers and files the
tool writes at exit), while the untraced run is the very wall the gated remeasure compares, for
one more run of the program. The trace's span is checked against the traced run's wall, the run
it is of. Tracing slows the runtime calls a little, so what the trace places leans high against
the untraced wall and cpu_other low: a profile understates CPU-side work, never overstates it;
parts that pass the untraced wall by more than 1% make no profile.
Noise between the traced and the untraced run lands in cpu_other, and only upward: a slow untraced
run lengthens the rest, a fast one cannot shorten what the trace places. So the wall is the shorter
of two untraced runs, and the traced wall is kept as traced_wall_s, to audit the profiler's
overhead from the evidence. An untraced wall above the traced one by more than the two untraced
runs differ is no overhead but noise or a changed run; it is kept, flagged under `flags` and told
on stderr, never counted silently (review 39 of r377). The traced run comes first, cold, and the
untraced ones after it, warm: the trace places init_compile cold and the warm wall leaves less to
cpu_other, a small bias toward L2, never toward L3.

own_symbols() reads the kernel symbols of the port's own device code objects (`<name>.kd`) from
the build's outputs, by the core's own ELF reading: never from a list the agent supplies (the CLI
has no option for one), and no tool is run on the outputs outside the build jail. A compressed
offload bundle cannot be read that way: own_symbols then raises.

A count the profiler did not give is null with its reason under `missing`, never 0. A counter
reads 0 where it took no reading (at perf level auto the GL2C counters read 0 on every dispatch,
measured): a 0 is no value, so a kernel's count is the mean over its sampled dispatches that read
above 0, and null when none did; a value below 0 or not a number on any dispatch makes it null.

What a profile cannot vouch for: the profiler records from inside the process it profiles (its
library is loaded into the run), so a program that means to can shape what the profile says; no
choice of output directory changes that. A profile points the next level's work; it is never the
proof of a level, which is the gated remeasure.

Exit codes: 0 written (run) or valid (show); 1 the run or the profile failed; 2 refused, nothing
run.
"""
from __future__ import annotations

import argparse
import json
import math
import mmap
import os
import re
import shutil
import struct
import sys
import tempfile
import time
from pathlib import Path

from core import levels as L
from core.forecast import HOT_SHARE

SCHEMA = "profile.v1"
PROFILES_DIR = Path("evidence") / "profiles"
PROFILE_NAME = re.compile(r"^(L[123])-([1-9][0-9]*)\.json$")
NS = 1e9
PLAIN_RUNS = 2                    # the runs without the profiler: the wall is the shorter, their spread the noise
TOLERANCE = 0.01                  # the 1% within which the five parts sum to wall_s (levels._semantic)
FIELDS = ("bytes_read", "bytes_written", "occupancy")
WHOLE_RUN = ("bytes_read", "bytes_written")   # a mean per sampled dispatch, times the dispatches
ELF_MAGIC = b"\x7fELF"
SHT_SYMTAB, SHT_DYNSYM = 2, 11
STT_OBJECT = 1
KD_SUFFIX = ".kd"                 # an AMDGPU kernel descriptor symbol: <kernel>.kd
MAX_SECTIONS = 1 << 16            # one code object's section table
MAX_ENTRIES = 1 << 22             # section headers plus symbols one own_symbols call reads
MAX_NAME_BYTES = 1 << 26          # symbol-name bytes one own_symbols call scans
DEFAULT_TIMEOUT_S = 3600.0
RUN_DIR = "profile"               # work/runs/<target>/profile


class ProfileError(ValueError):
    """A profile cannot be made or read (exit 1)."""


class Refused(ProfileError):
    """A run the profile rules refuse; nothing was run (exit 2)."""


# -- intervals ----------------------------------------------------------------------------------

def _union(spans) -> list[tuple[int, int]]:
    """The spans merged: sorted, disjoint, none empty."""
    out: list[list[int]] = []
    for s, e in sorted(spans):
        if e <= s:
            continue
        if out and s <= out[-1][1]:
            out[-1][1] = max(out[-1][1], e)
        else:
            out.append([s, e])
    return [(s, e) for s, e in out]


def _length(union) -> int:
    return sum(e - s for s, e in union)


def _minus(a, b) -> int:
    """The length of union `a` that union `b` does not cover (both merged)."""
    total, j = 0, 0
    for s, e in a:
        while j < len(b) and b[j][1] <= s:
            j += 1
        cur, k = s, j
        while k < len(b) and b[k][0] < e:
            if b[k][0] > cur:
                total += b[k][0] - cur
            cur = max(cur, b[k][1])
            k += 1
        if cur < e:
            total += e - cur
    return total


def _spans(records) -> list[tuple[int, int]]:
    return [(r["start_ns"], r["end_ns"]) for r in records]


def _before(union, end: int) -> int:
    """The length of union `union` (merged) that lies before `end`."""
    return sum(min(e, end) - s for s, e in union if s < end)


def _finite(x) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def _finite_positive(x) -> bool:
    return _finite(x) and x > 0


def breakdown(trace: dict, own_symbols: set[str], wall_s: float, traced_s: float | None = None) -> dict:
    """The five parts of `wall_s` (seconds), the wall of the run without the profiler, from one
    trace (the profiler's parse) of the same run under it, whose wall is `traced_s` (wall_s when
    None): own kernels, library kernels, copies, init_compile, cpu_other; they sum to wall_s within
    1%. Raises ProfileError when the trace cannot be of a run that long, or places nothing.

    A trace of several processes (records carrying `process`; none is one process) places each
    process's init: the time inside its runtime calls before its own first GPU activity (all of
    them, for a process that reached no GPU), where no other process's GPU work runs."""
    if not _finite_positive(wall_s):
        raise ProfileError(f"wall time {wall_s!r} is not a positive number of seconds")
    traced = wall_s if traced_s is None else traced_s
    if not _finite_positive(traced):
        raise ProfileError(f"traced wall time {traced_s!r} is not a positive number of seconds")
    kernels, copies, api = trace.get("kernels") or [], trace.get("copies") or [], trace.get("api") or []
    gpu = [*kernels, *copies]
    if not gpu:
        raise ProfileError("the trace holds no kernel and no copy: no GPU activity to place")
    if not api:
        raise ProfileError("the trace holds no HIP runtime call: the start of init cannot be placed")
    own_u = _union(_spans(k for k in kernels if k["name"] in own_symbols))
    lib_u = _union(_spans(k for k in kernels if k["name"] not in own_symbols))
    copy_u = _union(_spans(copies))
    start = min(r["start_ns"] for r in api)
    first_gpu = min(r["start_ns"] for r in gpu)
    first_of: dict = {}
    for r in gpu:
        key = r.get("process")
        first_of[key] = min(first_of.get(key, r["start_ns"]), r["start_ns"])
    init_u = _union((s, min(e, first_of[r.get("process")]) if r.get("process") in first_of else e)
                    for r in api for s, e in [(r["start_ns"], r["end_ns"])])
    last = max(r["end_ns"] for r in [*gpu, *api])
    if (last - min(start, first_gpu)) / NS > traced * (1 + TOLERANCE):
        raise ProfileError(f"the trace spans {(last - min(start, first_gpu)) / NS:.6g} s, longer than the "
                           f"{traced:.6g} s run: it is not this run's trace")
    parts = {"own_kernels": _length(own_u) / NS,
             "library": _minus(lib_u, own_u) / NS,
             "copies": _minus(copy_u, _union([*own_u, *lib_u])) / NS,
             "init_compile": _minus(init_u, _union([*own_u, *lib_u, *copy_u])) / NS}
    placed = sum(parts.values())
    rest = wall_s - placed
    if rest < -TOLERANCE * wall_s:
        if traced_s is None:
            raise ProfileError(f"the trace places {placed:.6g} s in a {wall_s:.6g} s run: it is not this run's trace")
        raise ProfileError(f"the trace of the {traced:.6g} s traced run places {placed:.6g} s, more than the "
                           f"{wall_s:.6g} s the run took without the profiler: the two runs differ, so they make "
                           f"no profile")
    parts["cpu_other"] = max(0.0, rest)
    return parts


# -- the kernels and their counts -----------------------------------------------------------------

def _readings(counter: str, values: list) -> tuple[list[float] | None, str | None]:
    """One kernel's values of `counter` that are readings (above 0), or (None, why). A counter
    reads 0 where it took no reading: a 0 is no value, so it neither counts nor dilutes a mean."""
    if not values:
        return None, f"{counter}: the counter pass gave no value for this kernel"
    if not all(_finite(v) and v >= 0 for v in values):
        return None, f"{counter} read below 0, or no number, on a sampled dispatch: unknown, never a number"
    read = [v for v in values if v > 0]
    if not read:
        return None, f"{counter} read 0 on every sampled dispatch ({len(values)}): unknown, never 0"
    return read, None


def _count(name: str, field: str, dispatches: int, counted: dict) -> tuple[float | None, str | None]:
    """(value, None) or (None, why) for one kernel's field (FIELDS) from the counter passes."""
    spec = (counted.get("fields") or {}).get(field)
    if not spec:
        return None, "the profiler has no counter for it on this architecture"
    counter = spec["counter"]
    why = (counted.get("unavailable") or {}).get(counter)
    if why:
        return None, f"{counter} unavailable: {why}"
    if name not in (counted.get("sampled") or ()):
        return None, f"not sampled: the kernel is under the share the counter passes cover"
    read, why = _readings(counter, (counted.get("values") or {}).get((name, counter)) or [])
    if why:
        return None, why
    mean = sum(read) / len(read) * float(spec["scale"])
    value = mean * dispatches if field in WHOLE_RUN else mean
    if not _finite_positive(value):
        return None, f"{counter} scaled to {value!r}: unknown, never 0"
    if field not in WHOLE_RUN and value > 1:
        return None, f"{counter} read above 100%"
    return value, None


def kernel_table(trace: dict, own_symbols: set[str], wall_s: float, counted: dict | None = None) -> list[dict]:
    """One profile.v1 kernel entry per kernel name, longest first: its time on the union of its
    dispatches, its share of wall_s, the launch shape that held most of its time, and its counts."""
    counted = counted or {}
    by: dict[str, list[dict]] = {}
    for k in trace.get("kernels") or []:
        by.setdefault(k["name"], []).append(k)
    out = []
    for name, ds in by.items():
        t = _length(_union(_spans(ds))) / NS
        shapes: dict[tuple, int] = {}
        for d in ds:
            key = (tuple(d["grid"]), tuple(d["block"]))
            shapes[key] = shapes.get(key, 0) + d["end_ns"] - d["start_ns"]
        (grid, block), _ = max(shapes.items(), key=lambda kv: (kv[1], kv[0]))
        entry = {"name": name, "own": name in own_symbols, "time_s": t, "share": min(1.0, t / wall_s),
                 "dispatches": len(ds), "grid": list(grid), "block": list(block)}
        missing = {}
        for field in FIELDS:
            entry[field], why = _count(name, field, len(ds), counted)
            if why:
                missing[field] = why
        if missing:
            entry["missing"] = missing
        out.append(entry)
    out.sort(key=lambda e: (-e["time_s"], e["name"]))
    return out


def counter_status(counted: dict) -> dict:
    """profile.v1 `counters`: every counter the plan names, available when the values of some
    sampled kernel are readings (_readings), else unavailable with the reasons."""
    out = {}
    for spec in (counted.get("fields") or {}).values():
        counter = spec["counter"]
        why = (counted.get("unavailable") or {}).get(counter)
        lists = [vs for (_, c), vs in (counted.get("values") or {}).items() if c == counter and vs]
        got = [_readings(counter, vs) for vs in lists]
        if why:
            out[counter] = {"status": "unavailable", "reason": why}
        elif not counted.get("sampled"):
            out[counter] = {"status": "unavailable", "reason": "no kernel reached the share: no counter pass ran"}
        elif not lists:
            out[counter] = {"status": "unavailable", "reason": "the counter passes gave no value"}
        elif not any(read for read, _ in got):
            out[counter] = {"status": "unavailable", "reason": "; ".join(sorted({w for _, w in got}))}
        else:
            out[counter] = {"status": "available"}
    return out


# -- own symbols ------------------------------------------------------------------------------

class _Budget:
    """What one own_symbols call may read, over every file and code object: section headers plus
    symbols, and symbol-name bytes. The outputs are the agent's: past the budget they are refused
    whole, never read in part, so no crafted table can hold the reading for ever."""

    def __init__(self) -> None:
        self.entries, self.name_bytes = MAX_ENTRIES, MAX_NAME_BYTES

    def spend(self, path: Path, *, entries: int = 0, name_bytes: int = 0) -> None:
        self.entries -= entries
        self.name_bytes -= name_bytes
        if self.entries < 0 or self.name_bytes < 0:
            raise ProfileError(f"{path}: the device code objects pass the reader's bounds ({MAX_ENTRIES} "
                               f"entries, {MAX_NAME_BYTES} name bytes); never read in part")


def _elf_kernels(data, base: int, path: Path, budget: _Budget) -> set[str]:
    """The kernel names (<name>.kd object symbols, suffix cut) of the AMDGPU ELF at data[base:]."""
    size = len(data)

    def at(fmt: str, off: int):
        where = base + off
        if off < 0 or where + struct.calcsize(fmt) > size:
            raise ProfileError(f"{path}: the device code object at byte {base} is cut short")
        return struct.unpack_from(fmt, data, where)

    (shoff,) = at("<Q", 0x28)
    shentsize, shnum = at("<HH", 0x3A)
    if shentsize != 64 or not 0 < shnum <= MAX_SECTIONS:
        raise ProfileError(f"{path}: the device code object at byte {base} has no readable section table")
    budget.spend(path, entries=shnum)
    sections = [at("<IIQQQQIIQQ", shoff + i * 64) for i in range(shnum)]
    names: set[str] = set()
    for _, kind, _, _, offset, length, link, _, _, entsize in sections:
        if kind not in (SHT_SYMTAB, SHT_DYNSYM):
            continue
        if entsize != 24 or link >= shnum:
            raise ProfileError(f"{path}: a symbol table of the device code object at byte {base} is not readable")
        budget.spend(path, entries=length // 24)
        str_off, str_len = sections[link][4], sections[link][5]
        strend = base + str_off + str_len
        if strend > size:
            raise ProfileError(f"{path}: the device code object at byte {base} is cut short")
        for i in range(length // 24):
            st_name, st_info, _, _, _, _ = at("<IBBHQQ", offset + i * 24)
            if st_name >= str_len:
                raise ProfileError(f"{path}: a symbol name of the device code object at byte {base} is out of bounds")
            begin = base + str_off + st_name
            stop = min(strend, begin + max(budget.name_bytes, 0))
            end = data.find(b"\0", begin, stop)
            if end == -1:
                budget.spend(path, name_bytes=stop - begin + (1 if stop < strend else 0))
                raise ProfileError(f"{path}: a symbol name of the device code object at byte {base} is not ended")
            budget.spend(path, name_bytes=end - begin + 1)
            name = bytes(data[begin:end]).decode("utf-8", "replace")
            if name.endswith(KD_SUFFIX) and len(name) > len(KD_SUFFIX) and st_info & 0xF == STT_OBJECT:
                names.add(name[:-len(KD_SUFFIX)])
    return names


def _file_kernels(path: Path, budget: _Budget) -> set[str]:
    from core.loop import build_jail
    with path.open("rb") as fh, mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ) as data:
        blobs = build_jail._ccob_blobs(data)  # noqa: SLF001 - the scan's own CCOB reading
        if blobs is None or blobs:
            raise ProfileError(f"{path}: a compressed offload bundle; its kernels are not read without the "
                               f"bundler, which runs in the build jail only: build without --offload-compress")
        names: set[str] = set()
        at = data.find(ELF_MAGIC)
        while at != -1:
            if (at + 64 <= len(data) and data[at + 4] == 2 and data[at + 5] == 1
                    and struct.unpack_from("<H", data, at + 18)[0] == build_jail.EM_AMDGPU):
                names |= _elf_kernels(data, at, path, budget)
            at = data.find(ELF_MAGIC, at + 1)
    return names


def own_symbols(build_dir) -> set[str]:
    """The kernel names of every device code object in the files under `build_dir`: plain AMDGPU
    ELF files and those inside offload bundles and offload binaries, by their bytes. Links are not
    followed. Raises ProfileError on a compressed bundle, a code object it cannot read, or outputs
    past the build witness's bounds."""
    from core.loop import build_jail
    top = Path(build_dir)
    if top.is_symlink() or not top.is_dir():
        raise ProfileError(f"{top}: no build output directory")
    names: set[str] = set()
    files = total = 0
    budget = _Budget()
    for dirpath, dirnames, filenames in os.walk(top, followlinks=False):
        dirnames.sort()
        for fn in sorted(filenames):
            path = Path(dirpath) / fn
            if path.is_symlink() or not path.is_file():
                continue
            files += 1
            total += path.stat().st_size
            if files > build_jail.WITNESS_MAX_FILES or total > build_jail.WITNESS_MAX_BYTES:
                raise ProfileError(f"{top}: the outputs pass the build witness's bounds; never read in part")
            if path.stat().st_size >= 64:
                try:
                    names |= _file_kernels(path, budget)
                except (OSError, ValueError) as exc:
                    if isinstance(exc, ProfileError):
                        raise
                    raise ProfileError(f"{path}: unreadable ({type(exc).__name__})") from None
    return names


# -- the record -------------------------------------------------------------------------------

def check(doc: dict) -> list[str]:
    """What is wrong with `doc` as a profile.v1 (schema, then the sums); [] when nothing."""
    import jsonschema
    bad = [e.message for e in jsonschema.Draft7Validator(L.schema(SCHEMA)).iter_errors(doc)]
    return bad or L._semantic(doc, SCHEMA)  # noqa: SLF001 - the one sum rule levels.load applies


def write(root: Path, doc: dict) -> Path:
    """evidence/profiles/<level>-<n>.json, n one past the highest there; never over a file."""
    bad = check(doc)
    if bad:
        raise ProfileError("the profile is not a valid profile.v1: " + "; ".join(bad[:3]))
    root = Path(root)
    folder = root / PROFILES_DIR
    for place in (root / "evidence", folder):
        if place.is_symlink():
            raise Refused(f"{place.relative_to(root)} is a link; no profile is written through one")
    folder.mkdir(parents=True, exist_ok=True)
    level = doc["level"]
    taken = [int(m.group(2)) for p in folder.iterdir() if (m := PROFILE_NAME.match(p.name)) and m.group(1) == level]
    n = max(taken, default=0) + 1
    fd, tmp = tempfile.mkstemp(dir=folder, prefix=f".{level}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(doc, fh, indent=2, sort_keys=True)
            fh.write("\n")
            fh.flush()
            os.fsync(fh.fileno())
        for _ in range(64):
            path = folder / f"{level}-{n}.json"
            try:
                os.link(tmp, path)      # fails if the name is taken: never overwrites
                return path
            except FileExistsError:
                n += 1
        raise ProfileError(f"{folder.relative_to(root)}: no free {level}-<n>.json name")
    finally:
        os.unlink(tmp)


# -- the run ----------------------------------------------------------------------------------

def _provider(name: str, providers: dict | None):
    """A target-layer function: from `providers` (tests), else core.providers; None when absent."""
    if providers is not None:
        return providers.get(name)
    try:
        from core.providers import provider
        return provider(name)
    except Exception:  # noqa: BLE001 - no registry here: the target layer is absent
        return None


def _level_entry():
    """core.loop.gpu_series.level_entry (task P4), or None while this core has none."""
    from core.loop import gpu_series
    return getattr(gpu_series, "level_entry", None)


def _fresh(root: Path, run_dir: Path) -> None:
    from core.loop.adapter_gate import _link_below  # noqa: SLF001 - the gates' own link rule
    linked = _link_below(root / "work", run_dir)
    if linked is not None:
        raise Refused(f"{linked} is a link; the profile removes and writes nothing through one")
    if run_dir.is_symlink():
        run_dir.unlink()
    elif run_dir.exists():
        shutil.rmtree(run_dir)
    run_dir.mkdir(parents=True)


def run(root: Path, *, level: str, target: str, targets_dir: Path | None = None, providers: dict | None = None,
        share: float = HOT_SHARE, timeout: float = DEFAULT_TIMEOUT_S, entry=None,
        clock=time.monotonic) -> Path:
    """Profile one run of the reference adapter for `target` (see the module docstring) and write
    it. `providers` and `entry` (level_entry) replace the target layer's and P4's, and `clock`
    times the runs (tests). Raises Refused (nothing run) or ProfileError."""
    from core import adapters, launch, runtime, tree
    from core.loop import trees as _trees
    from core.loop.adapter_gate import RUNS_DIR, target_profile
    from core.loop.gates import substitute_wrapper
    from core.project import DEFAULT_TARGETS_DIR, load_project
    from core.verdict import cell_artifact, is_green, load_evidence

    root = Path(root)
    L._level(level)  # noqa: SLF001 - LevelError for a level not L1-L3
    if not (_finite_positive(share) and share < 1):
        raise Refused(f"share {share!r}: a fraction of the wall time above 0 and under 1")
    entry = entry if entry is not None else _level_entry()
    if entry is None:
        raise Refused("gpu_series.level_entry (task P4) is not in this core: core.profile uses no card without it")
    project = load_project(root, targets_dir=targets_dir)
    if target not in project.targets:
        raise Refused(f"target {target!r} is not listed in {root / 'project.yaml'}")
    try:
        snap = runtime.snapshot(root)
        snap.doc()  # checked whole before anything runs: a refused runtime runs nothing
    except runtime.RuntimeFileError as exc:
        raise Refused(str(exc)) from None
    recipe = tree.project_recipe_hash(project, root, runtime_snapshot=snap)
    evidence = load_evidence(root / "evidence")
    for gate in ("build", "reference"):
        cell = cell_artifact(evidence, gate, target, recipe)
        if cell is None or not is_green(cell):
            raise Refused(f"cell {gate}/{target} is not green and current for this recipe: a profile of a "
                          f"build the gates did not pass, or of a wrong result, measures nothing")
    get_profiler = _provider("profiler", providers)
    if get_profiler is None:
        raise Refused("no profiler provider (contracts/gates.yaml): nothing to profile with")
    prof = get_profiler()
    identity_fn = _provider("device_identity", providers)
    identity = (identity_fn(target, targets_dir=targets_dir) if identity_fn else None) or {}
    uuid = identity.get("uuid")
    if not isinstance(uuid, str) or not uuid or "," in uuid:
        raise Refused(f"target {target}'s one card cannot be named ({uuid!r}): nothing run")
    tdir = Path(targets_dir) if targets_dir else DEFAULT_TARGETS_DIR
    wrapper = target_profile(tdir, target).get("run_wrapper")
    if not wrapper:
        raise Refused(f"target {target} has no run_wrapper: the run would not be held to its one card")
    built = _trees.prepare(project, root)
    places = [root / RUNS_DIR / target / "build" / "prefix", *(Path(r["path_abs"]) for r in built.records.values())]
    own: set[str] = set()
    for place in places:
        if place.is_dir() and not place.is_symlink():
            own |= own_symbols(place)
    # the entry last before the card: its look at the card is not made stale by the reading above
    ok, problems = entry(root, target=target, device_uuid=uuid, targets_dir=targets_dir)
    if not ok:
        raise Refused("the card is not this run's: " + "; ".join(problems or ["level_entry said no"]))
    from core.loop import gpu_series
    own_card = next((p for p in problems if isinstance(p, gpu_series.OwnCardNote)), None)
    for note in problems:
        print(f"profile: {note}", file=sys.stderr)
    run_dir = root / RUNS_DIR / target / RUN_DIR
    _fresh(root, run_dir)
    scratch = run_dir / "scratch"
    scratch.mkdir()
    wrap = substitute_wrapper(list(wrapper), python=sys.executable, target=target,
                              telemetry=str(run_dir / "telemetry.json"))

    measured = run_dir / "measured.json"

    def once(tool_argv: list[str]) -> float:
        """One run of the reference adapter under the wrapper: under the profiler's `tool_argv`, or
        without the profiler when it is empty (the profile's wall, step 4). Its wall time."""
        what = "profiled run" if tool_argv else "run without the profiler"
        measured.unlink(missing_ok=True)
        t0 = clock()
        result = adapters.run(project, "reference", ["run", "--target", target, "--out", str(measured)],
                              out=None, schema=None, root=root,
                              wrapper=[*wrap, *tool_argv, "--"] if tool_argv else list(wrap),
                              env={**env, **prof.pass_env(scratch)} if tool_argv else dict(env),
                              timeout=timeout, trees=built.paths(), failed_ok=True)
        wall = clock() - t0
        if result["returncode"] != 0:
            raise ProfileError(f"the {what} failed (exit {result['returncode']}): "
                               f"{(result.get('stderr') or '').strip()[-300:]}")
        touched = built.modified()
        if touched:
            raise ProfileError("an adapter changed the materialised sources; the profile is void: "
                               + "; ".join(touched[:5]))
        if measured.is_symlink() or not measured.is_file():
            raise ProfileError(f"the {what} exited 0 but wrote no result: a run cut short is no profile")
        return wall

    argvs: list[list[str]] = []
    with runtime.applied(snap, dict(os.environ)) as applied:
        env = launch.env(root, applied)
        trace_argv = prof.trace_argv(run_dir / "trace", device_index=prof.device_index)
        argvs.append(trace_argv)
        processes: dict = {}
        try:
            traced = once(trace_argv)
            trace = prof.parse(run_dir / "trace")
            processes["trace"] = trace.get("processes")
        except adapters.AdapterError as exc:
            raise ProfileError(f"the traced run did not finish: {exc}") from None
        try:   # the profile's wall: the profiler's start-up and tear-down kept out, the shorter of two
            plain = [once([]) for _ in range(PLAIN_RUNS)]
        except adapters.AdapterError as exc:
            raise ProfileError(f"the run without the profiler did not finish: {exc}") from None
        wall, noise = min(plain), max(plain) - min(plain)
        flags = []
        if wall - traced > noise:
            flags.append(f"untraced_over_traced: the shorter run without the profiler took {wall:.6g} s, "
                         f"{wall - traced:.6g} s more than the {traced:.6g} s traced run, past the "
                         f"{noise:.6g} s the two untraced runs differ: noise or a changed run, and cpu_other "
                         f"holds it")
        parts = breakdown(trace, own, wall, traced_s=traced)
        hot = [k["name"] for k in kernel_table(trace, own, wall) if k["share"] >= share]
        plan = prof.counter_plan(prof.arch_of(target, targets_dir=targets_dir),
                                 prof.perf_level(target, targets_dir=targets_dir))
        values: dict[tuple[str, str], list[float]] = {}
        if hot:
            regex = prof.kernel_regex(hot)
            for i, group in enumerate(plan["passes"]):
                out = run_dir / f"pmc-{i + 1}"
                pmc_argv = prof.pmc_argv(out, counters=group, kernel_regex=regex,
                                         iterations=prof.default_iterations, device_index=prof.device_index)
                argvs.append(pmc_argv)
                try:
                    once(pmc_argv)
                    parsed = prof.parse(out)
                    counts = parsed["counters"]
                    processes.setdefault("counter_passes", []).append(parsed.get("processes"))
                except adapters.AdapterError as exc:
                    raise ProfileError(f"the counter pass {i + 1} did not finish: {exc}") from None
                for c in counts:
                    values.setdefault((c["kernel"], c["counter"]), []).append(c["value"])
    if own_card is not None:  # the own card is time-shared: read again when the passes end, as after a gate
        void = gpu_series.own_card_exit(target, uuid=own_card.uuid, targets_dir=targets_dir)
        if void is not None:
            raise ProfileError(f"the profile is void, nothing written: {void}. Run it again when no foreign "
                               f"process holds the card")
    counted = {"fields": plan["fields"], "unavailable": plan["unavailable"], "values": values, "sampled": set(hot)}
    doc = {"schema_version": SCHEMA, "level": level, "target": target, "device_uuid": uuid,
           "recipe_hash": recipe, "runtime_sha256": snap.sha256, "wall_s": wall, "traced_wall_s": traced,
           "breakdown": parts,
           "kernels": kernel_table(trace, own, wall, counted), "counters": counter_status(counted),
           "tool": {"name": prof.name, "version": prof.version(),
                    "argv": [a for i, argv in enumerate(argvs) for a in ([";"] if i else []) + list(argv)]}}
    if processes.get("trace") is not None:   # how many programs the passes profiled (amd/rocprof.py)
        doc["tool"]["processes"] = {"trace": processes["trace"],
                                    "counter_passes": processes.get("counter_passes", [])}
    if flags:
        doc["flags"] = flags
        for flag in flags:
            print(f"profile: {flag}", file=sys.stderr)
    return write(root, doc)


# -- the command line ---------------------------------------------------------------------------

def describe(doc: dict) -> str:
    wall = doc["wall_s"]
    lines = [f"{doc['level']} {doc['target']}: {wall:.6g} s on {doc['device_uuid']}"
             + (f" (traced {doc['traced_wall_s']:.6g} s)" if "traced_wall_s" in doc else "")]
    lines += [f"  FLAG {flag}" for flag in doc.get("flags", [])]
    for key, s in doc["breakdown"].items():
        lines.append(f"  {key:<13} {s:12.6f} s  {100 * s / wall:6.2f}%")
    for k in doc["kernels"]:
        if k["share"] >= HOT_SHARE:
            lines.append(f"  {'own' if k['own'] else 'lib'} {100 * k['share']:6.2f}%  x{k['dispatches']}  {k['name']}")
    return "\n".join(lines)


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="python3.10 -I <core>/bin/aec core.profile",
                                description="where the time of one run goes (profile.v1)", allow_abbrev=False)
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", allow_abbrev=False)
    r.add_argument("--root", type=Path, default=None)
    r.add_argument("--level", required=True, choices=L.LEVELS)
    r.add_argument("--target", required=True)
    r.add_argument("--share", type=float, default=HOT_SHARE,
                   help=f"the counter passes cover the kernels at or above this share of the wall time "
                        f"(default {HOT_SHARE})")
    s = sub.add_parser("show", allow_abbrev=False)
    s.add_argument("path", type=Path)
    return p


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    if args.cmd == "show":
        try:
            print(describe(L.load(args.path, SCHEMA)))
        except L.LevelError as exc:
            print(f"profile: {exc}", file=sys.stderr)
            return 1
        return 0
    from core.paths import ProjectNotFoundError, project_root
    try:
        root = project_root(args.root)
        path = run(root, level=args.level, target=args.target, share=args.share)
    except Refused as exc:
        print(f"profile: REFUSED: {exc}", file=sys.stderr)
        return 2
    except (ProjectNotFoundError, ProfileError, L.LevelError) as exc:
        print(f"profile: {exc}", file=sys.stderr)
        return 1
    print(f"wrote {path.relative_to(root)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
