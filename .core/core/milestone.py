"""core.milestone close and show: a port level's milestone, its tag, and the closing summary (P9);
core.milestone try (P8), one candidate change at L2 or L3, is core/milestone_try.py, dispatched here.

A level (L1 the port, L2 tuning, L3 rewriting) is closed once, by `close`, which writes
evidence/milestones/<L>.json (contracts/milestone.v1.json) and tags level/<L>. In order:

  1. Preconditions. The work tree is clean under patches/, evidence/forecasts/ and project.yaml. At
     L2 and L3 the
     level's forecast is registered (core.forecast.registered: committed and re-derived) and its
     sha256 is the forecast_sha256 of every try of the level: a forecast edited after its tries is
     refused by name (exit 2). Every change to the series since the previous level's tag (a patch
     added, changed or removed in a component's patch directory, patches/runtime.yaml) is a kept try
     of this level: a patch hashes to the try's candidate_sha256 as the file, or as the file without
     the Reason:/Level:/Gain:/Threshold: lines and blank lines P8 puts before it, nothing else
     dropped (git apply reads a hunk anywhere in the file); patches/runtime.yaml is the newest kept
     runtime try's candidate; project.yaml's components (source, sha, patches directory) are the
     tag's. A change no try ran is refused by name (exit 2). L1 has no forecast and no tries. The
     level below is closed, and this one is not.
  2. The full verdict. The controller's gate run over the series (core.loop.controller), then
     core.verdict.compute. Green is core.phase's reading: no open cell outside the delivery gates
     (phase deliver, remote-verification or handoff). On red cells the kept patches of this level
     are set aside newest first, the ladder run again after each, until it is green: the last one set
     aside is the guilty one. It is removed from patches/ (a commit of its own) and recorded in
     changes.bisected_out, the others come back, and the full ladder runs again; until green, or
     exit 1 naming the cells when no kept patch of the level is left or setting all of them aside
     does not make it green. Cells that are only not verified bisect nothing: exit 1.
     The ladder's card gates take the controller's own-card rule and series (core.loop.gpu_series).
  3. The profile: core.profile.run (task P5) over the closed series, through its level entry.
  4. The time: the bench gate on the card (core.bench), entered through gpu_series.level_entry
     (task P4: the person's own card asks no series; elsewhere the series cover) or under the
     person's --gpu-approved for this close; then core.bench.compare against the previous closed
     level's bench. A pair the compare refuses (exit 2: another card, target or input) closes
     nothing (exit 2): a closed L2 or L3 records a measured speed-up (milestone.v1); another target
     than the previous level's is refused before the ladder. The record keeps its bench as
     evidence/milestones/<L>.bench.json. L1 has no compare.
  5. The record: milestone.v1, checked by core.levels.load before it is written, then committed
     with its bench and profile.
  6. The tag level/<L> on that commit, never before the verdict. The core does not push: it prints
     the push of the level's commits and tag and who runs it. At delegation level full the agent
     runs it under its git grant when the remote is the project's own (core.delegation own-remote);
     otherwise it is ONE question to the person for the whole level, listing every kept change,
     never one per patch (audit 2026-12-14 section 7, D2).
  7. The closing summary: the person actions since the previous milestone (L1: since onboarding),
     from core.attention's counter, never the agent's own account, each one listed, beside the
     audit's section 6 budget for the project's level (D3).

`close --not-attempted` (L2, L3) writes status not_attempted: no ladder, no GPU, no time; it cites the
no-go forecast's point guess and upper bound, keeps the previous level's commit, and tags the
previous level's tag target. Refused (exit 2) unless optimization.attempt is by_forecast and the
registered forecast says no-go. It is never a 0%.

The L1 backfill: `close --level L1` on a project whose verdict has no open port cell writes L1 from
the current series (how a port finished before the levels existed gets its L1).

A milestone records changes of any kind, not only kernel bodies: changes.kept lists each kept patch
of the level (any file it touches) and a kept runtime change (patches/runtime.yaml); changes.dropped
lists each try not kept.

    python3.10 -I CORE/bin/aec core.milestone close --root R --level L2 --target T [--gpu-approved]
    python3.10 -I CORE/bin/aec core.milestone close --root R --level L3 --target T --not-attempted
    python3.10 -I CORE/bin/aec core.milestone show  --root R [--json]
    python3.10 -I CORE/bin/aec core.milestone try   --root R --level L2 --target T --patch P --reason TEXT

Exit codes: 0 closed (show: read), 1 red or blocked (named), 2 refused or unreadable, 3 budget.
"""
from __future__ import annotations

import argparse
import datetime as _dt
import hashlib
import json
import math
import os
import re
import shutil
import signal
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from core import levels as L
from core import milestone_try
from core.milestone_try import try_change  # noqa: F401 - core.phase offers `try` when this is callable

EXIT_OK, EXIT_RED, EXIT_REFUSED, EXIT_BUDGET = 0, 1, 2, 3
CLEAN_PATHS = ("patches", "evidence/forecasts", "project.yaml")
RUNTIME = "patches/runtime.yaml"
PROJECT = "project.yaml"
MILESTONES = "evidence/milestones"
ASIDE = "work/milestone"
TAG = "level/{level}"
LADDER_TIMEOUT_S = 12 * 3600   # the controller is held by the project's budget; this is the outer cap
BENCH_TIMEOUT_S = 4 * 3600
KILL_GRACE_S = 10
AUDIT = "docs/audits/2026-12-14-attention-budget.md"
_HEADER = re.compile(r"^(Reason|Level|Gain|Threshold):[ \t]*(.*?)[ \t]*$")
_REMOTE_NAME = re.compile(r"^[A-Za-z0-9_][A-Za-z0-9._-]*$")


class MilestoneError(Exception):
    code = EXIT_REFUSED


class Refused(MilestoneError):
    """The close cannot start or go on as asked: exit 2, nothing tagged."""
    code = EXIT_REFUSED


class Red(MilestoneError):
    """The series is not green, or the card is not this run's: exit 1, named, nothing tagged."""
    code = EXIT_RED


class Budget(MilestoneError):
    code = EXIT_BUDGET


@dataclass
class Steps:
    """The close's steps that run gates, the card or another row's code. None takes the core's own;
    tests put fakes here. Each one's default is resolved when it is used, so a core without the row
    that builds it refuses by name instead of failing to import."""
    ladder: Callable | None = None      # (root, target, gpu_approved) -> verdict.compute's result
    profile: Callable | None = None     # (root, level, target, targets_dir) -> Path of a profile.v1
    entry: Callable | None = None       # (root, *, target, device_uuid) -> (ok, problems): P4
    identity: Callable | None = None    # (target, targets_dir) -> the card's UUID or None
    exit: Callable | None = None        # (target, *, uuid, targets_dir) -> None, or why void: own_card_exit
    bench: Callable | None = None       # (root, target, targets_dir) -> Path of the bench artifact
    compare: Callable | None = None     # (a, b) -> (text, exit): core.bench.compare
    counter: Callable | None = None     # (root) -> core.attention.Count
    level: Callable | None = None       # (root) -> the delegation level a gate acts on
    ask: Callable | None = None         # (root, text) -> None: the one person question
    now: Callable | None = None         # () -> an ISO time, UTC, Z


# -- small readers --------------------------------------------------------------------------------

def _rel(root: Path, path: Path) -> str:
    return Path(path).resolve().relative_to(Path(root).resolve()).as_posix()


def _sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _ref(root: Path, path: Path) -> dict:
    return {"path": _rel(root, path), "sha256": _sha256(path)}


def _git(root: Path, *args: str, check: bool = True) -> subprocess.CompletedProcess:
    from core import gitenv
    try:
        proc = gitenv.run(root, *args)
    except gitenv.GitError as exc:
        raise Refused(str(exc)) from None
    if check and proc.returncode != 0:
        raise Refused(f"git {' '.join(args)} failed: {(proc.stderr or proc.stdout).strip()}")
    return proc


def _now() -> str:
    return _dt.datetime.now(_dt.timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def _when(text) -> _dt.datetime | None:
    if not isinstance(text, str) or not text:
        return None
    try:
        t = _dt.datetime.fromisoformat(text.replace("Z", "+00:00"))
    except ValueError:
        return None
    return t if t.tzinfo else t.replace(tzinfo=_dt.timezone.utc)


def _tag_commit(root: Path, level: str) -> str | None:
    proc = _git(root, "rev-parse", "-q", "--verify", f"refs/tags/{TAG.format(level=level)}^{{commit}}",
                check=False)
    return proc.stdout.strip() if proc.returncode == 0 and proc.stdout.strip() else None


def _scope(root: Path) -> dict:
    """The scope as written: for what is no level answer (git.remote, own_remote)."""
    import yaml
    from core.scope import SCOPE_FILE
    try:
        doc = yaml.safe_load((Path(root) / SCOPE_FILE).read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, yaml.YAMLError) as exc:
        raise Refused(f"{SCOPE_FILE} cannot be read ({type(exc).__name__})") from None
    return doc if isinstance(doc, dict) else {}


def _level_scope(root: Path) -> dict:
    """The scope's optimization block for a level answer (attempt, budget), read only through a
    verified freeze (core.scope.load_frozen; review 46, F1 on r431)."""
    from core.scope import ScopeError, load_frozen
    try:
        opt = load_frozen(root).get("optimization")
    except ScopeError as exc:
        raise Refused(str(exc)) from None
    return opt if isinstance(opt, dict) else {}


def _previous(root: Path, level: str) -> tuple[str | None, dict | None]:
    """(previous level, its milestone) for `level`; (None, None) for L1. Refused when it is not closed."""
    i = L.LEVELS.index(level)
    if i == 0:
        return None, None
    prev = L.LEVELS[i - 1]
    path = L.milestone_path(root, prev)
    if not path.exists():
        raise Refused(f"{prev} is not closed: close {prev} before {level} (core.milestone close --level {prev})")
    try:
        closed = L.closed(root)
        doc = L.load(path, "milestone.v1")
    except L.LevelError as exc:
        raise Refused(f"the closed levels cannot be read: {exc}") from None
    if prev not in closed:
        raise Refused(f"{prev} is not closed: close {prev} before {level}")
    return prev, doc


def _last_bench(root: Path, level: str) -> tuple[str, dict] | None:
    """(level, milestone) of the closest closed level below `level` that has a bench."""
    for prev in reversed(L.LEVELS[:L.LEVELS.index(level)]):
        path = L.milestone_path(root, prev)
        if path.exists():
            doc = L.load(path, "milestone.v1")
            if doc["status"] == "closed" and doc["time"]:
                return prev, doc
    return None


# -- preconditions ------------------------------------------------------------------------------

def _clean_problems(root: Path) -> list[str]:
    proc = _git(root, "status", "--porcelain", "--untracked-files=all", "--", *CLEAN_PATHS, check=False)
    if proc.returncode != 0:
        return [f"git status cannot be read: {proc.stderr.strip()}"]
    return [line[3:] for line in proc.stdout.splitlines() if line.strip()]


def _tries(root: Path, level: str) -> list[tuple[Path, dict]]:
    """_tries_and_adds' tries."""
    return _tries_and_adds(root, level)[0]


def _try_sets(root: Path, level: str) -> tuple[list[tuple[Path, dict]], list[tuple[Path, dict]], int]:
    """(this set's tries, the tries before the person's last restart, the number of counted restarts),
    as core.milestone_try.try_sets splits them (core.level_restart)."""
    from core import level_restart
    tries, adds = _tries_and_adds(root, level)
    try:
        this_set, before, restarts = level_restart.split(root, level, [(doc["n"], (p, doc)) for p, doc in tries],
                                                         adds)
    except level_restart.RestartError as exc:   # restarts recorded, but no verified freeze gives their policy
        raise Refused(str(exc)) from None
    return [e for _, e in this_set], [e for _, e in before], restarts


def _tries_and_adds(root: Path, level: str) -> tuple[list[tuple[Path, dict]], dict[int, str]]:
    """The level's tries, (path, doc): the working tree's, and every record HEAD's history committed
    over them (core.milestone_try.committed_tries), so a record deleted or rewritten, in the working
    tree or by a commit, still counts at close and in status (review 42 point 3, r414). A committed
    record the working tree no longer holds keeps its path, for the messages."""
    tdir = L.tries_dir(root, level)
    out: dict[int | str, tuple[Path, dict]] = {}
    for p in sorted(tdir.iterdir(), key=lambda p: (len(p.name), p.name)) if tdir.is_dir() else []:
        if p.is_symlink() or not p.is_file():
            raise Refused(f"{_rel(root, p)} is not a regular file: no try is read through it")
        try:
            doc = L.load(p, "try.v1")
        except L.LevelError as exc:
            raise Refused(str(exc)) from None
        out[doc["n"] if isinstance(doc.get("n"), int) else p.name] = (p, doc)
    try:
        committed = milestone_try.committed_records(root, level)
    except milestone_try.TryStop as exc:
        raise Refused(str(exc)) from None
    adds = {}
    for n, (doc, add) in committed.items():
        out[n] = (tdir / f"{n}.json", doc)
        adds[n] = add
    return sorted(out.values(), key=lambda e: (len(e[0].name), e[0].name)), adds


def _forecast(root: Path, level: str) -> tuple[Path, dict, str]:
    """(path, registered forecast, sha256 of its bytes), the bytes read once. Refused by name."""
    path = L.forecast_path(root, level)
    rel = _rel(root, path) if path.exists() else path.relative_to(root).as_posix()
    try:
        doc = L.registered_forecast(root, level)
    except L.LevelError as exc:
        raise Refused(f"{rel}: not the level's registered forecast: {exc}") from None
    try:
        sha = _sha256(path)
    except OSError:
        raise Refused(f"{rel} cannot be read") from None
    return path, doc, sha


def _check_forecast_hash(root: Path, fpath: Path, sha: str, tries: list[tuple[Path, dict]]) -> None:
    for p, t in tries:
        if t["forecast_sha256"] != sha:
            raise Refused(f"{_rel(root, fpath)} was edited after its tries: {_rel(root, p)} ran under sha256 "
                          f"{t['forecast_sha256'][:12]}, the file is {sha[:12]} now")


# -- the level's kept changes ------------------------------------------------------------------

def _header(path: Path) -> dict:
    """The patch header P8 writes (Reason:, Level:, Gain:, Threshold:), up to the diff itself."""
    try:
        return _header_of(path.read_bytes())
    except OSError:
        return {}


def _header_of(data: bytes) -> dict:
    out = {}
    for line in data.decode("utf-8", errors="replace").splitlines():
        if line.startswith(("diff ", "--- ", "+++ ", "@@")):
            break
        m = _HEADER.match(line)
        if m and m.group(1) not in out:
            out[m.group(1)] = m.group(2)
    return out


def _patch_dirs(root: Path, targets_dir: Path | None) -> list[Path]:
    from core.project import ProjectError, load_project
    try:
        project = load_project(root, targets_dir=targets_dir)
    except (ProjectError, OSError) as exc:
        raise Refused(f"project.yaml cannot be read: {exc}") from None
    return [Path(root) / c.patches for c in project.components]


def _dir_rel(root: Path, d: Path) -> str:
    """A component's patch directory relative to the root as project.yaml writes it, normalised and
    never resolved: the path the ladder reads, not a link's target (_disk_problems refuses a link)."""
    return Path(os.path.normpath(Path(d).relative_to(root))).as_posix()


def _head_files(root: Path) -> dict[str, tuple[str, str]]:
    """{path: (mode, blob id)} of every blob in HEAD's tree: the tree the level's tag will name."""
    proc = _git(root, "ls-tree", "-r", "-z", "--full-tree", "HEAD")
    out = {}
    for entry in filter(None, proc.stdout.split("\0")):
        meta, path = entry.split("\t", 1)
        mode, kind, oid = meta.split()
        if kind == "blob":
            out[path] = (mode, oid)
    return out


def _head_bytes(root: Path, rel: str) -> bytes | None:
    from core import gitenv
    try:
        return gitenv.read_blob(root, "HEAD", rel)
    except gitenv.ObjectError as exc:
        raise Refused(str(exc)) from None


def _head_patches(root: Path, dirs: list[str]) -> dict[str, bytes]:
    """{path: bytes} of the regular `*.patch` files directly in `dirs` in HEAD's tree, as committed:
    the series the tag names, never the disk's (an ignored, skip-worktree or assume-unchanged file
    is not in git status)."""
    return {rel: _head_bytes(root, rel) or b"" for rel, (mode, _) in _head_files(root).items()
            if rel.endswith(".patch") and Path(rel).parent.as_posix() in dirs and mode in ("100644", "100755")}


def _disk_problems(root: Path, targets_dir: Path | None) -> list[str]:
    """Each file the ladder would read from disk that is not HEAD's: project.yaml, a `*.patch` in a
    component's patch directory, or patches/runtime.yaml, added, changed or removed on disk where
    git status does not show it (ignored, skip-worktree, assume-unchanged), or a symlink; and a
    patch directory reached through a link, on disk or in HEAD. The ladder measures the disk; the
    record and the tag name HEAD. project.yaml first: the patch directories are read from it."""
    root = Path(root)
    files = _head_files(root)
    out = []
    head, disk = {}, {}
    for rel in (PROJECT, RUNTIME):
        if rel in files:
            head[rel] = _head_bytes(root, rel) or b""
        if (root / rel).exists() or (root / rel).is_symlink():
            disk[rel] = root / rel
    dirs = []
    for comp in _patch_dirs(root, targets_dir):
        rel = _dir_rel(root, comp)
        parts = [] if rel == "." else rel.split("/")
        steps = ["/".join(parts[:i]) for i in range(1, len(parts) + 1)]
        linked = next((s for s in steps if (root / s).is_symlink()), None) \
            or next((s for s in steps if s in files), None)   # a blob or a link in HEAD, not a tree
        if linked is not None:
            out.append(f"{rel}: {linked} is a link or a file, on disk or in HEAD, not a directory")
            continue
        dirs.append(rel)
        d = root / rel
        if d.is_dir():
            for f in d.iterdir():
                if f.name.endswith(".patch"):
                    disk[(Path(rel) / f.name).as_posix()] = f   # by its own name, never resolved
    head.update(_head_patches(root, dirs))
    for rel in sorted(set(head) | set(disk)):
        f = disk.get(rel)
        if f is None:
            out.append(f"{rel} is committed and not on disk")
        elif f.is_symlink() or not f.is_file():
            out.append(f"{rel} is not a regular file on disk")
        elif rel not in head:
            out.append(f"{rel} is on disk and not committed")
        elif f.read_bytes() != head[rel]:
            out.append(f"{rel} on disk is not the committed file")
    return out


def kept_patches(root: Path, level: str, targets_dir: Path | None = None) -> list[Path]:
    """The kept patches of `level` (header `Level: <level>`) in HEAD's tree, NEWEST first: by the
    commit that added each (git order), then by name."""
    root = Path(root)
    head = _head_patches(root, [_dir_rel(root, d) for d in _patch_dirs(root, targets_dir)])
    found = [root / rel for rel, data in head.items() if _header_of(data).get("Level") == level]
    if not found:
        return []
    order = {sha: i for i, sha in enumerate(_git(root, "rev-list", "HEAD").stdout.split())}

    def age(p: Path) -> int:   # rev-list lists the newest first: a smaller index is newer
        sha = _git(root, "log", "-1", "--format=%H", "--diff-filter=A", "--", f":(literal){p.relative_to(root).as_posix()}",
                   check=False).stdout.strip()
        return order.get(sha, -1)
    found.sort(key=lambda p: p.relative_to(root).as_posix(), reverse=True)   # one commit's patches: the later name first
    found.sort(key=age)                                     # stable: the commit decides first
    return found


def _forms(data: bytes) -> set[str]:
    """The sha256 a kept patch may carry as its try's candidate_sha256: the file, or the file without
    the header lines P8 puts before the candidate (Reason:, Level:, Gain:, Threshold:), with and
    without the blank lines after them. Nothing else is dropped: git apply reads a hunk anywhere in
    the file, so bytes before the first `diff ` line are part of what is applied."""
    def sha(lines: list[bytes]) -> str:
        return hashlib.sha256(b"".join(lines)).hexdigest()
    lines = data.splitlines(keepends=True)
    out = {sha(lines)}
    i = 0
    while i < len(lines) and _HEADER.match(lines[i].decode("utf-8", "replace").rstrip("\r\n")):
        i += 1
    out.add(sha(lines[i:]))
    while i < len(lines) and not lines[i].strip():
        i += 1
    out.add(sha(lines[i:]))
    return out


def _components(text: str | None):
    """project.yaml's components as written, or None when it cannot be read."""
    import yaml
    try:
        doc = yaml.safe_load(text) if text is not None else None
    except yaml.YAMLError:
        return None
    return doc.get("components") if isinstance(doc, dict) else None


def unbound_changes(root: Path, level: str, prev: str, tries: list[tuple[Path, dict]],
                    targets_dir: Path | None = None) -> list[str]:
    """Each change to the series since level/<prev> that no kept try of `level` ran, by name: a
    `*.patch` added, changed or removed in a component's patch directory, or patches/runtime.yaml.
    Read from HEAD's tree, the one the tag names."""
    root = Path(root)
    base = _tag_commit(root, prev)
    if base is None:
        return [f"the tag {TAG.format(level=prev)} is missing: the changes of {level} cannot be read"]
    out = []
    then = _git(root, "show", f"{base}:project.yaml", check=False)
    try:
        now = (_head_bytes(root, "project.yaml") or b"").decode("utf-8")
    except UnicodeDecodeError:
        now = None
    was = _components(then.stdout if then.returncode == 0 else None)
    if was is None or _components(now) != was:
        out.append(f"project.yaml components (source, sha or patches directory) are not those of "
                   f"{TAG.format(level=prev)}")
    dirs = [_dir_rel(root, d) for d in _patch_dirs(root, targets_dir)]
    head = _head_patches(root, dirs)
    proc = _git(root, "diff", "--no-renames", "--name-status", "-z", base, "HEAD", "--",
                *(f":(literal){d}" for d in dirs), f":(literal){RUNTIME}")
    fields = proc.stdout.split("\0")
    kept_patch = {t["candidate_sha256"] for _, t in tries if t["kept"] and t["kind"] == "patch"}
    runtime = sorted((t["n"], t["candidate_sha256"]) for _, t in tries if t["kept"] and t["kind"] == "runtime")
    for status, rel in zip(fields[0::2], fields[1::2]):
        if rel == RUNTIME:
            data = _head_bytes(root, rel) if _head_files(root).get(rel, ("",))[0] in ("100644", "100755") else None
            if status == "D":
                out.append(f"{rel} removed, no try")
            elif not runtime:
                out.append(f"{rel} changed, no kept runtime try")
            elif data is None or hashlib.sha256(data).hexdigest() != runtime[-1][1]:
                out.append(f"{rel} is not the candidate of the newest kept runtime try "
                           f"({_rel(root, L.tries_dir(root, level))}/{runtime[-1][0]}.json)")
            continue
        if not rel.endswith(".patch") or Path(rel).parent.as_posix() not in dirs:
            continue                      # the trees read <patches dir>/*.patch only
        if status == "D":
            out.append(f"{rel} removed, no try")
        elif status not in ("A", "M") or rel not in head:
            out.append(f"{rel} is not a regular patch file ({status})")
        elif _header_of(head[rel]).get("Level") != level:
            out.append(f"{rel} is not labeled Level: {level}")
        elif not _forms(head[rel]) & kept_patch:
            out.append(f"{rel} {'added' if status == 'A' else 'changed'}, no kept try of {level} ran it")
    return out


def _changes(root: Path, level: str, tries: list[tuple[Path, dict]], targets_dir: Path | None,
             bisected: list[dict]) -> dict:
    kept = [{"ref": p.relative_to(root).as_posix(),   # HEAD's path, never a link's target
             "reason": _header_of(_head_bytes(root, p.relative_to(root).as_posix()) or b"").get("Reason")
             or "no Reason: line in the patch"}
            for p in reversed(kept_patches(root, level, targets_dir))]
    runtime = [t for _, t in tries if t["kept"] and t["kind"] == "runtime"]
    if runtime and _head_bytes(root, RUNTIME) is not None:
        kept.append({"ref": RUNTIME, "reason": "; ".join(t["reason"] for t in runtime)})
    dropped = [{"ref": _rel(root, p), "reason": f"{t['why']}: {t['reason']}"} for p, t in tries if not t["kept"]]
    return {"kept": kept, "dropped": dropped, "bisected_out": list(bisected)}


# -- the ladder and the bisect -----------------------------------------------------------------

def _run_capped(argv: list[str], cwd: Path, timeout: float, env: dict | None = None) -> int | None:
    """Run `argv` in a process group of its own, output to ours; None when it outlived `timeout`."""
    proc = subprocess.Popen(argv, cwd=cwd, env=env, start_new_session=True)
    try:
        return proc.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        for sig in (signal.SIGTERM, signal.SIGKILL):
            try:
                os.killpg(proc.pid, sig)
            except ProcessLookupError:
                break
            try:
                proc.wait(timeout=KILL_GRACE_S)
                break
            except subprocess.TimeoutExpired:
                continue
        return None


def _default_ladder(targets_dir: Path | None) -> Callable:
    def ladder(root: Path, target: str, gpu_approved: bool) -> dict:
        from core import launch, verdict
        args = ["--root", str(root)] + (["--targets-dir", str(targets_dir)] if targets_dir else []) \
            + (["--gpu-approved"] if gpu_approved else [])
        code = _run_capped(launch.argv("core.loop.controller", *args), Path(root), LADDER_TIMEOUT_S,
                           env=launch.env(root))
        if code is None:
            raise Budget(f"the ladder ran past {LADDER_TIMEOUT_S} s and was stopped")
        if code == 3:
            raise Budget("the controller stopped on the budget (exit 3)")
        if code in (2, 4):
            raise Refused(f"the controller refused the gate run (exit {code}): see its output above")
        try:
            return verdict.compute(Path(root), targets_dir=targets_dir)
        except Exception as exc:  # noqa: BLE001 - an unreadable verdict is no green, said as such
            raise Refused(f"the verdict cannot be computed: {exc}") from None
    return ladder


def _cells(result: dict) -> list[tuple[str, str, str]]:
    return [(f["gate"], f["target"], "red") for f in result.get("failures", [])] \
        + [(n["gate"], n["target"], n.get("reason") or "not verified") for n in result.get("not_verified", [])]


def open_cells(result: dict) -> list[tuple[str, str, str]]:
    """(gate, target, why) of every open cell outside the delivery gates (core.phase's port cells)."""
    from core.phase import DELIVERY_GATES
    return [c for c in _cells(result) if c[0] not in DELIVERY_GATES]


def _green(result: dict) -> bool:
    """core.phase's reading: a pass (handoff or remote-verification), or open cells that are all
    delivery cells (deliver). A verdict that is not a pass and names no cell is not green."""
    from core import verdict
    from core.phase import DELIVERY_GATES
    try:
        if verdict.exit_code(result) in (verdict.EXIT_OK, verdict.EXIT_WORKING_CLAIM):
            return True
        cells = _cells(result)
    except (KeyError, TypeError):
        return False
    return bool(cells) and all(g in DELIVERY_GATES for g, _, _ in cells)


def _named(cells) -> str:
    return ", ".join(f"{g}/{t} ({why})" for g, t, why in cells) or "none named"


def _aside(root: Path, level: str, patch: Path) -> Path:
    dest = Path(root) / ASIDE / level / "aside" / _rel(root, patch)
    dest.parent.mkdir(parents=True, exist_ok=True)
    os.replace(patch, dest)
    return dest


def _bisect(root: Path, level: str, target: str, ladder: Callable, gpu_approved: bool,
            targets_dir: Path | None, say: Callable) -> tuple[dict, list[dict]]:
    """Run the ladder until green, bisecting the level's kept patches out newest first.
    Returns (green verdict, bisected_out). Raises Red naming the cells."""
    bisected: list[dict] = []
    while True:
        result = ladder(root, target, gpu_approved)
        if _green(result):
            return result, bisected
        cells = open_cells(result)
        red = [c for c in cells if c[2] == "red"]
        if not red:
            raise Red(f"{level}: verdict {result.get('verdict')!r}, no red cell to bisect, cells not verified: "
                      f"{_named(cells)}")
        kept = kept_patches(root, level, targets_dir)
        if not kept:
            raise Red(f"{level}: red cells and no kept patch of {level} left to bisect: {_named(red)}")
        moved: list[tuple[Path, Path]] = []
        guilty = None
        try:
            for patch in kept:          # newest first
                moved.append((patch, _aside(root, level, patch)))
                say(f"milestone {level}: bisect: ladder without {_rel(root, patch)}")
                if _green(ladder(root, target, gpu_approved)):
                    guilty = patch
                    break
        finally:
            for patch, dest in moved:
                os.replace(dest, patch)
        if guilty is None:
            raise Red(f"{level}: still red with every kept patch of {level} set aside, the fault is not "
                      f"the level's: {_named(red)}")
        rel = _rel(root, guilty)
        reason = f"red cells {_named(red)} green without it; its reason: {_header(guilty).get('Reason') or '-'}"
        _git(root, "rm", "-q", "--", f":(literal){rel}")
        _git(root, "commit", "-q", "-m", f"milestone {level}: bisect out {rel}", "--", f":(literal){rel}")
        bisected.append({"ref": rel, "reason": reason})
        say(f"milestone {level}: {rel} bisected out; the full ladder runs again over the rest")


# -- the time ----------------------------------------------------------------------------------

def _default_bench() -> Callable:
    def bench(root: Path, target: str, targets_dir: Path | None) -> Path:
        from core import launch
        args = ["--gate", "bench", "--target", target, "--root", str(root), "--gpu-approved"] \
            + (["--targets-dir", str(targets_dir)] if targets_dir else [])
        argv = launch.argv("core.bench", *args)
        # The bench's run wrapper (the sampler) names the project only by AEC_PROJECT_ROOT: unset, every
        # repeat's telemetry is unvouched and the bench void (launch.env).
        proc = subprocess.Popen(argv, cwd=root, env=launch.env(root), stdout=subprocess.PIPE, text=True,
                                start_new_session=True)
        try:
            out, _ = proc.communicate(timeout=BENCH_TIMEOUT_S)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL)
            proc.communicate()
            raise Red(f"bench/{target} ran past {BENCH_TIMEOUT_S} s and was stopped") from None
        lines = (out or "").strip().splitlines()
        if not lines:
            raise Red(f"bench/{target} wrote no artifact (exit {proc.returncode})")
        return Path(lines[-1].strip())
    return bench


def _median(doc: dict) -> float | None:
    later = ((doc.get("payload") or {}).get("measurements") or {}).get("later") or {}
    m = later.get("median")
    return float(m) if isinstance(m, (int, float)) and m > 0 else None


def _time(root: Path, level: str, target: str, targets_dir: Path | None, gpu_approved: bool,
          steps: Steps) -> tuple[dict, float | None, Path]:
    """(time block, measured speed-up against the previous bench or None, the bench copy)."""
    from core.loop import gpu_series
    own_card = None   # the OwnCardNote level_entry gave: the card is read again once the bench has run
    if not gpu_approved:
        entry = steps.entry or getattr(gpu_series, "level_entry", None)
        if entry is None:
            raise Refused("gpu_series.level_entry (task P4) is not in this core: the close's bench uses the "
                          "card only under the person's --gpu-approved")
        uuid = (steps.identity or gpu_series.identity)(target, targets_dir)
        if not isinstance(uuid, str) or not uuid or "," in uuid:
            raise Red(f"target {target}'s one card cannot be named ({uuid!r}): no bench run")
        # The target's own targets dir: level_entry reads the target's card from it, as identity did.
        ok, problems = entry(root, target=target, device_uuid=uuid, targets_dir=targets_dir)
        if not ok:
            raise Red(f"bench/{target}: the card is not this run's: " + "; ".join(problems or ["no reason given"]))
        own_card = next((p for p in problems or [] if isinstance(p, gpu_series.OwnCardNote)), None)
    art_path = Path((steps.bench or _default_bench())(root, target, targets_dir))
    if own_card is not None:
        # The own card is time-shared (level_entry): read it again once the bench has run, before its
        # artifact is read, compared or copied; a foreign holder then voids the time, as after a gate.
        void = (steps.exit or gpu_series.own_card_exit)(target, uuid=own_card.uuid, targets_dir=targets_dir)
        if void is not None:
            raise Red(f"bench/{target} is void, nothing recorded: {void}. Close again when no foreign "
                      f"process holds the card")
    try:
        data = art_path.read_bytes()
        art = json.loads(data)
    except (OSError, ValueError) as exc:
        raise Red(f"bench/{target}: the artifact cannot be read ({type(exc).__name__})") from None
    if not isinstance(art, dict) or art.get("status") != "pass" or _median(art) is None:
        raise Red(f"bench/{target} did not pass ({art.get('status') if isinstance(art, dict) else 'unreadable'}): "
                  f"a level is closed on a passing bench")
    copy = Path(root) / MILESTONES / f"{level}.bench.json"
    block = {"bench": None, "compare": None}
    speedup = None
    last = _last_bench(root, level)
    if last is not None:
        against, prev = last
        prev_path = Path(root) / prev["time"]["bench"]["path"]
        try:
            prev_bytes = prev_path.read_bytes()
        except OSError:
            raise Refused(f"{prev['time']['bench']['path']}: {against}'s bench cannot be read") from None
        if hashlib.sha256(prev_bytes).hexdigest() != prev["time"]["bench"]["sha256"]:
            raise Refused(f"{prev['time']['bench']['path']} is not the bench {against} recorded (sha256 differs)")
        prev_doc = json.loads(prev_bytes)
        compare = steps.compare
        if compare is None:
            from core.bench import compare
        text, code = compare(prev_doc, art)
        if int(code) != 0:   # another card, target, input or frozen reference: no speed-up to record
            first = (text or "").strip().splitlines()[:1]
            raise Refused(f"bench/{target}: core.bench.compare refuses {level}'s bench against {against}'s "
                          f"(exit {int(code)}): {first[0] if first else 'no reason given'}. A level closes on "
                          f"its speed-up against the previous level's bench, on the card and target {against} "
                          f"ran on")
        block["compare"] = {"against": against, "exit": int(code), "text": text}
        a, b = _median(prev_doc), _median(art)
        if a and b:
            speedup = a / b
    from core.evidence.write import atomic_write_in_dir
    atomic_write_in_dir(copy.parent, copy.name, data.decode("utf-8"))   # after the compare: a refusal leaves none
    block["bench"] = _ref(root, copy)
    return block, speedup, copy


def _worst(root: Path, target: str, recipe_hash: str) -> list[dict]:
    """accuracy.worst from the reference cell's artifact, the largest deviation against its bound
    first; [] when the cell has no metrics to read. The reference gate keeps the judge's rows as
    payload.metrics (core.loop.adapter_gate); a row with no finite measured value, reference or
    tolerance (not measured, not a number) has no deviation and is left out, never the whole list."""
    from core import verdict
    try:
        art = verdict.cell_artifact(verdict.load_evidence(Path(root) / "evidence"), "reference", target,
                                    recipe_hash)
        rows = ((art or {}).get("payload") or {}).get("metrics") or []
    except Exception:  # noqa: BLE001 - worst is a summary of the cell, never a reason to refuse the close
        return []
    out = []
    for r in rows if isinstance(rows, list) else []:
        if not isinstance(r, dict) or not isinstance(r.get("name"), str) or not r["name"]:
            continue
        nums = [r.get(k) for k in ("measured", "reference", "tolerance")]
        if not all(isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x) for x in nums):
            continue
        measured, ref, tol = (float(x) for x in nums)
        if tol < 0:
            continue
        kind = r.get("kind") if r.get("kind") in ("abs", "rel") else "abs"
        dev = abs(measured - ref)
        if kind == "rel" and ref != 0:
            dev = dev / abs(ref)
        out.append({"metric": r["name"], "deviation": dev, "tolerance": tol, "kind": kind})

    def weight(w):   # deviation over its bound; any deviation over a bound of 0 ranks first
        if w["tolerance"]:
            return w["deviation"] / w["tolerance"]
        return math.inf if w["deviation"] else 0.0
    return sorted(out, key=lambda w: -weight(w))[:5]


# -- record, tag, push, summary ----------------------------------------------------------------

def _write_record(root: Path, level: str, doc: dict) -> Path:
    from core.evidence.write import atomic_write_in_dir
    path = L.milestone_path(root, level)
    text = json.dumps(doc, indent=2, sort_keys=True) + "\n"
    probe = path.parent / f".{path.name}.check"
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        probe.write_text(text, encoding="utf-8")
        L.load(probe, "milestone.v1")
    except L.LevelError as exc:
        raise Refused(f"the milestone would not be valid: {exc}") from None
    finally:
        probe.unlink(missing_ok=True)
    atomic_write_in_dir(path.parent, path.name, text)
    return path


def _tag_blocked(root: Path, level: str) -> str | None:
    """Why `git tag` could not make refs/tags/level/<level> now, or None, read without writing: a
    ref at it, on a directory it needs (refs/tags/level) or under it (refs/tags/level/<level>/x),
    packed or loose, a loose file git does not read as a ref in the way, or its lock."""
    ref = f"refs/tags/{TAG.format(level=level)}"
    for name in _git(root, "for-each-ref", "--format=%(refname)", "refs/tags/").stdout.splitlines():
        if name == ref or ref.startswith(name + "/") or name.startswith(ref + "/"):
            return f"the ref {name} is there"
    parts = ref.split("/")
    rels = ["/".join(parts[:i]) for i in range(3, len(parts) + 1)] + [ref + ".lock"]
    paths = _git(root, "rev-parse", *(a for rel in rels for a in ("--git-path", rel))).stdout.splitlines()
    for rel, at in zip(rels, paths):
        f = Path(root) / at
        if rel == ref or rel.endswith(".lock"):
            if f.exists() or f.is_symlink():
                return f"{rel} is there in the git directory ({at})"
        elif f.is_symlink() or (f.exists() and not f.is_dir()):
            return f"{rel} is a file in the git directory ({at}), where the tag needs a directory"
    return None


def _close_out(root: Path, level: str, doc: dict, extra: list[Path], tag_at: str | None, message: str) -> Path:
    """The record written, committed with `extra` and tagged; the tag's ref is read first, so a ref
    git could not make leaves nothing written (no record without its tag)."""
    blocked = _tag_blocked(root, level)
    if blocked:
        raise Refused(f"the tag {TAG.format(level=level)} cannot be made: {blocked}; nothing was "
                      f"recorded (move that ref or file aside, then close again)")
    path = _write_record(root, level, doc)
    _commit_and_tag(root, level, [path, *extra], tag_at, message)
    return path


def _commit_and_tag(root: Path, level: str, paths: list[Path], tag_at: str | None, message: str) -> str:
    rels = [_rel(root, p) for p in paths]
    _git(root, "add", "--", *rels)
    _git(root, "commit", "-q", "-m", message, "--", *rels)
    head = _git(root, "rev-parse", "HEAD").stdout.strip()
    _git(root, "tag", "-a", "-m", message, TAG.format(level=level), tag_at or head)
    return head


def _delegation_level(root: Path) -> str:
    from core import autonomy
    try:
        return autonomy.gate_level(autonomy.read(Path(root)))
    except Exception:  # noqa: BLE001 - an unreadable level is control, never the agent's
        return "control"


def _own_remote(root: Path) -> tuple[str | None, str | None]:
    """(remote name, why not own): the first remote every push URL of which is git.remote."""
    from core import delegation
    scope = _scope(root)
    names = _git(root, "remote", check=False).stdout.split()
    why = "the repository has no remote"
    for name in names:
        urls = delegation.push_urls(root, name)
        bad = [w for w in (delegation.own_remote_why(u, scope) for u in urls) if w] if urls else ["no push URL"]
        if not bad:
            answer = delegation.own_answer_why(root)
            return name, answer
        why = f"{name}: " + "; ".join(bad)
    return (names[0] if names else None), why


def push_plan(root: Path, level: str, mode: str, changes: dict) -> tuple[str, str, str | None]:
    """(who, command, the question for the person or None). One push for the whole level."""
    import shlex
    from core import delegation
    remote, why = _own_remote(root)
    if remote is not None and not _REMOTE_NAME.match(remote):
        why = (f"{why}; " if why else "") + f"the remote name {remote!r} is not a plain name"
        remote = None
    command = " ".join(shlex.quote(a) for a in ("git", "-C", str(root), "push", remote or "REMOTE", "HEAD",
                                                f"refs/tags/{TAG.format(level=level)}"))
    cell = delegation.cell("push-own", mode)
    if cell == "agent" and why is None:
        return "agent", command, None
    listed = "\n".join(f"  - {c['ref']}: {c['reason']}" for c in changes["kept"]) or "  (no kept change)"
    out = "\n".join(f"  - {c['ref']}: {c['reason']}" for c in changes["bisected_out"])
    reason = (f"at delegation level {mode} a push asks the person" if cell != "agent"
              else f"the remote is not the project's own ({why})")
    question = (f"Push level {level} -- one approval for the whole level ({reason}). It carries "
                f"{len(changes['kept'])} kept change(s):\n{listed}\n"
                + (f"bisected out, not pushed as kept:\n{out}\n" if out else "")
                + f"Answer yes and the agent runs, or run yourself:\n  {command}")
    return "person", command, question


def _default_ask(root: Path, text: str) -> None:
    print("PERSON: " + text.replace("\n", "\nPERSON: "))


def summary(root: Path, level: str, since: str | None, counter: Callable | None) -> tuple[str, int | None]:
    """_actions, then at L3 the portfolio's trial count and hours (core.portfolio.close_lines; they
    spend the portfolio's budget, not the level's), whatever the count gave."""
    text, count = _actions(root, level, since, counter)
    from core import portfolio
    extra = portfolio.close_lines(Path(root), level)
    return "\n".join([text, *extra]), count


def _actions(root: Path, level: str, since: str | None, counter: Callable | None) -> tuple[str, int | None]:
    """(the closing summary, the count or None when it cannot be read): the person actions since the
    previous milestone's closed_at (L1: since onboarding), from core.attention's counter, never the
    agent's list. An action with no time is counted: the counter cannot place it, so it counts high."""
    head = f"person actions since {'the previous milestone (' + since + ')' if since else 'onboarding'}"
    if counter is None:
        try:
            from core import attention
        except ImportError:
            return (f"{head}: UNKNOWN -- core.attention (row test/attention-budget-e2e) is not in this core; "
                    f"budget: {AUDIT} section 6"), None
        counter = attention.count
    try:
        c = counter(Path(root))
    except Exception as exc:  # noqa: BLE001 - an unreadable count is UNKNOWN, never 0
        return f"{head}: UNKNOWN -- the count cannot be read ({type(exc).__name__}: {exc})", None
    if not c.readable:
        return f"{head}: UNKNOWN -- " + "; ".join(c.problems), None
    cut = _when(since)
    acts = [a for a in c.counted if cut is None or _when(a.at) is None or _when(a.at) >= cut]
    lines = [f"{head}: {len(acts)}"]
    for a in acts:
        lines.append("  " + a.line() + ("  (no time recorded: counted)" if cut is not None and not a.at else ""))
    pending = [a for a in c.actions if a.pending]
    lines += ["  " + a.line() for a in pending]
    lines.append(f"budget ({AUDIT} section 6): {c.row()}")
    return "\n".join(lines), len(acts)


# -- close ---------------------------------------------------------------------------------------

def _preflight(root: Path, level: str) -> None:
    if L.milestone_path(root, level).exists():
        raise Refused(f"{level} is already closed ({_rel(root, L.milestone_path(root, level))})")
    if _tag_commit(root, level) is not None:
        raise Refused(f"the tag {TAG.format(level=level)} already exists: a level is tagged once")
    blocked = _tag_blocked(root, level)
    if blocked:
        raise Refused(f"the tag {TAG.format(level=level)} cannot be made: {blocked}; move it aside first")
    dirty = _clean_problems(root)
    if dirty:
        raise Refused("the work tree is not clean under patches/, evidence/forecasts/ and project.yaml: " + ", ".join(dirty[:8]))


def close(root: Path, *, level: str, target: str, no_go: bool = False, gpu_approved: bool = False,
          targets_dir: Path | None = None, steps: Steps | None = None,
          say: Callable[[str], None] = print) -> Path:
    """Close `level` for `target`: the milestone record, its commit and tag, the push and the summary.
    Returns the record's path. Raises Refused, Red or Budget."""
    root = Path(root)
    steps = steps or Steps()
    if level not in L.LEVELS:
        raise Refused(f"{level!r} is not a level ({', '.join(L.LEVELS)})")
    from core.project import ProjectError, load_project, target_roles, targets_dir_of
    try:
        targets_dir = targets_dir_of(root, targets_dir, target=target)   # the freeze's: the project's own, or the core's
    except ProjectError as exc:
        raise Refused(f"the target profiles: {exc}") from None
    try:
        project = load_project(root, targets_dir=targets_dir)
    except (ProjectError, OSError) as exc:
        raise Refused(f"project.yaml cannot be read: {exc}") from None
    if target not in project.targets:
        raise Refused(f"target {target!r} is not listed in project.yaml")
    roles, _ = target_roles([target], targets_dir)
    card_role = roles.get(target, "development")
    _preflight(root, level)
    astray = _disk_problems(root, targets_dir)
    if astray:
        raise Refused("the files the ladder reads are not HEAD's, which the tag names (git status does not "
                      "show an ignored, skip-worktree or assume-unchanged file): " + "; ".join(astray[:8]))
    prev, prev_doc = _previous(root, level)
    if no_go:
        return _close_not_attempted(root, level, target, card_role, prev, prev_doc, steps, say)
    last = _last_bench(root, level)
    if last is not None and last[1]["target"] != target:
        raise Refused(f"{last[0]} was closed on target {last[1]['target']}: {level}'s speed-up is measured against "
                      f"that bench, and core.bench.compare refuses another target; close {level} on "
                      f"{last[1]['target']}")
    tries: list[tuple[Path, dict]] = []
    fref = fdoc = None
    if level != "L1":
        tries = _tries(root, level)
        fpath, fdoc, fsha = _forecast(root, level)
        _check_forecast_hash(root, fpath, fsha, tries)
        unbound = unbound_changes(root, level, prev, tries, targets_dir)
        if unbound:
            raise Refused(f"changes since {TAG.format(level=prev)} that no kept try of {level} ran (a level's "
                          f"changes go through its tries): " + "; ".join(unbound))
        fref = {"path": _rel(root, fpath), "sha256": fsha}
    elif _tries(root, level) or L.forecast_path(root, level).exists():
        raise Refused("L1 has no forecast and no tries: evidence/forecasts/L1.json or evidence/tries/L1 is there")

    result, bisected = _bisect(root, level, target, steps.ladder or _default_ladder(targets_dir), gpu_approved,
                               targets_dir, say)
    from core import verdict
    commit = _git(root, "rev-parse", "HEAD").stdout.strip()
    profile_fn = steps.profile
    if profile_fn is None:
        try:
            from core import profile as profile_mod
        except ImportError:
            raise Refused("core.profile (task P5) is not in this core: a level is closed with its profile") from None

        def profile_fn(r, lv, t, td):
            return profile_mod.run(r, level=lv, target=t, targets_dir=td)
    try:
        prof_path = Path(profile_fn(root, level, target, targets_dir))
    except MilestoneError:
        raise
    except Exception as exc:  # noqa: BLE001 - the profile's own refusal, by name
        raise Red(f"the profile of {level} was not made: {exc}") from None
    time_block, speedup, bench_copy = _time(root, level, target, targets_dir, gpu_approved, steps)
    runtime = root / RUNTIME
    doc = {
        "schema_version": "milestone.v1", "level": level, "tag": TAG.format(level=level), "commit": commit,
        "recipe_hash": result.get("recipe_hash") or "unknown",
        "runtime_sha256": _sha256(runtime) if runtime.is_file() else None,
        "target": target, "card_role": card_role,
        "accuracy": {"verdict_exit": verdict.exit_code(result),
                     "worst": _worst(root, target, result.get("recipe_hash") or "")},
        "time": time_block, "profile": _ref(root, prof_path),
        "changes": _changes(root, level, tries, targets_dir, bisected),
        "forecast": fref,
        "forecast_vs_result": None if fdoc is None else {
            "upper_bound": fdoc["upper_bound"], "point_guess": fdoc["point_guess"], "measured_speedup": speedup},
        "status": "closed", "reason": None, "closed_at": (steps.now or _now)(),
    }
    path = _close_out(root, level, doc, [bench_copy, prof_path], None,
                      f"milestone {level}: closed on {target}"
                      + (f", x{speedup:.3f} against {time_block['compare']['against']}" if speedup else ""))
    say(f"milestone {level}: closed, {_rel(root, path)}, tag {doc['tag']} on {commit[:12]}")
    _after(root, level, doc, prev_doc, steps, say)
    return path


def _close_not_attempted(root: Path, level: str, target: str, card_role: str, prev: str | None,
                         prev_doc: dict | None, steps: Steps, say: Callable) -> Path:
    if level == "L1" or prev_doc is None:
        raise Refused("L1 is never not attempted: it is the port")
    attempt = _level_scope(root).get("attempt")
    if attempt != "by_forecast":
        raise Refused(f"optimization.attempt is {attempt!r}: a level is skipped only under by_forecast, "
                      f"after a no-go forecast")
    fpath, fdoc, fsha = _forecast(root, level)
    if fdoc["decision"] != "no-go":
        raise Refused(f"{_rel(root, fpath)} says {fdoc['decision']}: the level is attempted, never skipped")
    tries = _tries(root, level)
    _check_forecast_hash(root, fpath, fsha, tries)
    kept = [_rel(root, p) for p, t in tries if t["kept"]]
    if kept:
        raise Refused(f"{level} has kept tries ({', '.join(kept)}): a level whose tries kept a change was "
                      f"attempted; close it with its series, never as not attempted")
    prev_tag = _tag_commit(root, prev)
    if prev_tag is None:
        raise Refused(f"the tag {TAG.format(level=prev)} is missing: the skipped level tags its target")
    doc = {
        "schema_version": "milestone.v1", "level": level, "tag": TAG.format(level=level),
        "commit": prev_doc["commit"], "recipe_hash": prev_doc["recipe_hash"],
        "runtime_sha256": prev_doc["runtime_sha256"], "target": target, "card_role": card_role,
        "accuracy": prev_doc["accuracy"], "time": None, "profile": None,
        "changes": {"kept": [], "dropped": [], "bisected_out": []},
        "forecast": {"path": _rel(root, fpath), "sha256": fsha},
        "forecast_vs_result": {"upper_bound": fdoc["upper_bound"], "point_guess": fdoc["point_guess"],
                               "measured_speedup": None},
        "status": "not_attempted",
        "reason": (f"no-go forecast: point guess x{fdoc['point_guess']:g}, upper bound x{fdoc['upper_bound']:g} "
                   f"under the threshold x{fdoc['threshold']:g}; optimization.attempt by_forecast"),
        "closed_at": (steps.now or _now)(),
    }
    bad = L._skip_problems(root, level, doc)  # noqa: SLF001 - the rule core.levels counts the skip by
    if bad:
        raise Refused(f"{level} cannot be recorded as not attempted: " + "; ".join(bad))
    path = _close_out(root, level, doc, [], prev_tag, f"milestone {level}: not attempted (no-go forecast)")
    say(f"milestone {level}: not attempted, {_rel(root, path)}, tag {doc['tag']} on {prev_tag[:12]} "
        f"({prev}'s target); no GPU was used")
    _after(root, level, doc, prev_doc, steps, say)
    return path


def _after(root: Path, level: str, doc: dict, prev_doc: dict | None, steps: Steps, say: Callable) -> None:
    """Steps 6 and 7 after the tag: the push (one person question where the level asks one) and the
    closing summary."""
    mode = (steps.level or _delegation_level)(root)
    who, command, question = push_plan(root, level, mode, doc["changes"])
    if question is None:
        say(f"push ({who}, under its git grant, the remote is the project's own): {command}")
    else:
        (steps.ask or _default_ask)(root, question)
    text, _ = summary(root, level, prev_doc["closed_at"] if prev_doc else None, steps.counter)
    say(text)
    say(cost_line(root, level, doc["closed_at"]))


def cost_line(root: Path, level: str, closed_at: str | None) -> str:
    """The level's cost, from its try records: the tries, kept and dropped; their summed wall_s in
    minutes; and the wall hours since the first try's entry (`at`) to the close. The line counts the
    agent's work: the gap before the level's first try (a wait on the person between levels) is not
    in it, and neither is the level's profile run before that try, which is small (the
    orchestrator's decision of 2026-12-17, over the previous close's time). After the person's
    restart (core.level_restart) it names both sets: the tries of this set, and those before the last
    restart with the number of restarts; the wall hours run from the level's first try."""
    try:
        this_set, before, restarts = _try_sets(root, level)
    except Refused as exc:
        return f"cost: UNKNOWN -- the tries cannot be read ({exc})"

    def counts(ts: list) -> str:
        kept = sum(1 for t in ts if t["kept"])
        return f"{kept} kept, {len(ts) - kept} dropped"

    def minutes(ts: list) -> str:
        return f"{sum(t['wall_s'] for t in ts) / 60:.1f} try minutes"

    now = [t for _, t in this_set]
    old = [t for _, t in before]
    tries = old + now
    if restarts:
        head = (f"cost: {len(now)} tries in this set ({counts(now)}), {minutes(now)}; {len(old)} tries before "
                f"the last restart ({restarts} restart{'s' if restarts != 1 else ''}; {counts(old)}, {minutes(old)})")
    else:
        head = f"cost: {len(tries)} tries ({counts(tries)}), {minutes(tries)}"
    if not tries:
        return head + ", 0 wall hours (no try)"
    starts = [_when(t.get("at")) for t in tries]
    end = _when(closed_at)
    if end is None or any(s is None for s in starts):
        return head + ", wall hours UNKNOWN (a try records no entry time)"
    first = min(starts)
    return (head + f", {max(0.0, (end - first).total_seconds()) / 3600:.2f} wall hours since the first try "
            f"{first.isoformat().replace('+00:00', 'Z')}")


# -- show ----------------------------------------------------------------------------------------

def show(root: Path) -> dict:
    """The closed levels, their tags, gain against the previous level, forecast against result, and
    the open levels' budget (scope optimization.budget against the tries spent)."""
    root = Path(root)
    out: dict = {"levels": [], "open": [], "budget": {}, "problems": []}
    try:
        L.closed(root)
    except L.LevelError as exc:
        out["problems"].append(str(exc))
    for level in L.LEVELS:
        path = L.milestone_path(root, level)
        if not path.exists():
            out["open"].append(level)
            continue
        try:
            doc = L.load(path, "milestone.v1")
        except L.LevelError as exc:
            out["problems"].append(str(exc))
            continue
        fvr = doc["forecast_vs_result"]
        cmp_ = (doc["time"] or {}).get("compare")
        tag_at = _tag_commit(root, level)
        if tag_at is None:
            out["problems"].append(f"{level}: the tag {doc['tag']} is missing")
        out["levels"].append({
            "level": level, "status": doc["status"], "tag": doc["tag"], "tag_commit": tag_at,
            "commit": doc["commit"], "target": doc["target"], "card_role": doc["card_role"],
            "closed_at": doc["closed_at"], "against": cmp_["against"] if cmp_ else None,
            "gain": fvr["measured_speedup"] if fvr else None,
            "forecast": None if fvr is None else {"upper_bound": fvr["upper_bound"], "point_guess": fvr["point_guess"]},
            "kept": len(doc["changes"]["kept"]), "bisected_out": len(doc["changes"]["bisected_out"]),
            "reason": doc["reason"],
        })
    try:
        budget = _level_scope(root).get("budget") or {}
    except Refused as exc:
        out["problems"].append(str(exc))
        budget = {}
    for level in out["open"]:
        if level == "L1" or not isinstance(budget.get(level), dict):
            continue
        try:
            tries, before, restarts = _try_sets(root, level)   # the budget counts this set (core.level_restart)
        except Refused as exc:
            out["problems"].append(str(exc))
            tries, before, restarts = [], [], 0
        out["budget"][level] = {**budget[level], "tries": len(tries),
                                "hours_spent": round(sum(t["wall_s"] for _, t in tries) / 3600, 3),
                                "tries_before_restart": len(before), "restarts": restarts}
    return out


def show_text(data: dict) -> str:
    lines = []
    for e in data["levels"]:
        if e["status"] == "not_attempted":
            f = e["forecast"]
            lines.append(f"{e['level']}  not attempted  tag {e['tag']}  forecast: point x{f['point_guess']:g}, "
                         f"bound x{f['upper_bound']:g}  ({e['reason']})")
            continue
        gain = (f"x{e['gain']:.3f} against {e['against']}" if e["gain"] is not None
                else ("the port, no gain measured" if e["level"] == "L1" else "gain not measured"))
        fc = (f"  forecast: point x{e['forecast']['point_guess']:g}, bound x{e['forecast']['upper_bound']:g}"
              if e["forecast"] else "")
        lines.append(f"{e['level']}  closed  tag {e['tag']} on {(e['tag_commit'] or 'MISSING')[:12]}  {gain}{fc}  "
                     f"{e['card_role']} card {e['target']}, {e['kept']} kept, {e['bisected_out']} bisected out")
    for level in data["open"]:
        b = data["budget"].get(level)
        lines.append(f"{level}  open" + (f"  budget {json.dumps({k: v for k, v in b.items() if k not in ('tries', 'hours_spent')}, sort_keys=True)}"
                                         f", spent {b['tries']} tries, {b['hours_spent']} h" if b else ""))
    lines += [f"PROBLEM: {p}" for p in data["problems"]]
    return "\n".join(lines)


# -- CLI -------------------------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="core.milestone", description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("close", help="close a level: record, tag, push, summary")
    c.add_argument("--root", type=Path, required=True)
    c.add_argument("--level", required=True, choices=L.LEVELS)
    c.add_argument("--target", required=True)
    c.add_argument("--targets-dir", type=Path, default=None)
    c.add_argument("--not-attempted", action="store_true", help="a no-go level under attempt: by_forecast")
    c.add_argument("--gpu-approved", action="store_true", help="the person's own approval of this close's card runs")
    s = sub.add_parser("show", help="the closed levels, their tags, gains and the open budget")
    s.add_argument("--root", type=Path, required=True)
    s.add_argument("--json", action="store_true")
    milestone_try.add_parser(sub)
    from core import level_restart
    level_restart.add_parser(sub)
    args = parser.parse_args(argv)
    if args.cmd == "try":
        return milestone_try.run(args)
    if args.cmd == "restart":
        return level_restart.run(args)
    root = args.root.resolve()
    if args.cmd == "show":
        data = show(root)
        print(json.dumps(data, indent=2, sort_keys=True) if args.json else show_text(data))
        return EXIT_REFUSED if data["problems"] else EXIT_OK
    try:
        path = close(root, level=args.level, target=args.target, no_go=args.not_attempted,
                     gpu_approved=args.gpu_approved, targets_dir=args.targets_dir)
    except MilestoneError as exc:
        print(f"core.milestone close: {exc}", file=sys.stderr)
        return exc.code
    print(path)
    return EXIT_OK


if __name__ == "__main__":
    sys.exit(main())
