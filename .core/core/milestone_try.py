"""core.milestone try: one candidate change at port level L2 or L3, judged and timed against the
current series (task P8 of docs/superpowers/plans/2026-12-11-port-levels-l2-l3.md).

    python3.10 -I <core>/bin/aec core.milestone try [--root ROOT] --level L2|L3 --target T
        (--patch P | --runtime R) --reason TEXT [--component C] [--targets-dir D] [--gpu-approved]

In order; nothing under work/ is written before step 2, nothing under evidence/ or patches/
before step 6:

  1. Entry. The phase is the level's (core.phase: tune for L2, rewrite for L3). The level's
     forecast is registered (core.forecast.registered: committed in HEAD and re-derived). Under
     optimization.attempt by_forecast it must say go unless it was made under an earlier forecast
     rule (core.levels.skips, the rule core.phase uses: such a no-go skips no level); under always,
     or for that earlier rule's no-go, the forecast is named by its sha256 in the try and the try
     goes on. The budget is optimization.budget.<level>: the level's
     tries' summed wall_s against its hours, their count against its attempts; spent is exit 3. The
     playbooks' two other stops (tune.md and rewrite.md, "When to stop") are exit 3 too, before any
     tree: NO_SIGNAL_DROPS dropped tries in a row with no new profile signal (signal_of, stop_rules)
     unless a profile newer than the last try's adds one, and the kept gains together (the product of
     median_a / median_b) at or above the forecast's upper_bound, for a forecast of the current rule
     only (an earlier rule's narrow no-go bound would end the level at its first kept try). At
     L2 a patch passes core.level_patch.l2_refusals: the launch configuration, the build's flags
     and libraries, nothing else (the owner's decision of 2026-12-15); at L3 the judge decides.
  2. Trees. A, the project's series, in work/tries/<L>/<n>/a; B in .../b, the series with the
     candidate as its last patch (in --component's series; required when the project has more than
     one), or with the candidate runtime.yaml (core.loop.trees.prepare, series=).
  3. The card. gpu_series.level_entry (task P4: the own-card rule or the series cover). A core
     without it runs a try only under --gpu-approved, the person's approval of this try; with it,
     --gpu-approved changes nothing: the entry decides, and a series the person approves covers
     the try where the entry asks for one. The whole try is one pass. This comes before the
     accuracy: the reference gate runs on the card.
  4. Accuracy. The build gate (when the project has one) and the reference gate on B
     (core.loop.adapter_gate.judge_cell), into work/tries/<L>/<n>/judge/: the project's own cells
     in evidence/ are never written. A port failure drops the try (why accuracy, with the worst
     deviations the judge measured).
  5. Time. Both sides built first through the same jailed build gate (when the project has one),
     each into work/tries/<L>/<n>/ab/<side>/build/prefix; a side that does not build blocks the try.
     Each prefix is hashed once its build passed, and every run's witness compares both, as it does
     the trees: a prefix changed voids the run (prefix_modified). A's changed by B's build is the
     try's own: recorded at A's warm-up, spent, never the warm-up block below.
     Then core.bench.run_ab, A against B on the card, repeats = max(AB_MIN_REPEATS, bench.repeats)
     a side, each run's --out ab/<side>/reference/<k>.json (the judge's own layout, so an adapter
     that finds its programs at <out>/../../build/prefix finds them on both sides), each run judged
     by the frozen reference; then core.bench.keep_decision. A series that stopped (a red or a void
     run, or too few timed runs) names the run it stopped at; one stopped at A's warm-up, the first
     run, is blocked instead (exit 1, nothing recorded): A is the kept series, so the harness failed.
     On the person's own card (the entry's OwnCardNote) the card is read again once the card
     runs of steps 4 and 5 have ended (gpu_series.own_card_exit), whatever they gave: a foreign
     holder then, or a card that cannot be read, voids the try (exit 1, nothing recorded).
  6. Record. evidence/tries/<L>/<n>.json (contracts/try.v1.json), checked by core.levels.load
     before it is written. It names the newest evidence/profiles/<level>-<n>.json committed in
     HEAD at the entry (`profile`, null when there is none) with the sha256 of its committed bytes
     (`profile_sha256`), and the UTC time of the entry (`at`).
  7. Kept. The patch is written as patches/<component>/NNNN-<slug>.patch after a header of Reason:,
     Level:, Gain: and Threshold: lines and one blank line (the form core.milestone close binds to
     the try's candidate_sha256), or patches/runtime.yaml is replaced by the candidate. Nothing is
     committed: the agent commits the record and the patch together.

Exit 0: the try ran and is recorded, kept or not: an A/B that stopped at a red or a void run too
(why red-repeat or void-repeat), since it spent card time. 1: blocked, nothing recorded (a harness
or environment failure before the A/B, the card refused or unnamed, a foreign holder on the own card
after its runs, a record this core would not read back). 2: refused before any run. 3: the
level stops: its budget is spent, three dropped tries brought no new profile signal, or the kept
gains reached the forecast's bound; nothing recorded, the reason printed. Close the level."""
from __future__ import annotations

import contextlib
import datetime as _dt
import hashlib
import json
import math
import os
import re
import shutil
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import jsonschema

from core import levels as L

EXIT_OK, EXIT_BLOCKED, EXIT_REFUSED, EXIT_BUDGET = 0, 1, 2, 3
CANDIDATE_MAX_BYTES = 16 * 1024 * 1024
HEADER = re.compile(r"^(Reason|Level|Gain|Threshold):")   # core.milestone close strips these lines
_UNPRINTABLE = re.compile(r"[\x00-\x1f\x7f\u0085  ]")
_NUMBERED = re.compile(r"^(\d{4})-")
WORST_KEPT = 3   # the worst deviations a try records
NO_SIGNAL_DROPS = 3   # the playbooks' stop: this many dropped tries in a row with no new profile signal
PROFILE_NAME = re.compile(r"^(L[123])-([1-9][0-9]*)\.json$")   # as core.profile.PROFILE_NAME
NON_OWN_PARTS = ("library", "copies", "init_compile", "cpu_other")   # profile.v1 breakdown, own_kernels aside


class TryStop(Exception):
    """The try ends here, with this exit code and nothing recorded."""

    def __init__(self, code: int, message: str):
        super().__init__(message)
        self.code = code


def _refused(message: str) -> TryStop:
    return TryStop(EXIT_REFUSED, message)


def _blocked(message: str) -> TryStop:
    return TryStop(EXIT_BLOCKED, message)


# -- the steps, injectable (tests use fakes: no card, no adapter) --------------------------------

def _project(root: Path, targets_dir: Path | None):
    from core.project import load_project
    return load_project(root, targets_dir=targets_dir)


def _targets_dir(root: Path, given: Path | None, target: str, refused: Callable[[str], Exception]) -> Path:
    """The profile directory the freeze records for `target` (core.project.targets_dir_of),
    resolved; else refused(why) is raised."""
    from core.project import ProjectError, targets_dir_of
    try:
        return targets_dir_of(root, given, target=target).resolve()
    except ProjectError as exc:
        raise refused(str(exc)) from None


def _phase(root: Path) -> str:
    from core import phase
    return phase.detect(root).phase


def _forecast(root: Path, level: str) -> tuple[dict, str]:
    """The registered forecast and the sha256 of its committed bytes. Raises core.levels.LevelError."""
    from core import gitenv
    doc = L.registered_forecast(root, level)
    data = gitenv.read_blob(root, "HEAD", L.forecast_path(root, level).relative_to(root).as_posix())
    if data is None:
        raise L.LevelError(f"the {level} forecast left HEAD while it was read")
    return doc, hashlib.sha256(data).hexdigest()


def _answers(root: Path) -> dict:
    """The scope's level answers, read only through a verified freeze (core.scope.load_frozen)."""
    from core import scope
    return scope.level_answers(scope.load_frozen(root))


def _entry() -> Callable | None:
    """gpu_series.level_entry (task P4), or None while this core does not have it."""
    from core.loop import gpu_series
    entry = getattr(gpu_series, "level_entry", None)
    return entry if callable(entry) else None


def _identity(target: str, targets_dir: Path | None) -> str | None:
    from core.loop import gpu_series
    return gpu_series.identity(target, targets_dir)


def _exit(target: str, *, uuid: str, targets_dir: Path | None) -> str | None:
    """gpu_series.own_card_exit: None when the own card is still clean after the try's runs, else why void."""
    from core.loop import gpu_series
    return gpu_series.own_card_exit(target, uuid=uuid, targets_dir=targets_dir)


def _role(target: str, targets_dir: Path | None) -> str:
    from core.project import DEFAULT_TARGETS_DIR, target_roles
    roles, _ = target_roles([target], targets_dir or DEFAULT_TARGETS_DIR)
    return roles.get(target, "development")   # fail closed: development


def _judge(gate: str, target: str, root: Path, **kwargs) -> dict:
    from core.loop.adapter_gate import judge_cell
    return judge_cell(gate, target, root, **kwargs)


def _prepare(project, root: Path, **kwargs):
    from core.loop import trees
    return trees.prepare(project, root, **kwargs)


def _run_ab(**kwargs) -> dict:
    from core import bench
    return bench.run_ab(**kwargs)


@dataclass
class Steps:
    project: Callable = _project
    phase: Callable = _phase
    forecast: Callable = _forecast
    answers: Callable = _answers
    entry: Callable = _entry
    identity: Callable = _identity
    exit: Callable = _exit
    role: Callable = _role
    judge: Callable = _judge
    prepare: Callable = _prepare
    run_ab: Callable = _run_ab
    providers: dict | None = None   # core.bench's target-layer providers; None: core.providers
    clock: Callable[[], float] = time.monotonic
    now: Callable[[], str] | None = None   # the entry's UTC time, ISO 8601 with Z; None: the system clock


# -- the try --------------------------------------------------------------------------------------

def try_change(root: Path, *, level: str, target: str, patch: Path | None = None, runtime: Path | None = None,
               reason: str, component: str | None = None, gpu_approved: bool = False,
               targets_dir: Path | None = None, timeout: float = 3600.0, steps: Steps | None = None) -> dict:
    """One try (module doc). Returns {exit, record, kept, why, written}; raises TryStop when the try
    ends unrecorded."""
    steps = steps or Steps()
    root = Path(root).resolve()
    targets_dir = _targets_dir(root, targets_dir, target, _refused)
    if level not in L.PHASE_OF:
        raise _refused(f"a try is at L2 or L3, not {level!r}")
    if (patch is None) == (runtime is None):
        raise _refused("give exactly one of --patch or --runtime")
    reason = _one_line(reason)
    kind = "patch" if patch is not None else "runtime"
    data = _candidate(Path(patch if patch is not None else runtime), kind)
    started = steps.clock()
    at = (steps.now or _now)()

    # 1. Entry: the phase, the forecast, the budget, the L2 allow-list.
    ph = steps.phase(root)
    want = L.PHASE_OF[level]
    if ph != want:
        raise _refused(f"the phase is {ph}, not {want}: a try at {level} runs only in {want} (core.phase)")
    from core.scope import ScopeError
    try:
        answers = steps.answers(root)
    except ScopeError as exc:   # an unverified freeze is refused, never warned about (review 46, F1 on r431)
        raise _refused(str(exc)) from None
    attempt = answers.get("attempt")
    if attempt not in ("always", "by_forecast"):
        raise _refused(f"scope.yaml optimization.attempt is {attempt!r}: answer always or by_forecast first")
    try:
        forecast, forecast_sha = steps.forecast(root, level)
    except L.LevelError as exc:
        raise _refused(f"no registered {level} forecast: {exc}") from None
    if L.skips(forecast, attempt):   # core.phase offers the not-attempted close by the same rule
        raise _refused(f"the {level} forecast says {forecast.get('decision')!r} and optimization.attempt is "
                       f"by_forecast: no try; close the level with core.milestone close --not-attempted")
    hours, attempts = _budget(answers, level)
    from core.level_restart import RestartError
    try:
        done, this_set, before, restarts = try_sets(root, level)
    except RestartError as exc:   # restarts recorded, but no verified freeze gives their policy
        raise _refused(str(exc)) from None
    spent = sum(doc["wall_s"] for _, doc in this_set)
    since = (f" since the person's last restart ({len(before)} tries before it, {restarts} restarts)"
             if restarts else "")
    if len(this_set) >= attempts:
        raise TryStop(EXIT_BUDGET, f"the {level} budget is spent: {len(this_set)} tries of {attempts} attempts{since}")
    if spent >= hours * 3600:
        raise TryStop(EXIT_BUDGET, f"the {level} budget is spent: {spent:.0f} s of {hours:g} h{since}")
    newest, newest_sha = _newest_profile(root, level)
    stop = stop_rules(root, level, done, forecast, newest, newest_sha, this_set=this_set)
    if stop is not None:
        raise TryStop(EXIT_BUDGET, stop)
    project = steps.project(root, targets_dir)
    if level == "L2" and kind == "patch":
        from core.level_patch import build_files_used, l2_refusals
        # A makefile the declared build runs make -f on (Makefile.hip) is a build file, not a source.
        why = l2_refusals(data.decode("utf-8"), build_files_used(project, root))
        if why:
            raise _refused(f"not an L2 change (any source change outside the launch configuration is L3): "
                           + "; ".join(why[:8]))
    if target not in project.targets:
        raise _refused(f"target {target!r} is not one of the project's targets")
    comp = _component(project, component) if kind == "patch" else None
    n = max((k for k, _ in done), default=0) + 1
    base = root / "work" / "tries" / level / str(n)
    from core.loop.adapter_gate import _link_below
    linked = _link_below(root / "work", base)
    if linked is not None:
        raise _blocked(f"{linked} is a link: a try writes nothing through one")
    _kept_path(root, kind, comp)   # where a kept output would go: no link there, before any card time
    if base.exists():
        # What an unrecorded try with this number left. (Residual, as in core.tree.materialise: no
        # dir_fd here, so a link swapped in between the check above and this removal is not
        # excluded; it needs a concurrent writer in work/.)
        shutil.rmtree(base)

    # 2. Trees.
    from core import runtime as rt
    from core.loop import trees
    try:
        a_snap = rt.snapshot(root)
        a_snap.doc()
    except rt.RuntimeFileError as exc:
        raise _refused(f"patches/runtime.yaml: {exc}") from None
    try:
        a_trees = steps.prepare(project, root, dest=base / "a")
    except trees.TreeError as exc:
        raise _blocked(f"the series (A) does not materialise: {exc}") from None
    with tempfile.TemporaryDirectory(prefix="aec-try-series-") as series_dir:
        name = None
        if kind == "patch":
            name = _series_with(root / comp.patches, Path(series_dir), data, reason)
            b_snap, over = a_snap, {comp.name: Path(series_dir)}
        else:
            b_snap, over = rt.Snapshot(data), {}
            try:
                b_snap.doc()
            except rt.RuntimeFileError as exc:
                raise _refused(f"the candidate runtime.yaml: {exc}") from None
        try:
            b_trees = steps.prepare(project, root, dest=base / "b", series=over)
        except trees.TreeError as exc:
            raise _refused(f"the candidate does not apply over the series: {exc}") from None

    # 3. The card: one entry for the whole try.
    uuid = steps.identity(target, targets_dir)
    if not uuid:
        raise _blocked(f"the card of target {target} cannot be named (gpu_series.identity)")
    entry = steps.entry()
    own_card = None   # the entry's OwnCardNote: the card is read again once its runs have ended
    if entry is None:
        if not gpu_approved:
            raise _refused("gpu_series.level_entry (task P4) is not in this core: a try runs on the card only "
                           "under --gpu-approved, the person's approval of this try")
    else:
        ok, problems = entry(root, target=target, device_uuid=uuid, targets_dir=targets_dir)
        if not ok:
            raise _blocked("the card's entry refused: " + "; ".join(problems[:5]))
        from core.loop.gpu_series import OwnCardNote
        own_card = next((p for p in problems or [] if isinstance(p, OwnCardNote)), None)
    role = steps.role(target, targets_dir)

    record = {"schema_version": "try.v1", "level": level, "n": n, "kind": kind,
              "candidate_sha256": hashlib.sha256(data).hexdigest(), "forecast_sha256": forecast_sha,
              "reason": reason, "target": target, "device_uuid": uuid, "card_role": role,
              "profile": newest, "profile_sha256": newest_sha, "at": at}

    # 4. Accuracy, on B.
    accuracy, drop = _accuracy(steps, project, target, root, b_trees, b_snap, base, targets_dir, timeout)
    record["accuracy"] = accuracy
    if drop is not None:
        record.update(ab=None, kept=False, why="accuracy", detail=drop)
    else:
        # 5. Time, A against B.
        from core.bench import AB_MIN_REPEATS, DEFAULT_REPEATS, BenchError
        declared = (project.bench or {}).get("repeats", DEFAULT_REPEATS)
        if isinstance(declared, bool) or not isinstance(declared, int):
            raise _refused(f"project.yaml bench.repeats {declared!r} is not a whole number")
        repeats = max(AB_MIN_REPEATS, declared)
        try:
            timed = _time(steps, project, target, root, targets_dir, a_trees, b_trees, a_snap, b_snap,
                          base / "ab", repeats, timeout)
        except BenchError as exc:
            raise _blocked(f"the A/B could not run: {exc}") from None
        record.update(_decided(timed))
    # The card runs have ended, by either way above (an accuracy red or a timed series, whatever it
    # gave); every other way out raised and records nothing. On the own card, read it again now
    # (level_entry): a foreign holder voids what the runs measured, accuracy included.
    if own_card is not None:
        void = steps.exit(target, uuid=own_card.uuid, targets_dir=targets_dir)
        if void is not None:
            raise _blocked(f"the try is void, nothing recorded and no attempt spent: {void}. Try again "
                           f"when no foreign process holds the card")
    record["wall_s"] = round(max(0.0, steps.clock() - started), 3)

    # 6. Record.
    path = L.tries_dir(root, level) / f"{n}.json"
    _write_record(path, record)
    written = None
    # 7. Kept.
    if record["kept"]:
        written = _keep(root, kind, comp, name, data, record)
    return {"exit": EXIT_OK, "record": path, "kept": record["kept"], "why": record["why"],
            "written": written}


def _one_line(reason) -> str:
    if not isinstance(reason, str) or not reason.strip():
        raise _refused("--reason is required: one line, the agent's reason for the change")
    if _UNPRINTABLE.search(reason):
        raise _refused("--reason must be one printable line")
    return reason.strip()


def _candidate(path: Path, kind: str) -> bytes:
    """The candidate's bytes: a regular file, read once."""
    try:
        if path.is_symlink() or not path.is_file():
            raise _refused(f"the candidate {path.name} is not a regular file")
        data = path.read_bytes()
    except OSError as exc:
        raise _refused(f"the candidate {path.name} cannot be read ({type(exc).__name__})") from None
    if not data or len(data) > CANDIDATE_MAX_BYTES:
        raise _refused(f"the candidate {path.name} is empty or over {CANDIDATE_MAX_BYTES} bytes")
    if kind == "patch":
        try:
            first = data.decode("utf-8").split("\n", 1)[0]
        except UnicodeDecodeError:
            raise _refused(f"the candidate patch {path.name} is not UTF-8 text") from None
        if not first.strip() or HEADER.match(first):
            # The kept patch is the header, a blank line, then these bytes: close strips the header
            # and the blank lines after it, so a candidate opening with either would not hash back.
            raise _refused(f"the candidate patch {path.name} begins with a blank line or a Reason:, Level:, "
                           f"Gain: or Threshold: line: begin it with its first diff line or its own text")
    return data


def _now() -> str:
    return _dt.datetime.now(_dt.timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


# -- the playbooks' stops (tune.md, rewrite.md "When to stop"), besides the budget ----------------

def _profile_n(name) -> int:
    """The <n> of a profile a try names (evidence/profiles/<level>-<n>.json); 0 for none or a bad name."""
    m = PROFILE_NAME.match(Path(name).name) if isinstance(name, str) else None
    return int(m.group(2)) if m else 0


def _newest_profile(root: Path, level: str) -> tuple[str | None, str | None]:
    """(evidence/profiles/<level>-<n>.json with the highest n committed in HEAD, the sha256 of its
    committed bytes); (None, None) when there is none or HEAD cannot be read. Only a committed
    profile counts: core.profile.write numbers one past the highest and never writes over one, so n
    orders them, and a profile the agent wrote and did not commit unlocks nothing."""
    from core import gitenv
    try:
        blobs = gitenv.tree_blobs(root, "HEAD", "evidence/profiles")
    except (gitenv.GitError, OSError):
        return None, None
    taken = [(int(m.group(2)), p) for p in blobs
             if Path(p).parent.as_posix() == "evidence/profiles"
             and (m := PROFILE_NAME.match(Path(p).name)) and m.group(1) == level]
    if not taken:
        return None, None
    rel = max(taken)[1]
    data = _committed(root, rel)
    return (rel, hashlib.sha256(data).hexdigest()) if data is not None else (None, None)


def _committed(root: Path, rel: str) -> bytes | None:
    """HEAD's bytes of `rel`, None when absent or unreadable."""
    from core import gitenv
    try:
        return gitenv.read_blob(root, "HEAD", rel)
    except (gitenv.GitError, gitenv.ObjectError, OSError):
        return None


def signal_of(root: Path, name, sha256) -> frozenset[str] | None:
    """The signal of a profile: each hot own kernel (core.forecast's hot share) and each part of the
    breakdown outside the own kernels at or above that share of the wall time. Counters are not in
    it: what the profiler could count is a mode of profiling, not of the program. Read from HEAD,
    and only when its committed bytes are the ones `sha256` names (the try recorded them at its
    entry). None when the try names no profile or no sha256, or the profile is not in HEAD with those
    bytes, or does not read as profile.v1: it then brings nothing new."""
    from core.forecast import HOT_SHARE
    if not isinstance(name, str) or PROFILE_NAME.match(Path(name).name) is None or not isinstance(sha256, str):
        return None
    data = _committed(root, name)
    if data is None or hashlib.sha256(data).hexdigest() != sha256:
        return None
    try:
        doc = json.loads(data.decode("utf-8"))
        jsonschema.validate(doc, L.schema("profile.v1"), cls=jsonschema.Draft7Validator)
        wall = float(doc["wall_s"])
        out = {f"kernel:{k['name']}" for k in doc["kernels"] if k["own"] and k["share"] >= HOT_SHARE}
        if wall > 0:
            out |= {f"part:{part}" for part in NON_OWN_PARTS
                    if float(doc["breakdown"].get(part) or 0.0) / wall >= HOT_SHARE}
    except (jsonschema.ValidationError, UnicodeDecodeError, KeyError, TypeError, ValueError, AttributeError):
        return None
    return frozenset(out)


def no_signal_drops(root: Path, done: list[tuple[int, dict]]) -> tuple[int, set, int]:
    """(the dropped tries in a row with no new profile signal, the signal seen since the last kept
    try, the n of the profile the last try named). In the order of n: the first try and every kept
    one set what is seen to its profile's signal (a kept one sets the count to 0, the first counts as
    any drop); a dropped try that names a profile newer than the try before it whose signal adds to
    what was seen sets the count to 0; any other dropped try adds one, a missing or unreadable
    profile too."""
    count, seen, last = 0, set(), None
    for k, (_, doc) in enumerate(sorted(done, key=lambda t: t[0])):
        sig = signal_of(root, doc.get("profile"), doc.get("profile_sha256"))
        n = _profile_n(doc.get("profile"))
        if doc["kept"]:
            count, seen = 0, set(sig or ())
        elif k > 0 and sig is not None and n > last and sig - seen:
            count = 0
            seen |= sig
        else:
            count += 1
            seen |= sig or set()
        last = n
    return count, seen, last if last is not None else 0


def kept_speedup(done: list[tuple[int, dict]]) -> float:
    """The kept tries' gains together: the product of median_a / median_b (a try's speed-up)."""
    out = 1.0
    for _, doc in done:
        ab = doc.get("ab") or {}
        if doc["kept"] and ab.get("median_a") and ab.get("median_b"):
            out *= ab["median_a"] / ab["median_b"]
    return out


def stop_rules(root: Path, level: str, done: list[tuple[int, dict]], forecast: dict,
               newest: str | None, newest_sha: str | None = None,
               this_set: list[tuple[int, dict]] | None = None) -> str | None:
    """Why the level stops before this try (exit 3), or None. The playbooks' two stops besides the
    budget: the forecast's bound reached by the kept gains together, and NO_SIGNAL_DROPS dropped tries
    in a row with no new profile signal, unless the newest profile is newer than the one the last try
    named and adds a signal (the playbook's "profile again once"). The bound stops only a forecast of
    the current rule (core.levels.earlier_rule None): an earlier rule's no-go bound is narrow, below
    the go threshold, and would end the level at its first kept try (review 42, r396); the budget and
    the signal stop still end such a level. `done` is every try of the level: a kept gain is in the
    series whatever set it was tried in. The signal stop counts `this_set` (the tries since the person's
    last restart, try_sets), `done` when it is None."""
    bound = forecast.get("upper_bound") if isinstance(forecast, dict) else None
    got = kept_speedup(done)
    current = isinstance(forecast, dict) and L.earlier_rule(forecast) is None
    if current and isinstance(bound, (int, float)) and not isinstance(bound, bool) and math.isfinite(bound) \
            and got >= bound:
        rule = forecast.get("rule_version")
        return (f"the {level} forecast's bound is reached: the kept tries together give x{got:.3f}, the "
                f"registered upper bound (forecast rule {rule}, the current one) is x{bound:g}; close the level")
    count, seen, last = no_signal_drops(root, done if this_set is None else this_set)
    if count >= NO_SIGNAL_DROPS:
        fresh = signal_of(root, newest, newest_sha) if _profile_n(newest) > last else None
        if not fresh or not (fresh - seen):
            return (f"no new profile signal after {count} dropped {level} tries in a row (the newest profile, "
                    f"{newest or 'none'}, adds nothing to what the tries since the last kept one were "
                    f"profiled on); profile again once and try, or close the level")
    return None


def _budget(answers: dict, level: str) -> tuple[float, int]:
    entry = (answers.get("budget") or {}).get(level) if isinstance(answers.get("budget"), dict) else None
    hours = entry.get("hours") if isinstance(entry, dict) else None
    attempts = entry.get("attempts") if isinstance(entry, dict) else None
    if (isinstance(hours, bool) or not isinstance(hours, (int, float)) or not math.isfinite(hours) or hours <= 0
            or isinstance(attempts, bool) or not isinstance(attempts, int) or attempts < 1):
        raise _refused(f"scope.yaml optimization.budget.{level} must give hours > 0 and attempts >= 1")
    return float(hours), attempts


def _tries(root: Path, level: str) -> list[tuple[int, dict]]:
    """The level's recorded tries, (n, doc): the working tree's, and the committed ones over them.
    A try record is written once; a committed one is the record, so deleting or rewriting it in the
    working tree, or deleting it by a commit, changes neither the budget nor stop rule 2 (review 42
    F2, r414). Any entry that is not a readable <n>.json is refused, in the working tree and in
    HEAD."""
    return _tries_and_adds(root, level)[0]


def _tries_and_adds(root: Path, level: str) -> tuple[list[tuple[int, dict]], dict[int, str]]:
    """_tries, and each committed record's oldest add commit {n: commit} (committed_records)."""
    out = dict(_working_tries(root, level))
    adds = {}
    for n, (doc, add) in committed_records(root, level).items():
        out[n] = doc
        adds[n] = add
    return sorted(out.items()), adds


def try_sets(root: Path, level: str) -> tuple[list, list, list, int]:
    """(every try, this set's tries, the tries before the person's last restart, the number of counted
    restarts), each list (n, doc) in the order of n. A set starts anew at the person's level_restart
    (core.level_restart): a try whose record's oldest add is the restart's commit or in its history,
    by git ancestry, is before it; one added later, or not committed yet, is this set's. The budget and
    stop rule 2 count this set; numbering, the forecast's bound and the close count every try."""
    from core import level_restart
    done, adds = _tries_and_adds(root, level)
    this_set, before, restarts = level_restart.split(root, level, done, adds)
    return done, this_set, before, restarts


_HEX_ID = re.compile(r"[0-9a-f]{40}|[0-9a-f]{64}")


def _unborn(root: Path) -> bool:
    """True only for a repository with no commit at all: HEAD names a branch yet to be born and no
    ref exists. An orphan branch beside others, a ref to a missing object or a HEAD git cannot read
    is not unborn (a refusal, never an empty count)."""
    from core import gitenv
    sym = gitenv.run(root, "symbolic-ref", "-q", "HEAD")
    if sym.returncode != 0:
        return False
    refs = gitenv.run(root, "for-each-ref", "--count=1")
    return refs.returncode == 0 and not refs.stdout.strip()


def committed_tries(root: Path, level: str) -> dict[int, dict]:
    """committed_records' docs, {n: doc}."""
    return {n: doc for n, (doc, _) in committed_records(root, level).items()}


def committed_records(root: Path, level: str) -> dict[int, tuple[dict, str]]:
    """{n: (doc, the commit that first added the record)}: every try record of the level that HEAD's history ever committed, {n: doc}: HEAD's own, and
    one a later commit deleted. A record is written once: each <n>.json is read at its oldest add,
    and any commit that gave the path other bytes (an edit in place, a delete and re-add, a merge)
    is refused by path (r418), so a dropped try rewritten as kept never resets stop rule 2. The
    core's own writer gives every try a new n and never rewrites one. Reflog-free: a commit dropped by reset,
    amend or rebase is no longer in HEAD's history, and its record is not seen (the known limit,
    r414). {} only in a repository with no commit; any other git error is a refusal, never an empty
    count. In HEAD a name that is not <n>.json is refused; in the history before HEAD only <n>.json
    names directly in the level's directory are try records."""
    from core import gitenv
    rel = L.tries_dir(root, level).relative_to(root).as_posix()
    try:
        head = gitenv.run(root, "rev-parse", "-q", "--verify", "HEAD^{commit}")
        if head.returncode != 0:
            if _unborn(root):
                return {}
            raise _refused(f"HEAD cannot be read ({head.stderr.strip()[:160] or 'not a commit'}): the "
                           f"committed tries are not counted, so no try runs")
        head_id = head.stdout.strip()
        sub = gitenv.substitution_problems(root)   # shallow, grafts, replace refs, alternates: another history
        if sub:
            raise _refused(f"the history of {rel} cannot be trusted: " + "; ".join(sub[:3]))
        blobs = gitenv.tree_blobs(root, head_id, rel)
        commits = gitenv.run(root, "rev-list", "--full-history", head_id, "--", rel)
        if commits.returncode != 0:
            raise gitenv.GitError(f"git rev-list failed: {commits.stderr.strip()[:160]}")
        added = gitenv.run(root, "diff-tree", "--stdin", "-m", "-r", "--root", "--no-renames",
                           "--diff-filter=AMT", "-z", "--", rel, input=commits.stdout)
        if added.returncode != 0:
            raise gitenv.GitError(f"git diff-tree failed: {added.stderr.strip()[:160]}")
    except (gitenv.GitError, OSError) as exc:
        raise _refused(f"HEAD's history of {rel} cannot be listed: {exc}") from None
    # diff-tree --raw -z: a commit id, then per change ":<mode> <mode> <old> <new> <status>" and the
    # path. Per try path: every blob id a commit gave it, and the oldest commit that added it.
    given: dict[str, set[str]] = {}
    oldest: dict[str, str] = {}
    commit, meta = None, None
    for token in added.stdout.split("\0"):
        token = token.strip("\n")
        if not token:
            continue
        if meta is not None:
            path, (new_id, status), meta = token, meta, None
            if (commit is not None and Path(path).parent.as_posix() == rel
                    and re.fullmatch(r"[1-9]\d*\.json", Path(path).name)):
                given.setdefault(path, set()).add(new_id)
                if status == "A":
                    oldest[path] = commit    # rev-list is newest first: the last add seen is the oldest
            continue
        if token.startswith(":"):
            parts = token[1:].split()
            if len(parts) != 5:
                raise _refused(f"HEAD's history of {rel} cannot be listed: diff-tree said {token[:120]!r}")
            meta = (parts[3], parts[4][:1])
            continue
        if _HEX_ID.fullmatch(token):
            commit = token
            continue
        raise _refused(f"HEAD's history of {rel} cannot be listed: diff-tree said {token[:120]!r}")
    for path, ids in sorted(given.items()):   # HEAD's blob is among them: added or modified to it
        if len(ids) > 1:
            raise _refused(f"{path} was rewritten after it was committed ({len(ids)} versions in HEAD's "
                           f"history): a try record is written once, never edited or re-added")
    sources: dict[str, str] = {path: head_id for path in blobs}
    for path, rev in oldest.items():
        if path not in sources:
            sources[path] = rev
    out = {}
    with tempfile.TemporaryDirectory(prefix="aec-try-committed-") as tmp:
        for path, rev in sorted(sources.items()):
            where = "HEAD's" if rev == head_id else f"{rev[:12]}'s (deleted since)"
            name = Path(path).name
            m = re.fullmatch(r"([1-9]\d*)\.json", name)
            if Path(path).parent.as_posix() != rel or m is None:
                raise _refused(f"HEAD's {path} is not a try record (<n>.json)")
            try:
                data = gitenv.read_blob(root, rev, path)
            except (gitenv.GitError, gitenv.ObjectError, OSError) as exc:
                raise _refused(f"{where} {path} cannot be read: {exc}") from None
            if data is None:
                raise _refused(f"{where} {path} cannot be read")
            probe = Path(tmp) / name
            probe.write_bytes(data)
            try:
                doc = L.load(probe, "try.v1")
            except L.LevelError as exc:
                raise _refused(f"a committed try is unreadable: {str(exc).replace(str(probe), rev[:12] + ':' + path)}") from None
            if doc["n"] != int(m.group(1)) or doc["level"] != level:
                raise _refused(f"{where} {path} records try {doc['n']} at {doc['level']}")
            out[doc["n"]] = (doc, oldest.get(path, head_id))
    return out


def _working_tries(root: Path, level: str) -> list[tuple[int, dict]]:
    """The working tree's try records of the level, (n, doc)."""
    tdir = L.tries_dir(root, level)
    if tdir.is_symlink() or (tdir.exists() and not tdir.is_dir()):
        raise _refused(f"{tdir.relative_to(root)} is not a directory")
    out = []
    for p in sorted(tdir.iterdir()) if tdir.is_dir() else []:
        m = re.fullmatch(r"([1-9]\d*)\.json", p.name)
        if m is None or p.is_symlink() or not p.is_file():
            raise _refused(f"{p.relative_to(root)} is not a try record (<n>.json, a regular file)")
        try:
            doc = L.load(p, "try.v1")
        except L.LevelError as exc:
            raise _refused(f"a recorded try is unreadable: {exc}") from None
        if doc["n"] != int(m.group(1)) or doc["level"] != level:
            raise _refused(f"{p.relative_to(root)} records try {doc['n']} at {doc['level']}")
        out.append((doc["n"], doc))
    return out


def _component(project, name: str | None):
    comps = list(project.components)
    if name is None:
        if len(comps) != 1:
            raise _refused("the project has more than one component: name the patch's with --component")
        return comps[0]
    for c in comps:
        if c.name == name:
            return c
    raise _refused(f"no component {name!r} in the project")


def _slug(reason: str) -> str:
    words = re.findall(r"[a-z0-9]+", reason.lower())
    return "-".join(words)[:40].strip("-") or "try"


def _next_name(existing: list[str], reason: str) -> str:
    numbers = [int(m.group(1)) for m in (_NUMBERED.match(e) for e in existing) if m]
    name = f"{max(numbers, default=0) + 1:04d}-{_slug(reason)}.patch"
    if existing and sorted([*existing, name])[-1] != name:
        raise _refused(f"the series' patch names do not let {name} apply last: number them NNNN-<name>.patch")
    return name


def _series_with(patches_dir: Path, out: Path, data: bytes, reason: str) -> str:
    """The component's series copied into `out`, with the candidate as its last patch: its name."""
    existing = []
    if patches_dir.is_dir():
        for p in sorted(patches_dir.glob("*.patch")):
            if p.is_symlink() or not p.is_file():
                raise _refused(f"{p.name} in the series is not a regular file")
            existing.append(p.name)
            shutil.copyfile(p, out / p.name)
    name = _next_name(existing, reason)
    (out / name).write_bytes(data)
    return name


def _accuracy(steps: Steps, project, target, root, b_trees, b_snap, base, targets_dir, timeout):
    """({decision, worst}, None) when B passes the build and reference gates; ({red, worst}, detail)
    when it fails them as a port; TryStop when the gate itself could not judge."""
    worst: list = []
    for gate in [g for g in ("build", "reference") if g in project.adapters]:
        art = steps.judge(gate, target, root, materialised=b_trees, snapshot=b_snap,
                          out_dir=base / "judge" / gate, gpu_approved=True, targets_dir=targets_dir,
                          timeout=timeout)
        payload = art.get("payload") or {}
        if gate == "reference":
            worst = _worst(payload)
        if art.get("status") == "pass":
            continue
        if art.get("class") in ("port", "unclassified"):
            what = str(payload.get("reason") or "; ".join(str(p) for p in payload.get("problems") or [])[:400])
            return {"decision": "red", "worst": worst}, f"the {gate} gate failed on B: {what}"[:600]
        raise _blocked(f"the {gate} gate could not judge B ({art.get('class')}): "
                       f"{str(payload.get('reason', ''))[:300]}")
    return {"decision": "green", "worst": worst}, None


def _worst(payload: dict) -> list[dict]:
    """The reference judge's rows (payload.metrics), worst first by deviation over tolerance."""
    rows = []
    for m in payload.get("metrics") or []:
        ref, measured, tol, kind = m.get("reference"), m.get("measured"), m.get("tolerance"), m.get("kind")
        if kind not in ("abs", "rel") or not all(isinstance(x, (int, float)) and not isinstance(x, bool)
                                                 and math.isfinite(x) for x in (ref, measured, tol)):
            continue
        dev = abs(measured - ref) if kind == "abs" else (abs(measured - ref) / abs(ref) if ref else None)
        if dev is None or not math.isfinite(dev) or tol < 0:
            continue
        rows.append({"metric": str(m.get("name")), "deviation": dev, "tolerance": tol, "kind": kind})
    rows.sort(key=lambda r: r["deviation"] / r["tolerance"] if r["tolerance"] > 0 else math.inf, reverse=True)
    return rows[:WORST_KEPT]


def _time(steps: Steps, project, target, root, targets_dir, a_trees, b_trees, a_snap, b_snap, out_dir,
          repeats, timeout, floor: int | None = None, box: float | None = None) -> dict:
    """bench.run_ab over the reference adapter's `run` on A's and on B's trees, wired as the bench
    gate wires its repeats (core.bench.gate): the target's run_wrapper with a telemetry a run, the
    repeat_provenance witness, the card's foreign holders, the frozen judge on every run."""
    from core import adapters, bench, launch, reference
    from core import runtime as rt
    from core.loop.adapter_gate import target_profile
    from core.project import DEFAULT_TARGETS_DIR

    def argv(built) -> list[str]:
        return [*adapters.substitute_trees(list(project.adapters["reference"]), built.paths(), adapter="reference"),
                "run", "--target", target]

    out_dir = Path(out_dir)
    try:
        wrapper = target_profile(targets_dir or DEFAULT_TARGETS_DIR, target).get("run_wrapper")
    except Exception as exc:  # noqa: BLE001 - the profile unreadable or invalid: nothing runs on the card
        raise _blocked(f"the target profile of {target} cannot be read: {type(exc).__name__}: {exc}"[:600]) from None
    provenance_fn = bench._provider("repeat_provenance", steps.providers)
    wrap = None
    if wrapper:
        from core.loop.gates import substitute_wrapper

        def telemetry(i: int) -> Path:
            return out_dir / f"telemetry-{i}.json"

        def wrap(i: int) -> list[str]:
            telemetry(i).unlink(missing_ok=True)
            return substitute_wrapper(list(wrapper), python=sys.executable, target=target,
                                      telemetry=str(telemetry(i)))

        def witnessed(i: int) -> dict:
            if provenance_fn is None:
                return {"status": "void", "class": "harness",
                        "reasons": ["no repeat_provenance provider: the device's work cannot be witnessed"]}
            return provenance_fn(telemetry(i), target, targets_dir=targets_dir)
    else:
        def witnessed(i: int) -> dict:
            return {"status": "void", "class": "harness",
                    "reasons": [f"target {target} has no run_wrapper: no telemetry, so the device's work "
                                f"cannot be witnessed"]}

    prefixes: dict[str, str] = {}   # side -> the digest of its ab/<side>/build/prefix as its build left it

    def witness(i: int) -> dict:
        touched = a_trees.modified() + b_trees.modified()
        if touched:
            return {"status": "void", "class": "harness",
                    "reasons": ["tree_modified: an adapter changed the materialised sources: " + "; ".join(touched[:5])]}
        changed = _prefixes_changed(out_dir, prefixes)
        if changed:
            return {"status": "void", "class": "harness",
                    "reasons": ["prefix_modified: a run changed what a side's build left: " + "; ".join(changed)]}
        return witnessed(i)

    holders_fn = bench._provider("device_holders", steps.providers)
    holders = (lambda: bench.foreign_holders(holders_fn(target, targets_dir=targets_dir))) if holders_fn \
        else (lambda: ["unknown: the card's holders cannot be observed on this host"])
    # Both sides built as the judge builds (r420): each through the same jailed build gate, into
    # ab/<side>/build/prefix, and each side's runs written as ab/<side>/reference/<k>.json, the judge's
    # own layout (judge/build/prefix beside judge/reference), so an adapter that never builds outside
    # the jail finds its programs from --out on A as on B. B's judge/ build is the accuracy's, not reused.
    started = None if box is None else steps.clock()
    after_b = _build_sides(steps, project, target, root, targets_dir, out_dir,
                           (("A", a_trees, a_snap), ("B", b_trees, b_snap)), timeout, prefixes)
    if started is not None:   # the builds came out of the box the whole A/B was given
        box = max(1.0, box - max(0.0, steps.clock() - started))
    with contextlib.ExitStack() as stack:
        env_a = launch.env(root, stack.enter_context(rt.applied(a_snap, dict(os.environ))))
        env_b = launch.env(root, stack.enter_context(rt.applied(b_snap, dict(os.environ))))
        timed = steps.run_ab(a={"command": argv(a_trees), "cwd": root, "env": env_a,
                                "out_dir": out_dir / "A" / "reference"},
                             b={"command": argv(b_trees), "cwd": root, "env": env_b,
                                "out_dir": out_dir / "B" / "reference"},
                             repeats=repeats, judge=lambda doc: list(reference.judge(root, doc).problems),
                             holders=holders, timeout=timeout, out_dir=out_dir, wrap=wrap, witness=witness,
                             **({} if floor is None else {"floor": floor}),
                             **({} if box is None else {"box": box}))
    if not after_b:   # A's build changed while B built: B's doing, the try's own (recorded, spent)
        _a_warmup_stop(timed)
    return timed


def _prefix_digest(prefix: Path) -> str:
    """sha256 over what a build left under `prefix`, not following links: each entry's path, kind,
    mode, and a file's bytes or a link's target. "absent" when there is none."""
    if not prefix.exists() and not prefix.is_symlink():
        return "absent"
    h = hashlib.sha256()

    def entry(p: Path, rel: str) -> None:
        st = p.lstat()
        h.update(f"{rel}\0{st.st_mode:o}\0".encode("utf-8", "surrogateescape"))
        if p.is_symlink():
            h.update(os.readlink(p).encode("utf-8", "surrogateescape"))
        elif p.is_file():
            with open(p, "rb") as fh:
                for chunk in iter(lambda: fh.read(1 << 20), b""):
                    h.update(chunk)
        h.update(b"\0")

    try:
        entry(prefix, ".")
        if prefix.is_dir() and not prefix.is_symlink():
            for dirpath, dirnames, filenames in os.walk(prefix, followlinks=False):
                dirnames.sort()
                for name in sorted(dirnames + filenames):
                    full = Path(dirpath) / name
                    entry(full, full.relative_to(prefix).as_posix())
    except OSError as exc:   # unreadable: a digest no build gave, so any compare names it
        h.update(f"unreadable: {type(exc).__name__}: {exc}".encode("utf-8", "surrogateescape"))
    return h.hexdigest()


def _side_prefix(out_dir: Path, side: str) -> Path:
    return Path(out_dir) / side / "build" / "prefix"


def _prefixes_changed(out_dir: Path, prefixes: dict[str, str]) -> list[str]:
    """The sides whose build prefix is no longer what their build left (prefixes, _build_sides), named."""
    return [f"ab/{side}/build/prefix" for side, digest in sorted(prefixes.items())
            if _prefix_digest(_side_prefix(out_dir, side)) != digest]


def _build_sides(steps: Steps, project, target, root, targets_dir, out_dir: Path, sides, timeout,
                 prefixes: dict[str, str] | None = None) -> list[str]:
    """The build gate (when the project has one) on each side's trees, into <out_dir>/<side>/build.
    A side that does not build is the harness's failure, not the candidate's: B already passed the
    same gate for the accuracy, and A is the kept series. TryStop blocked, naming the side. Each side's
    prefix is hashed into `prefixes` once its own build has passed (review 45 F1, r420): the A/B's
    witness compares both before every run counts. Returns the earlier sides' prefixes a later side's
    build changed (B's build, the candidate's, rewriting A's programs): the try's own, so the caller
    records the void the witness then gives at A's warm-up instead of blocking it."""
    if "build" not in project.adapters:
        return []
    changed: list[str] = []
    for side, built, snap in sides:
        art = steps.judge("build", target, root, materialised=built, snapshot=snap,
                          out_dir=out_dir / side / "build", gpu_approved=True, targets_dir=targets_dir,
                          timeout=timeout)
        if art.get("status") != "pass":
            payload = art.get("payload") or {}
            what = str(payload.get("reason") or "; ".join(str(p) for p in payload.get("problems") or []))
            raise _blocked(f"side {side} does not build for the A/B ({art.get('class')}, "
                           f"{payload.get('reason_code') or 'no reason code'}): {what[:300]}; a harness "
                           f"failure, nothing recorded")
        if prefixes is not None:
            changed += [c for c in _prefixes_changed(out_dir, prefixes) if c not in changed]
            prefixes[side] = _prefix_digest(_side_prefix(out_dir, side))
    return changed


def _a_warmup_stop(timed: dict) -> None:
    """A series run_ab stopped at A's warm-up -- the first run, before B ran at all -- is the harness's
    failure: A is the kept series, and the candidate cannot have caused it. TryStop blocked: no record,
    no attempt spent, the cause named. A stop at any run of B, or later, is the try's own (_decided)."""
    if not isinstance(timed, dict) or timed.get("status") not in ("red", "void"):
        return
    runs = timed.get("runs")
    if not isinstance(runs, list) or not runs or not isinstance(runs[-1], dict):
        return
    last = runs[-1]
    if last.get("side") == "A" and last.get("warmup") is True:
        problems = "; ".join(str(p) for p in (timed.get("problems") or [])[:5])[:600]
        raise _blocked(f"side A, the kept series, could not run at its warm-up ({timed.get('status')}): "
                       f"{problems or 'no cause given'}; the candidate cannot have caused it, so this is a "
                       f"harness failure: nothing recorded, no attempt spent")


def _decided(timed: dict) -> dict:
    """The record's ab, kept and why from run_ab's answer (try.v1). A series run_ab stopped at a red
    or a void run, a warm-up included, is recorded too, not kept (why red-repeat or void-repeat), with
    the runs that ran: the try spent card time, so its wall_s counts against the budget. The summary
    is core.bench.keep_decision over the times, so each number is null exactly where that gives none;
    the threshold is max(KEEP_FLOOR, 2 x the larger CV) wherever both CVs are numbers, null iff one is
    (try.v1), also under too few runs, where keep_decision weighs none: the reader sees how far the
    series was from a keep. TryStop when run_ab's answer is not one a record can be made of."""
    from core.bench import KEEP_FLOOR, keep_decision
    status = timed.get("status")
    if status not in ("pass", "red", "void"):
        raise _blocked(f"the A/B gave status {status!r}")
    a_s, b_s, runs = timed.get("a_seconds"), timed.get("b_seconds"), timed.get("runs")
    if not isinstance(a_s, list) or not isinstance(b_s, list) or not isinstance(runs, list) \
            or not all(isinstance(r, dict) for r in runs):
        raise _blocked("the A/B's answer holds no runs and times to record")
    bad = [x for x in a_s + b_s if isinstance(x, bool) or not isinstance(x, (int, float))
           or not math.isfinite(x) or x <= 0]
    if bad:
        raise _blocked(f"a timed run left a time that is not a positive finite number ({bad[0]!r})")
    # The timed runs as they ran: run_ab's runs without the warm-ups and without a last run that left
    # no time (try.v1 ab.order; core.levels refuses any other).
    order = [r.get("side") for r in runs if not r.get("warmup") and r.get("seconds") is not None]
    if any(side != "AB"[i % 2] for i, side in enumerate(order)) \
            or (order.count("A"), order.count("B")) != (len(a_s), len(b_s)):
        raise _blocked(f"the A/B's runs ({' '.join(map(str, order))}) are not its times "
                       f"({len(a_s)} A, {len(b_s)} B)")
    d = keep_decision(a_s, b_s)
    cvs = (d["cv_a"], d["cv_b"])
    ab = {"order": order, "a_s": list(a_s), "b_s": list(b_s), "median_a": d["median_a"],
          "median_b": d["median_b"], "cv_a": d["cv_a"], "cv_b": d["cv_b"], "gain": d["gain"],
          "threshold": None if None in cvs else max(KEEP_FLOOR, 2 * max(cvs))}
    if status != "pass":
        problems = "; ".join(str(p) for p in (timed.get("problems") or [])[:5])[:600]
        return {"ab": ab, "kept": False, "why": f"{status}-repeat", "stopped_at": _stopped_at(runs, status),
                "detail": problems or f"a timed run was {status}"}
    if d["threshold"] is None:
        return {"ab": ab, "kept": False, "why": "too-few-runs", "stopped_at": _stopped_at(runs, "too-few-runs"),
                "detail": str(d["why"])[:600]}
    kept = bool(d["kept"])
    return {"ab": ab, "kept": kept, "why": "kept" if kept else "below-threshold", "detail": str(d["why"])[:600]}


def _stopped_at(runs: list, cause: str) -> dict:
    """try.v1 stopped_at: the run the series ended at (run_ab's last: it stops at the first red or void
    run, warm-ups included; under too few runs the last that ran), by its place among all of run_ab's
    runs from 1, warm-ups counted, with its side and whether it was a warm-up."""
    if not runs:
        raise _blocked(f"the A/B's series ended ({cause}) with no run: none to name")
    last = runs[-1]
    side, warmup = last.get("side"), last.get("warmup")
    if side not in ("A", "B") or not isinstance(warmup, bool):
        raise _blocked(f"the A/B's last run names no side and warm-up ({side!r}, {warmup!r})")
    return {"run": len(runs), "side": side, "warmup": warmup, "cause": cause}


def _write_record(path: Path, record: dict) -> None:
    """Checked by core.levels.load as a reader will check it, then written whole. A record this core
    would not read back is a core bug: the try is blocked (exit 1), nothing recorded, no traceback."""
    text = json.dumps(record, indent=1, sort_keys=True) + "\n"
    with tempfile.TemporaryDirectory(prefix="aec-try-record-") as tmp:
        probe = Path(tmp) / path.name
        probe.write_text(text, encoding="utf-8")
        try:
            L.load(probe, "try.v1")
        except L.LevelError as exc:
            raise _blocked(f"a core bug: the try's record would not read back, nothing recorded: "
                           f"{str(exc).replace(str(probe), path.name)}"[:800]) from None
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f".{path.name}.tmp")
    tmp_path.write_text(text, encoding="utf-8")
    os.replace(tmp_path, path)


def _kept_path(root: Path, kind: str, comp, name: str | None = None) -> Path:
    """Where a kept output goes (patches/runtime.yaml, or the component's series directory and the
    patch's name in it), refused (exit 1) when any part of the way from the project root down is a
    link or the way leaves the project: the core writes nothing through a link the agent may plant."""
    from core.loop.adapter_gate import _link_below
    dest = root / "patches" / "runtime.yaml" if kind == "runtime" else root / comp.patches / (name or "x")
    try:
        linked = _link_below(root, dest)
    except ValueError:
        raise _blocked(f"{dest} is outside the project: a kept {kind} is written inside it only") from None
    if linked is not None:
        raise _blocked(f"{linked} is a link: a kept {kind} is not written through one")
    return dest


def _keep(root: Path, kind: str, comp, name: str | None, data: bytes, record: dict) -> Path:
    dest = _kept_path(root, kind, comp, name)   # again, right before the write
    if kind == "patch":
        ab = record["ab"]
        data = (f"Reason: {record['reason']}\nLevel: {record['level']}\nGain: {ab['gain']:.6f}\n"
                f"Threshold: {ab['threshold']:.6f}\n\n").encode("utf-8") + data
    dest.parent.mkdir(parents=True, exist_ok=True)
    # O_NOFOLLOW: the file itself is never followed; a kept patch never replaces one (O_EXCL).
    flags = os.O_WRONLY | os.O_CREAT | os.O_NOFOLLOW | (os.O_TRUNC if kind == "runtime" else os.O_EXCL)
    try:
        fd = os.open(dest, flags, 0o644)
    except OSError as exc:
        raise _blocked(f"{dest.relative_to(root)}: the kept {kind} is not written ({type(exc).__name__})") from None
    with os.fdopen(fd, "wb") as f:
        f.write(data)
    return dest


# -- the CLI: one subcommand of core.milestone ---------------------------------------------------

def add_parser(sub) -> None:
    t = sub.add_parser("try", help="try one change at L2 or L3: judged on B, timed A against B, recorded")
    t.add_argument("--root", type=Path, default=None,
                   help="project directory (default: AEC_PROJECT_ROOT, else the nearest project.yaml above the cwd)")
    t.add_argument("--level", required=True, choices=sorted(L.PHASE_OF))
    t.add_argument("--target", required=True)
    group = t.add_mutually_exclusive_group(required=True)
    group.add_argument("--patch", type=Path, help="a patch, applied last in the component's series")
    group.add_argument("--runtime", type=Path, help="a runtime.yaml, in place of patches/runtime.yaml")
    t.add_argument("--reason", required=True, help="one line: why this change")
    t.add_argument("--component", default=None, help="the patch's component (required with more than one)")
    t.add_argument("--targets-dir", type=Path, default=None)
    t.add_argument("--gpu-approved", action="store_true",
                   help="the person's approval of this try's card runs, in a core without "
                        "gpu_series.level_entry (task P4); with it the entry decides and this changes nothing")


def run(args) -> int:
    from core.paths import ProjectNotFoundError, project_root, refuse_nested
    try:
        if args.root is None:
            root = project_root()
        else:
            root = Path(args.root).resolve()
            if not (root / "project.yaml").is_file():
                raise ProjectNotFoundError(f"{root} holds no project.yaml")
            root = refuse_nested(root)
    except ProjectNotFoundError as exc:
        print(f"core.milestone try: {exc}", file=sys.stderr)
        return EXIT_REFUSED
    try:
        out = try_change(root, level=args.level, target=args.target, patch=args.patch, runtime=args.runtime,
                         reason=args.reason, component=args.component, gpu_approved=args.gpu_approved,
                         targets_dir=args.targets_dir)
    except TryStop as exc:
        print(f"core.milestone try: {exc}", file=sys.stderr)
        return exc.code
    except L.LevelError as exc:   # a level record the try read or wrote is not one: blocked, no traceback
        print(f"core.milestone try: {exc}", file=sys.stderr)
        return EXIT_BLOCKED
    print(f"{out['record']}: {out['why']}" + (f"; written {out['written']}" if out["written"] else ""))
    return out["exit"]
