"""core.milestone restart: the person starts a level's try set anew (the owner's decision of 2026-12-18).

    python3.10 -I <core>/bin/aec core.milestone restart [--root ROOT] --level L2|L3 \\
        --decided-by NAME --rationale TEXT [--commit REV]

A level's tries are spent against optimization.budget.<level> (attempts and hours), and three dropped
tries with no new profile signal stop it (core.milestone_try.stop_rules). A try record is written once
and counted for ever (r414, r418), so a level whose tries were spent on a broken harness, or before a
change of plan, cannot try again without the person. This is that decision: the reserved question
level_restart (core.loop.autonomy RESERVED), recorded in evidence/autonomous_decisions.jsonl like
approve-refreeze: decided_by is the person, never the agent's name, and the line is signed with the
person's key where the host's trust root requires it (core.decisions.SIGNED), so a line the agent
writes, or one signed by a key the trust root does not hold, counts for no reader.

The answer is "<level> <commit>": the commit at which the new set starts, HEAD by default, by its full
id. It must be HEAD or in HEAD's history, and the level's try records must all be committed in HEAD
when it is recorded (an uncommitted record would land on one side or the other by when it is
committed). The record's `at` is its time.

What it changes. The level's budget (attempts and hours), stop rule 2 (NO_SIGNAL_DROPS dropped tries
with no new profile signal) and the open budget of `core.milestone show` count only the try records
added AFTER the last restart: a record whose oldest add (core.milestone_try.committed_tries, the r418
rule) is the restart's commit or in its history is before it, compared by git ancestry, never by a
file's time; a record not committed yet is after it. Everything else still reads every try: the records
stay in the history and in the reports, numbering goes on (a new set's first try is the next n, never
1 again), the forecast's bound reached by the kept gains counts every kept try (a kept change is in the
series whatever set it was tried in), and the close binds every kept try. The close's cost line names
both: the tries of this set, and those before the last restart with the number of restarts.

Which restart counts. The latest by its own `at` of the level's counted lines: the person's (decided_by
not the agent's name), accepted by core.decisions where signing is required, with a commit that is
HEAD's or in its history. A restart whose commit HEAD's history no longer holds (a rewritten history)
counts for nothing, and an unreadable log counts none: either way more tries count, never fewer.

The restart policy (the owner's decision of 2026-12-18). Per level, scope.yaml's
levels.<L>.restart_policy (manual, the default, or on_repin) and levels.<L>.max_restarts (default 2)
are the person's only (core.delegation.RESERVED_FIELDS) and are read from the FROZEN scope alone
(frozen_scope: HEAD's scope.yaml whose bytes the committed freeze hashed), each only with a `person`
source and not PROVISIONAL; anything else is the default. Under on_repin, the person's re-pin of the core
to a new commit (repin-and-refreeze, approve-repin) records, in the same command, a level_restart of the
project's open level: decided_by and `at` the re-pin's, the rationale "auto: restart_policy on_repin,
repin to <sha>", the commit the re-pin commit (on_repin). A re-pin to the same commit restarts nothing.
The reader counts such a line only while the frozen policy of its level says on_repin; a manual restart
may not carry that mark. max_restarts caps the counted restarts, manual and automatic together: the
oldest that many count, a later one does not (more tries count, never fewer), and neither the command
nor a re-pin records one past it (a re-pin still re-pins and prints that the restart was skipped).

Exit (restart): 0 recorded, 2 refused (nothing recorded)."""
from __future__ import annotations

import re
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from core import levels as L

QUESTION = "level_restart"   # the person's reserved decision (core.loop.autonomy RESERVED)
AUTO = "auto: restart_policy on_repin"   # the rationale of a restart the person's re-pin made (on_repin)
POLICIES = ("manual", "on_repin")
DEFAULT_POLICY = "manual"
DEFAULT_MAX = 2
_COMMIT = re.compile(r"[0-9a-f]{40}")
_UNPRINTABLE = re.compile(r"[\x00-\x1f\x7f\u0085\u2028\u2029]")


class RestartError(ValueError):
    """A restart refused (exit 2): nothing recorded."""


@dataclass(frozen=True)
class Restart:
    level: str
    commit: str
    at: str
    decided_by: str
    rationale: str


@dataclass(frozen=True)
class Policy:
    level: str
    policy: str          # manual or on_repin
    max_restarts: int
    source: str          # where it was read, or why the default holds


def answer(level: str, commit: str) -> str:
    return f"{level} {commit}"


def _parse(entry) -> tuple[str, str] | None:
    """(level, commit) from a level_restart line's answer, or None."""
    if not isinstance(entry, dict) or entry.get("question") != QUESTION:
        return None
    parts = str(entry.get("answer", "")).split(" ")
    if len(parts) != 2 or parts[0] not in L.PHASE_OF or not _COMMIT.fullmatch(parts[1]):
        return None
    return parts[0], parts[1]


def _is_person(decided_by) -> bool:
    return isinstance(decided_by, str) and decided_by.strip().lower() not in ("", "ai")


def is_ancestor(root: Path, older: str, newer: str) -> bool:
    """True when commit `older` is `newer` or in its history. False on any git error: the caller reads
    False as the side that counts more."""
    from core import gitenv
    try:
        proc = gitenv.run(Path(root), "merge-base", "--is-ancestor", older, newer)
    except (gitenv.GitError, OSError):
        return False
    return proc.returncode == 0


def _head(root: Path) -> str | None:
    from core import gitenv
    try:
        proc = gitenv.run(Path(root), "rev-parse", "-q", "--verify", "HEAD^{commit}")
    except (gitenv.GitError, OSError):
        return None
    out = proc.stdout.strip()
    return out if proc.returncode == 0 and _COMMIT.fullmatch(out) else None


def frozen_scope(root: Path) -> tuple[dict | None, str]:
    """(the scope a verified freeze recorded, None and why not): core.scope.load_frozen, the one reader of
    every level answer. An edit after the freeze, committed or not, or a freeze artifact rewritten to
    match it, is no scope (review 46, F1 on r431)."""
    from core import scope as sc
    try:
        return sc.load_frozen(root), "the frozen scope"
    except sc.ScopeError as exc:
        return None, str(exc)


def _person_set(doc: dict, field: str):
    """The value of a reserved policy field when the person set it: a `person` source recorded in
    `answered:` and the field not PROVISIONAL; else None (the default holds). Fails closed: a value with
    no source, or any other source, is no policy."""
    from core import scope as sc
    value = sc._lookup(doc, field)
    if value is None:
        return None
    answered = doc.get("answered")
    provisional = doc.get("provisional")
    source = answered.get(field) if isinstance(answered, dict) else None
    if not (isinstance(source, str) and re.match(r"^\s*person\b", source)):
        return None
    if isinstance(provisional, list) and field in provisional:
        return None
    return value


def policy(root: Path, level: str) -> Policy:
    """The level's restart policy, from the frozen scope only (frozen_scope): levels.<level>.restart_policy
    and max_restarts, each the person's (_person_set), else manual and 2. Raises RestartError when no
    verified freeze gives the scope: a default would be a bigger cap than a frozen 0 (review 46, F1 on r431)."""
    doc, why = frozen_scope(root)
    if doc is None:
        raise RestartError(f"the {level} restart policy cannot be read: {why}")
    pol = _person_set(doc, f"levels.{level}.restart_policy")
    cap = _person_set(doc, f"levels.{level}.max_restarts")
    if pol not in POLICIES:
        pol = DEFAULT_POLICY
    if not (isinstance(cap, int) and not isinstance(cap, bool) and cap >= 0):
        cap = DEFAULT_MAX
    return Policy(level, pol, cap, why)


def is_auto(rationale) -> bool:
    """The auto mark, read as the log will hold it (stripped) and in any case: a manual rationale that
    only looks unmarked (" auto: ...", "AUTO: ...") is refused as marked (security review of r431)."""
    return isinstance(rationale, str) and rationale.strip().lower().startswith("auto:")


def is_repin_auto(rationale) -> bool:
    """Exactly the rationale on_repin writes."""
    return isinstance(rationale, str) and rationale.startswith(AUTO + ", repin to ")


def restarts(root: Path, level: str) -> list[Restart]:
    """The level's counted restarts, oldest first by their own `at` (module doc)."""
    from core import decisions
    from core.loop.autonomy import DECISION_LOG
    root = Path(root)
    head = _head(root)
    if head is None:
        return []
    try:
        entries, _ = decisions.read_log(root, DECISION_LOG)
    except Exception:  # noqa: BLE001 - an unreadable log counts no restart: more tries count, never fewer
        return []
    pol = None   # read only when a line of this level is there: no restart needs no freeze
    out = []
    for e in entries:
        got = _parse(e)
        if got is None or got[0] != level or not _is_person(e.get("decided_by")):
            continue
        pol = policy(root, level) if pol is None else pol
        if is_auto(e.get("rationale")) and not (pol.policy == "on_repin" and is_repin_auto(e.get("rationale"))):
            continue
        try:
            when = datetime.fromisoformat(str(e.get("at")))
        except ValueError:
            continue
        if when.tzinfo is None or decisions.refusal(root, e) is not None:
            continue
        if not is_ancestor(root, got[1], head):
            continue
        out.append((when, Restart(level, got[1], str(e["at"]), str(e["decided_by"]), str(e.get("rationale", "")))))
    out.sort(key=lambda x: x[0])   # stable: at one `at`, the later line in the log
    return [r for _, r in out][:pol.max_restarts] if pol is not None else []   # the cap: the oldest count, a later one does not


def split(root: Path, level: str, tries: list[tuple[int, dict]], adds: dict[int, str]) -> tuple[list, list, int]:
    """(this set's tries, the tries before the last restart, the number of restarts) of `tries`, (n, doc)
    sorted by n; `adds` names each committed record's oldest add (core.milestone_try.committed_adds).
    A record with no add commit is not committed yet: it is this set's."""
    counted = restarts(root, level)
    if not counted:
        return list(tries), [], 0
    cut = counted[-1].commit
    current, before = [], []
    for n, doc in tries:
        add = adds.get(n)
        (before if add is not None and is_ancestor(root, add, cut) else current).append((n, doc))
    return current, before, len(counted)


def _uncommitted(root: Path, level: str, head: str) -> list[str]:
    """The level's try directory entries whose bytes HEAD does not hold (a record not committed, or
    edited since): read through git's object store, which a person's run may read in the agent's
    repository (core.gitenv READ_ONLY), never git status."""
    from core import gitenv
    tdir = L.tries_dir(root, level)
    if not tdir.exists() and not tdir.is_symlink():
        return []
    rel = tdir.relative_to(root).as_posix()
    if tdir.is_symlink() or not tdir.is_dir():
        return [rel]
    out = []
    for p in sorted(tdir.iterdir()):
        name = f"{rel}/{p.name}"
        if p.is_symlink() or not p.is_file():
            out.append(name)
            continue
        try:
            held = gitenv.read_blob(root, head, name)
        except (gitenv.GitError, gitenv.ObjectError, OSError):
            held = None
        if held is None or held != p.read_bytes():
            out.append(name)
    return out


def record(root: Path, *, level: str, decided_by: str, rationale: str, commit: str | None = None,
           at: datetime | None = None, auto: bool = False) -> dict:
    """Record the person's level_restart (module doc). Raises RestartError, writing nothing. `auto` and
    `at` are on_repin's: the rationale is AUTO's and the time is the re-pin's."""
    from core import decisions, gitenv
    from core.loop import autonomy as A
    root = Path(root).resolve()
    if not (root / "project.yaml").is_file():
        raise RestartError(f"{root} is not a project (no project.yaml)")
    if level not in L.PHASE_OF:
        raise RestartError(f"a restart is of L2 or L3, not {level!r}")
    if not isinstance(rationale, str) or not rationale.strip():
        raise RestartError("--rationale is empty: a restart is recorded with the person's reason")
    if _UNPRINTABLE.search(rationale) or (isinstance(decided_by, str) and _UNPRINTABLE.search(decided_by)):
        raise RestartError("--rationale or --decided-by holds a control character; nothing recorded")
    if not _is_person(decided_by):
        raise RestartError(f"decided_by {decided_by!r}: {QUESTION} is reserved to the person, and the agent's "
                           f"own name never decides it; nothing recorded")
    rationale = rationale.strip()   # checked as it will be stored
    if is_auto(rationale) != auto or (auto and not is_repin_auto(rationale)):
        raise RestartError("a rationale starting 'auto:' is the mark of a restart a re-pin made under "
                           "restart_policy on_repin; write the person's own reason")
    pol = policy(root, level)
    if len(restarts(root, level)) >= pol.max_restarts:
        raise RestartError(f"{level} has {pol.max_restarts} counted restart(s), its max_restarts ({pol.source}); "
                           f"a further restart would not count, so none is recorded")
    head = _head(root)
    if head is None:
        raise RestartError("HEAD cannot be read or the project has no commit: there is no try set to restart")
    rev = "HEAD" if commit is None else str(commit)
    if not rev or rev.startswith("-") or _UNPRINTABLE.search(rev):
        raise RestartError(f"--commit {rev!r} is not a revision")
    try:
        proc = gitenv.run(root, "rev-parse", "-q", "--verify", f"{rev}^{{commit}}")
    except (gitenv.GitError, OSError) as exc:
        raise RestartError(f"--commit {rev!r} cannot be read: {exc}") from None
    full = proc.stdout.strip()
    if proc.returncode != 0 or not _COMMIT.fullmatch(full):
        raise RestartError(f"--commit {rev!r} names no commit")
    if not is_ancestor(root, full, head):
        raise RestartError(f"--commit {rev!r} ({full[:12]}) is not HEAD or in HEAD's history: a new set starts "
                           f"at a commit of the history the tries are counted in")
    uncommitted = _uncommitted(root, level, head)
    if uncommitted:
        raise RestartError(f"{', '.join(uncommitted[:5])}: not as HEAD holds it; commit the try records first, so "
                           f"each is on one side of the restart")
    try:
        return A.record(QUESTION, answer(level, full), rationale.strip(), decided_by,
                        log_path=root / "evidence" / A.DECISION_LOG, **({"at": at} if at is not None else {}))
    except (OSError, A.ReservedDecisionError, decisions.DecisionError, ValueError) as exc:
        raise RestartError(f"{type(exc).__name__}: {exc}") from None


def on_repin(root: Path, *, old_pin: str | None, new_pin: str | None, entry: dict, commit: str,
             out=None) -> dict | None:
    """restart_policy on_repin: the person's re-pin of the core (`entry`, its change_pinned_core line) to a
    new commit starts a new try set for the project's open level, recorded as a level_restart under the
    re-pin's decided_by and `at`, the rationale AUTO's, cut at `commit` (the re-pin commit, or HEAD when
    it is not made yet). The open level is the first one not closed up to the frozen scope's
    optimization.level (core.levels.next_level); only L2 and L3 restart. Nothing happens under the
    manual policy, with no open L2/L3 level, or when the pin does not change. When max_restarts is
    reached, or the restart cannot be recorded (try records not committed, the log refused), the re-pin
    still stands and a printed line says the restart was skipped. Returns the recorded line or None."""
    from core import scope as sc
    out = sys.stdout if out is None else out
    root = Path(root).resolve()
    doc, why = frozen_scope(root)
    if doc is None:
        print(f"restart_policy: no restart considered: {why}; the re-pin stands", file=out)
        return None
    wanted = sc._lookup(doc, "optimization.level")
    try:
        level = L.next_level(root, wanted) if wanted in L.LEVELS else None
    except Exception:  # noqa: BLE001 - the open level cannot be read: no restart, the re-pin stands
        level = None
    if level not in L.PHASE_OF:
        return None
    try:
        pol = policy(root, level)
    except RestartError as exc:
        print(f"restart_policy on_repin: {level} restart SKIPPED: {exc}; the re-pin stands", file=out)
        return None
    if pol.policy != "on_repin":
        return None
    if not (isinstance(new_pin, str) and _COMMIT.fullmatch(new_pin)) or old_pin == new_pin:
        print(f"restart_policy on_repin: the core pin is unchanged ({str(new_pin)[:12]}), so {level}'s try set "
              f"is not restarted", file=out)
        return None
    try:
        counted = len(restarts(root, level))
    except RestartError as exc:
        print(f"restart_policy on_repin: {level} restart SKIPPED: {exc}; the re-pin stands", file=out)
        return None
    if counted >= pol.max_restarts:
        print(f"restart_policy on_repin: {level} restart SKIPPED: max_restarts {pol.max_restarts} reached; the "
              f"re-pin stands, the try set goes on", file=out)
        return None
    try:
        when = datetime.fromisoformat(str(entry.get("at")))
        line = record(root, level=level, decided_by=entry.get("decided_by"), commit=commit, at=when, auto=True,
                      rationale=f"{AUTO}, repin to {new_pin}")
    except (RestartError, ValueError) as exc:
        print(f"restart_policy on_repin: {level} restart SKIPPED: {exc}; the re-pin stands", file=out)
        return None
    print(f"restart_policy on_repin: recorded {QUESTION} {line['answer']}: {level}'s try set starts anew after "
          f"{line['answer'].split(' ')[1][:12]} (restart {len(restarts(root, level))} of {pol.max_restarts})",
          file=out)
    return line


def add_parser(sub) -> None:
    p = sub.add_parser("restart", help="the person starts a level's try set anew (reserved, signed)")
    p.add_argument("--root", type=Path, default=None)
    p.add_argument("--level", required=True, choices=sorted(L.PHASE_OF))
    p.add_argument("--decided-by", required=True, help="the person's name")
    p.add_argument("--rationale", required=True)
    p.add_argument("--commit", default=None, help="where the new set starts: HEAD (default) or a commit in its history")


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
        print(f"core.milestone restart: {exc}", file=sys.stderr)
        return 2
    try:
        entry = record(root, level=args.level, decided_by=args.decided_by, rationale=args.rationale,
                       commit=args.commit)
    except RestartError as exc:
        print(f"core.milestone restart: REFUSED -- {exc}", file=sys.stderr)
        return 2
    level, commit = entry["answer"].split(" ")
    print(f"recorded {QUESTION} by {entry['decided_by']} at {entry['at']}: {level}'s try set starts anew after "
          f"{commit[:12]}; the agent commits evidence/{_log_name()} ({entry['rationale']})")
    return 0


def _log_name() -> str:
    from core.loop.autonomy import DECISION_LOG
    return DECISION_LOG
