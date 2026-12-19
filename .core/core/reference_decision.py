"""A change of the frozen reference in one command of the person's (attention audit F4, 2026-12-14).

    python3.10 -I <core>/bin/aec core.frozen show-reference-change --root R            (the agent)
    python3.10 -I <core>/bin/aec core.frozen decide-reference --root R --sha256 S \\
        --decided-by NAME --reason TEXT                         (the person; <core>: core.trusted_core)

A reference change cost the person two commands: the decision on what the reference holds, given
in words, then a separate `approve-refreeze`. This makes it one. The agent puts the candidate
reference in `refs/` in the working tree, uncommitted (the commit hook refuses a refs/ commit
until a re-freeze is open), and runs `show-reference-change`: it prints what changes against the
current freeze (each file added, removed or changed; each frozen quantity of refs/expected.json
whose value, kind or tolerance changes) and the person's line, the candidate's hash filled in.

`decide-reference` reads the change again itself, in the person's process, prints it, and records
two reserved decisions with the person's reason and ONE `at`, the second only once the first is
written:

  1. change_reference, answering "change <refs_commit> sha256:<sums> to sha256:<new>": the
     current freeze, and the SHA256SUMS hash of the decided reference (sums_for over the
     working tree's refs/, the bytes a freeze of it would write);
  2. refreeze_reference for exactly the current freeze AND to exactly that hash, "refreeze
     <refs_commit> sha256:<sums> to sha256:<new>" (core.frozen.refreeze_answer): the line that
     lets the re-freeze run names the one refs/ it may write, so a log that lost the first line
     frees nothing, and freeze_links() holds every re-freeze to the hash its decision names.

What the person is shown is what is bound (candidate()): refs/ is hashed once, file by file, and
refs/expected.json is read once, before; its bytes must hash to its line of that SHA256SUMS, or
nothing is shown or recorded (it changed while it was read). The quantities printed come from
those bytes, never from a second read of the file.

The agent then commits refs/ and runs `freeze --refreeze` with no other question. That freeze
holds the decision to its hash (binding()): a refs/ that is not the decided one refuses, naming
the decision. Nothing here commits, freezes or runs the project's hooks; the commits are the
agent's, as after approve-refreeze.

The binding reads the decisions' own `at`, never their place in the log: each line is signed
alone, so a signed line copied, moved or repeated by whoever writes the log keeps its `at` and
changes nothing. The latest change_reference for the freeze binds, and so does a
refreeze_reference that names the new sums (decide-reference's second line); one that names none
(approve-refreeze, after a decision: the person re-freezes without a decided content), recorded
strictly later, lifts it. Said plainly: a log is the agent's to write; a line it removes is gone,
and if every line of the person's later decision is removed, an earlier approve-refreeze of the
same freeze, still unused, approves the re-freeze again. The anchor is the pushed history. A re-pin's re-freeze (core.repin_refreeze) over a decided change is
held to the decided reference too: with refs/ left unchanged it refuses until refs/ is the
decided reference, or the person lifts the decision with approve-refreeze.

Which core the line names is core.trusted_core's rule, by host, the one every person-only stop
follows (the owner's rule (c), shared with core.weakening approve). The person's command runs with
their own rights and their key (AEC_SIGNING_KEY, or a key their ssh-agent holds, which no "env -u"
takes away). Where the host's trust root requires the decision signed, or another uid (the
separate agent user) can change the core that would run, the stop prints no command to paste: the
person types python3.10 -I "${AEC_TRUSTED_CORE:?}"/bin/aec core.frozen decide-reference, their
shell filling in their own core checkout, set once in their profile (unset, it refuses and runs
nothing), and pastes after it only the arguments the stop prints apart, under the person's rule
(core.trusted_core); and `decide-reference`, run from an honest core, refuses to record from a core
another uid can change, or, where a signature is required, from one that is no git checkout of its
own outside the project. Where the agent and the person share one uid and
nothing is signed, the line runs the core that printed it, the project's .core/, ready to paste:
the agent could append an unsigned decision itself there, so a trusted core would protect nothing
and only cost a setup (trusted_core.BY_HOST).

Placeholders. The line carries YOUR-NAME and 'WHY YOU DECIDE IT'; pasted as written, or as the
README's "YOUR NAME", "why" and their kin, they are refused. So are the agent's own name ("ai" in
any spelling, or nobody), an empty reason and any control character.

Exit codes. show: 0 a change shown, 1 refs/ is the frozen reference (nothing to decide), 2
refused. decide: 0 both recorded, 1 nothing to record (refs/ unchanged, or this exact change is
already decided and open), 2 refused (nothing recorded) or the second record failed (the report
says the first holds and what to run).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import shlex
import sys
from datetime import datetime, timezone
from pathlib import Path

SHOW = "show-reference-change"
DECIDE = "decide-reference"
VERBS = (SHOW, DECIDE)
CHANGE_QUESTION = "change_reference"
# What the line carries in place of the person's name and reason; pasted unchanged, it is refused.
NAME_PLACEHOLDER, WHY_PLACEHOLDER = "YOUR-NAME", "WHY YOU DECIDE IT"
# Every placeholder the core's own texts print for a name or a reason, compared folded: the
# README's "YOUR NAME", "YOUR-PRINCIPAL" and "why", the stops' YOUR-NAME, approve-refreeze's <you>.
PLACEHOLDER_NAMES = frozenset({"your-name", "your name", "yourname", "your_name", "name", "<you>", "you",
                               "your-principal", "your principal", "principal", "<name>"})
PLACEHOLDER_WHYS = frozenset({"why you decide it", "why", "<why>", "reason", "<reason>", "your reason"})
SHOWN = 40          # lines of the change printed before the rest is counted
WIDTH = 200         # characters of one printed value
_SHA = re.compile(r"[0-9a-f]{64}")
_CHANGE = re.compile(r"change (?P<commit>[0-9a-f]{40}) sha256:(?P<sums>[0-9a-f]{64}) to sha256:(?P<new>[0-9a-f]{64})")


class Refused(Exception):
    """Refused before anything was recorded."""


# --- what the decision binds -----------------------------------------------------------------

def change_answer(refs_commit: str, sums_sha256: str, new_sha256: str) -> str:
    """The decision-log answer of change_reference: from exactly one freeze to exactly one refs/."""
    return f"change {refs_commit} sha256:{sums_sha256} to sha256:{new_sha256}"


def _change_target(entry: dict, refs_commit: str, sums_sha256: str) -> str | None:
    """The decided hash, when `entry` is the person's change_reference from exactly this freeze."""
    from core import frozen
    if not isinstance(entry, dict) or entry.get("question") != CHANGE_QUESTION:
        return None
    m = _CHANGE.fullmatch(str(entry.get("answer")))
    if m is None or m["commit"] != refs_commit or m["sums"] != sums_sha256:
        return None
    by, why = entry.get("decided_by"), entry.get("rationale")
    if not frozen._is_person(by) or frozen._unprintable(by):
        return None
    if not isinstance(why, str) or not why.strip() or frozen._unprintable(why):
        return None
    return m["new"]


def _stamp(value) -> datetime | None:
    """A decision's `at`, a time with its zone, or None."""
    try:
        at = datetime.fromisoformat(str(value))
    except ValueError:
        return None
    return at if at.tzinfo is not None else None


def binding(log: Path, refs_commit: str, sums_sha256: str) -> tuple[str | None, str | None]:
    """(the decided hash the re-freeze of this freeze must write, or None; why no re-freeze may run).

    By the decisions' own `at`, never their place in the log (module docstring): the latest
    counting change_reference for this freeze, or refreeze_reference naming the new sums, binds,
    unless a counting refreeze_reference for it that names none has a strictly later `at`. Two
    such lines at that latest `at` naming different references, or a change_reference whose `at`
    is no time, let no re-freeze run. Only lines that count are read (core.decisions.accepted:
    signed, where the host's trust root requires it)."""
    from core import decisions, frozen
    try:
        lines = Path(log).read_text(encoding="utf-8").splitlines()
    except OSError:
        return None, None
    changes: list[tuple[datetime, str]] = []
    approvals: list[datetime] = []
    for line in lines:
        try:
            entry = json.loads(line)
        except ValueError:
            continue
        if not isinstance(entry, dict):
            continue
        target = _change_target(entry, refs_commit, sums_sha256)
        if target is not None:
            if not decisions.accepted(log, entry):
                continue
            at = _stamp(entry.get("at"))
            if at is None:
                return None, (f"a {CHANGE_QUESTION} for this freeze has no time ({_shown(entry.get('at'))!r}): "
                              f"no re-freeze runs until the person decides again ({DECIDE})")
            changes.append((at, target))
        elif not frozen._decision_problems(entry, refs_commit, sums_sha256) and decisions.accepted(log, entry):
            at = _stamp(entry.get("at"))   # _decision_problems holds it a time with its zone
            named = frozen.refreeze_target(entry)
            if named is not None:
                changes.append((at, named))   # decide-reference's approval binds as its change does
            else:
                approvals.append(at)
    if not changes:
        return None, None
    latest = max(at for at, _ in changes)
    targets = sorted({t for at, t in changes if at == latest})
    if len(targets) > 1:
        return None, (f"{len(targets)} {CHANGE_QUESTION} decisions for this freeze at {latest.isoformat()} name "
                      f"different references (sha256:{', sha256:'.join(t[:12] for t in targets)}): no re-freeze "
                      f"runs until the person decides again ({DECIDE})")
    if any(a is not None and a > latest for a in approvals):
        return None, None
    return targets[0], None


def binding_problem(root: Path, refs_commit: str, sums_sha256: str, new_sha256: str) -> str | None:
    """Why the re-freeze of this freeze may not write SHA256SUMS hashing to `new_sha256` (None: it
    may). core.frozen.freeze calls it before anything is written."""
    from core import frozen
    bound, problem = binding(Path(root) / frozen.EVIDENCE_DIRNAME / frozen.DECISION_LOG, refs_commit, sums_sha256)
    if problem:
        return problem
    if bound is not None and bound != new_sha256:
        return (f"the person decided the reference change to refs/ sha256:{bound} ({CHANGE_QUESTION}), and "
                f"refs/ now hashes to sha256:{new_sha256}: put refs/ back to the decided reference, or the "
                f"person decides this one ({DECIDE})")
    return None


# --- the candidate -------------------------------------------------------------------------

def _shown(text: str) -> str:
    """A value as printed: nothing a terminal would act on, at most WIDTH characters."""
    out = "".join(ch if ch.isprintable() else f"\\x{ord(ch):02x}" if ord(ch) < 256 else f"\\u{ord(ch):04x}"
                  for ch in str(text))
    return out if len(out) <= WIDTH else out[:WIDTH] + "..."


def candidate(root: Path) -> tuple[str, str, bytes | None]:
    """(SHA256SUMS text, its sha256, refs/expected.json's bytes or None) of refs/ in the working
    tree, as a freeze would write them, each file read once: expected.json is read before refs/ is
    hashed and its bytes must hash to its line of that SHA256SUMS, so the quantities shown are the
    ones bound. Refused when a freeze would refuse it: refs/ a link or no directory, a link or
    special file in it, no file, or a frozen quantity the freeze refuses (summarize_expected); and
    when expected.json changed while it was read."""
    from core import frozen
    refs = Path(root) / frozen.REFS_DIRNAME
    if refs.is_symlink() or not refs.is_dir():
        raise Refused(f"{frozen.REFS_DIRNAME}/ is {'a symlink' if refs.is_symlink() else 'no directory'}: the "
                      f"reference is a plain directory of the project")
    bad = []
    for path in frozen._walk(refs):
        rel = path.relative_to(refs).as_posix()
        if path.is_symlink():
            bad.append(f"{frozen.REFS_DIRNAME}/{_shown(rel)} is a symlink")
        elif not path.is_dir() and not path.is_file():
            bad.append(f"{frozen.REFS_DIRNAME}/{_shown(rel)} is a special file (a FIFO, device or socket)")
    if bad:
        raise Refused("a frozen reference holds plain files only: " + "; ".join(bad[:5])
                      + (f"; and {len(bad) - 5} more" if len(bad) > 5 else ""))
    expected = _read_expected(refs / frozen.EXPECTED_FILE)
    try:
        sums = frozen.sums_for(refs)
    except (frozen.FrozenError, OSError) as exc:
        raise Refused(f"refs/ cannot be hashed: {_shown(exc)}") from None
    listed = frozen.parse_sums(sums)[0].get(frozen.EXPECTED_FILE)
    if (None if expected is None else hashlib.sha256(expected).hexdigest()) != listed:
        raise Refused(f"{frozen.REFS_DIRNAME}/{frozen.EXPECTED_FILE} changed while it was read (its bytes are not "
                      f"the ones hashed): nothing is shown or recorded; run the line again")
    _, refusals = frozen.summarize_expected(expected)
    if refusals:
        raise Refused("the freeze would refuse refs/expected.json: " + "; ".join(_shown(r) for r in refusals[:5]))
    return sums, hashlib.sha256(sums.encode("utf-8")).hexdigest(), expected


def _read_expected(path: Path) -> bytes | None:
    """refs/expected.json's bytes, or None when there is no such file; a link or a special file in
    its place is Refused (a freeze refuses one; candidate()'s walk names it too)."""
    import os
    import stat
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    except FileNotFoundError:
        return None
    except OSError as exc:
        raise Refused(f"refs/expected.json cannot be read: {_shown(exc)}") from None
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            return None   # a directory: no expected.json file (the walk refuses a FIFO or device)
        with os.fdopen(fd, "rb", closefd=False) as fh:
            return fh.read()
    finally:
        os.close(fd)


def current_freeze(root: Path) -> tuple[int, dict]:
    """(its generation, the payload) of the freeze HEAD holds; Refused when there is none that holds."""
    from core import frozen, gitenv
    if frozen._git(root, "rev-parse", "-q", "--verify", "HEAD^{commit}", check=False).returncode != 0:
        raise Refused("the project has no commit, so no freeze: the first reference is frozen without a decision")
    try:
        links, problems = frozen.freeze_links(root, "HEAD")
    except (gitenv.GitError, frozen.FrozenError) as exc:
        links, problems = [], [str(exc)]
    if problems:
        raise Refused("the freeze history does not hold: " + "; ".join(_shown(p) for p in problems[:3]))
    if not links:
        raise Refused("HEAD holds no committed freeze: the first reference is frozen without a decision")
    return len(links), links[-1][1]


def _frozen_blob(root: Path, rev: str, rel: str) -> bytes | None:
    from core import gitenv
    try:
        return gitenv.read_blob(root, rev, rel)
    except (gitenv.ObjectError, gitenv.GitError):
        return None


def _metrics(data: bytes | None) -> dict | None:
    """{name: (reference, kind, tolerance)} of a reference_expected document, None if it is not one."""
    from core import frozen
    if data is None:
        return None
    try:
        doc = json.loads(data.decode("utf-8"), parse_constant=lambda c: math.nan)
    except (UnicodeDecodeError, ValueError):
        return None
    metrics = doc.get("metrics") if isinstance(doc, dict) else None
    if not isinstance(doc, dict) or doc.get("schema_version") != frozen.EXPECTED_SCHEMA or not isinstance(metrics, list):
        return None
    out = {}
    for m in metrics:
        if isinstance(m, dict) and isinstance(m.get("name"), str):
            out[m["name"]] = (m.get("reference"), m.get("kind"), m.get("tolerance"))
    return out


def change_lines(root: Path, freeze: dict, sums: str, expected: bytes | None) -> list[str]:
    """What the decided refs/ changes against the current freeze: each file added, removed or
    changed (from the two SHA256SUMS), then each frozen quantity added, removed or changed (from
    `expected`, refs/expected.json's bytes as candidate() read and checked them)."""
    from core import frozen
    root = Path(root)
    rel_sums = f"{frozen.REFS_DIRNAME}/{frozen.SUMS_NAME}"
    old_text = _frozen_blob(root, freeze["refs_commit"], rel_sums)
    if old_text is None or hashlib.sha256(old_text).hexdigest() != freeze["sums_sha256"]:
        raise Refused(f"{rel_sums} at the freeze's refs_commit {freeze['refs_commit'][:12]} is not the frozen "
                      f"one: the freeze does not hold")
    old, _ = frozen.parse_sums(old_text.decode("utf-8", "replace"))
    new, _ = frozen.parse_sums(sums)
    out = [f"  added    {frozen.REFS_DIRNAME}/{_shown(r)}" for r in sorted(set(new) - set(old))]
    out += [f"  removed  {frozen.REFS_DIRNAME}/{_shown(r)}" for r in sorted(set(old) - set(new))]
    out += [f"  changed  {frozen.REFS_DIRNAME}/{_shown(r)}" for r in sorted(set(old) & set(new)) if old[r] != new[r]]
    rel_exp = f"{frozen.REFS_DIRNAME}/{frozen.EXPECTED_FILE}"
    before = _metrics(_frozen_blob(root, freeze["refs_commit"], rel_exp))
    after = _metrics(expected)
    def say(v) -> str:
        return "absent" if v is None else f"{_shown(repr(v[0]))} {_shown(v[1])} {_shown(repr(v[2]))}"

    if before is not None or after is not None:
        before, after = before or {}, after or {}
        for name in sorted(set(before) | set(after)):
            a, b = before.get(name), after.get(name)
            if a != b:
                out.append(f"  quantity {_shown(repr(name))}: {say(a)} -> {say(b)}")
    return out


def _print_bounded(lines: list[str], file) -> None:
    for line in lines[:SHOWN]:
        print(line, file=file)
    if len(lines) > SHOWN:
        print(f"  ... and {len(lines) - SHOWN} more: the whole change is refs/ in the working tree", file=file)


# --- the core that runs the person's line --------------------------------------------------

def _aec() -> Path:
    return Path(__file__).resolve().parents[1] / "bin" / "aec"


def decide_line(root: Path, sha: str) -> str:
    """What the stop prints for the person (core.trusted_core.person_line): the root and the hash
    filled in, the name and the reason as placeholders the command refuses, run by the running core
    in one paste-ready line, or, where a trusted core protects something, the command to type and
    these arguments apart. A hash that is not 64 hex digits gives a shell comment naming no command."""
    from core import trusted_core
    if not isinstance(sha, str) or not _SHA.fullmatch(sha):
        return "# no decide line: the candidate's hash is not a sha256"
    return trusted_core.person_line(root, _aec(), trusted_core.VERB_DECIDE,
                                    f"--root {shlex.quote(str(Path(root).resolve()))} --sha256 {sha} "
                                    f"--decided-by {NAME_PLACEHOLDER} --reason {shlex.quote(WHY_PLACEHOLDER)}")


# --- the two verbs -------------------------------------------------------------------------

def _project(root: Path) -> Path:
    from core import frozen
    root = Path(root).resolve()
    if not (root / frozen.PROJECT_FILE).is_file():
        raise Refused(f"{root} is not a project (no project.yaml)")
    return root


def show_command(root: Path, out=None, err=None) -> int:
    """The agent's verb: the change refs/ in the working tree makes, and the person's line."""
    out, err = out or sys.stdout, err or sys.stderr
    try:
        root = _project(root)
        generation, freeze = current_freeze(root)
        sums, new, expected = candidate(root)
        if new == freeze["sums_sha256"]:
            print(f"core.frozen {SHOW}: refs/ is the frozen reference of freeze {generation}; nothing to decide. "
                  f"A re-freeze with the reference unchanged is approve-refreeze", file=out)
            return 1
        lines = change_lines(root, freeze, sums, expected)
    except Refused as exc:
        print(f"core.frozen {SHOW}: REFUSED -- {exc}", file=err)
        return 2
    print(f"the reference change in refs/ (working tree) against freeze {generation} "
          f"({freeze['refs_commit'][:12]} sha256:{freeze['sums_sha256'][:12]}), new sha256:{new}:", file=out)
    _print_bounded(lines, out)
    print("for the person: this records the decision and approves the re-freeze; put your name and "
          "your reason in place of the placeholders", file=out)
    print(decide_line(root, new), file=out)
    return 0


def _person_problem(decided_by, reason) -> str | None:
    from core import frozen
    for value, flag in ((decided_by, "--decided-by"), (reason, "--reason")):
        if not isinstance(value, str) or not value.strip():
            return f"{flag} is empty: the decision names who decided and why"
        if frozen._unprintable(value):
            return f"{flag} holds a control character (a newline would forge a line of the freeze or verdict output)"
    if decided_by.strip().casefold() in PLACEHOLDER_NAMES or reason.strip().casefold() in PLACEHOLDER_WHYS:
        return (f"{NAME_PLACEHOLDER} and {WHY_PLACEHOLDER!r} are the line's placeholders: put your own name and "
                f"your reason in their place")
    if not frozen._is_person(decided_by):
        return (f"decided_by {decided_by!r}: {CHANGE_QUESTION} and {frozen.REFREEZE_QUESTION} are reserved to the "
                f"person, and the agent's own name never decides them")
    return None


def decide_command(root: Path, *, sha256: str, decided_by: str, reason: str, out=None, err=None) -> int:
    """The person's verb: record change_reference and refreeze_reference for exactly this change."""
    from core import frozen, trusted_core
    from core.loop import autonomy
    out, err = out or sys.stdout, err or sys.stderr

    def refuse(why: str) -> int:
        print(f"core.frozen {DECIDE}: REFUSED -- {why}; nothing recorded", file=err)
        return 2

    try:
        root = _project(root)
    except Refused as exc:
        return refuse(str(exc))
    why = _person_problem(decided_by, reason)
    if why:
        return refuse(why)
    sha = sha256.strip() if isinstance(sha256, str) else ""
    if not _SHA.fullmatch(sha):
        return refuse(f"--sha256 {_shown(sha256)!r} is not a sha256 (64 lowercase hex digits)")
    untrusted = trusted_core.refusal(root, _aec().parents[1])
    if untrusted:
        return refuse(untrusted)
    try:
        generation, freeze = current_freeze(root)
        sums, new, expected = candidate(root)
        if new == freeze["sums_sha256"]:
            print(f"core.frozen {DECIDE}: nothing to record -- refs/ is the frozen reference of freeze {generation}. "
                  f"A re-freeze with the reference unchanged is approve-refreeze", file=out)
            return 1
        if new != sha:
            return refuse(f"sha256:{sha} is not refs/ in the working tree now (sha256:{new}): the reference is not "
                          f"the one that line was printed for. The agent runs {SHOW} again")
        lines = change_lines(root, freeze, sums, expected)
    except Refused as exc:
        return refuse(str(exc))
    log = root / frozen.EVIDENCE_DIRNAME / frozen.DECISION_LOG
    bound, _ = binding(log, freeze["refs_commit"], freeze["sums_sha256"])
    if bound == new and frozen.refreeze_open(root) is not None:
        print(f"core.frozen {DECIDE}: nothing to record -- this change (sha256:{new}) is already decided and its "
              f"re-freeze approved; the agent commits refs/ and runs freeze --refreeze", file=out)
        return 1
    print(f"decides the reference change against freeze {generation} ({freeze['refs_commit'][:12]} "
          f"sha256:{freeze['sums_sha256'][:12]}) to refs/ sha256:{new}:", file=out)
    _print_bounded(lines, out)
    for line in frozen.summarize_expected(expected)[0]:   # the bytes hashed, never a second read
        print(f"  {line}", file=out)
    stamp = datetime.now(timezone.utc).replace(microsecond=0)   # one `at` for both: binding() reads it
    try:
        first = autonomy.record(CHANGE_QUESTION, change_answer(freeze["refs_commit"], freeze["sums_sha256"], new),
                                reason.strip(), decided_by, log_path=log, at=stamp)
    except (OSError, autonomy.ReservedDecisionError, ValueError) as exc:
        return refuse(f"{type(exc).__name__}: {_shown(exc)}")
    print(f"recorded {CHANGE_QUESTION} by {_shown(first['decided_by'])} at {first['at']}"
          + (" (signed)" if first.get("signature") else ""), file=out)
    try:
        second = autonomy.record(frozen.REFREEZE_QUESTION,
                                 frozen.refreeze_answer(freeze["refs_commit"], freeze["sums_sha256"], new),
                                 reason.strip(), decided_by, log_path=log, at=stamp)
    except (OSError, autonomy.ReservedDecisionError, ValueError) as exc:
        print(f"core.frozen {DECIDE}: {frozen.REFREEZE_QUESTION} was NOT recorded ({type(exc).__name__}: "
              f"{_shown(exc)}); {CHANGE_QUESTION} is, and holds any re-freeze of this freeze to this reference: "
              f"fix the cause and run this line again", file=err)
        return 2
    print(f"recorded {frozen.REFREEZE_QUESTION} by {_shown(second['decided_by'])} at {second['at']}"
          + (" (signed)" if second.get("signature") else "") + f" for freeze {generation}: {_shown(second['rationale'])}",
          file=out)
    print("the agent now commits refs/ and runs freeze --refreeze; that freeze refuses any refs/ but this one",
          file=out)
    return 0


def main(argv: list[str]) -> int:
    from core import trusted_core
    verb = argv[0] if argv else ""
    ap = argparse.ArgumentParser(prog=f"python3.10 -I <core>/bin/aec core.frozen {verb}",
                                 description=("show the reference change in refs/ and the person's line" if verb == SHOW
                                              else "the person decides a reference change and approves its re-freeze"),
                                 epilog=f"<core> is ${trusted_core.TRUSTED_ENV}, your own git checkout of the core "
                                        f"outside the project, where the host's trust root requires the decision "
                                        f"signed or another uid can change the project's core; "
                                        f"{trusted_core.BY_HOST}.")
    ap.add_argument("--root", required=True, type=Path, help="the project root")
    if verb == DECIDE:
        ap.add_argument("--sha256", required=True, help="the candidate's hash the show line printed")
        ap.add_argument("--decided-by", required=True, help="your own name: never the agent's")
        ap.add_argument("--reason", required=True, help="why the reference changes")
    try:
        args = ap.parse_args(argv[1:])
    except SystemExit as exc:
        return 2 if exc.code else 0
    if verb == SHOW:
        return show_command(args.root)
    return decide_command(args.root, sha256=args.sha256, decided_by=args.decided_by, reason=args.reason)
