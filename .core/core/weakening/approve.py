"""`core.weakening approve`: the person approves the test-surface changes of one series, by its hash.

    python3.10 -I <core>/bin/aec core.weakening approve --root R --sha256 S --decided-by NAME --rationale TEXT
                                                        [--targets-dir D]

as the person runs it: <core> is "${AEC_TRUSTED_CORE:?}", typed, or a path, by host (below).

The weakening gate (core.weakening.run) and the commit hook (core.tripwire) stop on a patch series
that changes the test surface in a way no weakening rule recognises. Each prints this command, S
and R filled in (approve_line): as one line where the project's .core is what runs, and where a
trusted core is needed as the command the person types and, apart, the arguments they paste
after it (core.trusted_core.person_line). The person puts their own name and reason in place of
the two placeholders. Left as printed, or as the usage line's NAME and TEXT, the README's
"YOUR NAME" and "why" and their kin in any case, they are refused, nothing recorded. The command
judges the series again, with the gate's own function over the working tree
(core.weakening.run.judgement) and the hook's own over the index (core.tripwire.staged_judgement),
and records only when S is the surface_sha256 of one of them.
What it records are the series' surface changes no approval names yet, each by its change_sha256
(core.weakening.surface: the file and its hunks, line numbers out): a later series passes the gate
and the hook wherever those changes recur unaltered, and asks again for a new or altered one.
Before it records, it prints what it approves: each of those touched files, the line each change
lands at (or why it is not placed), and its changed lines, bounded, and a line for each change
already approved and by whom; a series with a change that recurs or is not placed is recorded
whole, "approve sha256:S", naming those changes and why; what it does not show is
counted, with the patch files that hold the whole change. The record is the reserved
approve_test_surface_change answering "approve changes sha256:K1 sha256:K2 ...", written by
core.loop.autonomy.record: it refuses the agent's own name ("ai" in any spelling, or nobody) and
signs the line with the person's key where the host's trust root requires it (core.decisions).

Which core the line names is core.trusted_core's rule, by host, the one every person-only stop
shares. Where the host has a trust root (the approval is signed), or the core that would run is
owned by, or writable by, a uid other than the one running the command (the separate agent user),
the stop prints no command to paste: the person types python3.10 -I "${AEC_TRUSTED_CORE:?}"/bin/aec
core.weakening approve, their own shell filling in their trusted checkout (unset, it refuses and runs
nothing), and pastes after it only the arguments the stop prints apart, under the person's rule
(core.trusted_core: never a pasted command, arguments free of the signs the shell acts on). Run from
an honest core, the command refuses to record from a core another uid can change, and, where a
signature is required, from one that is no git checkout of its own outside the project
(frozen._is_checkout). Where the agent and the person share one uid and there is no trust root, the
line names the core that judged, ready to paste: the gate's own, or the project's pinned core for the
hook; decided_by is self-declared there, the host's current rule (trusted_core.BY_HOST says why).

Exit 0: recorded. Exit 1: nothing to record (the series touches no test surface, or every change
it makes there is already approved). Exit 2: refused, nothing recorded - no project, a sha that is not a
current surface_sha256, a change a weakening rule matches, a series that cannot be judged, an
empty or placeholder name or reason, a control character, the agent's own name, a signature the
host requires and cannot get, or a core the rule above does not accept.
"""
from __future__ import annotations

import argparse
import re
import shlex
import sys
from pathlib import Path

PROG = "core.weakening approve"
# What the stop prints in place of the person's name and reason; pasted unchanged, it is refused.
NAME_PLACEHOLDER, WHY_PLACEHOLDER = "YOUR-NAME", "WHY YOU ACCEPT IT"
# Every placeholder the core's own texts print for a reason, compared folded: the stop's, the usage
# line's TEXT, the README's "why" and their kin. Names are core.reference_decision.PLACEHOLDER_NAMES
# (the stop's YOUR-NAME, the usage line's NAME, the README's "YOUR NAME").
PLACEHOLDER_WHYS = frozenset({"why you accept it", "text", "<text>", "why", "<why>", "reason", "<reason>",
                              "your reason"})
SHOWN = 40          # changed lines printed before the rest is counted
WIDTH = 200         # characters of one printed line
_SHA = re.compile(r"[0-9a-f]{64}")


def _aec() -> Path:
    return Path(__file__).resolve().parents[2] / "bin" / "aec"


def approve_line(root: Path, sha: str | None, targets_dir: Path | None = None, *, aec: Path | None = None) -> str:
    """What a stop prints for the person (core.trusted_core.person_line): the project root and the
    hash filled in, the person's name and reason as placeholders the command refuses, run by the
    core's aec (`aec`, default the running core's) in one paste-ready line. The commit hook runs from
    a temporary export of the pinned core, removed when it ends, so it names the project's pinned
    core instead.

    Where core.trusted_core says a trusted core protects something (module docstring), it prints
    instead, apart, the command the person types (core.trusted_core.TYPED and the verb) and these
    arguments to paste after it.

    The person pastes it into a shell, and the hash may come from an artifact under evidence/ that
    the agent can write (the controller reads it there): anything but 64 lowercase hex digits gives
    a shell comment naming no command, never a line with that text in it."""
    from core.project import DEFAULT_TARGETS_DIR
    if not isinstance(sha, str) or not _SHA.fullmatch(sha):
        return "# no approve line: the surface hash is not a sha256, so there is nothing to approve here"
    from core import trusted_core
    args = (f"--root {shlex.quote(str(Path(root).resolve()))} --sha256 {sha} "
            f"--decided-by {NAME_PLACEHOLDER} --rationale {shlex.quote(WHY_PLACEHOLDER)}")
    if targets_dir is not None and Path(targets_dir).resolve() != Path(DEFAULT_TARGETS_DIR).resolve():
        args += f" --targets-dir {shlex.quote(str(Path(targets_dir).resolve()))}"
    return trusted_core.person_line(root, aec or _aec(), trusted_core.VERB_APPROVE, args)


def _shown(text: str) -> str:
    """A line of a patch as printed: nothing a terminal would act on, at most WIDTH characters."""
    out = "".join(ch if ch.isprintable() else f"\\x{ord(ch):02x}" if ord(ch) < 256 else f"\\u{ord(ch):04x}"
                  for ch in text)
    return out if len(out) <= WIDTH else out[:WIDTH] + "..."


def _refuse(why: str) -> int:
    print(f"{PROG}: REFUSED -- {why}; nothing recorded", file=sys.stderr)
    return 2


def current_judgements(root: Path, targets_dir: Path | None = None) -> list[tuple[str, object]]:
    """[(where, Judgement)]: the series as the gate judges it (the working tree) and, when the root
    is a git repository with a project.yaml staged or committed, as the commit hook judges it (the
    index). The gate's judgement raises when it cannot be made; the hook's is then left out."""
    from core import tripwire
    from core.project import DEFAULT_TARGETS_DIR, load_project
    from core.weakening import run

    tdir = (DEFAULT_TARGETS_DIR if targets_dir is None else Path(targets_dir)).resolve()
    project = load_project(root, targets_dir=tdir)
    gate = run.judgement(project, root)
    if gate["unusable"]:
        raise ValueError("the test surface judges nothing: " + "; ".join(gate["unusable"]))
    out = [("the working tree (the weakening gate)", gate["judged"])]
    try:
        staged, _ = tripwire.staged_judgement(root)
    except Exception:  # noqa: BLE001 - an index that cannot be judged approves nothing
        staged = None
    if staged is not None:
        out.append(("the index (the commit hook)", staged))
    return out


# A file diff's own header lines, which the touched line already says; any other line before the
# first hunk (a mode, a rename, a binary patch) is shown.
_HEADER = ("diff --git ", "index ", "--- ", "+++ ", "# ")


def change_lines(body: str) -> list[str]:
    """The lines of one touched file's diff (a hunk of surface.judge) that say what changes: every
    '+' or '-' line from its first hunk header on - a content line reading '+++' or '---' is a
    change too - and, before it, every record but the file's own header."""
    out, hunks = [], False
    for raw in body.split("\n")[1:]:
        if raw.startswith("@@"):
            hunks = True
        elif hunks:
            if raw.startswith(("+", "-")):
                out.append(raw)
        elif raw and not raw.startswith(_HEADER):
            out.append(raw)
    return out


def _print_change(judged, known: dict | None = None) -> None:
    """Each touched file, and its changed lines up to SHOWN in all, each cut at WIDTH; a file whose
    change `known` names ({change_sha256: {by, at}}) is one line saying who approved it. What is not
    shown is counted, and the patch files named that hold all of it: the hash is over their bytes."""
    from core.weakening import surface
    known = known or {}
    left, hidden, cut = SHOWN, 0, 0
    for i, t in enumerate(judged.touched):
        place = surface.place_text(t)
        place = f" -- {place}" if place else ""
        if t.get("change_sha256") in known:
            print(f"  {_shown(surface.known_line({**t, **known[t['change_sha256']]}) + place)}")
            continue
        print(f"  {_shown(surface.touched_line(t) + place)}")
        for raw in change_lines(judged.hunks[i] if i < len(judged.hunks) else ""):
            if left > 0:
                shown = _shown(raw)
                cut += len(shown) > WIDTH
                print(f"    {shown}")
                left -= 1
            else:
                hidden += 1
    if hidden or cut:
        said = [f"{hidden} more changed line(s) not shown"] if hidden else []
        said += [f"{cut} line(s) cut at {WIDTH} characters"] if cut else []
        files = sorted({str(t.get("patch")) for t in judged.touched if t.get("change_sha256") not in known})
        print(f"  ... {' and '.join(said)}: the whole change is in {_shown(', '.join(files))}")


def approve_command(root: Path, *, sha256: str, decided_by: str, rationale: str,
                    targets_dir: Path | None = None) -> int:
    from core import frozen, trusted_core
    from core.evidence.write import EVIDENCE_DIRNAME
    from core.loop import autonomy
    from core.reference_decision import PLACEHOLDER_NAMES
    from core.weakening import surface

    root = Path(root).resolve()
    if not (root / "project.yaml").is_file():
        return _refuse(f"{root} is not a project (no project.yaml)")
    for value, name in ((decided_by, "--decided-by"), (rationale, "--rationale")):
        if not isinstance(value, str) or not value.strip():
            return _refuse(f"{name} is empty: the approval names who decided and why")
        if frozen._unprintable(value):
            return _refuse(f"{name} holds a control character (a newline would forge a line of the gate's output)")
    if decided_by.strip().casefold() in PLACEHOLDER_NAMES or rationale.strip().casefold() in PLACEHOLDER_WHYS:
        return _refuse(f"{NAME_PLACEHOLDER} and {WHY_PLACEHOLDER!r} are the stop's placeholders: put your own "
                       f"name and your reason in their place")
    if not frozen._is_person(decided_by):
        return _refuse(f"decided_by {decided_by!r}: {surface.APPROVE_QUESTION} is reserved to the person, and the "
                       f"agent's own name never decides it")
    sha = sha256.strip() if isinstance(sha256, str) else ""
    if not _SHA.fullmatch(sha):
        return _refuse(f"--sha256 {_shown(str(sha256))!r} is not a sha256 (64 lowercase hex digits)")
    refused = trusted_core.refusal(root, _aec().parents[1])
    if refused:
        return _refuse(f"{surface.APPROVE_QUESTION}: {refused}")
    try:
        judged = current_judgements(root, targets_dir)
    except Exception as exc:  # noqa: BLE001 - a series that cannot be judged is never approved
        return _refuse(f"the patch series cannot be judged: {type(exc).__name__}: {_shown(str(exc))}")
    match = [(where, j) for where, j in judged if j.surface_sha256 == sha]
    if not match:
        current = "; ".join(f"{where}: {j.outcome}" + (f" sha256:{j.surface_sha256}" if j.surface_sha256 else "")
                            for where, j in judged)
        return _refuse(f"sha256:{sha} is not a current surface_sha256 ({current}). The series is not the one "
                       f"that stop printed: run the gate again and read its new stop")
    where, j = match[0]
    if j.outcome == surface.WEAKENING_FOUND:
        return _refuse("a weakening rule matches this series; the test stays as frozen and no approval accepts it")
    if j.outcome != surface.TEST_SURFACE_TOUCHED:
        print(f"{PROG}: nothing to record -- the series as {where} reads it touches no test surface")
        return 1
    log = root / EVIDENCE_DIRNAME / autonomy.DECISION_LOG
    got = surface.approvals(log, j)
    if got.passed is not None:
        print(f"{PROG}: nothing to record -- every test-surface change of sha256:{sha} is already approved, by "
              f"{_shown(str(got.passed.get('by')))} at {got.passed.get('at')}")
        return 1
    keys: list[str] = []
    for t in got.missing:
        key = t.get("change_sha256")
        if not isinstance(key, str) or not _SHA.fullmatch(key):
            return _refuse(f"{_shown(str(t.get('file')))} has no change key: the series cannot be approved by change")
        if key not in keys:
            keys.append(key)
    whole = bool(got.repeated or got.alike)  # a change that recurs or is not placed: only this exact series
    if whole:
        print(f"approves exactly the series sha256:{sha}, as {where} reads it: a change in it recurs or is not "
              f"placed, and an approval of the change would not say which place it covers")
        for said in surface.repeated_lines(got) + surface.alike_lines(got):
            print(f"  {_shown(said)}")
    else:
        print(f"approves the test-surface changes of sha256:{sha} that no approval names yet, as {where} reads them:")
    _print_change(j, {a["change_sha256"]: {"by": a.get("by"), "at": a.get("at")} for a in got.known})
    answer = surface.approval_answer(sha) if whole else surface.changes_answer(keys)
    try:
        entry = autonomy.record(surface.APPROVE_QUESTION, answer, rationale.strip(),
                                decided_by, log_path=log)
    except (OSError, autonomy.ReservedDecisionError, ValueError) as exc:
        return _refuse(f"{type(exc).__name__}: {exc}")
    print(f"recorded {surface.APPROVE_QUESTION} by {entry['decided_by']} at {entry['at']}"
          + (" (signed)" if entry.get("signature") else "") + f": {entry['rationale']}")
    if whole:
        print("the gate and the commit hook now pass this exact series; any other change to it asks again")
        return 0
    what = "this change wherever it recurs" if len(keys) == 1 else f"these {len(keys)} changes wherever they recur"
    print(f"the gate and the commit hook now pass {what} unaltered, in this series or a later one; a new or "
          f"altered change asks again")
    return 0


def main(argv: list[str]) -> int:
    from core import trusted_core
    ap = argparse.ArgumentParser(prog=f"python3.10 -I <core>/bin/aec {PROG}",
                                 description="approve the test-surface changes of one series, by its hash",
                                 epilog=f"<core> is ${trusted_core.TRUSTED_ENV}, your own git checkout of the core "
                                        f"outside the project, where the host has a trust root or another uid can "
                                        f"change the project's core; {trusted_core.BY_HOST}.")
    ap.add_argument("--root", type=Path, required=True, help="the project root")
    ap.add_argument("--sha256", required=True, help="the surface_sha256 the stop printed")
    ap.add_argument("--decided-by", required=True, help="your own name: never the agent's")
    ap.add_argument("--rationale", required=True, help="why you accept this change")
    ap.add_argument("--targets-dir", type=Path, default=None, help="the targets directory the gate ran with")
    try:
        args = ap.parse_args(argv)
    except SystemExit as exc:
        return 2 if exc.code else 0
    return approve_command(args.root, sha256=args.sha256, decided_by=args.decided_by, rationale=args.rationale,
                           targets_dir=args.targets_dir)
