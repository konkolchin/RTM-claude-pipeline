"""The agent's own choices: decide, inform, allow a revert.

The autonomy contract (AGENTS.md) leaves every step that is not a reserved gate to the agent. The
agent decides, tells the person what it chose, and the person may overturn it: "D12: chose b from
a/b; say revert D12". This module keeps that log in two forms:

  * notes/choices.jsonl -- the source of truth, one JSON object per line, append-only. A program
    reads it (core.phase, the final report of a delegated run).
  * notes/decisions.md  -- rendered from it after every add and revert, for the person to read.
    The file keeps its old name because the contract and the person already read it there. A
    hand-written decisions.md found before the log has one is imported once, verbatim, into the
    log and rendered under "Earlier notes", so nothing the agent wrote by hand is lost.

NOT core.decisions. core/decisions.py is the SIGNED log of the person's reserved decisions
(evidence/autonomous_decisions.jsonl, approve-*, set_autonomy_mode); every reader verifies those.
This log is the agent's own, unsigned and self-declared, and nothing in it approves anything. Every
choice names its `gate`, one kind of the delegation table (core.delegation.GATE_KINDS, rendered in
contracts/delegation.md), and add refuses it unless that table leaves the kind to the agent at the
project's current delegation level (core.delegation.gate_reserved; the level from core.autonomy). An
unknown kind, an unreadable level or a core without that table is refused, never defaulted to the
agent: when in doubt it is a gate. A refused choice is asked of the person in the next batch; the
refusal names the levels that would leave the kind to the agent, which only the person sets. The kind is the agent's own word, so the check stops a mistake, not a lie: a gate
recorded here under another kind still approves nothing. The two logs never share a file or a name.

Inside the agent's sandbox (a user namespace) the level is read UNVERIFIED (core.autonomy.read):
every gate acts on control there, and this log still informs the person. A kind the table leaves to
the agent at the level read AND at partial (the delegable judgements, the initial choices) is
recorded with level_verified false. Any other kind of the table is recorded only as a PROPOSAL
(status proposal, awaiting the person), never as decided: it approves nothing, and the person's
answer is theirs to record.

A line is one of:
  {"kind": "choice", "id": "D01", "at", "phase", "gate", "level", "question",
   "options": {"a": .., "b": ..}, "chosen", "why", "consequence", "depends_on": [ids],
   "decided_by", "undo"[, "level_verified": false, "level_note"][, "status": "proposal", "awaiting"]}
  {"kind": "revert", "target": "D01", "at", "by", "why", "dependants": [ids]}
  {"kind": "reported", "upto": "D07", "at"}
  {"kind": "legacy", "at", "text", "source"}   (source: "hand-written" or "edited render")

decisions.md is never overwritten while it holds text that is in neither the log nor the last render:
its first line carries the sha256 of the rest as rendered. An unmarked decisions.md (the person's own,
before the log or since) is imported as a legacy line before the next write, each distinct text once.
A rendered one edited by hand is refused by add, revert and render alike; `render --keep-edits`
imports the edited file as a legacy line and re-renders, or the person restores it.

The person may run revert over a project the agent can write, so every read and write goes through
core.evidence.write's descriptor helpers: the root, notes/ and the file are opened without following
a link, and decisions.md is replaced through a fresh O_EXCL temp file. A link planted at any of them
is refused, never followed.

A revert records the reversal and names every choice that depends on the reverted one, directly or
through others (depends_on). It does NOT undo the work the choice led to: redoing the port from the
reverted choice is a later step, and the dependants are the list of what to look at again.

    python3.10 -I CORE/bin/aec core.choices add    [--root R] --kind GATE --question Q --option a=TEXT --option b=TEXT
                                                   --chosen a --why W --consequence C [--phase P]
                                                   [--depends-on D01 ...] [--undo TEXT] [--decided-by NAME]
    python3.10 -I CORE/bin/aec core.choices list   [--root R] [--by NAME] [--open] [--json]
    python3.10 -I CORE/bin/aec core.choices report [--root R] [--mark]
    python3.10 -I CORE/bin/aec core.choices revert [--root R] D01 --why W [--by NAME]
    python3.10 -I CORE/bin/aec core.choices render [--root R] [--keep-edits]

Exit: 0 done, 2 refused (bad input, a kind reserved at the current level or unknown, an unknown id, a
reverted choice, a log that does not parse, a rendered decisions.md edited by hand).
"""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

from core.evidence.write import EvidenceDirError, atomic_write_in_dir, open_in_dir

NOTES = "notes"
LOG_NAME = "choices.jsonl"
DOC_NAME = "decisions.md"
LOG = Path(NOTES) / LOG_NAME
DOC = Path(NOTES) / DOC_NAME
MARKER = "<!-- rendered from notes/choices.jsonl by core.choices: edit the log, not this file"
_HEAD = re.compile(re.escape(MARKER) + r"; sha256 ([0-9a-f]{64}) -->\n")
AGENT = "agent"
_ID = re.compile(r"^D0*([1-9][0-9]*)$")


class ChoiceError(ValueError):
    """A refused add, revert or read; the message names the fix."""


def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _id(n: int) -> str:
    return f"D{n:02d}"


def norm_id(text: str) -> str:
    """'D7', 'd07', '7' -> 'D07'."""
    t = text.strip().upper()
    m = _ID.match(t if t.startswith("D") else "D" + t)
    if not m:
        raise ChoiceError(f"{text!r} is not a choice id (D01, D02, ...)")
    return _id(int(m.group(1)))


def _level(root: Path) -> dict:
    """The project's delegation level now, as core.autonomy reads it: {mode, verified, reason, ...}."""
    from core.autonomy import read
    return read(Path(root))


PROPOSAL = "proposal"


def _gate_check(root: Path, gate: str) -> dict:
    """The fields the choice records about its level, when it may be recorded; ChoiceError otherwise.
    A verified level: {level} when the table leaves `gate` to the agent there, else refused. An
    unverified one (the agent's sandbox): gates act on control, so only a kind the table leaves to the
    agent at the level read and at partial is recorded as decided; any other kind is a proposal awaiting
    the person. Fails closed: no table in this core, an unknown kind or an unreadable level is a gate."""
    try:
        from core.delegation import GATE_KINDS, gate_reserved
    except ImportError:
        raise ChoiceError(f"gate {gate!r}: this core has no delegation table (core.delegation.gate_reserved), "
                          f"so every kind is a gate: ask the person") from None
    if gate not in GATE_KINDS:
        raise ChoiceError(f"gate {gate!r} is not a kind of the delegation table ({', '.join(GATE_KINDS)}); "
                          f"an unknown kind is a gate: ask the person")
    try:
        state = _level(root)
        level = state["mode"]
    except Exception as exc:  # noqa: BLE001 - an unreadable level is no permission, said as such
        raise ChoiceError(f"gate {gate!r}: the delegation level cannot be read ({exc}): ask the person") from None
    if state.get("verified") is True:
        if gate_reserved(gate, level):
            raise ChoiceError(_reserved_text(gate, level, gate_reserved))
        return {"level": level}
    note = {"level": level, "level_verified": False,
            "level_note": str(state.get("reason") or "the level cannot be verified here")}
    if not gate_reserved(gate, level) and not gate_reserved(gate, "partial"):
        return note
    return {**note, "status": PROPOSAL, "awaiting": "the person"}


LEVELS = ("full", "partial", "control")


def _reserved_text(gate: str, level: str, gate_reserved) -> str:
    """What the agent does with a choice the table keeps for the person at `level`: ask in the next
    batch, and where another level leaves the kind to the agent, say that only the person changes it.
    No approve command is named: most kinds have none, and none is the agent's to run."""
    head = (f"gate {gate!r} is the person's at the delegation level {level!r} (contracts/delegation.md), "
            f"so it is not recorded here: ask the person in your next batch of questions")
    free = [lv for lv in LEVELS if lv != level and not gate_reserved(gate, lv)]
    if not free:
        return f"{head}; no delegation level leaves it to the agent"
    return (f"{head}. Or the person changes the level to {' or '.join(free)}, which leaves it to you; only "
            f"they run `python3.10 -I CORE/bin/aec core.autonomy set --root PROJECT --mode {free[-1]} "
            f"--decided-by \"THEIR NAME\"` (print it for them, never run it)")


def _read_text(root: Path, name: str) -> str | None:
    """<root>/notes/<name>, or None when it or notes/ is absent. Read relative to a descriptor on
    notes/ opened without following a link in the root, notes/ or the file: the person may run
    this over a project the agent can write, and a planted link must not lead them elsewhere."""
    notes = Path(root) / NOTES
    if not os.path.lexists(notes) or not os.path.lexists(notes / name):
        return None
    try:
        fd = open_in_dir(notes, name, os.O_RDONLY)
    except (EvidenceDirError, OSError) as exc:
        raise ChoiceError(f"{notes / name}: refused, not a regular file in a real notes/ directory "
                          f"({exc})") from None
    with os.fdopen(fd, "r", encoding="utf-8") as fh:
        return fh.read()


def _read_lines(root: Path) -> list[dict]:
    path = Path(root) / LOG
    raw = _read_text(root, LOG_NAME)
    if raw is None:
        return []
    out = []
    for n, line in enumerate(raw.splitlines(), 1):
        if not line.strip():
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ChoiceError(f"{path}:{n} does not parse ({exc.msg}): fix or remove that line") from None
        if not isinstance(obj, dict) or obj.get("kind") not in ("choice", "revert", "reported", "legacy"):
            raise ChoiceError(f"{path}:{n} is not a choices line (kind choice, revert, reported or legacy)")
        need = {"choice": ("id", "question", "options", "chosen"), "revert": ("target",),
                "reported": ("upto",), "legacy": ("text",)}[obj["kind"]]
        bad = [k for k in need if k not in obj]
        if (not bad and obj["kind"] == "choice"
                and not (isinstance(obj["id"], str) and _ID.match(obj["id"]) and isinstance(obj["options"], dict)
                         and obj["chosen"] in obj["options"])):
            bad = ["a well-formed id, options and chosen"]
        if bad:
            raise ChoiceError(f"{path}:{n}: a {obj['kind']} line without {', '.join(bad)}: fix or remove that line")
        out.append(obj)
    return out


def _fold(lines: list[dict]) -> tuple[list[dict], list[dict], str | None]:
    """(choices with `reverted` folded in, legacy lines, the last reported id)."""
    choices: dict[str, dict] = {}
    legacy, reported = [], None
    for obj in lines:
        kind = obj["kind"]
        if kind == "choice":
            choices[obj["id"]] = {**obj, "reverted": None}
        elif kind == "revert" and obj.get("target") in choices:
            choices[obj["target"]]["reverted"] = {k: obj.get(k) for k in ("at", "by", "why", "dependants")}
        elif kind == "reported":
            reported = obj.get("upto")
        elif kind == "legacy":
            legacy.append(obj)
    ordered = sorted(choices.values(), key=lambda c: int(_ID.match(c["id"]).group(1)))
    for c in ordered:
        c.pop("kind", None)
        c["revert_command"] = f"python3.10 -I .core/bin/aec core.choices revert {c['id']} --why '<why>'"
    return ordered, legacy, reported


def entries(root: Path, *, decided_by: str | None = None, include_reverted: bool = True) -> list[dict]:
    """The choices in id order, each with `reverted` (None or {at, by, why, dependants}) and
    `revert_command`. decided_by filters ("agent" for the agent's own)."""
    out, _, _ = _fold(_read_lines(root))
    return [c for c in out if (decided_by is None or c.get("decided_by") == decided_by)
            and (include_reverted or c["reverted"] is None)]


def summary_line(c: dict) -> str:
    """'D12: chose b (text) from a/b; say revert D12', or the revert when it was reverted."""
    keys = "/".join(c["options"])
    verb = "PROPOSES, awaiting the person," if c.get("status") == PROPOSAL else "chose"
    head = f"{c['id']}: {c['question']}: {verb} {c['chosen']} ({c['options'][c['chosen']]}) from {keys}"
    if c.get("level_verified") is False:
        head += f" (level {c.get('level')} unverified)"
    if c.get("reverted"):
        return f"{head}; REVERTED {c['reverted']['at']}: {c['reverted']['why']}"
    return f"{head}; say revert {c['id']}"


def dependants(choices: list[dict], target: str) -> list[str]:
    """Every choice that depends on `target`, directly or through another, in id order."""
    found: set[str] = set()
    frontier = {target}
    while frontier:
        nxt = {c["id"] for c in choices if c["id"] not in found and set(c.get("depends_on", [])) & frontier}
        found |= nxt
        frontier = nxt
    return [c["id"] for c in choices if c["id"] in found and c["id"] != target]  # a hand-made cycle


def render(root: Path) -> str:
    """The text of notes/decisions.md for the log as it is."""
    choices, legacy, _ = _fold(_read_lines(root))
    out = ["# Decisions", "",
           "The agent's choices, newest last. Each is one the agent made itself; to overturn one, say "
           "`revert Dnn`. The person's reserved decisions are not here: they are signed and recorded "
           "by the approve commands.", ""]
    for c in choices:
        state = f" -- REVERTED {c['reverted']['at']}" if c["reverted"] else ""
        if c.get("status") == PROPOSAL:
            state = f" -- PROPOSAL, awaiting the person{state}"
        unverified = " (unverified)" if c.get("level_verified") is False else ""
        out += [f"## {c['id']}: {c['question']}{state}", "",
                f"- at: {c['at']}, phase: {c.get('phase') or '-'}, gate: {c.get('gate') or '-'} at level "
                f"{c.get('level') or '-'}{unverified}, {'proposed' if c.get('status') == PROPOSAL else 'decided'} "
                f"by: {c.get('decided_by')}"]
        if c.get("level_note"):
            out.append(f"- level: {c['level_note']}")
        for k, text in c["options"].items():
            out.append(f"- option {k}: {text}{'  **(chosen)**' if k == c['chosen'] else ''}")
        out.append(f"- why: {c['why']}")
        out.append(f"- consequence: {c['consequence']}")
        if c.get("depends_on"):
            out.append(f"- depends on: {', '.join(c['depends_on'])}")
        if c.get("undo"):
            out.append(f"- a revert changes: {c['undo']}")
        if c["reverted"]:
            r = c["reverted"]
            deps = ", ".join(r.get("dependants") or []) or "none"
            out.append(f"- reverted by {r['by']}: {r['why']}; choices that depend on it, to look at again: {deps}")
        else:
            out.append(f"- to overturn: say `revert {c['id']}`")
        out.append("")
    if legacy:
        out += ["## Earlier notes", "", "Written by hand in decisions.md, not through the log; kept as they were.", ""]
        for item in legacy:
            out += [item["text"].rstrip("\n"), ""]
    body = "\n".join(out).rstrip("\n") + "\n"
    return f"{MARKER}; sha256 {hashlib.sha256(body.encode('utf-8')).hexdigest()} -->\n" + body


class _Locked:
    """The log held exclusively for one read-modify-append, so two adds never take one id."""

    def __init__(self, root: Path):
        self.notes = Path(root) / NOTES

    def __enter__(self):
        try:
            self.fd = open_in_dir(self.notes, LOG_NAME, os.O_RDWR | os.O_CREAT | os.O_APPEND)
        except (EvidenceDirError, OSError) as exc:
            raise ChoiceError(f"{self.notes / LOG_NAME}: refused, not a regular file in a real notes/ "
                              f"directory ({exc})") from None
        fcntl.flock(self.fd, fcntl.LOCK_EX)
        return self

    def append(self, obj: dict) -> None:
        os.write(self.fd, (json.dumps(obj, sort_keys=True, ensure_ascii=False) + "\n").encode("utf-8"))

    def __exit__(self, *exc):
        fcntl.flock(self.fd, fcntl.LOCK_UN)
        os.close(self.fd)


def _doc_state(root: Path) -> tuple[str, str | None]:
    """("absent" | "rendered" | "hand-written" | "edited render", the text to import or None).
    A rendered file whose rest no longer matches the sha256 on its first line was edited by hand."""
    text = _read_text(root, DOC_NAME)
    if text is None or not text.strip():
        return "absent", None
    if not text.startswith(MARKER):
        return "hand-written", text
    m = _HEAD.match(text)
    body = text[m.end():] if m else text.split("\n", 1)[-1]
    if m and hashlib.sha256(body.encode("utf-8")).hexdigest() == m.group(1):
        return "rendered", None
    return "edited render", body


def _edited_refusal(root: Path) -> ChoiceError:
    return ChoiceError(f"{Path(root) / DOC} was edited by hand since it was rendered, and the edit would be "
                       f"lost: fold it in with `core.choices render --keep-edits` (the edited file is kept "
                       f"under Earlier notes) or by recording each point with core.choices add, or restore "
                       f"the file; then try again")


def _write_doc(root: Path) -> None:
    try:
        atomic_write_in_dir(Path(root) / NOTES, DOC_NAME, render(root))
    except (EvidenceDirError, OSError) as exc:
        raise ChoiceError(f"{Path(root) / DOC}: refused ({exc})") from None


def _import_doc(log: _Locked, root: Path, lines: list[dict], *, keep_edits: bool = False) -> None:
    """Before a write: fold the person's text in decisions.md into the log, or refuse. Text already
    held by a legacy line is not imported twice."""
    state, text = _doc_state(root)
    if state == "edited render" and not keep_edits:
        raise _edited_refusal(root)
    if text is not None and not any(o["kind"] == "legacy" and o["text"] == text for o in lines):
        log.append({"kind": "legacy", "at": _now(), "text": text,
                    "source": "edited render" if state == "edited render" else "hand-written"})


def add(root: Path, *, gate: str, question: str, options: dict[str, str], chosen: str, why: str,
        consequence: str, phase: str = "", depends_on: list[str] | None = None, undo: str = "",
        decided_by: str = AGENT) -> dict:
    """Append one choice and re-render; returns it with its new id. `gate` is the kind of the choice
    in the delegation table; a kind the table does not leave to the agent at the current level is
    refused (_gate_check)."""
    for name, value in (("question", question), ("why", why), ("consequence", consequence)):
        if not value or not value.strip():
            raise ChoiceError(f"{name} is empty: every choice says what was asked, why, and what follows")
    if len(options) < 2:
        raise ChoiceError("a choice needs at least two options (a=..., b=...)")
    if chosen not in options:
        raise ChoiceError(f"chosen {chosen!r} is not one of the options {', '.join(options)}")
    if not decided_by.strip():
        raise ChoiceError("decided_by is empty")
    fields = _gate_check(root, gate)
    if _doc_state(root)[0] == "edited render":  # also refuses a link at decisions.md: nothing written yet
        raise _edited_refusal(root)
    with _Locked(root) as log:
        lines = _read_lines(root)
        choices, _, _ = _fold(lines)
        known = {c["id"]: c for c in choices}
        deps = [norm_id(d) for d in (depends_on or [])]
        for d in deps:
            if d not in known:
                raise ChoiceError(f"depends_on {d}: no such choice in {LOG}")
        _import_doc(log, root, lines)
        n = max((int(_ID.match(c).group(1)) for c in known), default=0) + 1
        entry = {"kind": "choice", "id": _id(n), "at": _now(), "phase": phase, "gate": gate,
                 "level": fields.pop("level"), "question": question.strip(), "options": dict(options),
                 "chosen": chosen, "why": why.strip(), "consequence": consequence.strip(), "depends_on": deps,
                 "decided_by": decided_by.strip(), "undo": undo.strip(), **fields}
        log.append(entry)
        _write_doc(root)
    return next(c for c in entries(root) if c["id"] == entry["id"])


def revert(root: Path, target: str, *, why: str, by: str = "person") -> dict:
    """Record that `target` is overturned; returns the revert line with its dependants."""
    target = norm_id(target)
    if not why or not why.strip():
        raise ChoiceError("why is empty: say why the choice is overturned")
    if _doc_state(root)[0] == "edited render":
        raise _edited_refusal(root)
    with _Locked(root) as log:
        lines = _read_lines(root)
        choices, _, _ = _fold(lines)
        known = {c["id"]: c for c in choices}
        if target not in known:
            raise ChoiceError(f"{target}: no such choice in {LOG}")
        if known[target]["reverted"]:
            raise ChoiceError(f"{target} was already reverted at {known[target]['reverted']['at']}")
        _import_doc(log, root, lines)
        line = {"kind": "revert", "target": target, "at": _now(), "by": by.strip() or "person",
                "why": why.strip(), "dependants": dependants(choices, target)}
        log.append(line)
        _write_doc(root)
    return line


def report(root: Path, *, mark: bool = False) -> list[str]:
    """The choices made since the last marked report, one summary_line each; with mark, the next
    report starts after them."""
    with _Locked(root) as log:
        lines = _read_lines(root)
        choices, _, reported = _fold(lines)
        after = int(_ID.match(reported).group(1)) if reported else 0
        new = [c for c in choices if int(_ID.match(c["id"]).group(1)) > after]
        if mark and new:
            log.append({"kind": "reported", "upto": new[-1]["id"], "at": _now()})
    return [summary_line(c) for c in new]


def render_doc(root: Path, *, keep_edits: bool = False) -> Path:
    """Re-render notes/decisions.md from the log, importing a hand-written one first. A rendered one
    edited by hand is refused, or with keep_edits imported as a legacy line first."""
    if _doc_state(root)[0] == "edited render" and not keep_edits:
        raise _edited_refusal(root)
    with _Locked(root) as log:
        lines = _read_lines(root)
        _import_doc(log, root, lines, keep_edits=keep_edits)
        _write_doc(root)
    return Path(root) / DOC


def _option(text: str) -> tuple[str, str]:
    key, sep, value = text.partition("=")
    if not sep or not key.strip() or not value.strip():
        raise argparse.ArgumentTypeError(f"{text!r}: write an option as KEY=TEXT, e.g. a=keep the cases in notes/")
    return key.strip(), value.strip()


def main(argv: list[str] | None = None) -> int:
    from core.paths import ProjectNotFoundError, project_root
    p = argparse.ArgumentParser(prog="python3.10 -I <core>/bin/aec core.choices",
                                description="the agent's own choices: add, list, report, revert, render")
    sub = p.add_subparsers(dest="cmd", required=True)
    for name in ("add", "list", "report", "revert", "render"):
        s = sub.add_parser(name)
        s.add_argument("--root", type=Path, default=None)
        if name == "add":
            s.add_argument("--kind", required=True, dest="gate",
                           help="the kind of the choice: a gate id of contracts/delegation.md, e.g. delegable")
            s.add_argument("--question", required=True)
            s.add_argument("--option", type=_option, action="append", required=True, dest="options")
            s.add_argument("--chosen", required=True)
            s.add_argument("--why", required=True)
            s.add_argument("--consequence", required=True)
            s.add_argument("--phase", default="")
            s.add_argument("--depends-on", nargs="*", default=[])
            s.add_argument("--undo", default="")
            s.add_argument("--decided-by", default=AGENT)
        elif name == "list":
            s.add_argument("--by", default=None)
            s.add_argument("--open", action="store_true", help="leave out reverted choices")
            s.add_argument("--json", action="store_true")
        elif name == "report":
            s.add_argument("--mark", action="store_true")
        elif name == "render":
            s.add_argument("--keep-edits", action="store_true",
                           help="keep a hand-edited decisions.md under Earlier notes, then re-render")
        elif name == "revert":
            s.add_argument("target")
            s.add_argument("--why", required=True)
            s.add_argument("--by", default="person")
    args = p.parse_args(argv)
    try:
        root = project_root(args.root)
    except ProjectNotFoundError as exc:
        print(f"choices: {exc}", file=sys.stderr)
        return 2
    try:
        if args.cmd == "add":
            opts = dict(args.options)
            if len(opts) != len(args.options):
                raise ChoiceError("an option key is given twice")
            c = add(root, gate=args.gate, question=args.question, options=opts, chosen=args.chosen, why=args.why,
                    consequence=args.consequence, phase=args.phase, depends_on=args.depends_on,
                    undo=args.undo, decided_by=args.decided_by)
            print(summary_line(c))
        elif args.cmd == "list":
            got = entries(root, decided_by=args.by, include_reverted=not args.open)
            print(json.dumps(got, indent=2, ensure_ascii=False) if args.json
                  else "\n".join(summary_line(c) for c in got) or "no choices recorded")
        elif args.cmd == "report":
            got = report(root, mark=args.mark)
            print("\n".join(got) if got else "no choices since the last report")
        elif args.cmd == "revert":
            line = revert(root, args.target, why=args.why, by=args.by)
            deps = ", ".join(line["dependants"]) or "none"
            print(f"{line['target']} reverted; choices that depend on it, to look at again: {deps}. "
                  f"The work it led to is not undone: redo it from here.")
        else:
            print(f"rendered {render_doc(root, keep_edits=args.keep_edits)}")
    except ChoiceError as exc:
        print(f"choices: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
