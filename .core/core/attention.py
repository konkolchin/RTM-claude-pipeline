"""The person's attention budget: count every action a port asked of the person (D3, 2026-12-14).

The audit docs/audits/2026-12-14-attention-budget.md, section 6, sets a budget of person actions per
port and delegation level, and counts "a person action as one command typed, or one answer given". This
module is that count. It reads it from what the core records, never from the agent's own account:

  * the decision log, evidence/autonomous_decisions.jsonl, read as the audit reads it
    (core.decisions.read_log: an append-only file of the project's own, or no count at all). Each line
    decided by someone other than the agent is one command the person typed (an approve, a series, a
    re-pin, a set). The lines one command writes together count once: the change_pinned_core and the
    refreeze_reference that `repin-and-refreeze` records next to each other, under one name and one
    reason (BUNDLES). The series its --renew-series approves carry a reason of their own and no mark of
    the command: each counts on its own, high -- off the own card each series raises the budget by one
    too, so a re-pin is never over it for that. The person's standing decision follow_core_main
    (core.follow_core decide, "follow URL" or "stop") is one command when it is made; a re-pin the
    agent makes under it (core.follow_core repin) is none: it is listed, not counted, when its bundle
    carries the person's name and the mark of the standing line in force where the log records it
    (core.follow_core.under). Any other re-pin -- the person's own, one after a "stop", one marked
    under a line no longer in force -- counts. Section 6 allows "1 command per re-pin": each counted
    re-pin raises the budget by one, and so does each standing decision line, the command for all the
    re-pins under it; a re-pin under it raises nothing, so nothing the agent does makes room. A
    level_restart a re-pin records under restart_policy on_repin (core.level_restart.on_repin, its
    rationale marked "auto:") is part of that re-pin's command: listed, not counted, and no break in
    the re-pin's bundle;
  * the answers in scope.yaml whose source is the person's ("person: ...", or no source recorded,
    which core.scope_draft treats as the person's). The fields one source text confirmed are one answer
    given: one "yes" to the defaults item confirms many fields and counts once. A field with no source
    recorded counts alone: the core cannot tell which answers came in one reply, so it counts high,
    never low;
  * listed, not counted: a defaults item that was put (notes/defaults-asked.json) and whose fields are
    still PROVISIONAL waits on the person; the answer is counted once it is recorded.

A choice recorded as a proposal awaiting the person (core.choices) is not read: the proposal keeps its
status after the person answers, and the answer is recorded where this count reads it.

The delegation level the person chose (set_autonomy_mode, and scope.yaml's autonomy.mode) is listed
apart and not counted: section 6's budgets are per level, so the level is what each budget assumes,
and the audit's own measured run (section 2) does not count it.

What the count does not see: a command that records nothing (a controller run with --gpu-approved, a
diagnostic run on the card), host setup made once per host (the own-card claim, a sandbox or Claude Code
setting), and an answer the agent did not record. Those are the reasons the summary lists each action:
the person can see what is missing.

    python3.10 -I CORE/bin/aec core.attention show --root PROJECT

prints the count, each action, and section 6's budget for the project's level and card. Exit 0 when the
count is within a budget the core checks, 1 when it is over, 2 when the count cannot be read (an
unreadable or rewritten decision log, an unreadable scope): never a 0 it cannot vouch for. The core
checks the budget of level full; at partial and control it prints section 6's row and checks nothing.
The controller prints the same summary when its ladder ends green.
"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path

AUDIT = "docs/audits/2026-12-14-attention-budget.md"

# The lines one person command writes together, in order, under one name and one reason:
# core.repin_refreeze records change_pinned_core, then refreeze_reference.
BUNDLES = (
    ("change_pinned_core", "refreeze_reference"),
)

KINDS = {
    "set_autonomy_mode": "level",
    "use_gpu_on_shared_host": "series",
    "answer_gpu_announcement": "series",
    "change_pinned_core": "re-pin",
    "refreeze_reference": "reference",
    "change_reference": "reference",
    "change_refs": "reference",
    "approve_test_surface_change": "test surface",
    "follow_core_main": "standing decision",
}

# Section 6 of the audit, the row for each level; the base the core checks, for level full only.
FULL_BASE = 2
ROWS = {
    ("full", True): "(a) full, own card: at most 2 (the onboarding defaults item; a reference decision only "
                    "if one is needed), plus 1 command per re-pin",
    ("full", False): "(a) full, shared host or rented: at most 2, plus 1 series per session, plus 1 command "
                     "per re-pin",
    ("partial", None): "(b) partial: at most 3 onboarding batches plus the pushes, batched, plus 1 command per "
                       "re-pin (not checked by the core: a push is not recorded)",
    ("control", None): "(c) control: unbounded by design",
}


@dataclass(frozen=True)
class Action:
    kind: str           # level, scope, defaults, series, re-pin, reference, test surface, standing decision,
                        # decision
    who: str
    what: str
    at: str = ""
    counted: bool = True
    pending: bool = False

    def line(self) -> str:
        when = f"{self.at}  " if self.at else ""
        state = "WAITS on the person: " if self.pending else ""
        return f"{when}{self.kind}  {state}{self.who}: {self.what}"


@dataclass
class Count:
    actions: list[Action]
    problems: list[str]
    mode: str | None = None
    own_card: bool = False

    @property
    def counted(self) -> list[Action]:
        return [a for a in self.actions if a.counted]

    @property
    def readable(self) -> bool:
        return not self.problems

    def limit(self) -> int | None:
        """The budget the core checks (level full), or None: not checked. Section 6 allows 1 command per
        re-pin: each counted re-pin raises it, and each standing decision line -- the one command for every
        re-pin under it, or its withdrawal -- so following core main never costs more than re-pinning by
        hand. Only counted actions raise it, each by one: an action the count leaves out (a re-pin the
        agent made under the decision) makes no room for another."""
        if self.mode != "full":
            return None
        repins = sum(1 for a in self.counted if a.kind in ("re-pin", "standing decision"))
        series = 0 if self.own_card else sum(1 for a in self.counted if a.kind == "series")
        return FULL_BASE + repins + series

    def row(self) -> str:
        if self.mode == "full":
            return ROWS[("full", self.own_card)]
        return ROWS.get((self.mode, None), f"level {self.mode!r}: no budget row")

    def over(self) -> bool | None:
        """True over the budget, False within it, None when it is not checked or the count is unknown."""
        limit = self.limit()
        if not self.readable or limit is None:
            return None
        return len(self.counted) > limit


def _is_person(decided_by) -> bool:
    from core.autonomy import is_agent
    return not is_agent(decided_by)


def _bundled(group: list[dict], entry: dict) -> bool:
    """Whether `entry` continues the one-command bundle `group` began."""
    first = group[0]
    if entry.get("decided_by") != first.get("decided_by") or entry.get("rationale") != first.get("rationale"):
        return False
    seq = [e.get("question") for e in group] + [entry.get("question")]
    return any(tuple(seq) == bundle[:len(seq)] for bundle in BUNDLES)


def _automatic(group: list[dict], standing: dict | None) -> bool:
    """Whether `group` is a re-pin the agent made under the standing line `standing`, the one in force
    where the log records it (core.follow_core repin): a "follow" line, the re-pin bundle by that
    line's person, its reason under that line's mark (core.follow_core.under)."""
    from core import follow_core
    if standing is None or (follow_core.parse_answer(standing.get("answer")) or ("",))[0] != "follow":
        return False
    first = group[0]
    return (tuple(e.get("question") for e in group) == BUNDLES[0][:len(group)]
            and first.get("decided_by") == standing.get("decided_by")
            and str(first.get("rationale", "")).startswith(follow_core.under(standing)))


def _log_actions(root: Path) -> tuple[list[Action], list[str]]:
    from core import decisions, follow_core
    from core.loop.autonomy import DECISION_LOG
    entries, problems = decisions.read_log(root, DECISION_LOG)
    if problems:
        return [], list(problems)
    # each group with the standing line in force where it starts (the latest that counts before it)
    groups: list[tuple[list[dict], dict | None]] = []
    current = None
    made = []   # restarts a re-pin made under restart_policy on_repin: listed, not counted
    for entry in entries:
        if not isinstance(entry, dict) or not _is_person(entry.get("decided_by")):
            continue
        if _auto_restart(entry):
            made.append(entry)
            continue
        if groups and _bundled(groups[-1][0], entry):
            groups[-1][0].append(entry)
            continue
        groups.append(([entry], current))
        if follow_core.standing_line(root, entry):
            current = entry
    out = []
    for group, standing in groups:
        first = group[0]
        q = str(first.get("question"))
        kind = KINDS.get(q, "decision")
        what = q if len(group) == 1 else " + ".join(str(e.get("question")) for e in group) + " (one command)"
        answer = str(first.get("answer", ""))
        automatic = _automatic(group, standing)
        if kind == "level":
            what = f"the delegation level {answer} (the budget's precondition, not counted)"
        elif automatic:
            what = (f"{what.replace(' (one command)', '')}: made by the agent under the standing decision "
                    f"of {standing.get('at')} (not counted: that decision was the person's command)")
        elif answer and len(answer) <= 80 and len(group) == 1:
            what += f" = {answer}"
        out.append(Action(kind=kind, who=str(first.get("decided_by")), what=what, at=str(first.get("at", "")),
                          counted=kind != "level" and not automatic))
    for entry in made:
        out.append(Action(kind="level restart", who=str(entry.get("decided_by")), at=str(entry.get("at", "")),
                          what=f"level_restart = {entry.get('answer')}: made by the re-pin under restart_policy "
                               f"on_repin (not counted: the re-pin was the person's command)", counted=False))
    return out, []


def _auto_restart(entry: dict) -> bool:
    """A level_restart a re-pin recorded under restart_policy on_repin (core.level_restart.on_repin): part
    of the re-pin's command, so neither a command of its own nor a break in the re-pin's bundle."""
    from core import level_restart
    return entry.get("question") == level_restart.QUESTION and level_restart.is_repin_auto(entry.get("rationale"))


def _strip_confirmed(source: str) -> str:
    return source.split(" (confirmed", 1)[0].strip()


def _scope_actions(root: Path) -> tuple[list[Action], list[str]]:
    from core import scope_draft as D
    try:
        rows = D.decisions(root)
    except (D.DraftError, OSError, ValueError) as exc:
        return [], [f"scope.yaml: {exc}"]
    groups: dict[str, list[str]] = {}
    alone: list[str] = []
    for field, value, source, provisional in rows:
        if value is None or provisional or field == "autonomy.mode":
            continue
        text = source.strip() if isinstance(source, str) else ""
        if not text or text.startswith("person (no source recorded)"):
            alone.append(field)
            continue
        key = _strip_confirmed(text)
        try:
            kind = D.source_kind(key)
        except D.DraftError:  # a source no reader can classify: the person's, counted alone (high)
            alone.append(field)
            continue
        if kind == "person":
            groups.setdefault(key, []).append(field)
    out = []
    for key, fields in groups.items():
        kind = "defaults" if "to the defaults" in key else "scope"
        shown = ", ".join(fields[:4]) + (f" and {len(fields) - 4} more" if len(fields) > 4 else "")
        out.append(Action(kind=kind, who="the person", what=f"{key} -- {len(fields)} field(s): {shown}"))
    for field in alone:
        out.append(Action(kind="scope", who="the person", what=f"{field}: answered with no source recorded "
                                                               f"(counted alone)"))
    pending = [f for f in D.defaults_asked(root) if f in {r[0] for r in rows if r[3]}]
    if pending:
        out.append(Action(kind="defaults", who="the person", pending=True, counted=False,
                          what=f"the defaults item, {len(pending)} field(s) still PROVISIONAL: "
                               + ", ".join(pending[:4]) + (" ..." if len(pending) > 4 else "")))
    return out, []


def _level(root: Path) -> tuple[str | None, str | None]:
    from core import autonomy
    try:
        return autonomy.current(root).get("mode"), None
    except autonomy.SwitchError as exc:
        return None, f"the delegation level cannot be read: {exc}"


def _own_card(root: Path) -> bool:
    """True on the person's own card: machine.shared is the boolean false in scope.yaml AND the host
    holds the person's own-card claim (core.own_card). Anything else -- shared, unset, a scope that
    cannot be read (also a problem of the count), a claim that cannot be judged -- is a shared host,
    as the controller reads any doubt (core.loop.gpu_series.device_policy). So at level full the
    budget is always checked: off the own card each series the person approved raises it by one,
    and is counted as one, so a scope read wrongly never hides an action. The live scope is read,
    not the frozen one: a person's answer recorded after the freeze must not turn the check off."""
    import yaml
    try:
        doc = yaml.safe_load((Path(root) / "scope.yaml").read_text(encoding="utf-8"))
    except (OSError, ValueError, yaml.YAMLError):
        return False
    shared = ((doc or {}).get("machine") or {}).get("shared") if isinstance(doc, dict) else None
    if shared is not False:
        return False
    from core import own_card
    try:
        mine, _ = own_card.person_claims(Path(root))
    except Exception:  # noqa: BLE001 -- the claim cannot be judged: not the person's own card
        return False
    return bool(mine)


def count(root: Path) -> Count:
    """Every person action of the project so far (for L1: since onboarding), and the level and card
    its budget is read for. A problem means the count cannot be vouched for."""
    root = Path(root)
    actions: list[Action] = []
    problems: list[str] = []
    for part in (_log_actions, _scope_actions):
        got, why = part(root)
        actions += got
        problems += why
    mode, why = _level(root)
    if why:
        problems.append(why)
    return Count(actions=actions, problems=problems, mode=mode, own_card=_own_card(root))


def summary(c: Count) -> str:
    if not c.readable:
        return ("person actions: UNKNOWN -- the count cannot be read, so no number is printed:\n"
                + "\n".join(f"  {p}" for p in c.problems))
    n = len(c.counted)
    limit = c.limit()
    if limit is None:
        verdict = "not checked by the core"
    elif n > limit:
        verdict = f"OVER the budget by {n - limit}"
    else:
        verdict = f"within the budget of {limit}"
    lines = [f"person actions: {n} -- {verdict}. Budget ({AUDIT}, section 6): {c.row()}"]
    lines += [f"  {i}. {a.line()}" for i, a in enumerate(c.counted, 1)]
    lines += [f"  -  {a.line()}" for a in c.actions if not a.counted]
    lines.append("  Not seen by the count: a command that records nothing (a run with --gpu-approved), host setup "
                 "made once per host (the own-card claim), an answer the agent did not record.")
    return "\n".join(lines)


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(prog="core.attention",
                                     description="count the person's actions against the attention budget")
    sub = parser.add_subparsers(dest="cmd", required=True)
    show = sub.add_parser("show", help="print the count, each action, and the budget")
    show.add_argument("--root", type=Path, required=True)
    show.add_argument("--json", action="store_true", help="the count as JSON")
    args = parser.parse_args(argv)
    c = count(args.root)
    if args.json:
        print(json.dumps({"count": len(c.counted) if c.readable else None, "limit": c.limit(),
                          "mode": c.mode, "own_card": c.own_card, "problems": c.problems,
                          "actions": [a.__dict__ for a in c.actions]}, sort_keys=True))
    else:
        print(summary(c))
    if not c.readable:
        return 2
    return 1 if c.over() else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
