"""The port-level proposal: the level answers put to the person as ONE question.

F7 of docs/audits/2026-12-14-attention-budget.md: in L2/L3 onboarding the agent proposes the
whole answer set of the level fields, each value with a one-line reason, and the person accepts
it with one answer or changes single values. Two commands, under core.scope:

    python3.10 -I bin/aec core.scope propose ROOT [--set FIELD VALUE WHY ...]
    python3.10 -I bin/aec core.scope accept ROOT --words WORDS

`propose` prints the item: every level field that is not yet the person's, as
`FIELD = VALUE: reason`, under one question, then the own card as a fact, then the one `accept`
command a "yes" runs. It records the proposal in notes/level-proposal.json and writes no answer to
scope.yaml: the budget is a spend field, written only from the person's answer. When every level
field is the person's already, it puts no question and records nothing. The values:

    optimization.level         no default: the agent's --set with its reason; a level the person
                               already gave is not proposed again, the rest follows it
    optimization.attempt       always
    optimization.budget        per level up to the target: L2 8 h and 6 tries, L3 24 h and 10
    optimization.go_threshold  the drafted value (core.scope draft), or its default
    levels.<L>.restart_policy  per level up to the target: manual (core.level_restart; on_repin also
                               starts the open level's try set anew on the person's re-pin)
    levels.<L>.max_restarts    per level up to the target: 2, manual and automatic restarts together

The restart policy is reserved to the person (core.delegation.RESERVED_FIELDS): its default is shown,
never chosen by the agent, so --set refuses it; the person's yes writes it as theirs, and the person
changes it with `core.scope set ... --source 'person: ...'`.

The own card is no proposed value (D1, row feat/own-card-all-gates). What waives the GPU series on
a card is the person's own-card claim, a root-owned host file the agent cannot write
(core.own_card), together with machine.shared false. The proposal reads the claim and reports a
fact for each target's card: a claim for this run's person naming that card, yes or no.

propose is run by the agent with no GPU yes, and a card's UUID is read through
core.loop.gpu_series.identity, an UNMASKED rocminfo that opens every card of the host. So it reads
a card only where gpu_series._card_policy would, in its order: the scope says the host is the
project's alone (no device_policy refusal, machine.shared false, the person's answer), THEN the
person holds a claim on this host. Else it reads no card, says why, and mirrors false; with no
claim it names `core.own_card check --device-uuid U`, which builds the sudo line from the UUID the
person reads. Where it does read, run it before any series holds the card: on no (a claim for
another card) it prints the one sudo command for the card it read
(core.own_card.install_command) and says the GPU series are asked on it until the claim exists.

machine.own_local_card is kept only as a MIRROR of that fact, and `propose` writes it, with or
without a question: a fact read from the host (core.own_card.person_claims and match, every trust
check applied), no answer, so it needs no yes. Its source is `probe: core.own_card: ...`, outside
`provisional:` (Project.mirror), so an L2/L3 scope is complete without asking for it. It never
replaces the person's own answer. No gate reads it: a stale or wrong mirror changes nothing, the
gates read the claim file each time. It is never proposed, and --set refuses it.

With L1 only the level is proposed (core.scope.LEVEL_EXEMPT); the own card is reported all the
same, as the claim waives the series at L1 too. A field the defaults item already put to the
person (core.scope defaults) is left out, and the defaults item leaves out what a proposal put,
so no value is asked twice.

`--set FIELD VALUE WHY` replaces the proposal of one field with the agent's own value (read as
YAML) and its one-line reason. A field the person answered is refused: only the person changes it.

`accept` writes each recorded value with the source `person: accepted proposal ("WORDS")`,
WORDS being the person's answer quoted. A field the person answered after the
proposal (`core.scope set ... --source 'person: ...'`) is kept as theirs: that is how the person
changes single values. It refuses when no proposal was put, when it was accepted already, and
when the person's level is not the one the proposal was made for (propose again: the budget
follows the level).

Exit codes: 0 done; 2 refused, nothing written.
"""
from __future__ import annotations

import copy
import datetime
import json
import sys
from pathlib import Path

import yaml

from core import scope as sc
from core import scope_draft as sd
from core.scope_draft import DraftError

PROPOSAL = Path("notes") / "level-proposal.json"
ACCEPTED = "person: accepted proposal"
LEVEL = sc.LEVEL_FIELD
OWN_CARD = "machine.own_local_card"
MIRROR_SOURCE = sd.MIRROR_SOURCE
ORDER = (LEVEL, "optimization.attempt", "optimization.budget", "optimization.go_threshold")
# The level restart policy (core.level_restart): reserved to the person, so the agent never --sets it;
# the proposal shows the defaults, per level up to the target, for the person's yes.
RESTART = sc.RESTART_FIELDS
RESTART_DEFAULT = {"restart_policy": "manual", "max_restarts": 2}
LEVELS = ("L1", "L2", "L3")
BUDGET = {"L2": {"hours": 8, "attempts": 6}, "L3": {"hours": 24, "attempts": 10}}

ATTEMPT_WHY = ("every level up to the target is tried whatever its forecast says, so the gain is measured, "
               "not guessed; the forecast is still registered (by_forecast skips a no-go level)")
BUDGET_WHY = ("per level, the summed try time in hours and the number of tries: L2 a working day of launch "
              "and runtime tuning, L3 longer, as each code change takes longer to write and judge; a level "
              "that runs out closes with what it kept")
RESTART_WHY = {
    "restart_policy": ("manual: the level's try set starts anew only when you say so (core.milestone restart); "
                       "on_repin would also start it anew when you re-pin the core to a new commit"),
    "max_restarts": "restarts of the level that count, manual and automatic together",
}
RESTART_SET = ("{field}: the level restart policy is the person's only; the proposal shows its default, and the "
               "person changes it with core.scope set --source 'person: ...'")
OWN_CARD_SET = (f"{OWN_CARD}: no gate reads it, so it is no answer to propose; the person's own-card claim "
                f"(core.own_card, a root-owned host file) is what waives the GPU series, and propose mirrors "
                f"that claim into it")


def _now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")


def _persons(project: sd.Project, field: str) -> bool:
    """Whether `field` holds the person's answer: a value whose recorded source is the person's,
    or a value with no source recorded (the core counts it as the person's, as `list` shows it)."""
    if project.is_unanswered(field):
        return False
    given = project.answered.get(field, "")
    return given in (None, "") or sd._persons(given)


def _why(field: str, why) -> str:
    if not isinstance(why, str) or not why.strip() or "\n" in why or "\r" in why:
        raise DraftError(f"{field}: the reason is one line of text")
    return why.strip()


def _overrides(project: sd.Project, sets) -> dict[str, tuple[object, str]]:
    out: dict[str, tuple[object, str]] = {}
    for field, raw, why in sets or []:
        if field == OWN_CARD:
            raise DraftError(OWN_CARD_SET)
        if field in RESTART:
            raise DraftError(RESTART_SET.format(field=field))
        if field not in ORDER:
            raise DraftError(f"{field}: not a level field; --set takes {', '.join(ORDER)}")
        if field in out:
            raise DraftError(f"{field}: --set given twice")
        why = _why(field, why)
        try:
            value = yaml.safe_load(raw)
        except yaml.YAMLError:
            raise DraftError(f"{field}: the value is not YAML") from None
        if _persons(project, field):
            raise DraftError(f"{field}: the person answered it ({sd._flow(project.value(field))}); "
                             f"drop --set for it, only the person changes it")
        out[field] = (value, why)
    return out


def _threshold(project: sd.Project) -> tuple[object, str]:
    value, source = sd.DEFAULTS["optimization.go_threshold"]
    default_why = source.split(":", 1)[1].strip()
    if project.is_unanswered("optimization.go_threshold"):
        return value, default_why
    current = project.value("optimization.go_threshold")
    if current == value:
        return current, default_why
    return current, f"as drafted ({project.answered.get('optimization.go_threshold')})"


def _restart_fields(level: str) -> list[str]:
    """The restart policy fields of each level from L2 up to `level` (none at L1)."""
    return [f for f in RESTART if f.split(".")[1] <= level] if level != "L1" else []


def _default(project: sd.Project, field: str, level: str) -> tuple[object, str]:
    if field in RESTART:
        key = field.rsplit(".", 1)[1]
        return RESTART_DEFAULT[key], RESTART_WHY[key]
    if field == "optimization.attempt":
        return "always", ATTEMPT_WHY
    if field == "optimization.budget":
        return {k: dict(v) for k, v in BUDGET.items() if k <= level}, BUDGET_WHY
    return _threshold(project)


# --- the own card: a fact read from the host's claim, never a value proposed -----------------------

def _not_dedicated(root: Path, project: sd.Project) -> str | None:
    """Why the scope keeps this host's cards unread, in gpu_series._card_policy's order: its
    device_policy refuses, or says the host is shared; and here also when the false is not the
    person's own answer. None when the scope says the host is the project's alone."""
    from core.loop import gpu_series
    shared, refusal = gpu_series.device_policy(Path(root))
    if refusal:
        return refusal
    now = project.value("machine.shared")
    if shared or not (_persons(project, "machine.shared") and now is False):
        return (f"a claim counts only on a host the project has to itself: machine.shared false, the person's "
                f"answer (now {sd._flow(now)}, {project.answered.get('machine.shared') or 'unanswered'})")
    return None


def _claim_howto(root: Path, name, no_name) -> list[str]:
    """How the person claims a card that propose did not read: the UUID comes from the person's own
    read, and core.own_card check builds the sudo line from it."""
    from core import own_card
    if name is None:
        return [f"    no claim command: {no_name}"]
    return [f"    to claim a card for {name}, the person reads its UUID themselves (rocminfo's Uuid line, "
            f"GPU- and hex digits) and runs, with U that UUID:",
            f"    python3.10 -I CORE/bin/aec core.own_card check --root {root} --device-uuid U",
            f"    it prints the one sudo line that writes the claim (it replaces {own_card.SYSTEM_CLAIMS})"]


def card_fact(root: Path, project: sd.Project) -> dict:
    """{"own", "source", "lines"}: whether the person's own-card claim names a card of the scope's
    targets on this host, the mirror's source, and the lines that say so. Reads the claim through
    core.own_card (every trust check), and each target's card UUID through gpu_series.identity.

    propose is the agent's command, run with no GPU yes, and identity is an UNMASKED rocminfo that
    opens every card of the host. So a card is read only where gpu_series._card_policy reads one,
    in its order: the scope says the host is the project's alone (_not_dedicated), THEN the person
    holds a claim on this host. Else no card is read, the mirror is false, and the lines say why;
    the claim's sudo line is then built from the UUID the person reads (_claim_howto)."""
    from core import own_card
    from core.loop import gpu_series

    root = Path(root)
    name, no_name = own_card.person(root)
    blocked = _not_dedicated(root, project)
    if blocked:
        return {"own": False, "source": f"{MIRROR_SOURCE}: no card read, the host is not the project's alone",
                "lines": [f"  no card is read on this host: {blocked}; the GPU series are asked on every card"]}
    mine, no_claim = own_card.person_claims(root)
    if not mine:
        return {"own": False, "source": f"{MIRROR_SOURCE}: no card read, no claim held",
                "lines": [f"  no card is read on this host: no own-card claim counts ({no_claim}); the GPU series "
                          f"are asked on every card until the claim exists"] + _claim_howto(root, name, no_name)}
    targets = project.value("targets")
    targets = [t for t in targets if isinstance(t, str)] if isinstance(targets, list) else []
    lines, owned, facts = [], [], []
    if not targets:
        lines.append(f"  no target is named yet (targets), so no card was read; the host claims "
                     f"{', '.join(c.uuid for c in mine)} for {name}")
        facts.append("no target named")
    # The host is the project's alone and the person holds a claim: the read _card_policy makes too.
    for target in targets:
        try:
            uuid = gpu_series.identity(target)
        except Exception as exc:  # noqa: BLE001 -- a card absent from this host is no claim's
            uuid, unread = None, f"{type(exc).__name__}: {exc}"
        else:
            unread = "the target layer reads no UUID"
        if not isinstance(uuid, str) or not uuid:
            lines.append(f"  {target}: the card is not read on this host ({unread}), so no claim names it here")
            facts.append(f"{target} not read")
            continue
        claim, why = own_card.match(mine, uuid)
        if claim is not None:
            owned.append(uuid)
            lines.append(f"  {target}: yes: {uuid} is {claim.user}'s ({claim.source}); no GPU series is asked "
                         f"on it")
            facts.append(f"{target} {uuid} claimed")
            continue
        lines.append(f"  {target}: no: {why}; the GPU series are asked on {uuid} until the claim exists")
        facts.append(f"{target} {uuid} not claimed")
        if name is None:
            lines.append(f"    no claim command: {no_name}")
            continue
        try:
            command = own_card.install_command(uuid, name)
        except ValueError as exc:
            lines.append(f"    no claim command: {exc}")
            continue
        lines.append(f"    to claim it for {name}, the person runs once on this host (it replaces "
                     f"{own_card.SYSTEM_CLAIMS}):")
        lines.append(f"    {command}")
    own = bool(targets) and len(owned) == len(targets)    # every target's card claimed
    return {"own": own, "source": f"{MIRROR_SOURCE}: " + "; ".join(facts), "lines": lines}


def build(root: Path, sets=None) -> tuple[str, list[dict], dict]:
    """(the item, its entries, the own-card fact): every level field not yet the person's, with
    its value and reason. Writes nothing."""
    project = sd.Project(root)
    overrides = _overrides(project, sets)
    persons_level = _persons(project, LEVEL)
    if persons_level:
        level = project.value(LEVEL)
    elif LEVEL in overrides:
        level = overrides[LEVEL][0]
    else:
        raise DraftError(f"{LEVEL}: it has no default; propose one with --set {LEVEL} L2 'why', "
                         f"or write the person's answer first")
    if level not in LEVELS:
        raise DraftError(f"{LEVEL}: {level!r} is not one of {', '.join(LEVELS)}")
    if level == "L1":
        extra = [f for f in overrides if f != LEVEL]
        if extra:
            raise DraftError(f"L1 needs no {', '.join(extra)} (core.scope.LEVEL_EXEMPT); drop --set for it")
    put_before = set(sd.defaults_asked(root)) & set(project.provisional)
    entries = []
    for field in (*ORDER, *_restart_fields(level)):
        if _persons(project, field):
            continue
        if field in overrides:
            value, why = overrides[field]
        elif level == "L1" or field in put_before:
            continue
        else:
            value, why = _default(project, field, level)
        entries.append({"field": field, "value": value, "why": why})
    _validate(project, entries, level)
    card = card_fact(root, project)
    if entries:
        head = f"Proposed answers for the port level {level}" + (" (your answer)" if persons_level else "")
        lines = [f"{head}; reply 'yes' to accept them all, or name the ones to change."]
        lines += [f"  {e['field']} = {sd._flow(e['value'])}: {e['why']}" for e in entries]
    else:
        lines = [f"No level answer is left to propose for {level}: each is the person's; nothing to ask."]
    lines.append("Own card, a fact read from the host's claim (core.own_card), not a question:")
    lines += card["lines"]
    if not _persons(project, OWN_CARD):
        lines.append(f"  {OWN_CARD} mirrors it ({sd._flow(card['own'])}), written now; no gate reads that field")
    if entries:
        lines.append("On 'yes' (with the person's words quoted): python3.10 -I CORE/bin/aec core.scope accept "
                     f"{root} --words '<their words>'")
    return "\n".join(lines), entries, card


def _validate(project: sd.Project, entries: list[dict], level: str) -> None:
    trial = copy.deepcopy(project.scope)
    for e in entries:
        if sc._unanswered(e["field"], e["value"]):
            raise DraftError(f"{e['field']}: {e['value']!r} is no answer")
        sd._put(trial, e["field"], e["value"])
    try:
        sc.missing_in(trial)
    except sc.ScopeError as exc:
        raise DraftError(str(exc)) from None
    budget = next((e["value"] for e in entries if e["field"] == "optimization.budget"), None)
    if budget is not None and level != "L1":
        lacking = [k for k in BUDGET if k <= level and k not in budget]
        if lacking:
            raise DraftError(f"optimization.budget: names no {', '.join(lacking)}; the level {level} needs a "
                             f"budget for each level from L2 up")


def propose(root: Path, sets=None) -> tuple[str, list[dict], dict]:
    """build(), write the own card's mirror unless the person answered it, and, when something is
    left for the person's yes, record the proposal."""
    text, entries, card = build(root, sets)
    project = sd.Project(root)
    if not _persons(project, OWN_CARD):
        project.mirror(OWN_CARD, card["own"], card["source"])
        project.save()
    if entries:
        level = next((e["value"] for e in entries if e["field"] == LEVEL), None) or project.value(LEVEL)
        path = Path(root) / PROPOSAL
        path.parent.mkdir(parents=True, exist_ok=True)
        sd._write(path, json.dumps({"at": _now(), "level": level, "entries": entries, "accepted": None},
                                   indent=2, ensure_ascii=False) + "\n")
    return text, entries, card


def _record(root: Path) -> dict:
    path = Path(root) / PROPOSAL
    if not path.exists():
        raise DraftError("no proposal was put: run core.scope propose and put its item to the person first")
    try:
        rec = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        raise DraftError(f"{PROPOSAL}: cannot be read; propose again") from None
    entries = rec.get("entries") if isinstance(rec, dict) else None
    if not (isinstance(entries, list) and entries and rec.get("level") in LEVELS
            and all(isinstance(e, dict) and e.get("field") in (*ORDER, *RESTART) and "value" in e
                    for e in entries)):
        raise DraftError(f"{PROPOSAL}: not a proposal; propose again")
    return rec


def proposed_fields(root: Path) -> list[str]:
    """The fields of a recorded proposal not yet accepted; [] when none was put or it cannot be read."""
    try:
        rec = _record(root)
    except DraftError:
        return []
    return [] if rec.get("accepted") else [e["field"] for e in rec["entries"]]


def accept(root: Path, words: str) -> tuple[list[str], list[str]]:
    """The person accepted the recorded proposal: write each value with the accepted-proposal source,
    keeping a field the person answered since. Returns (written, kept)."""
    if not isinstance(words, str) or not words.strip() or "\n" in words or "\r" in words:
        raise DraftError("--words: the person's answer, quoted, on one line")
    rec = _record(root)
    if rec.get("accepted"):
        raise DraftError(f"the proposal of {rec.get('at')} was accepted already; propose again for a new one")
    project = sd.Project(root)
    if _persons(project, LEVEL) and project.value(LEVEL) != rec["level"]:
        raise DraftError(f"{LEVEL} is now {project.value(LEVEL)} (the person's), the proposal was made for "
                         f"{rec['level']}: propose again, the budget follows the level")
    source = f'{ACCEPTED} ("{words.strip()}")'
    written, kept = [], []
    for e in rec["entries"]:
        if _persons(project, e["field"]):
            kept.append(e["field"])
            continue
        project.put(e["field"], e["value"], source)
        written.append(e["field"])
    project.save()
    rec["accepted"] = {"at": _now(), "words": words.strip(), "written": written, "kept": kept}
    sd._write(Path(root) / PROPOSAL, json.dumps(rec, indent=2, ensure_ascii=False) + "\n")
    return written, kept


# ------------------------------------------------------------------- CLI

def add_parsers(sub) -> None:
    p = sub.add_parser("propose", help="the level answers as one proposal, each value with its reason (F7)")
    p.add_argument("root", type=Path)
    p.add_argument("--set", nargs=3, action="append", default=[], metavar=("FIELD", "VALUE", "WHY"),
                   help="the agent's own value for one level field, with its one-line reason")
    a = sub.add_parser("accept", help="the person accepted the proposal: write it as their answer")
    a.add_argument("root", type=Path)
    a.add_argument("--words", required=True, help="the person's answer, quoted")


def run(args) -> int:
    try:
        if args.cmd == "propose":
            text, entries, _ = propose(args.root, args.set)
            print(text)
            return 0
        written, kept = accept(args.root, args.words)
        print(f"scope: the person accepted the proposal: {len(written)} value(s) written")
        for field in written:
            print(f"  {field}")
        for field in kept:
            print(f"  kept, the person's own answer: {field}")
        return 0
    except DraftError as exc:
        print(f"scope: refused: {exc}", file=sys.stderr)
        return 2
