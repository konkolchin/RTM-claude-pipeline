"""The GPU on a shared host when the person may be away: an announcement, their answer, and the clock.

The owner's rule (2026-12-02, refined the same day). Beside a series the person approves
(core.loop.gpu_series approve), the agent may ANNOUNCE a series it means to run:

  * the announcement is one line the agent writes to evidence/gpu_announcements.jsonl: the target,
    its device UUID, the gates, the passes and minutes asked for, the freeze, the processes it saw
    on the card, and the moment, `at`. Its text is what the agent sends the person, in ONE message;
  * the person answers it (`answer`, a RESERVED decision, question answer_gpu_announcement, so the
    agent's own name is refused and, where the trust root requires it, the line is signed):
      wait   wait until the colleagues' work is done, then run. The agent checks every
             POLL_MINUTES (10) whether the card is free -- a recurring check (`status` names the
             next one, `wait` sleeps between checks), never a busy loop -- and starts once it is;
      force  stop the colleagues' jobs by force. The agent says it does NOT recommend it. Only
             this answer, naming the pids, unlocks `force-stop`, which sends SIGTERM to exactly
             those pids while they still hold the card, and nothing else. It is the person's
             decision, under their name and responsibility; no level lets the agent force;
      deny   do not run it.
  * with NO answer, at the delegation level `full` only, once WAIT_MINUTES (30) have passed since
    `at`: the series runs with what is available, NON-destructively -- alongside any other
    process on the card, which is never signalled, stopped or waited out. At `partial` and
    `control` no answer means no run: the person's yes is a `wait` answer or an approved series.

state() is the one rule, with the clock and the card's holders passed in, so the 10-minute poll
and the 30-minute fallback are tested with an injected clock. cover() applies it for the
controller and the replay (through core.loop.gpu_series.cover), counting each pass in the same
evidence/gpu_series_passes.jsonl under the announcement's id; core.decisions.effects judges
those passes with audit_why().

    python3.10 -I CORE/bin/aec core.loop.gpu_announce announce --target T --gates G1,G2
                    [--passes N] [--minutes M] [--device-uuid U] [--root R]
    python3.10 -I CORE/bin/aec core.loop.gpu_announce answer --id ID --choice wait|force|deny
                    --decided-by NAME [--pids P1,P2] [--root R]          (the person's)
    python3.10 -I CORE/bin/aec core.loop.gpu_announce status --id ID [--root R]
    python3.10 -I CORE/bin/aec core.loop.gpu_announce wait --id ID [--hours H] [--root R]
    python3.10 -I CORE/bin/aec core.loop.gpu_announce force-stop --id ID [--root R]

Exit: 0 done (status: the series may run now); 1 status or wait: not now (the reason and the next
check on stdout); 2 refused (the reason on stderr).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import signal
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

QUESTION = "answer_gpu_announcement"
LOG = "gpu_announcements.jsonl"   # in the project's evidence/, beside the decision log
WAIT_MINUTES = 30
POLL_MINUTES = 10
CHOICES = ("wait", "force", "deny")
PREFIX = "ann-"
DEFAULT_PASSES, DEFAULT_MINUTES = 5, 60


class AnnounceError(ValueError):
    """An announcement, an answer or a force-stop is refused: the reason names why."""


@dataclass(frozen=True)
class State:
    action: str                 # run | alongside | wait | force | stop
    why: str
    next_check: datetime | None = None
    pids: tuple[int, ...] = ()  # for force: the pids the person named that still hold the card


def _now() -> datetime:
    return datetime.now(timezone.utc).replace(microsecond=0)


def _evidence(root: Path, *, create: bool = False) -> Path:
    from core.evidence.write import confined_evidence_dir
    return confined_evidence_dir(Path(root), create=create)


def _pids(holders) -> list[int]:
    out = []
    for h in holders or []:
        pid = h.get("pid") if isinstance(h, dict) else h
        try:
            out.append(int(pid))
        except (TypeError, ValueError):
            continue
    return sorted(set(out))


def _holders_text(holders) -> str:
    return ", ".join(f"pid {h.get('pid')} {h.get('name', '')}".strip() if isinstance(h, dict) else str(h)
                     for h in holders) or "none"


# --- the announcement (the agent's) ---------------------------------------------------------------

def message(entry: dict) -> str:
    """The one message the agent sends the person for an announcement."""
    busy = entry.get("holders") or []
    head = (f"I will use the GPU {entry['device_uuid']} (target {entry['target']}) for up to {entry['max_passes']} "
            f"passes of {', '.join(entry['gates'])}, within {entry['minutes']} minutes. ")
    if busy:
        head += f"The card is busy with other users' work ({_holders_text(busy)}). "
    return (head + f"Answer within {WAIT_MINUTES} minutes (announcement {entry['id']}):\n"
            f"  1. wait: I check every {POLL_MINUTES} minutes and start once the card is free;\n"
            f"  2. force: stop those jobs by force -- I do NOT recommend it; it happens under your name and "
            f"responsibility, and only for the pids you name;\n"
            f"  3. deny: do not run it.\n"
            f"Without an answer, at the delegation level full, I start after {WAIT_MINUTES} minutes with what "
            f"the card can give alongside the others, and never stop or signal anyone's process. At partial "
            f"or control I wait for your answer.\n"
            f"To answer: python3.10 -I CORE/bin/aec core.loop.gpu_announce answer --id {entry['id']} "
            f"--choice wait|force|deny --decided-by <your name> [--pids P1,P2 for force]")


def announce(root: Path, *, target: str, device_uuid: str, gates, max_passes: int = DEFAULT_PASSES,
             minutes: int = DEFAULT_MINUTES, holders=(), now: datetime | None = None) -> dict:
    """Write one announcement; returns it with its id. Bounded as a series is (core.loop.gpu_series)."""
    from core.loop import gpu_series as G
    from core.evidence.write import open_in_dir
    if max_passes < 1 or minutes < 1:
        raise AnnounceError("an announced series needs at least one pass and one minute")
    if max_passes > G.MAX_PASSES or WAIT_MINUTES + minutes > G.MAX_MINUTES:
        raise AnnounceError(f"an announced series is at most {G.MAX_PASSES} passes and "
                            f"{G.MAX_MINUTES - WAIT_MINUTES} minutes (the core's ceiling less the "
                            f"{WAIT_MINUTES}-minute wait)")
    why = G.uuid_problem(device_uuid)
    if why:
        raise AnnounceError(why)
    gates = sorted({str(g).strip() for g in gates})
    if not gates or "" in gates:
        raise AnnounceError("an announcement names the gates that touch the card, with no empty entry")
    now = (now or _now()).astimezone(timezone.utc).replace(microsecond=0)
    body = {"kind": "announce", "at": now.isoformat(), "target": target, "device_uuid": device_uuid,
            "gates": gates, "max_passes": int(max_passes), "minutes": int(minutes),
            "expires_at": (now + timedelta(minutes=WAIT_MINUTES + int(minutes))).isoformat(),
            "freeze_commit": G.freeze_commit(root), "holders": list(holders or [])}
    body["id"] = PREFIX + hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()[:12]
    fd = open_in_dir(_evidence(root, create=True), LOG, os.O_WRONLY | os.O_APPEND | os.O_CREAT)
    with os.fdopen(fd, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(body, sort_keys=True) + "\n")
    return body


def _read(root: Path) -> tuple[list[dict], list[str]]:
    """(the log's objects, its lines that parse but are not objects, named). A torn line is skipped."""
    try:
        lines = (_evidence(root) / LOG).read_text(encoding="utf-8").splitlines()
    except OSError:
        return [], []
    out, problems = [], []
    for n, line in enumerate(lines, 1):
        try:
            entry = json.loads(line)
        except ValueError:
            continue
        if isinstance(entry, dict):
            out.append(entry)
        else:
            problems.append(f"line {n} of {LOG} is not an announcement ({type(entry).__name__})")
    return out, problems


def announcements(root: Path) -> list[dict]:
    return [e for e in _read(root)[0] if e.get("kind") == "announce" and str(e.get("id", "")).startswith(PREFIX)]


def find(root: Path, ann_id: str) -> dict | None:
    found = [e for e in announcements(root) if e.get("id") == ann_id]
    return found[-1] if found else None


def latest(root: Path, target: str) -> dict | None:
    found = [e for e in announcements(root) if e.get("target") == target]
    return found[-1] if found else None


# --- the person's answer --------------------------------------------------------------------------

def answer(root: Path, ann_id: str, choice: str, decided_by: str, *, pids=(), now: datetime | None = None) -> dict:
    """Record the person's answer: a reserved decision, so the agent's name is refused, nothing written."""
    from core.loop import autonomy
    if choice not in CHOICES:
        raise AnnounceError(f"--choice {choice!r} is not one of {', '.join(CHOICES)}")
    if find(root, ann_id) is None:
        raise AnnounceError(f"no announcement {ann_id!r} in evidence/{LOG}")
    pids = _pids(pids)
    if choice == "force" and not pids:
        raise AnnounceError("force names the pids to stop (--pids): the person's decision covers those processes "
                            "and no other")
    if choice != "force" and pids:
        raise AnnounceError("--pids goes only with force")
    body = {"announcement": ann_id, "choice": choice}
    if pids:
        body["pids"] = pids
    rationale = {"wait": "wait until the card is free, then run",
                 "force": "the person stops the named jobs by force, under their responsibility "
                          "(the agent does not recommend it)",
                 "deny": "do not run the announced series"}[choice]
    return autonomy.record(QUESTION, json.dumps(body, sort_keys=True), rationale, decided_by,
                           log_path=_evidence(root, create=True) / autonomy.DECISION_LOG, at=now)


def answer_of(root: Path, ann_id: str, *, before: datetime | None = None, t=None) -> dict | None:
    """The person's last counting answer to `ann_id` ({choice, pids, decided_by, at}), or None.
    Lines by the agent's name, and, where signing is required, lines that do not verify, count for
    nothing; so does a line stamped after `before`."""
    from core import decisions
    from core.loop.autonomy import DECISION_LOG
    entries, _ = decisions.read_log(root, DECISION_LOG)
    best = None
    for e in entries:
        if e.get("question") != QUESTION:
            continue
        who = e.get("decided_by")
        if not isinstance(who, str) or who.strip().lower() in ("", "ai"):
            continue
        try:
            body = json.loads(e.get("answer"))
            at = datetime.fromisoformat(str(e.get("at")))
            if not isinstance(body, dict) or body.get("announcement") != ann_id or at.tzinfo is None:
                continue
            if body.get("choice") not in CHOICES:
                continue
        except (TypeError, ValueError):
            continue
        if before is not None and at > before:
            continue
        t = decisions.trust() if t is None else t
        if decisions.refusal(root, e, t=t):
            continue
        best = {"choice": body["choice"], "pids": tuple(_pids(body.get("pids"))), "decided_by": who,
                "at": at}
    return best


# --- the rule ---------------------------------------------------------------------------------------

def state(ann: dict, *, level: str | None, answered: dict | None, holders, now: datetime,
          freeze: str | None) -> State:
    """What to do about announcement `ann` at `now`, the card's foreign holders being `holders`
    (None: they cannot be observed). Pure: the clock, the level and the holders are passed in."""
    try:
        at = datetime.fromisoformat(str(ann["at"]))
        until = datetime.fromisoformat(str(ann["expires_at"]))
    except (KeyError, TypeError, ValueError):
        return State("stop", "the announcement's times cannot be read")
    if at > now:
        return State("stop", f"the announcement is stamped {ann['at']}, in the future: it covers nothing")
    if now >= until:
        return State("stop", f"the announcement expired at {ann['expires_at']}")
    if freeze != ann.get("freeze_commit"):
        return State("stop", "a new freeze exists since the announcement")
    if holders is None:
        return State("stop", "the card's processes cannot be observed on this host")
    busy = _pids(holders)
    poll = now + timedelta(minutes=POLL_MINUTES)
    choice = (answered or {}).get("choice")
    if choice == "deny":
        return State("stop", f"the person denied it ({answered['decided_by']})")
    if choice == "force":
        named = [p for p in busy if p in answered["pids"]]
        others = [p for p in busy if p not in answered["pids"]]
        if named:
            return State("force", f"the person ({answered['decided_by']}) decided to stop pids "
                                  f"{', '.join(map(str, named))} by force: run force-stop", pids=tuple(named))
        if others:
            return State("wait", f"the card is held by pids the person's force does not name "
                                 f"({', '.join(map(str, others))}); check again at {poll.isoformat()}", poll)
        return State("run", f"the card is free (the person answered force, {answered['decided_by']})")
    if choice == "wait":
        if busy:
            return State("wait", f"the person answered wait ({answered['decided_by']}); the card is busy "
                                 f"({_holders_text(holders)}); check again at {poll.isoformat()}", poll)
        return State("run", f"the card is free (the person answered wait, {answered['decided_by']})")
    deadline = at + timedelta(minutes=WAIT_MINUTES)
    if level != "full":
        return State("wait", f"no answer from the person, and the delegation level is {level}: their yes is "
                             f"needed; check again at {poll.isoformat()}", poll)
    if now < deadline:
        return State("wait", f"no answer yet; at the level full the series starts at {deadline.isoformat()} "
                             f"unless the person answers", min(deadline, poll))
    if busy:
        return State("alongside", f"no answer in {WAIT_MINUTES} minutes (level full): running alongside "
                                  f"{_holders_text(holders)}, none of which is signalled")
    return State("run", f"no answer in {WAIT_MINUTES} minutes (level full); the card is free")


def _level(root: Path) -> str | None:
    from core import autonomy
    try:
        return autonomy.current(root)["mode"]
    except autonomy.SwitchError:
        return None


def status(root: Path, ann_id: str, *, holders_fn=None, now: datetime | None = None,
           targets_dir: Path | None = None) -> State:
    from core.loop import gpu_series as G
    ann = find(root, ann_id)
    if ann is None:
        return State("stop", f"no announcement {ann_id!r}")
    now = now or _now()
    holders = (holders_fn or (lambda: G.foreign_holders(ann["target"], targets_dir)))()
    return state(ann, level=_level(root), answered=answer_of(root, ann_id, before=now), holders=holders,
                 now=now, freeze=G.freeze_commit(root))


def wait_free(root: Path, ann_id: str, *, now_fn=_now, sleep_fn=time.sleep, holders_fn=None,
              max_hours: float = 24, targets_dir: Path | None = None) -> State:
    """The recurring check: status every POLL_MINUTES (or sooner, at the 30-minute mark) until it is
    no longer `wait`, or `max_hours` passed. Sleeps between checks; never spins."""
    start = now_fn()
    while True:
        now = now_fn()
        st = status(root, ann_id, holders_fn=holders_fn, now=now, targets_dir=targets_dir)
        if st.action != "wait":
            return st
        if now - start >= timedelta(hours=max_hours):
            return State("stop", f"still waiting after {max_hours} hours: {st.why}")
        sleep_fn(max(60.0, (st.next_check - now).total_seconds()))


def force_stop(root: Path, ann_id: str, *, holders_fn=None, kill=None, now: datetime | None = None,
               targets_dir: Path | None = None) -> list[int]:
    """SIGTERM to the pids the person's recorded `force` answer names that hold the card now; nothing
    else, ever. Without that answer it raises, and no signal is sent."""
    from core.evidence.write import open_in_dir
    from core.loop import gpu_series as G
    ann = find(root, ann_id)
    if ann is None:
        raise AnnounceError(f"no announcement {ann_id!r}")
    now = now or _now()
    answered = answer_of(root, ann_id, before=now)
    if not answered or answered["choice"] != "force":
        raise AnnounceError(f"no recorded decision of the person to force announcement {ann_id}: nothing is "
                            f"signalled. Forcing is the person's alone ({QUESTION}, choice force, with --pids)")
    holders = (holders_fn or (lambda: G.foreign_holders(ann["target"], targets_dir)))()
    if holders is None:
        raise AnnounceError("the card's processes cannot be observed: nothing is signalled")
    chosen = [p for p in _pids(holders) if p in answered["pids"]]
    kill = os.kill if kill is None else kill   # read at the call: a witness can replace os.kill
    for pid in chosen:
        kill(pid, signal.SIGTERM)
    line = {"kind": "forced", "announcement": ann_id, "pids": chosen, "at": now.isoformat(),
            "decided_by": answered["decided_by"]}
    fd = open_in_dir(_evidence(root, create=True), LOG, os.O_WRONLY | os.O_APPEND | os.O_CREAT)
    with os.fdopen(fd, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(line, sort_keys=True) + "\n")
    return chosen


# --- the controller's cover, and the audit ----------------------------------------------------------

def cover(root: Path, *, target: str, gate_id: str, device_gates, recipe_hash: str,
          targets_dir: Path | None, active: dict) -> tuple[str | None, str]:
    """(why not, note) as core.loop.gpu_series.cover, for the latest announcement of `target`."""
    from core.loop import gpu_series as G
    key = ("announce", target)
    broken = _read(root)[1] + G.passes_problems(root)
    if broken:
        active.pop(key, None)
        return "no announcement is trusted while its log holds a line no core wrote: " + "; ".join(broken), ""
    ann = latest(root, target)
    if ann is None:
        return "no announcement for this target", ""
    current = active.get(key)
    now = _now()
    try:
        why = None
        if current is None:
            if G.identity(target, targets_dir) != ann.get("device_uuid"):
                why = f"the device is not the one announced ({ann.get('device_uuid')})"
            elif sorted(set(device_gates)) != list(ann.get("gates") or []):
                why = (f"the gates that touch the card ({', '.join(sorted(set(device_gates)))}) are not the ones "
                       f"announced ({', '.join(ann.get('gates') or [])})")
            elif G.used(root, SimpleNamespace(id=ann["id"])) >= int(ann.get("max_passes", 0)):
                why = f"the announced series is used up ({ann.get('max_passes')} passes)"
        if why is None and gate_id not in (ann.get("gates") or []):
            why = f"gate {gate_id} is not in the announced gate list"
        if why is None:
            st = status(root, ann["id"], now=now, targets_dir=targets_dir)
            if st.action not in ("run", "alongside"):
                why = f"announcement {ann['id']}: {st.why}"
    except Exception as exc:  # noqa: BLE001 -- the device cannot be read: nothing is covered
        why = f"the device cannot be read ({type(exc).__name__})"
    if why is not None:
        active.pop(key, None)
        return why, ""
    if current is not None:
        return None, ""
    number, previous = G.consume(root, SimpleNamespace(id=ann["id"]), recipe_hash=recipe_hash)
    active[key] = (ann, number)
    return None, (f"GPU announcement {ann['id']}: pass {number} of {ann['max_passes']} on {target}, "
                  f"until {ann['expires_at']} -- {st.why}")


def audit_why(root: Path, ann_id: str, at: datetime, used_passes: int, t=None) -> str | None:
    """Why a recorded pass under `ann_id` at `at` was not covered, or None. The holders of that moment
    are not on record, so this judges the rest of the rule: bounds, window, the person's answer, and
    the level full at that moment for a pass that had no answer."""
    from core import autonomy
    ann = find(root, ann_id)
    if ann is None:
        return f"no announcement {ann_id!r} in evidence/{LOG}"
    if used_passes >= int(ann.get("max_passes", 0)):
        return f"the announced series was used up ({ann.get('max_passes')} passes)"
    answered = answer_of(root, ann_id, before=at, t=t)
    level = autonomy.level_at(root, at, t)
    st = state(ann, level=level, answered=answered, holders=[], now=at, freeze=ann.get("freeze_commit"))
    return None if st.action in ("run", "alongside") else st.why


# --- the command line ----------------------------------------------------------------------------

def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(prog="core.loop.gpu_announce",
                                 description="announce a GPU series on a shared host, and the person's answer")
    sub = ap.add_subparsers(dest="command", required=True)
    a = sub.add_parser("announce", help="the agent: announce a series and print the message for the person")
    a.add_argument("--target", required=True)
    a.add_argument("--gates", required=True)
    a.add_argument("--passes", type=int, default=DEFAULT_PASSES)
    a.add_argument("--minutes", type=int, default=DEFAULT_MINUTES)
    a.add_argument("--device-uuid", default=None, help="default: read from the target layer (device_identity)")
    a.add_argument("--targets-dir", type=Path, default=None)
    w = sub.add_parser("answer", help="the person: wait, force or deny")
    w.add_argument("--id", required=True)
    w.add_argument("--choice", required=True, choices=CHOICES)
    w.add_argument("--decided-by", required=True)
    w.add_argument("--pids", default="")
    for name in ("status", "wait", "force-stop"):
        s = sub.add_parser(name)
        s.add_argument("--id", required=True)
        s.add_argument("--targets-dir", type=Path, default=None)
        if name == "wait":
            s.add_argument("--hours", type=float, default=24)
    for p in sub.choices.values():
        p.add_argument("--root", type=Path, default=None)
    args = ap.parse_args(argv)
    from core.loop import gpu_series as G
    from core.paths import project_root
    try:
        root = Path(args.root) if args.root else project_root()
        if args.command == "announce":
            uuid = args.device_uuid or G.identity(args.target, args.targets_dir)
            holders = G.foreign_holders(args.target, args.targets_dir) or []
            problems, _ = G.request_problems(root, target=args.target, gates=args.gates.split(","),
                                             device_uuid=uuid, targets_dir=args.targets_dir)
            if problems:
                raise AnnounceError("; ".join(problems))
            print(message(announce(root, target=args.target, device_uuid=uuid, gates=args.gates.split(","),
                                   max_passes=args.passes, minutes=args.minutes, holders=holders)))
            return 0
        if args.command == "answer":
            answer(root, args.id, args.choice, args.decided_by, pids=[p for p in args.pids.split(",") if p])
            print(f"recorded: {args.choice} for {args.id} by {args.decided_by}")
            return 0
        if args.command == "force-stop":
            print(f"SIGTERM sent to: {', '.join(map(str, force_stop(root, args.id, targets_dir=args.targets_dir))) or 'none'}")
            return 0
        st = (status(root, args.id, targets_dir=args.targets_dir) if args.command == "status"
              else wait_free(root, args.id, max_hours=args.hours, targets_dir=args.targets_dir))
        print(f"{st.action}: {st.why}" + (f" (next check {st.next_check.isoformat()})" if st.next_check else ""))
        return 0 if st.action in ("run", "alongside") else 1
    except (AnnounceError, ValueError, PermissionError, OSError) as exc:
        print(f"core.loop.gpu_announce: refused: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
