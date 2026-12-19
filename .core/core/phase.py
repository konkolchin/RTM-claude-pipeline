"""Which phase an enablement project is in, and which playbook to follow: read-only.

    python3.10 -I CORE/bin/aec core.phase [PROJECT] [--json]

A session that starts, or resumes after its context was cut, runs this first instead of
assuming it is onboarding. It asks the entry checks the playbooks already name, in the order
of the phases, and stops at the first one that does not hold:

  1. onboarding  while `core.scope check` would not exit 0      (core.scope.incomplete)
  2. intake      while `core.intake check` would not exit 0     (core.intake.check)
  3. adapt       while there is no freeze (no evidence/reference_freeze.json)
  4. port-loop   while the verdict has an open cell outside the delivery gates
                 (the selftest gate is in the ladder, so it is part of this phase)
     deliver     while only delivery cells are open
     remote-verification  when the verdict passed but only as a working claim (exit 5)
     handoff     when the verdict exits 0: the closing command is the replay
  5. tune        once L1 is closed (evidence/milestones/L1.json), while the scope's
     rewrite     optimization.level is above the highest closed level: tune when L2 is next,
                 rewrite when L3 is (core.levels.PHASE_OF), even when the verdict is stale
                 (a kept change moved the recipe hash); a current red reference cell, or a
                 verdict that cannot be computed, sends the project back to port-loop

The port levels (L1 the port, L2 tune, L3 rewrite) are compared in core.levels.LEVELS order.
Before L1 is closed the phase is the verdict's, and once port-loop is closed the why names
`core.milestone close --level L1`; with the level reached it is the verdict's again (deliver,
remote-verification, handoff). The why of tune and rewrite names the next command: the forecast
make and register while evidence/forecasts/<level>.json is missing; while it exists but does not
count as registered (core.levels.registered_forecast, what core.milestone try reads) that, and no
try; for a registered no-go under optimization.attempt by_forecast the not-attempted close, when
the current forecast rule made it (a no-go of an earlier rule skips no level: core.levels
earlier_rule); while scope.yaml leaves optimization.attempt unanswered, a [blocker] names it instead
of a try, since try refuses until then; else core.milestone try and close. Each close line carries
--root and --target, which close requires. A highest closed level that was not attempted is named
so, with its no-go forecast. A command this core does not have yet is named as such, never as one
to run. A milestone or a level that cannot be read is a [blocker] warning above the verdict's phase:
never an open or a closed level.

A freeze that exists but does not check out (`core.frozen check` not 0: not pushed, a stale
tracking ref, a detached HEAD, a moved refs/) does NOT send the project back to adapt: the
phase is the one the verdict gives, and the problems are printed above it as a [blocker]
warning. Also printed, whatever the phase: the PROVISIONAL answers still open in scope.yaml
(the person confirms each), the command that adds the root agent files when any is missing, and
a pinned core (core.lock) older than the contract this core describes: run from a newer core
checkout, `NEWCORE/bin/aec core.phase PROJECT` names what the pin lacks (playbooks/upgrade.md).
When ROCm is installed but /dev/kfd is not visible (core.probe_host.sandbox_gpu: the agent's
sandbox hides the GPU devices), that is printed too: a [blocker] when the phase runs on this
host's GPU next (adapt, port-loop, deliver, handoff, with verification.mode not remote or rented),
a plain warning otherwise. When the delegation level is full or partial but read unverified
(core.autonomy.read: a user namespace, the agent's own sandbox), LEVEL_UNVERIFIED says that every
confirmation acts as control here and how the person runs the agent outside its sandbox.

It never writes: the verdict is computed in memory (core.verdict.compute), not written to
evidence/verdict/. Optimize is optional and never detected; it starts on the human's word.

Exit 0: the phase is printed. Exit 2: there is no project here (from the core checkout: go to
the project directory, or pass it), or the arguments are wrong.
"""
from __future__ import annotations

import argparse
import importlib
import json
import os
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable

from core.paths import CORE_ROOT, ProjectNotFoundError, project_root, refuse_nested

PLAYBOOKS = {
    "onboarding": "playbooks/onboarding.md",
    "intake": "playbooks/intake.md",
    "adapt": "playbooks/adapt.md",
    "port-loop": "playbooks/port-loop.md",
    "deliver": "playbooks/deliver.md",
    "remote-verification": "playbooks/remote-verification.md",
    "handoff": "playbooks/handoff.md",
    "tune": "playbooks/tune.md",
    "rewrite": "playbooks/rewrite.md",
}
UPGRADE = "playbooks/upgrade.md"
# The contract an agent follows (AGENTS.md, the playbooks) changed after some projects were pinned.
# Each change it depends on is marked by a file of the pinned set: a project whose core.lock
# manifest lacks the file pins a core from before that change. Only the markers this core holds
# count, so a core never sends a project after a change it has not got itself. Cheap and offline:
# core.lock is read, never the network. The source is the core's changelog
# (contracts/core_changes.jsonl, core.follow_core): its entries with a marker are judged this way,
# and the others by git where this core is a checkout of its own that holds the pinned commit.
# These three are the changelog's first markers, kept so they count whatever the changelog says.
CONTRACT_MARKERS = (
    ("core/phase.py", "core.phase and the autonomy contract"),
    ("core/delegation.py", "the delegation levels full, partial and control"),
    ("core/choices.py", "the decision log core.choices"),
    ("core/milestone.py", "the port levels L2 and L3"),
)
# The phases whose next step runs on this host's GPU (the reference run, the gates, the replay,
# a level's tries).
GPU_PHASES = frozenset({"adapt", "port-loop", "deliver", "handoff", "tune", "rewrite"})
LEVEL_UNVERIFIED = ("the delegation level {mode} is read here unverified (this process runs in the agent's "
                    "sandbox, a user namespace): full and partial act as control for every confirmation, "
                    "and the GPU is hidden. For real delegation and GPU work the person runs the agent "
                    "outside its sandbox (Codex: --sandbox danger-full-access or "
                    "--dangerously-bypass-approvals-and-sandbox), ideally as a dedicated OS user "
                    "(docs/QUICKSTART.md, \"Running under Codex\")")
DELIVERY_GATES = frozenset({"delivery_structure", "delivery_isolated"})
# The phases that follow a closed port loop: from them, a project with no L1 milestone closes L1.
PORT_LOOP_CLOSED = frozenset({"deliver", "remote-verification", "handoff"})
AEC = "python3.10 -I .core/bin/aec"
EXIT_OK, EXIT_USAGE = 0, 2


@dataclass
class Phase:
    phase: str
    playbook: str
    project: str
    why: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


# Each check returns the problems that keep its phase open ([] = closed).


def _scope(root: Path) -> list[str]:
    from core import scope
    try:
        gaps, others = scope.incomplete(root)
    except scope.ScopeError as exc:
        return [f"scope malformed: {exc}"]
    return [f"{g}: unanswered" for g in gaps] + others


def _intake(root: Path) -> list[str]:
    from core import intake
    try:
        return intake.check(root)
    except intake.IntakeError as exc:
        return [f"intake malformed: {exc}"]


def _freeze_exists(root: Path) -> bool:
    from core import frozen
    path = frozen.artifact_path(root)
    return path.exists() or path.is_symlink()


def _provisional(root: Path) -> list[str]:
    from core import scope
    try:
        return scope.provisional(root)
    except scope.ScopeError:
        return []  # a malformed scope is onboarding's, and _scope says so


def _agent_files(root: Path) -> list[str]:
    """The root agent files that are absent. A dangling symlink is not absent: agent-files keeps
    it (init_project.occupied), so naming it here would warn for ever; _agent_links names it."""
    from core.init_project import AGENT_FILES, occupied
    return [f for f in AGENT_FILES if not occupied(root / f)]


def _agent_links(root: Path) -> list[str]:
    """The root agent files that are symlinks to nothing, as "NAME -> target"."""
    from core.init_project import AGENT_FILES
    out = []
    for f in AGENT_FILES:
        p = root / f
        if p.is_symlink() and not p.exists():
            try:
                target = os.readlink(p)
            except OSError:
                target = "?"
            out.append(f"{f} -> {target}")
    return out


def _agent_irregular(root: Path) -> list[str]:
    """The root agent files that are there but are not a regular file, followed through a link:
    a directory, a FIFO, a socket or a device, as "NAME (a directory)". agent-files keeps them
    (occupied) and an agent cannot read its instructions from them (O9). A dangling link is
    _agent_links'."""
    import stat
    from core.evidence.write import _kind
    from core.init_project import AGENT_FILES
    out = []
    for f in AGENT_FILES:
        try:
            st = os.stat(root / f)  # follows a link; stat never opens, so a FIFO cannot block it
        except OSError:
            continue  # absent or dangling: the other two checks say so
        if not stat.S_ISREG(st.st_mode):
            via = " through a link" if (root / f).is_symlink() else ""
            out.append(f"{f} ({_kind(st.st_mode)}{via})")
    return out


def _pin_predates(root: Path) -> list[str]:
    """The contract changes this core holds and the project's pinned core (core.lock) does not; the
    first item is the pinned commit. [] when the pin holds them all, or when core.lock cannot be read
    (core.frozen and the tripwire speak for a missing or broken lock)."""
    from core.init_project import LOCK_FILE
    try:
        lock = json.loads((root / LOCK_FILE).read_text(encoding="utf-8"))
        manifest, commit = lock["manifest"], str(lock.get("commit", "?"))
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return []
    if not isinstance(manifest, dict):
        return []
    missing = [what for rel, what in contract_markers() if (CORE_ROOT / rel).is_file() and rel not in manifest]
    missing += [what for what in _unheld_changes(commit) if what not in missing]
    return [commit[:12], *missing] if missing else []


def contract_markers() -> tuple[tuple[str, str], ...]:
    """(marker file, what changed): CONTRACT_MARKERS, then each marked entry of this core's changelog
    that names another file. An unreadable changelog leaves CONTRACT_MARKERS alone."""
    from core import follow_core
    entries, _ = follow_core.read_changelog(CORE_ROOT)
    known = {rel for rel, _ in CONTRACT_MARKERS}
    return CONTRACT_MARKERS + tuple((e["marker"], e["line"]) for e in entries
                                    if "marker" in e and e["marker"] not in known)


def _unheld_changes(commit: str) -> list[str]:
    """What this core's changelog entries WITHOUT a marker say, for each one the pinned `commit` does
    not hold: judged by git only where this core is a git checkout of its own that holds `commit`
    (a newer core checkout). [] elsewhere: from a pinned .core/, core.follow_core check says it,
    from the core's main."""
    from core import follow_core, frozen, gitenv
    if not follow_core._COMMIT.fullmatch(commit) or not frozen._is_checkout(CORE_ROOT):
        return []
    entries, _ = follow_core.read_changelog(CORE_ROOT)
    out = []
    try:
        if gitenv.run(CORE_ROOT, "cat-file", "-e", f"{commit}^{{commit}}", timeout=30).returncode:
            return []
        for e in entries:
            if "marker" not in e and gitenv.run(CORE_ROOT, "merge-base", "--is-ancestor", e["commit"], commit,
                                                timeout=30).returncode == 1:
                out.append(e["line"])
    except gitenv.GitError:
        return []
    return out


def _frozen(root: Path) -> list[str]:
    from core import frozen
    try:
        return frozen.assert_frozen(root)
    except frozen.FrozenError as exc:
        return [str(exc)]


def _verdict(root: Path) -> tuple[str, list[str], list[str]]:
    """(phase, why, back) from the verdict computed in memory. `back` holds what sends a project in
    tune or rewrite back to port-loop: the red reference cells (current by construction: a red
    artifact of a stale recipe is not_verified, never a failure), or the reason the verdict cannot
    be computed (it cannot show there is none)."""
    from core import verdict
    try:
        result = verdict.compute(root)
    except Exception as exc:  # noqa: BLE001 - an unreadable verdict is an open port loop, said as such
        why = [f"the verdict cannot be computed: {exc}"]
        return "port-loop", why, list(why)
    code = verdict.exit_code(result)
    if code == verdict.EXIT_OK:
        return "handoff", [f"verdict {result['verdict']} on the declared target"], []
    if code == verdict.EXIT_WORKING_CLAIM:
        return "remote-verification", [f"verdict {result['verdict']} is a working claim, not produced on the "
                                       f"declared target: reproduce it there"], []
    failures = result.get("failures", [])
    back = [f"{f['gate']}/{f['target']}: red" for f in failures if f.get("gate") == verdict.REFERENCE]
    open_cells = ([(f["gate"], f["target"], "red") for f in failures]
                  + [(n["gate"], n["target"], n.get("reason", "not verified"))
                     for n in result.get("not_verified", [])])
    why = [f"{g}/{t}: {r}" for g, t, r in open_cells] or [f"verdict {result['verdict']}"]
    if open_cells and all(g in DELIVERY_GATES for g, _, _ in open_cells):
        return "deliver", why, back
    return "port-loop", why, back


def _level_answers(root: Path) -> dict:
    """scope.level_answers of the scope the freeze recorded (core.scope.load_frozen, the one rule
    every level read follows; review 46 on r434). A scope that cannot be read, or one the freeze did
    not record, raises LevelError, which _level_phase reports as a blocker."""
    from core import levels, scope
    try:
        return scope.level_answers(scope.load_frozen(root))
    except scope.ScopeError as exc:
        raise levels.LevelError(str(exc)) from exc


def _level_wanted(root: Path) -> object:
    """The frozen scope's optimization.level; None when unanswered."""
    return _level_answers(root)["level"]


def _level_attempt(root: Path) -> object:
    """The frozen scope's optimization.attempt (always, by_forecast); None when unanswered."""
    return _level_answers(root)["attempt"]


def _level_closed(root: Path) -> str | None:
    from core import levels
    return levels.highest_closed(root)


def _milestone_status(root: Path, level: str) -> str:
    """How a closed level was closed: closed (by its tries), or not_attempted (a no-go forecast
    under optimization.attempt by_forecast; core.levels.closed checks that it cites one)."""
    from core import levels
    return levels.load(levels.milestone_path(root, level), "milestone.v1")["status"]


def _forecast_exists(root: Path, level: str) -> bool:
    from core import levels
    path = levels.forecast_path(root, level)
    return path.exists() or path.is_symlink()


def _forecast_registered(root: Path, level: str) -> dict:
    """The level's forecast as core.levels.registered_forecast verifies it (committed in HEAD, made
    by the rule or decided by a counted level_go): what core.milestone try reads. Raises LevelError
    when it does not count."""
    from core import levels
    return levels.registered_forecast(root, level)


def _portfolio_state(root: Path, level: str) -> str | None:
    """Where the level's idea portfolio stands (core.portfolio, L3 only): register, trial or
    selected; None below L3 or in a core without the portfolio. Files only: core.portfolio checks
    them (committed, of this forecast) when it runs."""
    if level != "L3":
        return None
    try:
        portfolio = importlib.import_module("core.portfolio")
    except Exception:  # noqa: BLE001 - not in this core, or broken: the try line as before
        return None
    if not portfolio.portfolio_path(root).is_file():
        return "register"
    return "selected" if portfolio.select_path(root).is_file() else "trial"


def _milestone_verbs(root: Path) -> frozenset[str]:
    """The core.milestone commands this core has: try (plan P8), close (P9); none before."""
    try:
        # Looked up by name (sys.modules first), not as the package's attribute, which a first
        # import fixes for good.
        milestone = importlib.import_module("core.milestone")
    except Exception:  # noqa: BLE001 - not yet in this core, or broken: then no verb is offered
        return frozenset()
    return frozenset(v for v, fn in (("try", "try_change"), ("close", "close"))
                     if callable(getattr(milestone, fn, None)))


# core.milestone close requires --root and --target. AEC runs from the project directory, so its
# root is "."; the target is the agent's to fill in, as for try.
CLOSE_ARGS = "--root . --target TARGET"
ATTEMPTS = ("always", "by_forecast")


def _command(verbs: frozenset[str], verb: str, args: str) -> str:
    line = f"`{AEC} core.milestone {verb} {args}`"
    if verb in verbs:
        return line
    return f"{line} (not yet in this core: plan P8/P9; do this step by hand as the playbook says)"


def _level_phase(root: Path, c: dict, phase: str, why: list[str], back: list[str],
                 warnings: list[str]) -> tuple[str, list[str]]:
    """The verdict's (phase, why), turned into tune or rewrite by the port levels (module doc)."""
    from core import levels
    try:
        hi = c["level_closed"](root)
        hi_status = c["milestone_status"](root, hi) if hi is not None else None
        # the level answers are read through the freeze, so only once a level is closed: before L1
        # they choose nothing, and a project before its freeze is no blocker
        wanted = c["level_wanted"](root) if hi is not None else None
        if wanted is not None and wanted not in levels.LEVELS:
            raise levels.LevelError(f"scope.yaml optimization.level: unknown level {wanted!r} "
                                    f"(one of {', '.join(levels.LEVELS)})")
        attempt = c["level_attempt"](root) if hi is not None else None
    except levels.LevelError as exc:
        warnings.append(f"[blocker] the port levels cannot be read ({exc}): fix this before you trust the "
                        f"phase; until then it is the verdict's, and no level counts as open or closed")
        return phase, why
    if hi is None:
        if phase in PORT_LOOP_CLOSED:
            verbs = c["milestone_verbs"](root)
            if "close" in verbs:
                why = [*why, f"the port loop is closed and L1 is not: close it with "
                             f"{_command(verbs, 'close', f'--level L1 {CLOSE_ARGS}')}"]
        return phase, why
    if back:
        return "port-loop", why
    if wanted is None or levels.LEVELS.index(wanted) <= levels.LEVELS.index(hi):
        return phase, why
    nxt = levels.LEVELS[levels.LEVELS.index(hi) + 1]
    how = (f", closed as not attempted on its no-go forecast (evidence/forecasts/{hi}.json)"
           if hi_status == "not_attempted" else "")
    out = [f"optimization.level is {wanted} and {hi} is the highest closed level{how}: {nxt} is next "
           f"(the verdict does not gate this phase; a red reference cell sends it back to port-loop)"]
    if not c["forecast_exists"](root, nxt):
        out.append(f"no forecast for {nxt} yet (evidence/forecasts/{nxt}.json): make it with "
                   f"`{AEC} core.forecast make --level {nxt} ...` and register it with "
                   f"`{AEC} core.forecast register --level {nxt} --file FORECAST.json`, committed before "
                   f"the first try")
        return levels.PHASE_OF[nxt], out + [f"open in the verdict: {w}" for w in why]
    try:
        fc = c["forecast_registered"](root, nxt)
    except levels.LevelError as exc:
        out.append(f"evidence/forecasts/{nxt}.json exists but does not count as a registered forecast "
                   f"({exc}): no try until it does; core.forecast register writes a forecast once, and it "
                   f"is committed before the first try, never edited")
        return levels.PHASE_OF[nxt], out + [f"open in the verdict: {w}" for w in why]
    decision = fc.get("decision")
    verbs = c["milestone_verbs"](root)
    # a no-go of an earlier forecast rule skips no level (core.levels refuses that close): it is tried
    earlier = levels.earlier_rule(fc) if decision != "go" and attempt == "by_forecast" else None
    if levels.skips(fc, attempt):   # the rule core.milestone try refuses by: the two agree
        out.append(f"the forecast for {nxt} is registered and says {decision}, and optimization.attempt is "
                   f"by_forecast: {nxt} is not attempted; record it with "
                   + _command(verbs, "close", f"--level {nxt} {CLOSE_ARGS} --not-attempted"))
    elif attempt not in ATTEMPTS:
        warnings.append(f"[blocker] scope.yaml optimization.attempt is {attempt!r}: no {nxt} try until the "
                        f"person answers always or by_forecast (core.milestone try refuses before then)")
        out.append(f"the forecast for {nxt} is registered and says {decision}, but optimization.attempt is "
                   f"unanswered: no try and no close until it is")
    else:
        head = (f"the forecast for {nxt} is registered and says {decision}"
                + (f", and optimization.attempt is {attempt}" if decision != "go" else "")
                + (f", but it was made under forecast rule {earlier}, and a no-go of an earlier rule "
                   f"skips no level, so {nxt} is attempted" if earlier is not None else ""))
        state = c["portfolio_state"](root, nxt)
        pf = f"{AEC} core.portfolio"
        if state == "register":
            out.append(f"{head}: before any try, write {nxt}'s idea portfolio (playbooks/rewrite.md): your own "
                       f"ideas from the profile the forecast is based on, and register it with "
                       f"`{pf} register --level {nxt} --file IDEAS.json`, committed before the first trial")
            return levels.PHASE_OF[nxt], out + [f"open in the verdict: {w}" for w in why]
        if state == "trial":
            out.append(f"{head}: trial each idea of the portfolio once, roughly, on the level's target with "
                       f"`{pf} trial --level {nxt} --idea ID --target TARGET (--patch P | --runtime R)`; "
                       f"then `{pf} select --level {nxt}`")
            return levels.PHASE_OF[nxt], out + [f"open in the verdict: {w}" for w in why]
        out.append(f"{head}"
                   + (" and the portfolio's selection is written (evidence/portfolio-select/L3.json): try each "
                      "selected idea" if state == "selected" else "")
                   + ": try one change at a time with "
                   + _command(verbs, "try", f"--level {nxt} --target TARGET (--patch P | --runtime R) "
                                            f"--reason TEXT"))
        if state == "selected":
            out.append(f"with two or more kept, report how they stack with `{pf} stack --level {nxt} "
                       f"--target TARGET` (it decides nothing)")
        out.append(f"when the tries are done, close the level with "
                   + _command(verbs, "close", f"--level {nxt} {CLOSE_ARGS}"))
    return levels.PHASE_OF[nxt], out + [f"open in the verdict: {w}" for w in why]


def _sandbox_gpu(root: Path) -> str | None:
    from core import probe_host
    return probe_host.sandbox_gpu()


def _level_unverified(root: Path) -> str | None:
    """The level as written when it is full or partial but read unverified (the agent's sandbox);
    None when it is verified, control, or cannot be read (core.autonomy says why elsewhere)."""
    from core import autonomy
    try:
        state = autonomy.read(root)
    except Exception:  # noqa: BLE001 -- a phase report never fails on the level; autonomy show says why
        return None
    mode = state.get("mode")
    if state.get("verified") is True or autonomy.gate_level(state) == mode:
        return None
    return mode


def _defaults_unasked(root: Path) -> list[str]:
    """At the levels full and partial (the level as written), the person-only PROVISIONAL defaults
    the one-batch item never named (core.scope defaults records what it put). [] at control, where
    the full onboarding asks each, and when the level or the scope cannot be read."""
    from core import autonomy, scope_draft
    try:
        if autonomy.read(root).get("mode") not in ("full", "partial"):
            return []
        asked = set(scope_draft.defaults_asked(root))
        return [f for f in scope_draft.person_defaults(root) if f not in asked]
    except Exception:  # noqa: BLE001 -- a phase report never fails here; scope check and autonomy show say why
        return []


def _gpu_elsewhere(root: Path) -> bool:
    """True when scope.yaml sends the GPU runs to another machine (verification.mode remote or
    rented): then a device hidden here blocks nothing."""
    from core import scope
    try:
        doc = scope.load(root)
    except scope.ScopeError:
        return False
    v = doc.get("verification") if isinstance(doc, dict) else None
    mode = v.get("mode") if isinstance(v, dict) else None
    return isinstance(mode, str) and mode.strip() in ("remote", "rented")


def _with_sandbox_gpu(phase: Phase, c: dict) -> Phase:
    message = c["sandbox_gpu"](Path(phase.project))
    if message:
        if phase.phase in GPU_PHASES and not c["gpu_elsewhere"](Path(phase.project)):
            message = f"[blocker] {message}; the next step of this phase runs on the GPU"
        phase.warnings.append(message)
    return phase


CHECKS: dict[str, Callable] = {"scope": _scope, "intake": _intake, "freeze_exists": _freeze_exists,
                               "frozen": _frozen, "verdict": _verdict, "provisional": _provisional,
                               "agent_files": _agent_files, "agent_links": _agent_links,
                               "agent_irregular": _agent_irregular,
                               "pin_predates": _pin_predates, "sandbox_gpu": _sandbox_gpu,
                               "gpu_elsewhere": _gpu_elsewhere, "level_unverified": _level_unverified,
                               "defaults_unasked": _defaults_unasked, "level_wanted": _level_wanted,
                               "level_closed": _level_closed, "forecast_exists": _forecast_exists,
                               "milestone_verbs": _milestone_verbs, "level_attempt": _level_attempt,
                               "milestone_status": _milestone_status,
                               "forecast_registered": _forecast_registered,
                               "portfolio_state": _portfolio_state}


def detect(root: Path, checks: dict[str, Callable] | None = None) -> Phase:
    """The phase of the project at `root`. `checks` replaces any of CHECKS (tests only)."""
    c = {**CHECKS, **(checks or {})}
    warnings = []
    old = c["pin_predates"](root)
    if old:
        warnings.append(f"this project's pinned core ({old[0]} in core.lock) predates {'; '.join(old[1:])}: "
                        f"the agent's contract changed under it. See \"Upgrading an existing project\" in "
                        f"{UPGRADE} of the core checkout ({CORE_ROOT / UPGRADE}); the first step, a re-pin, "
                        f"is the person's")
    unverified = c["level_unverified"](root)
    if unverified:
        warnings.append(LEVEL_UNVERIFIED.format(mode=unverified))
    missing = c["agent_files"](root)
    if missing:
        warnings.append(f"the project root lacks {', '.join(missing)}: add them with "
                        f"`python3.10 -I .core/bin/aec core.init_project agent-files --project .` (never overwrites)")
    dangling = c["agent_links"](root)
    if dangling:
        warnings.append(f"the project root has dangling symlink(s) {', '.join(dangling)}: the link points at "
                        f"nothing, and agent-files keeps any link, so this stays until you fix it: point the "
                        f"link at an existing file, or remove it and run "
                        f"`python3.10 -I .core/bin/aec core.init_project agent-files --project .`")
    irregular = c["agent_irregular"](root)
    if irregular:
        warnings.append(f"the project root has {', '.join(irregular)}: present but not a regular file, so an "
                        f"agent cannot read its instructions there, and agent-files keeps whatever is there: "
                        f"move it aside, then run "
                        f"`python3.10 -I .core/bin/aec core.init_project agent-files --project .`")
    open_ = c["provisional"](root)
    if open_:
        warnings.append(f"[gate] {len(open_)} PROVISIONAL answer(s) not yet confirmed by the person: "
                        f"{', '.join(open_)}; the freeze and the delivery refuse until each is confirmed")
    unasked = c["defaults_unasked"](root)
    if unasked:
        warnings.append(f"[gate] {len(unasked)} PROVISIONAL default(s) of the person's fields were never put to "
                        f"the person: {', '.join(unasked)}; at full and partial the first question batch after "
                        f"the level carries them as one item, confirmed by one 'yes' (core.scope defaults "
                        f"PROJECT prints it; playbooks/onboarding.md, step 3c)")
    for name, phase in (("scope", "onboarding"), ("intake", "intake")):
        problems = c[name](root)
        if problems:
            return _with_sandbox_gpu(Phase(phase, PLAYBOOKS[phase], str(root), list(problems), warnings),
                                     c)
    if not c["freeze_exists"](root):
        return _with_sandbox_gpu(Phase("adapt", PLAYBOOKS["adapt"], str(root),
                                       ["no freeze yet: evidence/reference_freeze.json does not exist"],
                                       warnings), c)
    problems = c["frozen"](root)
    if problems:
        warnings.append("[blocker] the freeze exists but does not check out (core.frozen check); fix this "
                        "before you trust a gate, do not freeze again: " + "; ".join(problems))
    phase, why, back = c["verdict"](root)
    phase, why = _level_phase(root, c, phase, list(why), list(back), warnings)
    return _with_sandbox_gpu(Phase(phase, PLAYBOOKS[phase], str(root), list(why), warnings), c)


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(prog="python3.10 -I CORE/bin/aec core.phase",
                                 description="print the phase of an enablement project and its playbook "
                                             "(read-only)")
    ap.add_argument("project", nargs="?", type=Path, default=None,
                    help="project directory (default: AEC_PROJECT_ROOT, else the nearest project.yaml above "
                         "the cwd)")
    ap.add_argument("--json", action="store_true", help="print one JSON object instead of text")
    try:
        args = ap.parse_args(argv)
    except SystemExit as exc:
        return EXIT_USAGE if exc.code else EXIT_OK
    try:
        if args.project is None:
            root = project_root()
        else:
            root = Path(args.project).resolve()
            if not (root / "project.yaml").is_file():
                raise ProjectNotFoundError(f"{root} holds no project.yaml")
            root = refuse_nested(root)
    except ProjectNotFoundError as exc:
        print(f"phase: no project -- {exc}\n"
              f"  In the core checkout? Work in the project directory instead (cd PROJECT), or pass it.\n"
              f"  No project yet? That is onboarding: {PLAYBOOKS['onboarding']}, step 2 creates it.",
              file=sys.stderr)
        return EXIT_USAGE
    found = detect(root)
    if args.json:
        print(json.dumps(asdict(found), indent=2, sort_keys=True))
        return EXIT_OK
    for w in found.warnings:
        print(f"warning: {w}")
    print(f"phase: {found.phase} -- follow {found.playbook} (in the pinned core: .core/{found.playbook})")
    print(f"project: {found.project}")
    for line in found.why[:20]:
        print(f"  {line}")
    if len(found.why) > 20:
        print(f"  ... and {len(found.why) - 20} more")
    return EXIT_OK


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
