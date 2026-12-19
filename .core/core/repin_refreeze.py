"""One command of the person's to bring a core fix into a project in flight (the owner's decision
of 2026-12-14): `core.init_project repin-and-refreeze`.

A re-pin after a freeze cost the person three commands: approve-repin, approve-refreeze (the
freeze records core_commit, and the gate preamble refuses a core.lock that differs from it) and a
new GPU series (the re-freeze moves refs_commit, which ends the live series). Run in the person's
shell, from their own core checkout, on a re-pin the agent STAGED (`core.init_project repin`),
this command makes the same decisions in order. Each binds exactly what it binds when recorded
alone, and is recorded only once what it binds exists:

  1. verify the staged .core/ against the commit core.lock names, re-derived from this checkout
     (init_project.staged_pin, as approve-repin does);
  2. record change_pinned_core for exactly that commit and digest;
  3. commit .core, core.lock and the decision log, as the person, through the project's own hooks
     (the pinned core's tripwire judges the commit, as it judges the agent's);
  4. record refreeze_reference for the CURRENT freeze (its refs_commit and sums_sha256);
  5. re-freeze (`core.frozen freeze --refreeze`), only when refs/ is byte-identical to the current
     freeze and nothing else the freeze binds against the verdict changed since it (a protected
     field or project key; with the core's own profiles, the checkout's must be the pin's).
     Otherwise it stops after step 3 and says what the person reviews first;
  6. with --renew-series, record a new GPU series for each target with a live one, bound to the
     NEW freeze: the live series' gates, device and peers, its remaining passes (or --max-passes),
     for --minutes. With no live series to copy it refuses before step 1 and names the plain
     approve command.

With --stage (r346: a frozen project is never staged by the agent without the person's standing
decision, since a staged pin stops every gate until the re-freeze), nothing may be staged yet: the
command first stages the checkout it runs from (core.init_project repin), then makes the steps.

Every refusal before step 2 records nothing. A failure later -- a refusal, a git error, ^C --
leaves each step already made valid on its own: the closing report names which were made, and
after step 4 whether refreeze_reference is left OPEN, with the commands that finish the re-freeze.
Run again after a stop, the command names what is still missing (the re-freeze, or the series).
Nothing is pushed: the push stays the agent's.

For a project whose .git is the person's own (the agent runs as the person's OS user): it commits
and re-freezes as the person. With the agent as its own OS user (core.agent_user) it refuses, and
the person records approve-repin and approve-refreeze while the agent commits and re-freezes.

CLI:

    python3.10 -I CORE/bin/aec core.init_project repin-and-refreeze --project P [--stage] \\
        --decided-by NAME --rationale TEXT [--renew-series [--max-passes N] [--minutes M]]

Exit 0: every step asked for was made. 1: stopped by rule after step 3 (the re-pin is recorded and
committed; the re-freeze waits for the person's review). 2: refused, or a step failed; the report
names the steps made. 130: interrupted (^C); the report names the steps made, as for 2.
"""
from __future__ import annotations

import argparse
import json
import shlex
import sys
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

PROG = "python3.10 -I CORE/bin/aec core.init_project repin-and-refreeze"
STEPS = ("verify the staged pin", "record change_pinned_core", "commit .core, core.lock and the decision log",
         "record refreeze_reference", "re-freeze", "renew the GPU series")
DECISION_LOG_REL = "evidence/autonomous_decisions.jsonl"
COMMIT_PATHS = (".core", "core.lock", DECISION_LOG_REL)
COMMIT_TIMEOUT = 600.0   # the pre-commit hook exports the pinned core and runs its tripwire
SEPARATE = ("the same decisions one by one (README, sections c to e): approve-repin, approve-refreeze and "
            "freeze --refreeze, then gpu_series approve. repin-and-refreeze is for a project whose .git is "
            "yours (the agent runs as your OS user), since it commits and re-freezes as you; with the agent as "
            "its own OS user (core.agent_user) you record approve-repin and approve-refreeze, the agent commits "
            "the re-pin and runs freeze --refreeze, then you approve the GPU series for the new freeze")
INTERRUPTED = 130   # ^C: 128 + SIGINT, as a shell reports it


class Cmd(str):
    """A command line the person pastes: printed alone on its line, never inside prose."""


class Refused(Exception):
    """Refused before anything was recorded; `lines` says why (a Cmd among them is a command to run)."""

    def __init__(self, message: str, lines=()):
        super().__init__(message)
        self.lines = list(lines)


@dataclass
class Report:
    renew: bool
    states: dict = field(default_factory=dict)

    def mark(self, n: int, state: str, detail: str = "") -> None:
        self.states[n] = (state, detail)

    def lines(self) -> list[str]:
        out = ["repin-and-refreeze: the steps"]
        for n, name in enumerate(STEPS, 1):
            if n == 6 and not self.renew:
                state, detail = "not asked", "no --renew-series"
            else:
                state, detail = self.states.get(n, ("not run", ""))
            out.append(f"  {n}. {name}: {state}" + (f" -- {detail}" if detail else ""))
        return out


def _git(project: Path, *args: str, timeout: float | None = None):
    from core import gitenv
    return gitenv.run(project, *args, timeout=timeout)


def _head(project: Path) -> str:
    proc = _git(project, "rev-parse", "-q", "--verify", "HEAD^{commit}")
    return proc.stdout.strip() if proc.returncode == 0 else ""


def _lock_commit_at(project: Path, rev: str) -> str | None:
    from core import gitenv
    try:
        data = gitenv.read_blob(project, rev, "core.lock")
        return str(json.loads(data)["commit"]) if data else None
    except (gitenv.ObjectError, gitenv.GitError, ValueError, KeyError, TypeError):
        return None


def _print(lines, stream) -> None:
    """Prose indented by two, each command alone on its line, indented by four."""
    for line in lines:
        if isinstance(line, Cmd):
            print(f"    {line}", file=stream)
        else:
            for part in str(line).splitlines():
                print(f"  {part}", file=stream)


def _aec() -> str:
    """This checkout's launcher: the person runs this command from their own core checkout, so the
    commands it prints name the same one, ready to paste."""
    from core.paths import CORE_ROOT
    return shlex.quote(str(CORE_ROOT / "bin" / "aec"))


def _checkout_commit() -> str | None:
    """The commit this core runs from, when it is a git checkout of the core of its own (--stage
    stages it, as core.init_project repin would); None otherwise."""
    from core import frozen
    from core.paths import CORE_ROOT
    if not frozen._is_checkout(CORE_ROOT):
        return None
    return _head(CORE_ROOT) or None


def _approve_command(project: Path, target: str = "TARGET", gates: str = "GATES", tdir: Path | None = None) -> Cmd:
    """gpu_series approve, with --targets-dir when the freeze's profiles are the project's own (the
    device is read from the target layer there)."""
    from core.project import DEFAULT_TARGETS_DIR
    line = (f"python3.10 -I {_aec()} core.loop.gpu_series approve --root {shlex.quote(str(project))} "
            f"--target {shlex.quote(target)} --gates {shlex.quote(gates)} --decided-by \"YOUR NAME\"")
    if tdir is not None and Path(tdir).resolve() != DEFAULT_TARGETS_DIR.resolve():
        line += f" --targets-dir {shlex.quote(str(tdir))}"
    return Cmd(line)


def _approve_refreeze(project: Path) -> Cmd:
    from core import frozen
    return Cmd(frozen.APPROVE_REFREEZE.format(aec=_aec(), root=shlex.quote(str(project))))


def _refreeze(project: Path, recorded) -> Cmd:
    """freeze --refreeze, with --targets-dir for a freeze whose profiles are the project's own."""
    from core import frozen
    return Cmd(frozen.refreeze_command_line(project, recorded, aec=_aec()))


def _approve_repin(project: Path) -> Cmd:
    return Cmd(f"python3.10 -I {_aec()} core.init_project approve-repin --project {shlex.quote(str(project))} "
               f"--decided-by \"YOUR NAME\" --rationale \"why\"")


def _series_commands(project: Path, tdir: Path | None, *, now: datetime) -> list:
    """The approve command for each target's latest series that is not live (TARGET and GATES when
    none was ever approved)."""
    try:
        live, ended = live_series(project, now=now)
    except Exception as exc:  # noqa: BLE001 - a hint, never a reason to fail the report
        return [f"the series cannot be read ({type(exc).__name__}: {exc})", _approve_command(project, tdir=tdir)]
    out: list = [f"{a.target}: a series is live under the current freeze" for a in live]
    for target, gates, why in ended:
        out += [f"{target} (gates {gates}): {why}", _approve_command(project, target, gates, tdir)]
    return out or ["no series was ever approved for this project", _approve_command(project, tdir=tdir)]


def _after_refreeze(project: Path, tdir: Path | None, *, now: datetime) -> list:
    """Before a re-freeze: the approve command of each target that has a series, live or not --
    none covers a pass under the new freeze -- after the line that says so; nothing when no series
    was ever approved."""
    try:
        live, ended = live_series(project, now=now)
    except Exception:  # noqa: BLE001 - a hint, never a reason to fail the report
        return []
    cmds = [_approve_command(project, a.target, ",".join(a.gates), tdir) for a in live]
    cmds += [_approve_command(project, target, gates, tdir) for target, gates, _ in ended]
    return ["then approve the GPU series for the new freeze:", *cmds] if cmds else []


def live_series(project: Path, *, now: datetime) -> tuple[list, list[tuple[str, str, str]]]:
    """(the live series, one per target, judged by the controller's own rule (why_not) under the
    CURRENT freeze; (target, gates, why not live) of each target's latest series that is not). A
    log holding a line no core wrote makes no series live."""
    from core.loop import gpu_series as S
    untrusted = S.log_problems(project) + S.passes_problems(project)
    if untrusted:
        return [], [("TARGET", "GATES", f"no series is trusted while the logs hold a line no core wrote: {p}")
                    for p in untrusted]
    freeze = S.freeze_commit(project)
    live, ended = [], []
    for target in sorted({a.target for a in S.approvals(project)}):
        approval = S.latest(project, target)
        if approval is None:
            continue
        used = S.used(project, approval)
        why = S.why_not(approval, target=target, device_uuid=approval.device_uuid, gates=approval.gates,
                        freeze=freeze, used_passes=used, now=now)
        if why is None:
            live.append(approval)
        else:
            ended.append((target, ",".join(approval.gates), why))
    return live, ended


def _targets_dir(project: Path, recorded) -> tuple[Path | None, str | None]:
    """The profile directory the re-freeze uses: the one the current freeze recorded."""
    from core.project import DEFAULT_TARGETS_DIR
    if isinstance(recorded, dict) and recorded.get("kind") == "core":
        return DEFAULT_TARGETS_DIR, None
    if isinstance(recorded, dict) and recorded.get("kind") == "project" and isinstance(recorded.get("path"), str):
        return project / recorded["path"], None
    return None, (f"the current freeze records the targets directory as {recorded!r}, neither the core's "
                  f"amd/targets nor one inside the project: re-freeze by hand")


def _profile_problems(project: Path, prev: dict) -> list[str]:
    """With the core's own profiles, the freeze hashes THIS checkout's amd/targets while every gate
    reads the pinned core's: they must be the same bytes, or the new freeze would bind a profile
    no gate reads."""
    from core.project import DEFAULT_TARGETS_DIR
    out = []
    for target in sorted(prev.get("target_profiles_hash") or {}):
        mine, pinned = DEFAULT_TARGETS_DIR / f"{target}.yaml", project / ".core" / "amd" / "targets" / f"{target}.yaml"
        try:
            same = mine.read_bytes() == pinned.read_bytes()
        except OSError:
            same = False
        if not same:
            out.append(f"amd/targets/{target}.yaml in this checkout is not the pinned core's: run from a checkout "
                       f"at the pinned commit")
    return out


def refs_problems(project: Path, prev: dict) -> list[str]:
    """Why refs/ is not byte-identical to the current freeze's (empty: it is): committed as it was
    at the freeze's refs_commit, nothing uncommitted, SHA256SUMS the frozen bytes and covering
    every file exactly."""
    from core import frozen
    refs = project / frozen.REFS_DIRNAME
    out = []
    status = _git(project, "status", "--porcelain", "--untracked-files=all", "--", frozen.REFS_DIRNAME)
    if status.returncode != 0:
        out.append(f"git status refs/ failed: {status.stderr.strip()}")
    elif status.stdout.strip():
        out.append(f"refs/ holds uncommitted changes: {', '.join(l[3:] for l in status.stdout.splitlines()[:5])}")
    diff = _git(project, "diff", "--quiet", prev["refs_commit"], "HEAD", "--", frozen.REFS_DIRNAME)
    if diff.returncode == 1:
        out.append(f"refs/ in HEAD differs from refs/ at the freeze's refs_commit {prev['refs_commit'][:12]}")
    elif diff.returncode != 0:
        out.append(f"git diff refs/ failed: {diff.stderr.strip()}")
    sums = refs / frozen.SUMS_NAME
    try:
        if frozen.sha256_file(sums) != prev["sums_sha256"]:
            out.append(f"refs/{frozen.SUMS_NAME} is not the frozen one (sha256:{prev['sums_sha256'][:12]})")
        elif frozen.sums_for(refs) != sums.read_text(encoding="utf-8"):
            out.append(f"refs/ holds files other than the {frozen.SUMS_NAME} it froze")
    except OSError as exc:
        out.append(f"refs/{frozen.SUMS_NAME} cannot be read ({exc})")
    out += [f"refs/ does not verify: {p}" for p in frozen.verify(refs)]
    return out


def refreeze_blockers(project: Path, prev: dict, tdir: Path) -> tuple[list[str], list[str]]:
    """(why the re-freeze needs the person's review first, why freeze --refreeze would refuse):
    each checked BEFORE refreeze_reference is recorded, so a recorded decision is used by the
    re-freeze right after it rather than left open."""
    from core import frozen
    from core.pins import pins_hash
    from core.project import DEFAULT_TARGETS_DIR, load_project
    from core.tree import project_recipe_hash
    review = refs_problems(project, prev)
    if review:
        review.insert(0, "refs/ is not byte-identical to the current freeze: a reference review is needed")
    changed = [c for c in frozen.changed_since_freeze(project, targets_dir=tdir) if frozen.protected(c)]
    if changed:
        review.append(f"changed since the freeze, and binding the verdict: {', '.join(changed)}; the person "
                      f"reviews it before a re-freeze binds it")
    if tdir.resolve() == DEFAULT_TARGETS_DIR.resolve():
        review += _profile_problems(project, prev)
    refuse = []
    branch = _git(project, "symbolic-ref", "-q", "--short", "HEAD").stdout.strip()
    if not branch or not frozen._PLAIN_NAME.fullmatch(branch) or ".." in branch:
        refuse.append(f"HEAD is not on a plainly named branch ({branch or 'detached'})")
    _, refusals = frozen.expected_summary(project / frozen.REFS_DIRNAME)
    refuse += refusals
    refuse += frozen.untracked_in_frozen_dirs(project, freezing=True)
    try:
        committed = _read_blob(project, "HEAD", frozen.artifact_path(project).relative_to(project).as_posix())
        if committed != frozen.artifact_path(project).read_bytes():
            refuse.append(f"{frozen.artifact_path(project).relative_to(project)} differs from the committed one")
    except OSError as exc:
        refuse.append(f"the freeze artifact cannot be read ({exc})")
    try:
        frozen._under_freeze(project, tdir)
    except frozen.FrozenError as exc:
        refuse.append(str(exc))
    try:
        pins_hash(project)
        project_recipe_hash(load_project(project, targets_dir=tdir), project)
    except Exception as exc:  # noqa: BLE001 - freeze_command refuses on the same: name it, record nothing
        refuse.append(f"{type(exc).__name__}: {exc}")
    return review, refuse


def _read_blob(project: Path, rev: str, rel: str) -> bytes | None:
    from core import gitenv
    try:
        return gitenv.read_blob(project, rev, rel)
    except (gitenv.ObjectError, gitenv.GitError) as exc:
        raise OSError(str(exc)) from None


def preflight(project: Path, *, decided_by: str, rationale: str, renew: bool, max_passes: int | None,
              minutes: int, now: datetime, stage: bool = False) -> tuple[list, list, list[str]]:
    """(the freeze links, the live series to renew, why each other target's latest series is not
    live), or Refused: everything that can be known before any decision is recorded."""
    from core import frozen, gitenv
    from core.loop import autonomy
    from core.loop import gpu_series as S
    if not (project / "project.yaml").is_file() or not (project / "core.lock").is_file():
        raise Refused(f"{project} is not a project with a core.lock")
    if not frozen._is_person(decided_by) or frozen._unprintable(decided_by):
        raise Refused(f"--decided-by {decided_by!r}: change_pinned_core, refreeze_reference and the GPU series "
                      f"are reserved to the person, and the agent's own name never decides them")
    placeholder = autonomy.placeholder_name(decided_by)
    if placeholder:
        raise Refused(placeholder)
    if not rationale.strip() or frozen._unprintable(rationale):
        raise Refused("--rationale is empty or holds a control character: the decisions are recorded with the "
                      "person's reason, which the freeze and the verdict print")
    if renew:
        if max_passes is not None and not 1 <= max_passes <= S.MAX_PASSES:
            raise Refused(f"--max-passes {max_passes}: a series is 1 to {S.MAX_PASSES} passes")
        if not 1 <= minutes <= S.MAX_MINUTES:
            raise Refused(f"--minutes {minutes}: a series lasts 1 to {S.MAX_MINUTES} minutes")
    elif max_passes is not None:
        raise Refused("--max-passes is the renewed series' bound: give it with --renew-series")
    if not gitenv.ownership(project)[1]:
        raise Refused(f"{project}/.git is another user's (the agent's): its commits and its freeze are the "
                      f"agent's, never made as you. Record {SEPARATE}", [
                          "you record the re-pin and the re-freeze:", _approve_repin(project),
                          _approve_refreeze(project),
                          "the agent commits .core, core.lock and the decision log, then runs freeze --refreeze; "
                          "after that, you approve the GPU series for the new freeze:",
                          _approve_command(project)])
    if not _head(project):
        raise Refused("the project has no commit, so no freeze: a first re-pin needs no re-freeze; "
                      "use approve-repin")
    try:
        links, problems = frozen.freeze_links(project, "HEAD")
    except (gitenv.GitError, frozen.FrozenError) as exc:
        links, problems = [], [str(exc)]
    if problems:
        raise Refused("the freeze history does not hold; a re-freeze supersedes only a freeze that holds", problems)
    if not links:
        raise Refused("HEAD holds no committed freeze, so there is nothing to re-freeze: use approve-repin alone")
    try:
        staged = str(json.loads((project / "core.lock").read_text(encoding="utf-8"))["commit"])
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise Refused(f"core.lock is not readable ({type(exc).__name__})") from None
    pinned = _lock_commit_at(project, "HEAD")
    if pinned is None:
        raise Refused("HEAD holds no readable core.lock")
    prev = links[-1][1]
    tdir, _ = _targets_dir(project, prev.get("targets_dir"))
    if stage:
        if staged != pinned:
            raise Refused(f"--stage: a pin is already staged (core.lock names {staged[:12]}, HEAD pins "
                          f"{pinned[:12]}). Run without --stage to re-pin to it, or put the old pin back first",
                          [Cmd(f"git -C {shlex.quote(str(project))} checkout HEAD -- .core core.lock"),
                           Cmd(f"git -C {shlex.quote(str(project))} clean -fdq -- .core")])
        here = _checkout_commit()
        if here is None:
            raise Refused("--stage stages the core this command runs from, and it is no git checkout of the core "
                          "of its own: run it from your own checkout, pulled to the commit you re-pin to")
        if here == pinned:
            raise _nothing_staged(project, staged, prev, tdir, now=now)
    elif staged == pinned:
        raise _nothing_staged(project, staged, prev, tdir, now=now)
    live, ended = [], []
    if renew:
        live, ended = live_series(project, now=now)
        if not live:
            target, gates = (ended[0][0], ended[0][1]) if ended else ("TARGET", "GATES")
            raise Refused("--renew-series: no live series to copy. Run without --renew-series, then approve a "
                          "series for the new freeze with the plain command",
                          [*([f"{t} (gates {g}): {why}" for t, g, why in ended]
                             or ["no series was ever approved for this project"]),
                           "after the re-freeze:", _approve_command(project, target, gates, tdir)])
    return links, live, [f"{t} (gates {g}) ended before this command, not renewed: {why}" for t, g, why in ended]


def _nothing_staged(project: Path, staged: str, prev: dict, tdir: Path | None, *, now: datetime) -> Refused:
    """core.lock names the commit HEAD already pins: what is missing, named. A re-pin committed
    without its re-freeze (a stop after step 3, a failure at step 4 or 5, or approve-repin alone)
    misses the re-freeze; a pin the current freeze already binds misses nothing of this command's,
    only a series, if any."""
    from core import frozen
    if prev.get("core_commit") != staged:
        series = _after_refreeze(project, tdir, now=now)
        made = (f"the re-pin to {staged[:12]} is committed, but the current freeze binds core "
                f"{str(prev.get('core_commit'))[:12]}: the re-freeze is what is missing (until it, every gate "
                f"refuses)")
        if frozen.refreeze_open(project) is not None:
            return Refused(made, ["refreeze_reference for the current freeze is recorded and OPEN: only the "
                                  "re-freeze itself is missing. Once refs/ is reviewed, re-freeze:",
                                  _refreeze(project, prev.get("targets_dir")), *series])
        return Refused(made, ["the re-freeze is the person's, in this order: record it,", _approve_refreeze(project),
                              "commit the refs change (if the review made one), then re-freeze:",
                              _refreeze(project, prev.get("targets_dir")), *series])
    return Refused(f"no staged pin: core.lock names {staged[:12]}, the commit HEAD pins and the current freeze "
                   f"binds, so nothing is left to re-pin or re-freeze", [
                       "if a GPU series is what is missing, approve it for this freeze:",
                       *_series_commands(project, tdir, now=now),
                       "if a newer core is meant, pull your own core checkout to it and run this command from "
                       "there with --stage (in a frozen project the agent never stages without the standing "
                       "decision follow_core_main: a staged pin stops every gate until the re-freeze)"])


def run(project: Path, *, decided_by: str, rationale: str, renew: bool = False, max_passes: int | None = None,
        minutes: int | None = None, out=None, err=None, stage: bool = False) -> int:
    from core.loop import gpu_series as S
    out, err = out or sys.stdout, err or sys.stderr
    project = Path(project).resolve()
    minutes = S.DEFAULT_MINUTES if minutes is None else int(minutes)
    report = Report(renew)
    staged_here: list[str] = []

    def fail(n: int, why: str, lines=(), code: int = 2) -> int:
        report.mark(n, "failed", why)
        print(f"repin-and-refreeze: step {n} ({STEPS[n - 1]}) failed: {why}", file=err)
        _print(lines, err)
        if staged_here and report.states.get(2, ("",))[0] != "made":
            q = shlex.quote(str(project))
            print(f"  --stage staged {staged_here[0][:12]} before step 1, and it stays staged: until a re-freeze "
                  f"every gate of this frozen project refuses. To put the pinned core back:", file=err)
            _print([Cmd(f"git -C {q} checkout HEAD -- .core core.lock"), Cmd(f"git -C {q} clean -fdq -- .core")],
                   err)
        return _closing(report, err, project, code=code)

    try:
        links, live, ended = preflight(project, decided_by=decided_by, rationale=rationale, renew=renew,
                                       max_passes=max_passes, minutes=minutes, now=S._now(), stage=stage)
        if stage:
            # Before step 1, recording nothing: this checkout's pinned set becomes the project's .core/
            # and core.lock (core.init_project repin, which puts the old copy back if it fails), so
            # step 1 verifies what this checkout itself wrote. A failure in step 1 leaves the pin
            # staged, and fail() names the way back.
            from core import init_project
            try:
                lock = init_project.repin(project)
            except init_project.InitError as exc:
                raise Refused(f"--stage: {exc}") from None
            staged_here.append(lock["commit"])
            print(f"repin-and-refreeze: staged this checkout's {lock['commit'][:12]} as the project's pin",
                  file=out, flush=True)
    except Refused as exc:
        print(f"repin-and-refreeze: REFUSED -- {exc}; nothing recorded", file=err)
        _print(exc.lines, err)
        return 2
    except KeyboardInterrupt:
        print("repin-and-refreeze: interrupted before step 1; nothing recorded", file=err)
        return INTERRUPTED
    except Exception as exc:  # noqa: BLE001 - a git that does not answer, say: nothing is recorded yet
        print(f"repin-and-refreeze: REFUSED -- {type(exc).__name__}: {exc}; nothing recorded", file=err)
        return 2
    run_ = _Run(project, decided_by=decided_by, rationale=rationale.strip(), renew=renew, max_passes=max_passes,
                minutes=minutes, links=links, live=live, ended=ended, report=report, out=out, err=err, fail=fail)
    try:
        return run_.steps()
    except KeyboardInterrupt:
        # ^C (SIGINT) mid-step: the steps made stand; after step 4 the person learns whether
        # refreeze_reference is left OPEN, and how to finish.
        return fail(run_.step, "interrupted (^C)", run_.aftermath(), code=INTERRUPTED)
    except Exception as exc:  # noqa: BLE001 - a git timeout (gitenv.GitError) or any other error mid-step
        return fail(run_.step, f"{type(exc).__name__}: {exc}", run_.aftermath())


@dataclass
class _Run:
    """The six steps, once preflight holds; `step` is the one in progress, for the report of a
    step that raised."""
    project: Path
    decided_by: str
    rationale: str
    renew: bool
    max_passes: int | None
    minutes: int
    links: list
    live: list
    ended: list
    report: Report
    out: object
    err: object
    fail: object
    step: int = 1
    commit: str = ""
    repinned: str = ""

    def say(self, line: str) -> None:
        print(line, file=self.out, flush=True)

    @property
    def prev(self) -> dict:
        return self.links[-1][1]

    def tdir(self):
        return _targets_dir(self.project, self.prev.get("targets_dir"))

    def steps(self) -> int:
        from core import frozen, init_project, level_restart
        from core.loop import autonomy
        from core.loop import gpu_series as S
        project, report, fail = self.project, self.report, self.fail
        prev_commit, prev = self.links[-1]
        tdir, tdir_problem = self.tdir()

        # 1. The staged .core/ IS the commit core.lock names, as this checkout holds it.
        self.step = 1
        try:
            commit, files = init_project.staged_pin(project)
        except init_project.PinRefused as exc:
            print(f"repin-and-refreeze: REFUSED -- {exc}", file=self.err)
            for line in exc.problems[:20]:
                print(f"  {line}", file=self.err)
            return 2
        except (OSError, ValueError, KeyError, TypeError, frozen.CommitAbsent) as exc:
            print(f"repin-and-refreeze: REFUSED -- {type(exc).__name__}: {exc}; nothing recorded", file=self.err)
            return 2
        self.commit = commit
        report.mark(1, "made", f".core/ is commit {commit[:12]} (sha256:{files[:12]})")

        # 2. change_pinned_core for exactly that pin.
        self.step = 2
        log = project / DECISION_LOG_REL
        try:
            entry = autonomy.record(init_project.REPIN_QUESTION, init_project.repin_answer(commit, files),
                                    self.rationale, self.decided_by, log_path=log)
        except (OSError, ValueError, autonomy.ReservedDecisionError) as exc:
            return fail(2, f"{type(exc).__name__}: {exc}; nothing recorded")
        report.mark(2, "made", f"by {entry['decided_by']} at {entry['at']} for {commit[:12]}")
        self.say(f"recorded {init_project.REPIN_QUESTION} by {entry['decided_by']} for {commit[:12]} "
                 f"sha256:{files[:12]}")

        # 3. The commit of exactly the pin and the log, through the project's hooks.
        self.step = 3
        stands = ("the change_pinned_core recorded in step 2 stands on its own: the commit of exactly this .core/ "
                  "and core.lock passes the tripwire, by the agent or by you")
        old_pin = _lock_commit_at(project, "HEAD")   # the pin before this re-pin (restart_policy on_repin)
        add = _git(project, "add", "-A", "--", *COMMIT_PATHS)
        if add.returncode != 0:
            return fail(3, f"git add failed: {add.stderr.strip()}", [stands])
        message = f"repin core to {commit[:12]} (repin-and-refreeze, decided by {self.decided_by})"
        done = _git(project, "commit", "-q", "-m", message, "--", *COMMIT_PATHS, timeout=COMMIT_TIMEOUT)
        if done.returncode != 0:
            return fail(3, "the commit was refused",
                        [*(done.stderr.strip() or done.stdout.strip()).splitlines()[-20:], stands])
        repinned = _head(project)
        if _lock_commit_at(project, "HEAD") != commit:
            return fail(3, f"HEAD {repinned[:12]} does not pin {commit[:12]} after the commit")
        self.repinned = repinned
        report.mark(3, "made", f"commit {repinned}")
        self.say(f"committed the re-pin as {repinned}")
        # restart_policy on_repin (core.level_restart): the open level's try set starts anew at the re-pin
        # commit, under this re-pin's name and time; under manual, or to the same pin, nothing happens.
        level_restart.on_repin(project, old_pin=old_pin, new_pin=commit, entry=entry, commit=repinned,
                               out=self.out)

        # Before any refreeze_reference: everything the re-freeze needs, so the decision is used by the
        # re-freeze right after it rather than left open (an open one lets a staged refs/ change through).
        self.step = 4
        links_now, problems = frozen.freeze_links(project, "HEAD")
        if problems or not links_now or links_now[-1][0] != prev_commit:
            return fail(4, "the freeze history moved during the re-pin", problems, code=2)
        if tdir is None:
            report.mark(4, "not run", "stopped after step 3")
            report.mark(5, "not run", tdir_problem)
            return _stopped(report, [tdir_problem], self.err, project, self.renew, prev, None, self.live)
        review, refuse = refreeze_blockers(project, prev, tdir)
        if review or refuse:
            report.mark(4, "not run", "stopped after step 3")
            report.mark(5, "not run", "the person reviews first" if review else "freeze --refreeze would refuse")
            return _stopped(report, review + refuse, self.err, project, self.renew, prev, tdir, self.live)

        # 4. refreeze_reference for exactly the current freeze.
        try:
            entry4 = autonomy.record(frozen.REFREEZE_QUESTION, frozen.refreeze_answer(prev["refs_commit"],
                                                                                       prev["sums_sha256"]),
                                     self.rationale, self.decided_by, log_path=log)
        except (OSError, ValueError, autonomy.ReservedDecisionError) as exc:
            return fail(4, f"{type(exc).__name__}: {exc}", self.aftermath())
        report.mark(4, "made", f"by {entry4['decided_by']} at {entry4['at']} for freeze {len(self.links)} "
                               f"({prev['refs_commit'][:12]})")

        # 5. The re-freeze: commits nothing under refs/ (unchanged), then the artifact alone.
        self.step = 5
        code = frozen.freeze_command(project, targets_dir=tdir, refreeze=True)
        links_after, problems = frozen.freeze_links(project, "HEAD")
        if code != 0 or problems or len(links_after) != len(self.links) + 1:
            return fail(5, f"core.frozen freeze --refreeze exited {code}", [*problems, *self.aftermath()])
        new = links_after[-1][1]
        if new.get("refs_commit") != repinned or new.get("core_commit") != commit:
            return fail(5, f"the new freeze binds refs_commit {str(new.get('refs_commit'))[:12]} and core "
                           f"{str(new.get('core_commit'))[:12]}, not {repinned[:12]} and {commit[:12]}")
        report.mark(5, "made", f"freeze {len(links_after)}, refs_commit {repinned[:12]}, core {commit[:12]}")

        # 6. The live series, renewed under the new freeze.
        if not self.renew:
            return _closing(report, self.out, project, code=0)
        self.step = 6
        if S.freeze_commit(project) != repinned:
            return fail(6, "the new freeze does not read back as HEAD's freeze")
        renewed, missed, shown = [], [], []
        for old in self.live:
            used = S.used(project, old)
            # Still live under the freeze it was approved for, at this moment: never one that ended meanwhile.
            why = S.why_not(old, target=old.target, device_uuid=old.device_uuid, gates=old.gates,
                            freeze=prev["refs_commit"], used_passes=used, now=S._now())
            asked, _ = S.request_problems(project, target=old.target, gates=list(old.gates),
                                          device_uuid=old.device_uuid, targets_dir=tdir)
            why = why or S.peer_problem(list(old.peers))
            if why or asked:
                missed.append(f"{old.target}: {why or '; '.join(asked)}")
                shown += [f"{missed[-1]}; approve it with the plain command:",
                          _approve_command(project, old.target, ",".join(old.gates), tdir)]
                continue
            passes = self.max_passes if self.max_passes is not None else old.max_passes - used
            try:
                got = S.approve(project, target=old.target, device_uuid=old.device_uuid, gates=list(old.gates),
                                max_passes=passes, minutes=self.minutes, decided_by=self.decided_by,
                                peers=list(old.peers))
            except (OSError, ValueError, PermissionError, autonomy.ReservedDecisionError) as exc:
                missed.append(f"{old.target}: {type(exc).__name__}: {exc}")
                shown.append(missed[-1])
                continue
            if got is None or got.freeze_commit != repinned:
                missed.append(f"{old.target}: the series recorded does not read back bound to the new freeze")
                shown.append(missed[-1])
                continue
            renewed.append(f"{got.target} {got.id}: {got.max_passes} passes on {got.device_uuid} until "
                           f"{got.expires_at.isoformat()}, gates {','.join(got.gates)}"
                           + (f", peers {','.join(got.peers)}" if got.peers else ""))
        if missed:
            report.mark(6, "made in part" if renewed else "failed",
                        "; ".join(renewed + [f"NOT renewed {m}" for m in missed] + self.ended))
            print("repin-and-refreeze: step 6 (renew the GPU series): a live series was not renewed; steps 1 "
                  "to 5 stand on their own", file=self.err)
            _print(shown, self.err)
            return _closing(report, self.err, project, code=2)
        report.mark(6, "made", "; ".join(renewed + self.ended))
        return _closing(report, self.out, project, code=0)

    def aftermath(self) -> list:
        """What a step that failed or raised leaves, and the commands that finish from there."""
        from core.loop import gpu_series as S
        project, q = self.project, shlex.quote(str(self.project))
        tdir, _ = self.tdir()
        # Before step 6 the series to renew are still live under the current freeze: after the
        # re-freeze each needs its approve command. From step 6 on, the list under the new freeze.
        if not self.renew:
            series = []
        elif self.step >= 6:
            series = [c for c in _series_commands(project, tdir, now=S._now()) if isinstance(c, Cmd)]
        else:
            series = [_approve_command(project, a.target, ",".join(a.gates), tdir) for a in self.live]
        then = ["then approve the GPU series for the new freeze:", *series] if series else []
        if self.step <= 1:
            return ["nothing recorded"]
        if self.step == 2:
            return [f"nothing is committed; {DECISION_LOG_REL} may hold the change_pinned_core line or not. "
                    f"Run this command again: it records the decision and goes on"]
        if self.step == 3:
            return ["change_pinned_core is recorded (step 2); the commit may or may not be made. Run this "
                    "command again: it commits the re-pin, or, if HEAD already pins it, names what is left"]
        if self.step >= 6:
            return ["steps 1 to 5 stand on their own: the re-freeze is made. A series may be recorded or not; "
                    "approve each target the list shows without a live one:",
                    Cmd(f"python3.10 -I {_aec()} core.loop.gpu_series show --root {q}"), *series]
        state, why = _refreeze_state(project, self.links)
        recorded = self.prev.get("targets_dir")
        if state == "made":
            return ["the re-freeze was committed before the failure (HEAD's freeze is the new one): "
                    "refreeze_reference is used, nothing is left open", *then]
        if state == "not recorded":
            return ["refreeze_reference is not recorded; steps 1 to 3 stand on their own. The re-freeze is "
                    "the person's, in this order: record it,", _approve_refreeze(project),
                    "commit the refs change (if a review made one), then re-freeze:", _refreeze(project, recorded),
                    *then]
        lines = [("refreeze_reference is recorded and stays OPEN until a re-freeze uses it" if state == "open" else
                  f"whether the re-freeze was made cannot be read ({why}): take refreeze_reference as OPEN")
                 + ": while it is open the tripwire lets a staged refs/ change through. Finish the re-freeze now."]
        if _artifact_dirty(project):
            lines += ["First put back the freeze artifact the failed freeze left:",
                      Cmd(f"git -C {q} checkout HEAD -- {shlex.quote(_artifact_rel(project))}")]
        return [*lines, "Re-freeze:", _refreeze(project, recorded), *then]


def _artifact_rel(project: Path) -> str:
    from core import frozen
    return frozen.artifact_path(project).relative_to(project).as_posix()


def _artifact_dirty(project: Path) -> bool:
    """The freeze artifact differs from HEAD's in the index or the working tree (a freeze that
    wrote it and stopped before its commit); unreadable counts as dirty."""
    try:
        proc = _git(project, "status", "--porcelain", "--", _artifact_rel(project))
        return proc.returncode != 0 or bool(proc.stdout.strip())
    except Exception:  # noqa: BLE001
        return True


def _refreeze_state(project: Path, links: list) -> tuple[str, str]:
    """After step 4 or 5 failed: ("made", "") when HEAD's freeze is a new one after `links`;
    ("open", "") when it is still the one `links` ends with and its refreeze_reference is in the
    log; ("not recorded", "") when it is not; ("unknown", why) when the history cannot be read."""
    from core import frozen
    try:
        now, problems = frozen.freeze_links(project, "HEAD")
    except Exception as exc:  # noqa: BLE001
        return "unknown", f"{type(exc).__name__}: {exc}"
    if problems or not now:
        return "unknown", "; ".join(problems) or "HEAD holds no freeze"
    if now[-1][0] != links[-1][0]:
        return ("made", "") if len(now) == len(links) + 1 else ("unknown", "the freeze history moved")
    prev = links[-1][1]
    try:
        found = frozen.refreeze_approval(project / frozen.EVIDENCE_DIRNAME / frozen.DECISION_LOG,
                                         prev["refs_commit"], prev["sums_sha256"])
    except Exception as exc:  # noqa: BLE001
        return "unknown", f"{type(exc).__name__}: {exc}"
    return ("open", "") if found is not None else ("not recorded", "")


def _stopped(report: Report, why: list[str], stream, project: Path, renew: bool, prev: dict, tdir, live) -> int:
    if renew:
        report.mark(6, "not run", "the series stays bound to the current freeze; approve one after the re-freeze")
    print("repin-and-refreeze: stopped after step 3 -- the re-pin is recorded and committed, the re-freeze "
          "is not made:", file=stream)
    _print(why, stream)
    series = [_approve_command(project, a.target, ",".join(a.gates), tdir) for a in live] if renew else []
    _print(["until a re-freeze, every gate refuses: core.lock names a commit the freeze did not record. After the "
            "review, the re-freeze is the person's, in this order: record it,", _approve_refreeze(project),
            "commit the refs change (if the review made one), then re-freeze:",
            _refreeze(project, prev.get("targets_dir")),
            *(["then approve the GPU series for the new freeze:", *series] if series else [])], stream)
    return _closing(report, stream, project, code=1)


def _closing(report: Report, stream, project: Path, *, code: int) -> int:
    for line in report.lines():
        print(line, file=stream)
    print("  push: nothing pushed -- the push stays the agent's; until the remote holds HEAD every gate reads "
          "not pushed", file=stream)
    if report.states.get(4, ("",))[0] == "made":
        print(f"  {DECISION_LOG_REL}: the lines of steps 4 and 6 are not committed; the agent commits them "
              f"with its next commit", file=stream)
    return code


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(prog=PROG, description="re-pin a project to its staged core, re-freeze and "
                                 "renew the GPU series: the person's one command")
    ap.add_argument("--project", type=Path, required=True)
    ap.add_argument("--decided-by", required=True)
    ap.add_argument("--rationale", required=True)
    ap.add_argument("--renew-series", action="store_true",
                    help="record a new series for each live one, bound to the new freeze")
    ap.add_argument("--max-passes", type=int, default=None,
                    help="the renewed series' passes (default: the live series' remaining passes)")
    ap.add_argument("--minutes", type=int, default=None, help="the renewed series' lifetime (default: 60)")
    ap.add_argument("--stage", action="store_true",
                    help="nothing staged yet: stage this checkout as the pin first (core.init_project repin)")
    args = ap.parse_args(argv)
    return run(args.project, decided_by=args.decided_by, rationale=args.rationale, renew=args.renew_series,
               max_passes=args.max_passes, minutes=args.minutes, stage=args.stage)
