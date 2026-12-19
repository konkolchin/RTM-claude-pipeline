"""core.portfolio: the L3 idea portfolio, between the registered forecast and the first try (the
owner's decision of 2026-12-16: ideas, quick rough trials, the full gate on the best two or three).

    python3.10 -I <core>/bin/aec core.portfolio register --level L3 --file IDEAS.json [--root R]
    python3.10 -I <core>/bin/aec core.portfolio trial --level L3 --idea ID --target T
        (--patch P | --runtime R) [--component C] [--targets-dir D] [--gpu-approved] [--root R]
    python3.10 -I <core>/bin/aec core.portfolio select --level L3 [--root R]
    python3.10 -I <core>/bin/aec core.portfolio stack --level L3 --target T [--targets-dir D]
        [--gpu-approved] [--root R]

The L3 order is: profile, forecast (registered), portfolio (register, trial each idea, select), then
core.milestone try on each selected idea, one change a try, unchanged; then stack; then close.

  register  writes evidence/portfolios/L3.json (contracts/portfolio.v1.json) once, as
            core.forecast register writes a forecast: never over a file, never once a trial or a try
            of the level exists; it counts only when HEAD holds exactly those bytes. The ideas: at
            least MIN_FLOOR (3) and the scope's optimization.portfolio.min_ideas (default 5), at most
            max_ideas (default 10); at least min_kinds (default 3, never below MIN_FLOOR) distinct
            kinds of KINDS; each idea's ceiling (its own forecast, a whole-program speed-up) at least
            1 and at most the level forecast's upper_bound; its `why` cites a field of the profile
            the forecast was made from, which must exist there. The level's entry is the try's: a
            registered forecast, go, or any decision under optimization.attempt always. A file that
            names another optimiser's runs (CONTAMINATION) is refused: the portfolio is the agent's
            own reading of the profile.
  trial     one rough whole-program A/B of one idea: A the series, B the series with the candidate
            last (core.milestone try's trees), judged by the build gate and the frozen reference
            judge, then core.bench.run_ab with trial_repeats a side (default and floor
            TRIAL_MIN_REPEATS, 3), on the level's TARGET -- the case the try and the close time, never
            a smaller one. There is no kernel timing here: a kernel's own speed-up says nothing of
            the program's, and a trial records the whole program's ratio only (kernel_timing is the
            constant NO_KERNEL_TIMING). Time box: trial_minutes (default 20) for build and run
            together; past it the trial is dropped, why timeout. The trials together may spend
            total_hours (default and ceiling a quarter of optimization.budget.L3.hours, the person's
            spend field: the scope may lower it, never raise it); then exit 3. A trial committed
            in HEAD that is gone or changed on disk is refused: deleting one never refunds its time. This
            budget is the portfolio's, apart from the level's tries. Survives iff the reference
            passed and the whole program's median gain exceeds max(2%, 2 x the larger CV) -- the
            keep rule's threshold over fewer runs, so a survivor is a candidate, never a keep. The
            record: evidence/portfolio-trials/L3/<id>.json (portfolio-trial.v1), once an idea.
  select    the survivors by whole-program speed-up (ties: the higher ceiling, then the id), the
            first `select` of them (default 3, at least 2), into evidence/portfolio-select/L3.json
            (portfolio-select.v1), once. Every idea must have a trial, or the trial budget be spent.
            No survivor: the selection says so, and the level goes on to its tries or its stop as
            the agent decides; the portfolio never closes a level.
  stack     after the tries: the level's kept patches set aside (A) against the series as it is (B),
            run_ab at the try's repeats; records the stacked speed-up beside the product of the kept
            tries' own, into evidence/portfolio-stack/L3.json. It reports only: each patch was kept
            by its own try, and close's bisect still rules.

Nothing here asks the person anything new (attention budget D1-D3): the card is entered as a try
enters it (gpu_series.level_entry, or --gpu-approved where the core has none). The agent commits
what the portfolio writes.

Exit 0 done (a trial recorded, survived or not); 1 blocked, nothing recorded; 2 refused; 3 the
portfolio's trial budget is spent."""
from __future__ import annotations

import dataclasses
import hashlib
import json
import math
import os
import re
import shutil
import sys
import tempfile
import unicodedata
from pathlib import Path

import jsonschema

from core import levels as L
from core import milestone_try as mt
from core.messages import schema_problem

LEVEL = "L3"
KINDS = ("host_io", "memory_access", "registers", "cache", "launch_config", "algorithmic")
MIN_FLOOR = 3              # min_ideas and min_kinds never below this, whatever the scope says
TRIAL_MIN_REPEATS = 3      # core.bench.TRIAL_MIN_REPEATS: a trial's floor and default
DEFAULTS = {"min_ideas": 5, "max_ideas": 10, "min_kinds": 3, "trial_minutes": 20,
            "trial_repeats": TRIAL_MIN_REPEATS, "select": 3}
TOTAL_SHARE = 0.25         # total_hours by default: this share of optimization.budget.L3.hours
NO_KERNEL_TIMING = "none: a trial times the whole program only"
# Another optimiser's runs named in an agent's own reading (the rule of playbooks/rewrite.md): a
# series number of those runs (series, punctuation, digits: series-4, series_12), or the optimiser's
# names with anything but letters and digits between their letters. Not `series` alone, gpu_series or
# --series N. The file is read as written and as decoded, so a JSON escape (\u006f for o) hides no
# term, and contamination() reads a skeleton of the text: NFKD, case folded, NFKD again (Unicode's
# caseless match), marks and format characters (an accent, soft hyphen, zero-width) dropped, so an
# accented letter is its base letter; Cyrillic and Greek look-alikes as their Latin letters. The names
# are matched in the ASCII letters and digits alone, a 0 read as o (hyperl00m); a series number
# keeps its digits.
CONTAMINATION = re.compile(r"series[^a-z0-9\s]+[0-9]+")
CONTAMINATION_NAMES = ("hyperloom", "kernelforge", "forgeloop")
_LOOK_ALIKE = str.maketrans("\u0430\u0435\u043e\u0440\u0441\u0443\u0445\u043a\u0456\u0455\u0458\u04bb\u04cf\u0501\u0261"
                            "\u03bf\u03c1\u03b5\u03ba\u03b9\u03bd\u03b1\u03c4\u03c5\u03b3",
                            "aeopcyxkisjhldg" "opekivatuy")
WHY_FIELD = re.compile(r"^(wall_s|breakdown\.(own_kernels|library|copies|init_compile|cpu_other)"
                       r"|kernels\[([^\]\n]{1,200})\]\.(time_s|share|dispatches|bytes_read|bytes_written|occupancy)"
                       r"|counters\.([A-Za-z0-9_.:-]{1,120}))$")
SCHEMAS = ("portfolio.v1", "portfolio-trial.v1", "portfolio-select.v1", "portfolio-stack.v1")
EXIT_OK, EXIT_BLOCKED, EXIT_REFUSED, EXIT_BUDGET = mt.EXIT_OK, mt.EXIT_BLOCKED, mt.EXIT_REFUSED, mt.EXIT_BUDGET
Stop = mt.TryStop


def _refused(message: str) -> Stop:
    return Stop(EXIT_REFUSED, message)


def _blocked(message: str) -> Stop:
    return Stop(EXIT_BLOCKED, message)


# -- paths and records ----------------------------------------------------------------------------

def portfolio_path(root: Path, level: str = LEVEL) -> Path:
    return Path(root) / "evidence" / "portfolios" / f"{_level(level)}.json"


def trials_dir(root: Path, level: str = LEVEL) -> Path:
    return Path(root) / "evidence" / "portfolio-trials" / _level(level)


def select_path(root: Path, level: str = LEVEL) -> Path:
    return Path(root) / "evidence" / "portfolio-select" / f"{_level(level)}.json"


def stack_path(root: Path, level: str = LEVEL) -> Path:
    return Path(root) / "evidence" / "portfolio-stack" / f"{_level(level)}.json"


def _level(level: object) -> str:
    if level != LEVEL:
        raise _refused(f"the portfolio is an {LEVEL} step, not {level!r}")
    return LEVEL


def schema(name: str) -> dict:
    if name not in SCHEMAS:
        raise ValueError(f"unknown portfolio contract {name!r}")
    return json.loads((L.CONTRACTS / f"{name}.json").read_text(encoding="utf-8"))


def contract_problems(doc: object, name: str) -> list[str]:
    return [f"{'/'.join(str(p) for p in e.absolute_path) or '<root>'}: {schema_problem(e)}"
            for e in jsonschema.Draft7Validator(schema(name)).iter_errors(doc)]


def _read(path: Path, name: str, root: Path) -> dict:
    rel = path.relative_to(root).as_posix()
    if path.is_symlink() or not path.is_file():
        raise _refused(f"{rel} is not a regular file")
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, ValueError) as exc:
        raise _refused(f"{rel}: unreadable ({type(exc).__name__})") from None
    bad = contract_problems(doc, name)
    if bad:
        raise _refused(f"{rel} breaks {name}: " + "; ".join(bad[:5]))
    return doc


def _write_once(root: Path, path: Path, doc: dict, name: str) -> Path:
    """Checked against its contract, then written whole, never over a file (os.link) and never
    through a link on the way down from the project root."""
    bad = contract_problems(doc, name)
    if bad:   # a record this core would not read back is a core bug
        raise _blocked(f"the {name} record this core made breaks its contract: " + "; ".join(bad[:5]))
    _no_link(root, path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.stem}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(doc, fh, indent=1, sort_keys=True)
            fh.write("\n")
        os.link(tmp, path)   # FileExistsError: never overwrites
    except FileExistsError:
        raise _refused(f"{path.name} is written already; a portfolio record is never replaced") from None
    finally:
        os.unlink(tmp)
    return path


def _no_link(root: Path, path: Path) -> None:
    from core.loop.adapter_gate import _link_below
    linked = _link_below(root, path)
    if linked is not None:
        raise _blocked(f"{linked} is a link: the portfolio writes nothing through one")


def contamination(text: str) -> list[str]:
    """The terms of CONTAMINATION and CONTAMINATION_NAMES in `text`'s skeleton, each once: the series
    numbers in order of first sight, then the names, each as its letters alone."""
    seen: list[str] = []
    text = unicodedata.normalize("NFKD", unicodedata.normalize("NFKD", text).casefold())
    text = "".join(ch for ch in text
                   if unicodedata.category(ch)[0] != "M" and unicodedata.category(ch) != "Cf").translate(_LOOK_ALIKE)
    for m in CONTAMINATION.finditer(text):
        if m.group(0) not in seen:
            seen.append(m.group(0))
    letters = re.sub(r"[^a-z0-9]+", "", text).replace("0", "o")
    seen += [name for name in CONTAMINATION_NAMES if name in letters]
    return seen


# -- the scope ------------------------------------------------------------------------------------

def _answers(root: Path) -> dict:
    """core.scope.level_answers, and optimization.portfolio as frozen (None when absent): read only
    through a verified freeze (core.scope.load_frozen)."""
    from core import scope
    doc = scope.load_frozen(root)
    out = scope.level_answers(doc)
    opt = doc.get("optimization") if isinstance(doc, dict) else None
    out["portfolio"] = opt.get("portfolio") if isinstance(opt, dict) else None
    return out


def _steps(steps: mt.Steps | None) -> mt.Steps:
    """The try's steps with the portfolio's answers (optimization.portfolio): a caller's steps that
    keep the try's own answers get the portfolio's, never the defaults in their place."""
    if steps is None:
        return mt.Steps(answers=_answers)
    if steps.answers is mt._answers:  # noqa: SLF001 - the try's default reads no optimization.portfolio
        return dataclasses.replace(steps, answers=_answers)
    return steps


def settings(answers: dict) -> dict:
    """optimization.portfolio with its defaults, the core's floors applied. Raises Stop (refused)."""
    raw = answers.get("portfolio")
    raw = raw if isinstance(raw, dict) else {}
    out = dict(DEFAULTS)
    out.update({k: v for k, v in raw.items() if v is not None})
    for key in ("min_ideas", "max_ideas", "min_kinds", "trial_repeats", "select"):
        if isinstance(out[key], bool) or not isinstance(out[key], int):
            raise _refused(f"scope.yaml optimization.portfolio.{key} {out[key]!r} is not a whole number")
    # The core's floors (orchestrator 2, 2026-12-16, Q4): a scope may raise them, never lower them.
    out["min_ideas"] = max(MIN_FLOOR, out["min_ideas"])
    out["min_kinds"] = max(MIN_FLOOR, out["min_kinds"])
    out["trial_repeats"] = max(TRIAL_MIN_REPEATS, out["trial_repeats"])
    out["select"] = max(2, out["select"])
    if out["max_ideas"] < out["min_ideas"]:
        raise _refused(f"scope.yaml optimization.portfolio: max_ideas {out['max_ideas']} is under min_ideas "
                       f"{out['min_ideas']}")
    # total_hours spends card time: never above TOTAL_SHARE of optimization.budget.L3.hours, a spend
    # field only the person sets (core.delegation.SPEND_FIELDS); the scope may only lower it.
    hours, _ = mt._budget(answers, LEVEL)
    cap = hours * TOTAL_SHARE
    if out.get("total_hours") is None:
        out["total_hours"] = cap
    for key in ("trial_minutes", "total_hours"):
        v = out[key]
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or v <= 0:
            raise _refused(f"scope.yaml optimization.portfolio.{key} {v!r} is not a number above 0")
    out["total_hours"] = min(float(out["total_hours"]), cap)
    return out


# -- the entry: the level's forecast, as a try enters it -------------------------------------------

def _entry(root: Path, steps: mt.Steps) -> tuple[dict, str, dict]:
    """(forecast, its sha256, the scope's answers), or Stop (refused)."""
    ph = steps.phase(root)
    if ph != L.PHASE_OF[LEVEL]:
        raise _refused(f"the phase is {ph}, not {L.PHASE_OF[LEVEL]}: the portfolio is an {LEVEL} step")
    from core.scope import ScopeError
    try:
        answers = steps.answers(root)
    except ScopeError as exc:   # an unverified freeze is refused, never warned about (review 46, F1 on r431)
        raise _refused(str(exc)) from None
    attempt = answers.get("attempt")
    if attempt not in ("always", "by_forecast"):
        raise _refused(f"scope.yaml optimization.attempt is {attempt!r}: answer always or by_forecast first")
    try:
        forecast, sha = steps.forecast(root, LEVEL)
    except L.LevelError as exc:
        raise _refused(f"no registered {LEVEL} forecast: {exc}") from None
    # The one skip rule core.phase and core.milestone try use: an earlier forecast rule's no-go
    # skips no level, so the portfolio enters it as the try does (r396, review 42).
    if L.skips(forecast, attempt):
        raise _refused(f"the {LEVEL} forecast says {forecast.get('decision')!r} and optimization.attempt is "
                       f"by_forecast: no portfolio; close the level with core.milestone close --not-attempted")
    return forecast, sha, answers


def _profile(root: Path, forecast: dict) -> dict:
    """The profile the forecast was made from, its committed bytes (core.forecast.rederive checked them)."""
    from core import gitenv
    ref = forecast.get("based_on") or {}
    rel = str(ref.get("path", ""))
    try:
        data = gitenv.read_blob(root, "HEAD", rel)
    except (gitenv.GitError, gitenv.ObjectError) as exc:
        raise _refused(f"the forecast's profile {rel!r} cannot be read: {exc}") from None
    if data is None or hashlib.sha256(data).hexdigest() != ref.get("sha256"):
        raise _refused(f"the forecast's profile {rel!r} is not in HEAD as the forecast cites it")
    try:
        return json.loads(data.decode("utf-8"))
    except (UnicodeDecodeError, ValueError):
        raise _refused(f"the forecast's profile {rel!r} is not JSON") from None


def _cited(profile: dict, field: str) -> bool:
    """Whether `field` (WHY_FIELD) names a value the profile holds."""
    m = WHY_FIELD.match(field)
    if m is None:
        return False
    if field == "wall_s":
        return "wall_s" in profile
    if m.group(2):
        return m.group(2) in (profile.get("breakdown") or {})
    if m.group(3) is not None:
        return any(isinstance(k, dict) and k.get("name") == m.group(3) and m.group(4) in k
                   for k in profile.get("kernels") or [])
    return m.group(5) in (profile.get("counters") or {})


# -- register -------------------------------------------------------------------------------------

def check_ideas(doc: object, *, forecast: dict, profile: dict, conf: dict) -> list[str]:
    """Why the agent's ideas file is not a portfolio this level may register; empty when it is."""
    if not isinstance(doc, dict) or not isinstance(doc.get("ideas"), list):
        return ["the file is a mapping with an `ideas` list"]
    ideas = doc["ideas"]
    out = []
    n = len(ideas)
    if not conf["min_ideas"] <= n <= conf["max_ideas"]:
        out.append(f"{n} ideas: a portfolio holds {conf['min_ideas']} to {conf['max_ideas']}")
    kernels = {k.get("name") for k in profile.get("kernels") or [] if isinstance(k, dict)}
    ids = []
    for i, idea in enumerate(ideas):
        bad = _idea_problems(idea)
        if bad:
            out += [f"ideas[{i}]: {b}" for b in bad]
            continue
        ids.append(idea["id"])
        if idea["target"] != "host" and idea["target"] not in kernels:
            out.append(f"ideas[{i}] {idea['id']}: target {idea['target']!r} is neither host nor a kernel "
                       f"of the profile")
        if not math.isfinite(idea["ceiling"]):
            out.append(f"ideas[{i}] {idea['id']}: ceiling {idea['ceiling']!r} is not a finite number")
        elif idea["ceiling"] > forecast["upper_bound"] * (1 + 1e-9):
            out.append(f"ideas[{i}] {idea['id']}: ceiling {idea['ceiling']:g} is above the forecast's "
                       f"upper_bound {forecast['upper_bound']:g}")
        if not _cited(profile, idea["why"]["field"]):
            out.append(f"ideas[{i}] {idea['id']}: why.field {idea['why']['field']!r} is not a value of the "
                       f"profile {forecast['based_on']['path']}")
    dup = sorted({x for x in ids if ids.count(x) > 1})
    if dup:
        out.append(f"ids are not unique: {', '.join(dup)}")
    kinds = {idea.get("kind") for idea in ideas if isinstance(idea, dict)} & set(KINDS)
    if len(kinds) < conf["min_kinds"]:
        out.append(f"{len(kinds)} distinct kinds ({', '.join(sorted(kinds)) or 'none'}): a portfolio spans at "
                   f"least {conf['min_kinds']} of {', '.join(KINDS)}")
    return out


def _idea_problems(idea: object) -> list[str]:
    sub = schema("portfolio.v1")["properties"]["ideas"]["items"]
    return [f"{'/'.join(str(p) for p in e.absolute_path) or '<idea>'}: {schema_problem(e)}"
            for e in jsonschema.Draft7Validator(sub).iter_errors(idea)]


def register(root: Path, level: str, ideas_file: Path, *, at: str | None = None,
             steps: mt.Steps | None = None) -> Path:
    """Write the level's portfolio once (module doc). Raises Stop."""
    steps = _steps(steps)
    root = Path(root).resolve()
    _level(level)
    path = portfolio_path(root)
    if path.exists() or path.is_symlink():
        raise _refused(f"{path.relative_to(root)} is registered already; a portfolio is never edited")
    for d, what in ((trials_dir(root), "trials"), (L.tries_dir(root, LEVEL), "tries")):
        if d.exists() and any(d.iterdir()):
            raise _refused(f"{LEVEL} has {what} already ({d.relative_to(root)}): a portfolio comes before them")
    try:
        text = Path(ideas_file).read_text(encoding="utf-8")
        doc = json.loads(text)
    except (OSError, UnicodeDecodeError, ValueError) as exc:
        raise _refused(f"{Path(ideas_file).name}: unreadable ({type(exc).__name__})") from None
    terms = contamination(text + "\n" + json.dumps(doc, ensure_ascii=False))
    if terms:
        raise _refused(f"{Path(ideas_file).name} names another optimiser's runs ({', '.join(terms)}): a "
                       f"portfolio is the agent's own reading of the profile")
    forecast, fsha, answers = _entry(root, steps)
    profile = _profile(root, forecast)
    conf = settings(answers)
    bad = check_ideas(doc, forecast=forecast, profile=profile, conf=conf)
    if bad:
        raise _refused("the ideas are not a portfolio: " + "; ".join(bad[:10]))
    from datetime import datetime, timezone
    record = {"schema_version": "portfolio.v1", "level": LEVEL, "forecast_sha256": fsha,
              "based_on": dict(forecast["based_on"]), "ideas": doc["ideas"],
              "registered_at": at or datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")}
    return _write_once(root, path, record, "portfolio.v1")


def registered(root: Path, forecast_sha: str) -> tuple[dict, str]:
    """(the portfolio, the sha256 of its bytes), only when HEAD holds exactly these bytes and it was
    made under the forecast registered now. Raises Stop (refused)."""
    from core import gitenv
    path = portfolio_path(root)
    rel = path.relative_to(root).as_posix()
    if path.is_symlink() or not path.is_file():
        raise _refused(f"no portfolio: register one with core.portfolio register --level {LEVEL} --file F")
    data = path.read_bytes()
    try:
        head = gitenv.read_blob(root, "HEAD", rel)
    except (gitenv.GitError, gitenv.ObjectError) as exc:
        raise _refused(f"{rel} cannot be read from HEAD: {exc}") from None
    if head != data:
        raise _refused(f"{rel} is " + ("not committed" if head is None else "changed since its commit")
                       + ": a portfolio counts only as committed, and is never edited")
    doc = _read(path, "portfolio.v1", root)
    if doc["forecast_sha256"] != forecast_sha:
        raise _refused(f"{rel} was made under another {LEVEL} forecast (forecast_sha256 differs)")
    return doc, hashlib.sha256(data).hexdigest()


def _trials(root: Path, psha: str) -> dict[str, dict]:
    """The recorded trials, by idea; each must be of this portfolio. A trial committed in HEAD must
    be on disk with the same bytes: a trial deleted or rewritten never gives its card time back."""
    from core import gitenv
    d = trials_dir(root)
    if d.is_symlink() or (d.exists() and not d.is_dir()):
        raise _refused(f"{d.relative_to(root)} is not a directory")
    rel = d.relative_to(root).as_posix()
    try:
        committed = gitenv.tree_blobs(root, "HEAD", rel)
    except gitenv.GitError as exc:
        raise _refused(f"{rel} cannot be read from HEAD: {exc}") from None
    # Every commit that touched the directory, each diffed against every parent (a merge too): one
    # that did anything but add a trial record (delete, edit, type change) is refused. rev-list and diff-tree are gitenv.READ_ONLY,
    # so this runs in a repository the caller does not own; any git that does not answer refuses.
    sub = gitenv.substitution_problems(root)   # shallow, grafts, replace refs, alternates: another history
    if sub:
        raise _refused(f"the history of {rel} cannot be trusted: " + "; ".join(sub[:3]))
    try:
        walked = gitenv.run(root, "rev-list", "--full-history", "HEAD", "--", rel)
        if walked.returncode != 0:
            raise gitenv.GitError(walked.stderr.strip()[:160])
        undone = []
        for commit in walked.stdout.split():
            diff = gitenv.run(root, "diff-tree", "-r", "-m", "--root", "--no-commit-id", "--no-renames",
                              "--diff-filter=a", "--name-only", commit, "--", rel)   # all but an add
            if diff.returncode != 0:
                raise gitenv.GitError(diff.stderr.strip()[:160])
            if diff.stdout.strip():
                undone.append(commit[:12])
    except gitenv.GitError as exc:
        raise _refused(f"the history of {rel} cannot be read: {exc}") from None
    if undone:
        raise _refused(f"a commit deleted or edited a trial record under {rel} "
                       f"({', '.join(undone[:3])}): a trial's card time is never given back")
    for path in sorted(committed):
        on_disk = root / path
        try:
            head = gitenv.read_blob(root, "HEAD", path)
        except (gitenv.GitError, gitenv.ObjectError) as exc:
            raise _refused(f"{path} cannot be read from HEAD: {exc}") from None
        if on_disk.is_symlink() or not on_disk.is_file() or on_disk.read_bytes() != head:
            raise _refused(f"{path} is committed but " + ("gone" if not on_disk.exists() else "changed")
                           + " on disk: a trial record is never deleted or edited")
    out = {}
    for p in sorted(d.iterdir()) if d.is_dir() else []:
        doc = _read(p, "portfolio-trial.v1", root)
        if p.name != f"{doc['idea']}.json":
            raise _refused(f"{p.relative_to(root)} records idea {doc['idea']!r}")
        if doc["portfolio_sha256"] != psha:
            raise _refused(f"{p.relative_to(root)} ran under another portfolio: the portfolio was edited "
                           f"after its trials")
        out[doc["idea"]] = doc
    return out


# -- trial ----------------------------------------------------------------------------------------

def trial(root: Path, *, level: str, idea: str, target: str, patch: Path | None = None,
          runtime: Path | None = None, component: str | None = None, gpu_approved: bool = False,
          targets_dir: Path | None = None, steps: mt.Steps | None = None) -> dict:
    """One rough trial (module doc). Returns {exit, record, survived, why}; raises Stop."""
    steps = _steps(steps)
    root = Path(root).resolve()
    targets_dir = mt._targets_dir(root, targets_dir, target, _refused)  # noqa: SLF001 - the freeze's profiles
    _level(level)
    if (patch is None) == (runtime is None):
        raise _refused("give exactly one of --patch or --runtime")
    kind = "patch" if patch is not None else "runtime"
    data = mt._candidate(Path(patch if patch is not None else runtime), kind)
    started = steps.clock()

    forecast, fsha, answers = _entry(root, steps)
    doc, psha = registered(root, fsha)
    ideas = {i["id"]: i for i in doc["ideas"]}
    if idea not in ideas:
        raise _refused(f"no idea {idea!r} in the portfolio ({', '.join(ideas)})")
    conf = settings(answers)
    done = _trials(root, psha)
    if idea in done:
        raise _refused(f"idea {idea} has its trial already ({trials_dir(root).relative_to(root)}/{idea}.json): "
                       f"an idea is trialed once")
    if select_path(root).exists():
        raise _refused("the selection is written: no trial after it")
    spent = sum(t["wall_s"] for t in done.values())
    total = conf["total_hours"] * 3600
    if spent >= total:
        raise Stop(EXIT_BUDGET, f"the portfolio's trial budget is spent: {spent:.0f} s of "
                                f"{conf['total_hours']:g} h")
    box = min(conf["trial_minutes"] * 60.0, total - spent)
    project = steps.project(root, targets_dir)
    if target not in project.targets:
        raise _refused(f"target {target!r} is not one of the project's targets")
    want = _profile(root, forecast).get("target")
    if target != want:
        raise _refused(f"target {target!r} is not {want!r}, the target of the profile the {LEVEL} forecast was "
                       f"made from: every trial of the portfolio runs there")
    comp = mt._component(project, component) if kind == "patch" else None
    base = root / "work" / "portfolio" / LEVEL / idea
    from core.loop.adapter_gate import _link_below
    linked = _link_below(root / "work", base)
    if linked is not None:
        raise _blocked(f"{linked} is a link: a trial writes nothing through one")
    if base.exists():
        shutil.rmtree(base)

    # Trees, as a try makes them.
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
    with tempfile.TemporaryDirectory(prefix="aec-trial-series-") as series_dir:
        if kind == "patch":
            mt._series_with(root / comp.patches, Path(series_dir), data, ideas[idea]["title"])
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

    # The card, entered as a try enters it.
    uuid = steps.identity(target, targets_dir)
    if not uuid:
        raise _blocked(f"the card of target {target} cannot be named (gpu_series.identity)")
    entry = steps.entry()
    own_card = None   # the entry's OwnCardNote: the card is read again once the trial's runs have ended
    if entry is None:
        if not gpu_approved:
            raise _refused("gpu_series.level_entry is not in this core: a trial runs on the card only under "
                           "--gpu-approved, the person's approval of this trial")
    else:
        ok, problems = entry(root, target=target, device_uuid=uuid, targets_dir=targets_dir)
        if not ok:
            raise _blocked("the card's entry refused: " + "; ".join(problems[:5]))
        own_card = _own_card(problems)

    def left() -> float:
        return box - (steps.clock() - started)

    record = {"schema_version": "portfolio-trial.v1", "level": LEVEL, "idea": idea,
              "idea_kind": ideas[idea]["kind"], "ceiling": ideas[idea]["ceiling"], "kind": kind,
              "candidate_sha256": hashlib.sha256(data).hexdigest(), "portfolio_sha256": psha,
              "forecast_sha256": fsha, "target": target, "device_uuid": uuid,
              "card_role": steps.role(target, targets_dir), "repeats": conf["trial_repeats"],
              "box_s": round(box, 3), "measure": "whole-program", "kernel_timing": NO_KERNEL_TIMING,
              "accuracy": None, "ab": None, "speedup": None}
    # From here the card is the trial's: a Stop below still records the trial (why blocked) with the
    # time it took, so a blocked trial's card time counts against total_hours and the idea is not
    # trialed again (review 40 F3).
    try:
        accuracy, outcome = _judged(steps, project, target, root, b_trees, b_snap, base, targets_dir, left)
        record["accuracy"] = accuracy
        if outcome is not None:
            record.update(outcome)
        else:
            from core.bench import BenchError
            try:
                # box: what is left of the trial's box bounds the whole A/B series, not each run.
                timed = mt._time(steps, project, target, root, targets_dir, a_trees, b_trees, a_snap, b_snap,
                                 base / "ab", conf["trial_repeats"], max(1.0, left()), floor=TRIAL_MIN_REPEATS,
                                 box=max(1.0, left()))
            except BenchError as exc:
                raise _blocked(f"the A/B could not run: {exc}") from None
            record.update(_verdict(timed))
            if timed.get("out_of_box"):
                record.update(survived=False, why="timeout",
                              detail=f"the A/B ran out of the trial's box of {box:.0f} s after "
                                     f"{len(record['ab']['a_s'])} A and {len(record['ab']['b_s'])} B runs")
            elif record["survived"] and left() < 0:
                record.update(survived=False, why="timeout",
                              detail=f"the trial took longer than its box of {box:.0f} s (build and run)")
    except Stop as stop:
        # A foreign holder on the own card voids the trial before a blocked one is recorded.
        _void_after(steps, own_card, target, targets_dir, "trial")
        record.update(survived=False, why="blocked", detail=f"exit {stop.code}: {stop}"[:1000])
        record["wall_s"] = round(max(0.0, steps.clock() - started), 3)
        _write_once(root, trials_dir(root) / f"{idea}.json", record, "portfolio-trial.v1")
        raise
    # The card runs have ended, whatever they gave: on the own card, read it again now (r388).
    _void_after(steps, own_card, target, targets_dir, "trial")
    record["wall_s"] = round(max(0.0, steps.clock() - started), 3)
    path = _write_once(root, trials_dir(root) / f"{idea}.json", record, "portfolio-trial.v1")
    return {"exit": EXIT_OK, "record": path, "survived": record["survived"], "why": record["why"]}


def _own_card(problems):
    """The OwnCardNote among the card entry's notes (gpu_series.level_entry on the own card), else None."""
    from core.loop.gpu_series import OwnCardNote
    return next((p for p in problems or [] if isinstance(p, OwnCardNote)), None)


def _void_after(steps: mt.Steps, own_card, target: str, targets_dir: Path | None, what: str) -> None:
    """On the person's own card, read it again once the card runs have ended (gpu_series.own_card_exit,
    as core.milestone_try does, r388): a foreign holder then, or a card that cannot be read, voids what
    the runs measured -- exit 1, nothing recorded, nothing spent. Nothing to read without an own card."""
    if own_card is None:
        return
    void = steps.exit(target, uuid=own_card.uuid, targets_dir=targets_dir)
    if void is not None:
        raise _blocked(f"the {what} is void, nothing recorded: {void}. Run it again when no foreign process "
                       f"holds the card")


def _judged(steps, project, target, root, b_trees, b_snap, base, targets_dir, left):
    """(accuracy, None) when B passes the build and reference gates inside the box; else (accuracy,
    the dropped record's fields): why build, accuracy or timeout, with its cause. accuracy is try.v1's
    {decision, worst}, None when the reference gave no verdict. Stop when a gate could not judge."""
    worst: list = []
    judged = False
    for gate in [g for g in ("build", "reference") if g in project.adapters]:
        if left() <= 0:
            return None, {"survived": False, "why": "timeout", "detail": f"the box ran out before the {gate} gate"}
        art = steps.judge(gate, target, root, materialised=b_trees, snapshot=b_snap,
                          out_dir=base / "judge" / gate, gpu_approved=True, targets_dir=targets_dir,
                          timeout=max(1.0, left()))
        payload = art.get("payload") or {}
        what = str(payload.get("reason") or "; ".join(str(p) for p in payload.get("problems") or []))[:400]
        if payload.get("reason_code") == "gate_timeout":
            return None, {"survived": False, "why": "timeout", "detail": f"the {gate} gate ran past the box: {what}"[:600]}
        if gate == "reference":
            worst, judged = mt._worst(payload), True
        if art.get("status") == "pass":
            continue
        if art.get("class") in ("port", "unclassified"):
            if gate == "build":
                return None, {"survived": False, "why": "build", "detail": f"the build gate failed on B: {what}"[:600]}
            return {"decision": "red", "worst": worst}, {"survived": False, "why": "accuracy",
                                                         "detail": f"the reference gate failed on B: {what}"[:600]}
        raise _blocked(f"the {gate} gate could not judge B ({art.get('class')}): {what[:300]}")
    if not judged:
        raise _refused("the project has no reference adapter: a trial needs the frozen judge's verdict on B")
    return {"decision": "green", "worst": worst}, None


def _verdict(timed: dict) -> dict:
    """The trial's ab, speedup, survived and why from run_ab's answer (mt._decided checks it)."""
    got = mt._decided(timed)
    ab = got["ab"]
    speedup = (ab["median_a"] / ab["median_b"]) if ab["median_a"] and ab["median_b"] else None
    out = {"ab": ab, "speedup": speedup}
    if got["why"] in ("red-repeat", "void-repeat"):
        return {**out, "survived": False, "why": got["why"], "detail": got["detail"]}
    if ab["threshold"] is None or ab["gain"] is None:
        return {**out, "survived": False, "why": "too-few-runs",
                "detail": "a side has fewer than 2 timed runs: no noise to weigh the gain against"}
    if speedup is not None and speedup < 1:
        return {**out, "survived": False, "why": "slower",
                "detail": f"slower on the whole program: {speedup:.3f}x (median {ab['median_a']:g} s A, "
                          f"{ab['median_b']:g} s B)"}
    if ab["gain"] > ab["threshold"]:
        return {**out, "survived": True, "why": "survived",
                "detail": f"whole program {speedup:.3f}x: gain {ab['gain']:.4%} over the noise "
                          f"{ab['threshold']:.4%}"}
    return {**out, "survived": False, "why": "below-noise",
            "detail": f"whole program {speedup:.3f}x: gain {ab['gain']:.4%} does not exceed the noise "
                      f"{ab['threshold']:.4%}"}


# -- select ---------------------------------------------------------------------------------------

def select(root: Path, *, level: str, at: str | None = None, steps: mt.Steps | None = None) -> dict:
    """The selection (module doc), written once. Raises Stop."""
    steps = _steps(steps)
    root = Path(root).resolve()
    _level(level)
    forecast, fsha, answers = _entry(root, steps)
    doc, psha = registered(root, fsha)
    conf = settings(answers)
    done = _trials(root, psha)
    want = _profile(root, forecast).get("target")
    off = sorted(f"{t['idea']} on {t['target']}" for t in done.values() if t["target"] != want)
    if off:
        raise _refused(f"trials not on {want!r}, the target of the profile the {LEVEL} forecast was made from: "
                       f"{', '.join(off[:5])}; a selection ranks trials of one target")
    ids = [i["id"] for i in doc["ideas"]]
    untrialed = [i for i in ids if i not in done]
    spent = sum(t["wall_s"] for t in done.values())
    if untrialed and spent < conf["total_hours"] * 3600:
        raise _refused(f"ideas without a trial: {', '.join(untrialed)}; trial each, or spend the trial budget, "
                       f"before the selection")
    ceiling = {i["id"]: i["ceiling"] for i in doc["ideas"]}
    survivors = sorted((t for t in done.values() if t["survived"]),
                       key=lambda t: (-t["speedup"], -ceiling[t["idea"]], t["idea"]))
    chosen = survivors[:conf["select"]]
    record = {"schema_version": "portfolio-select.v1", "level": LEVEL, "portfolio_sha256": psha,
              "selected": [{"idea": t["idea"], "speedup": t["speedup"]} for t in chosen],
              "not_selected": [{"idea": t["idea"], "why": t["why"] if not t["survived"] else "ranked-below",
                                "speedup": t["speedup"]} for t in done.values() if t not in chosen],
              "untrialed": untrialed, "trial_count": len(done), "trial_hours": round(spent / 3600, 6),
              "selected_at": at or _now()}
    path = _write_once(root, select_path(root), record, "portfolio-select.v1")
    return {"exit": EXIT_OK, "record": path, "selected": [t["idea"] for t in chosen]}


def _now() -> str:
    from datetime import datetime, timezone
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def close_lines(root: Path, level: str) -> list[str]:
    """For core.milestone close's summary (orchestrator 2, Q2): the portfolio's trial count and hours
    beside the level's tries. Empty below L3 or without a portfolio; never raises."""
    if level != LEVEL or not portfolio_path(root).exists():
        return []
    try:
        docs = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(trials_dir(root).glob("*.json"))]
        hours = sum(float(d.get("wall_s", 0)) for d in docs) / 3600
        kept = sum(1 for d in docs if d.get("survived"))
        return [f"portfolio: {len(docs)} trials, {hours:.2f} h of trial time, {kept} survived "
                f"(evidence/portfolio-trials/{LEVEL}/); a trial spends the portfolio's budget, not the level's"]
    except (OSError, ValueError, TypeError) as exc:
        return [f"portfolio: UNKNOWN -- the trials cannot be read ({type(exc).__name__})"]


# -- stack ----------------------------------------------------------------------------------------

def stack(root: Path, *, level: str, target: str, gpu_approved: bool = False, targets_dir: Path | None = None,
          steps: mt.Steps | None = None, kept: list[Path] | None = None) -> dict:
    """The stack report (module doc): the level's kept patches aside (A) against the series (B)."""
    steps = _steps(steps)
    root = Path(root).resolve()
    targets_dir = mt._targets_dir(root, targets_dir, target, _refused)  # noqa: SLF001 - the freeze's profiles
    _level(level)
    forecast, fsha, answers = _entry(root, steps)
    _, psha = registered(root, fsha)
    if not select_path(root).is_file():
        raise _refused("no selection yet: core.portfolio select comes before the stack")
    tries = [doc for _, doc in mt._tries(root, LEVEL) if doc["kept"] and doc["kind"] == "patch"]
    if kept is None:
        from core import milestone
        kept = milestone.kept_patches(root, LEVEL, targets_dir)
    if len(kept) < 2:
        raise _refused(f"{len(kept)} kept {LEVEL} patch(es): a stack needs at least two")
    project = steps.project(root, targets_dir)
    if target not in project.targets:
        raise _refused(f"target {target!r} is not one of the project's targets")
    base = root / "work" / "portfolio" / LEVEL / "stack"
    from core.loop.adapter_gate import _link_below
    linked = _link_below(root / "work", base)
    if linked is not None:
        raise _blocked(f"{linked} is a link: the stack writes nothing through one")
    if base.exists():
        shutil.rmtree(base)
    from core import runtime as rt
    from core.loop import trees
    snap = rt.snapshot(root)
    aside = {p.resolve() for p in kept}
    with tempfile.TemporaryDirectory(prefix="aec-stack-series-") as tmp:
        over = {}
        for comp in project.components:
            d = root / comp.patches
            names = sorted(p for p in d.glob("*.patch")) if d.is_dir() else []
            if any(p.resolve() in aside for p in names):
                out = Path(tmp) / comp.name
                out.mkdir()
                for p in names:
                    if p.resolve() not in aside:
                        shutil.copyfile(p, out / p.name)
                over[comp.name] = out
        try:
            a_trees = steps.prepare(project, root, dest=base / "a", series=over)
            b_trees = steps.prepare(project, root, dest=base / "b")
        except trees.TreeError as exc:
            raise _blocked(f"the series without its kept patches does not materialise: {exc}") from None
    uuid = steps.identity(target, targets_dir)
    if not uuid:
        raise _blocked(f"the card of target {target} cannot be named (gpu_series.identity)")
    entry = steps.entry()
    own_card = None   # the entry's OwnCardNote: the card is read again once the stack's A/B has ended
    if entry is None:
        if not gpu_approved:
            raise _refused("gpu_series.level_entry is not in this core: the stack runs on the card only under "
                           "--gpu-approved")
    else:
        ok, problems = entry(root, target=target, device_uuid=uuid, targets_dir=targets_dir)
        if not ok:
            raise _blocked("the card's entry refused: " + "; ".join(problems[:5]))
        own_card = _own_card(problems)
    from core.bench import AB_MIN_REPEATS, DEFAULT_REPEATS, BenchError
    declared = (project.bench or {}).get("repeats", DEFAULT_REPEATS)
    repeats = max(AB_MIN_REPEATS, declared if isinstance(declared, int) and not isinstance(declared, bool) else 0)
    try:
        timed = mt._time(steps, project, target, root, targets_dir, a_trees, b_trees, snap, snap, base / "ab",
                         repeats, 3600.0)
    except BenchError as exc:
        raise _blocked(f"the A/B could not run: {exc}") from None
    _void_after(steps, own_card, target, targets_dir, "stack")
    got = _verdict(timed)
    product = 1.0
    singles = []
    for t in tries:
        ab = t["ab"]
        s = ab["median_a"] / ab["median_b"]
        singles.append({"n": t["n"], "speedup": s})
        product *= s
    stacked = got["speedup"]
    record = {"schema_version": "portfolio-stack.v1", "level": LEVEL, "portfolio_sha256": psha,
              "target": target, "device_uuid": uuid, "kept": sorted(p.name for p in kept), "singles": singles,
              "product_of_singles": product, "stacked": stacked, "ab": got["ab"], "status": timed.get("status"),
              "adds_up": None if stacked is None else stacked >= product * (1 - (got["ab"]["threshold"] or 0)),
              "best_single": max((s["speedup"] for s in singles), default=None), "measured_at": _now()}
    path = stack_path(root)
    bad = contract_problems(record, "portfolio-stack.v1")
    if bad:
        raise _blocked("the stack record breaks its contract: " + "; ".join(bad[:5]))
    _no_link(root, path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp")
    tmp.write_text(json.dumps(record, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, path)   # a later stack replaces it: a report, not a decision
    return {"exit": EXIT_OK, "record": path, "stacked": stacked, "product": product}


# -- the CLI --------------------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    import argparse
    from core.paths import ProjectNotFoundError, project_root
    p = argparse.ArgumentParser(prog="python3.10 -I <core>/bin/aec core.portfolio", allow_abbrev=False,
                                description="the L3 idea portfolio: register, trial, select, stack")
    sub = p.add_subparsers(dest="cmd", required=True)
    for name in ("register", "trial", "select", "stack"):
        s = sub.add_parser(name, allow_abbrev=False)
        s.add_argument("--root", type=Path, default=None)
        s.add_argument("--level", required=True, choices=(LEVEL,))
        if name == "register":
            s.add_argument("--file", type=Path, required=True)
        if name in ("trial", "stack"):
            s.add_argument("--target", required=True)
            s.add_argument("--targets-dir", type=Path, default=None)
            s.add_argument("--gpu-approved", action="store_true")
        if name == "trial":
            s.add_argument("--idea", required=True)
            g = s.add_mutually_exclusive_group(required=True)
            g.add_argument("--patch", type=Path)
            g.add_argument("--runtime", type=Path)
            s.add_argument("--component", default=None)
    args = p.parse_args(argv)
    try:
        root = project_root(args.root)
    except ProjectNotFoundError as exc:
        print(f"core.portfolio: {exc}", file=sys.stderr)
        return EXIT_REFUSED
    try:
        if args.cmd == "register":
            path = register(root, args.level, args.file)
            print(f"registered {path.relative_to(root)}; commit it before the first trial")
        elif args.cmd == "trial":
            out = trial(root, level=args.level, idea=args.idea, target=args.target, patch=args.patch,
                        runtime=args.runtime, component=args.component, gpu_approved=args.gpu_approved,
                        targets_dir=args.targets_dir)
            print(f"{out['record'].relative_to(root)}: {out['why']}")
        elif args.cmd == "select":
            out = select(root, level=args.level)
            print(f"{out['record'].relative_to(root)}: selected {', '.join(out['selected']) or 'none'}")
        else:
            out = stack(root, level=args.level, target=args.target, gpu_approved=args.gpu_approved,
                        targets_dir=args.targets_dir)
            print(f"{out['record'].relative_to(root)}: stacked {out['stacked']}, product {out['product']:.4f}")
    except Stop as exc:
        print(f"core.portfolio: {exc}", file=sys.stderr)
        return exc.code
    return EXIT_OK


if __name__ == "__main__":
    sys.exit(main())
