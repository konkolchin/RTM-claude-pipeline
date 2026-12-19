"""Port levels: where a project stands, and the rules for patches/runtime.yaml.

A port climbs L1 (complete and verified), L2 (tuning that changes nothing of
the program's logic: launch, env and runtime, compiler flags, the library
choice by configuration; phase `tune`) and L3 (any code change the frozen
reference judge passes, from kernel bodies to the algorithm, as the owner
decided on 2026-12-15; phase `rewrite`). Each closed level leaves a milestone (contracts/milestone.v1.json)
at evidence/milestones/<level>.json and the tag level/<level>; a level's
forecast lives at evidence/forecasts/<level>.json and its tries under
evidence/tries/<level>/.

Levels close in order. `closed` lists every level whose milestone file is
present and valid; `highest_closed` walks L1, L2, L3 and stops at the first
level without one, so a milestone above a gap never counts (`gaps` names it).
A milestone file that is present but malformed raises LevelError from every
reader: an unreadable record is never taken for an open level.

patches/runtime.yaml (contracts/runtime.v1.json) holds the env and the device
flags a level kept. run.env reaches the frozen judging adapter as well as the
port, so a name that changes how a process loads code, where it looks for
files or which card it sees is never a runtime setting. The refusal set is the
one the trial kits use (trials/hyperloom-rtm-mi300x/kit/measure.py), held here
once: contracts/runtime.v1.json is generated from these constants, and
`runtime_problems` checks a document against both the schema and this code.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
from pathlib import Path

import jsonschema

from core.messages import schema_problem
from core.paths import CORE_ROOT
from core.scope import SCOPE_FILE

LEVELS = ("L1", "L2", "L3")
PHASE_OF = {"L2": "tune", "L3": "rewrite"}
CONTRACTS = CORE_ROOT / "contracts"
SCHEMAS = ("profile.v1", "forecast.v1", "try.v1", "milestone.v1", "runtime.v1")

# -- env names ----------------------------------------------------------------
# The trial kit's set (measure.py ENV_REFUSED*), unchanged.
ENV_NAME_PATTERN = "^[A-Z_][A-Z0-9_]*$"
ENV_VALUE_MAX = 4096
ENV_REFUSED_PREFIX = ("LD_", "PYTHON", "AEC_", "OMPI_", "OPAL_", "PMIX_", "ROCP_", "BASH",
                      "GCONV", "MALLOC_", "GLIBC_", "ROCPROFILER", "OCL_", "PERL", "RUBY", "NODE_")
ENV_REFUSED_PART = ("LIB", "TOOL", "PLUGIN", "PRELOAD", "AUDIT")
ENV_REFUSED = frozenset({
    "PATH", "HOME", "TMPDIR", "SHELL", "ENV", "IFS", "CPATH", "LIBRARY_PATH",
    "ROCR_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES", "GPU_DEVICE_ORDINAL",
    "AMD_LOG_LEVEL", "AMD_LOG_MASK", "HWLOC_COMPONENTS", "OMP_NUM_THREADS",
    "SHELLOPTS", "PS4", "PROMPT_COMMAND", "CDPATH", "GLOBIGNORE", "TZDIR", "LOCPATH", "NLSPATH",
    # beyond the kit: the ISA the runtime loads, and options appended to runtime compiles
    "HSA_OVERRIDE_GFX_VERSION"})
# beyond the kit: runtime compiles (hipRTC, comgr) and hipcc read these
RUN_ENV_REFUSED_PREFIX = ("HIPRTC_", "AMD_COMGR_", "HIPCC")
# The toolchain and every search path, refused in build.env AND run.env: a runtime compile
# (hipRTC, comgr) finds its toolchain through the same paths a build does, and a path in run.env
# would point the judged run at other libraries or other code, outside patch review.
TOOLCHAIN_REFUSED = ("CC", "CXX", "CPP", "HIPCXX", "CUDACXX", "CUDAHOSTCXX", "LD", "AR", "AS", "NM",
                     "RANLIB", "OBJCOPY", "OBJDUMP", "STRIP", "HIPHOSTCXX", "FC", "ASM", "OBJC", "OBJCXX",
                     "MAKEFILES", "MAKEFLAGS", "CONFIG_SITE", "CONFIG_SHELL", "ISPC", "SWIFTC", "RC", "F77", "F90",
                     "CXXCPP", "OBJCPP", "NASM", "YASM", "M4", "CC_LD", "CXX_LD")
TOOLCHAIN_REFUSED_PREFIX = ("HIPCC", "HIP_CLANG", "HIP_PATH", "HIP_PLATFORM", "HIP_COMPILER",
                            "HIP_RUNTIME", "HIP_ROCCLR", "HIP_DEVICE_LIB", "DEVICE_LIB", "ROCM_",
                            "LLVM_", "CLANG", "CMAKE_", "HCC_", "PKG_CONFIG", "CCACHE_", "CCC_", "ASM", "NVCC_")
TOOLCHAIN_REFUSED_PART = ("FLAGS", "COMPILER_LAUNCHER", "_FOR_BUILD", "ARCHS")
SEARCH_PATH_PATTERN = r"PATH|(^|_)(DIR|DIRS|ROOT|HOME|PREFIX|FILE|FILES)(_|$)"
# The one kind of path kept: a library's cache (ROCFFT_RTC_CACHE_PATH, MIOPEN_CUSTOM_CACHE_DIR),
# and only inside the project's work/, written relative to the project root.
CACHE_NAME_PATTERN = r"(^|_)CACHE(_|$)"
CACHE_VALUE_PATTERN = r"^work(/[A-Za-z0-9_+-][A-Za-z0-9_.+-]*)+$"

# -- device flags: an allowlist of shapes, minus what loads code or picks the target
FLAG_ALLOWED = (r"^(-O[0-3s]"
                r"|-[fm][a-z0-9][a-z0-9_.+-]*(=[A-Za-z0-9_.,+-]+)?"
                r"|-D[A-Za-z_][A-Za-z0-9_]*(=[A-Za-z0-9_.,+-]*)?)$")
FLAG_REFUSED = (r"^-(fplugin|fpass-plugin|fprofile|fauto-profile|fsanitize|march|mcpu|mllvm"
                r"|fxray|finstrument|fcs-profile|fcoverage|fmodule|fprebuilt|fopenmp-targets|foffload"
                r"|fgpu-rdc|fgpu-sanitize|ftime-trace|fcrash|fembed|fuse-ld|frandomize-layout-seed-file)")
_ENV_NAME = re.compile(ENV_NAME_PATTERN)
_SEARCH_PATH = re.compile(SEARCH_PATH_PATTERN)
_CACHE_NAME = re.compile(CACHE_NAME_PATTERN)
_CACHE_VALUE = re.compile(CACHE_VALUE_PATTERN)
_FLAG_ALLOWED = re.compile(FLAG_ALLOWED)
_FLAG_REFUSED = re.compile(FLAG_REFUSED)


class LevelError(ValueError):
    """A level record is unreadable, breaks its contract, or contradicts itself."""


def env_refusal(name: object, value: object, *, build: bool = False) -> str | None:
    """Why `name=value` may not stand in runtime.yaml, or None. build.env and run.env refuse the
    same names (`build` is kept for the callers): a runtime compile reads the toolchain too."""
    if not isinstance(name, str) or not _ENV_NAME.fullmatch(name):
        return "not an environment variable name"
    if (name in ENV_REFUSED or name.startswith(ENV_REFUSED_PREFIX + RUN_ENV_REFUSED_PREFIX)
            or any(p in name for p in ENV_REFUSED_PART)):
        return "moves what the measurement stands on (card mask, search path, loader or shell)"
    if (name in TOOLCHAIN_REFUSED or name.startswith(TOOLCHAIN_REFUSED_PREFIX)
            or any(p in name for p in TOOLCHAIN_REFUSED_PART)):
        return "selects the toolchain or its flags; a kept flag goes in build.device_flags"
    if (not isinstance(value, str) or len(value) > ENV_VALUE_MAX
            or any(c in value for c in "\0\n\r")):
        return f"not a one-line string value of at most {ENV_VALUE_MAX} characters"
    if _SEARCH_PATH.search(name):
        if not _CACHE_NAME.search(name):
            return "redirects a search path: the core owns where the run finds its code"
        if not _CACHE_VALUE.fullmatch(value):
            return "a cache path must lie inside the project's work/, written relative to the root (work/...)"
    return None


def flag_refusal(flag: object) -> str | None:
    """Why `flag` may not stand in build.device_flags, or None."""
    if not isinstance(flag, str) or not _FLAG_ALLOWED.fullmatch(flag):
        return "not an allowed flag shape (-O0..-O3, -Os, -f<name>[=v], -m<name>[=v], -D<NAME>[=v])"
    if _FLAG_REFUSED.match(flag):
        return "loads code, profiles, sanitizes or picks the target: refused"
    return None


def schema(name: str) -> dict:
    if name not in SCHEMAS:
        raise LevelError(f"unknown level contract {name!r}")
    return json.loads((CONTRACTS / f"{name}.json").read_text(encoding="utf-8"))


def runtime_problems(doc: object) -> list[str]:
    """Every reason `doc` is not a valid runtime.yaml; empty when it is."""
    out = [f"{'/'.join(str(p) for p in e.absolute_path) or '<root>'}: {schema_problem(e)}"
           for e in jsonschema.Draft7Validator(schema("runtime.v1")).iter_errors(doc)]
    if not isinstance(doc, dict):
        return out or ["runtime.yaml is not a mapping"]
    notes = doc.get("notes") if isinstance(doc.get("notes"), dict) else {}
    keys: list[str] = []
    for section, build in (("build", True), ("run", False)):
        env = (doc.get(section) or {}).get("env") if isinstance(doc.get(section), dict) else None
        for k, v in (env or {}).items() if isinstance(env, dict) else ():
            why = env_refusal(k, v, build=build)
            if why:
                out.append(f"{section}.env.{k}: {why}")
            keys.append(k)
    flags = (doc.get("build") or {}).get("device_flags") if isinstance(doc.get("build"), dict) else None
    for f in flags or () if isinstance(flags, list) else ():
        why = flag_refusal(f)
        if why:
            out.append(f"build.device_flags {f!r}: {why}")
        keys.append(f)
    out += [f"notes: no reason given for {k!r}" for k in keys if isinstance(k, str) and not notes.get(k)]
    return out


# -- records -------------------------------------------------------------------

def milestone_path(root: Path, level: str) -> Path:
    return Path(root) / "evidence" / "milestones" / f"{_level(level)}.json"


def forecast_path(root: Path, level: str) -> Path:
    return Path(root) / "evidence" / "forecasts" / f"{_level(level)}.json"


def tries_dir(root: Path, level: str) -> Path:
    return Path(root) / "evidence" / "tries" / _level(level)


def _level(level: object) -> str:
    if level not in LEVELS:
        raise LevelError(f"unknown level {level!r} (one of {', '.join(LEVELS)})")
    return level  # type: ignore[return-value]


AB_SUMMARY = ("median_a", "median_b", "cv_a", "cv_b", "gain")
AB_TOL = 1e-9


def _near(x: float, want: float) -> bool:
    """x is want within AB_TOL (relative above 1). Written so that a NaN is never near anything."""
    return abs(x - want) <= AB_TOL * max(1.0, abs(want))


def _same(got: float | None, want: float | None) -> bool:
    """A recorded summary number against the one recomputed: null for null, near for a number."""
    return got is None if want is None else got is not None and _near(got, want)


def _num(x: float | None) -> str:
    """A summary number as a refusal shows it: null for None."""
    return "null" if x is None else f"{x:g}"


def _ab_problems(ab: dict, *, kept: bool) -> list[str]:
    """What a try's A/B record gets wrong against its own runs (try.v1 `ab`, schema-valid).

    A series that stopped early (core.bench.run_ab stops at the first red or void run, warm-ups
    included) is recorded too, with the runs that ran: it may leave a side with one run or none, and
    then a summary number is null, exactly where keep_decision over a_s and b_s gives none."""
    # Python's json reads NaN and Infinity, the schema's "number" takes both, and every comparison
    # with a NaN is false (review 29 F4): no number in ab is weighed before all of them are finite.
    # A null is no number: whether it may stand is weighed below.
    out = [f"ab.{key} {ab[key]!r} is not a finite number" for key in (*AB_SUMMARY, "threshold")
           if ab[key] is not None and not math.isfinite(ab[key])]
    out += [f"ab.{side}[{i}] {x!r} is not a finite number" for side in ("a_s", "b_s")
            for i, x in enumerate(ab[side]) if not math.isfinite(x)]
    if out:
        return out
    # The order names the timed runs, as they ran (review 29 F5): A B A B ... from A, an A for each
    # time in a_s and a B for each in b_s. The warm-ups are not in it: core.bench.run_ab's order
    # without its two warm-up entries (and without a last run that left no time).
    order, a_s, b_s = ab["order"], ab["a_s"], ab["b_s"]
    if any(side != "AB"[i % 2] for i, side in enumerate(order)):
        out.append(f"ab.order {' '.join(order)} is not A B A B ... from A (the timed runs, no warm-up)")
    if (order.count("A"), order.count("B")) != (len(a_s), len(b_s)):
        out.append(f"ab.order holds {order.count('A')} A and {order.count('B')} B, but a_s holds "
                   f"{len(a_s)} runs and b_s {len(b_s)}")
    # The threshold weighs both CVs: null iff either is (a side with fewer than 2 runs), else the formula.
    cvs = (ab["cv_a"], ab["cv_b"])
    want = None if None in cvs else max(0.02, 2 * max(cvs))
    if not _same(ab["threshold"], want):
        out.append(f"ab.threshold {_num(ab['threshold'])} is not {_num(want)}: max(0.02, 2*max(cv_a, cv_b)), "
                   f"null iff a CV is null")
    # The keep is re-checked from the recorded runs themselves (core.bench.keep_decision): a
    # suspect keep is recomputed, never taken from its own summary. Each summary number is null
    # exactly where the recompute gives none (a median with no run, a CV with fewer than 2, a gain
    # with a side empty) and near it wherever it gives one: a number with no runs behind it is refused.
    from core.bench import AB_MIN_REPEATS, keep_decision
    again = keep_decision(a_s, b_s)
    for key in AB_SUMMARY:
        if not _same(ab[key], again[key]):
            out.append(f"ab.{key} {_num(ab[key])} is not what a_s and b_s give ({_num(again[key])})")
    if kept and not again["kept"]:
        out.append(f"kept, but the keep rule over a_s and b_s (at least {AB_MIN_REPEATS} runs a side) "
                   f"does not keep it: {again['why']}")
    return out


STOPPED_CAUSE = {"red-repeat": "red", "void-repeat": "void", "too-few-runs": "too-few-runs"}


def _stopped_problems(doc: dict) -> list[str]:
    """What a try's stopped_at (try.v1, schema-valid) gets wrong: present iff the series stopped (why
    red-repeat, void-repeat, too-few-runs), its cause that why's, and its run where core.bench.run_ab
    puts it: run 1 and 2 the warm-ups of A and B, then A B A B ..., and the end of ab.order (the run
    itself, or the run after it when that one left no time)."""
    stop, why = doc.get("stopped_at"), doc["why"]
    if (stop is None) != (why not in STOPPED_CAUSE):
        return [f"`stopped_at` is present iff `why` is one of {', '.join(STOPPED_CAUSE)} "
                f"({'absent' if stop is None else 'present'}, why {why})"]
    if stop is None:
        return []
    out = []
    if stop["cause"] != STOPPED_CAUSE[why]:
        out.append(f"stopped_at.cause {stop['cause']} is not {STOPPED_CAUSE[why]}, the cause why {why} names")
    run = stop["run"]
    if stop["side"] != "AB"[(run - 1) % 2] or stop["warmup"] != (run <= 2):
        out.append(f"stopped_at: run {run} is {'AB'[(run - 1) % 2]}{' warm-up' if run <= 2 else ''} in "
                   f"run_ab's order, not {stop['side']}{' warm-up' if stop['warmup'] else ''}")
    timed = len((doc.get("ab") or {}).get("order") or [])
    ends = timed == 0 if run <= 2 else run - 2 - timed in (0, 1)
    if not ends:
        out.append(f"stopped_at: run {run} is not where ab.order's {timed} timed runs end")
    return out


def _semantic(doc: dict, name: str) -> list[str]:
    """What a valid document may still get wrong: sums, bounds, kept rule."""
    out = []
    if name == "profile.v1":
        total = sum(doc["breakdown"].values())
        if abs(total - doc["wall_s"]) > 0.01 * doc["wall_s"]:
            out.append(f"breakdown sums to {total:g} s, not wall_s {doc['wall_s']:g} s within 1%")
    elif name == "forecast.v1":
        lo, hi = doc["range"]
        if doc["upper_bound"] > doc["amdahl"]["bound"] * (1 + 1e-9):
            out.append("upper_bound is above the Amdahl bound")
        parts = doc["amdahl"].get("parts")
        if ("rule_version" in doc) != (parts is not None):
            out.append("amdahl.parts comes with rule_version 2 and only with it: a rule-2 forecast states "
                       "each addressable part with its basis, a rule-1 forecast (no rule_version) none")
        if parts is not None:
            names = [p["part"] for p in parts]
            if len(set(names)) != len(names):
                out.append(f"amdahl.parts names a part twice ({', '.join(names)})")
            total = sum(p["seconds"] for p in parts)
            if abs(total - doc["amdahl"]["addressable_s"]) > 1e-9 * max(1.0, total):
                out.append(f"amdahl.parts sum to {total:g} s, not addressable_s "
                           f"{doc['amdahl']['addressable_s']:g} s")
        if not lo <= doc["point_guess"] <= hi <= doc["upper_bound"] * (1 + 1e-9):
            out.append("range and point_guess do not lie under upper_bound (lo <= point <= hi <= bound)")
        if doc["decided_by"] == "rule":
            rule = "go" if doc["upper_bound"] >= doc["threshold"] else "no-go"
            if doc["decision"] != rule:
                out.append(f"a rule decision must be {rule!r} for upper_bound "
                           f"{doc['upper_bound']:g} against threshold {doc['threshold']:g}")
    elif name == "try.v1":
        if doc["kept"] != (doc["why"] == "kept"):
            out.append("`why` is kept iff `kept`")
        ab = doc["ab"]
        # An accuracy red is the one try never timed: the reference gate refused the candidate. Every
        # other try ran the A/B, a series stopped red or void included, and records the runs that ran.
        if (ab is None) != (doc["why"] == "accuracy"):
            out.append(f"`ab` is null iff `why` is accuracy, the one try never timed (ab "
                       f"{'null' if ab is None else 'recorded'}, why {doc['why']})")
        if ab is not None:
            out += _ab_problems(ab, kept=doc["kept"])
        elif doc["kept"]:
            out.append("kept with no A/B timing")
        out += _stopped_problems(doc)
    elif name == "milestone.v1":
        if doc["tag"] != f"level/{doc['level']}":
            out.append(f"tag {doc['tag']!r} is not level/{doc['level']}")
    return out


def load(path: Path, schema_name: str) -> dict:
    """Read and check one level record. Raises LevelError; never returns empty."""
    p = Path(path)
    try:
        doc = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, ValueError) as e:
        raise LevelError(f"{p}: unreadable ({type(e).__name__})") from None
    try:
        jsonschema.validate(doc, schema(schema_name), cls=jsonschema.Draft7Validator)
    except jsonschema.ValidationError as e:
        where = "/".join(str(x) for x in e.absolute_path) or "<root>"
        raise LevelError(f"{p}: {where}: {schema_problem(e)}") from None
    if schema_name == "runtime.v1":
        bad = runtime_problems(doc)
        if bad:
            raise LevelError(f"{p}: " + "; ".join(bad))
    bad = _semantic(doc, schema_name)
    if bad:
        raise LevelError(f"{p}: " + "; ".join(bad))
    return doc


def registered_forecast(root: Path, level: str) -> dict:
    """The level's forecast as core.forecast.registered verifies it: committed in HEAD, made by
    the rule from its cited profile under the scope's threshold, or decided by a counted
    level_go. Its rule_version is absent (rule 1) or a rule this core knows, never a later or a
    malformed one: earlier_rule takes every rule but RULE_VERSION as earlier, so a forecast naming
    rule 3, "2" or 1 written out is refused here, before it reaches earlier_rule (review 39 of
    r356, F2). Raises LevelError."""
    from core import forecast as fc_mod  # it imports this module
    from core.gitenv import GitError
    try:
        doc = fc_mod.registered(root, level)
        fc_mod.doc_rule(doc)   # absent (rule 1) or a rule this core knows; else Refused
    except (fc_mod.ForecastError, GitError) as exc:
        raise LevelError(str(exc)) from None
    return doc


def _try_order_problems(root: Path, level: str, want: str) -> list[str]:
    """Every try of `level` must come after the forecast's last change (pre-registration).

    The order is read from git, over the tries directory's whole history: a try that was committed
    and later deleted still counts, so removing the evidence does not reopen the skip. Every commit
    that touched the directory, the first one included, must have the forecast's last change as a
    strict ancestor; a try file present but not committed is refused."""
    from core import gitenv
    tdir = tries_dir(root, level)
    trel = tdir.relative_to(root).as_posix()

    def commits(rel: str) -> list[str]:
        # --full-history: a side branch that adds and deletes a try is not simplified away by the merge;
        # :(literal): a try named with glob characters matches itself only
        proc = gitenv.run(root, "rev-list", "--full-history", "HEAD", "--", f":(literal){rel}")
        return proc.stdout.split() if proc.returncode == 0 else []

    out = []
    try:
        touched = commits(trel)
        present = sorted(p for p in tdir.iterdir()) if tdir.is_dir() else []
        if not touched and not present:
            return []
        last = commits(want)[:1]
        if not last:
            return [f"{want} is not committed: the forecast cannot be shown to come first"]
        for p in present:
            rel = p.relative_to(root).as_posix()
            if not commits(rel):
                out.append(f"{rel} is not committed: the forecast cannot be shown to come first")
        for sha in touched:
            if sha == last[0] or gitenv.run(root, "merge-base", "--is-ancestor", last[0],
                                            sha).returncode != 0:
                out.append(f"{trel} changed in {sha[:12]}, not after {want} last changed: the forecast "
                           f"was not registered before the level's first try")
                break
    except gitenv.GitError as exc:
        out.append(f"the try order cannot be read: {exc}")
    return out


def earlier_rule(fc: dict) -> int | None:
    """The forecast rule the forecast `fc` was made under when it is not the rule core.forecast make
    uses now, else None. A no-go of an earlier rule skips no level: the level is attempted. The one
    test _skip_problems and core.phase both use."""
    from core import forecast as fc_mod  # it imports this module
    # registered() reads a forecast back under the rule it names, so a hand-committed one
    # without rule_version would choose rule 1's narrow L3; only the current rule skips
    rule = fc.get("rule_version", 1)
    return None if rule == fc_mod.RULE_VERSION else rule


def skips(fc: dict, attempt: object) -> bool:
    """Whether the registered forecast `fc` skips its level under optimization.attempt `attempt`:
    by_forecast, a decision other than go, made under the current rule (earlier_rule None). The one
    rule core.phase offers the not-attempted close by and core.milestone try refuses a try by, so
    the phase line and the try never disagree: an earlier rule's no-go is tried (review 40, r396)."""
    return attempt == "by_forecast" and fc.get("decision") != "go" and earlier_rule(fc) is None


def _skip_problems(root: Path, level: str, doc: dict) -> list[str]:
    """Why a not_attempted milestone is not backed by a no-go forecast under attempt: by_forecast."""
    fpath = forecast_path(root, level)
    want = fpath.relative_to(root).as_posix()
    out = []
    if doc["forecast"]["path"] != want:
        out.append(f"it cites {doc['forecast']['path']!r}, not the level's forecast {want}")
    try:
        data = fpath.read_bytes()
    except OSError:
        return out + [f"there is no forecast at {want}"]
    if hashlib.sha256(data).hexdigest() != doc["forecast"]["sha256"]:
        out.append(f"{want} is not the forecast it cites (sha256 differs)")
    try:
        fc = registered_forecast(root, level)
    except LevelError as exc:
        return out + [f"{want} is not a registered forecast: {exc}"]
    if not fc.get("registered_at"):
        out.append(f"{want} has no registered_at: core.forecast register never wrote it")
    if fc["level"] != level or fc["decision"] != "no-go":
        out.append(f"{want} is a {fc['decision']} for {fc['level']}, not a no-go for {level}")
    rule = earlier_rule(fc)
    if rule is not None:
        from core import forecast as fc_mod  # it imports this module
        out.append(f"{want} was made under forecast rule {rule}, not rule {fc_mod.RULE_VERSION}: "
                   f"a no-go of an earlier rule skips no level")
    out += _try_order_problems(root, level, want)
    from core import scope as sc   # the attempt is read only through a verified freeze (review 46 on r434)
    try:
        opt = sc.load_frozen(root).get("optimization")
    except sc.ScopeError as exc:
        return out + [f"{SCOPE_FILE} does not set optimization.attempt: by_forecast through a verified freeze ({exc})"]
    if not isinstance(opt, dict) or opt.get("attempt") != "by_forecast":
        out.append(f"{SCOPE_FILE} does not set optimization.attempt: by_forecast")
    return out


def closed(root: Path) -> list[str]:
    """The levels with a valid milestone file, in level order (gaps included)."""
    out = []
    for level in LEVELS:
        path = milestone_path(root, level)
        if path.exists():
            doc = load(path, "milestone.v1")
            if doc["level"] != level:
                raise LevelError(f"{path}: records level {doc['level']!r}, not {level!r}")
            if doc["status"] == "not_attempted":
                bad = _skip_problems(Path(root), level, doc)
                if bad:
                    raise LevelError(f"{path}: not_attempted, but " + "; ".join(bad))
            out.append(level)
    return out


def highest_closed(root: Path) -> str | None:
    """The last level of the unbroken run L1, L2, ... of closed levels."""
    done = set(closed(root))
    top = None
    for level in LEVELS:
        if level not in done:
            break
        top = level
    return top


def gaps(root: Path) -> list[str]:
    """Closed levels above an open one: recorded, but never counted."""
    top = highest_closed(root)
    above = LEVELS[LEVELS.index(top) + 1:] if top else LEVELS
    return [lv for lv in closed(root) if lv in above]


def next_level(root: Path, wanted: str | None) -> str | None:
    """The first level above highest_closed, up to `wanted`; None when there is none."""
    if wanted is None:
        return None
    _level(wanted)
    top = highest_closed(root)
    nxt = LEVELS[0] if top is None else (LEVELS[LEVELS.index(top) + 1] if top != LEVELS[-1] else None)
    if nxt is None or LEVELS.index(nxt) > LEVELS.index(wanted):
        return None
    return nxt
