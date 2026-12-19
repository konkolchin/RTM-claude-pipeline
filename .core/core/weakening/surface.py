"""The test surface: a fence around everything that decides what is tested and what counts as passing.

A detector that enumerates weakening forms is always one form behind an agent told to make
things green. So the gate is turned round: the project declares its TEST SURFACE as data
(project.yaml `test_surface`, a protected key under the freeze) - globs for test sources,
conftest and runner configuration, the build files' test lists, comparison scripts and their
thresholds, reference inputs and input decks, expected-value files. Every patch of the series is
then judged in one of three outcomes:

  pass                  the series touches nothing in the surface;
  weakening_found       it touches the surface and a recognised weakening rule matches
                        (core.weakening.detect): fail, class port;
  test_surface_touched  it touches the surface in any other way: escalated, class hitl - not
                        green and not a port red. A human decides; only decisions recorded for
                        these exact changes (approve_test_surface_change) let the gate pass, and
                        the pass names who approved each.

What an approval covers. Each touched file of each patch is one SURFACE CHANGE, keyed by its
change_sha256 (change_key): the file's paths and its diff as git apply reads it - the extended
headers, and every hunk's context, removed and added lines in order - with what only says WHERE
out: the hunk's line numbers and heading, the diff --git / --- / +++ lines (their paths are hashed
as parsed), and the index line's blob ids when the file has hunks (a file with none, a binary,
keeps its index line: it is all that names the content). The context
lines stay: they are where git apply places a change, so one approval does not carry the same
edit to another test of the file among other lines. Among the same lines it would: so a change
is approved by its key only where it is placed (_place) - its old lines occur once in the file
as the series leaves it, read from the pinned commit - and each touched entry carries `lines`,
the line each hunk lands at, or `unplaced` and why; a change not placed, like one that recurs,
passes only on an approval of the series itself. The person approves a series once; the record names the keys
of the changes not yet approved ("approve changes sha256:K ..."). A later series passes when
every surface change it holds is approved - re-ordered, a patch added, renamed or amended
elsewhere - and the pass names those approvals; a new or altered change asks again, and so does
a hunk whose own or neighbouring test lines moved. An answer naming the series hash
("approve sha256:S", surface_sha256), as recorded before change keys, still approves exactly
that series. A file the parser cannot read is keyed over every line as read, numbers in. A
hunk line ending in a carriage return keeps it in its key: git apply writes it into the file.

Globs match the paths INSIDE the patches, as `git apply -p1` reads them (relative to the
component's source tree, where a port's tests live). `**` spans directories, `*` and `?` stay
within one. A path the detector's own test-file pattern recognises (test_*.py, *_test.cc,
conftest.py, ...) is in the surface whatever the globs say; so is a file whose header cannot be
read. The project's own files (refs/, adapters/, selftest/) are bound by the freeze, not here.

A BUILD file the globs match (CMakeLists.txt, *.cmake, Makefile, *.mk, pyproject.toml, setup.cfg)
is judged by its changed lines, not as a whole (core.weakening.buildfile): a change is in the
surface when a changed line holds test, expected, reference, toleran or threshold in any word, or
check anywhere but in git checkout (make check, check_all, CHECK_ARGS, distcheck) -- in a CMake
line, one of CMake's configure probes in its own place set aside first (the command it calls,
check_language(HIP); the module include() loads, include(CheckLanguage); message(CHECK_START)),
where the parser too sees that probe's command start on the line, by a name the file does not
redefine --,
names a path in the surface, is or lies in a test-defining construct (add_test, enable_testing,
include(CTest), add_subdirectory(tests), set_tests_properties, a Makefile test target and its
recipe, a pytest / coverage / tox section) or in the guard of a block around one, or sets or
tests a variable such a construct of the same file reads. A build search path, a language, a
dependency pin pass. In doubt the whole file is the surface, as before: the file's text at the
component's pinned commit cannot be read without a fetch, a hunk does not apply to it exactly,
it cannot be tokenised, a rename, delete, binary or whole-file rewrite, a build file under a
directory named for tests or fenced as a directory. Pure test configuration (pytest.ini,
tox.ini, conftest.py, CTestTestfile.cmake) and everything under a test directory stay whole.

What this gate cannot see, stated: anything outside the globs passes - a data file or a helper
the tests read that the project did not list can be changed by a patch, and the gate says pass
(the freeze prints the surface with that sentence). Equally: a patch OUTSIDE the surface that defeats a test - a
product-code branch that detects the test and returns the expected value. The selftest's
out_of_tolerance case and the remote reproduction are the defences against that. In a build
file judged by its lines: a variable set in ONE build file (an include()d .cmake, a
pyproject cmake.args) and read by a test construct of ANOTHER passes unless its line names the
keyword (ENABLE_TESTING, BUILD_TESTING and *_TESTS do); so does one a CMake module sets
implicitly (<Pkg>_FOUND), and what an included .mk or .cmake file holds (the include line of a
Makefile with test targets stops; its content is judged as its own file). A name computed at
configure time (a ${..}, $CACHE{..} or $ENV{..} reference) where set(), list(), option(), a
find_*(), a property setter or an OUTPUT_VARIABLE-like keyword names what it sets stops in every
CMake build file, a helper's set(${out} .. PARENT_SCOPE) too: its caller names the variable, at
a call the patch need not touch. It passes as the output of string() or
file(), and as a Makefile reference built from another ($($(X)_ARGS)). The emulator every test
runs under (CROSSCOMPILING, EMULATOR) and cmake_language() stop in any build file. A function
or macro of ANOTHER file that takes a probe's name (check_language) is not seen: its call is read
as the probe's, as a call of any function defined elsewhere is read by its own line.

`decided_by` in the decision log is self-declared: the log records who said they decided, it does
not authenticate them. An AI is refused by core.loop.autonomy (the question is reserved).
"""
from __future__ import annotations

import hashlib
import json
import posixpath
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import NamedTuple

from core.weakening import detect

APPROVE_QUESTION = "approve_test_surface_change"
PASS, WEAKENING_FOUND, TEST_SURFACE_TOUCHED = "pass", "weakening_found", "test_surface_touched"

# What init_project's template offers; a project edits it. Paths are inside the component trees.
DEFAULT_SURFACE = (
    "**/test/**", "**/tests/**", "**/testing/**", "**/unittest/**", "**/unittests/**",
    "**/test_*.py", "**/*_test.py", "**/*_test.cc", "**/*_test.cpp", "**/*_test.cu", "**/*_test.hip",
    "**/conftest.py", "**/pytest.ini", "**/setup.cfg", "**/tox.ini", "**/pyproject.toml",
    "**/CMakeLists.txt", "**/*.cmake", "**/CTestTestfile.cmake", "**/Makefile", "**/*.mk",
    "**/*.deck", "**/*.inp", "**/expected*", "**/reference*", "**/*.ref",
)


def glob_regex(glob: str) -> re.Pattern:
    """A path glob as a regex over a whole relative path: `**/` any directories (or none),
    `**` anything, `*` within one component, `?` one character within one component."""
    out, i = [], 0
    while i < len(glob):
        if glob.startswith("**/", i):
            out.append(r"(?:[^/]+/)*")
            i += 3
        elif glob.startswith("**", i):
            out.append(r".*")
            i += 2
        elif glob[i] == "*":
            out.append(r"[^/]*")
            i += 1
        elif glob[i] == "?":
            out.append(r"[^/]")
            i += 1
        else:
            out.append(re.escape(glob[i]))
            i += 1
    return re.compile("".join(out))


def surface_problems(globs) -> list[str]:
    """Why a declared surface cannot be used (empty, or a glob that is not a plain relative glob)."""
    if not globs:
        return ["project.yaml declares no test_surface: nothing fences what is tested, so no "
                "change to a test could be seen - declare its globs (init_project's template lists "
                "the common ones)"]
    problems = []
    for g in globs:
        if not isinstance(g, str) or not g or g.startswith("/") or ".." in g.split("/") or "\0" in g:
            problems.append(f"test_surface glob {g!r} is not a relative path glob")
    return problems


def _irregular(path: str) -> bool:
    """A path whose spelling another reader could normalise differently: a leading or doubled
    slash, a `.` or `..` component, a trailing slash, a backslash. It is never judged by glob."""
    parts = path.split("/")
    return (path.startswith("/") or "//" in path or path.endswith("/") or "\\" in path
            or any(p in (".", "..") for p in parts))


def in_surface(path: str, globs) -> bool:
    if not path or path == "/dev/null":
        return False
    if "\0" in path or _irregular(path) or detect.TEST_FILE.search(path):
        return True
    return any(glob_regex(g).fullmatch(path) for g in globs)


@dataclass
class Judgement:
    outcome: str
    findings: list[dict] = field(default_factory=list)
    touched: list[dict] = field(default_factory=list)   # {patch, file}
    hunks: list[str] = field(default_factory=list)      # the touched files' diff text, for the human
    surface_sha256: str | None = None
    # touched entries carry change_sha256 (change_key): what an approval of that one change names


def _frame(part: str) -> bytes:
    """One hashed field, length-prefixed: no text (a NUL in a patch included) can shift a boundary."""
    data = part.encode("utf-8", errors="surrogateescape")
    return len(data).to_bytes(8, "big") + data


def _paths(fd: detect.FileDiff) -> list[str]:
    return [p for p in (fd.old_path, fd.new_path, fd.source, fd.destination, *(fd.header_paths or []))
            if p and p != "/dev/null"]


_CHANGE = "test surface change v1"   # framed first: a key is never a hash of anything else


def _key_lines(fd: detect.FileDiff) -> list[str]:
    """The lines a change key is over, in order: the extended headers but the ones that only say
    where (diff --git, ---, +++ by their text, an index line when the file has hunks), and each
    hunk as "@@" and its body exactly (an empty context line as " ", as git apply takes it). A file
    the parser could not read: every line as read."""
    if fd.unreadable:
        return list(fd.raw)
    hunked = any(line.startswith("@@") for line in fd.raw)
    out, inside = [], False
    for line in fd.raw:
        if line.startswith("@@"):                   # a hunk header: a readable body line never starts so
            inside = True
            out.append("@@")
        elif inside:
            out.append(" " if line == "" else line)
        elif line.startswith(("diff --git", "--- ", "+++ ")) or (hunked and line.startswith("index ")):
            continue
        else:
            out.append(line)
    return out


def change_key(fd: detect.FileDiff) -> str:
    """change_sha256 of one touched file's diff: its paths as parsed and _key_lines, framed."""
    paths, lines = _paths(fd), _key_lines(fd)
    digest = hashlib.sha256(_frame(_CHANGE))
    for part in (f"paths {len(paths)}", *paths, f"lines {len(lines)}", *lines):
        digest.update(_frame(part))
    return digest.hexdigest()


_UNSEEN = object()


def _forget(fd: detect.FileDiff, patch: str, images: dict) -> None:
    """The text of every file `fd` names is unknown from here on in its series (_place)."""
    for p in _paths(fd):
        images[(posixpath.dirname(patch), p)] = None


def _place(fd: detect.FileDiff, patch: str, images: dict, base) -> dict:
    """Where the hunks of one touched file's diff land: {"lines": [the line each hunk starts at,
    numbered as in the file before this patch]}, or {"unplaced": why not}; {} for a diff with no
    hunk (a binary names its preimage by its index line; a mode or a pure rename moves no line).

    A key is over the hunks' lines, not their place, so one approval of it would cover the same
    hunk at any place alike. A hunk is placed only where git apply can land it and nowhere else:
    its old lines (context and removed) occur once in the file as the series leaves it before this
    patch - the pinned text (`base(patch, path)`) with the series' earlier hunks applied, in
    `images`; empty for a new file, as git apply creates one only where no file is - where git
    apply's own rules put it (a hunk starting at line 0 or 1 at the start, one
    with no trailing context at the end). Not known, not found, or found more than once: unplaced,
    and the file's text is unknown for the rest of the series."""
    from core.weakening import buildfile
    folder = posixpath.dirname(patch)

    def unplaced(why: str) -> dict:
        _forget(fd, patch, images)
        return {"unplaced": why}

    hs = None if fd.unreadable else buildfile.hunks(fd.raw)
    if hs is None:
        return unplaced("the parser cannot read it")
    src = fd.source or fd.old_path
    dst = fd.destination or fd.new_path
    if fd.binary:
        _forget(fd, patch, images)
        return {}
    if src == "/dev/null":
        cur = []                                     # git apply creates a file only where none is
    else:
        cur = images.get((folder, src), _UNSEEN)
        if cur is _UNSEEN:
            text = base(patch, src) if base is not None and src else None
            cur = buildfile.split_lines(text) if isinstance(text, str) else None
    if cur is None:
        return unplaced("the file's text before this patch is not known (no pinned text read, or an earlier "
                        "change left it unknown)")
    lines, delta = [], 0
    for n, h in enumerate(hs, 1):
        old = [text for op, text in h.ops if op != "+"]
        new = [text for op, text in h.ops if op != "-"]
        trailing = next((i for i, (op, _) in enumerate(reversed(h.ops)) if op != " "), len(h.ops))
        last = len(cur) - len(old)
        starts = list(range(0, min(last, 0) + 1) if h.old_start <= 1 else range(last + 1))
        if not trailing:
            starts = [i for i in starts if i == last]
        found = []
        for i in starts:
            if cur[i:i + len(old)] == old:
                found.append(i)
                if len(found) > 1:
                    return unplaced(f"its hunk {n}: the lines it replaces occur more than once in the file")
        if not found:
            return unplaced(f"its hunk {n} does not apply to the file as the series leaves it")
        i = found[0]
        cur = cur[:i] + new + cur[i + len(old):]
        lines.append(i + 1 - delta)
        delta += len(new) - len(old)
    if fd.renamed or fd.deleted or dst == "/dev/null":
        images[(folder, src)] = None
    if dst and dst != "/dev/null":
        images[(folder, dst)] = cur
    return {"lines": lines} if lines else {}


def judge(series: list[tuple[str, str]], globs, base=None) -> Judgement:
    """`series`: (patch name, patch text) in apply order. The outcome, the rule findings, the
    surface files touched, each with its change_sha256 (change_key), and the sha256 over them:
    everything AHEAD of the patch in the series (which fixes its position too), its name, the
    file and its full diff text, in order - the series hash, which an answer recorded before
    change keys names; it never carries to another series, re-ordered or amended.

    A build file in the surface is judged by its changed lines (core.weakening.buildfile) when
    `base(patch name, path)` gives its text before the series; without `base`, or when it gives
    None, the file is judged whole. A touched entry so judged carries `why`: the changed lines
    that put it in the surface and the rule each met."""
    from core.weakening import buildfile
    findings, touched, hunks = [], [], []
    digest = hashlib.sha256()
    digest.update(_frame(f"series of {len(series)}"))
    before = hashlib.sha256()   # every patch ahead of this one: what its hunks apply on top of
    texts: dict = {}            # each build file's text, patch to patch (buildfile.judge_file)
    images: dict = {}           # each touched file's lines, patch to patch (_place)
    for name, text in series:
        ahead = before.hexdigest()
        before.update(_frame(name) + _frame(text))
        for fd in detect.parse(text):
            for f in detect.scan_filediff(fd):
                findings.append({"patch": name, "rule": f.rule, "file": f.file, "detail": f.detail})
            paths = _paths(fd)
            if fd.unreadable or not paths or any(in_surface(p, globs) for p in paths):
                where = _place(fd, name, images, base)
                why = buildfile.judge_file(fd, globs, name, texts, base)
                if why == []:
                    continue                         # a build file whose changed lines define no test
                file = fd.new_path if fd.new_path and fd.new_path != "/dev/null" else (fd.old_path or "?")
                touched.append({"patch": name, "file": file, "change_sha256": change_key(fd), **where,
                                **({"why": why} if why else {})})
                body = "\n".join(fd.raw)
                hunks.append(f"=== {name}: {file}\n" + "".join(f"# {w}\n" for w in why or ()) + body)
                for part in (ahead, name, file, body):
                    digest.update(_frame(part))
            else:
                _forget(fd, name, images)    # changed outside the surface: moved in later, its pinned text is stale
    sha = digest.hexdigest() if touched else None
    if findings:
        return Judgement(WEAKENING_FOUND, findings, touched, hunks, sha)
    if touched:
        return Judgement(TEST_SURFACE_TOUCHED, findings, touched, hunks, sha)
    return Judgement(PASS)


def touched_line(t: dict) -> str:
    """One touched entry as a problem line: the file, and for a build file judged by its lines
    the first few changed lines that put it in the surface."""
    why = t.get("why") or []
    more = f" (and {len(why) - 3} more)" if len(why) > 3 else ""
    return f"{t['patch']}: {t['file']} is in the test surface" + (": " + "; ".join(why[:3]) + more if why else "")


def frozen_surface(root: Path, rev: str = "HEAD") -> list[str] | None:
    """test_surface as it stood in the FREEZE commit's project.yaml - united over the first freeze
    and every re-freeze after it - read from git; None when
    `rev` holds no freeze artifact. After a freeze the fence is this surface united with the
    current one: narrowing project.yaml after the freeze fences nothing less (widening is
    honoured). Before any freeze nothing binds the surface: it becomes binding when the person
    sees it printed by the freeze command. A freeze artifact that cannot be read raises."""
    import yaml
    from core import frozen, gitenv
    rel = f"{frozen.EVIDENCE_DIRNAME}/{frozen.ARTIFACT_NAME}.json"
    if gitenv.run(Path(root), "rev-parse", "-q", "--verify", f"{rev}^{{commit}}").returncode != 0:
        return None                                  # no commit yet (a project's first): no freeze either
    if gitenv.read_blob(Path(root), rev, rel) is None:
        sums = f"{frozen.REFS_DIRNAME}/{frozen.SUMS_NAME}"
        ever = gitenv.run(Path(root), "rev-list", "--full-history", "-n", "1", rev, "--", rel, sums)
        if ever.returncode != 0 or ever.stdout.strip():
            # a freeze was made in this history (its artifact or SHA256SUMS was committed once): gone now,
            # the frozen surface cannot be read, so nothing is judged against a narrower one
            raise ValueError(f"the history of {rev} holds a freeze, but {rev} holds no freeze artifact: the "
                             f"frozen surface cannot be read")
        return None
    art, problems = frozen._read_freeze_at(Path(root), rev)
    if art is None:
        raise ValueError("the freeze artifact cannot be read: " + "; ".join(problems))
    forged = frozen._artifact_in_git(Path(root), art["payload"]["refs_commit"], rev=rev, worktree=False)
    if forged:  # committed more than once, or not directly on the freeze commit
        raise ValueError("the freeze artifact does not hold: " + "; ".join(forged))
    # Every freeze of the history, the first and each re-freeze the person decided: a re-freeze
    # never narrows the fence, as narrowing project.yaml after a freeze never does.
    links, _ = frozen.freeze_links(Path(root), rev)
    globs: list[str] = []
    for _, payload in links:
        blob = gitenv.read_blob(Path(root), payload["refs_commit"], "project.yaml")
        if blob is None:
            raise ValueError("the freeze commit holds no project.yaml")
        value = (yaml.safe_load(blob.decode("utf-8")) or {}).get("test_surface") or []
        if not isinstance(value, list):
            raise ValueError("the frozen project.yaml's test_surface is not a list")
        globs += [str(g) for g in value if str(g) not in globs]
    return globs


def fence(current, frozen_globs) -> list[str]:
    """The globs judged: the frozen surface united with the current one (frozen first)."""
    out = []
    for g in list(frozen_globs or []) + list(current or []):
        if g not in out:
            out.append(g)
    return out


def approval_answer(sha: str) -> str:
    """The answer that approves one whole series by its surface_sha256: the form recorded before
    change keys, still read (approval)."""
    return f"approve sha256:{sha}"


def changes_answer(keys) -> str:
    """The answer that approves each surface change named, by its change_sha256."""
    return "approve changes " + " ".join(f"sha256:{k}" for k in keys)


_SHA = re.compile(r"[0-9a-f]{64}")
_CHANGES = re.compile(r"approve changes((?: sha256:[0-9a-f]{64})+)")


def _named(answer) -> list[str]:
    """The change keys a changes_answer names; [] for any other text."""
    m = _CHANGES.fullmatch(answer) if isinstance(answer, str) else None
    return [k[len("sha256:"):] for k in m.group(1).split()] if m else []


def _decisions(log: Path, wanted) -> list[dict]:
    """The log's entries for APPROVE_QUESTION whose answer `wanted` takes, decided by someone
    other than "ai" and accepted by the host (signed, where its trust root requires it), in log
    order. An unreadable log: none."""
    from core import decisions
    try:
        lines = Path(log).read_text(encoding="utf-8").splitlines()
    except OSError:
        return []
    out = []
    for line in lines:
        try:
            entry = json.loads(line)
        except ValueError:
            continue
        if (isinstance(entry, dict) and entry.get("question") == APPROVE_QUESTION
                and wanted(entry.get("answer"))
                and isinstance(entry.get("decided_by"), str)
                and entry["decided_by"].strip().lower() not in ("", "ai")
                and decisions.accepted(log, entry)):   # signed, where the host's trust root requires it
            out.append(entry)
    return out


def approval(log: Path, sha: str | None) -> dict | None:
    """The recorded human decision approving exactly this series by its surface_sha256, or None.

    Only an entry for APPROVE_QUESTION whose answer names this sha256 (approval_answer), decided
    by someone other than "ai", counts; the last such entry wins. An unreadable log approves
    nothing. Where the host has a trust root, only a line the person signed counts (core.decisions)."""
    if not sha:
        return None
    found = None
    for entry in _decisions(log, lambda answer: answer == approval_answer(sha)):
        found = {"by": entry["decided_by"], "at": entry.get("at"), "surface_sha256": sha}
    return found


def change_approvals(log: Path, keys) -> dict[str, dict]:
    """Each of `keys` (change_sha256) a recorded human decision names (changes_answer), with who
    decided it and when: {key: {by, at}}; the last entry naming a key wins. The rules of approval."""
    want = {k for k in keys if isinstance(k, str) and _SHA.fullmatch(k)}
    found: dict[str, dict] = {}
    if not want:
        return found
    for entry in _decisions(log, lambda answer: bool(want.intersection(_named(answer)))):
        for key in _named(entry["answer"]):
            if key in want:
                found[key] = {"by": entry["decided_by"], "at": entry.get("at")}
    return found


class Approvals(NamedTuple):
    passed: dict | None     # what lets the series pass: payload.approved, or None
    missing: list[dict]     # the touched entries no recorded approval names
    known: list[dict]       # the touched entries one names, each with its by and at
    repeated: tuple = ()    # the change keys that recur in this series: no change approval covers them
    alike: tuple = ()       # the change keys of changes not placed (_place): no change approval covers them


def approvals(log: Path, judged: Judgement) -> Approvals:
    """What the decision log approves of a test_surface_touched judgement. It passes when an
    answer names its series hash (approval: passed is that approval), or when every touched
    entry's change_sha256 is named by one (change_approvals): passed then carries `changes`, each
    touched entry with who approved it and when, `by` every name in order of first use, `at` the
    latest moment, and the series' surface_sha256. Any other outcome, a touched entry without a
    key, an unreadable log: nothing passes.

    A change whose key recurs in the series (the same edit made twice)
    is never approved by its key: one approval of the change does not cover its repeat, so such
    a series passes only on an approval of the series itself (`repeated` names those keys). So
    does a change that is not placed (`unplaced`, _place): its lines occur at more than one place,
    or the file's text is not known, so an approval of its key cannot say where it lands (`alike`
    names those keys)."""
    touched = list(judged.touched)
    if judged.outcome != TEST_SURFACE_TOUCHED or not touched or not judged.surface_sha256:
        return Approvals(None, touched, [])
    keys = [t.get("change_sha256") for t in touched]
    repeated = tuple(sorted({k for k in keys if isinstance(k, str) and keys.count(k) > 1}))
    alike = tuple(sorted({t["change_sha256"] for t in touched if "lines" not in t and t.get("unplaced")
                          and isinstance(t.get("change_sha256"), str) and t["change_sha256"] not in repeated}))
    whole = approval(log, judged.surface_sha256)
    found = change_approvals(log, [k for k in keys if k not in repeated and k not in alike])
    known = [{**t, **found[t["change_sha256"]]} for t in touched if t.get("change_sha256") in found]
    missing = [t for t in touched if t.get("change_sha256") not in found]
    if whole is not None:
        return Approvals(whole, [], known, repeated, alike)
    if missing:
        return Approvals(None, missing, known, repeated, alike)
    names: list[str] = []
    for k in known:
        if k["by"] not in names:
            names.append(k["by"])
    moments = [k["at"] for k in known if isinstance(k.get("at"), str)]
    changes = [{"patch": k["patch"], "file": k["file"], "change_sha256": k["change_sha256"],
                "by": k["by"], "at": k.get("at")} for k in known]
    return Approvals({"by": ", ".join(names), "at": max(moments) if moments else None,
                      "surface_sha256": judged.surface_sha256, "changes": changes}, [], known)


def printable(value) -> str:
    """`value` as text with every character a terminal would act on escaped."""
    return "".join(ch if ch.isprintable() else repr(ch)[1:-1] for ch in str(value))


def known_line(k: dict) -> str:
    """One touched entry an approval names, as a line of a stop. The name and the moment come from
    the decision log: they are printed escaped."""
    return f"{k['patch']}: {k['file']}: already approved by {printable(k.get('by'))} at {printable(k.get('at'))}"


def repeated_lines(got: Approvals) -> list[str]:
    """One line of a stop for each change that recurs in the series, naming where it is first made."""
    out = []
    for key in got.repeated:
        first = next((t for t in got.missing if t.get("change_sha256") == key), None)
        if first is not None:
            out.append(f"{first['patch']}: {first['file']}: this change recurs in the series; an approval of "
                       f"the change does not cover its repeat, so the approval is for this series as a whole")
    return out


def alike_lines(got: Approvals) -> list[str]:
    """One line of a stop for each change not placed (_place), naming why."""
    out = []
    for t in got.missing:
        if t.get("change_sha256") in got.alike and t.get("unplaced"):
            out.append(f"{t['patch']}: {t['file']}: {t['unplaced']}; an approval of the change cannot say where it "
                       f"lands, so the approval is for this series as a whole")
    return out


def place_text(t: dict) -> str:
    """Where a touched entry's hunks land (_place), for the person: "" when it has no hunk."""
    if t.get("lines"):
        return ("at line " if len(t["lines"]) == 1 else "at lines ") + ", ".join(str(n) for n in t["lines"])
    return f"not placed: {t['unplaced']}" if t.get("unplaced") else ""


def stop_lines(got: Approvals) -> list[str]:
    """The lines of a stop before its last: the changes no approval names, the ones that recur, the
    ones not placed, and the ones already approved and by whom."""
    return ([touched_line(t) for t in got.missing] + repeated_lines(got) + alike_lines(got)
            + [known_line(a) for a in got.known])
