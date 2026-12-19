"""Build files judged by what a patch changes in them, not as a whole.

A build file -- CMake (CMakeLists.txt, *.cmake), a Makefile (Makefile, makefile, GNUmakefile, *.mk),
pyproject.toml, setup.cfg -- holds the test definitions AND the build: search paths, languages,
dependencies. Fenced whole, every build change of a port stopped for a human (a cmake search path,
HIP chosen when a HIP compiler is passed, a pinned checkout of an empty submodule) though none
touched a test. So a build file the test surface's globs match is judged by its changed lines. A
change is in the surface when a changed line (removed, judged in the file before the patch, or
added, judged in the file after it):

  keyword    holds test, expected, reference, toleran or threshold anywhere in a word (BUILD_TESTING,
             pytest, ctest, a tolerance), or check anywhere but in git's checkout (make check,
             check_all, checkall, CHECK_ARGS, distcheck, --check). In a CMake line one of CMake's
             configure probes in its own place is set aside first: the command the line calls
             (check_language(HIP), check_cxx_compiler_flag(..), cmake_push_check_state(..),
             check_required_components(..)), the module include() loads (include(CheckLanguage)),
             the mode message() starts with (message(CHECK_START ..)) -- what a HIP port's
             ordinary build holds -- where the parser, too, sees that probe called, by a name no
             function or macro of the file redefines. The same keyword names a test NAME, with no
             probe set aside -- a target, a directory, a build file's own name, what
             add_subdirectory() names: check_all, checkall, check_pass:, add_custom_target(check_fail),
             CheckHIP.cmake;
  path       names a path in the surface (relative to the file's directory, or any tail of it, a
             ${VAR} or $(VAR) prefix dropped) -- a build file named so is judged by its own lines;
  construct  is, or lies in, a test-defining construct, or in the header or end of a block that
             encloses one; or the test constructs with their guards differ before and after; or it
             is a return()/break()/continue() of a CMake file that holds a test construct:
               CMake: add_test, enable_testing, set_tests_properties, set_property(TEST ...),
                 include(CTest|GoogleTest|Catch|doctest|a test path), *_discover_tests, *_add_tests,
                 catch_*, any command named *test* (the runners' own families), add_subdirectory of a
                 test path, add_custom_target of a test-named target, a function or macro that
                 calls one (its calls are constructs too), and a function or macro that redefines
                 a command a construct uses;
               Makefile: a test-named target, its recipe, and the prerequisites only it reaches
                 (not the default goal's, all's or install's);
               pyproject.toml / setup.cfg: any line of a section or key whose dotted name matches
                 the keyword or coverage / tox / nox ([tool.pytest.ini_options], [tool:pytest],
                 [coverage:run], a tool.pytest... dotted key, a continuation line of one);
  variable   lies in a command that sets or tests a variable a test construct of the file reads
             (before or after the patch), directly or through a chain of set()s and guards: if()
             around add_test, a set() feeding it, the target add_test runs, a Makefile variable a
             test recipe expands.

In doubt the whole file is the surface, as before: the file's text before the series cannot be read
(the component's source is neither a local repository nor already in the core's mirror -- this
reader never fetches), a hunk does not apply to it exactly, the file cannot be tokenised, a rename,
copy, delete or binary, a whole-file rewrite, a build file under a test-named directory or one a
glob fences as a directory, a test-named build file, pure test configuration (pytest.ini, tox.ini,
conftest.py, CTestTestfile.cmake: not judged here at all).

What this cannot see, stated: a variable set in ONE build file and read by a test construct in
ANOTHER (an include()d .cmake setting the guard of add_subdirectory(tests) in CMakeLists.txt) unless
its line names the keyword; a variable a CMake module sets implicitly (find_package's <Pkg>_FOUND);
a Makefile include. The keyword catches the usual names (ENABLE_TESTING, BUILD_TESTING, *_TESTS,
WITH_CHECKS, CHECK_ARGS); the reproduction and the selftest's out_of_tolerance case stay the
defences behind it. In doubt the keyword stops: a checkpoint, a checksum, cppcheck, an install path
or a name holding check (rocm_check_x), a probe's name out of its place (a comment, a target, a
function, an argument line of another call), a project's own probe (check_hip(), CheckHIP.cmake, a
check_language() the file defines) stop for the person, as before. A function of another file
that takes a probe's name is not seen: its call is read as the probe's.
"""
from __future__ import annotations

import functools
import os
import posixpath
import re
import subprocess
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

from core.weakening.detect import CONTROL

# The keyword, for a name and a line alike. These stems count anywhere in a word, and so does check
# but in checkout (git's): check, check_all, checkall, CHECK_ARGS, distcheck, --check, check_pass,
# CheckLanguage. A NAME -- a Makefile target, add_custom_target's, a directory, a file's stem --
# holding check is a test name, whatever it spells.
#
# A LINE of a CMake file is read once more first: one of CMake's configure probes in its own place
# is set aside (line_keyword). Its place is where only a probe can be, one per line as CMake's
# grammar has it: the command the line calls (check_cxx_compiler_flag(..), check_language(..),
# cmake_push_check_state(..), check_required_components(..)), the module include() loads
# (include(CheckCXXCompilerFlag), include(CMakePushCheckState)) and the mode message() starts with
# (message(CHECK_START ..), CHECK_PASS, CHECK_FAIL). The text and the parser must agree: PROBE_PLACE
# matches at the line's start, AND the command the parser sees starting on that line is the probe,
# one no function or macro of the file redefines (CMakeView.probe_lines). Anywhere else -- an
# argument line of another call, a target, a directory, a variable, a function's name, a comment, a
# Makefile -- a probe's name counts like any check. A project's own check_hip() or CheckHIP.cmake
# is no probe: it stops.
STEMS = r"test|expected|reference|toleran|threshold"
KEYWORD = re.compile(f"{STEMS}|check(?!out)", re.I)
SECTION = re.compile(KEYWORD.pattern + r"|coverage|tox|nox", re.I)
_WORD = r"[A-Za-z0-9_]"
_PROBE_WHAT = ("compiler_flag", "source_compiles", "source_runs", "symbol_exists", "function_exists", "include_file",
               "include_files", "include_file_cxx", "ipo_supported", "language", "library_exists", "linker_flag",
               "pie_supported", "prototype_definition", "struct_has_member", "type_size", "variable_exists",
               "accepts_flag")


def _probe(sep: str) -> str:
    """The probes' names, their words joined by `sep`: "_" a command's, "" a module's."""
    what = "|".join(w.replace("_", sep) for w in _PROBE_WHAT)
    return rf"check{sep}(?:(?:c|cxx|fortran|objc|objcxx){sep})?(?:{what})"


PROBE_COMMAND = _probe("_") + r"|check_required_components|cmake_(?:push|pop|reset)_check_state"
PROBE_MODULE = re.compile(_probe("") + r"|CMakePushCheckState", re.I)
PROBE_MODE = re.compile(r"check_(?:start|pass|fail)", re.I)
PROBE_PLACE = re.compile(rf"^([ \t]*)(?:{PROBE_COMMAND})(?=[ \t]*\()"
                         rf"|^([ \t]*include[ \t]*\([ \t]*)(?:{PROBE_MODULE.pattern})(?!{_WORD})"
                         rf"|^([ \t]*message[ \t]*\([ \t]*)(?:{PROBE_MODE.pattern})(?!{_WORD})", re.I)


def line_keyword(text: str, k: str | None, probe: bool = False) -> bool:
    """Whether a changed line holds the keyword. `probe`: the parser sees a configure probe called on
    this line (CMakeView.probe_lines); then, in a CMake file, the probe in its place (PROBE_PLACE) is
    set aside first, once, and the rest of the line is read as any other. Every probe's own text holds
    check, so a place the match takes from another call's argument leaves the probe's check behind."""
    if probe and k == CMAKE:
        text = PROBE_PLACE.sub(lambda m: (m.group(1) or m.group(2) or m.group(3) or "") + " ", text, count=1)
    return KEYWORD.search(text) is not None
PROBE = "zz.aec-probe"          # a child name: is a directory fenced as a whole by some glob?
CMAKE, MAKE, PYPROJECT, SETUPCFG = "cmake", "make", "pyproject", "setup.cfg"
_MAX_REASONS = 40               # per file: enough to show the person, bounded


class Doubt(ValueError):
    """The file cannot be judged by its lines: it is judged whole."""


# --- which files ------------------------------------------------------------------------------

def kind(path: str) -> str | None:
    """The build-file kind of `path`, or None when it is not a build file judged by its lines."""
    name = path.rsplit("/", 1)[-1]
    low = name.lower()
    if low == "ctesttestfile.cmake":
        return None
    if name == "CMakeLists.txt" or low.endswith(".cmake"):
        return CMAKE
    if name in ("Makefile", "makefile", "GNUmakefile") or low.endswith(".mk"):
        return MAKE
    if name == "pyproject.toml":
        return PYPROJECT
    if name == "setup.cfg":
        return SETUPCFG
    return None


@functools.lru_cache(maxsize=4096)
def _rx(glob: str) -> re.Pattern:
    from core.weakening.surface import glob_regex
    return glob_regex(glob)


def _fenced(path: str, globs) -> bool:
    from core.weakening import detect
    return bool(detect.TEST_FILE.search(path)) or any(_rx(g).fullmatch(path) for g in globs)


def by_lines(path: str, globs) -> bool:
    """Whether `path`, in the surface, is judged by its changed lines (else as a whole)."""
    k = kind(path)
    if k is None or "\0" in path:
        return False
    parts = path.split("/")
    if any(p in ("", ".", "..") for p in parts) or "\\" in path:
        return False
    stem = parts[-1]
    if k in (CMAKE, MAKE) and stem not in ("CMakeLists.txt", "Makefile", "makefile", "GNUmakefile"):
        stem = stem.rsplit(".", 1)[0]
    elif k in (PYPROJECT, SETUPCFG):
        stem = ""
    if KEYWORD.search(stem) or any(KEYWORD.search(p) for p in parts[:-1]):
        return False
    folder = "/".join(parts[:-1])
    return not _fenced(f"{folder}/{PROBE}" if folder else PROBE, globs)


def _norm(path: str) -> str | None:
    out = posixpath.normpath(path)
    if out in ("", ".") or out.startswith(("/", "..")):
        return None
    return out


_TOKEN = re.compile(r"[^\s\"'()\[\]{},;=<>|&`]+")
_REF = re.compile(r"\$(?:ENV|CACHE)?\{[^{}]*\}|\$\([^()]*\)|\$<[^<>]*>")


def names_path(line: str, folder: str, globs) -> str | None:
    """The first path `line` names that lies in the surface (a build file judged by its own lines
    excepted), or None. A token is tried relative to `folder`, and every tail of it."""
    text = line
    for _ in range(4):                               # nested ${A_${B}}: strip inside out
        text = _REF.sub("/", text)
    for tok in _TOKEN.findall(text):
        tok = tok.strip(":")
        parts = [p for p in tok.split("/") if p not in ("", ".", "..")]
        if not parts:
            continue
        cands = {"/".join(parts[k:]) for k in range(len(parts))}
        joined = _norm(posixpath.join(folder, tok.lstrip("/"))) if folder else _norm(tok.lstrip("/"))
        if joined:
            cands.add(joined)
        for c in sorted(cands):
            if by_lines(c, globs):
                continue                             # another build file: judged by its own lines
            if _fenced(c, globs) or _fenced(f"{c}/{PROBE}", globs):
                return c
    return None


# --- the series: each file's text before and after each patch -----------------------------------

@dataclass
class Hunk:
    old_start: int
    old_count: int
    new_start: int
    new_count: int
    ops: list = field(default_factory=list)          # (" " | "-" | "+", text)


def hunks(raw: list[str]) -> list[Hunk] | None:
    """The hunks of one file's diff lines (detect.FileDiff.raw), or None when unreadable."""
    from core.weakening.detect import HUNK
    out: list[Hunk] = []
    left_old = left_new = 0
    for line in raw:
        if left_old > 0 or left_new > 0:
            head = line[:1]
            if head in (" ", ""):
                out[-1].ops.append((" ", line[1:]))
                left_old, left_new = left_old - 1, left_new - 1
            elif head == "-":
                out[-1].ops.append(("-", line[1:]))
                left_old -= 1
            elif head == "+":
                out[-1].ops.append(("+", line[1:]))
                left_new -= 1
            elif head != "\\":
                return None
            if left_old < 0 or left_new < 0:
                return None
            continue
        if line.startswith("@@"):
            m = HUNK.match(line)
            if not m:
                return None
            h = Hunk(int(m.group(1)), int(m.group(2)) if m.group(2) is not None else 1,
                     int(m.group(3)), int(m.group(4)) if m.group(4) is not None else 1)
            out.append(h)
            left_old, left_new = h.old_count, h.new_count
    if left_old or left_new:
        return None
    return out


def apply(before: list[str], hs: list[Hunk]) -> tuple[list[str], list[int], list[int]] | None:
    """(after, removed line indices in before, added line indices in after), applying every hunk
    exactly where its header says -- no offset, no fuzz -- or None when one does not apply."""
    after: list[str] = []
    removed: list[int] = []
    added: list[int] = []
    pos = 0
    for h in hs:
        start = h.old_start - 1 if h.old_count > 0 else h.old_start
        if start < pos or start > len(before):
            return None
        after.extend(before[pos:start])
        pos = start
        if len(after) != (h.new_start - 1 if h.new_count > 0 else h.new_start):
            return None
        for op, text in h.ops:
            if op in (" ", "-"):
                if pos >= len(before) or before[pos] != text:
                    return None
                if op == "-":
                    removed.append(pos)
                else:
                    after.append(text)
                pos += 1
            else:
                added.append(len(after))
                after.append(text)
    after.extend(before[pos:])
    return after, removed, added


def split_lines(text: str) -> list[str]:
    lines = text.split("\n")
    if lines and lines[-1] == "":
        lines.pop()
    return lines


UNKNOWN = object()


def judge_file(fd, globs, patch: str, state: dict, base) -> list[str] | None:
    """Why the build file `fd` changes the surface (reasons; [] = it does not), or None when it is
    not judged by its lines here (the caller judges it whole). `state` carries each file's text
    from patch to patch of the series; `base(patch, path)` gives its text before the series."""
    from core.weakening.surface import _paths
    paths = sorted(set(_paths(fd)))
    folder = posixpath.dirname(patch)
    if fd.unreadable or fd.binary or fd.renamed or fd.deleted or fd.source or fd.destination \
            or fd.new_path == "/dev/null" or len(paths) != 1 or not by_lines(paths[0], globs):
        for p in paths:
            state[(folder, p)] = None
        return None
    path = paths[0]
    key = (folder, path)
    if fd.old_path == "/dev/null":
        before = [] if state.get(key, UNKNOWN) is UNKNOWN else None
    else:
        before = state.get(key, UNKNOWN)
        if before is UNKNOWN:
            text = base(patch, path) if base is not None else None
            before = split_lines(text) if isinstance(text, str) else None
    if before is None:
        state[key] = None
        return None
    hs = hunks(fd.raw)
    if hs and any(text.endswith("\r") for h in hs for _, text in h.ops):
        state[key] = None                            # a CR ending a line: the readers split on LF only
        return None
    done = apply(before, hs) if hs else None
    if done is None:
        state[key] = None
        return None
    after, removed, added = done
    state[key] = after
    if before and len(removed) == len(before):
        return None                                  # a whole-file rewrite: judged whole
    try:
        return judge_lines(kind(path), path, before, after, removed, added, globs)
    except Doubt:
        return None
    except (ValueError, IndexError, KeyError, RecursionError):
        return None                                  # a reader that cannot follow the file: judged whole


# --- the judgement of one file's changed lines ----------------------------------------------------

def judge_lines(k: str, path: str, before: list[str], after: list[str], removed: list[int],
                added: list[int], globs) -> list[str]:
    """Reasons the changed lines put the file in the surface; [] when none does. Raises Doubt."""
    folder = posixpath.dirname(path)
    reader = {CMAKE: CMakeView, MAKE: MakeView, PYPROJECT: TomlView, SETUPCFG: IniView}[k]
    vb, va = reader(before, path, globs), reader(after, path, globs)
    reads = vb.reads | va.reads
    vb.close(reads)
    va.close(reads)
    reads = vb.reads | va.reads
    reasons: list[str] = []
    for sign, view, lines, idx in (("-", vb, before, removed), ("+", va, after, added)):
        for i in idx:
            text = lines[i]
            keyword = line_keyword(text, k, i in view.probe_lines)
            named = None if keyword else names_path(text, folder, globs)
            if keyword:
                why = "keyword"
            elif named:
                why = f"path {named}"
            else:
                why = view.why(i, reads)
            if why:
                reasons.append(f"{path}:{sign}{i + 1} [{why}] {text.strip()[:160]}")
    if vb.signature() != va.signature():
        reasons.append(f"{path}: [construct] the test constructs or their guards differ before and after")
    return reasons[:_MAX_REASONS]


class _View:
    reads: set
    probe_lines: frozenset | set = frozenset()       # CMake's alone: where a probe is called

    def close(self, reads: set) -> None:
        pass

    def why(self, i: int, reads: set) -> str | None:
        return None

    def signature(self) -> Counter:
        return Counter()


# --- CMake ------------------------------------------------------------------------------------------

@dataclass
class Arg:
    text: str
    kind: str          # unquoted | quoted | bracket | ( | )
    first: int
    last: int


@dataclass
class Command:
    name: str
    args: list
    first: int
    last: int
    frames: tuple = ()  # indices of the enclosing blocks, outermost first

    def sig(self) -> tuple:
        return (self.name, tuple((a.kind, a.text) for a in self.args))


_IDENT = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_BRACKET = re.compile(r"\[(=*)\[")


def cmake_commands(text: str) -> list[Command]:
    """Every command invocation of a CMake file, with its arguments and lines; Doubt when the text
    is not CMake this reader can follow."""
    out: list[Command] = []
    i, n, line = 0, len(text), 0

    def bracket(pos: int):
        m = _BRACKET.match(text, pos)
        if not m:
            return None
        close = "]" + m.group(1) + "]"
        end = text.find(close, m.end())
        if end < 0:
            raise Doubt(f"line {line + 1}: a bracket that does not close")
        return m.end(), end, end + len(close)

    def skip_comment(pos: int) -> int:
        nonlocal line
        b = bracket(pos + 1) if text.startswith("[", pos + 1) else None
        if b:
            line += text.count("\n", pos, b[2])
            return b[2]
        j = text.find("\n", pos)
        return n if j < 0 else j

    def quoted(pos: int) -> int:                     # text[pos] == '"'; the index after the close
        nonlocal line
        j = pos + 1
        while j < n:
            c = text[j]
            if c == "\\":
                if j + 1 < n and text[j + 1] == "\n":
                    line += 1
                j += 2
                continue
            if c == "\n":
                line += 1
            if c == '"':
                return j + 1
            j += 1
        raise Doubt("a quoted argument that does not close")

    while i < n:
        c = text[i]
        if c == "\n":
            line += 1
            i += 1
            continue
        if c in " \t\r\f\v":
            i += 1
            continue
        if c == "#":
            i = skip_comment(i)
            continue
        m = _IDENT.match(text, i)
        if not m:
            raise Doubt(f"line {line + 1}: not a command")
        name, first = m.group(0).lower(), line
        i = m.end()
        while i < n and text[i] in " \t":
            i += 1
        if i >= n or text[i] != "(":
            raise Doubt(f"line {line + 1}: a command without its arguments")
        i += 1
        depth, args = 1, []
        while True:
            if i >= n:
                raise Doubt(f"line {first + 1}: a command that does not close")
            c = text[i]
            if c == "\n":
                line += 1
                i += 1
                continue
            if c in " \t\r\f\v":
                i += 1
                continue
            if c == "(":
                args.append(Arg("(", "(", line, line))
                depth += 1
                i += 1
                continue
            if c == ")":
                depth -= 1
                i += 1
                if depth == 0:
                    break
                args.append(Arg(")", ")", line, line))
                continue
            if c == "#":
                i = skip_comment(i)
                continue
            if c == "[":
                b = bracket(i)
                if b:
                    start = line
                    line += text.count("\n", i, b[2])
                    args.append(Arg(text[b[0]:b[1]], "bracket", start, line))
                    i = b[2]
                    continue
            if c == '"':
                start, sl = i, line
                i = quoted(i)
                args.append(Arg(text[start + 1:i - 1], "quoted", sl, line))
                continue
            start, sl = i, line
            while i < n:
                c = text[i]
                if c in " \t\r\f\v\n()#":
                    break
                if c == "\\":
                    if i + 1 < n and text[i + 1] == "\n":
                        line += 1
                    i += 2
                    continue
                if c == '"':                         # a legacy unquoted argument: -DX="y"
                    i = quoted(i)
                    continue
                i += 1
            args.append(Arg(text[start:i], "unquoted", sl, line))
        out.append(Command(name, args, first, line))
    return out


_OPEN = {"if": "endif", "foreach": "endforeach", "while": "endwhile", "function": "endfunction",
         "macro": "endmacro", "block": "endblock"}
_CLOSE = {v: k for k, v in _OPEN.items()}
_CONDITION = ("if", "elseif", "while")
_TEST_INCLUDES = {"ctest", "googletest", "catch", "doctest", "ctestuselaunchers", "parseandaddcatchtests",
                  "catchaddtests", "dart", "ctesttargets", "catchshardtests"}
# the one runner family whose commands need not say "test": GoogleTest's, doctest's and CTest's do,
# and a command named *test* is a construct already
_TEST_PREFIXES = ("catch_",)
_RUNNER = re.compile(r"CROSSCOMPILING|EMULATOR", re.I)  # every add_test COMMAND target runs under the emulator
# where a setter names what it sets: a computed name there may be any variable a test construct reads
_NAME_AT = {**dict.fromkeys(("set", "unset", "option", "cmake_dependent_option", "variable_watch", "find_program",
                             "find_path", "find_library", "find_file", "get_filename_component", "get_property",
                             "get_target_property", "get_directory_property", "get_cmake_property",
                             "get_source_file_property", "get_test_property", "separate_arguments", "site_name",
                             "foreach", "cmake_parse_arguments"), 0),
            **dict.fromkeys(("list", "math", "cmake_path"), 1)}
_OUT_KEYS = {"OUTPUT_VARIABLE", "RESULT_VARIABLE", "ERROR_VARIABLE", "RESULTS_VARIABLE", "COMPILE_OUTPUT_VARIABLE",
             "RUN_OUTPUT_VARIABLE", "RUN_OUTPUT_STDOUT_VARIABLE", "RUN_OUTPUT_STDERR_VARIABLE", "RESULT",
             "COPY_FILE_ERROR"}
_SETTERS = {"set", "unset", "option", "list", "string", "math", "cmake_dependent_option", "get_filename_component",
            "find_program", "find_path", "find_library", "find_file", "get_property", "get_target_property",
            "get_directory_property", "get_cmake_property", "get_source_file_property", "get_test_property",
            "file", "cmake_path", "separate_arguments", "cmake_parse_arguments", "execute_process",
            "set_property", "site_name", "variable_watch", "load_cache", "foreach"}
_STOP = {"NOT", "AND", "OR", "DEFINED", "COMMAND", "POLICY", "TARGET", "TEST", "EXISTS", "IS_NEWER_THAN",
         "IS_DIRECTORY", "IS_SYMLINK", "IS_ABSOLUTE", "IS_READABLE", "IS_WRITABLE", "IS_EXECUTABLE", "MATCHES",
         "LESS", "GREATER", "EQUAL", "LESS_EQUAL", "GREATER_EQUAL", "STRLESS", "STRGREATER", "STREQUAL",
         "STRLESS_EQUAL", "STRGREATER_EQUAL", "VERSION_LESS", "VERSION_GREATER", "VERSION_EQUAL",
         "VERSION_LESS_EQUAL", "VERSION_GREATER_EQUAL", "IN_LIST", "PATH_EQUAL", "ON", "OFF", "TRUE", "FALSE",
         "YES", "NO", "Y", "N", "IGNORE", "NOTFOUND", "IN", "LISTS", "ITEMS", "RANGE", "ZIP_LISTS", "CACHE",
         "ENV"}
_VAR_REF = re.compile(r"\$(?:ENV|CACHE)?\{([A-Za-z0-9_./+-]+)\}")
_GENEX_TARGET = re.compile(r"\$<TARGET_[A-Z_]*:([A-Za-z0-9_.+-]+)>")
_WHOLE_REF = re.compile(r"\$(?:ENV|CACHE)?\{([A-Za-z0-9_./+-]+)\}")


def _refs(text: str) -> set:
    return set(_VAR_REF.findall(text)) | set(_GENEX_TARGET.findall(text))


class CMakeView(_View):
    def __init__(self, lines: list[str], path: str, globs):
        self.path, self.globs, self.folder = path, globs, posixpath.dirname(path)
        self.cmds = cmake_commands("\n".join(lines) + "\n")
        self.frames: list[dict] = []                 # {kind, headers: [Command], closer: Command|None}
        stack: list[int] = []
        for c in self.cmds:
            if c.name in _OPEN:
                c.frames = tuple(stack)
                self.frames.append({"kind": c.name, "headers": [c], "closer": None})
                stack.append(len(self.frames) - 1)
            elif c.name in ("elseif", "else"):
                if not stack or self.frames[stack[-1]]["kind"] != "if":
                    raise Doubt(f"{c.name}() outside an if()")
                c.frames = tuple(stack[:-1])
                self.frames[stack[-1]]["headers"].append(c)
            elif c.name in _CLOSE:
                if not stack or self.frames[stack[-1]]["kind"] != _CLOSE[c.name]:
                    raise Doubt(f"{c.name}() that closes no {_CLOSE[c.name]}()")
                c.frames = tuple(stack[:-1])
                self.frames[stack.pop()]["closer"] = c
            else:
                c.frames = tuple(stack)
        if stack:
            raise Doubt(f"a {self.frames[stack[-1]]['kind']}() that does not end")
        self.probe_lines = self._probe_lines()
        self._find_constructs()
        self.reads = self._direct_reads()

    def _defs(self) -> dict:
        """{function or macro name: (frame index, header)}"""
        out = {}
        for fi, f in enumerate(self.frames):
            if f["kind"] in ("function", "macro"):
                args = [a for a in f["headers"][0].args if a.kind in ("unquoted", "quoted")]
                if args:
                    out[args[0].text.lower()] = fi
        return out

    def _probe_lines(self) -> set:
        """The lines where the parser sees one of CMake's configure probes called: the command whose
        name starts on the line is a probe command, include() of a probe module or message() in a
        probe mode, its argument unquoted on that line -- and no function or macro of this file takes
        the command's name (a project's own check_language() is no probe). A probe's name opening an
        argument line of another call is no call of it. A function of ANOTHER file named as a probe is
        not seen, as no call of a function defined elsewhere is."""
        defs, out = self._defs(), set()
        for c in self.cmds:
            if c.name in defs:
                continue
            head = c.args[0] if c.args else None
            arg = head.text if head is not None and head.kind == "unquoted" and head.first == c.first else ""
            if re.fullmatch(PROBE_COMMAND, c.name, re.I) \
                    or c.name == "include" and PROBE_MODULE.fullmatch(arg) \
                    or c.name == "message" and PROBE_MODE.fullmatch(arg):
                out.add(c.first)
        return out

    def _test_path(self, arg: Arg, module: bool = False) -> bool:
        """Whether an argument names a test path. `module`: include()'s, where a probe module is no test name."""
        named = KEYWORD.search(arg.text) and not (module and PROBE_MODULE.fullmatch(arg.text))
        return bool(named) or names_path(arg.text, self.folder, self.globs) is not None

    def _builtin(self, c: Command) -> bool:
        words = [a for a in c.args if a.kind in ("unquoted", "quoted", "bracket")]
        first = words[0].text if words else ""
        n = c.name
        if n in ("add_test", "enable_testing", "set_tests_properties", "create_test_sourcelist") \
                or n.startswith(_TEST_PREFIXES) or n.endswith(("_discover_tests", "_add_tests")) \
                or re.search("test", n, re.I):
            return True
        if n == "cmake_language" or any(_RUNNER.search(a.text) for a in words):
            return True                              # CALL / EVAL / DEFER run any command; the emulator runs every test
        if n in ("set_property", "get_property") and any(a.text == "TEST" for a in words[:2]):
            return True
        if n == "include" and words and (first.lower() in _TEST_INCLUDES or self._test_path(words[0], module=True)):
            return True
        if n in ("add_subdirectory", "subdirs") and any(self._test_path(a) for a in words[:1 if n != "subdirs" else None]):
            return True
        if n == "add_custom_target" and words and KEYWORD.search(first):
            return True
        return False

    def _computed_setter(self, c: Command) -> bool:
        """A setter whose variable or property name is computed: it holds a reference - ${..}, $CACHE{..},
        $ENV{..} - so it may name any variable the tests read. Stops in every CMake build file, a function's
        set(${out} .. PARENT_SCOPE) too: its caller names the variable at a call the patch need not touch, a
        macro sets in its caller's scope, ENV{..} is the process's, and a body may rename its parameter first."""
        words = [a.text for a in c.args if a.kind in ("unquoted", "quoted", "bracket")]
        names = []
        if c.name in _NAME_AT and len(words) > _NAME_AT[c.name]:
            names.append(words[_NAME_AT[c.name]])
        if c.name == "set_property" and "PROPERTY" in words[:-1]:
            names.append(words[words.index("PROPERTY") + 1])
        if c.name.startswith("set_") and c.name.endswith("_properties") and "PROPERTIES" in words:
            names += words[words.index("PROPERTIES") + 1::2]
        names += [words[k + 1] for k, w in enumerate(words[:-1]) if w in _OUT_KEYS]
        names += [words[k + 2] for k, w in enumerate(words[:-2]) if w == "PARSE_ARGV"]
        if c.name in ("function", "macro") and words:  # macro(${F}) may shadow add_test: no name to compare
            names.append(words[0])
        return any("$" in n for n in names)

    def _find_constructs(self) -> None:
        defs = self._defs()
        body = {fi: [c for c in self.cmds if fi in c.frames] for fi in defs.values()}
        wrappers: set = set()
        while True:                                  # a function calling a construct is one
            grown = {name for name, fi in defs.items() if name not in wrappers
                     and any(self._builtin(c) or c.name in wrappers for c in body[fi])}
            if not grown:
                break
            wrappers |= grown
        self.constructs = [c for c in self.cmds if c.name not in _OPEN and c.name not in _CLOSE
                           and c.name not in ("elseif", "else")
                           and (self._builtin(c) or c.name in wrappers)]
        # set(${name} OFF) may set any variable the tests read
        self.constructs += [c for c in self.cmds if c not in self.constructs and self._computed_setter(c)]
        used = {c.name for c in self.constructs} | {"add_test", "enable_testing", "add_subdirectory", "include",
                                                    "set_tests_properties", "set_property", "add_custom_target"}
        self.shadows = [fi for name, fi in defs.items() if name in used or name.lstrip("_") in used]
        self.hot_frames = {fi for c in self.constructs for fi in c.frames}
        self.hot: set = set()
        for c in self.constructs:
            self.hot.update(range(c.first, c.last + 1))
        for fi in self.hot_frames:
            f = self.frames[fi]
            for h in f["headers"] + ([f["closer"]] if f["closer"] else []):
                self.hot.update(range(h.first, h.last + 1))
        for fi in self.shadows:
            f = self.frames[fi]
            last = f["closer"].last if f["closer"] else f["headers"][0].last
            self.hot.update(range(f["headers"][0].first, last + 1))

    def _guard_words(self, c: Command) -> set:
        out = set()
        for a in c.args:
            if a.kind == "unquoted" and _IDENT.fullmatch(a.text) and a.text.upper() not in _STOP:
                out.add(a.text)
            elif a.kind in ("unquoted", "quoted"):
                m = _WHOLE_REF.fullmatch(a.text)
                if m:
                    out.add(m.group(1))
        return out

    def _frame_words(self, fi: int) -> set:
        f = self.frames[fi]
        if f["kind"] in ("if", "while"):
            return set().union(*(self._guard_words(h) for h in f["headers"] if h.name != "else"))
        if f["kind"] == "foreach":
            return self._guard_words(f["headers"][0])
        return set()

    def _direct_reads(self) -> set:
        reads: set = set()
        for c in self.constructs:
            for a in c.args:
                reads |= _refs(a.text)
            words = [a.text for a in c.args if a.kind in ("unquoted", "quoted")]
            if c.name == "add_test":
                if "COMMAND" in words:
                    k = words.index("COMMAND")
                    if k + 1 < len(words) and _IDENT.fullmatch(words[k + 1].replace("-", "_").replace(".", "_")):
                        reads.add(words[k + 1])
                elif len(words) > 1:
                    reads.add(words[1])
            elif c.name.endswith(("_discover_tests", "_add_tests")) and words:
                reads.add(words[words.index("TARGET") + 1] if "TARGET" in words[:-1] else words[0])
            for fi in c.frames:
                reads |= self._frame_words(fi)
        return {r for r in reads if r and r.upper() not in _STOP}

    def _mentions(self, c: Command) -> set:
        if c.name in _CONDITION or c.name == "foreach":
            return self._guard_words(c) | {r for a in c.args for r in _refs(a.text)}
        out = set()
        for a in c.args:
            if a.kind in ("unquoted", "quoted"):
                out.add(a.text)
                m = re.fullmatch(r"ENV\{([A-Za-z0-9_]+)\}", a.text)
                if m:
                    out.add(m.group(1))
        return out

    def close(self, reads: set) -> None:
        """Every variable that feeds one the constructs read, through set()s and their guards."""
        reads = set(reads) | self.reads
        while True:
            grown = set()
            for c in self.cmds:
                if c.name in _SETTERS and self._mentions(c) & reads:
                    for a in c.args:
                        grown |= _refs(a.text)
                    for fi in c.frames:
                        grown |= self._frame_words(fi)
            grown = {g for g in grown if g.upper() not in _STOP} - reads
            if not grown:
                break
            reads |= grown
        self.reads = reads

    def why(self, i: int, reads: set) -> str | None:
        if i in self.hot:
            return "construct"
        cmds = [c for c in self.cmds if c.first <= i <= c.last]
        for c in cmds:
            if c.name in ("return", "break", "continue") and self.constructs:
                return "construct: control flow in a file with test constructs"
            hit = self._mentions(c) & reads
            if hit:
                return f"variable {sorted(hit)[0]}"
        return None

    def signature(self) -> Counter:
        def chain(c: Command) -> tuple:
            return tuple((self.frames[fi]["kind"], tuple(h.sig() for h in self.frames[fi]["headers"]))
                         for fi in c.frames)
        sig = Counter((c.sig(), chain(c)) for c in self.constructs)
        for fi in self.shadows:
            f = self.frames[fi]
            body = tuple(c.sig() for c in self.cmds if fi in c.frames)
            sig[(("def",) + f["headers"][0].sig(), body)] += 1
        return sig


# --- Makefile ---------------------------------------------------------------------------------------

_MK_COND = re.compile(r"^\s*(?:else\s+)?(ifeq|ifneq|ifdef|ifndef)\b(.*)$")
_MK_ASSIGN = re.compile(r"^\s*(?:(?:override|export|private)\s+)*([^\s:#=+?!]+)\s*(?:::?=|:::=|\?=|\+=|!=|=)")
_MK_RULE = re.compile(r"^([^\t#=][^#=]*?)(?<!:):{1,2}(?![=:])(.*)$")
_MK_REF = re.compile(r"\$[({]([A-Za-z0-9_.-]+)(?:[:)}])")
_MK_SPECIAL = re.compile(r"\.[A-Z_]+")           # .IGNORE, .ONESHELL, .POSIX ...: they change how every recipe runs
_MK_IMPLICIT = {"SHELL", ".SHELLFLAGS", "MAKEFLAGS", "MFLAGS", "GNUMAKEFLAGS", ".RECIPEPREFIX", "MAKE", "MAKEFILES"}
_MK_EXPORT = re.compile(r"^\s*(?:override\s+)?(?:un)?export\b")
_MK_CALL = re.compile(r"\$[({](?:call|value)\s+([A-Za-z0-9_.-]+)")


def _mk_refs(text: str) -> set:
    """The variables `text` expands: $(X), ${X}, and the function $(call X,...) and $(value X) expand."""
    return set(_MK_REF.findall(text)) | set(_MK_CALL.findall(text))


class MakeView(_View):
    def __init__(self, lines: list[str], path: str, globs):
        self.lines = lines
        self.logical: list[tuple[int, int, str]] = []    # (first, last, joined text)
        i = 0
        while i < len(lines):
            first, text = i, lines[i]
            while text.endswith("\\") and i + 1 < len(lines):
                i += 1
                text = text[:-1] + " " + lines[i]
            self.logical.append((first, i, text))
            i += 1
        self.items: list[dict] = []                  # {first, last, text, type, frames, target(s)}
        frames: list[dict] = []
        stack: list[int] = []
        rule: dict | None = None
        in_define: dict | None = None
        for first, last, text in self.logical:
            item = {"first": first, "last": last, "text": text, "frames": tuple(stack)}
            if in_define is not None:
                if re.match(r"^\s*endef\b", text):
                    in_define["last"] = last
                    in_define = None
                else:
                    in_define["body"].append(text)
                    in_define["last"] = last
                continue
            m = _MK_COND.match(text)
            stripped = text.strip()
            if text.startswith("\t") and rule is not None:
                item.update(type="recipe", rule=rule)
                rule["recipe"].append(item)
            elif m and not stripped.startswith("else"):
                item.update(type="cond")
                frames.append({"headers": [item], "closer": None})
                stack.append(len(frames) - 1)
                rule = None
            elif stripped == "else" or (m and stripped.startswith("else")):
                if not stack:
                    raise Doubt("an else outside a conditional")
                item.update(type="cond", frames=tuple(stack[:-1]))
                frames[stack[-1]]["headers"].append(item)
                rule = None
            elif re.match(r"^\s*endif\b", text):
                if not stack:
                    raise Doubt("an endif that closes nothing")
                item.update(type="cond", frames=tuple(stack[:-1]))
                frames[stack.pop()]["closer"] = item
                rule = None
            elif re.match(r"^\s*define\s+\S", text):
                name = text.split()[1] if text.split()[0] == "define" else text.split()[2]
                item.update(type="assign", name=name, body=[])
                in_define = item
                rule = None
            elif _MK_ASSIGN.match(text):
                item.update(type="assign", name=_MK_ASSIGN.match(text).group(1))
                rule = None if not text.startswith("\t") else rule
            elif _MK_RULE.match(text) and not stripped.startswith(("#", "include", "-include", "sinclude")):
                rm = _MK_RULE.match(text)
                prereq = rm.group(2).split(";", 1)
                item.update(type="rule", targets=rm.group(1).split(), prereqs=prereq[0].replace("|", " ").split(),
                            recipe=[])
                if len(prereq) > 1:
                    item["recipe"].append({"first": first, "last": last, "text": prereq[1], "frames": tuple(stack)})
                rule = item
            elif not stripped or stripped.startswith("#"):
                pass
            else:
                item.update(type="other")
                rule = None
            self.items.append(item)
        if in_define is not None:
            raise Doubt("a define that does not end")
        if stack:
            raise Doubt("a conditional that does not end")
        self.frames = frames
        self._find_constructs()
        self.reads = self._direct_reads()

    def _find_constructs(self) -> None:
        rules = [it for it in self.items if it.get("type") == "rule"]
        by_target: dict = {}
        for r in rules:
            for t in r["targets"]:
                if not t.startswith("."):
                    by_target.setdefault(t, []).append(r)

        def reach(starts) -> set:
            seen, todo = set(), list(starts)
            while todo:
                t = todo.pop()
                if t in seen or t not in by_target:
                    continue
                seen.add(t)
                for r in by_target[t]:
                    todo += r["prereqs"]
            return seen

        default = next((t for r in rules for t in r["targets"] if not t.startswith(".") and "%" not in t), None)
        build = reach([t for t in (default, "all", "install") if t])
        named = [t for t in by_target if KEYWORD.search(t)]
        self.test_targets = (reach(named) - build) | set(named)
        self.constructs = [r for r in rules if set(r["targets"]) & self.test_targets
                           or any(KEYWORD.search(t) for t in r["targets"])]
        self.exports_all = False
        if self.constructs:                          # what changes how the test recipes run is theirs too
            specials = [r for r in rules if r not in self.constructs
                        and any(_MK_SPECIAL.fullmatch(t) and t != ".PHONY" for t in r["targets"])]
            self.constructs += specials
            self.exports_all = any(".EXPORT_ALL_VARIABLES" in r["targets"] for r in specials)
        self.hot: set = set()
        self.exported: set = set()
        if self.constructs:                          # eval, call, include, vpath, export: any of them can
            for it in self.items:                    # define a rule, set a variable or change what runs
                if it.get("type") == "other":
                    self.hot.update(range(it["first"], it["last"] + 1))
                    m = re.match(r"^\s*(?:override\s+)?export(?:\s+(.*))?$", it["text"])
                    if m:                            # export alone, or with only a comment, exports every variable
                        names = (m.group(1) or "").split("#", 1)[0].split()
                        self.exports_all |= not names or any("$" in n for n in names)
                        self.exported |= {n for n in names if "$" not in n}
        hot_frames: set = set()
        for r in self.constructs:
            for part in [r] + r["recipe"]:
                self.hot.update(range(part["first"], part["last"] + 1))
                hot_frames.update(part["frames"])
        for fi in hot_frames:
            f = self.frames[fi]
            for h in f["headers"] + ([f["closer"]] if f["closer"] else []):
                self.hot.update(range(h["first"], h["last"] + 1))
        self.hot_frames = hot_frames

    def _cond_words(self, fi: int) -> set:
        out = set()
        for h in self.frames[fi]["headers"]:
            m = _MK_COND.match(h["text"])
            if not m:
                continue
            out |= _mk_refs(m.group(2))
            if m.group(1) in ("ifdef", "ifndef"):
                out |= set(m.group(2).split())
        return out

    def _direct_reads(self) -> set:
        reads = set()
        for r in self.constructs:
            for part in [r] + r["recipe"]:
                reads |= _mk_refs(part["text"])
                for fi in part["frames"]:
                    reads |= self._cond_words(fi)
        if self.constructs:                          # a recipe reads these, and every exported variable, unnamed
            reads |= _MK_IMPLICIT | self.exported
            reads |= {it["name"] for it in self.items if it.get("type") == "assign"
                      and (self.exports_all or _MK_EXPORT.match(it["text"]))}
            for it in self.items:                    # what a top-level eval or call expands
                if it.get("type") == "other":
                    reads |= _mk_refs(it["text"])
        return reads

    def close(self, reads: set) -> None:
        reads = set(reads) | self.reads
        while True:
            grown = set()
            for it in self.items:
                if it.get("type") == "assign" and it["name"] in reads:
                    grown |= _mk_refs(it["text"] + " " + " ".join(it.get("body", [])))
                    for fi in it["frames"]:
                        grown |= self._cond_words(fi)
            grown -= reads
            if not grown:
                break
            reads |= grown
        self.reads = reads

    def why(self, i: int, reads: set) -> str | None:
        if i in self.hot:
            return "construct"
        for it in self.items:
            if it["first"] <= i <= it["last"]:
                if it.get("type") == "assign" and it["name"] in reads:
                    return f"variable {it['name']}"
                if it.get("type") == "cond":
                    hit = (_mk_refs(it["text"]) | set(it["text"].split())) & reads
                    if hit:
                        return f"variable {sorted(hit)[0]}"
        return None

    def signature(self) -> Counter:
        def chain(part) -> tuple:
            return tuple(tuple(h["text"].strip() for h in self.frames[fi]["headers"]) for fi in part["frames"])
        return Counter((r["text"].strip(), tuple(p["text"].strip() for p in r["recipe"]), chain(r))
                       for r in self.constructs)


# --- pyproject.toml and setup.cfg -------------------------------------------------------------------

class _Sections(_View):
    """Each line's dotted name: its section, and the key whose value it is part of."""

    def __init__(self, lines: list[str], path: str, globs):
        self.names = self.read(lines)
        self.reads = set()

    def why(self, i: int, reads: set) -> str | None:
        name = self.names[i]
        if SECTION.search(name) or name.split(".", 1)[0].upper() == "DEFAULT":
            return f"construct: {name}"              # configparser hands DEFAULT's keys to every section
        return None

    def signature(self) -> Counter:
        return Counter()


class TomlView(_Sections):
    @staticmethod
    def read(lines: list[str]) -> list[str]:
        names: list[str] = []
        section, key, depth, multi = "", "", 0, None
        if any(re.search(r"\\[uUx]", line) for line in lines):
            raise Doubt("a unicode or hex escape: a key it spells is not read here")
        for raw in lines:
            line = raw
            if multi is None and depth == 0:
                s = line.strip()
                h = re.match(r"^\[\[?\s*([^\]]+?)\s*\]\]?\s*(?:#.*)?$", s)
                if h:
                    section, key = h.group(1).replace('"', "").replace("'", "").replace(" ", ""), ""
                    names.append(section)
                    continue
                k = re.match(r"^\s*([A-Za-z0-9_.\-\"' ]+?)\s*=", line)
                if k:
                    key = k.group(1).replace('"', "").replace("'", "").replace(" ", "")
                    line = line[k.end():]
            names.append(f"{section}.{key}" if key else section)
            j = 0
            while j < len(line):                      # strings and brackets, to the line's end
                if multi is not None:
                    end = line.find(multi, j)
                    if end < 0:
                        break
                    j, multi = end + 3, None
                    continue
                c = line[j]
                if line.startswith('"""', j) or line.startswith("'''", j):
                    multi, j = line[j:j + 3], j + 3
                    continue
                if c in "\"'":
                    end = j + 1
                    while end < len(line) and line[end] != c:
                        end += 2 if c == '"' and line[end] == "\\" else 1
                    if end >= len(line):
                        raise Doubt("a string that does not close on its line")
                    j = end + 1
                    continue
                if c == "#":
                    break
                if c in "[{":
                    depth += 1
                elif c in "]}":
                    depth -= 1
                    if depth < 0:
                        raise Doubt("a bracket that closes nothing")
                j += 1
        if depth or multi is not None:
            raise Doubt("a value that does not end")
        return names


class IniView(_Sections):
    @staticmethod
    def read(lines: list[str]) -> list[str]:
        names: list[str] = []
        section, key = "", ""
        if any(line != line.lstrip() and line.strip().startswith("[") for line in lines):
            raise Doubt("an indented [section]: configparser may read it as a header, this reader as a value")
        if any(CONTROL.search(line) for line in lines):
            raise Doubt("a line break or control character other than LF: configparser reads a CR as a break "
                        "(universal newlines), pytest's iniconfig every one str.splitlines() does (VT, FF, FS, "
                        "NEL, LS..), git and this reader none")
        for line in lines:
            h = re.match(r"^\[([^\]]*)\]", line)
            if h:
                section, key = h.group(1).strip(), ""
                names.append(section)
                continue
            if line[:1] in (" ", "\t") and line.strip():
                names.append(f"{section}.{key}" if key else section)   # a continuation line
                continue
            k = re.match(r"^([^=:#;\s][^=:]*?)\s*[=:]", line)
            key = k.group(1).strip() if k else ("" if not line.strip() else key)
            names.append(f"{section}.{key}" if key else section)
        return names


# --- the file's text before the series, from the component's pinned commit -------------------------

_SHA = re.compile(r"[0-9a-f]{40}|[0-9a-f]{64}")
_DROP = ("GIT_DIR", "GIT_WORK_TREE", "GIT_INDEX_FILE", "GIT_CEILING_DIRECTORIES", "GIT_DISCOVERY_ACROSS_FILESYSTEM")


def _plain(path: str) -> bool:
    return bool(path) and "\0" not in path and "\\" not in path and not path.startswith(("-", "/")) \
        and all(p not in ("", ".", "..") for p in path.split("/"))


def read_pinned(repo: Path, sha: str, path: str) -> str | None:
    """The text of `path` at commit `sha` in the repository `repo`, or None.

    Every object on the way -- the commit, each tree, the blob -- is read raw and re-hashed
    against its id here, so the text is the pinned commit's whatever repository serves it (one
    an agent writes included): a forged object, a replace ref or an alternate answers None.
    Only cat-file runs, with every key that can run code overridden (core.gitenv.FOREIGN_CONFIG)
    and no lazy fetch; only a regular file's UTF-8 text is returned."""
    import hashlib
    from core import gitenv
    if not _SHA.fullmatch(sha or "") or not _plain(path):
        return None
    algo, width = ("sha1", 20) if len(sha) == 40 else ("sha256", 32)
    repo = Path(repo).resolve()
    argv = ["git", *gitenv.CONFIG, *gitenv.FOREIGN_CONFIG, "-c", f"safe.directory={repo}", "-C", str(repo)]
    environ = {k: v for k, v in gitenv.env().items() if k not in _DROP}
    environ.update(gitenv.FOREIGN_ENV, GIT_CONFIG_NOSYSTEM="1", GIT_CONFIG_GLOBAL=os.devnull, GIT_NO_LAZY_FETCH="1")

    def obj(otype: str, oid: str) -> bytes | None:
        res = subprocess.run([*argv, "cat-file", otype, oid], capture_output=True, env=environ,
                             timeout=gitenv.GIT_TIMEOUT, stdin=subprocess.DEVNULL)
        if res.returncode != 0:
            return None
        h = hashlib.new(algo)
        h.update(f"{otype} {len(res.stdout)}\0".encode() + res.stdout)
        return res.stdout if h.hexdigest() == oid else None

    try:
        commit = obj("commit", sha)
        m = re.match(rb"tree ([0-9a-f]+)\n", commit or b"")
        if not m:
            return None
        oid, parts = m.group(1).decode(), path.split("/")
        for k, part in enumerate(parts):
            data = obj("tree", oid)
            if data is None:
                return None
            want, found, i = part.encode("utf-8"), None, 0
            while i < len(data):                     # <mode> SP <name> NUL <raw id>
                sp = data.index(b" ", i)
                nul = data.index(b"\0", sp)
                mode, name, raw = data[i:sp], data[sp + 1:nul], data[nul + 1:nul + 1 + width]
                if len(raw) != width:
                    return None
                if name == want:
                    if found is not None:
                        return None                  # a name twice in one tree: not git's
                    found = (mode, raw.hex())
                i = nul + 1 + width
            if found is None:
                return None
            last = k == len(parts) - 1
            if (found[0] in (b"100644", b"100755")) != last or (not last and found[0] != b"40000"):
                return None
            oid = found[1]
        blob = obj("blob", oid)
        return blob.decode("utf-8") if blob is not None else None
    except (OSError, subprocess.SubprocessError, ValueError, UnicodeDecodeError):
        return None


def _field(c, name: str):
    return c.get(name) if isinstance(c, dict) else getattr(c, name, None)


def base_reader(components, root: Path):
    """base(patch name, path) -> the file's text at the component's pinned commit, or None.

    The component is the one whose patches directory holds the patch; two components naming one
    patches directory read nothing. The commit is looked for, without any fetch, in: a local
    source; the core's own mirror of a remote one (core.loop.trees.mirrors_dir), when it is
    already there; the trees the core materialised (work/trees/<name>, work/trees-baseline/<name>).
    read_pinned re-hashes every object, so where it is found does not matter, only that it is."""
    import hashlib
    from core.loop import trees
    root = Path(root)
    by_dir: dict = {}
    for c in components or ():
        d = posixpath.normpath(str(_field(c, "patches") or "").strip("/") or ".")
        key = (str(_field(c, "source") or ""), str(_field(c, "sha") or ""), str(_field(c, "name") or ""))
        by_dir.setdefault(d, set()).add(key)
    cache: dict = {}

    def repos(source: str, name: str) -> list[Path]:
        out = []
        try:
            src = trees._source(type("Component", (), {"source": source})(), root)
            if "://" in src:
                out.append(trees.mirrors_dir() / hashlib.sha256(src.encode()).hexdigest()[:32])
            elif src:
                out.append(Path(src))
        except (OSError, ValueError, TypeError, AttributeError):
            pass
        if _plain(name) and "/" not in name:
            out += [root / trees.TREES_DIR / name, root / trees.TREES_DIR.parent / "trees-baseline" / name]
        return [r for r in out if r.is_dir()]

    def base(patch: str, path: str) -> str | None:
        found = by_dir.get(posixpath.dirname(patch))
        if not found or len(found) != 1:
            return None
        source, sha, name = next(iter(found))
        if (source, sha, name, path) not in cache:
            text = None
            for repo in repos(source, name):
                text = read_pinned(repo, sha, path)
                if text is not None:
                    break
            cache[(source, sha, name, path)] = text
        return cache[(source, sha, name, path)]
    return base
