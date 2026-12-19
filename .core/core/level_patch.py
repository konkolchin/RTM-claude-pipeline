"""What a candidate patch may change at port level L2 (plan P8; owner decision of 2026-12-15).

L2 is tuning without changing the program's logic: the launch configuration and
`__launch_bounds__`, environment and runtime settings, compiler flags, and the library
choice and its configuration. Any other change to the source is L3. `core.milestone try
--level L2` refuses a patch for which `l2_refusals` names anything (exit 2); at L3 a patch
is not read here: the frozen reference judge decides.

The check is syntactic and an allow-list, read as `git apply` reads the patch:

- a source file (C, C++, HIP, CUDA, by suffix) passes a hunk only when its two sides are
  the same in order once the launch geometry is masked: the `<<<...>>>` of a chevron
  launch, a `__launch_bounds__(...)`, a `dim3(...)`, a dim3 declaration's initialiser and
  the grid, block, shared memory and stream arguments of a launch call. Blank lines and `//`
  comment lines are left out on both sides, and so is a dim3 declaration (one declarator, one
  statement on its line) where the code line before it on its side ends in `;` or a brace and
  holds no `//` (so it is no brace-less for, if, while or else's body, which would push the
  next statement out of it), the hunk shows that code line's own line before it (the hunk's
  first line may be the tail of a comment or a macro continued from above), no line earlier on
  that side continues onto the next (a backslash or its trigraph), holds a block comment mark
  or is a preprocessor line (`#`, `%:`, `??=`: after one, where a statement ends is not known
  line by line), and its name is no builtin (blockIdx, blockDim, threadIdx, gridDim) and
  appears on no other line of the hunk outside the masked geometry (so it shadows nothing the
  hunk reads); white space is collapsed. A statement moved, swapped, added or
  removed shows as a difference; so does a launch whose kernel or arguments changed. A line
  is never left out where a backslash (or its trigraph) may join it to the line before, nor
  where it holds a block comment mark; a changed line with a control character is refused.
  The masked geometry of an added line is read by a narrow grammar: names, numbers,
  arithmetic, comparisons, `?:`, member access, brackets and `static_cast<T>(...)` to a
  built-in arithmetic type, with a call only to min, max, ceil, floor (plain, std:: or
  f-suffixed, std::min<T> to such a type), dim3, sizeof or alignof; an assignment, an
  increment, any other call, an object built, a lambda, a comment mark, a digraph or
  trigraph, a quote or a keyword such as throw or new there is refused. A launch call one of
  whose arguments up to the last geometry slot holds more lone `<` than `>` (a template whose
  comma the split cannot place, or a `<` comparison) is not masked at all, so any change to
  it is refused. Nothing after the first quote on a line is masked: a literal's brackets and
  a launch written in a string are compared as they stand;
- a build file is a CMakeLists.txt, *.cmake, meson.build or meson_options.txt, or a makefile:
  Makefile, makefile, GNUmakefile, any of them with a suffix that is no source suffix
  (makefile.amd), *.mk, *.make, and any file the project's declared build runs make -f on
  (build_files_used: read from the build adapter's argv in project.yaml and its recipe, the
  adapter and the modules it imports; both are frozen), so a makefile named like a source is not
  read as one (row l2-build-file-by-use); a Makefile.* with a source suffix (Makefile.hip,
  Makefile.cpp) is a makefile only so declared, else a source (row makefile-name-source-suffix). A
  build file is read as an allow-list of words; a refusal names the first changed line where the
  two sides part, by its side and number. Its lines are split into words (a make
  assignment's name and operator first, then between white space, brackets, quotes and
  semicolons, so a CMake list is split), and each side of a hunk keeps, in order, every word
  but, on a line that carries compiler or linker flags, the allowed flags: -O, -f and -m
  flags with simple values, each -f also not in its -fno- form, but not those that load or
  instrument code (-fplugin, -fpass-plugin, -fprofile*, -fauto-profile, -fcs-profile,
  -fmemory-profile, -fsanitize*, -fgpu-sanitize, -finstrument*, -fxray*, -fcoverage*,
  -ftest-coverage), that change the language or what is compiled (-fopenmp*, -fopenacc,
  -foffload*, -fexperimental*, -fsyntax-only, -ftrigraphs, -fdigraphs, -fms-*,
  -fborland-extensions, -fdollars-in-identifiers, -fdelayed-template-parsing,
  -faccess-control), that read or write a file of the build directory or pick the linker
  (-fembed-offload-object, -frewrite-map-file, -fmodule*, -fimplicit-module-maps,
  -fprebuilt-module-path, -frandomize-layout-seed-file, -fthinlto-index, -fuse-ld, -fld-path,
  -fbasic-block-sections, -fbasic-block-address-map, -fcuda-include-gpubinary,
  -fcrash-diagnostics*, -fsave-optimization-record, -foptimization-record-file,
  -ftime-trace*, -fproc-stat-report, -fstack-usage), nor -mllvm and -mlink*; an L2 flag is
  read by a deny-list of these prefixes, as plan P2 states the device flag rule),
  --offload-arch=, --cuda-gpu-arch=, -l, -L, -g and -W warnings with no comma. A carrier
  line is a make assignment to a flag variable (*FLAGS*, LIBS, LDLIBS, LDADD) or a recipe
  line that runs a compiler, with the lines that continue it, and a line of a CMake flag
  variable's set, a compile or link option command or meson's arguments command; a link
  command (target_link_libraries, link_libraries) drops its library names too, not its
  target, and find_package its package name. A line with a shell separator or command call
  (; & | or a backtick, and in make $$( or $(shell) carries nothing, and in make neither do
  the lines that continue it; a CMake or meson line inside a string or bracket argument that
  runs on from a line above carries nothing, and a bracket in a string, bracket argument or
  comment is no command's bracket. Every word of any other line is kept, so a
  generator's or a custom command's arguments that look like flags are compared. The two
  sides must then be the same. A changed line is left out whole when it is blank or a pure
  flag line: an append (+=) to a make flag variable, a CMake flag variable set to itself
  and more, or a compile option, link option, link library or package command, holding only
  allowed flags, libraries and that syntax; never where the line before may continue onto
  it or it continues onto the next, never a make recipe line, never a comment (it may sit
  inside a string or a define, where it is content), and in CMake only a whole command at
  the top level. An assignment is compared, not left out: it replaces what its variable
  held. So -D, -U, -I, -include, -Wl,..., a shell call, a custom command, a source named,
  `!=`, a flag variable assigned anew and every flag not listed are refused;
- a new, deleted, renamed, copied or mode-changed file, a file whose two names differ, a
  binary patch, and every other file kind (a host script, a data or config file) are
  refused;
- a patch that cannot be read, or that holds no file change, is refused.

It is coarse, and the reader of the patch is the real guard; this only stops what is
plainly not launch configuration. Known limits: a geometry constant held in a macro, a
template argument or an int variable is refused (write it as dim3 or `__launch_bounds__`,
or try it at L3); a geometry helper function (such as a div_up) is refused when its line
changes, and so is `a > (b)` (read as a template call); a name in the geometry may be a
macro whose expansion is not read; a dim3 declaration is left out when its name is used
only beyond the hunk, so a name it shadows there is not seen (give the patch context), and it
is compared, so refused when added or removed, after a code line that ends otherwise (a
label, a trailing comment), after a continued, block comment or preprocessor line anywhere
earlier on its side of the hunk, or with no code line before it whose own line before it the
hunk shows (so a hunk with one line of context refuses it: give the patch git's default three);
a -f flag the deny-list does not name is read as a flag, so a new clang -f flag that loads,
instruments or reads a file passes until it is named; a comment at the end of a changed line is compared as code; in a build file,
a find_package line split over lines and a variable named like a flag variable but used for
sources are not read as such, a CMake line that ends in a closing bracket (outside strings
and comments) is taken to close the command open above the hunk, even where it stands in
a string opened above the hunk, a source line inside a multi-line string is read as code,
and a launch call with a quote among its arguments is not masked (a geometry change on its
line is refused), and a changed line with no line before it in its hunk, or inside a
command opened above the hunk, is read whole (a flag change there is refused: give the
patch context).
"""
from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath

SOURCE_SUFFIXES = frozenset({".cu", ".cuh", ".hip", ".cpp", ".cc", ".cxx", ".c++", ".c", ".h", ".hh", ".hpp",
                             ".hxx", ".inl", ".inc", ".cl"})
BUILD_NAMES = frozenset({"CMakeLists.txt", "Makefile", "makefile", "GNUmakefile", "meson.build",
                         "meson_options.txt"})
BUILD_SUFFIXES = frozenset({".cmake", ".mk"})
# The geometry arguments (0-based) of each launch call: grid, block, shared memory, stream.
LAUNCH_GEOMETRY = {
    "hipLaunchKernelGGL": (1, 2, 3, 4), "hipExtLaunchKernelGGL": (1, 2, 3, 4),
    "hipLaunchKernel": (1, 2, 4, 5), "hipLaunchCooperativeKernel": (1, 2, 4, 5),
    "cudaLaunchKernel": (1, 2, 4, 5), "cudaLaunchCooperativeKernel": (1, 2, 4, 5),
    "hipModuleLaunchKernel": (1, 2, 3, 4, 5, 6, 7, 8),
}
REFUSED_HEADERS = (("new file mode", "a new file"), ("deleted file mode", "a deleted file"),
                   ("rename from", "a renamed file"), ("copy from", "a copied file"),
                   ("old mode", "a mode change"), ("GIT binary patch", "a binary patch"),
                   ("Binary files", "a binary patch"), ("names differ", "a file whose two names differ"))

_HUNK = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")
_GIT = re.compile(r"^diff --git a/(.+?) b/(.+)$")
# A dim3 declaration, once masked: one declarator, one statement on its line.
_DIM3_MASKED = re.compile(r"(?:const )?dim3 ([A-Za-z_]\w*)(?:\(\)| = _)?;")
# Names a dim3 declaration may not take: the builtins a kernel's index arithmetic reads.
BUILTIN_DIMS = frozenset({"blockIdx", "blockDim", "threadIdx", "gridDim"})
_WORD = re.compile(r"[A-Za-z_]\w*")
# An assignment or an increment: a side effect that masked geometry must not hide.
_SIDE_EFFECT = re.compile(r"(?<![=!<>])=(?!=)|<<=|>>=|\+\+|--")
# Characters that end a line for a compiler but not for a patch reader, or that a reader cannot see.
_HIDDEN = re.compile(r"[\x00-\x08\x0b-\x1f\x7f\u2028\u2029]")
_LAUNCH_CALL = re.compile(r"\b(" + "|".join(LAUNCH_GEOMETRY) + r")\s*\(")
_OPEN, _CLOSE = "([{", ")]}"

# The masked geometry is read by a narrow grammar: names, numbers, arithmetic, comparisons,
# ?:, member access and brackets; a call only to one of these.
GEOMETRY_CALLS = frozenset({"min", "max", "std::min", "std::max", "ceil", "floor", "std::ceil", "std::floor",
                            "ceilf", "floorf", "dim3", "sizeof", "alignof"})
_GEOMETRY_REFUSED_WORDS = frozenset({"throw", "new", "delete", "co_await", "co_yield", "co_return", "asm", "__asm",
                                     "__asm__", "operator", "typeid", "dynamic_cast", "reinterpret_cast",
                                     "const_cast", "goto", "return", "volatile"})
# A cast, or a min or max given its type, to a built-in arithmetic type only: a class's constructor
# or conversion would run code.
_ARITHMETIC = (r"(?:const\s+)?(?:(?:std::)?u?int(?:8|16|32|64)_t|(?:std::)?size_t|(?:std::)?ptrdiff_t"
               r"|(?:(?:unsigned|signed|long|short|int|char|float|double)\b\s*)+)")
_CAST = re.compile(r"\b(static_cast|std::min|std::max)\s*<\s*" + _ARITHMETIC + r"\s*>\s*\(")
# Digraphs and trigraphs spell brackets and # another way.
_GRAPHS = ("<%", "%>", "<:", ":>", "%:", "??")
_GEOMETRY_TOKEN = re.compile(
    r"(?P<num>(?:0[xX][0-9a-fA-F]+|\d+\.?\d*(?:[eE][+-]?\d+)?|\.\d+(?:[eE][+-]?\d+)?)[uUlLfF]*)"
    r"|(?P<id>(?:::)?[A-Za-z_]\w*(?:::[A-Za-z_]\w*)*)"
    r"|(?P<op>->|<<|>>|<=|>=|==|!=|&&|\|\||[-+*/%&|^~!<>?:,.()\[\]{}])")

# A build file is read as an allow-list: the flags below and, on a link command's own line, the
# library names may change; every other word must stay as it was, in order.
_ALLOWED_FLAG = re.compile(
    r"-O(?:[0-3sgz]|fast)?"
    r"|-f(?!(?:no-)?(?:plugin|pass-plugin|profile|sanitize|instrument|openmp|xray|coverage|gpu-sanitize|offload"
    r"|embed-offload-object|rewrite-map-file|module|implicit-module-maps|prebuilt-module-path"
    r"|randomize-layout-seed-file|use-ld|ld-path|auto-profile|cs-profile|memory-profile|thinlto-index"
    r"|basic-block-sections|basic-block-address-map|cuda-include-gpubinary|crash-diagnostics"
    r"|save-optimization-record|optimization-record-file|time-trace|proc-stat-report|stack-usage"
    r"|experimental|openacc|test-coverage|syntax-only|trigraphs|digraphs|ms-|borland-extensions"
    r"|dollars-in-identifiers|delayed-template-parsing|access-control))"
    r"[A-Za-z][\w+.-]*(?:=[\w+.-]+)?"
    r"|-m(?!llvm|link)[A-Za-z][\w+.-]*(?:=[\w+.-]+)?"
    r"|--offload-arch=[\w:+-]+|--cuda-gpu-arch=\w+"
    r"|-l[\w.+-]+|-L[\w./+-]+|-g[\w-]*|-W[a-z][\w=-]*")
_FLAG_VAR = re.compile(r"[A-Z_]*FLAGS[A-Z0-9_]*|LDLIBS|LIBS|LDADD")
# The commands whose words are compiler or linker flags (CMake, and meson's own), and those whose
# words are libraries; a carrier line drops its allowed flags (and libraries), any other keeps them.
_FLAG_COMMANDS = frozenset({"add_compile_options", "target_compile_options", "add_link_options",
                            "target_link_options", "add_project_arguments", "add_global_arguments",
                            "add_project_link_arguments", "add_global_link_arguments"})
_LINK_COMMANDS = frozenset({"target_link_libraries", "link_libraries"})
_SCOPES = frozenset({"PRIVATE", "PUBLIC", "INTERFACE", "BEFORE"})
_LIB_WORD = re.compile(r"[A-Za-z_][\w:.+-]*")
# A make recipe line that runs a compiler: its flags are compiler flags.
_COMPILER = re.compile(r"\t[@+-]*\s*(?:\$[({](?:CC|CXX|HIPCC|NVCC|HIP_CC|HIPCXX|MPICC|MPICXX|LD)[)}]"
                       r"|(?:\S*/)?(?:hipcc|nvcc|amdclang\+\+|amdclang|clang\+\+|clang|g\+\+|gcc|c\+\+|cc"
                       r"|mpicxx|mpicc))(?=\s|$)")
# A shell separator or command call on a carrier line: the words after it are another command's.
_SEPARATOR = {"make": re.compile(r"[;&|`]|\$\$\(|\$[({]shell\b"), "cmake": re.compile(r"[&|`]"),
              "meson": re.compile(r"[&|`]")}
# Where a CMake or meson string, bracket argument or comment opens.
_CMAKE_OPENER = re.compile(r'#?\[(=*)\[|#|"')
_MESON_OPENER = re.compile(r"'''|#|'")
_ASSIGN = re.compile(r"\s*([A-Za-z_][\w.]*)\s*(::=|:=|\+=|\?=|!=|=)(.*)", re.DOTALL)
_BUILD_WORD = re.compile(r"[^\s()\[\]\"';]+")
MAKE_SUFFIXES = frozenset({".mk", ".make"})
MAKE_NAMES = frozenset({"Makefile", "makefile", "GNUmakefile"})
# A makefile named by use: Makefile.hip, makefile.amd, GNUmakefile.rocm (any suffix after the name).
_MAKE_NAMED = re.compile(r"(?:Makefile|makefile|GNUmakefile)\.[^/]+")
# The file a make run reads with -f (or --file, --makefile), in a shell command or in an argv list
# written in Python, JSON or YAML: the make word first, then other words, then -f and the file.
_MAKE_WORD = r"(?:[^\s\"',\[\]]*/)?g?make|\$[({]MAKE[)}]"
_MAKE_F_SHELL = re.compile(r"(?:^|[\s\"'`(])(?:" + _MAKE_WORD + r")\s[^\n;&|`]*?(?<=\s)"
                           r"(?:-f\s*|--file[= ]|--makefile[= ])([^\s\"';&|`)]+)")
_ARGV_ITEM = r"\s*[fbr]?[\"'][^\"'\n]*[\"']\s*,"
_MAKE_F_ARGV = re.compile(r"[\"'](?:" + _MAKE_WORD + r")[\"']\s*,(?:" + _ARGV_ITEM + r")*?\s*[\"']"
                          r"(?:(?:-f|--file|--makefile)[\"']\s*,\s*[fbr]?[\"']|-f|--file=|--makefile=)"
                          r"([^\"'\n]+)[\"']")
MESON_NAMES = frozenset({"meson.build", "meson_options.txt"})


@dataclass
class FileDiff:
    path: str
    headers: list[str] = field(default_factory=list)
    hunks: list[tuple[str, list[tuple[str, str]]]] = field(default_factory=list)


def _strip_prefix(name: str) -> str | None:
    name = name.split("\t", 1)[0].rstrip()
    if name == "/dev/null":
        return None
    return name.split("/", 1)[1] if "/" in name else name


def _read_hunks(lines: list[str], i: int, f: FileDiff, problems: list[str]) -> int:
    while i < len(lines) and lines[i].startswith("@@"):
        m = _HUNK.match(lines[i])
        if not m:
            problems.append(f"{f.path}: a hunk header that cannot be read ({lines[i][:60]!r})")
            return len(lines)
        old = 1 if m.group(2) is None else int(m.group(2))
        new = 1 if m.group(4) is None else int(m.group(4))
        head, body = lines[i], []
        i += 1
        while old > 0 or new > 0:
            line = lines[i] if i < len(lines) else None
            if line is not None and line.startswith("\\"):
                i += 1
                continue
            tag = None if line is None else (line[:1] or " ")  # git apply reads an empty line as context
            if tag not in (" ", "-", "+") or (tag in " -" and old == 0) or (tag in " +" and new == 0):
                problems.append(f"{f.path}: the hunk {head.split(' @@')[0]} @@ ends before its counts")
                return len(lines)
            old -= tag in " -"
            new -= tag in " +"
            body.append((tag, line[1:]))
            i += 1
        while i < len(lines) and lines[i].startswith("\\"):
            i += 1
        f.hunks.append((head, body))
    return i


def parse(text: str) -> tuple[list[FileDiff], list[str]]:
    """The file diffs of a patch, read as git apply reads them, and what could not be read."""
    lines = text.split("\n")
    if lines and lines[-1] == "":
        lines.pop()
    files: list[FileDiff] = []
    problems: list[str] = []
    i = 0
    while i < len(lines):
        line = lines[i]
        if line.startswith("diff --git "):
            m = _GIT.match(line)
            f = FileDiff(path=m.group(2) if m else line[len("diff --git "):])
            i += 1
            while i < len(lines) and not lines[i].startswith(("--- ", "@@", "diff --git ")):
                if lines[i].startswith(tuple(h for h, _ in REFUSED_HEADERS) + ("index ", "similarity",
                                                                                "dissimilarity", "rename to",
                                                                                "copy to", "new mode")):
                    f.headers.append(lines[i])
                    i += 1
                else:
                    break
            names = list(m.groups()) if m else []
            if i + 1 < len(lines) and lines[i].startswith("--- ") and lines[i + 1].startswith("+++ "):
                a, b = _strip_prefix(lines[i][4:]), _strip_prefix(lines[i + 1][4:])
                names += [n for n in (a, b) if n is not None]
                f.path = b or a or f.path
                i += 2
            if len(set(names)) > 1:
                f.headers.append("names differ")
            i = _read_hunks(lines, i, f, problems)
            files.append(f)
        elif line.startswith("--- ") and i + 1 < len(lines) and lines[i + 1].startswith("+++ "):
            a, b = _strip_prefix(line[4:]), _strip_prefix(lines[i + 1][4:])
            f = FileDiff(path=b or a or "?")
            if a is None:
                f.headers.append("new file mode")
            elif b is None:
                f.headers.append("deleted file mode")
            elif a != b:
                f.headers.append("names differ")
            i = _read_hunks(lines, i + 2, f, problems)
            files.append(f)
        else:
            i += 1
    return files, problems


def _close(s: str, start: int) -> int:
    """The index just past the bracket that closes s[start] (an opening bracket), or -1."""
    depth = 0
    for j in range(start, len(s)):
        if s[j] in _OPEN:
            depth += 1
        elif s[j] in _CLOSE:
            depth -= 1
            if depth == 0:
                return j + 1
    return -1


def _drop_group(s: str, word: str, keep: str, parts: list[str]) -> str:
    """Each `word(...)` or `word{...}` in s replaced by `keep`; what was dropped goes to parts."""
    out, i = [], 0
    for m in re.finditer(r"\b" + re.escape(word) + r"\s*(?=[({])", s):
        if m.start() < i:
            continue
        end = _close(s, m.end())
        if end < 0:
            continue
        parts.append(s[m.end():end])
        out.append(s[i:m.start()] + keep)
        i = end
    return "".join(out) + s[i:]


def _top_level(s: str) -> str:
    """The characters of s outside any bracket."""
    out, depth = [], 0
    for ch in s:
        depth -= ch in _CLOSE
        if depth == 0 and ch not in _CLOSE:
            out.append(ch)
        depth += ch in _OPEN
    return "".join(out)


def _opens_template(arg: str) -> bool:
    """An argument with more lone `<` than lone `>` outside brackets: a template its comma split."""
    top = _top_level(arg)
    return len(re.findall(r"(?<!<)<(?![<=])", top)) > len(re.findall(r"(?<![->])>(?![>=])", top))


def _mask_calls(s: str, parts: list[str]) -> str:
    out, i = [], 0
    for m in _LAUNCH_CALL.finditer(s):
        if m.start() < i:
            continue
        open_at = m.end() - 1
        end = _close(s, open_at)
        if end < 0:
            continue
        args, depth, cur = [], 0, []
        for ch in s[open_at + 1:end - 1]:
            if ch in _OPEN:
                depth += 1
            elif ch in _CLOSE:
                depth -= 1
            if ch == "," and depth == 0:
                args.append("".join(cur))
                cur = []
            else:
                cur.append(ch)
        args.append("".join(cur))
        geometry = LAUNCH_GEOMETRY[m.group(1)]
        if any(_opens_template(a) for a in args[:max(geometry) + 1]):
            continue  # a template whose commas this split cannot place: nothing is masked
        parts += [a for k, a in enumerate(args) if k in geometry]
        args = ["_" if k in geometry else a.strip() for k, a in enumerate(args)]
        out.append(s[i:m.start()] + m.group(1) + "(" + ", ".join(args) + ")")
        i = end
    return "".join(out) + s[i:]


def _chevrons(s: str, parts: list[str]) -> str:
    def keep(m: re.Match) -> str:
        parts.append(m.group(1))
        return "<<<>>>"
    return re.sub(r"<<<(.*?)>>>", keep, s)


def _declarations(s: str, parts: list[str]) -> str:
    """Each `dim3 name(...)`, `dim3 name{...}` or `dim3 name = ...` with its initialiser masked."""
    out, i = [], 0
    for m in re.finditer(r"\bdim3 ([A-Za-z_]\w*) ?(?=[({=])", s):
        if m.start() < i:
            continue
        at = m.end()
        if s[at] == "=":
            end, depth = at + 1, 0
            while end < len(s) and not (depth == 0 and s[end] in ",;"):
                depth += (s[end] in _OPEN) - (s[end] in _CLOSE)
                end += 1
            parts.append(s[at + 1:end])
            out.append(s[i:m.start()] + f"dim3 {m.group(1)} = _")
        else:
            end = _close(s, at)
            if end < 0:
                continue
            parts.append(s[at:end])
            out.append(s[i:m.start()] + f"dim3 {m.group(1)}()")
        i = end
    return "".join(out) + s[i:]


def mask(line: str, parts: list[str] | None = None) -> str:
    """The line with its launch geometry masked and its white space collapsed; the masked
    geometry goes to parts."""
    parts = [] if parts is None else parts
    s = re.sub(r"\s+", " ", line).strip()
    quote = min((k for k in (s.find('"'), s.find("'")) if k >= 0), default=len(s))
    if quote < len(s):  # only what stands before the first quote: a literal's text is never geometry
        return re.sub(r"\s+", " ", mask(s[:quote], parts) + s[quote:]).strip()
    s = _drop_group(s, "__launch_bounds__", "", parts)
    s = _chevrons(s, parts)
    s = _drop_group(s, "dim3", "dim3()", parts)
    s = _declarations(s, parts)
    s = _mask_calls(s, parts)
    return re.sub(r"\s+", " ", s).strip()


def _continues(line: str | None) -> bool:
    """A line that the compiler joins to the next: it ends in a backslash or its trigraph."""
    return line is not None and line.rstrip().endswith(("\\", "??/"))


def _blinds(line: str) -> bool:
    """A line after which this check no longer knows, line by line, where a statement ends: one
    the compiler joins to the next (a // comment or a macro takes the next line in), one holding a
    block comment mark (a comment may close on a later // line), or a preprocessor line."""
    s = line.strip()
    return _continues(line) or "/*" in s or "*/" in s or s.startswith(("#", "%:", "??="))


def _code_line(line: str) -> bool:
    """A line that is neither blank nor a // comment line."""
    s = line.strip()
    return bool(s) and not s.startswith("//")


def _ends_statement(code: str | None) -> bool:
    """The code line before a dim3 declaration leaves it a statement of its own: it ends in `;`
    or a brace ("" at the start of the file). A brace-less for, if, while or else ends otherwise,
    and would take the declaration as its body. None (no code line before it in the hunk, or one
    after a line that _blinds the side: a block comment mark, a preprocessor line) is no. So is a
    line with a // comment, whose last character may be the comment's (`if (n) // {`)."""
    if code is None:
        return False
    if code == "":
        return True
    s = code.strip()
    return "//" not in s and s.endswith((";", "{", "}"))


def _left_out(line: str, before: str | None, code: str | None = None,
              others: frozenset[str] = frozenset()) -> bool:
    """A line that this check leaves out of both sides: blank, a // comment, or a dim3
    declaration alone on its line after a code line that ends a statement (`code`) whose name is
    no builtin and none of `others` (the names the hunk's other lines use outside the geometry).
    Never one that the line before it may continue (`before` is the line before it on its side
    of the hunk, "" at the start of the file, None when the hunk does not show it), one that
    continues onto the next, or one that holds a block comment mark or a hidden line break."""
    if before is None or _continues(before) or _continues(line) or _HIDDEN.search(line.rstrip("\r")):
        return False
    s = line.strip()
    if not s:
        return True
    if s.startswith("//"):
        return "/*" not in s and "*/" not in s
    m = _DIM3_MASKED.fullmatch(mask(s))
    return bool(m) and _ends_statement(code) and m.group(1) not in BUILTIN_DIMS and m.group(1) not in others


def _side(body: list[tuple[str, str]], tags: str, at_start: bool) -> list[str]:
    """One side of a hunk as this check compares it: its lines in order, those left out dropped,
    the rest masked."""
    masked = [mask(text) for _, text in body]
    words = [set(_WORD.findall(m)) if _code_line(text) else set() for (_, text), m in zip(body, masked)]
    declares = [(_DIM3_MASKED.fullmatch(m.strip()) or [None, None])[1] for m in masked]
    out, before, code = [], ("" if at_start else None), ("" if at_start else None)
    blind = False   # set for good by the first line _blinds: no statement end is read after it
    for j, (tag, text) in enumerate(body):
        if tag not in tags:
            continue
        # The names the hunk's other code lines use (a comment line uses none): a declaration of
        # the same name (the other side's form of a changed declaration) is no use of it.
        others = frozenset().union(*(w for i, w in enumerate(words)
                                     if i != j and (declares[j] is None or declares[i] != declares[j])))
        if not _left_out(text, before, None if blind else code, others):
            out.append(mask(text))
        if _code_line(text):
            # A line whose predecessor the hunk does not show may be the tail of a comment or a
            # macro continued from above: it ends no statement this check can see.
            code = text if before is not None else None
        before = text
        blind = blind or _blinds(text)
    return out


def geometry_problem(part: str) -> str | None:
    """What the narrow geometry grammar does not read in one masked part, or None."""
    for mark in ("/*", "*/", "//"):
        if mark in part:
            return f"a comment mark {mark!r}"
    for mark in _GRAPHS:
        if mark in part:
            return f"a digraph or trigraph {mark!r}"
    s = _CAST.sub(lambda m: " (" if m.group(1) == "static_cast" else m.group(1) + "(", part)
    tokens, at = [], 0
    while at < len(s):
        if s[at].isspace():
            at += 1
            continue
        m = _GEOMETRY_TOKEN.match(s, at)
        if not m:
            return f"a character the geometry grammar does not read ({s[at]!r})"
        tokens.append((m.lastgroup, m.group()))
        at = m.end()
    stack: list[str] = []
    prev: tuple[str, str] | None = None
    before_prev: tuple[str, str] | None = None
    for kind_, t in tokens:
        if kind_ == "id" and t.split("::")[-1] in _GEOMETRY_REFUSED_WORDS:
            return f"{t!r}"
        if t in _OPEN:
            callee = prev is not None and prev[0] == "id"
            if t == "(" and callee and (prev[1] not in GEOMETRY_CALLS
                                        or (before_prev is not None and before_prev[1] in (".", "->"))):
                return f"a call to {prev[1]}"
            if t == "{" and callee and prev[1] != "dim3":
                return f"an object of {prev[1]} built"
            if t in "({" and prev is not None and prev[1] in (")", "]", "}", ">"):
                return "a call through an expression"
            stack.append(t)
        elif t in _CLOSE:
            if not stack or _OPEN.index(stack.pop()) != _CLOSE.index(t):
                return "unbalanced brackets"
        before_prev, prev = prev, (kind_, t)
    return "unbalanced brackets" if stack else None


def _declared(path: str, build_files) -> bool:
    """A path the project's declared build reads as a makefile: exactly the component-relative path
    named. A make run with -C is not resolved (its makefile is read by its name, or refused): a
    source elsewhere that only shares the declared file's name stays a source."""
    return path in build_files


def _make_file(path: str, build_files=()) -> bool:
    """A makefile by its name or by use. A Makefile.* whose suffix is a source suffix (Makefile.cpp,
    Makefile.hip) is one only by use (declared in build_files): undeclared it is a source, so a
    logic change in a C++ file named Makefile.cpp is not read with the make allow-list (row
    makefile-name-source-suffix)."""
    p = PurePosixPath(path)
    if _declared(path, build_files):
        return True
    if _MAKE_NAMED.fullmatch(p.name) is not None:
        return p.suffix.lower() not in SOURCE_SUFFIXES
    return p.name in MAKE_NAMES or p.suffix in MAKE_SUFFIXES


def kind(path: str, build_files=()) -> str:
    """build, source or other. A makefile is a build file by its name (Makefile, Makefile.* with no
    source suffix, *.mk, *.make) or by use: `build_files` are the files the project's declared build
    runs make -f on (build_files_used), so a declared Makefile.hip is read as a makefile, not as a
    HIP source; undeclared it is a source."""
    p = PurePosixPath(path)
    if p.name in BUILD_NAMES or p.suffix in BUILD_SUFFIXES or _make_file(path, build_files):
        return "build"
    if p.suffix.lower() in SOURCE_SUFFIXES:
        return "source"
    return "other"


def _dialect(path: str, build_files=()) -> str:
    p = PurePosixPath(path)
    if _make_file(path, build_files):
        return "make"
    if p.name == "CMakeLists.txt" or p.suffix == ".cmake":
        return "cmake"
    if p.name in MESON_NAMES:
        return "meson"
    return "other"


def build_tokens(line: str) -> list[str]:
    """The words of a build line: a make assignment's name and operator, then every word between
    white space, brackets, quotes and semicolons (a CMake list is split), commas trimmed."""
    head = []
    m = _ASSIGN.match(line)
    if m:
        head, line = [m.group(1), m.group(2)], m.group(3)
    return head + [w for w in (x.strip(",") for x in _BUILD_WORD.findall(line)) if w]


def residual(tokens: list[str], carrier: str | None = None, own: bool = True) -> tuple[str, ...]:
    """The words of a build line that L2 may not change. On a carrier line (`carrier` is "flags",
    "link" or "package") the allowed flags are dropped, and on a link line the library names too
    (not the command or its target on the command's own line); on a package command's own line its
    package name. Every word of any other line is kept."""
    out = []
    for k, t in enumerate(tokens):
        if carrier and _ALLOWED_FLAG.fullmatch(t):
            continue
        if carrier == "link" and _LIB_WORD.fullmatch(t) \
                and not (own and (k == 0 or (k == 1 and tokens[0].startswith("target_")))):
            continue
        if carrier == "package" and own and k == 1 and _LIB_WORD.fullmatch(t):
            continue
        out.append(t)
    return tuple(out)


def _carrier(tokens: list[str], text: str, dialect: str) -> str | None:
    """What a build line that starts a make logical line or a CMake or meson command carries."""
    if dialect == "make":
        if text.startswith("\t"):
            return "flags" if _COMPILER.match(text) else None
        m = _ASSIGN.match(text)
        return "flags" if m and m.group(2) != "!=" and _FLAG_VAR.fullmatch(m.group(1)) else None
    cmd = tokens[0] if tokens else ""
    if cmd == "set" and dialect == "cmake":
        return "flags" if len(tokens) > 1 and _FLAG_VAR.fullmatch(tokens[1]) else None
    if cmd in _FLAG_COMMANDS:
        return "flags"
    if cmd in _LINK_COMMANDS and dialect == "cmake":
        return "link"
    if cmd == "find_package" and dialect == "cmake":
        return "package"
    return None


def _pure(tokens: list[str], text: str, dialect: str) -> bool:
    """A build line that only adds allowed flags or libraries: an append (+=) to a make flag variable,
    a CMake flag variable set to itself and more, or a compile option, link option, link library or
    package command. An assignment is not one: it replaces what the variable held, a -D included."""
    if not tokens:
        return False
    cmd, rest = tokens[0], tokens[1:]
    flag = _ALLOWED_FLAG.fullmatch
    if dialect == "make":
        return bool(_FLAG_VAR.fullmatch(cmd)) and rest[:1] == ["+="] and all(flag(t) for t in rest[1:])
    if dialect != "cmake":
        return False
    if cmd == "set":
        var = rest[0] if rest else ""
        self_ref = "${" + var + "}"
        return bool(_FLAG_VAR.fullmatch(var)) and self_ref in text and all(t == self_ref or flag(t) for t in rest[1:])
    if cmd in ("add_compile_options", "add_link_options"):
        return all(t == "BEFORE" or flag(t) for t in rest)
    if cmd in ("target_compile_options", "target_link_options"):
        return bool(rest) and bool(_LIB_WORD.fullmatch(rest[0])) and all(t in _SCOPES or flag(t) for t in rest[1:])
    if cmd == "target_link_libraries":
        return bool(rest) and bool(_LIB_WORD.fullmatch(rest[0])) \
            and all(t in _SCOPES or flag(t) or _LIB_WORD.fullmatch(t) for t in rest[1:])
    if cmd == "link_libraries":
        return all(flag(t) or _LIB_WORD.fullmatch(t) for t in rest)
    if cmd == "find_package":
        return bool(rest) and bool(_LIB_WORD.fullmatch(rest[0])) and all(t in ("REQUIRED", "QUIET", "CONFIG")
                                                                         for t in rest[1:])
    return False


def _closer_at(text: str, i: int, closer: str) -> int:
    """Where in text, from i, the closer of a string or bracket argument stands (a quote escaped
    by a backslash does not close), or -1."""
    while i < len(text):
        if closer in ('"', "'") and text[i] == "\\":
            i += 2
        elif text.startswith(closer, i):
            return i
        else:
            i += 1
    return -1


def _code(text: str, dialect: str, inside: str | None) -> tuple[str, str | None]:
    """A CMake or meson line with its strings, bracket arguments and comments taken out, and the
    closer of one it leaves open (it runs on to the next line), or None. `inside` is the closer of
    one an earlier line left open. A bracket in them is no bracket of a command."""
    opener = _CMAKE_OPENER if dialect == "cmake" else _MESON_OPENER
    out, i = [], 0
    while True:
        if inside:
            j = _closer_at(text, i, inside)
            if j < 0:
                return "".join(out), inside
            i, inside = j + len(inside), None
        m = opener.search(text, i)
        if not m:
            return "".join(out) + text[i:], None
        out.append(text[i:m.start()])
        if m.group(0) == "#":
            return "".join(out), None
        inside = "]" + m.group(1) + "]" if m.group(0).endswith("[") else m.group(0)
        i = m.end()


def _cmake_closes(line: str, dialect: str) -> bool:
    """A CMake line after which a new command may start: it ends in a bracket that closes all it
    opened, outside strings and comments, and leaves no string open."""
    code, still = _code(line, dialect, None)
    t = code.strip()
    return still is None and t.endswith(")") and t.count("(") <= t.count(")")


def _build_droppable(text: str, before: str | None, top: bool, dialect: str) -> bool:
    """A changed build line this check leaves out of both sides: blank, or a pure flag line. Never
    one that the line before may continue, one that continues, a make recipe line, a comment (it may
    sit inside a string or a define, where it is content), or (CMake) a flag line that is not a whole
    command at the top level."""
    if before is None or _continues(before) or _continues(text) or (dialect == "make" and text.startswith("\t")):
        return False
    s = text.strip()
    if not s:
        return True
    if s.startswith("#") or not _pure(build_tokens(text), text, dialect):
        return False
    if dialect == "make":
        return True
    whole = s.endswith(")") and s.count("(") == s.count(")") and re.match(r"[A-Za-z_]\w*\s*\(", s) is not None
    return whole and top and _code(text, dialect, None)[1] is None


def _build_side(body: list[tuple[str, str]], tags: str, at_start: bool, dialect: str,
                first: int = 1) -> list[tuple[tuple[str, ...], int, str, str]]:
    """One side of a build hunk as this check compares it: the residual words of each line in
    order, with the line's number on that side (from `first`), its text and its tag, the droppable
    changed lines left out. What a line carries is read from the make logical line or the CMake or meson
    command it belongs to; where the hunk does not show that (a line with no line before it, a
    command opened above the hunk), nothing is dropped from it."""
    out: list[tuple[tuple[str, ...], int, str, str]] = []
    number = first - 1
    before = "" if at_start else None
    known, depth, open_carrier = at_start, 0, None  # CMake and meson: the bracket depth, once known
    inside = None  # CMake and meson: the closer of a string or bracket argument a line left open
    line_carrier = None  # make: what the logical line in progress carries
    for tag, text in body:
        if tag not in tags:
            continue
        number += 1
        tokens = build_tokens(text)
        top = False
        if dialect == "make":
            if before is None:
                carrier, own = None, True
            elif _continues(before):
                carrier, own = line_carrier, False
            else:
                carrier, own = _carrier(tokens, text, dialect), True
            if _SEPARATOR[dialect].search(text):
                carrier = None
            line_carrier = carrier
        elif dialect in ("cmake", "meson"):
            top = known and depth == 0 and inside is None
            if top:
                carrier, own = _carrier(tokens, text, dialect), True
            else:
                carrier, own = (open_carrier if known and inside is None else None), False
            if _SEPARATOR[dialect].search(text):
                carrier = open_carrier = None
            if not known:
                if _cmake_closes(text, dialect):
                    known, depth, open_carrier = True, 0, None
            else:
                code, inside = _code(text, dialect, inside)
                depth += code.count("(") - code.count(")")
                if depth <= 0:
                    depth, open_carrier = 0, None
                elif top:
                    open_carrier = carrier
        else:
            carrier, own = None, True
        if tag == " " or not _build_droppable(text, before, top, dialect):
            out.append((residual(tokens, carrier, own), number, text, tag))
        before = text
    return out


def _first_difference(old: list, new: list) -> str:
    first = next((k for k in range(min(len(old), len(new))) if old[k] != new[k]), min(len(old), len(new)))
    shown = new[first] if first < len(new) else old[first]
    return (" ".join(shown) if isinstance(shown, tuple) else shown)[:80]


def _build_hunk_refusals(path: str, where: str, body: list[tuple[str, str]], at_start: bool,
                         build_files=()) -> list[str]:
    dialect = _dialect(path, build_files)
    m = _HUNK.match(where)
    old = _build_side(body, " -", at_start, dialect, int(m.group(1)))
    new = _build_side(body, " +", at_start, dialect, int(m.group(3)))
    if [r for r, _, _, _ in old] == [r for r, _, _, _ in new]:
        return []
    k = next((k for k in range(min(len(old), len(new))) if old[k][0] != new[k][0]), min(len(old), len(new)))
    # Name the changed line where the sides part: the added one, else the removed one.
    at = [(s, x) for s, x in (("new", new[k] if k < len(new) else None), ("old", old[k] if k < len(old) else None))
          if x is not None]
    side, (_, number, text, _) = next(((s, x) for s, x in at if x[3] != " "), at[0])
    return [f"{path}: {where}: changes more than the build's allowed flags and libraries (L3), first at "
            f"{side} line {number}: {text.strip()[:80]!r}"]


def _source_hunk_refusals(path: str, where: str, body: list[tuple[str, str]], at_start: bool) -> list[str]:
    for tag, text in body:
        if tag != "+":
            continue
        parts: list[str] = []
        mask(text, parts)
        for p in parts:
            if _SIDE_EFFECT.search(p):
                return [f"{path}: {where}: an assignment or increment inside the launch geometry (L3): {p[:80]!r}"]
            why = geometry_problem(p)
            if why:
                return [f"{path}: {where}: the launch geometry holds {why} (L3): {p.strip()[:80]!r}"]
    old, new = _side(body, " -", at_start), _side(body, " +", at_start)
    if old == new:
        return []
    return [f"{path}: {where}: changes more than the launch configuration (L3), first at "
            f"{_first_difference(old, new)!r}"]


def _file_refusals(f: FileDiff, build_files=()) -> list[str]:
    for header, what in REFUSED_HEADERS:
        if any(h.startswith(header) for h in f.headers):
            return [f"{f.path}: {what} is not launch configuration (L3)"]
    if not f.hunks:
        return [f"{f.path}: no hunk to judge"]
    k = kind(f.path, build_files)
    if k == "other":
        return [f"{f.path}: not a source or build file; at L2 only the launch configuration in the source and "
                f"the build's flags and libraries change (L3)"]
    out = []
    for head, body in f.hunks:
        where = head.split(" @@")[0] + " @@"
        hidden = next((t for tag, t in body if tag != " " and _HIDDEN.search(t.rstrip("\r"))), None)
        if hidden is not None:
            out.append(f"{f.path}: {where}: a control character a reader cannot see (L3): {hidden[:80]!r}")
            continue
        at_start = int(_HUNK.match(head).group(1)) <= 1  # git apply anchors such a hunk at the top
        if k == "build":
            out += _build_hunk_refusals(f.path, where, body, at_start, build_files)
        else:
            out += _source_hunk_refusals(f.path, where, body, at_start)
    return out


def l2_refusals(text: str, build_files=()) -> list[str]:
    """Why a patch is not an L2 change; empty when it changes only the launch configuration in
    the source and the build's flags and libraries. `build_files` are the component-relative paths
    the project's declared build runs make -f on (build_files_used): read as makefiles. Fail
    closed: what cannot be read is refused."""
    files, problems = parse(text if isinstance(text, str) else "")
    if problems:
        return problems
    if not files:
        return ["the patch holds no file change that git apply would read"]
    out = []
    for f in files:
        out += _file_refusals(f, tuple(build_files))
    return out


def make_files_named(text: str) -> set[str]:
    """The files a make run in `text` reads with -f, --file or --makefile: in a shell command
    (`make -C x -f Makefile.hip all`) or an argv list (`["make", "-f", "Makefile.hip", ...]`).
    A leading ./ is dropped; a name with a variable or a template in it is not a file name."""
    out = set()
    for m in list(_MAKE_F_SHELL.finditer(text)) + list(_MAKE_F_ARGV.finditer(text)):
        name = next(g for g in m.groups() if g is not None).strip()
        while name.startswith("./"):
            name = name[2:]
        if name and not re.search(r"[${}<>*?\\]", name) and not name.startswith(("/", "../")) \
                and "/../" not in name:
            out.add(name)
    return out


def build_files_used(project, root) -> frozenset[str]:
    """The files the project's declared build runs make -f on: read from the build adapter's argv in
    project.yaml and from its recipe - each argv word that names a file under the project root (a
    program core.frozen hashes by its bytes, so never one reached through a link), and the Python
    modules it imports from its own directory, transitively, only under adapters/ (the tree
    core.frozen hashes whole). Only what the freeze covers is read, so the agent whose patch is
    judged cannot widen the list. Nothing is run."""
    root = Path(root).resolve()
    frozen = root / "adapters"
    argv = list((getattr(project, "adapters", None) or {}).get("build", ()))
    texts, todo, seen = [" ".join(argv), repr(argv)], [], set()
    for word in argv:
        if isinstance(word, str) and word and not word.startswith("-"):
            todo.append((root / word, True))
    while todo:
        path, program = todo.pop()
        try:
            real = path.resolve()
            if program:
                real.relative_to(root)
                if real != Path(os.path.normpath(path)):
                    continue
            else:
                real.relative_to(frozen)
        except (OSError, ValueError, RuntimeError):
            continue
        if real in seen or not real.is_file():
            continue
        seen.add(real)
        try:
            text = real.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        texts.append(text)
        if real.suffix == ".py":
            for m in re.finditer(r"^[ \t]*(?:from[ \t]+([A-Za-z_]\w*)[ \t]+import|import[ \t]+([\w \t,.]+))",
                                 text, re.M):
                names = [m.group(1)] if m.group(1) else [n.split()[0].split(".")[0]
                                                         for n in m.group(2).split(",") if n.strip()]
                todo += [(real.parent / f"{n}.py", False) for n in names]
    return frozenset(n for t in texts for n in make_files_named(t))
