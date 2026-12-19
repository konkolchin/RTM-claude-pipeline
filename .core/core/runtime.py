"""patches/runtime.yaml applied and counted (design 2026-12-09, section 5; plan task P3).

A port's runtime file holds the environment its library is built and run with,
and the device compiler flags its build passes. It is delivered with the patch
series and is NOT part of the freeze: the adapters stay frozen and read it
through the core, so changing it needs no re-freeze. It is counted instead:
core.tree.project_recipe_hash folds sha256(root) in when the file exists, so
evidence produced under one runtime is stale under another (a project without
the file keeps its hash byte for byte).

    snapshot(root) -> Snapshot    the file's bytes, read ONCE for one gate run
    load(src) -> dict | None      the checked document; None when the file is absent
    sha256(src) -> str | None     sha256 of its bytes (bare hex, as milestone.v1 records it)
    build_env(src) -> dict        build.env, and build.device_flags as AEC_DEVICE_FLAGS
    run_env(src, cache_dir=)      run.env, the cache variable pointed into cache_dir
    apply(base, run, last=)       base + run, the tool locations reset to base's, `last` over all
    cache_for(src)                a fresh core-owned cache directory for one try, or None
    applied(src, base, last=)     cache_for + run_env + apply, from one read

`src` is a project root (the file is read there and then) or a Snapshot. A gate
takes ONE snapshot before anything runs and passes it everywhere -- to
core.tree.project_recipe_hash (runtime_snapshot=), the build jail and the run
environments -- so the recipe its evidence names is the runtime it ran with,
even if the file changes on disk while the gate runs.

Two rule sets stand between the file and a process, and both must pass:

  * core.levels.runtime_problems: the runtime.v1 schema, a note for every key,
    device flags as an allowlist of shapes, and the levels deny-list of names;
  * here, for run.env, an ALLOWLIST (review 29 on r304: a list of refused
    names cannot close -- OPENSSL_CONF loads a chosen .so into `python -I`,
    GIT_CONFIG_* rewrites git's config, AMD_OCL_BUILD_OPTIONS_APPEND reaches
    every runtime compile). A run.env name must

      - start with one of RUN_ENV_FAMILIES, the tuning families of the ROCm
        runtime and its math libraries, and OpenMP's;
      - hold none of RUN_ENV_REFUSED_PART (a path, a directory, a library, a
        tool, the device or target selection, logging and dumps, compile
        options) -- CACHE included: the one cache variable is CACHE_VARS;
      - carry a value of RUN_ENV_VALUE: a word, a number or a short list of
        them, never a path (no "/"), at most 256 characters.

    A name outside the allowlist is refused, never dropped: the file is read
    whole or not at all (RuntimeFileError).

build.env keeps the levels deny-list and no allowlist: it reaches only the
build adapter, inside the build jail (core.loop.build_jail), which already runs
the port's own build code; there build_jail.env() sets its own keys last.

The core has the last word on every run:

  * TOOL_VARS (PATH, ROCM_PATH, HIP_PATH and the like) are reset to the core's
    own after run.env is merged, or removed when the core sets none;
  * the CPU-only environment, and the run wrapper's device mask, go over it all;
  * a cache variable (CACHE_VARS) never takes the file's value: it names a file
    in a fresh, empty directory the core made for the try (cache_for), checked
    by realpath, ownership, mode and emptiness before use and removed after.
"""
from __future__ import annotations

import contextlib
import errno
import hashlib
import os
import re
import shutil
import stat
import tempfile
from dataclasses import dataclass
from pathlib import Path

RUNTIME_FILE = Path("patches") / "runtime.yaml"
DEVICE_FLAGS_VAR = "AEC_DEVICE_FLAGS"

# -- run.env: the allowlist ------------------------------------------------------
# The tuning families: the ROCm runtime (HSA_, HIP_, AMD_, GPU_), its math
# libraries, and OpenMP. Kept explicit: a family joins by a reviewed change here.
RUN_ENV_FAMILIES = ("HSA_", "HIP_", "AMD_", "GPU_", "ROCFFT_", "ROCBLAS_", "HIPBLASLT_", "HIPFFT_",
                    "ROCRAND_", "ROCSPARSE_", "ROCSOLVER_", "MIOPEN_", "OMP_", "GOMP_")
# Parts no tuning name holds: where code, data or tools are found, which device or
# target is used, what is logged or dumped, options handed to a compiler.
RUN_ENV_REFUSED_PART = ("PATH", "DIR", "FILE", "HOME", "PREFIX", "ROOT", "LIB", "TOOL", "PLUGIN",
                        "PRELOAD", "AUDIT", "OPTIONS", "FLAGS", "ARGS", "OCL", "ARCH", "TARGET", "GFX",
                        "OVERRIDE", "DEVICE", "VISIBLE", "ORDINAL", "MASK", "LOG", "LAYER", "TRACE",
                        "DEBUG", "DUMP", "PLATFORM", "COMPILER", "CONFIG", "SCRIPT", "CMD", "COMMAND",
                        "EXEC", "CACHE", "DB")
RUN_ENV_VALUE = re.compile(r"^[A-Za-z0-9_.,:+-]{0,256}$")
# The one cache variable: its value in the file is never used; the core points it at
# this file name in the try's own cache directory (rocFFT's kernel cache is a file:
# an SQLite database it opens and never creates a directory for).
CACHE_VARS = {"ROCFFT_RTC_CACHE_PATH": "rocfft_kernel_cache.db"}

# -- the core's tool locations: after run.env, always the core's ----------------
TOOL_VARS = ("PATH", "LD_LIBRARY_PATH", "ROCM_PATH", "ROCM_HOME", "ROCM_ROOT", "ROCM_TARGET_LST",
             "HIP_PATH", "HIP_CLANG_PATH", "HIP_DEVICE_LIB_PATH", "HIP_ROCCLR_HOME", "HIP_PLATFORM",
             "HIP_COMPILER", "HIP_RUNTIME", "HSA_PATH", "LLVM_PATH", "DEVICE_LIB_PATH")


class RuntimeFileError(ValueError):
    """patches/runtime.yaml cannot be read or applied: nothing of it is used."""


@dataclass(frozen=True)
class Snapshot:
    """patches/runtime.yaml as read once: its bytes, or None when there is no file. The recipe
    hash, the checks and every environment of one gate run come from these bytes, never from a
    second read of the path."""
    data: bytes | None

    @property
    def sha256(self) -> str | None:
        return None if self.data is None else hashlib.sha256(self.data).hexdigest()

    def doc(self) -> dict | None:
        """The checked document (RuntimeFileError when it breaks a rule); None: no file."""
        return None if self.data is None else _parse(self.data)


def snapshot(root: Path) -> Snapshot:
    """Read patches/runtime.yaml once (RuntimeFileError for a link, a directory or a special file
    at the path; its content is checked by Snapshot.doc)."""
    return Snapshot(_read(Path(root)))


def _snap(src) -> Snapshot:
    return src if isinstance(src, Snapshot) else snapshot(src)


def run_env_refusal(name: object, value: object) -> str | None:
    """Why `name=value` may not stand in run.env under the allowlist, or None."""
    if not isinstance(name, str):
        return "not an environment variable name"
    if name in CACHE_VARS:
        return None  # its value is never used: the core points it into the try's cache directory
    if not name.startswith(RUN_ENV_FAMILIES):
        return f"not in a tuning family ({', '.join(RUN_ENV_FAMILIES)})"
    part = next((p for p in RUN_ENV_REFUSED_PART if p in name), None)
    if part is not None:
        return f"names a {part.lower()}: not a tuning name"
    if not isinstance(value, str) or not RUN_ENV_VALUE.fullmatch(value):
        return "the value is not a word, a number or a short list of them (no path, at most 256 characters)"
    return None


def _read(root: Path) -> bytes | None:
    """The file's bytes, or None when it is absent. A link, a directory or any special file at
    the path is refused, never followed and never read as "no runtime"."""
    path = Path(root) / RUNTIME_FILE
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC)
    except FileNotFoundError:
        return None
    except NotADirectoryError:
        return None  # patches is a file: there is no patches/runtime.yaml
    except OSError as exc:
        why = "is a link" if exc.errno == errno.ELOOP else f"cannot be opened ({errno.errorcode.get(exc.errno, exc.errno)})"
        raise RuntimeFileError(f"{RUNTIME_FILE} {why}; a runtime file is a regular file") from None
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):  # before fdopen, which refuses a directory itself
            raise RuntimeFileError(f"{RUNTIME_FILE} is not a regular file")
    except BaseException:
        os.close(fd)
        raise
    with os.fdopen(fd, "rb") as f:
        return f.read()


def sha256(src) -> str | None:
    """sha256 of patches/runtime.yaml's bytes (bare hex), or None when the file is absent."""
    return _snap(src).sha256


def load(src) -> dict | None:
    """The checked runtime document, or None when the file is absent (RuntimeFileError when it
    breaks runtime.v1, the levels rules or the run.env allowlist)."""
    return _snap(src).doc()


def _parse(data: bytes) -> dict:
    import yaml
    from core import levels
    from core.loop.gates import load_unique
    try:
        doc = load_unique(data.decode("utf-8"))
    except UnicodeDecodeError:
        raise RuntimeFileError(f"{RUNTIME_FILE} is not UTF-8 text") from None
    except yaml.YAMLError as exc:
        mark = getattr(exc, "problem_mark", None)
        where = f" (line {mark.line + 1})" if mark is not None else ""
        raise RuntimeFileError(f"{RUNTIME_FILE} is not YAML{where}: "
                               f"{getattr(exc, 'problem', None) or type(exc).__name__}") from None
    bad = levels.runtime_problems(doc)
    if not bad:
        for name, value in ((doc.get("run") or {}).get("env") or {}).items():
            why = run_env_refusal(name, value)
            if why:
                bad.append(f"run.env.{name}: {why}")
    if bad:
        raise RuntimeFileError(f"{RUNTIME_FILE}: " + "; ".join(bad))
    return doc


def build_env(src) -> dict:
    """What the build adapter gets beside the jail's own keys: build.env, and build.device_flags
    joined by spaces as AEC_DEVICE_FLAGS (set only when there are flags). Empty when no file."""
    doc = load(src)
    if doc is None:
        return {}
    build = doc.get("build") or {}
    out = dict(build.get("env") or {})
    flags = list(build.get("device_flags") or [])
    if flags:
        out[DEVICE_FLAGS_VAR] = " ".join(flags)
    return out


def _cache_names(doc: dict | None) -> list[str]:
    return [k for k in ((doc or {}).get("run") or {}).get("env") or {} if k in CACHE_VARS]


def check_cache_dir(path: Path) -> Path:
    """`path` as the core's cache directory for one try, or RuntimeFileError: an absolute path
    whose realpath is itself (no link anywhere on it), a directory owned by this user that no one
    else may enter, and empty."""
    p = Path(path)
    if not p.is_absolute() or os.path.realpath(p) != str(p):
        raise RuntimeFileError(f"the cache directory {p} is not its own realpath")
    try:
        st = os.lstat(p)
    except OSError as exc:
        raise RuntimeFileError(f"the cache directory {p} cannot be read ({type(exc).__name__})") from None
    if not stat.S_ISDIR(st.st_mode) or st.st_uid != os.geteuid() or stat.S_IMODE(st.st_mode) & 0o077:
        raise RuntimeFileError(f"the cache directory {p} is not a directory of the core's own, mode 0700")
    with os.scandir(p) as entries:
        if any(True for _ in entries):
            raise RuntimeFileError(f"the cache directory {p} is not empty")
    return p


def run_env(src, cache_dir: Path | None = None) -> dict:
    """run.env, with each cache variable pointed at its file in `cache_dir` (checked first).
    Empty when no file. A file that names a cache variable needs the core's directory: without
    one this is the caller's error (ValueError), never a run with the file's own path."""
    doc = load(src)
    if doc is None:
        return {}
    env = dict((doc.get("run") or {}).get("env") or {})
    names = _cache_names(doc)
    if names:
        if cache_dir is None:
            raise ValueError(f"{RUNTIME_FILE} names {', '.join(names)}: the core's cache directory is required")
        d = check_cache_dir(cache_dir)
        for name in names:
            env[name] = str(d / CACHE_VARS[name])
    return env


@contextlib.contextmanager
def cache_for(src):
    """A fresh, empty cache directory for one try, made by the core outside the project and
    removed after it; None when run.env names no cache variable (or there is no file)."""
    if not _cache_names(load(src)):
        yield None
        return
    made = Path(tempfile.mkdtemp(prefix="aec-runtime-cache-"))
    try:
        yield Path(os.path.realpath(made))
    finally:
        shutil.rmtree(made, ignore_errors=True)


def apply(base: dict, run: dict, *, last: dict | None = None) -> dict:
    """The environment of a run: `base` (the core's), run.env over it, then every TOOL_VARS name
    back to base's value (or removed when base has none), then `last` over all of it."""
    out = dict(base)
    out.update(run)
    for name in TOOL_VARS:
        if name in base:
            out[name] = base[name]
        else:
            out.pop(name, None)
    if last:
        out.update(last)
    return out


@contextlib.contextmanager
def applied(src, base: dict, *, last: dict | None = None):
    """apply(base, run_env(src, <a fresh cache directory>), last=last) for one try, from ONE read
    of the file (or the snapshot given); the cache directory, if any, is removed when the block
    ends."""
    snap = _snap(src)
    with cache_for(snap) as cache:
        yield apply(base, run_env(snap, cache_dir=cache), last=last)
