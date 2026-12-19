"""Start a module of this core in a child process, the one way it is done.

    argv(module, *args, interpreter=None) -> list[str]
        [interpreter, "-I", <core>/bin/aec, module, *args]

The interpreter defaults to the one running now (sys.executable: the
justfile's PY / AEC_PYTHON). The child imports THIS core by its explicit
path, whatever its cwd and environment hold; see bin/aec. Pass the project
explicitly (an argument, or AEC_PROJECT_ROOT in the child's environment).

    env(root, base=None) -> dict
        the environment of a child that works on the project at `root`:
        `base` (default os.environ), copied, with AEC_PROJECT_ROOT naming
        `root` whatever `base` said. The one builder every launch shares
        (the gates' core.loop.gates.gate_env, an adapter gate's run, the
        milestone's ladder and bench, a try's and a trial's timed runs, the
        profile): what the child starts without --root, the run wrapper (the
        target layer's sampler) above all, reads the recipe and the pins
        from it, and an inherited value names whatever project the caller's
        caller was in, never necessarily this one.

    interpreter() -> {executable, version, prefix}
        the interpreter running now; core.evidence records it in every
        artifact's host_fingerprint, so a reader of a verdict sees which
        Python produced each cell (AEC_PYTHON or PATH chose it).
"""
from __future__ import annotations

import os
import sys

from core.paths import CORE_ROOT, ENV_VAR

LAUNCHER = CORE_ROOT / "bin" / "aec"


def interpreter() -> dict:
    """The interpreter running now: what every evidence artifact records."""
    return {"executable": sys.executable, "version": sys.version.split()[0], "prefix": sys.prefix}


def argv(module: str, *args: str, interpreter: str | None = None) -> list[str]:
    return [interpreter or sys.executable, "-I", str(LAUNCHER), module, *args]


def env(root, base=None) -> dict:
    """`base` (default os.environ), copied, with AEC_PROJECT_ROOT naming `root`: the root the command
    was given, never one inherited from the caller's environment."""
    out = dict(os.environ if base is None else base)
    out[ENV_VAR] = str(root)
    return out
