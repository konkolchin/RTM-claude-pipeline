#!/usr/bin/env python3.10
"""The build adapter of this project -- a stub until it is written.

Contract: no document. Invocation:

    build materialise|build|install --prefix DIR [--target T]

The contract is described in .core/contracts/README.md. Exit 0 means it ran
and wrote its document; exit 2 means it could not run. This stub always exits
2, so the core reads it as "could not run" and nothing can pass through it.

Device flags: the device compiler flags patches/runtime.yaml keeps
(build.device_flags) reach this adapter in AEC_DEVICE_FLAGS, joined by spaces;
build.env reaches it as plain variables. Pass device_flags() to the device
compiler after the project's own flags -- for example
cmake -DCMAKE_HIP_FLAGS="<own flags> <device_flags()>", or
hipcc <own flags> <device_flags()> -c ... A build that drops them builds
another recipe than the one its evidence is counted under.
"""
import os
import sys


def device_flags() -> list[str]:
    """The kept device compiler flags, in their order; [] when the runtime keeps none. Each flag
    is one word (core.levels.FLAG_ALLOWED), so a split on spaces is exact."""
    return os.environ.get("AEC_DEVICE_FLAGS", "").split()


print("build adapter: not implemented yet -- write adapters/build.py "
      "against .core/contracts/README.md", file=sys.stderr)
sys.exit(2)
