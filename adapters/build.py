#!/usr/bin/env python3.10
"""The build adapter of this project (contract: .core/contracts/README.md, section 4).

    build.py TREE materialise|build|install --prefix DIR [--target T]

TREE is the library tree the core materialised ({tree:rtm}: the pinned commit plus the patch
series). `build` compiles each upstream program with hipcc for the target profile's architecture
(decision D10) into DIR/bin, never writing into TREE:

    hipcc -x hip --offload-arch=<arch> -O3 [$AEC_DEVICE_FLAGS] -o DIR/bin/<name> TREE/<source>.cu

Exit 0 built; 1 the build ran and failed (the compiler's output is printed whole); 2 could not
run (no hipcc, no tree, unknown target). `materialise` is the core's job: it only checks the tree.
`install` is `build`.
"""
from __future__ import annotations

import argparse
import hashlib
import os
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from rtm_cases import PROGRAMS, ROOT  # noqa: E402

CXXFLAGS = ["-O3"]


def target_arch(target: str) -> str:
    """The offload arch of a target: its profile's top-level `arch:` when a profile is at hand
    (read without PyYAML, which a delivery's fresh venv does not have), else the target name
    itself when it is an arch (gfx...): a delivery carries no core and no target profiles."""
    import re
    for d in (ROOT / "targets", ROOT / ".core" / "amd" / "targets"):
        f = d / f"{target}.yaml"
        if f.is_file():
            m = re.search(r"^arch:\s*[\"']?([A-Za-z0-9_:+-]+)", f.read_text(), re.M)
            if m:
                return m.group(1)
    if re.fullmatch(r"gfx[0-9a-f]+", target):
        return target
    raise FileNotFoundError(f"no target profile for {target!r}")


def hipcc() -> str | None:
    return shutil.which("hipcc") or (str(Path("/opt/rocm/bin/hipcc")) if Path("/opt/rocm/bin/hipcc").exists() else None)


def device_flags() -> list[str]:
    return shlex.split(os.environ.get("AEC_DEVICE_FLAGS", ""))


def build_all(tree: Path, bindir: Path, arch: str) -> tuple[bool, str]:
    """Compile every program; returns (all ok, combined compiler output)."""
    cc = hipcc()
    if cc is None:
        raise FileNotFoundError("hipcc not found on PATH or in /opt/rocm/bin")
    bindir.mkdir(parents=True, exist_ok=True)
    ok, log = True, []
    for name, src in PROGRAMS.items():
        argv = [cc, "-x", "hip", f"--offload-arch={arch}", *CXXFLAGS, *device_flags(),
                "-o", str(bindir / name), str(tree / src)]
        log.append("$ " + " ".join(shlex.quote(a) for a in argv))
        p = subprocess.run(argv, capture_output=True, text=True)
        log.append(p.stdout + p.stderr)
        if p.returncode != 0:
            ok = False
            log.append(f"[build] {src}: hipcc exit {p.returncode}")
    return ok, "\n".join(log)


def cached_build(tree: Path, arch: str) -> tuple[Path | None, str]:
    """Build into work/gpubuild/<hash of sources, flags, arch, hipcc>/bin, reusing an earlier one."""
    h = hashlib.sha256()
    for name, src in sorted(PROGRAMS.items()):
        f = tree / src
        h.update(name.encode() + b"\0" + (f.read_bytes() if f.exists() else b"<missing>") + b"\0")
    h.update(" ".join([arch, *CXXFLAGS, *device_flags(), hipcc() or ""]).encode())
    out = ROOT / "work" / "gpubuild" / h.hexdigest()[:20]
    done = out / "ok"
    if done.exists():
        return out / "bin", "(cached build)"
    if out.exists():
        shutil.rmtree(out)
    ok, log = build_all(tree, out / "bin", arch)
    (out / "build.log").write_text(log)
    if not ok:
        return None, log
    done.write_text("ok\n")
    return out / "bin", log


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("tree")
    ap.add_argument("verb", choices=["materialise", "build", "install"])
    ap.add_argument("--prefix")
    ap.add_argument("--target", default="gfx1100")
    a = ap.parse_args(argv)
    tree = Path(a.tree)
    if not tree.is_dir() or not all((tree / s).is_file() for s in PROGRAMS.values()):
        print(f"build: tree {tree} is missing or lacks the upstream sources", file=sys.stderr)
        return 2
    if a.verb == "materialise":
        return 0
    if not a.prefix:
        print("build: --prefix is required", file=sys.stderr)
        return 2
    try:
        arch = target_arch(a.target)
        ok, log = build_all(tree, Path(a.prefix) / "bin", arch)
    except FileNotFoundError as e:
        print(f"build: {e}", file=sys.stderr)
        return 2
    print(log)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
