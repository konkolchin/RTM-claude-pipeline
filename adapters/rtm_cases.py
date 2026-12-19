"""The cases, models and helpers shared by this project's adapters.

The workload (scope library.workload, decisions D01, D04, D07): the six upstream programs, run in
seven cases (vti2d_FD_RTM once with kind=1 and once with kind=2), each on a deterministic synthetic
layered model generated here, with the upstream parameters except the shot count, which is
reduced through the RTM_NS / RTM_NSX environment variables. Every output file a case writes is
judged (D08).
"""
from __future__ import annotations

import array
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent          # the project
TOOLS = Path(__file__).resolve().parent / "tools"
WORK = ROOT / "work"

# Error lines the upstream programs print and then exit 0 (check_gpu_error calls exit(0)).
ERROR_RE = re.compile(r"(Cuda error|HIP error|hipError|error open|Segmentation fault|Aborted|"
                      r"Memory access fault|out of memory|illegal|core dumped)", re.I)

# The binaries, as named by the upstream Makefile.
PROGRAMS = {
    "tti2d_acousticFD": "Toa_gpu_2dtti_fd_1orderfunction.cu",
    "tti2d_elasticFD": "Toa_gpu_2dtti_fd_elastic.cu",
    "tti2d_acousticRTM": "Toa_gpu_2dtti_rtm_adcigs_1orderfunciton.cu",
    "vti2d_FD_RTM": "Toa_gpu2DvtiFdRtmAdcigsLaplace.cu",
    "vti3Dfd": "Toa_gpu_3dvti_fd_1orderfunciton.cu",
    "vti3Drtm": "Toa_gpu_3dvti_rtm_adcigs_1orderfunction.cu",
}

# Shot-count overrides (D07): variable in the source -> environment variable.
OVERRIDES = {
    "tti2d_elasticFD": {"ns": "RTM_NS"},
    "tti2d_acousticRTM": {"ns": "RTM_NS"},
    "vti3Drtm": {"ns": "RTM_NS", "nsx": "RTM_NSX"},
}

_TTI = ("vel", "epsilon", "delta", "theta")
CASES = [
    {"id": "tti2d_acousticFD", "program": "tti2d_acousticFD", "argv": [], "env": {},
     "dims": {"nx": 600, "nz": 300},
     "inputs": dict(zip(_TTI, ["thrust_vel_711_300.dat", "thrust_epsilon_711_300.dat",
                               "thrust_delta_711_300.dat", "thrust_theta_711_300.dat"])),
     "adcig": {}},
    {"id": "tti2d_elasticFD", "program": "tti2d_elasticFD", "argv": [], "env": {"RTM_NS": "2"},
     "dims": {"nx": 711, "nz": 300},
     "inputs": dict(zip(_TTI, ["thrust_vel_711_300.dat", "thrust_epsilon_711_300.dat",
                               "thrust_delta_711_300.dat", "thrust_theta_711_300.dat"])),
     "adcig": {}},
    {"id": "tti2d_acousticRTM", "program": "tti2d_acousticRTM", "argv": [], "env": {"RTM_NS": "2"},
     "dims": {"nx": 1700, "nz": 601},
     "inputs": dict(zip(_TTI, ["BP_vel.dat", "BP_epsilon.dat", "BP_delta.dat", "BP_theta.dat"])),
     "adcig": {"BP_adcigs.dat": [65, 601]}},
    {"id": "vti2d_FD", "program": "vti2d_FD_RTM", "argv": ["kind=1"], "env": {},
     "dims": {"nx": 201, "nz": 201},
     "inputs": {"vel": "waxian_vel_201201201.dat", "epsilon": "waxian_eps_201201201.dat",
                "delta": "waxian_del_201201201.dat"},
     "adcig": {}},
    {"id": "vti2d_RTM", "program": "vti2d_FD_RTM", "argv": ["kind=2"], "env": {},
     "dims": {"nx": 201, "nz": 201},
     "inputs": {"vel": "waxian_vel_201201201.dat", "epsilon": "waxian_eps_201201201.dat",
                "delta": "waxian_del_201201201.dat"},
     "adcig": {"adcigs.dat": [70, 201], "smiled_adcigs.dat": [70, 201]}},
    {"id": "vti3Dfd", "program": "vti3Dfd", "argv": [], "env": {},
     "dims": {"nx": 301, "ny": 301, "nz": 201},
     "inputs": {"vel": "waxian_vel_301301201.dat", "epsilon": "waxian_eps_301301201.dat",
                "delta": "waxian_del_301301201.dat"},
     "adcig": {}},
    {"id": "vti3Drtm", "program": "vti3Drtm", "argv": [], "env": {"RTM_NS": "1", "RTM_NSX": "1"},
     "dims": {"nx": 201, "ny": 201, "nz": 201},
     "inputs": {"vel": "waxian_vel_201201201.dat", "epsilon": "waxian_eps_201201201.dat",
                "delta": "waxian_del_201201201.dat"},
     "adcig": {"waxian_adcigs.dat": [65, 201]}},
]
CASE_BY_ID = {c["id"]: c for c in CASES}

# The synthetic model (D04): three layers over an anticline and a dipping interface.
LAYERS = {"vel": (2000.0, 2600.0, 3200.0), "epsilon": (0.10, 0.20, 0.15),
          "delta": (0.05, 0.10, 0.08), "theta": (0.0, 20.0, 35.0)}


def _interfaces(fx: float, fy: float, nz: int) -> tuple[int, int]:
    z1 = 0.30 * nz + 0.06 * nz * math.sin(2 * math.pi * fx) * math.cos(math.pi * (fy - 0.5))
    z2 = 0.62 * nz + 0.10 * nz * (fx - 0.5)
    return int(round(z1)), int(round(z2))


def write_models(case: dict, run_dir: Path) -> None:
    """Write the case's input files: float32, z fastest, then x, then y (the upstream readers)."""
    d = case["dims"]
    nx, nz, ny = d["nx"], d["nz"], d.get("ny", 1)
    columns = {}
    for iy in range(ny):
        fy = iy / max(ny - 1, 1)
        for ix in range(nx):
            columns[(ix, iy)] = _interfaces(ix / max(nx - 1, 1), fy, nz)
    for prop, name in case["inputs"].items():
        v1, v2, v3 = LAYERS[prop]
        out = array.array("f")
        for iy in range(ny):
            for ix in range(nx):
                k1, k2 = columns[(ix, iy)]
                out.extend([v1] * k1)
                out.extend([v2] * (k2 - k1))
                out.extend([v3] * (nz - k2))
        if sys.byteorder != "little":
            out.byteswap()
        (run_dir / name).write_bytes(out.tobytes())


def run_program(case: dict, binary: Path, run_dir: Path, *, prefix: list[str] | None = None,
                extra_env: dict | None = None, timeout: int = 7200) -> dict:
    """Run one case in run_dir (fresh): models, the binary, the log. Returns a result dict:
    {"exit": int, "started": bool, "error_lines": [...], "outputs": [names], "log": path}."""
    if run_dir.exists():
        shutil.rmtree(run_dir)
    run_dir.mkdir(parents=True)
    write_models(case, run_dir)
    env = dict(os.environ)
    env.update(case["env"])
    env.update(extra_env or {})
    log = run_dir / "program.log"
    argv = list(prefix or []) + [str(binary)] + case["argv"]
    with open(log, "wb") as fh:
        try:
            p = subprocess.run(argv, cwd=run_dir, env=env, stdout=fh, stderr=subprocess.STDOUT,
                               stdin=subprocess.DEVNULL, timeout=timeout)
            rc = p.returncode
        except subprocess.TimeoutExpired:
            rc = -999
    text = log.read_text(errors="replace")
    errors = [ln.strip() for ln in text.splitlines() if ERROR_RE.search(ln)]
    if rc == -999:
        errors.insert(0, f"timeout after {timeout} s")
    elif rc != 0:
        errors.insert(0, f"exit code {rc}")
    inputs = set(case["inputs"].values())
    outputs = sorted(p.name for p in run_dir.iterdir()
                     if p.is_file() and p.suffix == ".dat" and p.name not in inputs)
    return {"exit": rc, "error_lines": errors, "outputs": outputs, "log": str(log)}


def rtmstat_bin() -> Path:
    """Compile adapters/tools/rtmstat.cpp once per content hash, under work/tools/."""
    src = TOOLS / "rtmstat.cpp"
    h = hashlib.sha256(src.read_bytes()).hexdigest()[:16]
    out = WORK / "tools" / f"rtmstat-{h}"
    if not out.exists():
        out.parent.mkdir(parents=True, exist_ok=True)
        tmp = out.with_suffix(".tmp")
        subprocess.run(["g++", "-O2", "-std=c++17", "-o", str(tmp), str(src)], check=True)
        tmp.rename(out)
    return out


def rtmstat(*args: str) -> dict:
    p = subprocess.run([str(rtmstat_bin()), *args], capture_output=True, text=True)
    if p.returncode != 0:
        raise RuntimeError(f"rtmstat {' '.join(args)}: {p.stderr.strip()}")
    return json.loads(p.stdout)


def adcig_args(case: dict, name: str) -> list[str]:
    a = case["adcig"].get(name)
    return ["--adcig", str(a[0]), str(a[1])] if a else []


def metric_name(case_id: str, file: str, stat: str) -> str:
    return f"{case_id}/{file}:{stat}"
