#!/usr/bin/env python3.10
"""Rewrite one upstream .cu file so g++ runs it on the CPU through cuda_cpu.h (decision D06).

    cu2cpu.py SRC.cu OUT.cpp [--override VAR=ENV ...]

Changes, and nothing else:
  * the cuda_runtime.h include is replaced by cuda_cpu.h;
  * every launch  NAME<<<grid, block[, shmem[, stream]]>>>(args)  becomes
    cpu_launch<NAME>(dim3(grid), dim3(block), args);
  * --override VAR=ENV inserts, right after the first line that assigns VAR an integer literal,
    `{ const char *e_ = getenv("ENV"); if (e_) VAR = atoi(e_); }` -- the shot-count override of
    decision D07, with the upstream value as its default.
A source that uses __shared__, __syncthreads or an atomic is refused (exit 2): serial execution
of its threads would not be exact.
"""
import argparse
import re
import sys

FORBIDDEN = re.compile(r"__shared__|__syncthreads|\batomic[A-Z]\w*\s*\(")
INCLUDE = re.compile(r'^\s*#\s*include\s*[<"]cuda_runtime\.h[>"].*$', re.M)
LAUNCH = re.compile(r"\b([A-Za-z_]\w*)\s*<<<")


def split_top(text):
    parts, depth, cur = [], 0, []
    for ch in text:
        if ch in "([{":
            depth += 1
        elif ch in ")]}":
            depth -= 1
        if ch == "," and depth == 0:
            parts.append("".join(cur).strip())
            cur = []
        else:
            cur.append(ch)
    parts.append("".join(cur).strip())
    return parts


def rewrite_launches(src):
    out, pos, count = [], 0, 0
    while True:
        m = LAUNCH.search(src, pos)
        if not m:
            out.append(src[pos:])
            return "".join(out), count
        end = src.find(">>>", m.end())
        if end < 0:
            raise SystemExit(f"cu2cpu: unterminated launch at offset {m.start()}")
        cfg = split_top(src[m.end():end])
        if len(cfg) < 2:
            raise SystemExit(f"cu2cpu: launch of {m.group(1)} has {len(cfg)} config values")
        k = end + 3
        while src[k].isspace():
            k += 1
        if src[k] != "(":
            raise SystemExit(f"cu2cpu: launch of {m.group(1)} not followed by '('")
        j = k + 1
        while src[j].isspace():
            j += 1
        sep = "" if src[j] == ")" else ", "
        out.append(src[pos:m.start()])
        out.append(f"cpu_launch<{m.group(1)}>(dim3({cfg[0]}), dim3({cfg[1]}){sep}")
        pos = k + 1
        count += 1


def apply_overrides(src, overrides):
    lines = src.split("\n")
    for var, env in overrides:
        pat = re.compile(rf"(^|[;\s{{]){re.escape(var)}\s*=\s*\d+\s*;")
        for i, line in enumerate(lines):
            code = line.split("//")[0]
            if pat.search(code):
                lines.insert(i + 1, f'    {{ const char *e_ = getenv("{env}"); if (e_) {var} = atoi(e_); }}')
                break
        else:
            raise SystemExit(f"cu2cpu: no integer assignment of {var} found for --override")
    return "\n".join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("out")
    ap.add_argument("--override", action="append", default=[])
    a = ap.parse_args(argv)
    src = open(a.src, encoding="utf-8", errors="surrogateescape").read()
    if FORBIDDEN.search(src):
        print(f"cu2cpu: {a.src} uses shared memory, barriers or atomics; refused", file=sys.stderr)
        return 2
    src, n_inc = INCLUDE.subn('#include "cuda_cpu.h"', src)
    if n_inc == 0:
        src = '#include "cuda_cpu.h"\n' + src
    src, n = rewrite_launches(src)
    src = apply_overrides(src, [tuple(o.split("=", 1)) for o in a.override])
    open(a.out, "w", encoding="utf-8", errors="surrogateescape").write(src)
    print(f"cu2cpu: {a.src}: {n} launches rewritten, {len(a.override)} overrides")
    return 0


if __name__ == "__main__":
    sys.exit(main())
