# Handoff: rtm (2D3D-TI-FD-RTM-cuda) on AMD gfx1100

**Status: a working claim from a development card. Not "done".** The scope defines "done" as
verdict 0 reproduced on an AMD Instinct card, and no Instinct card was available. The
clean-state replay on this host did **not** reproduce the verdict: the bench gate went void
both times (see "Not verified").

## What the AI decided for you

- `scope:library.workload`: library.workload = "All six upstream programs (tti2d_acousticFD, tti2d_elasticFD, tti2d_acousticRTM, vti2d_FD_RTM, vti3Dfd, vti3Drtm) built with hipcc for the target and run on reduced-size synthetic layered models; judged outputs are shot gathers, snapshots, migration images, illumination and ADCIGs" (delegated: level full, set by kkolchin4 at 2026-12-19T10:53:00+00:00 (confirmed; was repo: *.cu, Makefile at 8ff789c)). To revert: core.scope set . library.workload VALUE --source 'person: ...' (after the freeze, a re-freeze the person approves)
- `scope:library.out_of_scope`: library.out_of_scope = ["the CUDA build path (kept as upstream, not maintained)", "full-size production models (e.g. 625-shot 3D RTM) as a correctness gate", "multi-GPU", "the plotting/PNG assets"] (delegated: level full, set by kkolchin4 at 2026-12-19T10:53:00+00:00 (confirmed; was repo: *.cu, Makefile at 8ff789c)). To revert: core.scope set . library.out_of_scope VALUE --source 'person: ...' (after the freeze, a re-freeze the person approves)
- `scope:delivery.per_target`: delivery.per_target = false (delegated: level full, set by kkolchin4 at 2026-12-19T10:53:00+00:00 (confirmed; was default: one delivery for all targets)). To revert: core.scope set . delivery.per_target VALUE --source 'person: ...' (after the freeze, a re-freeze the person approves)
- `scope:delivery.form`: delivery.form = "patch_series" (delegated: level full, set by kkolchin4 at 2026-12-19T10:53:00+00:00 (confirmed; was default: a patch series over the pinned upstream revision)). To revert: core.scope set . delivery.form VALUE --source 'person: ...' (after the freeze, a re-freeze the person approves)
- `scope:delivery.third_party_compat_layers`: delivery.third_party_compat_layers = false (delegated: level full, set by kkolchin4 at 2026-12-19T10:53:00+00:00 (confirmed; was default: standard-route rule)). To revert: core.scope set . delivery.third_party_compat_layers VALUE --source 'person: ...' (after the freeze, a re-freeze the person approves)
- `scope:correctness.reference_source`: correctness.reference_source = "cpu" (delegated: level full, set by kkolchin4 at 2026-12-19T10:53:00+00:00 (confirmed; was repo: *.cu, Makefile at 8ff789c)). To revert: core.scope set . correctness.reference_source VALUE --source 'person: ...' (after the freeze, a re-freeze the person approves)
- `scope:correctness.nvidia_available`: correctness.nvidia_available = false (delegated: level full, set by kkolchin4 at 2026-12-19T10:53:00+00:00 (confirmed; was probe: lspci (only AMD Navi 31 and Raphael iGPU present))). To revert: core.scope set . correctness.nvidia_available VALUE --source 'person: ...' (after the freeze, a re-freeze the person approves)
- `scope:optimization.metric`: optimization.metric = "none" (delegated: level full, set by kkolchin4 at 2026-12-19T10:53:00+00:00 (confirmed; was default: no optimisation, so no metric)). To revert: core.scope set . optimization.metric VALUE --source 'person: ...' (after the freeze, a re-freeze the person approves)
- `scope:data.sets`: data.sets = ["synthetic layered VTI/TTI models (vel, epsilon, delta, theta), generated deterministically by an adapter script with a fixed seed; upstream ships no model files"] (delegated: level full, set by kkolchin4 at 2026-12-19T10:53:00+00:00 (confirmed; was repo: *.cu, Makefile at 8ff789c)). To revert: core.scope set . data.sets VALUE --source 'person: ...' (after the freeze, a re-freeze the person approves)
- `scope:machine.containers`: machine.containers = true (delegated: level full, set by kkolchin4 at 2026-12-19T10:53:00+00:00 (confirmed; was probe: docker --version (29.1.3; user in group docker); podman absent)). To revert: core.scope set . machine.containers VALUE --source 'person: ...' (after the freeze, a re-freeze the person approves)
- `scope:machine.network`: machine.network = true (delegated: level full, set by kkolchin4 at 2026-12-19T10:53:00+00:00 (confirmed; was probe: git ls-remote/clone of github.com succeeded)). To revert: core.scope set . machine.network VALUE --source 'person: ...' (after the freeze, a re-freeze the person approves)
- `ann-06835d78ac07`: announced GPU use of GPU-3b0e1119eaef27ea (gfx1100) at 2026-12-19T11:18:40+00:00; no answer, so it ran after 30 minutes if the level was full, alongside any other work. To revert: core.loop.gpu_announce answer --id ann-06835d78ac07 --choice deny --decided-by NAME (stops the passes not yet run)
- `D01`: D01: Which computation is the workload?: chose a (all six programs on reduced synthetic models) from a/b/c; say revert D01. To revert: core.choices revert D01
- `D02`: D02: Which reference judges correctness?: chose a (cpu: an independent single-threaded C implementation of each scheme in adapters/) from a/b/c; say revert D02. To revert: core.choices revert D02
- `D03`: D03: What tolerances judge a GPU output against the CPU reference?: chose a (rel L2 <= 1e-4, max abs <= 1e-3 x max|ref|, no NaN/Inf) from a/b/c; say revert D03. To revert: core.choices revert D03
- `D04`: D04: Which test data?: chose a (deterministic synthetic layered models generated by an adapter script) from a/b; say revert D04. To revert: core.choices revert D04
- `D05`: D05: Which AMD card is the target?: chose a (gfx1100 (Navi 31 RX 7900 series, on this host; core profile exists)) from a/b; say revert D05. To revert: core.choices revert D05
- `D06`: D06: How is the CPU reference computed?: chose a (the pinned upstream .cu source itself, run on the CPU through a CUDA-on-CPU shim (kernels executed as loops over blocks/threads, OpenMP over blocks), built with g++) from a/b; say revert D06. To revert: core.choices revert D06
- `D07`: D07: How are the production workloads reduced so a CPU reference is feasible?: chose a (shot count overridden via env RTM_NS (and RTM_NSX) with upstream defaults; elasticFD and 2D TTI RTM ns=2, 3D RTM ns=1/nsx=1; grids, steps and all other parameters as upstream) from a/b/c; say revert D07. To revert: core.choices revert D07
- `D08`: D08: How are output arrays turned into the scalar metrics the core judges?: chose a (per output file: element count (abs 0), non-finite count (abs 0), full-array L2 norm (rel 1e-4), rel L2 error vs a frozen prime-strided sample of <=131072 values (abs 1e-4), max abs error / max|ref| on the sample (abs 1e-3); ADCIG files judged on their angle stack) from a/b/c; say revert D08. To revert: core.choices revert D08
- `D09`: D09: What does the test_runner run, given upstream has no test suite?: chose a (each of the seven program cases (6 programs, vti2d in kind=1 and kind=2) as one test: passes if it exits 0, prints no GPU error, writes every expected output with the expected size and no NaN/Inf) from a/b; say revert D09. To revert: core.choices revert D09
- `D10`: D10: How does the port build on AMD?: chose a (build adapter compiles each .cu with hipcc -x hip --offload-arch=<profile arch> -O3; port series adds a Makefile.hip for customers) from a/b; say revert D10. To revert: core.choices revert D10
- `D11`: D11: How does the CPU reference treat upstream's out-of-bounds accesses found by AddressSanitizer?: chose a (pad every device and host allocation with 1 MiB of zeroed slack, so the tail accesses (cal_illumination, cal_migration: same buffer past nx*nz; adcigs_smiled: host scratch) land in padding and judged outputs stay defined) from a/b; say revert D11. To revert: core.choices revert D11

Blockers that remain:
- **The Instinct reproduction (remote pass).** It is required by `done.definition`. There's
  no Instinct card here, and `verification.rental_budget` is 0.
- **The clean-state replay** (`core.reproduce replay`) did not reproduce the verdict. It ran
  twice on 12-22 at f1b6364, with the card idle and no foreign process:
  - **Clones:** `/home/amd/enablement/rtm-replay` and `/home/amd/enablement/rtm-replay2`.
  - **Series:** sha256:f58dc920123f0c5f, passes 1 and 2.
  - **Logs:** `work/logs/replay.log` and `work/logs/replay2.log` (local; `work/` is not tracked).

  Both times every cell matched except `bench/gfx1100`. Its repeat 1 was void because "the card
  was busy before the run (baseline utilisation 59 %): a client the pid list does not show".
  Repeats 2-5 passed. One void repeat makes the gate void (class env), so the verdict went to
  fail.
  - **Timing:** the bench time itself reproduced, at 48.56 s and 48.54 s against 48.56 s
    recorded.
  - **Cause:** the bench runs right after the core's own `delivery_isolated` gate. The card is
    still busy from that gate when the bench samples its baseline. It is the same void the
    project hit 4 times in the controller, where a later rerun passed.
  - **Who fixes it:** this is a core fault (the baseline sample needs a settle wait after the
    previous gate). The project can't fix it without editing `.core`.

The person's own decisions, and every agent decision with its reason, are in
`notes/decision-log.md` (D01-D90; L1, L2 and L3 parts).

---

## Verdict

**pass** (`core.verdict` exit 5). Produced on the declared target gfx1100: Radeon RX 7900 XTX,
GPU-3b0e1119eaef27ea at 0000:03:00.0, a **development target**. That makes it a working
claim, not the result that counts.

## Matrix: every gate × every target

| Gate | gfx1100 | common |
|---|---|---|
| preflight | green | |
| reference_freeze | | green |
| weakening | | green |
| selftest | | green |
| build | green | |
| tests (7 program cases) | green | |
| reference (CPU reference, frozen) | green | |
| provenance (kernels ran on the card) | green | |
| delivery_structure | | green |
| delivery_isolated (no core, fresh env) | green | |
| bench | green | |

- **Targets:** gfx1100 is the only target, and every cell is green.
- **Not verified:** none. `not_verified` is empty.
- **Unverified target:** an AMD Instinct card. It's named in the scope's "done" and was never
  run (see Blockers).
- **Build cells with no device fact:** `build/gfx1100` and `provenance/gfx1100` record no
  device, as the core reports them.

## Anchor of the frozen reference

- **Freeze commit (`refs_commit`):** `9ec31d862ccbcd2e920dbed2607fabc694f88756` (freeze 8)
- **`SHA256SUMS` hash:** `3acb11c92b828a486aaf3abe21a0d6b24c077ab3bc889eced178652660f7aa3e`
- **Tolerances:**
  - Every output: relative L2 ≤ 1e-4 and max abs ≤ 1e-3 × max\|ref\|, no NaN/Inf.
  - The RTM images (the 2D migration images and every angle gather): 3e-2 (D24).

## Patch series (`patches/rtm/`, over upstream `8ff789c`)

| Patch | What it does | Level |
|---|---|---|
| `0001-port-to-hip.patch` | hipify of all six `.cu` files, plus a space before `ANSI_RESET` that clang requires | L1 |
| `0002-shot-count-env-overrides.patch` | `RTM_NS` / `RTM_NSX` env overrides of the shot count (defaults unchanged) | L1 |
| `0003-fix-out-of-bounds-writes.patch` | illumination/migration guards to nx·nz and the smile-ADCIG scratch size: upstream out-of-bounds writes found by ASan | L1 |
| `0004-register-queue-along-y-in-the-3d-update.patch` | 3D `update_vel`/`update_stress`: the y stencil in a register queue, +3.39% | L3 |
| `0005-shared-memory-tile-for-the-x-stencil-of.patch` | 3D `update_vel`/`update_stress`: the x stencil from a shared-memory tile, +2.43% | L3 |

The same series as git commits, with a clean tree: `/home/amd/enablement/rtm-hip`. Its tree
hash, `4d0e4bf`, equals the series applied to the pin.

## Milestones and timing (whole reference run of all 7 cases, 7900 XTX)

| Level | Tag | Bench median | Against the previous level | Forecast (point / bound) |
|---|---|---|---|---|
| L1, correct port | `level/L1` | 51.21 s | — | — |
| L2, settings only | `level/L2` | — | ×1.001 (no change kept; 5 tries) | ×1.96 / ×2.92 |
| L3, code changes | `level/L3` | 48.56 s | ×1.053 (2 of 6 tries kept) | ×1.26 / ×1.51 |

- **Where the time goes (L3 profile):** 48.1 s in all. GPU kernels are 29.8 s. Another 17.6 s
  is CPU-side, and most of it is the reference adapter comparing the outputs, which is part of
  the bench's clock.
- **What didn't help:** block shapes, `-ffast-math`, a z tile, merging the imaging kernels,
  removing the interior PML split fields, and splitting the y loop. All are recorded in
  `evidence/tries/`.
- **Timings from a development card are never the result that counts.**

## Not verified (said as such)

- **The remote pass on an AMD Instinct card.** It's owed and required by the scope.
- **The clean-state replay.** It ran twice in fresh clones and did not reproduce, for the
  reason under Blockers. All correctness cells (build, tests, reference, provenance,
  delivery_isolated) reproduced green. The bench cell went void, the only difference. So the
  verdict has not been shown to reproduce from a clean state.
- **The weakening detector:**
  - The selftest proves it goes red on one weakening (a fake `check:` target in the Makefile).
  - It fences the template test-surface globs (`project.yaml` `test_surface`).
  - A change outside those globs isn't fenced.
- **The CPU reference is the pinned upstream code run through a CUDA-on-CPU shim** (D06), so
  an upstream bug is reproduced, not judged. The three upstream out-of-bounds writes are fixed
  in the port (0003). The reference pads its allocations instead (D11).
- **The workloads are reduced through the shot count only** (D07: 1-5 shots). Full-size
  production runs (340-625 shots) were not run.
- **The D10 note "port series adds a Makefile.hip for customers" was not done.** The series has
  no `Makefile.hip`, and the upstream Makefile still calls `nvcc`. Build each program with
  `hipcc -x hip --offload-arch=gfx1100 -O3 -o NAME FILE.cu`.

## Open points

- `core.follow_core check` can't reach github.dxc.com without credentials. The work stayed on
  the pinned core (`7b88582`).
- **The core counted 31 recorded actions from the person**, against a budget of about 16 for
  level full on a shared host. Most were re-freezes and GPU series.
- **The bench's baseline sample can catch our own previous gate.** The first bench repeat was
  voided four times with "card busy before the run" (59-62 %) right after delivery_isolated,
  with no foreign process on the card. That's a core issue, to report. A plain rerun passed
  every time.
- **The card is shared**, with the user `maxim`'s copy of this project and with scripts under
  `/tmp` (`rtm_*_10plus100*`) run under the `amd` account. Any of them stops a GPU series.
- **The monitor is on the 7900 XTX** (DP-3). Desktop activity can void timing runs.
- **Diagnostic output moved out of `work/`** (moved, not deleted) to
  `/home/amd/enablement/rtm-diag/`: the ASan sweep and the finished tries' scratch, 7.0 GB.

## Where things are

| What | Where |
|---|---|
| Project (pushed to `konkolchin/RTM-claude-pipeline`, `main` and the tags) | `/home/amd/enablement/rtm-amd-enablement` |
| Ported source, committed | `/home/amd/enablement/rtm-hip` |
| Tested binaries (latest gate run) | `work/runs/gfx1100/build/prefix/bin/` |
| Delivery package (passed `delivery_isolated`) | `work/delivery/gfx1100/rtm` |
| Decision log | `notes/decision-log.md` |
| Verdict | `evidence/verdict/verdict.json` |
| Milestones | `evidence/milestones/L1.json`, `L2.json`, `L3.json` |
