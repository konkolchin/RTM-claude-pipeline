# Rewrite: level L3, any change the frozen judge passes

Level L2 is the port tuned without changing its logic, closed as a
milestone. Level L3 changes the code itself: whatever the frozen
reference judge still passes within its tolerances. The judge, the
reference and the tolerances are the same as at L1 and L2, so a wider
change gets no wider accuracy. You propose one change at a time; the core
builds it, judges it, times it against the series without it and decides
whether it is kept. The decision is never yours.

**Entry condition:** `python3.10 -I CORE/bin/aec core.phase PROJECT` prints
`phase: rewrite`: levels L1 and L2 are closed (`evidence/milestones/`), L3 is
not, the scope's `optimization.level` is L3, and no reference cell is red.

**Closing command:** `python3.10 -I CORE/bin/aec core.milestone close --root PROJECT --level L3 --target TARGET`
exits `0`: level L3 is closed, its record `evidence/milestones/L3.json` and
the tag `level/L3` are committed. Exit codes are under "Close the level".

## What L3 may change

Any change to the code that the frozen reference judge passes within its
tolerances:

- everything L2 may change ([`tune.md`](tune.md));
- kernel bodies: tiling, LDS use, register windows, unrolling, vector
  loads, wave-size fixes;
- fusing kernels across launches, and splitting a kernel;
- the data layout, also of arrays shared between kernels or with the host;
- host-side pipeline work: asynchronous I/O, pinned buffers, copies
  overlapped with compute;
- a library call swapped in the source;
- a restructured algorithm.

What the judge does not pass is not kept, however fast it is. The
reference, the judging adapters, the tolerances and the inputs the bench
runs are not the code: they are frozen, and L3 does not touch them.

## The loop

Work in this order. Each step has its command; the next one needs the
previous one committed.

**A command this core does not have.** When `core.phase` names
`core.milestone try` or `close` as "not yet in this core", doing that step
by hand means: [blocker] stop the level and tell the human that the
project's pinned core cannot try or close a level, and that a re-pin
brings it ([`upgrade.md`](upgrade.md)). Never time a change yourself or
write a level record in its place: a try the core did not run is not a
try.

### 1. Read where the time goes

The close of L2 recorded a profile of the tuned series; its path is
`profile.path` in `evidence/milestones/L2.json`. If L2 was closed as not
attempted, that field is null: take the latest profile in
`evidence/profiles/` and use it below and in `core.forecast make`. Read
it:

    python3.10 -I CORE/bin/aec core.profile show PROJECT/evidence/profiles/L2-N.json

It prints the wall time and its breakdown: own kernels, library calls,
host and device copies, initialisation and runtime compilation, and CPU
work. Then one line per kernel at or above 5% of the wall time, own or
library, with its share and its dispatch count. Bytes and occupancy are
in the profile's JSON; a count the profiler did not give is null there,
with its reason under `missing`: it is no signal, never a zero.

Everything in that breakdown is open to L3, copies and CPU work too.
Start where the time is.

Profile again only after kept changes have moved the time, and only once
the gates have run over them. A kept change moves the recipe, so the
build and reference cells are no longer current and `run` refuses until
the port loop's gate run ([`port-loop.md`](port-loop.md)) has made them
green again:

    python3.10 -I CORE/bin/aec core.profile run --root PROJECT --level L3 --target TARGET

It writes the next `evidence/profiles/L3-<n>.json`; commit it. Exit `2`
ran nothing and says why (a build or reference cell not green and current,
no single card, the card's level entry refusing, or absent: a core without
`gpu_series.level_entry`, plan P4, profiles nothing: report it); exit `1`:
the run failed; report it.

### 2. Forecast, before the first try

The forecast is pre-registered: it says what L3 can win before you spend
anything on it, and it is never edited afterwards.

1. **Write the formulas.** For each own kernel the profile lists as hot,
   the compulsory bytes of ONE dispatch: each array the kernel must read
   and write, once. A JSON file, one entry per kernel name as the profile
   prints it:

       {"KERNEL": {"formula": "(2 * nx * ny * nz) * 4", "params": {"nx": 201, "ny": 201, "nz": 201}}}

   Only numbers, the parameter names, `+ - * / **` and parentheses. Beside
   it, in `notes/forecasts/L3.md`, write for each kernel the source lines
   the formula counts (`file:line` of each load and store) and why each
   array counts once. A formula with no line behind it is a guess. A
   formula that counts too much hides the headroom, and the forecast then
   sees none.
2. **Say what the CUDA original already does** (`--cuda-original`): does
   it tile, keep a register window, stage through shared memory? If it
   does, less is left. Answer from the code, with the line.
3. **Write the launch signals** you see (`--launch-signal`), as at L2.
4. **Make and register it**, from `PROJECT`:

       python3.10 -I CORE/bin/aec core.forecast make --level L3 --profile evidence/profiles/L2-N.json --formulas notes/forecasts/L3.formulas.json --threshold-from-scope --launch-signal "TEXT" --cuda-original "TEXT" > work/forecast-L3.json
       python3.10 -I CORE/bin/aec core.forecast register --level L3 --file work/forecast-L3.json

   For each hot kernel the forecast sets the bytes the profiler measured
   against your compulsory bytes: a kernel that moves three times what it
   must can at best fall to a third of its time. The upper bound is that
   saving over the wall time, capped by the Amdahl bound over the own
   kernels. It counts only the own kernels, so it understates what a
   change to copies, the host pipeline or the algorithm can win. If no
   hot kernel has measured bytes, the rule says no-go ("no traffic
   signal") whatever the Amdahl bound allows; only the person's
   `approve` decides otherwise.
5. **Commit** `evidence/forecasts/L3.json` and `notes/forecasts/` before
   the first try: `try` refuses (exit `2`) until the forecast is committed
   in HEAD, and the close refuses a try made before the forecast's last
   change.

Exit `1` of `make`: a formula or the threshold cannot be read; fix the
input. Exit `2` of `register`: a forecast is already registered (never
make a second one), a try already exists, or the decision is the
person's: at the delegation level `control` with `optimization.attempt:
by_forecast`, `register` prints the person's `core.forecast approve`
command. [gate] Put it to them as printed and wait; never run it yourself.
Once they have run it, run the same `register` command again: it records
their decision (`decided_by: person`).

**Whether the level is tried.** With `optimization.attempt: always`, it
is, whatever the forecast says: the forecast is recorded for
calibration, and the close records the measured gain beside it. With
`by_forecast`, a no-go forecast is not tried: close the level as not
attempted (`close --not-attempted`).

### 3. The idea portfolio, before the first try

Before any try, write your own ideas for the level, trial each one
roughly, and spend the full tries on the best two or three. The ideas
are yours, read from the profile the forecast is based on: never from
another optimiser's runs. `register` refuses a file that names them
(a series number of those runs, or the optimiser's names).

1. **Write** `work/ideas-L3.json`, `{"ideas": [...]}`: at least five
   ideas (the scope's `optimization.portfolio.min_ideas`, never under
   three), at most ten, over at least three of the kinds `host_io`,
   `memory_access`, `registers`, `cache`, `launch_config`,
   `algorithmic`. Each idea: `id` (lower case, digits, `-`), `title`,
   `kind`, `target` (`host` or a kernel the profile names), `ceiling`
   (your own forecast of its whole-program speed-up: at least 1, at most
   the forecast's `upper_bound`) and `why`: `field`, the profile value it
   reads (`wall_s`, `breakdown.copies`, `kernels[NAME].time_s`,
   `counters.NAME` ...), and `note`, what that value tells you.
2. **Register** it, then commit `evidence/portfolios/L3.json`:

       python3.10 -I CORE/bin/aec core.portfolio register --root PROJECT --level L3 --file work/ideas-L3.json

   It is written once and never edited; a trial refuses a portfolio not
   committed as written.
3. **Trial** each idea once, with its candidate written as for a try:

       python3.10 -I CORE/bin/aec core.portfolio trial --root PROJECT --level L3 --idea ID --target TARGET --patch work/candidates/ID.patch

   A trial is a try made rough: the same trees, build gate and frozen
   judge, then the whole program timed A against B, three runs a side
   (`trial_repeats`), on the level's target, never a smaller case. It
   times the whole program only: a kernel twice as fast inside a program
   that got slower is dropped (`slower`). It survives when the gain
   exceeds the noise as a try's would; a survivor is a candidate, never a
   keep. Each trial has a box (`trial_minutes`, 20) for build and run
   together, and the trials together a budget (`total_hours`, a quarter
   of `optimization.budget.L3.hours`, never more); a trial past its box
   is dropped (`timeout`), a broken build (`build`), a wrong answer
   (`accuracy`). Exit `3`: the trial budget is spent; select. Commit each
   record (`evidence/portfolio-trials/L3/ID.json`); it is never deleted.
4. **Select**, once every idea has its trial or the budget is spent, and
   commit `evidence/portfolio-select/L3.json`:

       python3.10 -I CORE/bin/aec core.portfolio select --root PROJECT --level L3

   The survivors by whole-program speed-up (a tie: the higher ceiling),
   the first `select` (3) of them. No survivor: say so, and go on to
   your tries or your stop as the rules below say.

Then try each selected idea, best first, as step 4 says; once two or
more are kept, `core.portfolio stack --root PROJECT --level L3 --target
TARGET` measures them together against the product of their own gains.
It reports only: each patch was kept by its own try, and the close
decides.

### 4. Try one change at a time

Write the candidate patch under `work/` (never into `patches/`), against
the component's series as it stands. Then, from `PROJECT`:

    python3.10 -I CORE/bin/aec core.milestone try --root PROJECT --level L3 --target TARGET --patch work/candidates/N.patch --reason "ONE LINE"

A runtime candidate is tried with `--runtime FILE`, as at L2.
`--component NAME` is required with more than one component. The try
builds the candidate, runs the reference through the frozen judge, then
times the series with and without it, interleaved on the same card, at
least seven runs a side after a warm-up. It is kept only when the median
gain exceeds both 2% and twice the larger coefficient of variation of
the two sides. A wrong answer in any run drops the try, with the worst
deviations the judge measured.

- Exit `0`: the try ran and is recorded in `evidence/tries/L3/<n>.json`,
  kept or not; read `kept` and `why`. A kept patch is written to
  `patches/<component>/` with its reason, level and gain. The try commits
  nothing: commit the record and the kept patch together, then the next
  try.
- Exit `1`: blocked, nothing recorded and no attempt spent (a void
  timing, a harness failure, the card refused). Fix the cause or report
  it; run the same try again.
- Exit `2`: refused before any run (no registered forecast or one not
  committed, not the rewrite phase, an unreadable patch). Read the
  reason; change the candidate, not the rule. Three refusals no candidate
  changes: under `by_forecast` a no-go forecast refuses every try (close
  the level with `close --not-attempted`); an unanswered
  `optimization.attempt` is the person's scope answer [blocker]; a core
  without the card's level entry (`gpu_series.level_entry`, plan P4) runs
  a try only under the person's approval of that try. [gate] Put that
  question to them word for word, and pass `--gpu-approved` only on their
  yes, for that one try.
- Exit `3`: the level's budget is spent. Close the level.

**One change per try.** A rewrite of three kernels in one patch is one
result you cannot split: if the judge fails it, you do not know which
kernel broke; if it is kept, you do not know which one won. A change the
core dropped is not tried again unchanged.

**When the judge fails a try**, read which cell and which values: a
reordered reduction changes rounding, a fused kernel can drop a barrier
the original needed between its steps. Fix the change; never touch what
judges it.

### 5. When to stop

Stop trying, and close the level, at the first of:

- **The budget** (`optimization.budget.L3`: hours and attempts, the
  person's): `try` exits `3`.
- **Three dropped tries in a row with no new profile signal**: the last
  profile names nothing you have not tried. Profile again once (as in
  step 1, after the gate run if a change was kept); if it shows nothing
  new, stop.
- **The forecast's bound is reached**: the kept gains together reach the
  registered upper bound, and the profile shows no time outside the own
  kernels left to win.

A level that won nothing is closed all the same: a measured 0% is a
legal milestone, and it calibrates the forecast.

### 6. Close the level

    python3.10 -I CORE/bin/aec core.milestone close --root PROJECT --level L3 --target TARGET

With `patches/`, `evidence/forecasts/` and `project.yaml` committed, the
close runs the whole ladder over the kept series, every required cell,
not only the reference. A kept patch that breaks it is taken out
(bisected, newest first) and that removal is committed. It then profiles
and times the level against L2, writes `evidence/milestones/L3.json` and
tags `level/L3`, and commits both.

- Exit `0`: closed. The close does not push. It prints the push of the
  commit and the tag: run it only at the delegation level `full`, to the
  project's own remote. Otherwise it prints ONE question for the person
  that lists the kept changes. [gate] Put it to them as printed.
- Exit `1`: red or blocked, named. Report it; fix the cause and close
  again.
- Exit `2`: refused (an uncommitted change, a forecast edited after its
  tries, a change in `patches/` no kept try ran, another target than
  the previous level's). Read the reason; never edit a record to pass it.
- Exit `3`: the ladder stopped on a gate budget (`budgets.yaml`) or ran
  past its 12-hour cap. Report it as the port loop's exit `3`; never
  raise a budget.

Then run `core.phase` again: it sends you to deliver
([`deliver.md`](deliver.md)). The milestones so far, each level with its
gain against the previous one and its forecast beside it:

    python3.10 -I CORE/bin/aec core.milestone show --root PROJECT

## The GPU

As at L2 ([`tune.md`](tune.md), "The GPU"): on the person's own card no
approval per run; on a shared or rented card the level's entry asks for a
GPU series. [gate] Put the question to the person word for word, and
never pass `--gpu-approved` on your own. A core without the card's level
entry (`gpu_series.level_entry`, plan P4) profiles nothing and runs a
try only under the person's approval of that one try (step 4, exit `2`).

## Where L3 wins come from on an AMD card

The profile says where the time is; the forecast says how much is left.
These say what usually takes it on an AMD card. They come from AMD's
public guidance, cited per line, and are hints, not rules: the try
decides. Name the family (RDNA3, CDNA3) in your notes, never an LLVM
target id.

**First, the bottleneck.** Find what limits the kernel before choosing a
change: it is compute-bound, memory-bound, or bound by overhead such as
launches and small operations; the roofline model sorts the first two
[PERF-OPT, "Performance bottlenecks", "Roofline model"]. The forecast's
ratio of actual to compulsory bytes says how much a kernel re-reads; a
ratio near 1 leaves little to win from data reuse.

**Both families.**

- **Coalescing.** When consecutive threads of a wave touch consecutive
  addresses, the hardware combines them into one wide transaction;
  memory is loaded in aligned chunks, typically 128 bytes [GUIDE,
  "Coalesce memory accesses", "Ensure proper alignment"]. A stride across
  threads, or an array of structures read one field at a time, multiplies
  the bytes moved.
- **LDS tiling.** Load what neighbouring threads re-read into LDS once and
  reuse it; pad a tile by one element against bank conflicts [GUIDE, "Use
  shared memory for data reuse", "Avoid bank conflicts in shared memory"].
  The LDS has 32 banks on CDNA3 [CDNA3-ISA 2.2.1].
- **Wave-size assumptions.** `& 63`, `% 64`, `warpSize == 64` or a ballot
  mask taken as full are wrong on a 32-wide card: on RDNA cards HIP's
  `warpSize` is 32, and the 64-bit masks of the cross-lane functions leave
  their upper bits unused [HIP-EXT, `warpSize`, "Warp cross-lane
  functions"]. Write lane arithmetic with `warpSize`.
- **Registers.** Fewer live registers allow more waves; registers are
  allocated in blocks [WORKLOAD, "Auto-tunable kernel configurations"].
  The `amdgpu_waves_per_eu` attribute is the documented hint for bounding
  them [CLANG-ATTR]. A smaller register window or less unrolling can win
  where occupancy is the limit.
- **Double precision.** On RDNA3 workstation cards FP64 runs at about 1/32
  of the FP32 peak: 0.62 against 19.99 TFLOPS [W7600], 0.88 against 28.27
  [W7700]. On CDNA3, vector FP64 runs at half the FP32 rate and matrix FP64
  at the matrix FP32 rate [CDNA3-WP Table 1]. Single precision where the
  program used double changes what it computes: kept only if the frozen
  judge passes it, and the tolerances never move for it.
- **Host pipeline.** Pinned host memory, and copies on streams that overlap
  kernels, hide the transfer time the profile shows as copies [GUIDE,
  "Use page-locked memory for transfers", "Use streams for async
  execution"].
- **Divergence and synchronisation.** Branches that split a wave run one
  after the other; fewer of them, and fewer barriers [GUIDE, "Minimize
  divergence", "Use minimal synchronization"].

**RDNA3.**

- **WMMA.** 16x16x16 matrix operations on FP16, BF16, IU8 or IU4 inputs
  with FP32, FP16, BF16 or I32 accumulation, through
  `__builtin_amdgcn_wmma_*_w32` in wave32 [GPUOPEN-WMMA; RDNA3-ISA 7.9].
  There is no FP32 or FP64 input: a matrix kernel in FP32 does not map
  onto it unchanged.
- **Dual-issue VALU.** RDNA3 has a dual-issue VALU path (VOPD)
  [ROCPROF-SOL, "Dual-issue VALU (VOPD)"]: two independent VALU operations
  issue together, in wave32 only [RDNA3-ISA 7.6]. The compiler forms the
  pairs; independent arithmetic, as in an unrolled loop over separate
  outputs, gives it room.
- **LDS.** Up to 64 KiB per workgroup; 128 KiB per WGP, shared by the
  workgroups on its two compute units [RDNA3-ISA 1.2.2.1; ARCH-SPECS].
- **Infinity Cache.** A blocking that keeps the working set inside the
  Infinity Cache (96 MiB on the RX 7900 XTX [ARCH-SPECS]) reads it faster
  than from memory.

**CDNA3.**

- **MFMA.** Matrix operations within one wavefront of 64 lanes, through
  `__builtin_amdgcn_mfma_*` [OPT-MFMA], on F64, F32, XF32, F16, BF16, I8
  and FP8/BF8 inputs [CDNA3-ISA 7.1.2]. FP64 matrix work runs at the FP32
  matrix rate [CDNA3-WP Table 1].
- **LDS.** 64 KiB per compute unit [CDNA3-ISA 2.2.1].
- **Direct loads into LDS.** `__builtin_amdgcn_global_load_lds` loads from
  global memory straight into LDS, 1, 2 or 4 bytes per lane on CDNA3
  [OPT-DTL], without the round trip through registers.
- **XCD-aware mapping.** Each XCD has its own L2, coherent within the XCD
  [CDNA3-WP p.9], and workgroups go to the XCDs round-robin [MI300X-PART]:
  neighbouring workgroup ids land on different XCDs. Remapping the ids so
  that tiles sharing data land on the same XCD can raise L2 reuse.

Sources:

- [PERF-OPT] https://rocm.docs.amd.com/projects/HIP/en/latest/understand/performance_optimization.html
- [GUIDE] https://rocm-handbook.amd.com/projects/amd-rocm-optimization-guide/en/latest/conceptual/introduction/guidelines.html
- [HIP-EXT] https://rocm.docs.amd.com/projects/HIP/en/latest/how-to/hip_cpp_language_extensions.html
- [WORKLOAD] https://rocm.docs.amd.com/en/latest/how-to/rocm-for-ai/inference-optimization/workload.html
- [CLANG-ATTR] https://rocm.docs.amd.com/projects/llvm-project/en/latest/LLVM/clang/html/AttributeReference.html
- [W7600] https://www.amd.com/content/dam/amd/en/documents/products/graphics/workstation/radeon-pro-w7600-datasheet.pdf
- [W7700] https://www.amd.com/content/dam/amd/en/documents/products/graphics/workstation/radeon-pro-w7700-datasheet.pdf
- [GPUOPEN-WMMA] https://gpuopen.com/learn/wmma_on_rdna3/
- [ROCPROF-SOL] https://rocm.docs.amd.com/projects/rocprofiler-compute/en/develop/conceptual/rdna/system-speed-of-light.html
- [RDNA3-ISA] https://www.amd.com/content/dam/amd/en/documents/radeon-tech-docs/instruction-set-architectures/rdna3-shader-instruction-set-architecture-feb-2023_0.pdf
- [ARCH-SPECS] https://rocm.docs.amd.com/en/latest/reference/gpu-arch-specs.html
- [OPT-MFMA] https://rocm-handbook.amd.com/projects/amd-rocm-optimization-guide/en/latest/compiler-builtins/cdna/cdna3-dense-mfma-builtins.html
- [OPT-DTL] https://rocm-handbook.amd.com/projects/amd-rocm-optimization-guide/en/latest/compiler-builtins/cross-arch/direct-to-lds-builtins.html
- [CDNA3-ISA] https://www.amd.com/content/dam/amd/en/documents/instinct-tech-docs/instruction-set-architectures/amd-instinct-mi300-cdna3-instruction-set-architecture.pdf
- [CDNA3-WP] https://www.amd.com/content/dam/amd/en/documents/instinct-tech-docs/white-papers/amd-cdna-3-white-paper.pdf
- [MI300X-PART] https://instinct.docs.amd.com/projects/amdgpu-docs/en/latest/gpu-partitioning/mi300x/overview.html

Every change you try comes from this project's profile, its code and the
guidance above. Not from another tool's output for this project, a report
about it, or a result you have seen elsewhere: the level measures what
this phase finds.

## Never

- Re-freeze the reference, change a tolerance, or edit `refs/`, the
  judging adapters or the bench inputs: the same judge holds at every
  level.
- Change what the program computes beyond what the judge passes, or make
  a change that passes only because the bench input is small.
- Keep or drop a change by your own measurement, time a candidate
  yourself to argue with a try, or retry a dropped change unchanged
  until it passes.
- Write or edit a try record, a profile, a milestone or a registered
  forecast; make a second forecast for the level; try before the
  forecast is committed.
- Put a candidate into `patches/` by hand: only a kept try writes there.
- Bundle several independent changes into one try.
- Run `core.forecast approve`, answer a person's question, or pass
  `--gpu-approved` yourself.
- Push the level's tag where the close asked the person.
- Report a development card's milestone as the result: the one that
  counts is reproduced on the Instinct.
