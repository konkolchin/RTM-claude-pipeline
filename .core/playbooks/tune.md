# Tune: level L2, the port tuned without changing its logic

Level L1 is the correct port, closed as a milestone. Level L2 makes it
faster without touching what the program computes: how its kernels are
launched, how it is built and linked, and how its runtime is configured.
You propose one change at a time; the core builds it, judges it against
the frozen reference, times it against the port without it and decides
whether it is kept. The decision is never yours.

**Entry condition:** `python3.10 -I CORE/bin/aec core.phase PROJECT` prints
`phase: tune`: level L1 is closed (`evidence/milestones/L1.json`), L2 is not,
the scope's `optimization.level` is L2 or L3, and no reference cell is red.

**Closing command:** `python3.10 -I CORE/bin/aec core.milestone close --root PROJECT --level L2 --target TARGET`
exits `0`: level L2 is closed, its record `evidence/milestones/L2.json` and
the tag `level/L2` are committed. Exit codes are under "Close the level".

## What L2 may change

Nothing of the program's logic. Kernel bodies stay as they are.

- **The launch configuration**: the grid and block of a launch (`<<<...>>>`,
  `dim3(...)`, the geometry arguments of `hipLaunchKernelGGL` and its
  kin) and `__launch_bounds__`.
- **Environment and runtime settings**, library plan options among them:
  `run.env` in `patches/runtime.yaml`.
- **Compiler flags for the device code**: `build.device_flags` in
  `patches/runtime.yaml`, or a flag in the build files.
- **The library choice and its configuration**, only through the build,
  link or runtime configuration. A library call swapped in the source is
  L3.

The reference, the judging adapters, the tolerances and the inputs the
bench runs are not the code: they are frozen, and L2 does not touch them.

The core reads every L2 candidate and refuses (exit `2`, before any run)
what is outside this list, naming the hunk: a changed line of code other
than launch geometry, a new, deleted or renamed file, a binary patch, a
file that is neither C, C++, HIP or CUDA source nor a build file (a host
script, a data or config file), and in a build file a `-D`, `-U`, `-I`,
`-include` or `-Wl,` flag, a shell call, a custom command, a flag
variable assigned anew or any flag not on the core's list. The usual
`-O`, `-f` and `-m` flags, `--offload-arch=`, `-l`, `-L` and a link
command's library names pass, except a `-f` flag (also in its `-fno-`
form) that loads or instruments code (plugins, sanitizers, profiling,
coverage, XRay), changes the language or what is compiled (OpenMP,
OpenACC, offload, experimental, syntax-only, trigraphs, digraphs, the
Microsoft and Borland extensions, access control) or reads or writes a
file of the build directory or picks the linker (`-fembed-offload-object`,
`-frewrite-map-file`, modules, `-fuse-ld`, ThinLTO indexes, optimization
records, time traces, stack usage), and `-mllvm`: those are refused. A
launch constant held in a macro, a template argument or an `int` variable
is refused too: write it as `dim3` or `__launch_bounds__`, or leave it for
L3. A `dim3` declaration added or removed is launch geometry only as a
statement of its own that nothing else in the hunk reads: one declaration
alone on its line, after a code line that ends in `;`, `{` or `}` and holds
no `//` comment (never the body of a brace-less `for`, `if`, `while` or
`else`), whose own line before it the hunk shows; no line earlier on that
side of the hunk continued by a backslash, holding a block comment mark or
a preprocessor line; and a name other than `blockIdx`, `blockDim`,
`threadIdx` and `gridDim` that no other line of the hunk uses outside the
launch geometry. Any other `dim3` declaration added or removed is a changed
line of code. Make candidates with git's default three lines of context.
Each name in `patches/runtime.yaml` carries its reason under `notes`;
the card masks, `PATH`, `HOME`, the toolchain's variables and the
profiler's are refused there, whatever the reason.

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

The close of L1 recorded a profile of the closed port
(`evidence/profiles/L1-<n>.json`). Read it:

    python3.10 -I CORE/bin/aec core.profile show PROJECT/evidence/profiles/L1-N.json

It prints the wall time and its breakdown: own kernels, library calls,
host and device copies, initialisation and runtime compilation, and CPU
work. Then one line per kernel at or above 5% of the wall time, own or
library, with its share and its dispatch count. Bytes and occupancy are
in the profile's JSON; a count the profiler did not give is null there,
with its reason under `missing`: it is no signal, never a zero.

At L2 the time you can touch is the own kernels, the library calls and
the initialisation and compilation. Copies and CPU work are not L2's. If
they hold most of the time, say so in the forecast: L2 can win little.

Profile again only after kept changes have moved the time, and only once
the gates have run over them. A kept change moves the recipe, so the
build and reference cells are no longer current and `run` refuses until
the port loop's gate run ([`port-loop.md`](port-loop.md)) has made them
green again:

    python3.10 -I CORE/bin/aec core.profile run --root PROJECT --level L2 --target TARGET

It runs the port on the card under rocprofv3 and writes the next
`evidence/profiles/L2-<n>.json`; commit it. Exit `2` ran nothing and says
why: a build or reference cell not green and current under the recipe,
`patches/runtime.yaml` included; no single card; the card's level entry
refusing, or absent (a core without `gpu_series.level_entry`, plan P4,
profiles nothing: report it). Exit `1`: the run failed; report it.

### 2. Forecast, before the first try

The forecast is pre-registered: it says what L2 can win before you spend
anything on it, and it is never edited afterwards.

1. **Write the formulas.** For each own kernel the profile lists as hot,
   the compulsory bytes of ONE dispatch: each array it must read and write,
   once. A JSON file, one entry per kernel name as the profile prints it:

       {"KERNEL": {"formula": "(2 * nx * ny * nz) * 4", "params": {"nx": 201, "ny": 201, "nz": 201}}}

   Only numbers, the parameter names, `+ - * / **` and parentheses. Beside
   it, in `notes/forecasts/L2.md`, write for each kernel the source lines
   the formula counts (`file:line` of each load and store) and why each
   array counts once. A formula with no line behind it is a guess.
2. **Write the launch signals** you see in the profile and the source: the
   occupancy a kernel can reach, its grid against the card's compute
   units, a wave-size assumption (see "The card" below).
3. **Say what the CUDA original already does** (`--cuda-original`): its
   launch geometry was tuned for an NVIDIA card; did it tune for the
   input size?
4. **Make and register it**, from `PROJECT`:

       python3.10 -I CORE/bin/aec core.forecast make --level L2 --profile evidence/profiles/L1-N.json --formulas notes/forecasts/L2.formulas.json --threshold-from-scope --launch-signal "TEXT" --cuda-original "TEXT" > work/forecast-L2.json
       python3.10 -I CORE/bin/aec core.forecast register --level L2 --file work/forecast-L2.json

   The profile must be the committed one. The threshold is the scope's
   `optimization.go_threshold`; there is no option to give another. At
   L2 the upper bound is the Amdahl bound over the time L2 can touch;
   the traffic ratios are recorded for L3.
5. **Commit** `evidence/forecasts/L2.json` and `notes/forecasts/` before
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
calibration. With `by_forecast`, a no-go forecast is not tried: close the
level as not attempted (`close --not-attempted`), which records the
forecast and is never a 0%.

### 3. Try one change at a time

Write the candidate under `work/` (never into `patches/`): a patch
against the component's series, or a whole `runtime.yaml` that replaces
`patches/runtime.yaml` for this try. Then, from `PROJECT`:

    python3.10 -I CORE/bin/aec core.milestone try --root PROJECT --level L2 --target TARGET --patch work/candidates/N.patch --reason "ONE LINE"
    python3.10 -I CORE/bin/aec core.milestone try --root PROJECT --level L2 --target TARGET --runtime work/candidates/runtime.yaml --reason "ONE LINE"

`--component NAME` is required with more than one component. The try:
refuses what L2 may not change; builds the candidate; runs the reference
through the frozen judge; then times the port with and without the
candidate, interleaved on the same card, at least seven runs a side after
a warm-up. It is kept only when the median gain exceeds both 2% and twice
the larger coefficient of variation of the two sides. A wrong answer in
any run drops the try, with the worst deviations the judge measured.

- Exit `0`: the try ran and is recorded in `evidence/tries/L2/<n>.json`,
  kept or not; read `kept` and `why`. A kept patch is written to
  `patches/<component>/` with its reason, level and gain; a kept runtime
  replaces `patches/runtime.yaml`. The try commits nothing: commit the
  record and the kept change together, then the next try.
- Exit `1`: blocked, nothing recorded and no attempt spent (a void
  timing, a harness failure, the card refused). Fix the cause or report
  it; run the same try again.
- Exit `2`: refused before any run (outside the L2 list, no registered
  forecast or one not committed, not the tune phase). Read the reason;
  change the candidate, not the rule. Three refusals no candidate
  changes: under `by_forecast` a no-go forecast refuses every try (close
  the level with `close --not-attempted`); an unanswered
  `optimization.attempt` is the person's scope answer [blocker]; a core
  without the card's level entry (`gpu_series.level_entry`, plan P4) runs
  a try only under the person's approval of that try. [gate] Put that
  question to them word for word, and pass `--gpu-approved` only on their
  yes, for that one try.
- Exit `3`: the level's budget is spent. Close the level.

**One change per try.** Two changes in one try make one result you cannot
split. A change the core dropped is not tried again unchanged; a change
that is only "a little different" is a new try and spends the budget.

### 4. When to stop

Stop trying, and close the level, at the first of:

- **The budget** (`optimization.budget.L2`: hours and attempts, the
  person's): `try` exits `3`.
- **Three dropped tries in a row with no new profile signal**: the last
  profile names nothing you have not tried. Profile again once (as in
  step 1, after the gate run if a change was kept); if it shows nothing
  new, stop.
- **The forecast's bound is reached**: the kept gains together reach the
  registered upper bound. Nothing is left by the forecast's own account.

A level that won nothing is closed all the same: a measured 0% is a
legal milestone.

### 5. Close the level

    python3.10 -I CORE/bin/aec core.milestone close --root PROJECT --level L2 --target TARGET

With `patches/`, `evidence/forecasts/` and `project.yaml` committed, the
close runs the whole ladder over the kept series. A kept patch that breaks
it is taken out (bisected, newest first) and that removal is committed.
It then profiles and times the level against L1, writes
`evidence/milestones/L2.json` and tags `level/L2`, and commits both.

- Exit `0`: closed. The close does not push. It prints the push of the
  commit and the tag: run it only at the delegation level `full`, to the
  project's own remote. Otherwise it prints ONE question for the person
  that lists the kept changes. [gate] Put it to them as printed.
- Exit `1`: red or blocked, named (a gate that stays red after the
  bisection, the profile or the timing failed). Report it; fix the cause
  and close again.
- Exit `2`: refused (an uncommitted change, a forecast edited after its
  tries, a change in `patches/` no kept try ran, another target than
  the previous level's). Read the reason; never edit a record to pass it.
- Exit `3`: the ladder stopped on a gate budget (`budgets.yaml`) or ran
  past its 12-hour cap. Report it as the port loop's exit `3`; never
  raise a budget.

Then run `core.phase` again: with `optimization.level` L3 it sends you to
[`rewrite.md`](rewrite.md); otherwise to deliver
([`deliver.md`](deliver.md)). The milestones so far, each level with its
gain against the previous one and its forecast beside it:

    python3.10 -I CORE/bin/aec core.milestone show --root PROJECT

## The GPU

The tries, profiles and the close use the card. On the person's own card,
which the host's own-card claim names (`core.own_card`, written by the
person), they need no approval per run. On a shared or rented card the
level's entry asks for a GPU series, as in the port loop
([`port-loop.md`](port-loop.md), "The GPU on a shared machine"). [gate]
Put the question to the person word for word, and never pass
`--gpu-approved` on your own. Either way the core asks the card's level
entry (`gpu_series.level_entry`, plan P4): a core without it profiles nothing
and runs a try only under the person's approval of that one try
(step 3, exit `2`).

## The card: hints, not rules

These say where a launch, build or runtime change tends to win on an AMD
card. They are hints: the profile and the try decide. Name the family
(RDNA3, CDNA3) in your notes, never an LLVM target id.

**Both families.**

- A CUDA `__launch_bounds__` does not mean the same here. In HIP its second
  argument is the minimum number of warps that must be able to run at once
  on an execution unit, not CUDA's minimum blocks per multiprocessor; the
  compiler derives a register limit from it and does not reduce shared
  memory use [HIP-EXT, `__launch_bounds__`]. A bound copied from CUDA is a
  candidate to revise or drop.
- Occupancy follows registers and LDS. Registers are allocated in blocks:
  a kernel using 170 rounds up to 176 [WORKLOAD, "Auto-tunable kernel
  configurations"]; LDS allows `floor(65536 / L)` workgroups for `L` bytes
  of LDS per kernel [WORKLOAD, "Compute the occupancy of a kernel"]. At
  L2 the register bound is `__launch_bounds__`; the `amdgpu_waves_per_eu`
  attribute, the documented hint for bounding registers [CLANG-ATTR], is
  another line of code: L2 refuses it, L3 may try it.
- A block size that is a multiple of the wave size, 64 on Instinct cards
  and 32 on Radeon cards, leaves no partial wave [GUIDE, "Optimize block
  size"].

**RDNA3.**

- Waves are 32 wide under HIP: HIP does not support a `warpSize` of 64 on
  RDNA cards, and the `-mwavefrontsize64` option is not supported by the
  HIP runtime [HIP-EXT, `warpSize`]. A geometry tuned for 32-wide CUDA
  warps maps onto it as it is.
- Code is built for WGP mode unless `cumode` is set [AMDGPU-USAGE, target
  features]: a workgroup may allocate up to 64 KiB of LDS, and the WGP's
  128 KiB is shared by the workgroups on its two compute units
  [RDNA3-ISA 1.2.2.1].
- The Infinity Cache (96 MiB on the RX 7900 XTX, behind a 6 MiB L2
  [ARCH-SPECS]) serves a working set that fits it faster than memory does.
  A launch that keeps the working set smaller can win without a code
  change, and a bandwidth figure set against the memory peak can mislead.

**CDNA3.**

- Waves are 64 wide [CDNA3-ISA 1.1]; code written for a `warpSize` of 32
  uses half of the compute resources of a 64-wide card [HIP-EXT,
  `warpSize`]. A CUDA block of 32 or 96 threads leaves lanes empty.
- The MI300X has 38 active compute units per XCD, each XCD with its own
  4 MB L2 [WORKLOAD, "Architecture comparison"], and its eight XCDs take
  workgroups round-robin [MI300X-PART]. A grid of at least 1024 workgroups
  keeps the card busy [WORKLOAD, "Overall GPU resource utilization"]; a
  workgroup count that is a multiple of eight gives each XCD the same
  share.
- Library tuning goes through the library's own settings, as `run.env`
  where its name is in the allowed families: for example MIOpen's find
  mode, `MIOPEN_FIND_MODE` [WORKLOAD, "Convolution"].

Sources:

- [HIP-EXT] https://rocm.docs.amd.com/projects/HIP/en/latest/how-to/hip_cpp_language_extensions.html
- [WORKLOAD] https://rocm.docs.amd.com/en/latest/how-to/rocm-for-ai/inference-optimization/workload.html
- [CLANG-ATTR] https://rocm.docs.amd.com/projects/llvm-project/en/latest/LLVM/clang/html/AttributeReference.html
- [GUIDE] https://rocm-handbook.amd.com/projects/amd-rocm-optimization-guide/en/latest/conceptual/introduction/guidelines.html
- [AMDGPU-USAGE] https://rocm.docs.amd.com/projects/llvm-project/en/latest/LLVM/llvm/html/AMDGPUUsage.html
- [RDNA3-ISA] https://www.amd.com/content/dam/amd/en/documents/radeon-tech-docs/instruction-set-architectures/rdna3-shader-instruction-set-architecture-feb-2023_0.pdf
- [ARCH-SPECS] https://rocm.docs.amd.com/en/latest/reference/gpu-arch-specs.html
- [CDNA3-ISA] https://www.amd.com/content/dam/amd/en/documents/instinct-tech-docs/instruction-set-architectures/amd-instinct-mi300-cdna3-instruction-set-architecture.pdf
- [MI300X-PART] https://instinct.docs.amd.com/projects/amdgpu-docs/en/latest/gpu-partitioning/mi300x/overview.html

## Never

- Change a kernel body, the data layout, the algorithm, or a library call
  in the source: that is L3, after this level closes.
- Re-freeze the reference, change a tolerance or edit `refs/`: the same
  reference and tolerances hold at every level.
- Keep or drop a change by your own measurement, time a candidate
  yourself to argue with a try, or retry a dropped change unchanged
  until it passes.
- Write or edit a try record, a profile, a milestone or a registered
  forecast; make a second forecast for the level; try before the
  forecast is committed.
- Put a candidate into `patches/` by hand: only a kept try writes there.
- Run `core.forecast approve`, answer a person's question, or pass
  `--gpu-approved` yourself.
- Push the level's tag where the close asked the person.
- Report a development card's milestone as the result: the one that
  counts is reproduced on the Instinct.
