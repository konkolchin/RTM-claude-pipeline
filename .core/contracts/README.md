# Contracts

An enablement project makes one library available on AMD GPUs. The core knows
nothing about that library. It learns what it needs through **four adapters**:
executables you write for the library, declared in the project's
`project.yaml`:

```yaml
adapters:                # each an argv list, run with the project root as cwd
  test_runner: [python3.10, adapters/test_runner.py]
  reference:   [python3.10, adapters/reference.py]
  provenance:  [python3.10, adapters/provenance.py]
  build:       [python3.10, adapters/build.py]
```

The core runs an adapter with the arguments below, appends `--out FILE`, and
reads exactly one JSON document from `FILE`. Every document is checked against
its schema in this directory. **The adapter reports; the core decides.** An
adapter never declares a gate green: it writes what it observed, and the core
applies the rule.

## The tree an adapter runs on

The recipe_hash in every artifact names the components' pinned commits plus
their patch series. Before a gate runs any project adapter, the core builds
exactly that tree (`core.loop.trees.prepare`, through `core.tree`): every
component is materialised from a local mirror of its source at the pinned
commit plus its series into `<project>/work/trees/<component>`, **every run**
-- a tree left there, stale or edited by hand, is replaced. The adapter is
given that path, and only that path, through the placeholder:

```yaml
adapters:
  test_runner: [python3.10, adapters/test_runner.py, "{tree:lib}"]
```

- `{tree:<component>}` is a WHOLE argv element; the core substitutes it from
  its own record, never from anything the project can steer. A placeholder
  embedded in a longer element, or naming a component the project does not
  have, is refused (the run is `harness`, exit 2). There is no environment
  variable for it: one way in.
- Adapters may build in the tree: new files are allowed. A source file the
  recipe produced that an adapter changed, deleted or replaced voids the run
  (`harness`, `reason_code: tree_modified`, the files named): the judgement
  would otherwise be of something the series does not contain. The next run
  materialises afresh.
- A tree that cannot be materialised (a pinned commit the source lacks, a
  patch that does not apply) is `harness`, `reason_code:
  tree_not_materialised`, naming the component.
- A LOCAL source (a path) is read directly. A REMOTE source (a URL) is read
  through the core's own mirror, OUTSIDE every project
  (`$XDG_CACHE_HOME/aec/mirrors/`, default `~/.cache/aec/mirrors/`) --
  never under the `work/` an agent writes. Every git command the core runs
  in a mirror runs with no system or global config, no hooks and no
  fsmonitor, after the core has rewritten the mirror's config itself, so a
  key planted there (`remote.origin.uploadpack`, `core.sshCommand`, ...) is
  never read. Either way the tree is cloned over the `file://` transport, so
  every object is re-hashed on the way in: an object rewritten in a mirror
  (the right name, other content) fails the materialise and never reaches
  the tree. The same-user limit stands: a process of the same user can
  write the cache too; it is out of the agent's project, not out of its
  reach.
- An adapter may ADD files to the tree, and an added file can change what
  runs (a test runner's `conftest.py` or `pytest.ini`, say). That is the
  adapter's word, like its report: adapters are fixed at adapt and protected
  under the freeze, so a change to what they add is a protected change.
- What was materialised is recorded in `payload.trees` (beside `payload.run`,
  which holds the preamble's common block) and in the run
  directory's `run.json`: per component its `path` (relative to the project),
  `base_sha`, `tree_hash`, `tree_oid`, `recipe_hash` and the `patches` applied.

**The limit.** The gate cannot prove an adapter READ the tree it was given: an
adapter that looks elsewhere (a hard-coded path, a sibling checkout) runs past
it. Write adapters that take the tree only from the placeholder. The delivery's
isolated run, where nothing else exists, is the check that the port depends on
nothing outside it.

Every gate that runs project adapters takes its tree through this one
function. `tests/unit/check_trees.py` holds that by the registry: a gate whose
`touches_device` is `adapter` either calls it or is listed as owed, with the
row that brings it (today: selftest and delivery_isolated).

## Exit codes of every core CLI

One table for every tool of the core (the same one is in `AGENTS.md`; a
check keeps the two equal). A driver routes on the number and never parses
prose; no number has two meanings.

| Code | Meaning |
|---|---|
| `0` | green: the result is ok. For the verdict: pass or pass_partial produced ON THE DECLARED TARGET |
| `1` | a substantive negative verdict: a gate failed, a result is out of tolerance, a failure is unclassified, a run is void; the verdict is fail or incomplete |
| `2` | malformed input, a usage error, or not implemented; could not run, unreadable, or refused (a scratch copy without `--scratch`) |
| `3` | budget exhausted |
| `4` | the state is locked by another run |
| `5` | NOT success: a working claim. The verdict passed on a development host, or with origin unknown; reproduce on the declared target. Never treat it as done |
| `20` | a patch or a judgement from you is required. A machine-readable handoff is on stdout; act on it, then invoke the same command again to resume |
| `125` | a run wrapper's own failure: the wrapped command never ran (recorded as a harness failure) |

Only `0` is done. `5` (the verdict, `core.verdict`, and `core.reproduce
compare` over such verdicts) is NOT success: the owner's decision of
2026-11-18 is that the result that counts is always the one reproduced on
the declared target; a pass on a development host is the agent's working
claim. Origin comes from the device facts the amd/ layer captured, never
from what the project says; a process of the same user could write other
facts, so origin stops a mistaken claim, not a forged one. A scratch copy on
a development host records both; its headline puts the scratch warning
first.

Every card gate records the card it ran on in its artifact's
`host_fingerprint.device` -- `uuid`, `arch`, `marketing_name`, `pci_bus`,
the target's ONE card and never a peer such as the integrated GPU
(`amd.delivery_device.card_fact`), or `{"error"}` when it could not be
named: preflight itself, `tests` and `reference` from the run wrapper's
telemetry (`device`), `bench` when every repeat names the same card,
`delivery_isolated` from its binds. A gate the registry marks
`touches_device: never` (build, provenance) runs on no card and is not
asked for one (`origin.cells_without_device`); origin `target` needs every
other green required cell on a target to name a device of the declared
arch, and names the cards (`origin.cards`). A development target's pass
stays a working claim (`development_target`, exit `5`).

## Exit codes of an adapter

| exit | meaning |
|---|---|
| `0` | it ran; the document at `--out` is the result (red or green is decided by the core) |
| `1` | the reference adapter's `run` and `run-cpu` and the test runner only (and the build verb, below): the target computation STARTED and failed -- a crash, an abort, a runtime error (a HIP error, an illegal memory access, a segmentation fault). Print its error lines on stderr; write no document |
| `2` | it could not run (missing dependency, no device, bad arguments); write nothing |

**1 or 2 -- how to tell them apart when you write a run adapter.** Ask one
question: did the adapter START the program under test? If it never got that
far -- no build to run, a dependency missing, no device visible, the arguments
wrong -- it is `2`, "could not run": the gate records `harness` and the human
is asked. If the program under test started and then died or reported a
failure -- a non-zero exit of the ported binary, a signal, a runtime error,
no result file after it ran -- it is `1`: the reference gate records class
`port`, reason `run-failed`, with the first error lines of your output (the
project's path shown as `<project>`, a tree's as `{tree:X}`) in
`first_errors`, and the controller asks for a patch (`request_patch`). The
test runner follows the same rule: when the program its tests drive started
and died before a test could be judged (a library whose shipped examples are
its tests, run as one program), it exits `1`, and the tests gate records the
same `port`, `run-failed`; a test that ran and failed is still a document
with exit `0`, judged by its pack. A
timed bench repeat that exits `1` fails the bench as `port`, naming those
lines. Never turn a crash of the program under test into `2`: the loop then
stops for a human instead of fixing the port. Never turn a missing dependency
into `1`: the loop would patch the library for a broken host.

A target's `run_wrapper` (amd.sampler) stands in front of a device run and
passes the adapter's exit code through untouched. Its OWN "could not run"
(the target's device absent, bad arguments) is `125`, never `2`: a caller of
a wrapped run reads `125` as the wrapper refusing -- the adapter never ran --
and records it as a `harness` failure; the telemetry it leaves says "not run".

Anything else -- another exit code, death by a signal, a timeout, exit 0 with
no document, an empty file, text that is not JSON (`NaN` and `Infinity` are
not JSON), a document that breaks its schema -- is a contract violation. The
core records it as a `harness` failure and the gate exits 2. It is never a
pass. A document left at `--out` by an earlier run is deleted before the
adapter starts, so only what this run wrote is read.

Write the document atomically if you can (a temp file in the same directory,
then rename), and write it only once the run has finished.

## 1. Test runner -- `test_run.v1`

```
test_runner --out FILE [--repeat N] [--target T]
```

The adapter owns its runner. The core's interpreter has no pytest, and the
isolated delivery environment (a fresh venv, no package index) has none
either: a delivered port's tests run with what the delivery itself carries,
or with a runner that is part of the adapter.

Run the library's own tests (pytest or whatever framework the library uses)
and normalise the result:

```json
{
  "schema_version": "test_run.v1",
  "runner_kind": "pytest",
  "executed": 41,
  "repeats": 3,
  "tests": [
    {"id": "tests/test_solver.py::test_small", "outcome": "passed",
     "message": "", "repeats_failed": 0}
  ],
  "diagnostics": ["ModuleNotFoundError: No module named 'backend_x'"]
}
```

- `runner_kind` -- the classifier's rule pack for the framework: one of the
  test packs under `core/classify/packs` (`core.classify.run.TEST_PACKS`, the
  schema's enum), or `none` when no pack fits. `none` is a named outcome, not a fallback: no red test can be
  classified, so every red run is `unclassified` with `reason_code`
  `no_rule_pack` and escalates to the human -- the loop never asks for a
  patch. Any other value makes the document invalid.
- `executed` -- tests that actually ran: outcome `passed`, `failed` or
  `error`. Skipped tests do not count. The core recounts it from `tests`; a
  mismatch makes the document invalid.
- `repeats` -- how many times the suite ran (`N` of `--repeat N`; 1 without
  it). Required: without it a test that fails in some repeats (flaky) cannot
  be told from one that fails in all of them.
- `tests[]` -- one entry per test, ids unique. `message` carries the failure
  or error text, the assertion line included (empty when passed).
  `repeats_failed` is in how many repeats the test failed; it never exceeds
  `repeats`.
- `diagnostics` -- optional; lines that belong to no single test, such as
  collection errors, import errors and backend-selection errors. They are
  what the classifier reads when nothing executed, so include them.

**Green iff** at least one test executed, at least one passed, and no test
failed, errored, or failed in any repeat. Zero executed, or every test
skipped, is never green.

## 2. Reference -- `reference_expected.v1` (frozen) and `reference_measured.v1`

```
reference build --out DIR
reference run --out FILE --target T
```

The expected values and their tolerances live in `refs/` and nowhere else
(audit H5). `build` produces the frozen reference by an **independent path**
-- a CPU implementation, a published result -- never from the GPU code under
test, and with no GPU (the core runs it under `cpu_only_env`). Beside
whatever raw data it keeps in `DIR`, it writes `expected.json`, one document
in the core's format, frozen with the rest of `refs/` under `SHA256SUMS`:

```json
{
  "schema_version": "reference_expected.v1",
  "metrics": [
    {"name": "permeability", "reference": 1.0300e-12, "tolerance": 0.01, "kind": "rel"}
  ]
}
```

The tolerances the reference judge uses are those in `refs/expected.json`,
frozen: `SHA256SUMS` hashes the file, every judgement re-verifies the freeze
(`core.frozen.assert_frozen`) and reads the bytes at one commit, and a
project-side tolerance can only narrow a bound, never widen it
(`core.reference.judge`). `scope.yaml`'s `correctness.tolerances` is the
person's statement, recorded with the freeze; nothing compares its prose with
`expected.json`'s numbers -- the person does, when the freeze command prints
every frozen quantity with its tolerance (generous or missing ones flagged).

A freeze is written once; only the person supersedes it. `core.frozen
approve-refreeze` records the reserved decision `refreeze_reference` for exactly
the current freeze, with the reason; `core.frozen freeze --refreeze` then writes
re-freeze N, superseding freeze N-1, history kept (`core.frozen.freeze_links`).
One decision is spent once per BRANCH: a fork made before it was used yields a
freeze N on each branch until they meet, and the merge that joins them is
refused. The anchor is the pushed history on a remote that refuses force-pushes,
and `decided_by` is self-declared, as for every reserved decision.

A change of the reference itself is one command of the person's
(`core.reference_decision`). `core.frozen show-reference-change` prints what
`refs/` in the working tree changes against the current freeze, and the
person's line; `core.frozen decide-reference` records the reserved
`change_reference` ("change <refs_commit> sha256:<sums> to sha256:<new>")
and `refreeze_reference` ("refreeze <refs_commit> sha256:<sums> to
sha256:<new>": the approval itself names the decided `refs/`), both with one
`at`, from the bytes it showed: `refs/expected.json` is read once, and a file
that changes while it is read is refused. Which core runs, and which core
the command refuses, is the rule of `core/trusted_core.py`, as for
`core.weakening approve`: where a signature is required or another uid can
change the core, the person types `python3.10 -I
"${AEC_TRUSTED_CORE:?}"/bin/aec core.frozen decide-reference` and pastes
after it only the arguments the stop prints, under the person's rule
("The weakening gate and the test surface"); where the agent and the
person share one uid and nothing is signed, the line names the project's
`.core/`, ready to paste. `freeze
--refreeze` then holds the decision to its hash: a re-freeze of that freeze
that would write any other `SHA256SUMS` is refused, naming the decision, and
`freeze_links` refuses a link whose sums are not the ones its decision names.
The latest `change_reference`, or `refreeze_reference` naming new sums, by its
`at` binds; a `refreeze_reference` naming none (`approve-refreeze`, and every
line written before the new sums existed) strictly later lifts it; place in the
log counts for nothing.

`run` performs the **target computation** for target `T` -- on the GPU,
through the library's explicitly chosen backend -- and reports the MEASURED
values only:

```json
{"schema_version": "reference_measured.v1",
 "metrics": [{"name": "permeability", "measured": 1.0312e-12}]}
```

A document that carries a `reference` or a `tolerance` is refused (class
`harness`): those are never the adapter's to supply.

The `reference` gate (`core.loop.adapter_gate`) runs `run` under the target's
`run_wrapper`, in its run directory `work/runs/<T>/reference/`, and the core
decides with `core.reference.judge`: it reads `refs/expected.json` itself,
through `core.frozen.read_ref` from the frozen commit, and judges every frozen
metric. A frozen metric with no measured value is red; a measured metric that
is not frozen is red. `kind: "abs"` -- within tolerance iff
`|measured - reference| <= tolerance`; `kind: "rel"` -- iff
`|measured - reference| <= tolerance * |reference|`. The artifact's payload
records the `sums_sha256` and `refs_commit` it judged against, and every
metric's row. The provenance gate proves the GPU execution of that same run.

**The limit that remains, stated:** the MEASURED values are still the
adapter's word. What stands against a fabricated result is the selftest's
`out_of_tolerance` case, the provenance gate, and the remote verification
pass -- not this gate.

The earlier `compare` verb and `reference_compare.v1` are no longer part of
the decision: the core never reads an adapter-supplied reference again.

## 3. GPU provenance -- `provenance_report.v1`

```
provenance collect --run-dir DIR --out FILE --target T
```

Declare what proves that the target computation ran on the GPU and whether
each proof was observed in the run directory:

```json
{
  "schema_version": "provenance_report.v1",
  "executed_on_gpu": true,
  "device_uuid": "GPU-...",
  "backend": "hip",
  "markers": [
    {"name": "kernel-launch-log", "required": true, "observed": true,
     "evidence": "run/backend.log:118"}
  ]
}
```

- `executed_on_gpu` -- your claim; necessary, never sufficient.
- `device_uuid` -- the device the runtime reports, or `null` when unknown.
- `backend` -- the backend the library was told to use, chosen explicitly,
  never left to an automatic choice.
- `markers[]` -- names unique; `evidence` says where the observation is.

The provenance gate decides, together with GPU telemetry the core samples
itself: every `required` marker observed, the device matching the target, and
utilisation and memory both above their thresholds during the run. A run
without provenance is `void`, not green.

## 4. Build -- no document

```
build materialise|build|install --prefix DIR [--target T]
```

Materialise the patched source, build it, install it into `DIR`. Exit 0 is
the whole answer; exit 2 means it could not run.

The build gate (`core.loop.adapter_gate --gate build`, row L1) calls the
`build` verb, `build --prefix <project>/work/runs/<T>/build/prefix --target T`,
after the `{tree:<component>}` element when the argv declares one, and gives
the verb one more answer: exit 1, the build ran and failed. Its stdout and
stderr, whole, are then classified by the build pack
(`core/classify/packs/build.yaml`): a compile or link error a patch can fix
is `port` (the loop asks for a patch, the first error lines in the handoff's
`detail`), a missing tool or ROCm device library is `env`, anything else
`unclassified`. The raw output goes to a 0600 log under `work/`; the
artifact keeps only the reason and the first error lines, paths shown by
name and remotes by host.

The verb runs in the build jail (`core.loop.build_jail`), always: an empty
root with the system directories, the ROCm tree and the project read-only,
`<project>/work` the one writable place, a fresh /dev with no device node, no
/sys, /proc/bus hidden, no network, and only PATH, HOME, TMPDIR, the locale,
the CPU-only masks and `ROCM_TARGET_LST` in its environment -- beside them
only `build.env` of `patches/runtime.yaml` and its `build.device_flags`,
joined by spaces, in `AEC_DEVICE_FLAGS` (`core.runtime.build_env`), set under
the jail's own keys so neither overrides one of them. The adapter passes
`AEC_DEVICE_FLAGS` to the device compiler after the project's own flags
(`templates/project/adapters/build.py`, `device_flags()`); the architecture
witness's own listings get the jail's keys alone. That list holds
only the sentinel `gfx9999`, so a device compile given no `--offload-arch`
fails (`build-offload-arch-missing`) instead of guessing the build host's
card. The gate's witness of the architecture is not the adapter's word but
the outputs themselves: every offload bundle id
(`...-amdgcn-amd-amdhsa--gfxNNN`) in the files under the prefix and the files
the build added to the trees or rewrote there is read, and a green artifact
records them as `offload_archs`. A COMPRESSED bundle (`--offload-compress`,
a `CCOB` header) hides its ids: each is cut out by its header's size and
listed with the toolchain's `clang-offload-bundler --list`, run in the jail.
Fail closed: a file carrying a bundle marker whose architectures could not
all be read -- no id in a plain bundle, a CCOB cut short, one the bundler
did not list, or no jail to list it in -- is `port`,
`build-offload-unreadable` ("cannot read the offload architectures of
<file>"), never green. A green build whose outputs carry device code for another
architecture than the target profile's `arch` is `port`,
`build-wrong-offload-arch` (clang called with no `--offload-arch` builds for
gfx906 without a word: this is what catches it). So a green build cell means:
the series compiled in the jail, and its device code is for the target's
architecture, or there is none (`offload_archs: []`, stated). No
usable jail: the verb is not run (`harness`, `build_jail_unavailable`).

## Checking a document by hand

```
python3.10 -I CORE/bin/aec core.adapters judge test_run.v1 FILE
python3.10 -I CORE/bin/aec core.adapters judge reference_compare.v1 FILE
python3.10 -I CORE/bin/aec core.adapters judge provenance_report.v1 FILE
python3.10 -I CORE/bin/aec core.reference judge FILE --root PROJECT
```

Exit 0 green (`VALID` for a provenance report, which the provenance gate decides), 1 red with the reasons listed, 2 invalid.

- `reference_compare.v1` is what an adapter's old `reference compare` wrote. No gate asks for it any more: the delivery gate judges as the reference gate does.
- The `reference` gate reads `reference run`'s measured values (`reference_measured.v1`) and compares them itself, against the frozen `refs/`. Judge such a document with `core.reference judge`. It answers only after the freeze.

## Gate entry points

The controller (`core/loop/controller.py`, task A7b) runs a project's gates in
ladder order. It finds each gate's entry point in **`gates.yaml`** (validated
by `gates.schema.json`, read by `core/loop/gates.py`): gate id -> `kind`,
`module`, `scope`, `supplied_by`, `touches_device`. The
registry is data: no file under `core/` names a module of the target layer
(`amd.`). A project gate with no entry, an entry with no module yet, a module
not found under the core root, or a scope that differs from the registry's
stops the controller with exit 2 **before anything runs**, naming every such
gate. An unknown gate is never skipped. A gate the registry KNOWS but the core
has not built yet (`module: null`, or a module not found under the core) is
different: it is a gate still to come, not a mistake in the project, so the
controller runs every other cell and reports that gate as not verified, named
with the task that supplies it; its cell has no artifact (the verdict reads it
as `not_verified`) and the controller exits 1, never 0.

Every entry point follows this contract, whoever writes it.

0. **The common gate arguments.** There is ONE set of them, and EVERY gate
   CLI accepts all of it and records it in `payload.run`, whether or not it
   acts on it: `--gate`, `--target`, `--root`, `--targets-dir`,
   `--gpu-approved`, `--cpu-only`, `--timeout SECONDS`, `--budget-deadline`.
   A gate never exits 2 on a common argument. The parser is built in one
   place, `core.frozen.gate_parser(prog)` beside the preamble; a gate adds its
   own options to it and parses with `core.frozen.parse_gate_args`, after
   which every artifact the process builds carries `payload.run` (the root as
   `.`, `--targets-dir` relative to it or "outside the project": no absolute
   path of this machine). The replay nonce (A11b) is not an argument; the
   launcher owns it.

   **The common run block.** `payload.run` of EVERY gate's artifact is the
   block `core.frozen.gate_preamble` returns: `core_copy`, `budgets_hash`,
   `target_profile_hash`, `targets_dir` (stated as the arguments are),
   `interpreter`, `changed_since_freeze` and `scratch_of`. The arguments go
   under `payload.run.args`.
   - The preamble produces the block ONCE, and the evidence writer
     (`core.evidence.write.build_artifact`) embeds it. No gate builds it or
     can drop it: a block a gate puts there itself is replaced.
   - In a gate process, an artifact cannot PASS without the preamble's
     block: build_artifact raises.
   - A failure written before the preamble ran (an unreadable project, an
     unbound invocation) is still written, with `payload.run.preamble: "not
     reached"`.
   - The verdict reads a cell whose artifact has no block as not verified.
   - Every gate passes `--target` and `--targets-dir` to the preamble, so a
     per-target block names the profile the gate read, and r67's rule on
     the profile directory holds for every gate.
   - `delivery_isolated` under `--gpu-approved` (and not `--cpu-only`) binds
     what the target layer lists for its one card (provider
     `delivery_device`): `/dev/kfd` and render nodes, the ROCm tree and the
     listed sysfs read-only, the run masked to the card by UUID; the network
     stays off. Without the approval nothing of the device is bound. The
     host's other GPUs (peers: KFD attaches every GPU to a process) are bound
     only when the newest live series names them by PCI address
     (`core.loop.gpu_series approve --peers`), under `core.deliver.PEER_POLICY`
     "named"; the mask is cooperative, so a jailed program can still open a
     bound peer.

1. **Call.** `core.loop.gates.child_argv(...)`, which is
   `core.launch.argv(<module>, --gate <id>, --target <target id | common>, --root <project root> [--targets-dir DIR] [--gpu-approved])`
   = `<interpreter> -I <core root>/bin/aec <module> ...` -- never `-m`: the
   launcher puts only its own core root on `sys.path`, so a `core/` (or any
   module) planted in the project root never runs in its place;
   - `--targets-dir` is passed only when the controller itself was started
     with it (a toy project's profiles); the gate hands it to
     `load_project(root, targets_dir=DIR)` and reads target profiles from
     the same directory. Without it: the core's default profile directory;
   - `--gpu-approved` is passed only when the human has just said yes to
     using the GPU (below); a gate whose `touches_device` applies refuses to
     touch the card without it (exit 2, class `harness`, "no GPU approval");
   - `<interpreter>` is the one the controller itself runs under (the
     justfile's `PY` / `AEC_PYTHON`), never a literal; in a project the core
     root is its pinned `.core/`, so the launcher is `.core/bin/aec`;
   - cwd is the project root; the project is passed explicitly, by `--root`
     and `AEC_PROJECT_ROOT`, never through the import path. The environment
     is `core.loop.gates.gate_env`'s, the one builder the controller and
     `core.reproduce replay` both start every gate with: the caller's,
     without `PYTHONPATH` or a stale `AEC_RUN_NONCE_FD`, and with
     `AEC_PROJECT_ROOT` naming the project whatever the caller's said (the
     run wrapper a gate starts has no `--root` and reads it);
   - the controller owns a finite timeout (3600 s unless the registry gives
     the gate a `timeout_s`); when it fires, the controller writes a
     `harness` artifact for the cell.
2. **Preamble.** The gate's first statement is
   `core.frozen.gate_preamble(root, gate=<id>, target=<--target>, targets_dir=<the directory the gate reads profiles from>)`
   -- the target and the profile directory are passed, so the preamble checks
   the directory the gate really uses. It raises `FrozenError`
   (`.cls == "env"`, `.exit_code == 1`); the gate writes
   `core.frozen.env_artifact(...)` and exits 1. It returns the state of the
   core copy (`"verified against <commit>"` or `"not independently
   verified"`), which the artifact records (rule 6).
3. **One artifact.** Every run ends by naming exactly one evidence v2
   artifact, with `gate=<id>` and `target=<--target>`, on the **last line of
   stdout**. Its `recipe_hash` is `core.tree.project_recipe_hash(project,
   root)`; the verdict counts an artifact only while
   `core.verdict.is_current` holds (A8 states the one exception, for
   `reference_freeze`).
   - **4a. One file per cell.** The artifact lives in
     `evidence/<gate>__<target>.json` and each run overwrites it atomically
     (`write_evidence(artifact, f"{gate}__{target}")`). The verdict counts by
     content, not by file name, and a red artifact of a cell wins over a
     green one; the one-file rule is what keeps a stale red out, and the
     controller owns it.
   - **`reference_freeze`** is the one exception: on success it writes
     nothing and names the committed `evidence/reference_freeze.json`; on
     failure it writes `evidence/reference_freeze-env.json` (class `env`) and
     exits 1; a later passing run removes that file. The controller never
     skips this gate.
4. **Exit codes.** `0` iff the artifact's status is `pass`; `1` the gate
   evaluated and the result is not a pass (`fail`, `void`, `escalated` -- the
   class says why); `2` the gate could not evaluate (class `harness`).
5. **The controller reads the artifact, not the exit code.** An exit code
   that contradicts the artifact, a missing, unreadable or invalid artifact
   (including a gate that exits 2 because even writing its artifact failed),
   or an exit outside 0/1/2 becomes a `harness` artifact the controller
   writes to the cell's file. It is never a pass. That artifact records the
   gate's module, the number of its arguments, its return code and where its
   output is kept (a 0600 log under `work/logs/`) -- never its argv, its
   output or the environment -- and a `payload.reason_code` from the
   controller's closed list (`core.loop.controller.HARNESS_CODES`; the
   controller refuses to write any other):

   | `reason_code` | when |
   |---|---|
   | `gate_timeout` | a deadline with budget left fired -- the adapter's inside the gate, the gate's own, or the controller's backstop: one reason, whichever level noticed (exit 1) |
   | `budget_exhausted` | the gate's deadline was the project's remaining wall-clock budget, and it ran out (exit 3) |
   | `gate_crashed` | the gate exited outside 0, 1 or 2 (a crash, a signal) |
   | `gate_no_artifact` | the gate exited within the contract but named no valid artifact |
   | `artifact_wrong_cell` | the artifact it named is for another gate or target |
   | `exit_contradicts_artifact` | its exit code contradicts the artifact's status or class |
   | `common_gate_unmasked` | a common device gate could not be confined to exactly one card -- no card named (`--common-card`), no UUID read, no target layer -- so it was not run (exit 1). The mask applies to EVERY common device gate, approved or not: a dedicated host (`shared: false`) asks no approval for a gate that runs unapproved, and on two cards an unmasked common gate would run, and be timed, on whichever it found. `core.reproduce replay` refuses it the same way, in `not_replayable` |
   | `card_foreign_holder` | a card gate the person's own-card claim covered (no series asked, `core.own_card`) ended with a FOREIGN process on the card, or the card unreadable or not the claimed one: the result is `void`, never a pass or a fail, and the gate is rerun once in the pass (then exit 1, and the next pass runs it again). The card is time-shared, so it is read before AND after every such gate; a process that came and went inside the run is not seen. `core.reproduce replay` reruns it once too, then lists it in `not_regenerated` |

   **Nested deadlines.** The controller gives a gate a deadline T; the gate
   gives its adapter `nested(T)`, and so on inward
   (`core.loop.adapter_gate.nested`). The margin between two levels is 10 %
   of the outer deadline, at least 5 s and at most 30 s -- the time an inner
   level needs to stop its child and write its own artifact on a loaded
   machine; an outer deadline too short for that is halved instead. Which
   level notices first can still depend on the machine's load, so the REASON
   never does: a deadline with budget left is `gate_timeout` and one derived
   from the budget is `budget_exhausted`, whether the adapter gate or the
   controller's backstop recorded it. The amd gates (through
   `amd.gate_entry`) honour the same two flags: their evaluation stops at
   `nested(--timeout)`, every device process group they started is stopped
   (TERM, then KILL; each device tool runs in its own group), and the cell's
   artifact says `gate_timeout`, or `budget_exhausted` under
   `--budget-deadline` (class harness, exit 2). A TERM from the caller stops
   those groups too.

   A run that ends because the wall-clock budget is spent is a budget stop,
   whichever timer notices: a deadline derived from the remaining budget is
   passed to the adapter gate as `--budget-deadline`, its timeout is recorded
   as `budget_exhausted`, the rest of the budget is recorded as spent, and the
   controller exits 3.

   The controller's own exit `2` (could not run) writes **no artifact** when
   the project itself cannot be loaded (an invalid `project.yaml`, a gate the
   registry lacks): there is no valid project to write evidence into, and
   stderr names each problem. An empty `evidence/` after exit 2 means that.

6. **What an artifact's payload records** about the run it was made under.
   The common block is produced ONCE, by the gate preamble, and embedded by
   `core.evidence.write.build_artifact(..., common=...)` as `payload.run`
   for every gate (agreed with A6c1, main session 7):
   `core.frozen.gate_preamble(root, *, gate, target=None, targets_dir=None)`
   returns `{core_copy, budgets_hash, target_profile_hash, targets_dir,
   interpreter, changed_since_freeze, scratch_of}` (a `FrozenError` carries
   the same block as `.run`, and `env_artifact` embeds it) --
   - `core_copy`: `"verified against <commit>"` or `"not independently verified"`;
   - `budgets_hash`: `core.state.budgets_hash(root)`, read from budgets.yaml
     itself (never from state/run.json), or `null` when the file is absent;
   - `target_profile_hash`: sha256 of the target profile read, `null` for a
     common gate; `targets_dir`: the resolved absolute profile directory
     (the pinned core's `amd/targets`, or a committed project directory whose
     hash is in the freeze -- anything else is refused, class `env`);
   - `interpreter`: `sys.executable` of the gate's process;
   - `changed_since_freeze`: the names of the freeze-payload fields whose
     current value differs (`core.frozen.protected(name)`; budgets: a visible
     fact, never red; scope, target profiles, targets_dir: a `not_verified`
     cause in the verdict). In project.yaml the whole `delivery`, `targets`,
     `adapters` (every adapter, with the files under adapters/), `selftest`
     (its cases, with the files under selftest/) and `layers` (which gates
     make up the ladder) are protected -- a `not_verified` cause until a new
     freeze; every other project.yaml key is a visible fact
     (`core.frozen.PROTECTED_PROJECT_KEYS`). The rule that classifies every
     key, today's and the next one added: **protected is anything that
     decides WHICH gates run, WHAT they run, or what counts as passing.**
   - `scratch_of`: the absolute path of the outer project when this one is a
     selftest scratch clone under its `work/`, else `null`
     (`core.paths.scratch_of`).

   `gpu_approved` (`true` iff the gate was called with `--gpu-approved`) is
   recorded by every gate whose `touches_device` is `always` or `adapter`;
   `cpu_only_env` (the environment applied, or `"none"`) by a CPU-only
   adapter call.

   **What is true on trunk today, and who owes the rest.** The preamble's
   common block is not built yet (A6c1, main session 7, owes it, and
   `build_artifact(common=...)` with it). Until then: no gate writes
   `core_copy`, `target_profile_hash` or `changed_since_freeze`;
   `budgets_hash` is read by the verdict only; `interpreter` is in
   `host_fingerprint`, not the payload; `gpu_approved` is written by
   preflight (B3b) only -- provenance (B3a) touches no device and owes
   none, deliver (A10) and the core's adapter gates (A7b) owe it.

The artifact's `pins_hash` is `core.pins.pins_hash(root)`; a gate refuses to
write evidence without `<root>/pins.yaml` (exit 2, and rule 5 applies).

### Asking before the GPU is used

The owner's rule on a shared host (2026-11-19): the human approves a bounded
SERIES of GPU passes, and is asked again when it ends. `touches_device`
in `gates.yaml` answers, for every gate, "does running it execute anything
that may open the GPU?": `always` (preflight: it reads the unmasked device
report and runs a probe kernel), `adapter` (the gate runs the project's own
code -- `tests`, `reference`, `bench`, `delivery_isolated`, `selftest` -- which
for a GPU library may open the card: treated as `always` unless the run is
CPU-only, under `cpu_only_env`), or `never` (it only reads files). When
`scope.yaml` says `machine.shared: true` (the field is required; an
incomplete scope stops the controller first) the controller stops BEFORE the
first gate that touches the device with exit 20, action `judgement`, question
`use_gpu_on_shared_host` (RESERVED: in `--autonomous` mode the agent never
answers it, exit 1), naming the gate and the target, unless a SERIES covers it
(`core.loop.gpu_series`). On `machine.shared: false` (a dedicated host) the
same stop and the same series hold for every device gate that refuses to run
unapproved -- preflight (`always`), the bench, `delivery_isolated` (unapproved it
binds no card, so it would check the delivery on no device), an `adapter` gate whose card's
target carries a `run_wrapper` (`gpu_series.asks_approval`): the controller
and the gate agree, an approved series is applied and counted there too, and
the agent never needs `--gpu-approved`; a gate that runs unapproved there (an
adapter gate of a target with no `run_wrapper`) is run unasked. The person's
own `--gpu-approved` (controller or replay) runs the gate whatever the series
says, and a live series that covers it is applied and counted too, so the
gate runs inside a counted pass and `delivery_isolated` sees the peers the
series names; with none covering, nothing is counted and no peer is bound. An unknown
gate or an unreadable target profile asks. The stop prints the series asked for -- the target,
the gates that touch the card in a pass, proposed bounds (5 passes, 60
minutes; the human's to change), the freeze -- and the command the human runs:

    python3.10 -I CORE/bin/aec core.loop.gpu_series approve --target T \
        --gates reference,tests --max-passes 5 --minutes 60 --decided-by NAME

The approval is a decision-log record (`evidence/autonomous_decisions.jsonl`;
`decided_by` is self-declared, as everywhere in the log) carrying the target,
the device's UUID (read by the target layer when the human approves), the
gate list, `max_passes`, `expires_at` and the freeze commit. Each controller
pass that runs a device gate under it consumes ONE pass, recorded in
`evidence/gpu_series_passes.jsonl` with the pass number and the recipe_hash;
a pass prints which approval and pass covered it, and what changed. The
series ENDS -- the controller stops and asks again -- at `max_passes`, at
expiry, when the target, the device or the gate list differs from the
approval, or when a new freeze exists. A change of the patch series does not
end it. What does not relax: before every pass and every device gate the
card's processes are read, and a FOREIGN process stops the series at once
(never signalled, never waited out); a host where they cannot be read gets no
series; CPU-only runs need no approval and consume none. `core.reproduce
replay` asks and accepts the same way, and spends the PROJECT's series: a
replay in a clone of the project's work tree (the handoff replay, `git clone
PROJECT REPLAY`) is judged, and its pass counted, in the project's own
`evidence/gpu_series_passes.jsonl`, never in the clone's copy, so a pass is
spent once and the project's `show` sees it (`core.reproduce.series_home`,
followed back through clones of clones); a clone whose freeze is not the
project's spends none, and its stop names the project to approve in
(`--root`). A clone of the project's shared remote, or a remote pass's bundle
clone, is its own project, as before: its pass is counted in itself. The
controller's own `--gpu-approved` still covers ONE device gate, and
`--gpu-approved` on a gate stays the per-invocation marker the controller
passes down. Said plainly: the agent can pass that flag, or write a decision
line, itself -- this is a stop and a record, not an enforcement; the record
is what lets the human see afterwards that the card was used, under which
approval.

**The person's own card asks nothing** (D1, 2026-12-14). On `machine.shared:
false` every card gate of the port loop, at every delegation level and port
level, runs with no series and no question when the HOST's own-card claim
names the card for this run's person (`core.own_card`). The claim is one line
in `/etc/amd-enablement/own_cards`, a file root writes:

    own-card GPU-3b0e1119eaef27ea user=maxim peers=0000:10:00.0

The person writes it once per host with the one command
`core.own_card.install_command` builds (it replaces the file; where another
person claims a card on the same host too, root edits the file instead):

    printf '%s\n' 'own-card GPU-3b0e1119eaef27ea user=maxim peers=0000:10:00.0' \
        | sudo install -D -m 644 -o root -g root /dev/stdin /etc/amd-enablement/own_cards

`python3.10 -I CORE/bin/aec core.own_card check --root PROJECT --device-uuid U
[--peers PCI,...]` prints it for the card, filled in, when no claim covers it.

It is read with the trust root's checks and fails closed: absent, empty,
unreadable, a line that does not parse (the whole file is refused), a file
or a directory above it that the running uid owns or can write, a group- or
world-writable one, a link, a run as root or inside a user namespace -- each
means no claim, and the series are asked as before. `user=` binds the claim
to one person (this run's person is the owner of the running core, and the
project must be theirs): another user of the host gets the series. `peers=`
names the PCI addresses `delivery_isolated` may see beside the card, as a
series' `--peers` does. `machine.own_local_card` in `scope.yaml` is only a
mirror of this claim, written by `core.scope propose`, and no gate reads it:
the agent writes that file. `propose` runs on no GPU yes, so it reads the
card only in the gates' order -- no refusal, not shared, a claim for this
run's person -- and anywhere else reads none and writes the mirror false.
The hygiene stays: before each gate the card must read as the claimed
UUID with no foreign KFD process, and the card is read again when the gate
ends -- a foreign holder then, or a card that cannot be read, makes the result
`void`, class `harness` (`card_foreign_holder`), never a pass or a fail, and
the gate is rerun once in the pass (then exit 1; the next pass runs it
again). The end read comes before anything that ends the pass: a run that
spends the budget (exit 3) or whose budget core.state cannot record (exit 4)
is read at its end all the same, its void written, and then that stop is
returned, with no rerun. What the two reads do not see: a process that opened and closed the
card wholly inside the run, and a use of the card that opens no KFD process
(graphics through the render node alone). The bench's own sampler covers its
repeats. `python3.10 -I CORE/bin/aec core.own_card check --root PROJECT`
says whether a claim covers the card here, and why not.

**The card mask is cooperative, not isolation.** A common gate (selftest)
is judged against the series of the card it runs on, and run with
`ROCR_VISIBLE_DEVICES` set to that card's UUID (never an index) and the index
variables removed (`core.loop.gpu_series.common_mask_env`); a per-target
gate gets the same from its target's run wrapper. That is the ENVIRONMENT
only: a child that resets `ROCR_VISIBLE_DEVICES`, or opens `/dev/kfd` or
`/dev/dri` itself, sees every card. What catches a stray use of another card
is the series' foreign-holder check before each device gate and the
sampler's holders during the run. Real confinement - a sandboxed GPU run
that binds only that card's device nodes - is not built.

**An exit 1 the environment caused.** A target computation that exits 1 is
the port's result (class port, a patch request) unless `core.run_env` finds
its cause in the environment: the runtime found no device, the card was lost
or reset, an out-of-memory while another process held the card, another
holder on the card, or escaped processes (read from the run's output against
one closed list of signatures, and from the sampler's telemetry). The
reference gate then writes class env, reason `run-env`, `env_cause` named;
the bench makes that repeat's exit 1 a void, env, not a port problem - only
the exit 1 gives way: a wrong result or a timeout in the same repeat stays the
port's, and holders that could not be read are no evidence of another
process. The loop stops for the human: no patch fixes these. Said plainly:
the output is the computation's own, so a port could print a signature; that
buys a stop for the human, never a green.

**Which scope says "shared".** After a freeze, `machine.shared` is read only
from a `scope.yaml` whose bytes are the ones the freeze hashed
(`scope_hash`), and those same bytes are parsed
(`core.loop.gpu_series.device_policy`). A scope that differs -- edited,
committed or not, replaced by a link, unreadable, or a freeze that records no
`scope_hash` -- refuses EVERY device gate by name, reason_code
`scope_changed_since_freeze`, in the controller and in replay, under
`--gpu-approved` and under a series alike, until the scope is restored or a
new freeze records it; the other gates run. The freeze itself must hold when
the decision is made (`core.frozen.assert_frozen`, through
`core.verdict.check_freeze`): a freeze artifact rewritten after its commit --
a forged `scope_hash` -- or a working copy that differs from HEAD's refuses
every device gate the same way, reason_code `freeze_not_verified`, without
resting on a later gate's preamble. Before a freeze the live scope is read. Either way only the boolean `false` is "not shared": a missing,
unreadable or unset value reads as shared.

**The ceiling and the log's shape.** One series is at most 20 passes and 24
hours (`MAX_PASSES`, `MAX_MINUTES` in `core.loop.gpu_series`; the owner can
lift them there): `approve` refuses above it, the stop's text says so, and a
decision-log line above it, written by hand, covers nothing -- nor does one
whose `at` lies after the moment of the check (so moving `at` up to just
before a far expiry gains nothing: with `at` in the past and the lifetime
within 24 hours, the expiry is within 24 hours of now). The agent's own
name is matched in any spelling -- `ai`, `AI`, ` ai`, or an empty
`decided_by` -- by `core.loop.autonomy.record` and by every reader of the
log, so none of them approves a reserved question. A line of the decision log
or of `gpu_series_passes.jsonl` that is valid JSON but not an object is no
line any core wrote: while one is there no series is trusted, the stop names
the line, and `core.loop.gpu_series show` lists it (a line that does not
parse at all, a torn last write, is skipped).

**The same-user limits, stated.** Two things the record cannot stop, because
the agent runs as the same user as the human's command: (S2) `decided_by` is
self-declared, so an agent can record a series under any human's name -- the
log shows that it was recorded, not who recorded it; and (S4) the pass count
lives in `evidence/gpu_series_passes.jsonl`, so truncating or deleting it
resets the count of every series. Both show in git, since evidence/ is
tracked; what stands against them is the human reading the log and the
remote verification pass on a machine the agent does not control.

### The autonomy switch, and the agents' LLM spend

**The switch** (`core.autonomy`, the owner's decisions of 2026-11-19 and 2026-12-02) is the person's delegation level: `full` (a), `partial` (b) or `control` (c, the default). What each level leaves to the agent is one table, `core.delegation.GATES`, rendered in [delegation.md](delegation.md). A controller run that names no mode answers the DELEGABLE judgements itself at `full` and `partial`, and hands every judgement to the human at `control`. `auto` and `hitl`, the two modes before 2026-12-02, are aliases of `partial` and `control`: on the command line, in the file and in old log lines.
- **How it is set.** `python3.10 -I CORE/bin/aec core.autonomy set --mode full|partial|control --decided-by NAME`, with the person's own answer and name (the agent may record an answer the person gave in chat; where signing applies, only the person's key makes it count). An alias is recorded as its level. That records a `set_autonomy_mode` line in the decision log, and that question is reserved, so the agent's name in any spelling is refused. It also writes `.aec/autonomy.yaml`, which is not frozen.
- **When it holds.** The controller runs under the switch only when the file and the last decision line agree, and were set by a human. Anything else stops the run (exit `2`), naming why: a hand edit of the file, a line by the agent, or one without the other.
- **The flags.** `--autonomous` (`partial`) or `--hitl` (`control`) names the mode for one run.
- **What it records.** Every run states its mode on stderr and appends it to `evidence/autonomy_runs.jsonl`. `core.verdict` reports the modes behind its evidence, and the switch now, in `autonomy` and its headline. It is reported, never a cell.
- **What `full` and `partial` do not change.** Every RESERVED question (`core.loop.autonomy`) stays the human's, and an approved GPU series still covers its passes. Where signing is enforced, a signed `full` or `partial` lapses after 24 hours, as `auto` did.
- **What `full` adds, outside the controller.** `core.scope confirm --delegated` confirms PROVISIONAL values in the person's place, only the technical fields of the allowlist `core.delegation.AGENT_MAY` (every other field is `PERSON_ONLY`); and on a shared host an announcement (`core.loop.gpu_announce`) left unanswered 30 minutes covers its passes, run alongside other work, never signalling it. Only the person's `answer_gpu_announcement` with `force` (reserved, signed) unlocks stopping the pids it names. `core.decisions effects` judges each announced pass by the same rule.
- **The limit.** It is the same-user limit of every decision log: a process of the same user can write a matching line and file under a human's name. The flip is deliberate and visible in git, not enforced.

**`budgets.llm_spend`** in `scope.yaml` is a number of USD, or the literal string `unlimited`: the human's decision that the agents' LLM spend is not capped. `null` is unanswered, and the freeze refuses it. **Nothing in the core enforces either value today.** A cap is set by the human on the LLM key's workspace. The verdict states the answer, for example "LLM spend: not capped (the human's decision)".

### The person's attention count

**What it counts** (`core.attention`, D3 of the attention-budget audit,
docs/audits/2026-12-14-attention-budget.md, section 6): every action a port
asked of the person, one command typed or one answer given, read from what
the core records and never from the agent's own account. Each line of
`evidence/autonomous_decisions.jsonl` decided by a person is one command (a
re-pin and its refreeze, written together under one name and one reason by
`repin-and-refreeze`, are one); the log is read as the audit reads it
(`core.decisions.read_log`). The person's standing decision to follow core
main (`core.follow_core decide`, "follow" or "stop") is one command when it
is made, and a re-pin the agent makes under it (`core.follow_core repin`) is
none: it is listed, not counted, when its two lines carry the decision's
name and the mark of the decision in force where the log records it
(`under standing decision <at>: `, `core.follow_core.under`), the decision
line read as `core.follow_core` reads it (`standing_line`). Every other
re-pin counts: the person's own, one after a "stop", one under the mark of a
decision no longer in force or by another name. Each source text of the person's answers in
`scope.yaml` is one answer given: one reply that answers the batch and says
"yes" to the defaults item is one action when its answers are recorded under
one source text, as `playbooks/onboarding.md` says to record them. A field
answered with no source counts alone: the count errs high, never low. The
delegation level the person chose is listed apart and not counted (each
budget of section 6 is for a level).

**Where it is printed.** The controller prints it when its ladder ends
green, on stderr (`controller: person actions: N -- within the budget of
B`, then each action, numbered), and
`python3.10 -I CORE/bin/aec core.attention show --root PROJECT` prints the
same, exit `0` within the budget, `1` over it, `2` when the count cannot be
read (a rewritten decision log, a scope that is not YAML): never a `0` it
cannot vouch for. The core checks the budget of level `full`: at most 2 on
the person's own card (`machine.shared: false` and the host's own-card
claim, `core.own_card`), plus 1 per series off it, plus 1 per re-pin
counted, plus 1 per standing decision line (section 6 allows "1 command per
re-pin"; under the decision that command is the decision itself, so
following core main never costs more than re-pinning by hand). A re-pin under
the decision raises nothing: only a counted action raises the budget, so
nothing the agent does makes room for another action. At
`partial` and `control` it prints section 6's row and checks nothing.

**What it does not see.** A command that records nothing (a run with
`--gpu-approved`), host setup made once per host (the own-card claim), and an
answer the agent did not record, or recorded under a source of its own. The
summary lists each action so the person can see what is missing. The count
runs from onboarding (L1); a count since the previous milestone is P9's
(plan 2026-12-11-port-levels-l2-l3).

### What protects gates.yaml

The registry is read from the core the controller runs from -- in a project,
the pinned `.core/`. Today that copy is verified only at `code_sha` time and
by the launcher's refusal of files the core does not ship; a duplicate key in
the YAML is a load error, never last-wins. Verifying the copy against a
trusted checkout before every controller start (`core.frozen verify-core`)
arrives with A6c1.

### CPU-only runs

The reference must be computed without the GPU, and that must be checkable
from the process list. On this host merely starting Open MPI opens `/dev/kfd`
(hwloc's OpenCL component loads the AMD runtime), so a CPU-only program shows
up as a holder of the shared card. The environment that prevents it is data
from the stack layer: `providers.cpu_only_env` in `gates.yaml`
(`amd.host_profile.cpu_only_env()`, e.g. `{"HWLOC_COMPONENTS": "-opencl,-gl"}`).
The core applies it to `reference build` and to every adapter call the
contract marks as CPU-only, AFTER the adapter's own environment is composed,
so an adapter cannot unset it; it never applies it to a device run. When no
provider is registered (a toy project, another stack) nothing is added, and
the payload says `cpu_only_env: "none"`.

A controller started with `--cpu-only` passes the flag to every gate, but it
drops the GPU question only for a gate that APPLIES it: an `adapter` gate
whose module runs the project's code under `cpu_only_env` with no run
wrapper (`core.loop.gates.APPLIES_CPU_ONLY`, today `core.loop.adapter_gate`:
`tests` and `reference`). Every other gate that would touch the card --
`always` gates, and `adapter` gates that refuse the flag (bench) or do not
act on it (`delivery_isolated`, `selftest`'s own cases) -- is never started
under `--cpu-only`: it is reported not verified, named, and the run exits 1.
A gate's module joins the list only when it applies `cpu_only_env` itself.

### Run directories and the run wrapper

Gates of kind `adapter` (`tests`, `reference`) are the core's own generic
gate, `core.loop.adapter_gate`: it runs the named project adapter (see above)
and judges its document with `core.adapters`.

- Each runs in its own directory, `work/runs/<target>/<gate>/`: the
  adapter's output, the wrapper's `telemetry.json`, logs. `run.json` and
  `telemetry.json` left by an earlier run are removed before the run.
- `tests`: `test_runner --target T --out <dir>/test_run.json`.
  `reference`: `reference run --target T --out <dir>/measured.json`, judged
  by `core.reference.judge` against the frozen `refs/expected.json` (section
  2); out of tolerance is class `port`. A wrapped run that exits 125 is the
  wrapper's own failure (class `env`, never port, never a pass); on timeout
  the wrapper's process group gets TERM, then KILL.
- After an adapter run that exited 0 -- and only then -- the gate writes
  `<dir>/run.json` atomically: `{"target", "recipe_hash", "pins_hash",
  "started", "ended"}` (ISO 8601 UTC). The provenance gate reads the
  `reference` gate's: it is `void`, class `harness`, when `run.json` is
  absent, names another target, or its `recipe_hash` or `pins_hash` is not
  the current one.
- A target profile may carry `run_wrapper`: an argv prefix the adapter's
  `run` (and the test runner) runs under, the way a GPU sampler wraps the
  computation it observes. Only the whole list elements `{python}` (the
  controller's interpreter), `{aec}` (the launcher of the core it runs from,
  so a core-module wrapper starts as `{python} -I {aec} <module>`), `{target}`
  and `{telemetry}`
  (`<dir>/telemetry.json`) are substituted; nothing inside a longer string,
  no other placeholder, no shell. The wrapper's exit code is the wrapped
  command's; a sampling failure is recorded in `telemetry.json` (unusable,
  so provenance is `void`), never as a changed exit code, and the process
  group the sampler started is recorded there too. A profile without
  `run_wrapper` is not sampled and its `telemetry.json` is never touched.

## The bench: timing the target computation

The `bench` gate (per target, `core.bench`) times your reference adapter's
`run` verb, the same call as for the `reference` gate, K times
(`project.yaml` `bench.repeats`, default 5, at least 4). It does not count
toward the correctness verdict: the verdict reports its
`payload.measurements` and never fails on them. It runs only when the
target's `reference` cell is green and current for the same recipe. Otherwise
it exits 2 and names the cell.

It touches the device, so it runs only with the human's `--gpu-approved`.
**One `--gpu-approved` covers the whole set of K runs on the card**, so the
gate's stop message states that size: "this is K runs of the reference case
on <device>, about <estimate>". The human approves the set knowing how big it
is.

- **The time is the core's.** It runs on a monotonic clock, from the start of
  your adapter until its whole process session has exited: the program has
  ended and its result is on disk at `--out`. The clock does not stop when
  `--out` first appears. Work you do after writing the result is timed, and
  so is a child you leave running in the session. A descendant that leaves the
  session (`setsid`, a double fork) is reported and voids the repeat. It is
  never signalled. If your library prints a solver-only time, put it in the
  document as `solver_seconds`. It is recorded as your claim and is never the
  measure.
- **Every repeat is judged** against `refs/`, the same way the reference gate
  judges a result. One wrong or missing result fails the bench (class `port`):
  a fast wrong answer is not a measurement.
- **Every repeat is bound to the device's work.** It runs under the target's
  `run_wrapper` with telemetry of its own, and the target layer judges that
  telemetry by the provenance gate's rules (`repeat_provenance`). A repeat
  whose provenance is not a pass voids the measurement: no GPU signal for
  the run's own processes, a foreign holder, or unusable telemetry. A target
  with no `run_wrapper` cannot be benched. What this does not catch is a
  port that uses the GPU for something and still returns the frozen answer.
  The selftest's `out_of_tolerance` case and the remote reproduction are the
  defences against that.
- **The first run is kept apart**, because a JIT or kernel cache makes it
  slower. The measure is the median of the later runs, given with their min,
  max and spread.
- If the card had **another holder** during any repeat, the bench is `void`
  (class `env`).

`python3.10 -I CORE/bin/aec core.bench compare A B` compares two bench
artifacts, for example the raw port and the optimised one. It refuses unless
both are passing benches with the same target, device UUID, input hash and
frozen reference. A refusal names the side whose target its project does not
declare. It prints both distributions and the ratio of medians B/A with the
spreads beside it, and says so in words when the difference lies inside the
spread. A regression is printed as one, never rounded away. With fewer than 3
later runs on either side, it prints the numbers, says the sets are too small
to compare, and claims neither faster nor slower.

The comparison is raw port against optimised port on the same device. A
timing from a development host never compares with one from the Instinct
card. A cross-platform comparison (another vendor's card) is deferred.

**The CPU reference's timing (the PoC's comparison 1).** The gate
`bench_cpu_reference` (`core.bench`) times your reference adapter's
`run-cpu --target T --out FILE` verb: it runs the CPU reference and writes a
`reference_measured.v1` document, like `run`. Build nothing inside `run-cpu`: the
whole program is timed, so a build there is timed with it. Build the CPU
reference beforehand, with your build adapter, and let `run-cpu` only run it. It uses the same rules: the
core's clock over the whole program, K repeats, each result judged against
the frozen `refs/`, the first run kept apart. No card is used and no
`--gpu-approved` is asked. The stack's CPU-only environment hides the device,
and `--cpu-only` is accepted. Declare what the CPU may use in `project.yaml`:

```yaml
bench:
  cpu_reference:
    env: {OMP_NUM_THREADS: "8"}   # set for every run-cpu call, and recorded
    mpi_ranks: 1                   # how many ranks your adapter starts; recorded
    as: "the library as it ships, run as its docs say"   # the scope's answer
```

Without it the gate exits 2 and runs nothing: a CPU-against-GPU ratio means
nothing without what the CPU was allowed to use. The artifact also records
the CPU model, the logical and usable CPU counts, and the machine (sha256 of
`/etc/machine-id`). `compare` pairs a CPU reference timing with a port timing
only from the same machine, the same target and the same frozen reference,
and it prints the CPU configuration and the card beside the ratio. A CPU time
from one host against a card time from another is refused in words.

## The selftest: what your project gives it

The selftest gate (`core.selftest`, task A9) checks that this project's gates
go red when they should. `project.yaml` lists, under `selftest.cases`, one
case for each of the four mandatory kinds, each naming the gate that must
fail:

| kind | gate | what the project supplies |
|---|---|---|
| `cpu_only` | `provenance` | the `reference` and `provenance` gates; the reference gate's `--cpu-only` run (A7b) |
| `out_of_tolerance` | `reference` | a frozen `refs/expected.json` (`reference_expected.v1`) |
| `weakening` | `weakening` | `selftest/<case id>.patch`, a committed patch that weakens a test |
| `tampered_reference` | `reference_freeze` | a frozen, committed, pushed `refs/` |

A missing kind, a case that names another gate for its kind, an unknown kind,
or an id given twice is exit 2.

Each case runs in its own clone at `work/selftest/<case id>/project`. The
weakening case commits its patch there as the selftest's own act, with git's
plumbing (`write-tree`, `commit-tree`, `update-ref`), which runs no hook: the
project's pre-commit hook would refuse exactly that patch, and the case is
that the gate behind it refuses it too. No hook is disabled - no `hooksPath`,
no `--no-verify`: the hooks stay installed and enabled in the clone (every
gate's preamble requires them) and in the project. A targets directory inside
the project is handed to the clone's gates as the same path inside the clone.
A clone carries what git tracks, plus `pins.yaml`, `budgets.yaml`, `scope.yaml`,
`core.lock`, `.core/` and the hooks - not `work/`. What a gate run needs from
`work/` (a dependency your adapters build once, such as a library under
`work/deps/`) you declare in `project.yaml` as `selftest.carry`, a list of
paths under `work/`: each is COPIED into every clone (never a link, never
rebuilt there). A path with `..`, `work/` itself, `work/selftest/`, or one
that is a link or leaves `work/` is refused; inside a carried directory every
link must be relative and hold no `..` (so it points only into its own
directory or below), and a special file is refused. Every entry is checked
before any is copied, and the copy never follows a link: it opens every
directory and file with `O_NOFOLLOW` relative to its parent's descriptor and
checks each link's target as it copies it, so a link swapped in while the
copy runs makes it fail; a refusal leaves nothing of `carry` in the clone. Each case
gets a full copy (the size of `carry` times the cases). Without it, a case whose
adapter needs that dependency reads "could not run" and is not verified. A
declared path that does not exist is never skipped: the selftest stops, class
`harness`, exit 2, naming the path and, when it lies in a gate's run directory
(`work/runs/<target>/<gate>/`), that gate. A `carry` path in the run directory of a
gate the ladder runs after `selftest` is refused from `project.yaml` alone, before
any case runs, whatever `work/` holds: a clean clone would not have it, and the
project would pass on a stale copy. The real
`refs/` and `evidence/` are hashed before and after the run, and any change
fails the gate. Where it can, a case first shows the gate green on the
untouched clone and only then red, so a gate that is always red never passes
the selftest.

A case is CAUGHT when its gate refuses to certify for the injected reason:
exit 1, an artifact whose status is not pass (fail, or void as that gate
defines it), and a `payload.reason_code` from the kind's closed set
(`core.selftest.EXPECTED_CODES`). For cpu_only that is amd.provenance's
`never_held_card` or `no_gpu_signal`: provenance judges a run that never used
the card void, and that is the refusal wanted. Every gate's non-pass carries a
`reason_code` beside its text. The frozen preamble gives its own
(`sums_mismatch` among `core.frozen.REASON_CODES`); the judge's
`outside_tolerance` is derived from its problem text until it gives one; the
weakening gate gives `weakening_found` (a rule matched) or
`test_surface_touched` (the series changes the fenced test surface in a way no
rule names, escalated to a human, never pass) itself, and either catches the
weakening case: both are the gate refusing to pass a weakened test, and a
test surface with no rule forms (example inputs, expected outputs) can only
give the second. A weakening patch that touches no fenced file, which the gate
passes, is not caught: the case is `green`, a gate that passed what it must
refuse. A
crash, an exit 2, or a non-pass with another code is not caught.

Limits. The weakening patch is written by the project, which means by the
agent. Only the green control guards against a vacuous patch. out_of_tolerance
moves one metric. It tests the edge: at 0.5x the tolerance the judge must say
green, and at 1.5x and at a gross push it must say red. A zero tolerance gets
only the gross push. cpu_only has no green control. Its wrapper queries the
shared card's driver, so the selftest gate is `touches_device: adapter`.

A case whose gate is not in the core yet, or whose control is not green, is
neither red nor a pass. It makes the gate `skipped`, which the verdict renders
as `not_verified`, with the missing gate or the reason named. A gate left
green fails the selftest (class `port`).

### Why the remote's default branch, and not any ref

`assert_frozen_at(..., at=...)` (the reference judge) asks whether the freeze
is pushed. It trusts ONE branch of the remote: `branch=` when the caller names
it, else the remote's default branch, `refs/remotes/<remote>/HEAD`. "Any ref of
the remote that contains the freeze" would let a freeze pushed to a throwaway
side branch count as anchored, where nobody reviews it and a force-push
erases it. The default branch is the one the person reviews and protects.
A clone records it; a project made by `git init` plus push (as
`core.init_project` makes them) does not, so `core.frozen freeze` ends with
`git remote set-head <remote> <branch>` after the push line, and the problem a
gate gives without it names that exact command. There is no fallback.

## The weakening gate and the test surface

`project.yaml` declares `test_surface`: globs, relative to each component's
source tree (as a patch names its paths), for everything that decides what
is tested and what counts as passing -- test sources, conftest and runner
configuration, the build files' test lists, comparison scripts and their
thresholds, reference inputs and input decks, expected-value files. The
template lists the common ones (`core.weakening.surface.DEFAULT_SURFACE`).
`**` spans directories; `*` and `?` stay within one. A NEW file matching a
glob touches the surface; a rename is judged on both names (`rename from`/`to`
and `rename old`/`new`, both of which `git apply` reads); a test file the
detector recognises by name, an unreadable header and an irregular path
(`//`, `.`, `..`, a leading `/`) are always in it. The key is protected by
the freeze. `core.scope check` lists a missing or empty surface.

A build file a glob matches (`CMakeLists.txt`, `*.cmake`, `Makefile`, `*.mk`,
`pyproject.toml`, `setup.cfg`) is judged by its CHANGED LINES, against its text
at the component's pinned commit (`core.weakening.buildfile`): a changed line
is in the surface when it holds test, expected, reference, toleran or
threshold in any word, or check anywhere but in `git checkout` (`make check`,
`check_all`, `CHECK_ARGS`, `distcheck`) -- in a CMake line, one of CMake's
configure probes in its own place is set aside first: the command the line
calls (`check_language(HIP)`), the module `include()` loads
(`include(CheckLanguage)`), the mode `message()` starts with
(`message(CHECK_START ..)`); `buildfile.PROBE_PLACE` -- and only where the
parser too sees that probe's command start on the line, by a name no function
or macro of the file redefines (`CMakeView.probe_lines`; a probe's text opening
an argument line of another call stops). A name (a target, a directory, a
file's stem) holding check is a test name, a probe's too --,
names a path in the surface, is or lies in a test-defining construct or the guard of a block
around one, or sets or tests a variable a test construct of the same file
reads; a touched entry then carries `why`, the lines and the rule each met.
A build search path, a language or a dependency pin passes. In doubt the
whole file is the surface: its pinned text cannot be read without a fetch, a
hunk does not apply exactly, a rename, delete, binary or whole-file rewrite,
a line ending in a carriage return, a build file under a test directory. Pure test configuration (`pytest.ini`,
`tox.ini`, `conftest.py`, `CTestTestfile.cmake`) stays whole. What this
cannot see is stated in `core.weakening.surface`.

The gate (`core.weakening.run`) judges the whole patch series, in apply
order, and writes `evidence/weakening__common.json` on every exit:

| outcome | status / class | exit | `payload.reason_code` |
|---|---|---|---|
| nothing in the surface touched | pass / none | 0 | `surface_untouched` |
| the surface touched, every change in it approved | pass / none | 0 | `surface_change_approved` |
| a weakening rule matches | fail / port | 1 | `weakening_found` |
| the surface touched otherwise | escalated / hitl | 1 | `test_surface_touched` |
| no surface declared | escalated / hitl | 1 | `no_test_surface` |
| the gate could not evaluate | fail / harness | 2 | `harness_error`, `project_unreadable`, `gate_not_declared`, `bad_invocation` |
| the preamble refused (the freeze, hooks, core copy, targets) | fail / env | 1 | from `core.frozen.REASON_CODES` |

`test_surface_touched` is a STOP for a human, not a port red. The verdict
reads the cell not_verified ("test surface changed: a human decides"); the
controller hands off with exit 20 and the reserved question
`approve_test_surface_change`, showing `payload.surface_diff` and
`payload.surface_sha256`.

An approval covers surface CHANGES, not a series. Each touched entry
carries `change_sha256`, over the file's paths and its diff as `git apply`
reads it, each field length-prefixed: the hunks' context, removed and added
lines, and any line before the first hunk (a mode, a rename) but the
`diff --git`, `---` and `+++` lines and, when the file has hunks, the
`index` line. A hunk line ending in a carriage return keeps it (`git apply`
writes it into the file): a carriage return added or removed is a change,
with its own key, and the person sees it. Line numbers and the hunk heading
are out, so a change moved by an edit elsewhere, or carried into another
patch or a re-ordered series, keeps its key; the same edit among other
context lines (in another test, say) is another change, but the same edit
among the same context lines at another place has the same key. So a key
is approved only where its place is known: a touched entry with hunks
carries `lines`, the line each hunk lands at in the file before its patch,
when the old lines of every hunk (context and removed) occur exactly once in
the file as the series leaves it before that patch -- its text at the
component's pinned commit (`buildfile.base_reader`) with the series' earlier
hunks applied, or no text at all for a new file (`git apply` creates a file
only where none is) -- where `git apply` looks for them (a hunk at line 0 or 1
only at the start, one with no trailing context only at the end). Otherwise
it carries `unplaced`, saying why: the lines occur more than once, they are
not found, or the file's text before the patch is not known (no pinned
commit read, a file the parser could not read, or one an earlier patch left
unknown: a binary, a file changed outside the surface, a hunk not placed).
A file with no hunk (a binary) keeps its `index` line, all that names its
content; a file the parser could not read is keyed over every line as read.
A change whose key recurs in one series (the same edit made twice), or that
is not placed, is never approved by its key: such a series passes only on an
approval of that exact series, which the approve command records for it; the
stop and the command name each such change and why. A decision-log record (`core.loop.autonomy.record`) answering
`approve changes sha256:<change_sha256> ...`, `decided_by` not `ai`,
approves the changes it names. The gate passes when every touched entry is
approved, whatever series it came in; the pass carries `payload.approved`
(by: the names that approved them, at: the latest, the series hash, and
`changes`: each entry with its patch, file, key, by and at) and the verdict
lists it under `approved_surface_changes`. Short of that it stops with
`payload.surface_diff` holding only the changes no approval names, and
`payload.already_approved` listing the rest with who approved each: only a
new or altered change asks again. `payload.surface_sha256` still covers,
each field length-prefixed, for each touched file, everything ahead of its
patch in the series, the patch name, the path and the full diff text; it
names the series the person approves from. An answer recorded before change
keys, `approve sha256:<surface_sha256>`, is still read and passes exactly
that series. The person records an approval with `aec core.weakening
approve --root R --sha256 S --decided-by NAME --rationale TEXT`
(core/weakening/approve.py), the one line the gate, the commit hook and the
controller print on stderr with R and S filled in and `YOUR-NAME` and
`WHY YOU ACCEPT IT` in place of the person's name and reason. It judges the
series again, with the gate's own function over the working tree
(`run.judgement`) and the hook's over the index
(`tripwire.staged_judgement`); it refuses a hash that is neither, a series
a rule matches, the placeholders, a control character and the agent's
name, prints the touched files no approval names yet, the line each change
lands at (or why it is not placed) and their changed lines (bounded), and
one line for each already approved, and records
`approve changes` naming the keys of the changes not yet approved, through
`core.loop.autonomy.record`, signed where the host's trust root requires
it. When every change is already approved it records nothing, exit 1. A
project whose pinned core predates change keys reads only the series
answers: it re-pins to read these. Lines and files it does not show are counted, with the
patch files that hold them. Which core runs is one rule, by host, in
`core/trusted_core.py`, shared by every person-only stop. Where the host
has a trust root (a signature is required), or the core that would run is
owned by, or writable by, a uid other than the one running the command
(the separate agent user), the stop prints no command to paste, but three
lines, apart: the command to type, the arguments to paste after it, and
where a trusted core comes from (a checkout at core.lock's commit, outside
the project). The command is one of these four, typed by the person as
written here, never pasted:

    python3.10 -I "${AEC_TRUSTED_CORE:?}"/bin/aec core.weakening approve
    python3.10 -I "${AEC_TRUSTED_CORE:?}"/bin/aec core.frozen decide-reference
    python3.10 -I "${AEC_TRUSTED_CORE:?}"/bin/aec core.init_project repin-and-refreeze
    python3.10 -I "${AEC_TRUSTED_CORE:?}"/bin/aec core.follow_core decide

The last two are printed by `core.follow_core check` (r346). The re-pin of
a frozen project to core main runs from the person's own checkout pulled to
main, which no path the printer knows names: it is always the command to
type, and its third line names main's commit, not core.lock's.

The person's shell fills in their own checkout of the core, set once in
their profile; unset, the shell refuses the command and runs nothing. What
the stop prints is judged for the uid that will paste, the session's login
uid (sudo and su keep it), not the printer's: the agent prints it, and a
core the agent owns would look safe to the agent. A session with no login
uid (a system service, cron, a container) can only judge for its own uid,
and says so: a line it prints ready to paste starts
`AEC_JUDGED_FOR=<uid>`, and a person of another uid who runs it is refused
with that uid named and `AEC_TRUSTED_CORE` as the fix (the marker words
the refusal and decides nothing). Every refusal here is the running
core's, so it holds only when that core is honest. On a host where the
agent runs as a uid of its own, everything printed for the person is text
that uid controls: the gate runs from the project's `.core/`, and the
commit hook from a HEAD the agent commits. The protection there is a rule
for the person, not a check. Never paste a command: a pasted command can
hold a sign that looks like the one you expect and is another (a
full-width `}` for `}`), and no reading by eye tells them apart. Type one
of the two commands above, and after it, on the same line, paste only the
arguments the stop printed, when all three hold: (1) you copied them from
the terminal that shows the stop, never from a message or a file: a
terminal acts on a control character and does not show it, so a copy of
what it shows holds none; (2) your shell has bracketed paste on (bash 5.1
and later by default: `bind -v | grep bracketed-paste` says `on`), so
nothing you paste runs before you press Enter, and a pasted control
character shows as `^` and a letter; without it, a pasted control
character such as Ctrl-O runs the line, and what follows it, while you
paste; (3) before you press Enter, the arguments on your line hold no `$`,
no backtick, no backslash, no `!`, no `^`, none of `; & | < > ( )`, and no
second line. These are the signs by which the shell runs, substitutes or
redirects anything (`$(...)` and `<(...)` run commands, a backslash joins
the next line, `!` expands history); each is ASCII and looks like itself,
and a sign that only looks like one of them, or shows nothing, is only a
letter of an argument, which the command checks. Then put your name and
your reason in place of the placeholders. The arguments an honest core
prints pass: paths are quoted in single quotes; a project path that holds a barred sign makes them fail, closed:
type them yourself then. Run from an honest core, the command then refuses
a core another uid can change and, where a signature is required, any core
that is not a git checkout of its own outside the project, since a pinned
`.core/` is code the agent can edit. Where the agent and the
person share one uid and there is no trust root, the line names the core
that judged, ready to paste on that host alone: the agent could append
an unsigned approval itself there, so a trusted core would protect
nothing and only cost the person a setup. The line is never written into the artifact (its paths
are the host's), and a hash that is not 64 lowercase hex digits prints a
shell comment in its place: the person pastes it, and the agent can write
the artifact the controller reads it from. `decided_by` is
self-declared: the log records who said they decided, it does not
authenticate them. On one uid the pasted line runs the pinned core, which
the agent can edit, in the person's shell with what that shell holds (an
ssh-agent socket, a sudo ticket, a shell outside the sandbox): `--help`
and the README (section f) say to paste it where the shell holds none of
them, or with the person's own checkout's `bin/aec`.

A rule hit stays `weakening_found` whatever was approved. No route exists
yet for a human to accept a change that matches a rule (the quarantine
record is not built). The pre-commit hook runs the same judgement on the
STAGED series, fenced by the union of HEAD's and the index's
`test_surface`, whenever the series or project.yaml is staged.

Not seen, stated: anything outside the globs passes. A data file or a
helper the tests read that the project did not list (`data/values.json`,
`lib/check_utils.py`) can be changed by a patch and the gate says pass;
the freeze command prints the surface with that sentence, so the person can
add such files before the first patch. Equally unseen: a patch OUTSIDE the
surface that defeats a test -- a product-code branch that detects the test
and returns the expected value. The selftest's out_of_tolerance case and
the remote reproduction are the defences.

**Narrowing the surface across two commits** (recorded at the owner's
request, OWNER, 2026-11-19). The scenario: commit one removes a glob from
`test_surface` in project.yaml; commit two weakens a test that is now
outside it. The pre-commit hook judges each commit by itself, so on its own
it would not see the two together. What catches it: after a freeze the gate
and the hook judge against the FROZEN surface -- `test_surface` as it stood
in the freeze commit's project.yaml, read from git
(`core.weakening.surface.frozen_surface`) -- united with the current one, so
narrowing after the freeze fences nothing less and the weakening is caught by
the gate at once (and by the hook at the second commit); widening is
honoured. The narrowed project.yaml is in addition a protected change
(`test_surface`) that the verdict shows. Before any freeze nothing binds the
surface: it is the project's to write, and it becomes binding when the person
sees it printed by the freeze command.

A rewrite of history that drops BOTH the freeze artifact and
`refs/SHA256SUMS` (a squash to a fresh root) leaves no freeze for the hook
to read, so the hook falls back to the current surface. It is not a pass:
the gate's preamble refuses the project as `not_frozen`, and the remote
refuses the non-fast-forward push of a freeze's history (the pre-push hook
and a remote that refuses force-pushes). A history that keeps either one is
still a freeze, and the hook refuses what it cannot read.

Every artifact the gate's own evaluation writes carries a
`payload.reason_code` from `core.weakening.run.REASON_CODES` -- a pass too
(`surface_untouched`, or `surface_change_approved`); any other code is
refused when the artifact is built. A refusal by the gate PREAMBLE, before
the gate evaluates anything, is the preamble's env artifact and carries a
code from `core.frozen.REASON_CODES` instead (`not_frozen`, `not_pushed`,
...). An internal failure is said in a fixed phrase naming a 0600 log under
`work/logs/`; the exception text never reaches evidence.

## Credentials: masked everywhere, alarmed where they would be ours

Two separate guards (core.secrets, core.redact):

- **Masking** (`redact.text`, which every gate's `first_errors` and kept lines
  go through): a credential-named value anywhere in a line -- `KEY=value`,
  `KEY: value`, a flag `--password VALUE`, quoted or escaped -- and every
  known token shape (GitHub, Anthropic, AWS, Slack, `Bearer`) is replaced by a
  fixed marker; the key stays, the value never shows. It applies everywhere,
  with no exemption.
- **The alarm** (`secrets.leaked_names`: the tripwire on a commit, the remote
  bundle's history scan) refuses. It is FULL -- an inline `KEY=value` anywhere
  in a line, a JSON string's included -- on what the CORE writes or captures:
  `evidence/`, `tests/fixtures/captured/`, `intake/` (first_errors, logs,
  captures). On any other blob -- a library's source and its whole history --
  it takes the line-start forms and the token SHAPES only. That is a decision,
  not a gap: the libraries ported are public open-source code whose history is
  already published, so a literal in it (`password = "test"` in a fixture)
  carries no secret of ours that a bundle could leak; and history can never be
  renamed, so an alarm on such a literal would refuse that library's bundle for
  ever -- the worse failure. A real token, by its shape, is still refused there.
  Bare `pass` is not a credential name (it is the core's own word for a green
  result, `"pass": 3` in its passes log); a key ending in `_pass`, `-pass` or
  `.pass` is. The environment's exact `PWD` and `OLDPWD` holding a path, and a
  `*pass` key holding a plain number, are no alarm -- masked all the same.

## Port levels: profile, forecast, try, milestone, runtime

A port climbs L1 (complete and verified), L2 (tuning that changes nothing of
the program's logic: launch configuration and `__launch_bounds__`, env and
runtime settings, compiler flags, the library choice through build, link or
runtime configuration) and L3 (any code change the frozen reference judge
passes within its tolerances: kernel bodies, fusion across kernels, data
layout, host pipeline work, algorithmic restructuring, a library call swapped
in source; the owner, 2026-12-15: "L3 is not to be narrowed"). `core/levels.py` reads the
records; the design is `docs/superpowers/specs/2026-12-09-port-levels-l2-l3-design.md`.

- **`profile.v1`** (`evidence/profiles/`): one run under rocprofv3. `wall_s`
  is the same run's wall without the profiler, as the bench times it, so the
  profiler's own start-up and tear-down are in no part. That wall is split
  into own kernels, library, copies, init/compile and the CPU rest, summing
  to `wall_s` within 1%. A count the tool did not give is `null` with its
  reason under `missing`, never 0. A reference run of several HIP programs
  (RTM's seven cases) is one profile over all of them: each process writes
  its own files (rocprofv3 `-o` with `%pid%`), the passes merge them, each
  program's init is its own, and `tool.processes` records how many processes
  each pass profiled. The reference adapter must never wrap its program in a
  profiler of its own when `ROCP_TOOL_LIBRARIES` or `ROCPROF_OUTPUT_PATH` is
  set: the outer pass is the profile, and an inner rocprofv3 moves the
  program's records where the pass never reads them (`amd/rocprof.py`).
- **`forecast.v1`** (`evidence/forecasts/<level>.json`): the pre-registered
  bound for L2 or L3, committed before the level's first try and never edited.
  `upper_bound` is capped by the Amdahl bound; point guess and range lie under
  it. A rule decision is go iff `upper_bound >= threshold`, the scope's
  `optimization.go_threshold` for the level; the point guess never decides.
  Under `optimization.attempt: always` the level is tried whatever the
  decision says, and the forecast is calibration. `core.forecast make`
  computes it under forecast rule 2 (`core.forecast.RULE_VERSION`): the
  forecast says `rule_version: 2` and lists each addressable part with its
  basis in `amdahl.parts`. The Amdahl time is own kernels, library and
  init/compile at L2, and own kernels, copies and CPU-side work at L3: the
  widened L3 of 2026-12-15 counts copies and CPU-side work as host pipeline
  work (overlap of copy and compute can hide a copy behind compute, async I/O
  can hide CPU work). Library and init/compile stay outside the L3 time, so
  the bound stays finite. At L3 each hot own kernel
  (share >= 5%) saves at most `time_s * (1 - 1/ratio)`, never below 0, where
  ratio is actual bytes over the compulsory bytes of the stated formula
  (plain arithmetic only); copies and CPU-side work save in full, and a saving
  that meets or passes the wall time leaves the Amdahl bound. With no ratio,
  no copies and no CPU-side work, L3 is a no-go, "no traffic signal". A
  forecast without `rule_version` was made under rule 1 (L3 time own kernels
  only; no ratio at all was a no-go). Under `attempt: by_forecast` rule 1's
  narrow bound and its "no traffic signal" no-go could block a widened L3
  that would pay; rule 2 removes that. A rule-1 forecast is read back under
  rule 1 and never edited, `register` takes only rule 2, and a rule-1 no-go
  skips no level. `core.forecast register` writes it once, before any try, and
  `show` reads it only as committed. Under `attempt: by_forecast` at
  delegation level control, register needs the person's signed `level_go`
  (`core.forecast approve`, reserved), which then decides
  (`decided_by: person`).
- **`try.v1`** (`evidence/tries/<level>/<n>.json`): one candidate change. It
  is judged by the reference gate, then timed by an interleaved A/B on one
  card (`core.bench.run_ab`: one discarded warm-up a side, then A B A B ...);
  kept iff `gain > max(0.02, 2 * max(cv_a, cv_b))` with at least 7 runs a side
  (`core.bench.keep_decision`; gain and CV over the medians and the sample
  standard deviation). On two identical normal distributions (mean 1.0, CV
  0.04 and 0.08, 1,000,000 tries a CV, `random.Random(20261214 + 1000*K +
  round(100*CV))`) it falsely keeps about 0.4% of tries at K=5 (0.385-0.456%
  across the two CVs), 0.1% at K=7 (0.083-0.105%) and 0.009% at K=10
  (0.0083-0.0095%); over 40 tries at least one false keep is about 15%, 4%
  and 0.4%. So 7 is the floor; `bench.repeats` may go higher. A try
  records both distributions (`a_s`, `b_s`), and `core.levels` recomputes
  medians, CVs, gain and the decision from them on every read: a suspect keep
  is re-checked at close, never taken from its own summary. A summary number
  the runs do not give is refused, and so is any number in `ab` that is not
  finite (Python's json reads NaN and Infinity). `ab.order` lists the timed
  runs as they ran, A B A B ... from A, one A for each time in `a_s` and one B
  for each in `b_s`: it is `run_ab`'s order without its two warm-up entries
  (and without a last run that left no time); any other order is refused.
  A series `run_ab` stopped at a red or void run (a warm-up included) is
  still recorded, not kept, with `why` red-repeat or void-repeat and the runs
  that ran, perhaps none: each of `median_a`, `median_b`, `cv_a`, `cv_b` and
  `gain` is null exactly where `keep_decision` gives none, and `threshold` is
  null iff a CV is. A stopped series (`why` red-repeat, void-repeat or
  too-few-runs, and only then) names the run it ended at in `stopped_at`:
  its place among all of `run_ab`'s runs from 1, the two warm-ups counted,
  its side, whether it was a warm-up, and its cause (red, void,
  too-few-runs); `core.levels` refuses one that is not at the end of
  `ab.order`. `ab` is null only for an accuracy red (`why: accuracy`),
  the one try never timed. `forecast_sha256` names the forecast it ran under.
  On the person's own card `core.milestone try` reads the card again once
  its runs have ended (`gpu_series.own_card_exit`): a foreign holder then
  voids the try, which is not recorded.
- **`portfolio.v1`** (`evidence/portfolios/L3.json`): the agent's L3 ideas,
  written once by `core.portfolio register` after the forecast and before
  any trial or try, and counted only as committed. Each idea cites a value
  of the forecast's profile (`why.field`) and forecasts its own
  whole-program `ceiling`, at least 1 and at most the forecast's
  `upper_bound`. At least `optimization.portfolio.min_ideas` (5, never
  under 3) ideas over at least `min_kinds` (3, never under 3) kinds; a file
  naming another optimiser's runs is refused.
- **`portfolio-trial.v1`** (`evidence/portfolio-trials/L3/<id>.json`): one
  rough trial of one idea, once: the try's trees and gates, then
  `core.bench.run_ab` over the whole program at `trial_repeats` (3, the
  floor `TRIAL_MIN_REPEATS`) a side. `measure` is always `whole-program`
  and no kernel is timed. It survives when the gain exceeds `max(2%, 2 x
  the larger CV)`; a survivor is a candidate, never a keep. `why` is one of
  survived, below-noise, slower, too-few-runs, red-repeat, void-repeat,
  build, accuracy, timeout. The trials spend the portfolio's own budget
  (`total_hours`, at most a quarter of `optimization.budget.L3.hours`),
  apart from the level's tries; a committed trial deleted or edited is
  refused, so its time is never given back.
- **`portfolio-select.v1`** (`evidence/portfolio-select/L3.json`): the
  survivors by whole-program speed-up (a tie: the higher ceiling), the
  first `select` (3, at least 2), once every idea has its trial or the
  budget is spent; the rest with why.
- **`portfolio-stack.v1`** (`evidence/portfolio-stack/L3.json`): the
  level's kept patches set aside (A) against the series (B) at the try's
  repeats, beside the product of the kept tries' own speed-ups. A report:
  it decides nothing, and a later stack replaces it.
- **`milestone.v1`** (`evidence/milestones/<level>.json`, tag `level/<level>`):
  `status: closed` is a measured level, a 0% included; `status: not_attempted`
  is a level skipped on a no-go forecast under `attempt: by_forecast`. It has
  no time, no profile and no measured speed-up, cites its forecast and is never
  a 0%. `core.levels.closed` counts it only under a forecast
  `core.forecast.registered` accepts (committed in HEAD, made by the rule
  under the scope's `go_threshold` or decided by a counted `level_go`, with
  `registered_at`) of the current forecast rule (a no-go of an earlier rule
  skips no level), whose last change is a strict ancestor of every commit that
  touched the level's tries directory, a try deleted since included. The tag, `commit` and `runtime_sha256` rebuild the level outside the
  pipeline (the trial kit's HL(L2), HL(L3)). Levels close in order: a
  milestone above an open level is reported by `core.levels.gaps` and never
  counted. A milestone file that is present but malformed raises; it is never
  read as an open level.
- **`runtime.v1`** (`patches/runtime.yaml`): the env and device flags a level
  kept, each with a note. `run.env` reaches the frozen judging adapter, and a
  runtime compile (hipRTC, comgr) finds its toolchain through the same paths a
  build does, so `build.env` and `run.env` refuse the same names: the trial
  kits' set (card mask, loader, shell, profiler hooks), runtime-compile
  options, the toolchain and its flags (CC, CXX, HIPCXX, LD, AR, CMAKE_*, CCC_*, ROCM_*,
  HIP_PATH, HIP_CLANG*, LLVM_*, CLANG*, *FLAGS, *COMPILER_LAUNCHER, ...) and every search path (a name containing PATH, or DIR,
  ROOT, HOME, PREFIX or FILE as an underscore part), held once in
  `core.levels` and mirrored in the schema. The one path kept is a library
  cache (CACHE as a name part, e.g. `ROCFFT_RTC_CACHE_PATH`), and only as
  `work/...` relative to the project root: inside the project's work dir.
  Tuning families (HSA_*, HIP_* that are not paths, AMD_*, GPU_*, ROCFFT_*,
  ROCBLAS_*, MIOPEN_*, OMP_*) stay open. `build.device_flags` is an allowlist
  of shapes. `core.levels.runtime_problems`
  checks a document against the schema and the same rules in code.
- **`patches/runtime.yaml` applied and counted** (`core.runtime`). The file is
  delivered with the series and is not frozen: the adapters stay frozen and
  read it through the core, and changing it needs no re-freeze. It is counted:
  `core.tree.project_recipe_hash` folds `sha256(runtime.yaml)` in after the
  components when the file exists, so evidence made under one runtime is
  stale (`not_verified`, stale recipe_hash) under another; a project without
  the file keeps its hash byte for byte. A link, a directory or a special file
  at the path is refused, never read as "no runtime". A gate reads the file
  ONCE (`core.runtime.snapshot`): the recipe hash it records, the check and
  every environment of that run come from those bytes, so a change on disk
  while it runs reaches none of them. Over the rules above,
  `run.env` is an ALLOWLIST: a name starts with a tuning family
  (`core.runtime.RUN_ENV_FAMILIES`: `HSA_`, `HIP_`, `AMD_`, `GPU_`, `ROCFFT_`,
  `ROCBLAS_`, `HIPBLASLT_`, `HIPFFT_`, `ROCRAND_`, `ROCSPARSE_`, `ROCSOLVER_`,
  `MIOPEN_`, `OMP_`, `GOMP_`), holds no part of `RUN_ENV_REFUSED_PART` (a path,
  directory, file, library, tool, device or target selection, log, dump,
  compile options, cache, config), and has a value that is a word, a number or
  a short list of them (`RUN_ENV_VALUE`: no `/`, at most 256 characters); any
  other name refuses the whole file. The tests and reference gates and the
  device bench apply `run.env` over the inherited environment; the core then
  resets the tool locations (`core.runtime.TOOL_VARS`: PATH, ROCM_PATH,
  HIP_PATH and the like) to its own, puts the CPU-only environment over all of
  it, and the run wrapper sets the device mask last. The one cache variable,
  `ROCFFT_RTC_CACHE_PATH` (`CACHE_VARS`), never takes the file's value: it
  names a file in a fresh, empty directory the core makes for the try (one
  per gate run, one for all K bench repeats), checked by realpath, owner and
  mode 0700 before use and removed after. A refused file is a harness artifact
  with `reason_code: runtime_refused`, and nothing runs. The CPU reference
  bench (`bench_cpu_reference`) does not read the file: its CPU configuration
  is the one `project.yaml` declares.

**Target performance facts.** A target profile may carry `perf`
(`contracts/target.schema.json`): compute units, peak bandwidth, LDS per CU,
VGPRs per SIMD, SGPRs per wave, wave sizes, matrix unit, L2 and Infinity
Cache. Each fact is `{value, unit, source}`. The source names the capture file
and line, or the AMD document, section and URL; arithmetic says so. The
device-reported facts of a profile are cross-checked against its rocminfo
capture by `tests/unit/check_targets.py`. Adding `perf` changes the profile's
hash, so a project re-pinned onto it sees `target_profiles_hash` changed until
its next freeze.

## Rules for the schemas in this directory

- JSON Schema draft 7, self-contained: no `$ref` (the validator would fetch it
  over the network).
- `schema_version` is pinned by `const`; a new shape is a new version.
- `additionalProperties: false` everywhere: an unknown field is an error, not
  a silent extra.

## The delivery gates and your adapters

`core.deliver` supplies two gates. `delivery_structure` (common) builds the
delivery -- each component at its pinned commit with the patch series, no
`.git` -- and fails on any trace of the core, the project or the tools that
built the core (the markers are listed in `core/deliver.py`), naming file and
line. `delivery_isolated` (per target) copies the delivery, your `adapters/`
and `refs/` to a fresh directory outside the project and the core, creates a
venv there and runs, with `PYTHONPATH` and every `AEC_` variable unset:

```
build install --prefix VENV --target T
test_runner --target T --out FILE
reference run --target T --out FILE
```

The cwd is the delivery copy, which holds each component at `./<component>/`:
in this run `install` installs from there, it does not materialise. A
`{tree:<component>}` element is handed as that component's path inside the
copy, as every other gate hands its tree; a placeholder the core cannot fill
is class harness (the gate's exit 2), never port. An adapter
declared as `python...` runs under the venv's `python -I`; a path under
`adapters/` points at the copy. Under `-I` the script's own directory is NOT
on `sys.path` (nor is the cwd, nor PYTHONPATH), while the loop's gates run
your adapter without it. Write for the stricter one: an adapter that works
under `-I` (no sibling `import`; load a helper by its path, or ship it as a
package) works in both. What `reference run` measured (`reference_measured.v1`)
is judged by the core, `core.reference.judge`, against `refs/expected.json`
frozen at the project's HEAD -- as the `reference` gate judges it; no
`compare` verb is called. Green iff the test run and that judgement are
green. A build that does not install, or a red result, is class `port`; a
freeze that does not hold, so nothing can be judged, is class `env`. A
symlink that is absolute or leads out of the delivery, `adapters/` or `refs/`
fails both delivery gates, named by its path.

Your adapters get an allow-listed environment there (locale, terminal, time
zone, GPU masking -- no tokens, no agent socket, no package-index settings), a
fresh `HOME` and `TMPDIR` inside the run directory, and a timeout per call
(`budgets.yaml`: `delivery: {adapter_timeout_s: N}`, default 300 s). Their
raw stderr is kept in the project's `work/logs/`, never in the evidence.
When the run fails, or an adapter breaks off (a crash, a timeout), the
`*.log` files it left in its run directory -- each case's `run.log`, say;
not those under its `venv/`, not the unchanged copy of one of your files,
and never through a link -- are kept there too, before the directory is
removed, as `delivery_isolated__<T>.run-NN.log`: at most 32, each cut to
1 MiB (its head and its tail, where a crash's cause is, with a marker
between), its first line saying where it was. The evidence names them in
`payload.run_logs` (`kept`: paths relative to the project root;
`not_kept`: how many more there were), and so do a failing run's problems,
or the gate's stderr when an adapter broke off. A passing run keeps none,
and each run removes those of the run before.

They run in a **sandbox** (bwrap, taken from `/usr/bin` or `/bin`, never from
`PATH`). The sandbox is built from an empty root: only the system programs
and libraries, the loader's files and the user and group names are visible,
read-only (`SANDBOX_BINDS` in `core/deliver.py`). Nothing from `/run`, `/var`,
`/home`, `/root`, `/mnt`, `/media` or `/srv` exists there, so the sandbox has
no host socket, no user's home and no project. `/tmp`, `/dev/shm`, `/dev` and
`/proc` are private, and the network is not shared. Install from the delivery
copy: an install that needs an index fails.

`project.yaml` holds the human's setting:

```yaml
delivery:
  require_sandbox: true   # the default: no usable sandbox is exit 2, never a weaker pass
  sandbox: true           # false runs path-only; allowed only with require_sandbox false
```

The artifact carries `payload.isolation`:

- `sandboxed`: the adapters ran without the project or the core on their
  filesystem, and without the network. The payload's `isolation_detail.bwrap`
  names the bwrap binary's path and sha256.
- `path-only`: the delivery ran from a separate directory, in a fresh venv,
  with nothing of the project or the core on its import path, but they stayed
  readable at their absolute paths. **The verdict renders a path-only pass
  `not_verified`, never green.**

GPU device access inside the sandbox is **unverified**: this gate binds no
device node yet. The first live sandboxed GPU run is a later step that needs
the owner's approval. Until core.reference is wired in, the comparison is
still your reference adapter's `compare` on the copied `refs/`; the artifact
states this in `reference_judged_by`. The remote verification pass, on a
machine where the project never existed, is the strong form of this check.

### What `delivery_structure`'s scan of imports and copies cannot see

The scan is static. It reads each Python source's syntax tree once (imports,
`import_module` / `__import__` / `run_module` with a constant name, an argv
list with `-m` and a constant), a text net over the rest, and compares every
file with the core's own files, byte for byte and, for Python, with comments
and whitespace ignored. Archives (by name or by content) are opened one level
deep. It does NOT see, and does not claim to:

- a copy of our code that is renamed, reordered, split across files or
  otherwise rewritten;
- an import through an alias (`im = importlib.import_module; im("co" + "re")`),
  `getattr(importlib, ...)`, `functools.partial` or a `lambda` around
  importlib, or any module name computed at run time;
- `runpy.run_path` on a file path, or `-m` whose module comes from a shell
  variable or another indirection;
- a Python file past `MAX_PARSE_BYTES`, or past the scan's
  `PARSE_TIME_BOUND_SECONDS`: it is listed and text-scanned, not parsed.

`delivery_isolated`, which runs the port where our core is not importable,
is the defence for all of these; the remote verification pass, on a machine
where the core never existed, is the strong one.

## Target roles: development or acceptance

A target profile says `role: development` or `role: acceptance`
(`contracts/target.schema.json`). Fail closed: only an explicit
`role: acceptance` is an acceptance target; a missing or unknown role, or a
profile that cannot be read, is development. The core's own development card
profile under `amd/targets/` is `development`. `role: acceptance` is valid
only for an arch the core holds as AMD Instinct (the provider
`acceptance_arches`, `amd/instinct.py`, each entry checked against LLVM's and
ROCm's published tables and cited there); `core.project validate` (and so the
freeze) refuses any other by name, and the verdict reads it as development.
The list is extended only by a change to the core, never by a project
profile; with no such provider no target can be an acceptance target. The
rule that a project profile may not claim acceptance for an arch the core
marks development stays as a second line, with its own message. `amd.capture_target` takes
the role as `--role`, the human's word, never a guess.

The verdict's `origin.roles` names each target's role. Exit `0` needs an
acceptance target among the FULLY verified targets, produced on its declared
arch; whatever `allow_not_verified` says, a verdict whose fully verified
targets are all development is `origin.kind` `development_target`, a working
claim, exit `5`, said as "development target: a working claim, not the result
that counts". The headline names the development targets with the same
words, and a project with no acceptance target says so ("no acceptance
target: ..."). The freeze prints each target with its arch and role for the
person whose approval it is. The role is part of the profile, whose hash the
freeze records and protects (`target_profiles_hash`): a role changed after the
freeze leaves the target's cells not verified until a new freeze.

The limit, stated: before the freeze the profiles are files the agent writes,
so an agent can write an Instinct arch's profile as `acceptance` for a card
it does not have; the defences are the person reading what the freeze prints,
and the remote reproduction on that card.

## What the freeze binds, and what it does not yet

`core.frozen freeze` records the reference (refs/, SHA256SUMS), the budgets,
the scope, the target profiles and their directory, the core commit, and
project.yaml key by key. A protected adapter's hash covers its command, every
project file its argv names, and the whole adapters/ tree. A change after the
freeze is reported by every gate in `payload.run.changed_since_freeze`;
`core.frozen.protected(name)` says which ones hold the verdict not_verified.

What the freeze binds is what a fresh clone carries. refs/, adapters/ and
selftest/ (`core.frozen.FROZEN_DIRS`) hold only files git tracks: the freeze
refuses a file there that git ignores or does not track, naming it (an
untracked, not ignored file under refs/ is the freeze's own commit to make),
and after the freeze such a file stops every gate (class env, `reason_code`
`untracked_in_frozen_dir`) rather than letting it run with it. Python imports
a cached `.pyc` whose header matches its source's mtime and size, so bytecode
is kept out on two lines. Every adapter process the core starts (`core.adapters.run`, the bench's
timed runs, the delivery's isolated run) has its bytecode cache in a fresh
directory of that run: `PYTHONDONTWRITEBYTECODE=1` and `PYTHONPYCACHEPREFIX`
in its environment, and `-B -X pycache_prefix=...` after a python
interpreter (or after `env python...`), which hold under `-I` too. A launcher the
flags do not reach (a shell shim, pypy) gets the environment only, and a run that
leaves bytecode under adapters/ or selftest/ is void at once (class env,
`untracked_in_frozen_dir`). And bytecode is refused outright under adapters/ and selftest/: any
`__pycache__/` directory, at any depth, and any `*.pyc` or `*.pyo`, tracked or
not, at the freeze and in every gate's preamble (env,
`untracked_in_frozen_dir`), named: "delete it; core-run adapters never create
one". A hand run of an adapter leaves one; delete it before the gate runs.
The residual, stated: an adapter that execs another interpreter with `-I` can
still read bytecode from a directory outside adapters/ and selftest/ (a module
it imports from the library's tree, say), which the freeze does not cover;
the defence there is the remote reproduction. The target profiles' directory is recorded as `{kind, path}`
(`core.evidence.write.stated_targets_dir`), the same in every clone; a freeze
made before that recorded a path string and is compared as one.

Not yet bound (audit H3b, a follow-up row): code a protected adapter runs
through `-c`, `sh -c` or a `-m` module outside adapters/, a program named
outside the project, and a link under adapters/ that resolves outside the
project. The freeze command says so in its closing text; until that row
lands they are reviewed by hand.

## Re-pinning a project's core

`.core/` and `core.lock` change only by a re-pin, and a re-pin is the person's
decision. Run both commands from a git checkout of the core:

    python3.10 -I <core checkout>/bin/aec core.init_project repin --project <project>
    python3.10 -I <core checkout>/bin/aec core.init_project approve-repin --project <project> --decided-by <name>

`repin` replaces `.core/` with the core's pinned set and rewrites `core.lock`.
The person reviews the change, and `approve-repin` records the reserved
decision `change_pinned_core` for exactly that pin: `core.lock`'s commit and
its files sha256, in `evidence/autonomous_decisions.jsonl`. The tripwire then
lets exactly that commit through, and only when the staged `.core/` hashes to
the staged `core.lock`. Any other staged change to the pinned core is
refused, approved or not. `decided_by` is self-declared, as for every
reserved decision, and "ai" never counts. A re-pin after a freeze costs a new
freeze. The tripwire that judges the commit is the one in HEAD's pinned core,
so a project pinned to a core older than this route cannot commit its first
re-pin this way. That is the person's decision too; the agent never skips the
hook.

For a frozen project, `core.init_project repin-and-refreeze --project P
[--stage] --decided-by NAME --rationale TEXT [--renew-series]`
(core.repin_refreeze) makes the same decisions as one command of the
person's, on a staged pin. Without the person's standing decision the agent
never stages one in a frozen project (r346: a staged pin stops every gate
until the re-freeze). With `--stage`, once preflight holds and before step
1, the command stages the core checkout it runs from (core.init_project
repin). It refuses `--stage` when a pin is already staged, when it does not
run from a git checkout of the core, or when that checkout is HEAD's pin. A
failure in step 1 leaves the staged pin in place and prints the two git
commands that put HEAD's pin back. The steps:

1. `staged_pin` verifies the pin, as approve-repin does.
2. It records `change_pinned_core` for exactly that pin.
3. It commits `.core`, `core.lock` and the log through the project's hooks.
4. It records `refreeze_reference` for the current freeze's `refs_commit` and
   `sums_sha256`.
5. It runs `freeze --refreeze`.
6. With `--renew-series`, it records one `use_gpu_on_shared_host` series per
   live series, through `gpu_series.approve`, under the new freeze.

Each decision is recorded only once what it binds exists. Nothing is approved
ahead for a commit not yet made. The command records nothing before step 2
when:

- no pin is staged (the worktree `core.lock` names HEAD's commit). The
  refusal names what is missing: the re-freeze, only the re-freeze while
  `refreeze_reference` is open, or the series;
- `decided_by` is the agent's, or the printed placeholder (`YOUR NAME`,
  `NAME`, `<you>`). `core.loop.autonomy.record`, the one writer of the log,
  refuses the placeholder for every reserved decision;
- the project's `.git` is another user's. The command is for same-user
  projects only. With `core.agent_user`, the decisions are recorded one by one,
  and the agent commits and re-freezes;
- the freeze history does not hold;
- `--renew-series` finds no live series by `why_not`.

Every precondition of the re-freeze is checked before step 4, so a recorded
`refreeze_reference` is used at once rather than left open. The checks:

- `refs/` byte-identical to the current freeze: in HEAD as at its
  `refs_commit`, nothing uncommitted, and `SHA256SUMS` the frozen bytes
  covering every file;
- no protected field changed since the freeze;
- with the core's own profiles, the running checkout's `amd/targets` the
  pinned copy's;
- every check `freeze_command` makes.

A miss stops it after step 3 with exit 1, and the person reviews first.

A fault inside a step stops the command: an error exits 2 and ^C exits 130.
It still prints the closing report. From step 4 on, the report says whether
`refreeze_reference` is left OPEN. The command finds that from the freeze
history and the log; it never assumes it. The report then names the commands
that finish the move: put back a freeze artifact the failed freeze left
written, re-freeze (with the freeze's `--targets-dir`), then the series.

## Verifying a project's core copy

A project carries its own copy of the core in `.core/` and names its source in
`core.lock` (`commit`, `tree`, a manifest). The agent can rewrite both, so
neither proves anything about the other. Only the core's own repository can.

    python3.10 -I <trusted core checkout>/bin/aec core.frozen verify-core --project <project root>

Run it from a core checkout the agent does not control (the human's, the
remote verification pass, the handoff). It re-derives the manifest from
`git archive <core.lock commit>` in that checkout's repository and compares it
file for file with `<project>/.core/`. It never reads core.lock's manifest.

It trusts no anchor it has not checked. First the project's repository: any
replacement object, graft, alternate or other substitution, and nothing is
read. Then, when the project's HISTORY holds a freeze (its artifact or
`refs/SHA256SUMS` was ever committed), the freeze itself (`assert_frozen`),
and the core commit is the one recorded by the commit that ADDED the freeze
artifact, never whatever HEAD holds. A freeze that was made but does not hold
now -- deleted, rewritten, not pushed -- is UNANCHORED, exit 1. "verified
against <commit> (no freeze anchors it)" is printed only for a project whose
history holds no freeze. The limit, the same as the pre-commit hook's: a
rewrite of history that drops BOTH the artifact and `refs/SHA256SUMS` (a
squash to a fresh root) leaves no freeze to find, and verify-core says
"no freeze anchors it". It is not a pass: every gate's preamble refuses the
project as `not_frozen`, and the remote refuses the non-fast-forward push
of a freeze's history.

| exit | meaning |
|---|---|
| 0 | `.core/` is exactly that commit's tree; prints `verified against <commit>` |
| 1 | it differs (stderr names the first differing file, then the rest), or it is UNANCHORED: the repository's objects are substituted, or a freeze in the history does not hold |
| 2 | the checkout does not contain the commit, or the running core is not a git checkout; nothing is claimed |

Inside a project, gates run from `.core/` itself, which cannot verify itself.
Their artifacts then record `payload.core_copy = "not independently verified"`:
a visible fact, never a pass and never a red.

### What "pushed" rests on

The freeze is "pushed" when its commit is an ancestor of the tracking ref
`refs/remotes/<remote>/<branch>` -- a LOCAL ref: gates use no network. A
process of the same user can move that ref (`git update-ref`), and with a
history rewrite that drops the first freeze the local checks could be
satisfied without the remote ever holding it. The core does not pretend
otherwise. The defences are the anchor the person holds -- the freeze
commit id printed by the freeze command and carried into the handoff,
compared with the remote's own history -- and the remote reproduction,
which fetches from the remote and never from the agent's checkout. A freeze
in the history is never written twice: once its artifact or
`refs/SHA256SUMS` has been committed, `core.frozen freeze` refuses.

## Judging the freeze at a pinned commit

A reader that reads the reference at one commit (the reference judge) asks
whether the freeze holds AT that same commit:

    core.frozen.assert_frozen_at(root, at, *, remote="origin", branch=None) -> (problems, notes)

`at` is a full hex commit id (anything else -- `HEAD`, a branch, a short or
padded id -- is a problem). Every check reads that commit: the artifact and
`refs/` blobs (re-hashed), the history, the patches' order. HEAD is never
consulted. The working tree is compared only when `at` is HEAD's commit;
otherwise `notes` says "working tree not compared". The push is judged
against ONE trusted branch of `remote`: `branch` when given, else the remote's
default branch (`refs/remotes/<remote>/HEAD`, which a clone sets; without it
the push cannot be judged and that is a problem). `remote` and `branch` must
be plain names. Green is `problems == []`. `assert_frozen(root, at=...)`
returns the problems alone.

Every refusal of the gate preamble carries a `reason_code` from
`core.frozen.REASON_CODES`, the most specific first: `sums_mismatch`,
`not_frozen`, `history`, `not_pushed`, `hooks`, `core_copy`, `targets_dir`,
`untracked_in_frozen_dir`, `freeze_env`.

## Reproduce: what the comparison proves, and what it does not

`python3.10 -I CORE/bin/aec core.reproduce compare RECORDED FRESH` compares
two verdict.v2 documents: every decision field, the cells one by one, exit 0
when they agree and 1 naming each difference. `measurements` are not a
decision: a measurement that differs is printed beside the recorded value
("measurements differ") and never changes the exit code, so an independent
re-measurement is always visible. `evidence_dir` is not compared (the path
differs on another host).

The comparison alone proves nothing about who produced an artifact. It says
whether two verdicts agree, not that the fresh one was rendered from
artifacts this replay wrote; an artifact copied from the commit with only its
timestamp changed passes the timestamp window. That binding is the replay's
(task A11b): an artifact counts only when a gate invocation of this replay
printed its path (the gate contract's last stdout line) and it carries the
replay's nonce, which the replay generates and never reads from the project.
The replay runs the gates from the registry, so the timing gate is replayed
too. `replay --cpu-only` means what the controller's `--cpu-only` means:
every gate it starts is handed the flag, and a gate that cannot run CPU-only
(`core.loop.gates.runs_cpu_only`: preflight, an adapter gate that does not
apply `cpu_only_env`) is never started, its cell left not verified and named
("CPU-only, not verified"). A CPU-only verdict so reproduces; a recorded green
cell of such a gate does not.

How the replay keeps the nonce from the project's code, and what it cannot
promise. The nonce reaches each gate on an inherited file descriptor, which
the launcher reads and closes before the gate's module runs. It is never in
an environment, so an adapter cannot read it from its parent's
/proc/<pid>/environ, never in argv and never in a file. Each cell has its
own nonce. Each gate runs in its own session, and everything it started is
ended before the next cell. Residual: an adapter runs as the same user as
its gate. Where ptrace is allowed, or by other same-uid means, it can
still attack that gate, and so forge any cell the gate runs it for:
reference, provenance, delivery or the selftest. So the replay that counts
runs on a machine the agent does not control (the remote verification
pass, B4). A replay on the development host is a rehearsal.

## The AMD gates: what `--gpu-approved` is, and where the tools come from

`amd.preflight` (per target) touches the device: it reads the unmasked
`rocminfo`, builds the wave-size probe with `hipcc` and launches its one
kernel. It does so only when called with `--gpu-approved`; without it, it
writes one artifact (exit 2, class harness, "no GPU approval") and runs
nothing. **`--gpu-approved` is an intent marker, not a guard**: it records
that the human said yes on a shared host, and the controller passes it after
that yes -- but anything that can run the gate, an agent included, can pass
the flag itself. The artifact's `payload.gpu_approved` says it was given, not
that a human gave it.

`hipcc`, `rocminfo` and `rocm-smi` are **resolved from `PATH`**, like `git`.
A program placed earlier on `PATH` under one of those names runs instead, and
could build a "probe" that prints any `device_probe.v1`. So each gate records,
in its artifact's `host_fingerprint.tools`, the resolved path and the sha256
of every such tool it ran -- a planted tool is visible in the record, not
prevented. The probe binary's own sha256 is `payload.probe_binary_sha256`.
