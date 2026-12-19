# Onboarding

The first phase of every enablement project. You settle the scope of the
work with the human in as few round trips as you can: you research and probe
everything you can establish yourself, ask the human only what nobody else
can answer, all at once, and at the end show the full list of decisions for
the human to confirm or correct in one pass. **Do not edit anything else
until the scope is complete**: no install, no adapter, no patch; the one
clone allowed is the read-only one into `PROJECT/work/intake/` (step 3). The
scope is three files of the new project, and the closing command reads all
three: `scope.yaml`, `budgets.yaml` and `pins.yaml`.

**Entry condition:** none. This is the first phase.
**Closing command:** `python3.10 -I CORE/bin/aec core.scope check PROJECT` exits `0`,
where `PROJECT` is the project directory created in step 2.

Run every core command through the core's launcher, `python3.10 -I
CORE/bin/aec MODULE ...`, where `CORE` is the core checkout (once the project
exists, its pinned copy `PROJECT/.core`). Never `python3.10 -m` with the core
on `PYTHONPATH`: run from the project, that imports a `core/` or `yaml.py`
found in the project before the core's own.

**The delegation level decides the shape of this phase.** Step 0 asks it
first, alone: at `partial` the fast onboarding below is the default; at
`control` the full onboarding (step 3, "Full onboarding"); at `full` you
fill the scope yourself and confirm it in the human's place (step 3d). What
each level leaves to you, gate by gate, is one table:
[contracts/delegation.md](../contracts/delegation.md).

**How to ask.** Ask in batches, never one question per message; the one
exception is step 0, which stands alone. Every question to the person is
written in full in your reply text, numbered, each with your proposed
answer. Never only in a UI form, tool dialog or file. If your interface has
a question tool, you may use it AND still write the questions in the reply.
Each question says what you will assume if the human skips it.

## Steps

### 0. Ask the delegation level first, alone `[gate]`

The first question the human gets is this one, and the message that holds
it holds no other question. The block below is its canonical English text.
Put this block to the human in the human's language: translate it
faithfully and completely. Keep the question, the three options in this
order, the labels (a) (b) (c) and every risk note ("risky", "a moderate
risk of errors, depending on the model", "every inaccuracy and doubt"). Do
not shorten, merge, add or recommend anything. Keep the block, translated,
as the whole of the message's question part.

<!-- level question: begin (canonical English) -->
> How fully do you want to delegate decisions to the model?
>
> (a) Full (risky): the AI makes every decision; the human receives only
> the final result.
>
> (b) Partial (a moderate risk of errors, depending on the model): a
> minimal onboarding, plus confirming pushes.
>
> (c) Full control: the full onboarding; every inaccuracy and doubt of the
> model is put to the human interactively.
<!-- level question: end -->

You may add one line on what stays the human's at every level: access
(credentials, machines), money, mail to outside recipients, a push or a
pull request to someone else's repository, and force-stopping GPU jobs.
Nothing else goes into that message.

What you can find out without the human may run before this message or
while you wait for the answer: the licence, the upstream pin, the host
probe (step 1), the web research (step 3a). Every later batch depends on
the answer, as [contracts/delegation.md](../contracts/delegation.md) says:

- **(a) full**: you decide everything the table lets you, and confirm the
  scope in the human's place (step 3d). Pushes go to the project's own
  remote without asking, once `core.delegation own-remote` says it is that
  remote. If the human names no spend cap in the same answer, every cap is
  zero, and only the hardware already at hand is used.
- **(b) partial**: the fast onboarding (at most 3 batches), and every push
  asks.
- **(c) control**: the full interactive onboarding; every doubt goes to the
  human.

With no answer, the level is (c).

Record the answer as the human's, with their name, and the level in the
scope:

    python3.10 -I CORE/bin/aec core.autonomy set --mode full|partial|control --decided-by NAME
    python3.10 -I CORE/bin/aec core.scope set PROJECT autonomy.mode full|partial|control --source "person: NAME, in chat"

Then read it back with `python3.10 -I CORE/bin/aec core.autonomy show`. If
it says UNVERIFIED (you run inside your own sandbox, a user namespace),
say so in the same reply: here `full` and `partial` act as `control` for
every confirmation, and the GPU is hidden; for real delegation and GPU
work the human runs you outside your sandbox, ideally as a dedicated OS
user (docs/QUICKSTART.md, "Running under Codex"). `core.phase` prints the
same warning.

You may run the first command yourself only to record what the human
answered, under their name, never a level they did not say. Where the host
has a trust root (README section 5f) the line counts only signed with the
human's key (`AEC_SIGNING_KEY`), which you never hold: there, tell them the
command to run. The scope can be set once the project exists (step 2).

### 1. Probe the host first

    python3.10 -I CORE/bin/aec core.probe_host --path DIR --tools > PROBE.json

`DIR` is the existing directory the project will be created in (the
`--parent` of step 2); a directory that does not exist is exit `2`. Without
flags the probe reads the ROCm version file and the free disk. `--tools`
runs `hipconfig --version`, `sudo -n true`, `docker --version` and
`podman --version`: read-only, no device opened, so run it without asking.
One side effect: on a host where the user is not a sudoer, `sudo -n true`
may write an entry to the auth log or mail the administrator ("user NOT in
sudoers"). On a host whose administrator would mind, say so to the human
and leave `--tools` out until they agree; `machine.sudo` is then asked.
Keep the JSON it prints: step 3 drafts the machine facts from it. A fact the
probe gives is not asked again.

Two checks stay opt-in:

- `--gpus` queries the GPUs. It opens every card of the host, so run it
  **only after the human said yes** while the host is shared or that is
  unanswered (the shared-host rules below); say that this is why you ask.
- `--remote URL` checks that the project's git remote answers: a network
  call, run once the remote is named. A URL starting with `-` is refused
  (exit `2`).

A section left out is `not_probed`.

- **GPUs** (`gpus`): with status `ok`, list each device with its
  architecture, name, UUID and whether it is `selectable` (an integrated GPU
  usually is not), and use that list when you ask the targets question.
- **A status that is not `ok` is not a "no".** `absent`, `not_available`,
  `not_probed`, `unrecognised` and `timeout` mean the fact **could not be
  established**: `gpus` with `absent`, `not_available` or `not_probed` never
  means "this host has no GPU". Say so, and ask about that fact instead.

### 2. Create the project

The first question is the library and the scenario: which repository, and
which concrete computation of it is to run on AMD. The human's opening
message usually says both; ask only what it leaves out (round trip 1, often
not needed). Then create the project directory; it is where the scope
lives, and creating it is the one edit allowed before the scope is complete:

    python3.10 -I CORE/bin/aec core.init_project NAME --parent DIR

`NAME` is a short lower-case name for the library. It creates
`DIR/NAME-amd-enablement`, called `PROJECT` below: a git repository with no
commit yet, a pinned copy of the core in `.core/`, `scope.yaml` with every
field unanswered, and `.env.template`. Exit `2` means it refused (an
existing directory, a bad name); it says why on stderr. The next phase,
intake, works inside this project and never creates a second one. Write the
library and the scenario with `set` (step 3), source `person`.

### 3. Research, draft, then ask the rest in one batch

**Every value you write carries its source**, with

    python3.10 -I CORE/bin/aec core.scope set PROJECT FIELD VALUE --source SOURCE

`VALUE` is read as YAML (`false`, `12`, `[gfx942]`, a plain string; quote a
string that holds `: `, as in `'["the team: the patch series"]'`). `FIELD`
is a scope field (`correctness.tolerances`) or a budgets cap
(`budgets.yaml:per_project.max_iterations`). `SOURCE` is one of:

| source | when |
|---|---|
| `person: DETAIL` | the human said it (their message, a decision) |
| `repo: FILE` | read in the library's repository |
| `probe: WHICH` | a read-only probe of this host |
| `web: URL ...` | a web page; the URL is required |
| `record: DOCUMENT` | a document the owner wrote (a candidate record) |
| `policy: ...` | the owner's standing policy |
| `default: ...` | a standing default of the core |
| `delegated: ...` | written by `confirm --delegated` at the level `full` (step 3d); never by hand |

Every source but `person` makes the value PROVISIONAL: it is listed in
`provisional:` of `scope.yaml`, and the freeze and the delivery refuse until
the human confirms it. A value the human gave is never overwritten by
anything but the human. A refused `set` (exit `2`) says why and writes
nothing.

**a. Research, before you ask anything else.** From the repository URL or
name alone:

- Resolve the revision (`git ls-remote REPO REVISION`) and clone it,
  read-only, into `PROJECT/work/intake/`.
- **The licence is a check, not a question.** The core ports only
  open-source or permissively licensed code, never client-private code. Read
  the licence from the repository (`LICENSE`, `COPYING`, the package
  metadata) and from the web (the project page, the package index). If it is
  not an OSI-approved open-source or permissive licence, or cannot be
  established, that is a **[blocker]**: stop, tell the human what you found
  and where, and do not go on. Otherwise `set rights.licence` with its
  source.
- Search the web: existing ROCm or HIP ports and forks of the library, its
  test suite and how it is run, the CUDA libraries it uses and their ROCm
  counterparts, the tolerances its own tests use. Every answer taken from
  the web is PROVISIONAL with its URL as the source. Write what settles a
  field (`library.revision`, `library.workload`, `data.sets`,
  `correctness.tolerances`, `correctness.reference_source`,
  `correctness.nvidia_available`) with `set`. Never write a guess: a field
  you could not settle stays open.

**b. Draft the standing defaults.**

    python3.10 -I CORE/bin/aec core.scope draft PROJECT --probe PROBE.json

It fills every field that is still unanswered and has a standing default,
each PROVISIONAL with its source, and never touches a field that holds an
answer:

- the machine facts the probe established (`machine.sudo`,
  `machine.containers`, `machine.network`);
- the confidentiality fields (`confidentiality.external_llm`,
  `confidentiality.rented_machine`, `data.may_leave_host`): true, by the
  policy "open-source/permissive only", since the code is public;
- the delivery: one patch series for all targets, no upstream pull request,
  and no third-party CUDA compatibility layer (the project makes the library
  available on AMD's own stack, so a layer that runs unmodified CUDA on AMD
  is not tried unless the human accepts it);
- the reference (the CPU path), `verification.allow_not_verified` (`[]`,
  with one target), no optimisation, `machine.shared` true (a host is shared
  until the human says it is not), the definition of done, and the 8 caps of
  `budgets.yaml`;
- `optimization.go_threshold` `{L2: 1.05, L3: 1.15}`: a level is go when
  its forecast upper bound (never the point guess) reaches its threshold.

It never drafts `optimization.level` or `optimization.attempt` (no
default), `optimization.budget`
(a money field) or `machine.own_local_card` (no gate reads it; only
`core.scope propose` writes it, as a mirror of the host's own-card claim,
question 4 below, and `set` refuses any source but `person: ...`).

**c. Ask the rest, in one batch** (round trip 2). These are the human's and
no research answers them. At most 5 questions; fewer is better. Ask only
those still open:

1. **The target and how it is reached**: which AMD Instinct card
   (`targets`), and whether it is local, a remote host or rented
   (`verification.mode`); for a rented one, the budget in USD
   (`verification.rental_budget`, `budgets.gpu_credits`).
2. **Spend**: the cap on the agents' LLM spend in USD or `unlimited`
   (`budgets.llm_spend`), and the deadline (`budgets.deadline`). The
   delegation level (`autonomy.mode`) was asked in step 0.
3. **Git and delivery**: where the project repository lives
   (`git.remote`), what the agent may do there (`git.agent_may`, in the
   human's words, for example `commit`, `push branches`; push only if it
   says push), and who receives what at the end (`done.recipients`).
4. **The port level** (`optimization.level`): `L1` a verified port, `L2`
   launch and runtime tuning on top that changes nothing of the program's
   logic, or `L3` as well any code change the frozen reference judge
   passes: kernel bodies, fusion across kernels, data layout, host pipeline
   work and algorithmic restructuring (the owner, 2026-12-15). Put it as
   one item, your proposal of the
   whole answer set (F7 of docs/audits/2026-12-14-attention-budget.md):
   choose the level from the study and run

       python3.10 -I CORE/bin/aec core.scope propose PROJECT --set optimization.level L2 'WHY'

   (no `--set` when the human named the level already). It prints, under
   one question, every level field still open with its value and a
   one-line reason: for `L2` or `L3` also whether every level is attempted
   whatever its forecast says (`optimization.attempt`), the hours and
   attempts each level may take (`optimization.budget`), the go
   thresholds (`optimization.go_threshold`), and per level how its try set
   restarts: `levels.<L>.restart_policy` (`manual`, the default: only the
   human's `core.milestone restart`; or `on_repin`: the human's re-pin of
   the core to a new commit also starts the open level's tries anew) and
   `levels.<L>.max_restarts` (default 2, manual and automatic together).
   The restart policy is the human's only: you never `--set` it, `draft`
   never fills it, and it counts only as the frozen scope holds it. With `L1` only the level is
   proposed: `core.scope check` counts the rest as answered. Put the item
   as it stands. On "yes", run the `accept` command it prints, with the
   human's words quoted: each value is written with the source
   `person: accepted proposal ("WORDS")`. For a value the human changes,
   write theirs with `core.scope set ... --source "person: ..."`, then run
   `accept`: it keeps what the human set.

   The own card is no question in this item but a fact: whether the host's
   own-card claim (`core.own_card`; contracts/README.md, "The person's own
   card asks nothing"), one root-owned line the agent cannot write, names
   this human and the target's card. `propose` runs on no GPU yes, so it
   reads a card only where a claim can count, in the card gates' own
   order: `machine.shared` is false as the human's answer, and a claim
   names this human. Anywhere else it reads no card (no `rocminfo` runs),
   says why, writes the mirror false, and the card gates ask for a GPU
   series on every card. With no claim it prints the
   `core.own_card check --device-uuid U` command, which reads no card:
   the human reads the UUID themselves (rocminfo's `Uuid` line) and that
   command prints the one `sudo` line that writes the claim; give it to
   the human as it stands. With a claim for another card it prints the
   `sudo` line for the card it read. `propose` mirrors the fact into
   `machine.own_local_card`. That field alone lifts nothing: no gate reads
   it, only the claim does. While `targets` is still open no card is read;
   once this batch's answers are written, run `core.scope propose PROJECT`
   again: with the level answers the human's it asks nothing, reads the
   card where a claim counts and refreshes the mirror. That read is a
   short `rocminfo`: run `propose` before any GPU series of the project
   holds the card.

Never ask here what the level leaves to you. The tolerances
(`correctness.tolerances`), the reference (`correctness.reference_source`)
and the workload (`library.workload`) are the gate `initial-choices`;

    python3.10 -I CORE/bin/aec core.delegation cell initial-choices LEVEL

prints who decides it at the level of step 0. Where it prints `agent` (at
`partial` and `full`), it is no question: propose a value from your
research, write it PROVISIONAL with its source, record the choice with
`core.choices add --kind initial-choices`, and put it in the list of step
3d. Where it prints `person` (at `control`), the full onboarding asks it.
Add a 5th question only for a field the table keeps for the human
at this level, that your research could not settle and that blocks the
work; a field that does not block goes into the final list as a proposal
instead.
Write each answer with `--source "person: ..."`.

<!-- defaults item: begin -->
**The defaults item, at `partial` and `full`.** This batch, the first one
after the level, also carries one item: the defaults you proposed for the
human's own fields (every PROVISIONAL value outside `AGENT_MAY`: the caps
of `budgets.yaml`, `budgets.iterations`, `rights.*`, `confidentiality.*`,
`data.may_leave_host`, `delivery.*`, `done.definition`,
`verification.allow_not_verified`, `optimization.*`, `library.revision`,
`autonomy.contact` and the like). They stay the human's at every level;
the item settles them now, in the same round trip, instead of leaving them
for later.

    python3.10 -I CORE/bin/aec core.scope defaults PROJECT

prints the item, its values grouped (caps; rights and licence; what leaves
the host; delivery; done), and records that it was put. Put it to the
human as it is, translated faithfully if they write in another language:

> The defaults below are proposed for your fields; reply 'yes' to confirm
> all, or name the ones to change.

One "yes" confirms them all, by the human: run the `core.scope confirm`
command the item prints, quoting their words in `--source "person: ..."`.
Write each value they change with `set ... --source "person: ..."` first,
then confirm the rest. Never confirm one they did not answer. Record every
answer of one reply (the batch and the item together) under the SAME
source text, their reply quoted once: the count of person actions
(`core.attention`) reads one source text as one answer given, so a reply
split over several texts is counted as several. Not at
`control`: there each value is asked on its own (the full onboarding, and
the list of step 3d), and no defaults item is put. `core.phase` warns
(`[gate]`) at `partial` and `full` while a person-only PROVISIONAL value
remains that the item never named.
<!-- defaults item: end -->

Rules for the answers:

- **Autonomy and the agents' spend are the human's.**
  - `autonomy.mode` in `scope.yaml` records the level of step 0. The switch that a controller run reads is `core.autonomy set --mode full|partial|control`; `auto` and `hitl`, the old names, still mean `partial` and `control`. You record it only with the human's own answer and name (step 0). Where the host has a trust root (README section 5f), the human signs it with their own key (`AEC_SIGNING_KEY`) and decides under their principal; you never hold, ask for or use their key, and an unsigned line you write would not count.
  - `budgets.llm_spend` is a cap in USD, or `unlimited` when the human decides the agents' LLM spend is not capped. Write exactly what they answer. `null` is unanswered.
  - **Never fill a money field yourself, not even with `0`** (`budgets.llm_spend`, `budgets.gpu_credits`, `verification.rental_budget`, `optimization.budget`): `set` and `draft` refuse any source but `person: ...`, and `core.scope check` flags a spend value the human did not give. Until they answer, the field stays open, and open means no spend; never tell them you "fixed spend at zero".
  - Nothing in the core enforces either value today: a cap is set on the LLM key's workspace by the human. Say so.
- **The target is an AMD Instinct GPU** (`targets`, `verification`). The host
  you are on is usually a development host, which may carry another AMD card.
  - Propose the Instinct target, and say that results on a development card
    show that the pipeline works but are not the claim.
  - Never list the development card as the target unless the human says it
    is one.
  - A rehearsal on a fixture target (a profile that is not the core's) keeps
    the profile in the project, as adapt step 1 says, and names that id here
    and in `project.yaml` alike.
  - **When the core has no profile for the Instinct card yet**, the scope
    can only name a target whose profile exists. `CORE/amd/targets/` today
    holds only the development card. Then:
    - propose the development card, marked DEVELOPMENT in the project's
      notes, and say what that costs;
    - the Instinct profile is captured on the card itself, never written
      from memory;
    - adding it later changes what was frozen, and costs a new freeze, which
      is the human's decision.

    Record the human's yes before you write the development card into
    `targets`.
- **`verification.allow_not_verified` takes targets, never gates.** It
  lists the targets whose cells may stay not verified, so that a run which
  verified every other target ends `pass_partial` instead of `incomplete`.
  - It only matters with several targets: with one target it is `[]`; with
    several, `draft` leaves it to the human.
  - Never a gate name (`bench`, `tests` ...), a cell or `common`: the common
    cells must always be green. `core.scope check` names such an entry and
    exits `1`.
  - Ask it as "which of these targets may the delivery leave unverified?",
    and say that a target named here can ship without its own green cells.
- **`unknown` is not an answer.** If the human does not know, ask what would
  settle it, or probe it. Never fill a field with a guess; `set` refuses
  `unknown`.
- If the library was already selected with an F1-F3a candidate record, load
  it before the research instead of retyping its answers:

      python3.10 -I CORE/bin/aec core.scope import-record RECORD.yaml > PROJECT/scope.yaml

  The import fills only the fields the record shares with the scope (see
  `core/scope.py`). It never fills `targets` from the record's free-text
  card name and never defaults the sections the record does not cover.
  It never carries money over either: the record's GPU budget is named on
  stderr and `budgets.gpu_credits` stays null until the human answers it.
  Record each imported field's source with `set FIELD VALUE --source
  "record: RECORD.yaml"`.

**d. Show the full list of decisions** (round trip 3, or 2 when the
opening message named the library and the scenario):

    python3.10 -I CORE/bin/aec core.scope list PROJECT

It prints every field of `scope.yaml` and every cap of `budgets.yaml` with
its value, its source and the PROVISIONAL mark, every field still open, and
the gaps of `pins.yaml` and `project.yaml`. Show it to the human whole, and
ask them to confirm it or correct any line, in one answer. Write each
correction with `set ... --source "person: ..."`, then record the
confirmation of the rest:

    python3.10 -I CORE/bin/aec core.scope confirm PROJECT [FIELD ...] --source "person: DETAIL"

With no field named it confirms every PROVISIONAL value; confirm only what
the human confirmed, never on their behalf. In `DETAIL` quote the human's
own words (`person: "yes, all fine except the deadline"`): the core cannot
tell a `person` source the human gave from one an agent wrote, so the
quote is what a later reader checks. The list opens with
`correctness.tolerances`: ask the human to read that line first, since it
decides what counts as a correct port. Say plainly which
values are your own proposals: a default the human never saw cannot be
rejected.

**At the level `full`** (step 0, answer (a)) the human is not asked for
the list: ask only round trip 2's blockers (a credential, machine access,
money: a spend field stays open until the human answers it, never `0` of
yours) with the defaults item of step 3c, then confirm the technical rest
in their place:

    python3.10 -I CORE/bin/aec core.scope confirm PROJECT --delegated

It works only while the switch stands at `full`, records the source
`delegated: level full, set by NAME at TIME`, and confirms only the technical
fields of the allowlist `AGENT_MAY` in `core.delegation` (tolerances, the
reference source, the workload, targets and the like). Every other field
(money and every cap, access, machine sharing, git grants, rights, recipients)
stays the human's in every level. The final report
opens with every value confirmed this way (playbooks/handoff.md, section 3).

**When the human is away**, research and `draft` still run and everything
stays PROVISIONAL: `core.scope check` exits `0` on a PROVISIONAL scope and
names each such value, but nothing is frozen, no device is touched and
nothing is delivered until the human confirms each one. Report the scope as
provisional, never as complete.

**Full onboarding** (the level `control`, or on the human's request): ask the scope section by
section, in this order: library and scenario, targets, delivery,
verification, rights, correctness, autonomy, budgets, optimization,
confidentiality, data, machine, git, done; a few sections per batch. The
fields of each section, and the values an enum field allows, are in
`contracts/scope.schema.json` of the core. The licence check of 3a and the
rules above hold unchanged, and the final list of 3d closes it too.

### Rules on a shared host

These hold in every phase, from the first probe on, while `machine.shared`
is true or unanswered:

- **Ask the human before every run that touches a GPU**, and wait for the
  yes. That covers `--gpus`, a GPU test, a profiler run and an optimiser run.
  A yes covers the run you named, or the bounded series of runs the human
  named (so many runs, or until a stated time), not the next one after it.
- **Looking for other compute processes on the card queries the device.**
  So it is part of the run the human said yes to:
  - do it after that yes, never before;
  - with only the target card visible, through its UUID mask;
  - do not start while another process holds the card.
- **Never stop, signal or renice a process you did not start**, unless the
  human answered `force` to your announcement, naming those pids
  (`core.loop.gpu_announce force-stop`); you never recommend it. Tell the
  human who holds the card, and wait. At the level `full`, with no series
  approved, announce the run once instead (`core.loop.gpu_announce
  announce`): wait, force or deny; with no answer in 30 minutes it runs
  alongside the others, none of them signalled (contracts/delegation.md).
- **Mask GPUs by UUID, never by index.** Make only the target card visible
  (`ROCR_VISIBLE_DEVICES=GPU-<uuid>`). Indices change; UUIDs do not.
- **A CPU run of an MPI program can open the GPU device too.** Set
  `HWLOC_COMPONENTS=-opencl,-gl` for it.

### 4. Credentials: name them, never ask for them

If the work needs a credential (for example a key for an LLM gateway):

- **Never ask the human for a key, a token or a password, and never print,
  repeat or log one.** Not in the chat, not in a file, not in a commit.
- Add the variable *name* to `PROJECT/.env.template`, with an empty value.
- Tell the human: the file `PROJECT/.env`, and the variable names to fill
  in there. Nothing else.
- Then check, without reading the values out:

      python3.10 -I CORE/bin/aec core.secrets check --root PROJECT

  Exit `0`: the file exists, is untracked and ignored by git, and every name
  is set. Exit `1`: it names each problem by variable name; tell the human
  which names to fix. Exit `2`: a malformed file; say which file and line,
  never its content.

### 5. Close the phase

    python3.10 -I CORE/bin/aec core.scope check PROJECT

- Exit `0`: the scope is complete. It names each PROVISIONAL value still
  waiting for the human's confirmation. Go on to step 6.
- Exit `1`: it lists each unanswered field, in `scope.yaml`, `budgets.yaml`
  and `pins.yaml`. Settle what you can by research and probe, ask the rest
  in one batch, and run it again.
  - The caps in `budgets.yaml` are the human's answers, like the scope's: `draft` proposes them, the human confirms them in 3d.
  - **The source is pinned here, at onboarding**, because `core.scope check` exits `0` only with it.
    - Resolve `library.revision` to its full 40-character commit, for example with `git ls-remote REPO REVISION`, or from the clone in `work/intake/`.
    - Record it in `pins.yaml` as `sources.NAME: {repo, sha}`. Intake step 1 checks out that commit and records it everywhere else.
  - The toolchain is observed on this host:

        python3.10 -I CORE/bin/aec core.pins observe --root PROJECT

    It records Python, `jsonschema`, `yaml` and `git`. It also records ROCm and `hipcc` through the amd layer's toolchain probe, which reads versions only and queries no device. A value that differs from one already pinned is refused unless you pass `--overwrite`. Never write a version by hand.
- Exit `2`: `scope.yaml` is missing or malformed (wrong type, unknown key, a
  value outside its enum). Fix the file and run it again.

### 6. Commit and push the scope

Commit `scope.yaml`, `budgets.yaml`, `pins.yaml`, `.env.template`, `notes/`
and the pinned core `.core/` with `core.lock` (never `.env`) in the project
repository: the pre-commit hook `core.init_project` installed refuses a
commit that does not carry the pinned core. Push to the remote named in
`git.remote` if `git.agent_may` allows you to push: at the level `full`
without asking only when the core says the push goes to that remote,

    python3.10 -I CORE/bin/aec core.delegation own-remote PROJECT REMOTE

where REMOTE is the name of the remote you push to (a URL is refused: push
by name). Exit 0: every URL that push writes to, after `insteadOf`
rewrites, is `git.remote`, and the human answered `git.remote`. Any other
exit (another host, owner or repository, the upstream library, a fork, a
URL it cannot read, an empty or unconfirmed `git.remote`): do not push, ask
the human `[gate]`. At `partial` and
`control` push only after the human's yes to this push `[gate]`;
otherwise ask the human to push.

Creating that remote is the human's: where the project lives, and that it
refuses force-pushes, which the freeze relies on. For a rehearsal only, a
local bare repository (`git init --bare`, then `git remote add origin`) will
do, said as such. The scope is an input
of the pipeline: changing it later is an explicit act, told to the human.

## Do not

- edit anything but the new project's `scope.yaml`, `budgets.yaml`,
  `pins.yaml`, `.env.template`, `notes/` and the read-only clone in
  `work/intake/` before the scope check exits `0`;
- ask a question per message, ask what the probe or your research already
  answered, or ask more than 5 questions in a fast onboarding;
- go on with a library whose licence is not open-source or permissive, or
  could not be established;
- ask for, read out or echo any credential value, or open `.env` to look;
- run anything on a GPU of a shared host without the human's yes for that
  run, or mask a GPU by index;
- record a development card as the target, or present its results as the
  claim;
- write `unknown`, a guess or a value without its source into a field, or
  write a proposal of yours as the human's (`--source person`);
- go on to the next phase while `python3.10 -I CORE/bin/aec core.scope check` exits `1`
  or `2`.
