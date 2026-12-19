# Upgrading an existing project

A project created by an older core keeps that core pinned in `.core/` and
`core.lock`, and it does not change on its own. After the contract grows,
for example with root agent files, delegation levels or a decision log, the
project follows the old contract until it is re-pinned. This playbook brings
it to the contract of a newer core checkout `NEWCORE` in five steps. The
project's work stays as it is: its scope, its freeze, its patches and its
`notes/`.

**Entry condition:** `python3.10 -I NEWCORE/bin/aec core.phase PROJECT`, run
from the newer core checkout, warns that the project's pinned core predates
a change. It names each change the pin lacks. Or `python3.10 -I .core/bin/aec
core.follow_core check --project .`, run in `PROJECT` at a safe point, exits
`1`: it names what the core's main gives the project. No warning means there
is nothing to upgrade.
**Closing command:** `python3.10 -I .core/bin/aec core.phase .`, run in
`PROJECT` after the five steps, prints no warning that the pin predates the
contract and no missing agent file. Its phase is the one the project was in
before.

## Upgrading an existing project

1. **Re-pin the core: the person's decision** `[gate]`. The agent or the
   person stages the new pin from `NEWCORE`:

       python3.10 -I NEWCORE/bin/aec core.init_project repin --project PROJECT

   Then only the person, from their own core checkout, records it. The agent
   prints this command and never runs it:

       python3.10 -I NEWCORE/bin/aec core.init_project approve-repin --project PROJECT \
           --decided-by "YOUR NAME" --rationale "upgrade to the current contract"

   Commit `.core`, `core.lock` and `evidence/autonomous_decisions.jsonl`
   together. Without the approval, the pre-commit hook refuses the commit.
   If the agent runs as its own OS user, it reinstalls its hooks:
   `python3.10 -I .core/bin/aec core.tripwire install --root PROJECT`.
   After a re-pin, every gate cell made by the old core reads not verified,
   and the controller runs those gates again.

   A frozen project in flight needs a re-freeze after the re-pin, and a GPU
   series after that. A staged pin stops every gate of a frozen project
   until the re-freeze, so there the agent never stages one: it goes on
   with the gates on the current pin and prints the person's command. The
   person makes all three decisions with that one command, in place of
   approve-repin; `--stage` stages their own `NEWCORE` checkout first:

       python3.10 -I NEWCORE/bin/aec core.init_project repin-and-refreeze --project PROJECT \
           --stage --decided-by "YOUR NAME" --rationale "why" --renew-series

   It commits the re-pin and pushes nothing. The agent commits the decision
   lines it leaves in `evidence/autonomous_decisions.jsonl` and pushes. On exit 1, the re-pin is made
   and the re-freeze waits for the reference review the command names.
   On exit 2 or 130 after step 3, the person runs the commands the report
   names, in that order. When it says `refreeze_reference` is OPEN, the first
   of them finishes the re-freeze.
   From the core's main, run in `PROJECT`,
   `python3.10 -I .core/bin/aec core.follow_core check --project .`: it
   fetches main from the core's remote and, when main is ahead, prints the
   person's one command. For a frozen project that is `repin-and-refreeze
   --stage`, typed from their own core checkout pulled to main
   (`AEC_TRUSTED_CORE` names it), with the arguments to paste after it. Only
   for a project not yet frozen does the agent stage main itself
   (`core.follow_core stage --project .`, which refuses a frozen project)
   and print the person's approve-repin.

   **The standing decision `follow_core_main`** `[gate]`. The person may
   decide once that the agent follows the core's main from one remote:

       python3.10 -I .core/bin/aec core.follow_core decide --project . \
           --follow URL --decided-by "YOUR NAME" --rationale "why"

   run in `PROJECT`; `core.follow_core check` prints it with the URL filled
   in, under the paste rule (where a trusted core protects something, the
   command to type and the arguments to paste, apart).

   `--stop` ends it. Under it the agent runs, at a safe point,
   `python3.10 -I .core/bin/aec core.follow_core repin --project .`: main from
   that URL only, never a ref the agent chooses; re-pinned and re-frozen by
   main's own `repin-and-refreeze` in the person's name, recorded "under
   standing decision" with the decision's time. It stops before anything
   changes, and asks the person, when `refs/` or a protected file changed
   since the freeze. A GPU series for the new freeze stays the person's.
   The decision is honoured only on a host with no trust root where the
   agent runs as the person's OS user; elsewhere `decide` and `repin`
   refuse, and each re-pin is the person's command as above. The
   attention count (`core.attention`) counts the decision, and a `--stop`,
   as one person action each, and a re-pin made under the decision as none.

   The command is for a project whose `.git` is the person's own, with the
   agent running as the same OS user. With the agent as its own OS user
   (`core.agent_user`), the person records approve-repin and
   approve-refreeze. The agent then commits the re-pin and reinstalls its
   hooks, and it runs `freeze --refreeze`. After that the person approves
   the GPU series for the new freeze.
2. **Add the root agent files.** Run in `PROJECT`:

       python3.10 -I .core/bin/aec core.init_project agent-files --project .

   The command writes only the files that are absent and never overwrites
   one. Commit what it wrote.
3. **Choose the delegation level: the person's decision** `[gate]`. The old
   switch keeps working: `auto` now reads as `partial`, `hitl` as `control`,
   and no switch at all as `control`. Show the current level with:

       python3.10 -I .core/bin/aec core.autonomy show --root .

   If the person wants another level, or the recorded `decided_by` is not
   their name, they set it themselves. The agent prints the command:

       python3.10 -I NEWCORE/bin/aec core.autonomy set --root PROJECT \
           --mode full|partial|control --decided-by "YOUR NAME"

   The switch file `.aec/autonomy.yaml` and the decision log belong to the
   host. If they were never committed, a fresh clone reads `control`.
4. **Import the old `notes/decisions.md` into the log, once.** If the
   project has a hand-written `notes/decisions.md`, render it:

       python3.10 -I .core/bin/aec core.choices render

   Its text is kept verbatim in `notes/choices.jsonl` under "Earlier notes".
   From then on, `decisions.md` is rendered from the log. A second render
   imports nothing again. If the project has no `notes/decisions.md`, skip
   this step. From now on, record each choice with `core.choices add --kind
   KIND` (`.core/AGENTS.md`, "Autonomy contract"). At `control`, every
   choice is the person's, so the command refuses every kind.
5. **Check.** First answer the scope fields the newer contract added.
   `python3.10 -I .core/bin/aec core.scope check` names each one still
   open. The fields of the port levels are the person's, put as one item,
   the agent's proposal, as in onboarding step 3c, question 4:

       python3.10 -I .core/bin/aec core.scope propose . --set optimization.level L2 'WHY'

   - `optimization.level`: `L1`, `L2` or `L3`. A project ported before the
     levels existed is at `L1` unless the person aims higher. With `L1`,
     the three below count as answered and are not proposed;
   - `optimization.go_threshold`: per level, compared with the forecast's
     upper bound; `{L2: 1.05, L3: 1.15}`, or the value drafted;
   - `optimization.attempt`: `always` (every level up to the aimed one is
     attempted, the forecast only recorded) or `by_forecast` (a no-go level
     is not attempted);
   - `optimization.budget`: hours and attempts per level, a money field:
     written only from the person's yes, never on the agent's word.

   Each value comes with a one-line reason, under one question. The own
   card comes as a fact, not a question: whether the host's own-card claim
   (`core.own_card`) names the person and the target's card. It reads the
   card (a short `rocminfo`) only where a claim can count: `machine.shared`
   false as the person's answer and a claim for the person; anywhere else
   it reads no card and says why. With no claim it prints the
   `core.own_card check --device-uuid U` command (the person reads the
   UUID; that command prints the one `sudo` line that writes the claim),
   with a claim for another card the `sudo` line for the card it read.
   `propose` mirrors that fact into `machine.own_local_card`; no gate reads
   the field, only the claim stops the GPU series questions.

   On the person's yes, run the `accept` command the item prints, with
   their words quoted. A value they change: write theirs with
   `core.scope set ... --source "person: ..."`, then run `accept`.
   Then, in `PROJECT`, `python3.10 -I .core/bin/aec core.phase .` is the
   closing command above. Then follow the playbook it names.
6. **Backfill level L1.** A port finished before the levels existed has no
   milestone. Once the verdict has no open port cell, `core.phase` names its
   backfill, which writes L1 from the current series:

       python3.10 -I .core/bin/aec core.milestone close --root . --level L1 --target TARGET

   With `optimization.level` above L1, the tune phase starts from it
   ([`tune.md`](tune.md)).
