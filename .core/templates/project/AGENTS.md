# {{name}}: an AMD enablement project

This directory is the enablement project `{{name}}`: the port of one
library to AMD GPUs, made with the AMD enablement core pinned in `.core/`.
It holds the scope (`scope.yaml`), the budgets, the pins, the patch series,
the evidence and your notes. The library's source is never edited here: it
changes only through `patches/`.

**The contract is [`.core/AGENTS.md`](.core/AGENTS.md).** Read it; it
overrides anything you remember from another project.

Before anything else:

1. **Work from this directory.** Run every command here, not in a core
   checkout.
2. **Find the phase:** `python3.10 -I .core/bin/aec core.phase`. It is
   read-only and prints the phase, the playbook to follow (under
   `.core/playbooks/`) and what keeps the phase open. Onboarding is over
   once `core.scope check` exits 0: do not walk the human through it again.
   Then, here and at the start of each level (never inside a gate or a GPU
   series), `python3.10 -I .core/bin/aec core.follow_core check --project .`
   says what the core's main gives this project; do what it prints.
3. **Read `scope.yaml` and `notes/` before you ask anything.** What is
   answered there is answered. Decisions that are yours are not questions:
   make them, and record each with

       python3.10 -I .core/bin/aec core.choices add --kind KIND --question Q \
           --option a=TEXT --option b=TEXT --chosen a --why W --consequence C

   `KIND` is a gate id of `.core/contracts/delegation.md`, such as
   `delegable` or `initial-choices`. The command refuses a kind that the
   table keeps for the human at the current level, and an unknown kind:
   ask instead. It renders `notes/decisions.md`. List the new choices in
   every report as `Dnn: chose X from a/b; say revert Dnn`
   (`core.choices report --mark`). Ask only for a blocker or a reserved
   gate, in batches (`.core/AGENTS.md`, "Autonomy contract"). Every
   question to the person is written in full in your reply text,
   numbered, each with your proposed answer. Never only in a UI form,
   tool dialog or file. If your interface has a question tool, you may
   use it AND still write the questions in the reply.
