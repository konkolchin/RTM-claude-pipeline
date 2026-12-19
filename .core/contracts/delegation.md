# Delegation levels: who decides what

The first question a port asks the person (playbooks/onboarding.md, step 0) is how fully they
delegate decisions to the agent. The answer is recorded as the person's own decision:

    python3.10 -I CORE/bin/aec core.autonomy set --mode full|partial|control --decided-by NAME

| level | letter | what it means | onboarding | pushes |
|---|---|---|---|---|
| `full` | (a) | full and risky: the agent decides everything this table lets it; the person gets the final result | the agent fills the scope and confirms it in the person's place (`core.scope confirm --delegated`) | to the project's own remote (`git.remote`): no question |
| `partial` | (b) | partial, a moderate risk of errors depending on the model: the fast onboarding of at most 3 batches | the person confirms the drafted values in one pass | every push asks |
| `control` | (c) | full control: every doubt goes to the person | the full interactive onboarding | every push asks |

`auto` and `hitl`, the two modes before 2026-12-02, stay accepted: `auto` is `partial` and
`hitl` is `control`, on the command line, in `.aec/autonomy.yaml` and in old log lines. With no
answer recorded the level is `control`.

What no level changes:

* credentials, access to a machine and money are blockers in every level. The spend fields
  (`budgets.llm_spend`, `budgets.gpu_credits`, `verification.rental_budget`) are written only
  from the person's own answer, never by the agent, not even as 0 (`core.scope set` and `draft`
  refuse any other source, `core.scope check` flags a value the person did not give); until the
  person answers they stay open, and open means no spend. Only the hardware already at
  hand is used, and a blocker that remains is said once, in the final report;
* mail to outside recipients, and a push or a PR to another person's repository, need the
  person's confirmation in every level; whether a push goes to the own remote is decided by
  `core.delegation own-remote PROJECT REMOTE` (a remote name, its push URLs after `insteadOf`
  rewrites against a `git.remote` the person answered), and any answer but exit 0 asks the person;
* the mechanical guards: the frozen reference (`core.frozen`), the weakening gate
  (`core.weakening`), and the reserved questions of the decision log, for which the agent's own
  name is refused;
* stopping other users' jobs on a shared GPU: only the person's recorded `force` answer unlocks
  it, for the pids it names (`core.loop.gpu_announce`); the agent does not recommend it.

At `full` the final report OPENS with the section "What the AI decided for you", printed by

    python3.10 -I CORE/bin/aec core.delegation decided

each decision with its id and how to revert it (playbooks/handoff.md, section 3).

## The GPU on a shared host

With no series the person approved (`core.loop.gpu_series approve`), the agent announces the run
once (`core.loop.gpu_announce announce`), which records it with its time and prints the one
message for the person: wait (the agent checks every 10 minutes and starts once the card is
free), force (not recommended; under the person's name) or deny. With no answer in 30 minutes,
at the level `full` only, the series runs alongside the other work on the card, and no other
process is signalled, stopped or waited out. At `partial` and `control` no answer means no run.

## The table

The single source of truth is `core.delegation.GATES`; this table is its rendering
(`core.delegation table`), and `tests/unit/check_delegation.py` holds the two equal. Cells:
`agent` the agent decides and records it; `person` the person decides; `announce` the agent
announces and waits 30 minutes; `blocker` nothing proceeds without the person; `none` no
question.

<!-- delegation table: begin (core.delegation render) -->
| gate | what | full (a) | partial (b) | control (c) | where |
|---|---|---|---|---|---|
| `delegable` | the delegable judgements: flaky or red, which defect first, patch adequacy, another iteration | agent | agent | person | core.loop.autonomy DELEGABLE; core.autonomy answers_delegable |
| `initial-choices` | choosing the tolerances, the reference, the workload and the test surface before the freeze | agent | agent | person | the agent drafts them as PROVISIONAL scope values with their sources; control asks each one |
| `scope-provisional` | confirming a PROVISIONAL scope value the agent filled, technical fields only (tolerances, the reference source, the test surface, the workload, targets) | agent | person | person | core.scope confirm --delegated (full only), the allowlist core.delegation.AGENT_MAY; the person confirms in the one pass of partial |
| `scope-person-only` | every other scope field: money and every cap, what leaves the host, machine access and sharing, git grants, the level itself, rights, upstream PRs and outside recipients | person | person | person | core.delegation.PERSON_ONLY (all fields not in AGENT_MAY), refused by confirm --delegated |
| `compat-layer` | using a third-party compatibility layer | agent | person | person | scope delivery.third_party_compat_layers |
| `push-own` | a push to the project's own remote (git.remote) | agent | person | person | the agent's git grant git.agent_may; own is decided by core.delegation own-remote, and a push it does not call own asks the person |
| `push-others` | a push or a PR to another person's repository | person | person | person | scope delivery.upstream_pr; never by the agent alone |
| `mail-outside` | mail or any message to recipients outside the project | person | person | person | scope done.recipients; never by the agent alone |
| `refreeze` | a re-freeze of the reference | person | person | person | core.frozen approve-refreeze (reserved, signed) |
| `test-surface` | a change to the test surface after the freeze | person | person | person | core.weakening (reserved approve_test_surface_change, signed) |
| `library-tests` | a change to the library's own tests | person | person | person | core.weakening |
| `repin` | re-pinning the core | person | person | person | core.init_project (reserved, signed) |
| `adopt-legacy` | adopting unsigned decisions recorded before signing | person | person | person | core.decisions adopt (reserved, signed) |
| `level` | the delegation level itself | person | person | person | core.autonomy set (reserved, signed) |
| `quarantine` | quarantining a failure, raising a budget | person | person | person | core.loop.autonomy RESERVED |
| `gpu-dedicated` | every card gate on the person's own card: the frozen scope says machine.shared false AND the host's own-card claim names the card for this run's person; before and after each gate the card is the claimed UUID and no foreign KFD process holds it | none | none | none | core.own_card (a root-owned host file, user-bound, the agent cannot write it); core.loop.gpu_series.own_card_entry before each gate and own_card_exit after it (a foreign holder at the end voids the result, class harness, and the gate reruns); an L2/L3 card run (core.profile) enters through core.loop.gpu_series.level_entry under the same rule: own_card_entry before its passes, own_card_exit after them (a foreign holder then voids the profile and nothing is written) |
| `gpu-unclaimed` | a card gate that refuses to run unapproved (preflight, bench, delivery_isolated, an adapter gate under a run_wrapper) on a dedicated host with no own-card claim for the card and person, or with a foreign holder; the other card gates there ask nothing | announce | person | person | core.loop.gpu_series.asks_approval and cover: a series the person approves, else core.loop.gpu_announce, as for gpu-shared; an L2/L3 card run (core.profile) asks the same cover through gpu_series.level_entry and counts one pass of the reference gate |
| `gpu-shared` | the GPU on a shared host, no series approved | announce | person | person | core.loop.gpu_announce: full runs alongside after 30 minutes unanswered; partial and control wait for the answer; a series the person approves (core.loop.gpu_series) covers it at every level |
| `gpu-force` | stopping other users' jobs on the card | person | person | person | core.loop.gpu_announce answer --choice force (reserved, signed); the agent does not recommend it |
| `money` | any paid spend: LLM, rented machines, GPU credits, an optimiser's paid credential | blocker | blocker | blocker | only the person writes a spend field, not even 0; open means no spend |
| `credentials` | credentials and access to a machine | blocker | blocker | blocker | full: only the hardware and access already at hand |
<!-- delegation table: end -->
