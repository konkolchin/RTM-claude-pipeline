# Targets

- `gfx1100` (Navi 31, Radeon RX 7900 series, this host): **DEVELOPMENT** card.
  Named as the target by the person in the opening message (2026-12-19).
  Verdicts on it are working claims (exit 5), not the claim of a port.
- No AMD Instinct card is available (verification.rental_budget 0,
  budgets.gpu_credits 0). The remote reproduce pass that handoff requires is
  an open blocker; adding an Instinct target later changes what was frozen
  and costs a re-freeze, which is the person's decision.
