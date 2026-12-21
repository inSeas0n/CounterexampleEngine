/-
  neg_03.lean — Failing Negative Control #3:
  False triangle-free claim on complete graph K_3.
  MUST fail inside Lean 4.37.0's kernel (`rc != 0`).
-/
import CounterexampleCert

theorem neg_03_k3_trifree : Check.checkTriFree Check.smokeA3 = true := by
  decide
