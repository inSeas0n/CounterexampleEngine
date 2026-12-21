/-
  neg_02.lean — Failing Negative Control #2:
  Tight Rayleigh quotient lower bound on K_3 (`R = 2`, so `> 20/10` is FALSE).
  MUST fail inside Lean 4.37.0's kernel (`rc != 0`).
-/
import CounterexampleCert

theorem neg_02_rayleigh_k3_tight : Check.checkRayleighInt Check.smokeA3 [1, 1, 1] 20 10 = true := by
  decide
