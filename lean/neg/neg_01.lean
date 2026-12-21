/-
  neg_01.lean — Failing Negative Control #1:
  Tight Collatz-Wielandt spectral bound on K_3 (`lambda_max = 2`, so `< 20/10` is FALSE).
  MUST fail inside Lean 4.37.0's kernel (`rc != 0`).
-/
import CounterexampleCert

theorem neg_01_cw_k3_tight : Check.checkCW Check.smokeA3 [1, 1, 1] 20 10 = true := by
  decide
