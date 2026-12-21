/-
  neg_05.lean — Failing Negative Control #5:
  Negative-definite 2x2 matrix `a = -1, b = 0, c = -1` (where `a*c - b^2 = +1 >= 0`
  but pivot `a <= 0`!) MUST be rejected by `SnapGateSoundness.checkLDLT2`.
  Witnesses necessity of the `0 < a` guard in Z3 Law C2.
-/
import CounterexampleCert

theorem neg_05_ldlt2_negdef_rejected : SnapGateSoundness.checkLDLT2 (-1) 0 (-1) = true := by
  decide
