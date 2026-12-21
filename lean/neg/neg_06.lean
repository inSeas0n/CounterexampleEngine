/-
  neg_06.lean — Failing Negative Control #6:
  Indefinite 3x3 symmetric matrix `[[2,1,2],[1,2,2],[2,2,2]]` (positive 1x1 pivot 2,
  positive 2x2 minor 3, negative 3x3 determinant -2) MUST be rejected by `checkRecLDLTPsd`.
-/
import CounterexampleCert

theorem neg_06_ldlt_rec_3x3_indef_rejected :
    SnapGateSoundness.checkRecLDLTPsd [[2, 1, 2], [1, 2, 2], [2, 2, 2]] = true := by
  decide
