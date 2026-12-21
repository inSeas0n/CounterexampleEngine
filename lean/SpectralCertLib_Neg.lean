/-
  SpectralCertLib_Neg.lean — Mandatory Non-Vacuous Negative Soundness Gate
  Imports `SpectralCertLib` directly (shared definitions!) and tests 1-ULP
  tightened or invalid bounds that MUST be rejected by Lean 4.36.0's kernel!
-/
import SpectralCertLib

namespace SpectralCertLibNeg

open Check

/-- 1-ULP tightened Collatz-Wielandt bound on K_3 (true spectral radius is 2, so < 20/10 is FALSE). -/
theorem neg_cw_k3_tight : checkCW smokeA3 [1, 1, 1] 20 10 = true := by
  decide

/-- 1-ULP tightened Rayleigh bound on K_3 (true quotient is 2, so > 20/10 is FALSE). -/
theorem neg_rayleigh_k3_tight : checkRayleighInt smokeA3 [1, 1, 1] 20 10 = true := by
  decide

/-- False triangle-free claim on K_3 (MUST fail `decide`). -/
theorem neg_k3_trifree : checkTriFree smokeA3 = true := by
  decide

end SpectralCertLibNeg
