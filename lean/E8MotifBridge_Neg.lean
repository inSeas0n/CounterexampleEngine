/-
  E8MotifBridge_Neg.lean — Mandatory Non-Vacuous Negative Control for E8MotifBridge.
  Imports `E8MotifBridge` directly and asserts 3 false mathematical claims that MUST
  fail closed inside Lean 4's kernel (rc != 0).
-/
import E8MotifBridge

namespace E8MotifBridgeNeg

open E8MotifBridge

/-- False negative-square witness on (-3) (MUST fail). -/
theorem neg_false_sq_neg : (-3 : Int) * (-3 : Int) < 0 := by
  decide

/-- False reversed Cauchy-Schwarz inequality on [1, 2] and [3, 4] (11^2 = 121 <= 5*25 = 125). -/
theorem neg_false_cs_violation :
    normSqL [1, 2] * normSqL [3, 4] < dotInt [1, 2] [3, 4] * dotInt [1, 2] [3, 4] := by
  decide

/-- False acceptance of an out-of-bound Nat pair by `checkAllNatPairs` (MUST fail). -/
theorem neg_false_pair_check :
    checkAllNatPairs 5 [(2, 3), (4, 3)] = true := by
  decide

end E8MotifBridgeNeg
