/-
  Negative Control 15 (QIT-04 K_G(5) Overclaim — MUST FAIL with exit code 1):
  Attempts to prove K_G(5) > 1.502696 using the certified B_5 witness.
  Since the actual certified bound is 1.497696750267, the Lean 4.37.0 kernel MUST reject this!
-/
import Qit04Kg5RecordCert

theorem neg_15_kg5_overclaim :
    1502696 * 1502696 * (Qit04Kg5RecordCert.betaCertifiedUb * Qit04Kg5RecordCert.betaCertifiedUb) *
      Qit04Kg5RecordCert.u2Max * Qit04Kg5RecordCert.v2Max <
      (Qit04Kg5RecordCert.nIntExpected.toNat * Qit04Kg5RecordCert.nIntExpected.toNat) *
        (1000000 * 1000000) := by
  decide
