-- NEGATIVE CONTROL 12 (QIT-04 K_G(4)): Corrupted beta = betaExact - 1 (167915) MUST fail Lean kernel check!
import Qit04Kg4RecordCert

theorem neg_12_corrupted_beta_must_fail :
    Qit04Kg4RecordCert.betaExact ≤ Qit04Kg4RecordCert.betaExact - 1 := by
  decide
