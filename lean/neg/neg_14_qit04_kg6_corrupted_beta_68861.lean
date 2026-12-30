-- NEGATIVE CONTROL 14 (QIT-04 K_G(6)): Corrupted beta = betaExact - 1 (68861) MUST fail Lean kernel check!
import Qit04Kg6RecordCert

theorem neg_14_corrupted_beta_must_fail :
    Qit04Kg6RecordCert.betaExact ≤ Qit04Kg6RecordCert.betaExact - 1 := by
  decide
