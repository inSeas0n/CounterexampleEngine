-- NEGATIVE CONTROL 10 (QIT-04): Corrupted beta = betaExact - 1 (283935) MUST fail Lean kernel check!
import Qit04Kg3RecordCert

theorem neg_10_corrupted_beta_must_fail :
    Qit04Kg3RecordCert.betaExact ≤ Qit04Kg3RecordCert.betaExact - 1 := by
  decide
