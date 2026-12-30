-- NEGATIVE CONTROL 9 (QIT-04): Overclaiming K_G(3) > 1.43723 MUST fail Lean kernel check!
import Qit04Kg3RecordCert

theorem neg_09_overclaim_143723_must_fail :
    143723 * 143723 * (Qit04Kg3RecordCert.betaExact * Qit04Kg3RecordCert.betaExact) *
      Qit04Kg3RecordCert.u2Max * Qit04Kg3RecordCert.v2Max <
    (Qit04Kg3RecordCert.nIntExpected.toNat * Qit04Kg3RecordCert.nIntExpected.toNat) *
      (100000 * 100000) := by
  decide
