-- NEGATIVE CONTROL 13 (QIT-04 K_G(6)): Overclaiming K_G(6) > 1.50108 MUST fail Lean kernel check!
import Qit04Kg6RecordCert

theorem neg_13_overclaim_150108_must_fail :
    150108 * 150108 * (Qit04Kg6RecordCert.betaExact * Qit04Kg6RecordCert.betaExact) *
      Qit04Kg6RecordCert.u2Max * Qit04Kg6RecordCert.v2Max <
    (Qit04Kg6RecordCert.nIntExpected.toNat * Qit04Kg6RecordCert.nIntExpected.toNat) *
      (100000 * 100000) := by
  decide
