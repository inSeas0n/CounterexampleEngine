-- NEGATIVE CONTROL 11 (QIT-04 K_G(4)): Overclaiming K_G(4) > 1.48609 MUST fail Lean kernel check!
import Qit04Kg4RecordCert

theorem neg_11_overclaim_148609_must_fail :
    148609 * 148609 * (Qit04Kg4RecordCert.betaExact * Qit04Kg4RecordCert.betaExact) *
      Qit04Kg4RecordCert.u2Max * Qit04Kg4RecordCert.v2Max <
    (Qit04Kg4RecordCert.nIntExpected.toNat * Qit04Kg4RecordCert.nIntExpected.toNat) *
      (100000 * 100000) := by
  decide
