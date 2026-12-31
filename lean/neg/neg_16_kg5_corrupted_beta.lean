/-
  Negative Control 16 (QIT-04 K_G(5) Corrupted Beta — MUST FAIL with exit code 1):
  Attempts to prove totalL1 = betaPrimal + 1 (129705) on the exact 65x641 witness.
  Since totalL1 = 129704, the Lean 4.37.0 kernel MUST reject this!
-/
import Qit04Kg5RecordCert

theorem neg_16_kg5_corrupted_beta :
    Qit04Kg5RecordCert.totalL1 = Qit04Kg5RecordCert.betaPrimal + 1 := by
  rw [Qit04Kg5RecordCert.classical_witness_l1_exact]
  decide
