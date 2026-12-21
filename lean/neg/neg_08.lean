/-
  neg_08.lean — Failing Negative Control #8:
  Decoy batch containing a phantom violation (`-1`) MUST be rejected by
  `SnapGateSoundness.checkAllDecoysQuarantined`.
-/
import CounterexampleCert

theorem neg_08_decoy_phantom_rejected :
    SnapGateSoundness.checkAllDecoysQuarantined [4, 0, -1, 2, 7] = true := by
  decide
