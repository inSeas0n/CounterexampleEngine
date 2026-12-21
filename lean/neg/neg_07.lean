/-
  neg_07.lean — Failing Negative Control #7:
  Zero-slack Lipschitz snap margin (`x_hat = 8`, `tau = 0`, `lip = 2`, `eps = 4`, so
  `tau + lip * eps = 8` is NOT `< x_hat`) MUST be rejected by `checkSnapMargin`.
-/
import CounterexampleCert

theorem neg_07_snap_margin_tight_rejected :
    SnapGateSoundness.checkSnapMargin 8 0 2 4 = true := by
  decide
