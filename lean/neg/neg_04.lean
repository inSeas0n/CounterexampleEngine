/-
  neg_04.lean — Failing Negative Control #4:
  False reversed Cauchy-Schwarz inequality on [1, 2] and [3, 4] (`121 <= 125`).
  MUST fail inside Lean 4.37.0's kernel (`rc != 0`).
-/
import CounterexampleCert

theorem neg_04_false_cauchy_schwarz :
    E8MotifBridge.normSqL [1, 2] * E8MotifBridge.normSqL [3, 4] <
      E8MotifBridge.dotInt [1, 2] [3, 4] * E8MotifBridge.dotInt [1, 2] [3, 4] := by
  decide
