/-
  EmitGoldenVectors.lean — Differential Refinement Golden Vector Emitter
  (Pure-Init Lean 4.37.0, 20 executable vectors across all 3 kernel modules).

  Run strictly from the `lean/` directory via:
    lake env lean -D warningAsError=true -D warn.sorry=true --run EmitGoldenVectors.lean

  Emits deterministic LF JSON (`../artifacts/golden_vectors.json`) with 20 canonical
  positive & negative witnesses spanning:
    - 8 `SpectralCertLib.Check` vectors (CW, Rayleigh, Cholesky, Ky-Fan, TriFree)
    - 4 `E8MotifBridge` vectors (Cauchy-Schwarz 2D/4D, Nat-pair checkers)
    - 8 `SnapGateSoundness` vectors (2x2 LDL^T, 3x3 recursive LDL^T, Lipschitz snap, Decoy quarantine)
-/
import CounterexampleCert

namespace EmitGoldenVectors

private def jsonBool (b : Bool) : String :=
  if b then "true" else "false"

private def jsonStr (s : String) : String :=
  "\"" ++ s ++ "\""

private def jsonIntList (xs : List Int) : String :=
  "[" ++ String.intercalate ", " (xs.map toString) ++ "]"

private def jsonIntMat (m : List (List Int)) : String :=
  "[" ++ String.intercalate ", " (m.map jsonIntList) ++ "]"

private def jsonNatPairList (ps : List (Nat × Nat)) : String :=
  "[" ++ String.intercalate ", " (ps.map (fun p => "[" ++ toString p.1 ++ ", " ++ toString p.2 ++ "]")) ++ "]"

private def k3Mat : List (List Int) :=
  [[0, 1, 1], [1, 0, 1], [1, 1, 0]]

private def k4Mat : List (List Int) :=
  [[0, 1, 1, 1], [1, 0, 1, 1], [1, 1, 0, 1], [1, 1, 1, 0]]

private def c5Mat : List (List Int) :=
  [
    [0, 1, 0, 0, 1],
    [1, 0, 1, 0, 0],
    [0, 1, 0, 1, 0],
    [0, 0, 1, 0, 1],
    [1, 0, 0, 1, 0]
  ]

private def m2Mat : List (List Int) :=
  [[5, 2], [2, 5]]

private def l2Mat : List (List Int) :=
  [[20, 0], [8, 18]]

private def pd3Mat : List (List Int) :=
  [[6, 2, 1], [2, 5, 2], [1, 2, 4]]

private def indef3Mat : List (List Int) :=
  [[2, 1, 2], [1, 2, 2], [2, 2, 2]]

private def jsonSpectralCW (name : String) (A : List (List Int)) (v : List Int) (p q : Int) : String :=
  let ok := Check.checkCW A v p q
  "    {\n" ++
  "      \"name\": " ++ jsonStr name ++ ",\n" ++
  "      \"kind\": \"checkCW\",\n" ++
  "      \"matrix\": " ++ jsonIntMat A ++ ",\n" ++
  "      \"vector\": " ++ jsonIntList v ++ ",\n" ++
  "      \"p\": " ++ toString p ++ ",\n" ++
  "      \"q\": " ++ toString q ++ ",\n" ++
  "      \"lean_result\": " ++ jsonBool ok ++ "\n" ++
  "    }"

private def jsonSpectralRayleigh (name : String) (A : List (List Int)) (v : List Int) (p q : Int) : String :=
  let ok := Check.checkRayleighInt A v p q
  let ns := Check.normSqL v
  let qv := Check.quadFormL A v
  "    {\n" ++
  "      \"name\": " ++ jsonStr name ++ ",\n" ++
  "      \"kind\": \"checkRayleighInt\",\n" ++
  "      \"matrix\": " ++ jsonIntMat A ++ ",\n" ++
  "      \"vector\": " ++ jsonIntList v ++ ",\n" ++
  "      \"p\": " ++ toString p ++ ",\n" ++
  "      \"q\": " ++ toString q ++ ",\n" ++
  "      \"norm_sq\": " ++ toString ns ++ ",\n" ++
  "      \"quad_form\": " ++ toString qv ++ ",\n" ++
  "      \"lean_result\": " ++ jsonBool ok ++ "\n" ++
  "    }"

private def jsonSpectralCholesky (name : String) (scaleSq : Int) (M L : List (List Int)) : String :=
  let ok := Check.checkCholeskyDense scaleSq M L
  "    {\n" ++
  "      \"name\": " ++ jsonStr name ++ ",\n" ++
  "      \"kind\": \"checkCholeskyDense\",\n" ++
  "      \"scale_sq\": " ++ toString scaleSq ++ ",\n" ++
  "      \"matrix\": " ++ jsonIntMat M ++ ",\n" ++
  "      \"factor_l\": " ++ jsonIntMat L ++ ",\n" ++
  "      \"lean_result\": " ++ jsonBool ok ++ "\n" ++
  "    }"

private def jsonSpectralKyFan (name : String) (M U : List (List Int)) (p q : Int) : String :=
  let ok := Check.checkOrthogonalKyFan M U p q
  let (sn, sd) := Check.kyFanSumRat M U
  "    {\n" ++
  "      \"name\": " ++ jsonStr name ++ ",\n" ++
  "      \"kind\": \"checkOrthogonalKyFan\",\n" ++
  "      \"matrix\": " ++ jsonIntMat M ++ ",\n" ++
  "      \"basis\": " ++ jsonIntMat U ++ ",\n" ++
  "      \"p\": " ++ toString p ++ ",\n" ++
  "      \"q\": " ++ toString q ++ ",\n" ++
  "      \"sum_num\": " ++ toString sn ++ ",\n" ++
  "      \"sum_den\": " ++ toString sd ++ ",\n" ++
  "      \"lean_result\": " ++ jsonBool ok ++ "\n" ++
  "    }"

private def jsonSpectralTriFree (name : String) (G : List (List Int)) : String :=
  let simple := Check.checkSimpleGraph G G.length
  let ok := simple && Check.checkTriFree G
  "    {\n" ++
  "      \"name\": " ++ jsonStr name ++ ",\n" ++
  "      \"kind\": \"checkTriFree\",\n" ++
  "      \"matrix\": " ++ jsonIntMat G ++ ",\n" ++
  "      \"is_simple\": " ++ jsonBool simple ++ ",\n" ++
  "      \"lean_result\": " ++ jsonBool ok ++ "\n" ++
  "    }"

private def jsonE8CS (name : String) (u v : List Int) : String :=
  let d := E8MotifBridge.dotInt u v
  let nu := E8MotifBridge.normSqL u
  let nv := E8MotifBridge.normSqL v
  let csOk := decide (d * d ≤ nu * nv)
  "    {\n" ++
  "      \"name\": " ++ jsonStr name ++ ",\n" ++
  "      \"kind\": \"cauchy_schwarz_list\",\n" ++
  "      \"u\": " ++ jsonIntList u ++ ",\n" ++
  "      \"v\": " ++ jsonIntList v ++ ",\n" ++
  "      \"dot\": " ++ toString d ++ ",\n" ++
  "      \"norm_sq_u\": " ++ toString nu ++ ",\n" ++
  "      \"norm_sq_v\": " ++ toString nv ++ ",\n" ++
  "      \"lean_result\": " ++ jsonBool csOk ++ "\n" ++
  "    }"

private def jsonE8NatPairs (name : String) (bound : Nat) (ps : List (Nat × Nat)) : String :=
  let ok := E8MotifBridge.checkAllNatPairs bound ps
  "    {\n" ++
  "      \"name\": " ++ jsonStr name ++ ",\n" ++
  "      \"kind\": \"checkAllNatPairs\",\n" ++
  "      \"bound\": " ++ toString bound ++ ",\n" ++
  "      \"pairs\": " ++ jsonNatPairList ps ++ ",\n" ++
  "      \"lean_result\": " ++ jsonBool ok ++ "\n" ++
  "    }"

private def jsonSnapLDLT2 (name : String) (a b c x y : Int) : String :=
  let ok := SnapGateSoundness.checkLDLT2 a b c
  let qv := SnapGateSoundness.quad2 a b c x y
  let det := a * c - b * b
  "    {\n" ++
  "      \"name\": " ++ jsonStr name ++ ",\n" ++
  "      \"kind\": \"checkLDLT2\",\n" ++
  "      \"a\": " ++ toString a ++ ",\n" ++
  "      \"b\": " ++ toString b ++ ",\n" ++
  "      \"c\": " ++ toString c ++ ",\n" ++
  "      \"x\": " ++ toString x ++ ",\n" ++
  "      \"y\": " ++ toString y ++ ",\n" ++
  "      \"det\": " ++ toString det ++ ",\n" ++
  "      \"quad_val\": " ++ toString qv ++ ",\n" ++
  "      \"lean_result\": " ++ jsonBool ok ++ "\n" ++
  "    }"

private def jsonSnapRecLDLT (name : String) (M : List (List Int)) (x : List Int) : String :=
  let ok := SnapGateSoundness.checkRecLDLTPsd M
  let qv := SnapGateSoundness.quadMatL M x
  "    {\n" ++
  "      \"name\": " ++ jsonStr name ++ ",\n" ++
  "      \"kind\": \"checkRecLDLTPsd\",\n" ++
  "      \"matrix\": " ++ jsonIntMat M ++ ",\n" ++
  "      \"x\": " ++ jsonIntList x ++ ",\n" ++
  "      \"quad_val\": " ++ toString qv ++ ",\n" ++
  "      \"lean_result\": " ++ jsonBool ok ++ "\n" ++
  "    }"

private def jsonSnapMargin (name : String) (xHat tau lip eps : Int) : String :=
  let ok := SnapGateSoundness.checkSnapMargin xHat tau lip eps
  "    {\n" ++
  "      \"name\": " ++ jsonStr name ++ ",\n" ++
  "      \"kind\": \"checkSnapMargin\",\n" ++
  "      \"x_hat\": " ++ toString xHat ++ ",\n" ++
  "      \"tau\": " ++ toString tau ++ ",\n" ++
  "      \"lip\": " ++ toString lip ++ ",\n" ++
  "      \"eps\": " ++ toString eps ++ ",\n" ++
  "      \"lean_result\": " ++ jsonBool ok ++ "\n" ++
  "    }"

private def jsonSnapDecoys (name : String) (vals : List Int) : String :=
  let ok := SnapGateSoundness.checkAllDecoysQuarantined vals
  "    {\n" ++
  "      \"name\": " ++ jsonStr name ++ ",\n" ++
  "      \"kind\": \"checkAllDecoysQuarantined\",\n" ++
  "      \"decoy_values\": " ++ jsonIntList vals ++ ",\n" ++
  "      \"lean_result\": " ++ jsonBool ok ++ "\n" ++
  "    }"

private def buildPayload : String :=
  let sp1 := jsonSpectralCW "cw_k3_pass" k3Mat [1, 1, 1] 21 10
  let sp2 := jsonSpectralCW "cw_k3_tight_reject" k3Mat [1, 1, 1] 20 10
  let sp3 := jsonSpectralRayleigh "rayleigh_k4_pass" k4Mat [1, 1, 1, 1] 29 10
  let sp4 := jsonSpectralRayleigh "rayleigh_k4_tight_reject" k4Mat [1, 1, 1, 1] 30 10
  let sp5 := jsonSpectralCholesky "cholesky_m2_pass" 100 m2Mat l2Mat
  let sp6 := jsonSpectralKyFan "kyfan_m2_pass" m2Mat [[1, 1], [1, -1]] 99 10
  let sp7 := jsonSpectralTriFree "trifree_c5_pass" c5Mat
  let sp8 := jsonSpectralTriFree "trifree_k3_reject" k3Mat

  let e1 := jsonE8CS "e8_cs_2d_pass" [1, 2] [3, 4]
  let e2 := jsonE8CS "e8_cs_4d_signed_pass" [1, -2, 3, -4] [2, 1, -1, 3]
  let e3 := jsonE8NatPairs "e8_nat_pairs_pass" 6 [(2, 3), (1, 5), (3, 3)]
  let e4 := jsonE8NatPairs "e8_nat_pairs_reject" 5 [(2, 3), (4, 3)]

  let sg1 := jsonSnapLDLT2 "ldlt2_pd_pass" 5 2 5 1 (-2)
  let sg2 := jsonSnapLDLT2 "ldlt2_negdef_reject" (-1) 0 (-1) 1 0
  let sg3 := jsonSnapRecLDLT "ldlt_rec_3x3_pd_pass" pd3Mat [1, -1, 2]
  let sg4 := jsonSnapRecLDLT "ldlt_rec_3x3_indef_reject" indef3Mat [1, 1, -2]
  let sg5 := jsonSnapMargin "snap_margin_pass" 10 0 2 4
  let sg6 := jsonSnapMargin "snap_margin_tight_reject" 8 0 2 4
  let sg7 := jsonSnapDecoys "decoy_quarantine_5_pass" [0, 3, 12, 5, 1]
  let sg8 := jsonSnapDecoys "decoy_quarantine_phantom_reject" [4, 0, -1, 2, 7]

  "{\n" ++
  "  \"schema\": \"counterexample_engine.golden_vectors.v1\",\n" ++
  "  \"lean_toolchain\": \"leanprover/lean4:v4.37.0\",\n" ++
  "  \"total_vectors\": 20,\n" ++
  "  \"spectral_cases\": [\n" ++ String.intercalate ",\n" [sp1, sp2, sp3, sp4, sp5, sp6, sp7, sp8] ++ "\n  ],\n" ++
  "  \"e8_motif_cases\": [\n" ++ String.intercalate ",\n" [e1, e2, e3, e4] ++ "\n  ],\n" ++
  "  \"snap_gate_cases\": [\n" ++ String.intercalate ",\n" [sg1, sg2, sg3, sg4, sg5, sg6, sg7, sg8] ++ "\n  ]\n" ++
  "}\n"

end EmitGoldenVectors

def main : IO Unit := do
  let outDir : System.FilePath := ".." / "artifacts"
  IO.FS.createDirAll outDir
  let outPath : System.FilePath := outDir / "golden_vectors.json"
  IO.FS.writeFile outPath EmitGoldenVectors.buildPayload
  IO.println s!"Wrote 20 golden vectors to {outPath}"
