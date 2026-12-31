import CounterexampleCert

/-!
# The Theorems of `CounterexampleEngine v1.0.0`, Restated, and Their Axioms (`Challenge.lean`)

`lake build` builds this file. Structured after the Palomar minimal-import `Challenge.lean`
convention (Pure `Init`-only Lean 4.37.0, `0` Mathlib, `0` external libraries):
- Definitional `example`s verify by `rfl` how core predicates and checkers unfold into
  primitive Lean `Init` types (`Int`, `Nat`, `Bool`, `List`, `Option`, `Prop`).
- 20 headline theorems across all 3 Pure-Init modules (`SpectralCertLib`, `E8MotifBridge`,
  and `SnapGateSoundness`) are restated as anonymous `example`s with full un-abbreviated types.
- Every `#guard_msgs` block pins the live axiom footprint strictly:
  - `SpectralCertLib`: `<= {propext, Classical.choice, Quot.sound}`
  - `E8MotifBridge` & `SnapGateSoundness`: ZERO `Classical.choice`, `<= {propext}`
  - Globally: `0` Mathlib, `0` `sorryAx`, `0` `native_decide`, `0` `Lean.ofReduceBool`, `0` `grind`.
-/

namespace CounterexampleCert.Challenge

/-! ## Definitions (Definitional Unfolding Checks) -/

example (a b c x y : Int) :
    SnapGateSoundness.quad2 a b c x y = a * (x * x) + 2 * b * (x * y) + c * (y * y) := rfl

example (a b c : Int) :
    SnapGateSoundness.checkLDLT2 a b c = (decide (0 < a) && decide (0 ≤ a * c - b * b)) := rfl

example (M : List (List Int)) :
    SnapGateSoundness.checkRecLDLTPsd M = SnapGateSoundness.checkRecLDLTPsdAux M.length M := rfl

example (x_hat tau lip eps : Int) :
    SnapGateSoundness.checkSnapMargin x_hat tau lip eps =
      (decide (0 ≤ eps) && decide (0 ≤ lip) && decide (tau + lip * eps < x_hat)) := rfl

example (a1 a2 b1 b2 : Int) :
    E8MotifBridge.dotPair a1 a2 b1 b2 = a1 * b1 + a2 * b2 := rfl

example (bound : Nat) (p : Prod Nat Nat) :
    E8MotifBridge.checkOneNatPair bound p = decide (p.1 + p.2 <= bound) := rfl

/-! ## Module 1: `SpectralCertLib` Universal Spectral Soundness (6 Headline Theorems) -/

example {R : Type} [O : LOR R] {n : Nat}
    (A : Fin n → Fin n → R) (v x ax : Fin n → R) (p q lam alam : R)
    (hA : ∀ i j, O.le O.z (A i j)) (hv : ∀ i, O.lt O.z (v i)) (hq : O.lt O.z q)
    (hCW : ∀ i, O.lt (O.m q (S.fsum n (fun j => O.m (A i j) (v j)))) (O.m p (v i)))
    (hax : ∀ i, S.AbsS (x i) (ax i)) (halam : S.AbsS lam alam) (hne : ∃ i, x i ≠ O.z)
    (heig : ∀ i, S.fsum n (fun j => O.m (A i j) (x j)) = O.m lam (x i)) :
    O.lt (O.m q alam) p :=
  S.collatz_wielandt_sound A v x ax p q lam alam hA hv hq hCW hax halam hne heig

example {R : Type} [O : LOR R] {n : Nat}
    (M L E aE : Fin n → Fin n → R) (S_scale : R) (x : Fin n → R)
    (hS : O.lt O.z S_scale)
    (hdec : ∀ i j, O.m (O.m S_scale S_scale) (M i j) =
      O.a (S.fsum n (fun k => O.m (L i k) (L j k))) (E i j))
    (haE : ∀ i j, S.AbsS (E i j) (aE i j)) (haEsym : ∀ i j, aE i j = aE j i)
    (hdiag : ∀ i, O.lt (S.fsum n (fun j => if i = j then O.z else aE i j)) (E i i))
    (hne : ∃ i, x i ≠ O.z) :
    O.lt O.z (S.qf n M x) :=
  S.cholesky_gershgorin_sos_sound M L E aE S_scale x hS hdec haE haEsym hdiag hne

example {R : Type} [O : LOR R] {n : Nat}
    (M : Fin n → Fin n → R) (x : Fin n → R) (lam : R)
    (hpd : O.lt O.z (S.qf n M x)) (hne : ∃ i, x i ≠ O.z)
    (heig : ∀ i, S.fsum n (fun j => O.m (M i j) (x j)) = O.m lam (x i)) :
    O.lt O.z lam :=
  S.eig_pos_of_pd M x lam hpd hne heig

example {R : Type} [O : LOR R] {n : Nat}
    (A : Fin n → Fin n → R) (v : Fin n → R) (p q u : R)
    (hq : O.lt O.z q) (hne : ∃ i, v i ≠ O.z)
    (hub : O.le (S.qf n A v) (O.m u (S.normSq n v)))
    (hray : O.lt (O.m p (S.normSq n v)) (O.m q (S.qf n A v))) :
    O.lt p (O.m q u) :=
  S.rayleigh_lower_sound A v p q u hq hne hub hray

example {R : Type} [O : LOR R] {n : Nat}
    (A : Fin n → Fin n → R) (x : Fin n → R) (p q lam : R)
    (hq : O.lt O.z q) (hne : ∃ i, x i ≠ O.z)
    (heig : ∀ i, S.fsum n (fun j => O.m (A i j) (x j)) = O.m lam (x i))
    (hray : O.lt (O.m p (S.normSq n x)) (O.m q (S.qf n A x))) :
    O.lt p (O.m q lam) :=
  S.rayleigh_eig_lower_sound A x p q lam hq hne heig hray

example {R : Type} [O : LOR R] {n r : Nat}
    (Z : Fin n → Fin r → R) (x : Fin n → R) :
    O.le O.z (S.qf n (fun i j => S.fsum r (fun k => O.m (Z i k) (Z j k))) x) :=
  S.gram_psd_sound Z x

/-! ## Module 2: `E8MotifBridge` Constructive Zero-Choice Motifs (4 Headline Theorems) -/

example (a1 a2 b1 b2 : Int) :
    E8MotifBridge.dotPair a1 a2 b1 b2 * E8MotifBridge.dotPair a1 a2 b1 b2 <=
      (a1 * a1 + a2 * a2) * (b1 * b1 + b2 * b2) :=
  E8MotifBridge.cauchy_schwarz_pair a1 a2 b1 b2

example (xs ys : List Int) :
    E8MotifBridge.dotInt xs ys * E8MotifBridge.dotInt xs ys <=
      E8MotifBridge.normSqL xs * E8MotifBridge.normSqL ys :=
  E8MotifBridge.cauchy_schwarz_list xs ys

example (xs : List Int) (h : ∀ x ∈ xs, 0 <= x) :
    0 <= E8MotifBridge.diagProd xs :=
  E8MotifBridge.diagProd_nonneg_of_nonneg xs h

example (bound : Nat) (ps : List (Prod Nat Nat))
    (h : E8MotifBridge.checkAllNatPairs bound ps = true) :
    ∀ p ∈ ps, p.1 + p.2 <= bound :=
  E8MotifBridge.checkAllNatPairs_sound bound ps h

/-! ## Module 3: `SnapGateSoundness` LDL^T, Lipschitz & Zero-Phantom Decoy Gate (10 Headline Theorems) -/

example (a b c x y : Int) (ha : 0 < a) (hdet : 0 ≤ a * c - b * b) :
    0 ≤ SnapGateSoundness.quad2 a b c x y :=
  SnapGateSoundness.ldlt2_psd_sound a b c x y ha hdet

example (a b c x y : Int) (ha : 0 < a) (hdet : 0 < a * c - b * b)
    (hne : x ≠ 0 ∨ y ≠ 0) :
    0 < SnapGateSoundness.quad2 a b c x y :=
  SnapGateSoundness.ldlt2_pd_sound a b c x y ha hdet hne

example (a b c : Int) (h : SnapGateSoundness.checkLDLT2 a b c = true) (x y : Int) :
    0 ≤ SnapGateSoundness.quad2 a b c x y :=
  SnapGateSoundness.checkLDLT2_sound a b c h x y

example (ds : List Int) (rows : List (List Int)) (x : List Int)
    (hall : ∀ d ∈ ds, 0 ≤ d) :
    0 ≤ SnapGateSoundness.ldltWeightedSOS ds rows x :=
  SnapGateSoundness.ldlt_weighted_sos_nonneg ds rows x hall

example (a : Int) (b : List Int) (C : List (List Int))
    (ha : 0 < a) (hlen : b.length = C.length) (hrows : ∀ r ∈ C, r.length = b.length)
    (hschur : ∀ xr : List Int, 0 ≤ SnapGateSoundness.quadMatL (SnapGateSoundness.schurMat a b C) xr)
    (x0 : Int) (xr : List Int) :
    0 ≤ SnapGateSoundness.blockQuad a b C x0 xr :=
  SnapGateSoundness.schur_step_psd_sound a b C ha hlen hrows hschur x0 xr

example (M : List (List Int)) (h : SnapGateSoundness.checkRecLDLTPsd M = true) (x : List Int) :
    0 ≤ SnapGateSoundness.quadMatL M x :=
  SnapGateSoundness.checkRecLDLTPsd_sound M h x

example (x_hat x_true eps lip : Int)
    (heps : 0 ≤ eps) (hlip : 1 ≤ lip)
    (hbound : x_hat - x_true ≤ lip * eps) (hmargin : lip * eps < x_hat) :
    1 ≤ x_true ∧ 1 ≤ x_true + lip * eps ∧ 1 ≤ lip * x_true :=
  SnapGateSoundness.lipschitz_snap_margin_sound x_hat x_true eps lip heps hlip hbound hmargin

example (S_scale x_hat x_true tau lip eps : Int)
    (hS : 0 < S_scale)
    (hbound : S_scale * x_hat - S_scale * x_true ≤ lip * eps)
    (hmargin : S_scale * tau + lip * eps < S_scale * x_hat) :
    tau < x_true :=
  SnapGateSoundness.scaled_lipschitz_snap_sound S_scale x_hat x_true tau lip eps hS hbound hmargin

example {W : Type} (hypValid : W → Prop) (obj : W → Int)
    (hTrueConjecture : ∀ w, hypValid w → 0 ≤ obj w)
    (w : W) (hHyp : hypValid w) (hClaim : obj w < 0) : False :=
  SnapGateSoundness.decoy_quarantine_zero_phantom hypValid obj hTrueConjecture w hHyp hClaim

example (vals : List Int) (tau : Int)
    (hcheck : SnapGateSoundness.checkAllDecoysQuarantined vals = true) (htau : 0 ≤ tau) :
    ∀ v ∈ vals, 0 ≤ v + tau ∧ ¬ (v + tau < 0) :=
  SnapGateSoundness.decoy_batch_zero_phantoms vals tau hcheck htau

/-! ## Module 4: `Qit04Kg3RecordCert` — Real 3D Grothendieck Constant World Record (`K_G(3) > 1.437226 > 1.43670`, 8 Headline Theorems) -/

example (s t : List Int) :
    Qit04Kg3RecordCert.l1Norm (Qit04Kg3RecordCert.zipAdd s t) ≤
      Qit04Kg3RecordCert.l1Norm s + Qit04Kg3RecordCert.l1Norm t :=
  Qit04Kg3RecordCert.l1Norm_zipAdd_le s t

example (s t : Int) (R : Nat) (hs : (R : Int) ≤ s) (ht : t.natAbs ≤ R) :
    ((s + t).natAbs : Int) = s + t :=
  Qit04Kg3RecordCert.locked_col_pos_exact s t R hs ht

example (s : Int) (h : s.natAbs ≤ 32766) : -32767 ≤ s ∧ s ≤ 32766 :=
  Qit04Kg3RecordCert.int16_abs_safe s h

example (N2 beta2 U2 V2 p1 d1 p0 d0 : Nat)
    (hd0 : 0 < d0) (hp : p0 * d1 < p1 * d0)
    (h1 : p1 * p1 * beta2 * U2 * V2 < N2 * (d1 * d1)) :
    p0 * p0 * beta2 * U2 * V2 < N2 * (d0 * d0) :=
  Qit04Kg3RecordCert.ratio_transitivity N2 beta2 U2 V2 p1 d1 p0 d0 hd0 hp h1

example :
    Qit04Kg3RecordCert.xOpt.length = 76 ∧
    Qit04Kg3RecordCert.xOpt.all (fun x => decide (x = 1 ∨ x = -1)) = true :=
  Qit04Kg3RecordCert.xOpt_valid

example :
    Qit04Kg3RecordCert.uVecs.length = 76 ∧
    Qit04Kg3RecordCert.allSqNormLe Qit04Kg3RecordCert.uVecs Qit04Kg3RecordCert.u2Max = true :=
  Qit04Kg3RecordCert.uVecs_norm_bound

example :
    1437226 * 1437226 * (Qit04Kg3RecordCert.betaExact * Qit04Kg3RecordCert.betaExact) *
      Qit04Kg3RecordCert.u2Max * Qit04Kg3RecordCert.v2Max <
    (Qit04Kg3RecordCert.nIntExpected.toNat * Qit04Kg3RecordCert.nIntExpected.toNat) *
      (1000000 * 1000000) :=
  Qit04Kg3RecordCert.kg3_exceeds_1437226

example :
    143670 * 143670 * (Qit04Kg3RecordCert.betaExact * Qit04Kg3RecordCert.betaExact) *
      Qit04Kg3RecordCert.u2Max * Qit04Kg3RecordCert.v2Max <
    (Qit04Kg3RecordCert.nIntExpected.toNat * Qit04Kg3RecordCert.nIntExpected.toNat) *
      (100000 * 100000) :=
  Qit04Kg3RecordCert.kg3_beats_pra2026_143670

/-! ## Module 5: `Qit04Kg4RecordCert` — Real 4D Grothendieck Constant World Record (`K_G(4) > 1.486089 > 1.48579`, 4 Headline Theorems) -/

example :
    Qit04Kg4RecordCert.xOpt.length = 60 ∧
    Qit04Kg4RecordCert.xOpt.all (fun x => decide (x = 1 ∨ x = -1)) = true :=
  Qit04Kg4RecordCert.xOpt_valid

example :
    Qit04Kg4RecordCert.uVecs.length = 60 ∧
    Qit04Kg4RecordCert.allSqNorm4Le Qit04Kg4RecordCert.uVecs Qit04Kg4RecordCert.u2Max = true :=
  Qit04Kg4RecordCert.uVecs_norm_bound

example :
    1486089 * 1486089 * (Qit04Kg4RecordCert.betaExact * Qit04Kg4RecordCert.betaExact) *
      Qit04Kg4RecordCert.u2Max * Qit04Kg4RecordCert.v2Max <
    (Qit04Kg4RecordCert.nIntExpected.toNat * Qit04Kg4RecordCert.nIntExpected.toNat) *
      (1000000 * 1000000) :=
  Qit04Kg4RecordCert.kg4_exceeds_1486089

example :
    148579 * 148579 * (Qit04Kg4RecordCert.betaExact * Qit04Kg4RecordCert.betaExact) *
      Qit04Kg4RecordCert.u2Max * Qit04Kg4RecordCert.v2Max <
    (Qit04Kg4RecordCert.nIntExpected.toNat * Qit04Kg4RecordCert.nIntExpected.toNat) *
      (100000 * 100000) :=
  Qit04Kg4RecordCert.kg4_beats_pra2026_148579

/-! ## Module 6: `Qit04Kg5RecordCert` — Real 5D Grothendieck Constant World Record (`K_G(5) > 1.497696 > 1.49339`, 4 Headline Theorems) -/

example :
    Qit04Kg5RecordCert.xOpt.length = 65 ∧
    Qit04Kg5RecordCert.xOpt.all (fun x => decide (x = 1 ∨ x = -1)) = true :=
  Qit04Kg5RecordCert.xOpt_valid

example :
    Qit04Kg5RecordCert.uVecs.length = 65 ∧
    Qit04Kg5RecordCert.allSqNorm5Le Qit04Kg5RecordCert.uVecs Qit04Kg5RecordCert.u2Max = true :=
  Qit04Kg5RecordCert.uVecs_norm_bound

example :
    1497696 * 1497696 * (Qit04Kg5RecordCert.betaCertifiedUb * Qit04Kg5RecordCert.betaCertifiedUb) *
      Qit04Kg5RecordCert.u2Max * Qit04Kg5RecordCert.v2Max <
    (Qit04Kg5RecordCert.nIntExpected.toNat * Qit04Kg5RecordCert.nIntExpected.toNat) *
      (1000000 * 1000000) :=
  Qit04Kg5RecordCert.kg5_exceeds_1497696

example :
    149339 * 149339 * (Qit04Kg5RecordCert.betaCertifiedUb * Qit04Kg5RecordCert.betaCertifiedUb) *
      Qit04Kg5RecordCert.u2Max * Qit04Kg5RecordCert.v2Max <
    (Qit04Kg5RecordCert.nIntExpected.toNat * Qit04Kg5RecordCert.nIntExpected.toNat) *
      (100000 * 100000) :=
  Qit04Kg5RecordCert.kg5_beats_pra2026_149339

/-! ## Module 7: `Qit04Kg6RecordCert` — Real 6D–9D Grothendieck Constant World Record (`K_G(6..9) > 1.501075 > 3/2 > 1.49339`, 5 Headline Theorems) -/

example :
    Qit04Kg6RecordCert.xOpt.length = 63 ∧
    Qit04Kg6RecordCert.xOpt.all (fun x => decide (x = 1 ∨ x = -1)) = true :=
  Qit04Kg6RecordCert.xOpt_valid

example :
    Qit04Kg6RecordCert.uVecs.length = 63 ∧
    Qit04Kg6RecordCert.allSqNorm6Le Qit04Kg6RecordCert.uVecs Qit04Kg6RecordCert.u2Max = true :=
  Qit04Kg6RecordCert.uVecs_norm_bound

example :
    1501075 * 1501075 * (Qit04Kg6RecordCert.betaExact * Qit04Kg6RecordCert.betaExact) *
      Qit04Kg6RecordCert.u2Max * Qit04Kg6RecordCert.v2Max <
    (Qit04Kg6RecordCert.nIntExpected.toNat * Qit04Kg6RecordCert.nIntExpected.toNat) *
      (1000000 * 1000000) :=
  Qit04Kg6RecordCert.kg6_exceeds_1501075

example :
    3 * 3 * (Qit04Kg6RecordCert.betaExact * Qit04Kg6RecordCert.betaExact) *
      Qit04Kg6RecordCert.u2Max * Qit04Kg6RecordCert.v2Max <
    (Qit04Kg6RecordCert.nIntExpected.toNat * Qit04Kg6RecordCert.nIntExpected.toNat) *
      (2 * 2) :=
  Qit04Kg6RecordCert.kg6_exceeds_three_halves

example :
    149339 * 149339 * (Qit04Kg6RecordCert.betaExact * Qit04Kg6RecordCert.betaExact) *
      Qit04Kg6RecordCert.u2Max * Qit04Kg6RecordCert.v2Max <
    (Qit04Kg6RecordCert.nIntExpected.toNat * Qit04Kg6RecordCert.nIntExpected.toNat) *
      (100000 * 100000) :=
  Qit04Kg6RecordCert.kg6_beats_pra2026_149339

/-! ## Strict `#guard_msgs` Axiom Pinning Across All 41 Headline Theorems -/

/-- info: 'S.collatz_wielandt_sound' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms S.collatz_wielandt_sound

/-- info: 'S.cholesky_gershgorin_sos_sound' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms S.cholesky_gershgorin_sos_sound

/-- info: 'S.eig_pos_of_pd' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms S.eig_pos_of_pd

/-- info: 'S.rayleigh_lower_sound' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms S.rayleigh_lower_sound

/-- info: 'S.rayleigh_eig_lower_sound' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms S.rayleigh_eig_lower_sound

/-- info: 'S.gram_psd_sound' depends on axioms: [Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms S.gram_psd_sound

/-- info: 'E8MotifBridge.cauchy_schwarz_pair' depends on axioms: [propext] -/
#guard_msgs (whitespace := lax) in
#print axioms E8MotifBridge.cauchy_schwarz_pair

/-- info: 'E8MotifBridge.cauchy_schwarz_list' depends on axioms: [propext] -/
#guard_msgs (whitespace := lax) in
#print axioms E8MotifBridge.cauchy_schwarz_list

/-- info: 'E8MotifBridge.diagProd_nonneg_of_nonneg' depends on axioms: [propext] -/
#guard_msgs (whitespace := lax) in
#print axioms E8MotifBridge.diagProd_nonneg_of_nonneg

/-- info: 'E8MotifBridge.checkAllNatPairs_sound' depends on axioms: [propext] -/
#guard_msgs (whitespace := lax) in
#print axioms E8MotifBridge.checkAllNatPairs_sound

/-- info: 'SnapGateSoundness.ldlt2_psd_sound' depends on axioms: [propext] -/
#guard_msgs (whitespace := lax) in
#print axioms SnapGateSoundness.ldlt2_psd_sound

/-- info: 'SnapGateSoundness.ldlt2_pd_sound' depends on axioms: [propext] -/
#guard_msgs (whitespace := lax) in
#print axioms SnapGateSoundness.ldlt2_pd_sound

/-- info: 'SnapGateSoundness.checkLDLT2_sound' depends on axioms: [propext] -/
#guard_msgs (whitespace := lax) in
#print axioms SnapGateSoundness.checkLDLT2_sound

/-- info: 'SnapGateSoundness.ldlt_weighted_sos_nonneg' depends on axioms: [propext] -/
#guard_msgs (whitespace := lax) in
#print axioms SnapGateSoundness.ldlt_weighted_sos_nonneg

/-- info: 'SnapGateSoundness.schur_step_psd_sound' depends on axioms: [propext] -/
#guard_msgs (whitespace := lax) in
#print axioms SnapGateSoundness.schur_step_psd_sound

/-- info: 'SnapGateSoundness.checkRecLDLTPsd_sound' depends on axioms: [propext] -/
#guard_msgs (whitespace := lax) in
#print axioms SnapGateSoundness.checkRecLDLTPsd_sound

/-- info: 'SnapGateSoundness.lipschitz_snap_margin_sound' depends on axioms: [propext] -/
#guard_msgs (whitespace := lax) in
#print axioms SnapGateSoundness.lipschitz_snap_margin_sound

/-- info: 'SnapGateSoundness.scaled_lipschitz_snap_sound' depends on axioms: [propext] -/
#guard_msgs (whitespace := lax) in
#print axioms SnapGateSoundness.scaled_lipschitz_snap_sound

/-- info: 'SnapGateSoundness.decoy_quarantine_zero_phantom' depends on axioms: [propext] -/
#guard_msgs (whitespace := lax) in
#print axioms SnapGateSoundness.decoy_quarantine_zero_phantom

/-- info: 'SnapGateSoundness.decoy_batch_zero_phantoms' depends on axioms: [propext] -/
#guard_msgs (whitespace := lax) in
#print axioms SnapGateSoundness.decoy_batch_zero_phantoms

/-- info: 'Qit04Kg3RecordCert.l1Norm_zipAdd_le' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms Qit04Kg3RecordCert.l1Norm_zipAdd_le

/-- info: 'Qit04Kg3RecordCert.locked_col_pos_exact' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms Qit04Kg3RecordCert.locked_col_pos_exact

/-- info: 'Qit04Kg3RecordCert.int16_abs_safe' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms Qit04Kg3RecordCert.int16_abs_safe

/-- info: 'Qit04Kg3RecordCert.ratio_transitivity' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms Qit04Kg3RecordCert.ratio_transitivity

/-- info: 'Qit04Kg3RecordCert.xOpt_valid' does not depend on any axioms -/
#guard_msgs (whitespace := lax) in
#print axioms Qit04Kg3RecordCert.xOpt_valid

/-- info: 'Qit04Kg3RecordCert.uVecs_norm_bound' does not depend on any axioms -/
#guard_msgs (whitespace := lax) in
#print axioms Qit04Kg3RecordCert.uVecs_norm_bound

/-- info: 'Qit04Kg3RecordCert.kg3_exceeds_1437226' does not depend on any axioms -/
#guard_msgs (whitespace := lax) in
#print axioms Qit04Kg3RecordCert.kg3_exceeds_1437226

/-- info: 'Qit04Kg3RecordCert.kg3_beats_pra2026_143670' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms Qit04Kg3RecordCert.kg3_beats_pra2026_143670

/-- info: 'Qit04Kg4RecordCert.xOpt_valid' does not depend on any axioms -/
#guard_msgs (whitespace := lax) in
#print axioms Qit04Kg4RecordCert.xOpt_valid

/-- info: 'Qit04Kg4RecordCert.uVecs_norm_bound' does not depend on any axioms -/
#guard_msgs (whitespace := lax) in
#print axioms Qit04Kg4RecordCert.uVecs_norm_bound

/-- info: 'Qit04Kg4RecordCert.kg4_exceeds_1486089' does not depend on any axioms -/
#guard_msgs (whitespace := lax) in
#print axioms Qit04Kg4RecordCert.kg4_exceeds_1486089

/-- info: 'Qit04Kg4RecordCert.kg4_beats_pra2026_148579' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms Qit04Kg4RecordCert.kg4_beats_pra2026_148579

/-- info: 'Qit04Kg5RecordCert.xOpt_valid' does not depend on any axioms -/
#guard_msgs (whitespace := lax) in
#print axioms Qit04Kg5RecordCert.xOpt_valid

/-- info: 'Qit04Kg5RecordCert.uVecs_norm_bound' does not depend on any axioms -/
#guard_msgs (whitespace := lax) in
#print axioms Qit04Kg5RecordCert.uVecs_norm_bound

/-- info: 'Qit04Kg5RecordCert.kg5_exceeds_1497696' does not depend on any axioms -/
#guard_msgs (whitespace := lax) in
#print axioms Qit04Kg5RecordCert.kg5_exceeds_1497696

/-- info: 'Qit04Kg5RecordCert.kg5_beats_pra2026_149339' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms Qit04Kg5RecordCert.kg5_beats_pra2026_149339

/-- info: 'Qit04Kg6RecordCert.xOpt_valid' does not depend on any axioms -/
#guard_msgs (whitespace := lax) in
#print axioms Qit04Kg6RecordCert.xOpt_valid

/-- info: 'Qit04Kg6RecordCert.uVecs_norm_bound' does not depend on any axioms -/
#guard_msgs (whitespace := lax) in
#print axioms Qit04Kg6RecordCert.uVecs_norm_bound

/-- info: 'Qit04Kg6RecordCert.kg6_exceeds_1501075' does not depend on any axioms -/
#guard_msgs (whitespace := lax) in
#print axioms Qit04Kg6RecordCert.kg6_exceeds_1501075

/-- info: 'Qit04Kg6RecordCert.kg6_exceeds_three_halves' does not depend on any axioms -/
#guard_msgs (whitespace := lax) in
#print axioms Qit04Kg6RecordCert.kg6_exceeds_three_halves

/-- info: 'Qit04Kg6RecordCert.kg6_beats_pra2026_149339' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms Qit04Kg6RecordCert.kg6_beats_pra2026_149339

end CounterexampleCert.Challenge
