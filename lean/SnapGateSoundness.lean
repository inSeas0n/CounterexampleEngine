/-
  SnapGateSoundness.lean — Pure-Init Lean 4.37.0 Exact Integer LDL^T PSD,
  Lipschitz Snap-Margin & Zero-Phantom Decoy Quarantine Soundness Library
  for CounterexampleEngine v1.0.0.

  ZERO Mathlib, ZERO `sorryAx`, ZERO `Classical.choice`, ZERO `native_decide`,
  ZERO `Lean.ofReduceBool`, ZERO `grind`.
  Proves 15 constructive theorems covering:
    1. Unscaled integer 2x2 LDL^T PSD & strict PD soundness + executable checker
    2. Arbitrary-dimension recursive n x n exact integer Schur / LDL^T PSD soundness
    3. Exact integer & scaled Lipschitz snap-margin separation soundness
    4. Zero-phantom decoy quarantine & batch decoy certification soundness
-/

namespace SnapGateSoundness

-- ============================================================================
-- PART 1: CONSTRUCTIVE INTEGER ARITHMETIC & 2x2 UNSCALED LDL^T PSD SOUNDNESS
-- ============================================================================

private theorem int_sq_nonneg (x : Int) : 0 ≤ x * x := by
  match x with
  | Int.ofNat n => exact Int.natCast_nonneg (n * n)
  | Int.negSucc n =>
    have h : Int.negSucc n * Int.negSucc n = Int.ofNat ((n + 1) * (n + 1)) := rfl
    rw [h]
    exact Int.natCast_nonneg ((n + 1) * (n + 1))

private theorem int_sq_pos_of_ne_zero (x : Int) (hx : x ≠ 0) : 0 < x * x := by
  match x with
  | Int.ofNat 0 => exact False.elim (hx rfl)
  | Int.ofNat (n + 1) =>
    exact Int.mul_pos (Int.natCast_pos.mpr (Nat.succ_pos n)) (Int.natCast_pos.mpr (Nat.succ_pos n))
  | Int.negSucc n =>
    have h : Int.negSucc n * Int.negSucc n = Int.ofNat ((n + 1) * (n + 1)) := rfl
    rw [h]
    exact Int.natCast_pos.mpr (Nat.mul_pos (Nat.succ_pos n) (Nat.succ_pos n))

private theorem int_pos_of_mul_pos_left (a q : Int) (ha : 0 < a) (h : 0 < a * q) : 0 < q := by
  match q with
  | Int.ofNat 0 =>
    rw [show Int.ofNat 0 = (0 : Int) from rfl, Int.mul_zero] at h
    exact False.elim (Int.lt_irrefl 0 h)
  | Int.ofNat (n + 1) =>
    exact Int.natCast_pos.mpr (Nat.succ_pos n)
  | Int.negSucc n =>
    have hneg : Int.negSucc n = -(Int.ofNat (n + 1)) := rfl
    rw [hneg, Int.mul_neg] at h
    have hpos : 0 < a * Int.ofNat (n + 1) :=
      Int.mul_pos ha (Int.natCast_pos.mpr (Nat.succ_pos n))
    have hlt0 : -(a * Int.ofNat (n + 1)) < 0 := by
      have h1 := Int.add_lt_add_right hpos (-(a * Int.ofNat (n + 1)))
      rw [Int.zero_add, Int.add_right_neg] at h1
      exact h1
    exact False.elim (Int.lt_irrefl 0 (Int.lt_trans h hlt0))

private theorem int_add_pos_nonneg {u v : Int} (hu : 0 < u) (hv : 0 ≤ v) : 0 < u + v := by
  have h1 := Int.add_le_add_left hv u
  rw [Int.add_zero] at h1
  exact Int.lt_of_lt_of_le hu h1

private theorem int_add_nonneg_pos {u v : Int} (hu : 0 ≤ u) (hv : 0 < v) : 0 < u + v := by
  rw [Int.add_comm]
  exact int_add_pos_nonneg hv hu

private theorem int_sq_expand_add (u v : Int) :
    (u + v) * (u + v) = u * u + (u * v + u * v) + v * v := by
  rw [Int.add_mul, Int.mul_add, Int.mul_add, Int.mul_comm v u]
  rw [Int.add_assoc (u * u), ← Int.add_assoc (u * v), ← Int.add_assoc (u * u)]

private theorem int_mul_pair_sq (u v : Int) : (u * v) * (u * v) = u * (u * (v * v)) := by
  calc (u * v) * (u * v)
      = u * (v * (u * v)) := Int.mul_assoc u v (u * v)
    _ = u * ((u * v) * v) := by rw [Int.mul_comm v (u * v)]
    _ = u * (u * (v * v)) := by rw [Int.mul_assoc u v v]

private theorem int_mul_pair_sq_alt (u v : Int) : (u * v) * (u * v) = (u * u) * (v * v) := by
  rw [int_mul_pair_sq, ← Int.mul_assoc]

/-- Exact unscaled 2x2 symmetric integer quadratic form `a*x^2 + 2*b*x*y + c*y^2`. -/
def quad2 (a b c x y : Int) : Int :=
  a * (x * x) + 2 * b * (x * y) + c * (y * y)

/-- Cleared-denominator 2x2 LDL^T algebraic identity. -/
theorem ldlt2_scaled_identity (a b c x y : Int) :
    a * quad2 a b c x y =
      (a * x + b * y) * (a * x + b * y) + (a * c - b * b) * (y * y) := by
  unfold quad2
  have h1 : a * (a * (x * x)) = (a * x) * (a * x) := (int_mul_pair_sq a x).symm
  have h2 : a * (2 * b * (x * y)) = (a * x) * (b * y) + (a * x) * (b * y) := by
    have htwo : (2 : Int) * b = b + b := by
      rw [show (2 : Int) = 1 + 1 from rfl, Int.add_mul, Int.one_mul]
    have hterm : a * (b * (x * y)) = (a * x) * (b * y) := by
      calc a * (b * (x * y))
          = (a * b) * (x * y) := (Int.mul_assoc a b (x * y)).symm
        _ = a * (b * (x * y)) := Int.mul_assoc a b (x * y)
        _ = a * ((b * x) * y) := by rw [← Int.mul_assoc b x y]
        _ = a * ((x * b) * y) := by rw [Int.mul_comm b x]
        _ = a * (x * (b * y)) := by rw [Int.mul_assoc x b y]
        _ = (a * x) * (b * y) := (Int.mul_assoc a x (b * y)).symm
    rw [htwo, Int.add_mul, Int.mul_add, hterm]
  have h3 : (b * y) * (b * y) = (b * b) * (y * y) := int_mul_pair_sq_alt b y
  have h4 : a * (c * (y * y)) = (a * c) * (y * y) := (Int.mul_assoc a c (y * y)).symm
  rw [Int.mul_add, Int.mul_add, h1, h2, h4]
  rw [int_sq_expand_add, h3, Int.sub_eq_add_neg, Int.add_mul, Int.neg_mul]
  generalize (a * x) * (a * x) + ((a * x) * (b * y) + (a * x) * (b * y)) = p
  generalize (b * b) * (y * y) = q
  generalize (a * c) * (y * y) = r
  calc p + r
      = p + (0 + r) := by rw [Int.zero_add]
    _ = p + ((q + -q) + r) := by rw [Int.add_right_neg]
    _ = p + (q + (-q + r)) := by rw [Int.add_assoc q (-q) r]
    _ = p + (q + (r + -q)) := by rw [Int.add_comm (-q) r]
    _ = (p + q) + (r + -q) := (Int.add_assoc p q (r + -q)).symm

private theorem ldlt2_scaled_nonneg (a b c x y : Int) (hdet : 0 ≤ a * c - b * b) :
    0 ≤ a * quad2 a b c x y := by
  rw [ldlt2_scaled_identity]
  exact Int.add_nonneg (int_sq_nonneg (a * x + b * y)) (Int.mul_nonneg hdet (int_sq_nonneg y))

/-- Unscaled 2x2 integer LDL^T PSD soundness: `a > 0` and `a*c - b^2 >= 0` imply `quad2 >= 0`. -/
theorem ldlt2_psd_sound (a b c x y : Int) (ha : 0 < a) (hdet : 0 ≤ a * c - b * b) :
    0 ≤ quad2 a b c x y := by
  have hs : a * 0 ≤ a * quad2 a b c x y := by
    rw [Int.mul_zero]
    exact ldlt2_scaled_nonneg a b c x y hdet
  exact Int.le_of_mul_le_mul_left hs ha

/-- Strict 2x2 integer LDL^T PD soundness: `a > 0`, `a*c - b^2 > 0`, `(x,y) ≠ (0,0)` imply `quad2 > 0`. -/
theorem ldlt2_pd_sound (a b c x y : Int) (ha : 0 < a) (hdet : 0 < a * c - b * b)
    (hne : x ≠ 0 ∨ y ≠ 0) : 0 < quad2 a b c x y := by
  have hscaled : 0 < a * quad2 a b c x y := by
    rw [ldlt2_scaled_identity]
    match y with
    | Int.ofNat 0 =>
      have hy0 : Int.ofNat 0 = (0 : Int) := rfl
      rw [hy0] at hne ⊢
      have hx : x ≠ 0 := by
        cases hne with
        | inl h => exact h
        | inr h => exact False.elim (h rfl)
      rw [Int.mul_zero, Int.add_zero, Int.mul_zero, Int.mul_zero, Int.add_zero, int_mul_pair_sq_alt]
      exact Int.mul_pos (Int.mul_pos ha ha) (int_sq_pos_of_ne_zero x hx)
    | Int.ofNat (n + 1) =>
      have hypos : 0 < Int.ofNat (n + 1) * Int.ofNat (n + 1) :=
        Int.mul_pos (Int.natCast_pos.mpr (Nat.succ_pos n)) (Int.natCast_pos.mpr (Nat.succ_pos n))
      exact int_add_nonneg_pos (int_sq_nonneg _) (Int.mul_pos hdet hypos)
    | Int.negSucc n =>
      have hypos : 0 < Int.negSucc n * Int.negSucc n := by
        have h : Int.negSucc n * Int.negSucc n = Int.ofNat ((n + 1) * (n + 1)) := rfl
        rw [h]
        exact Int.natCast_pos.mpr (Nat.mul_pos (Nat.succ_pos n) (Nat.succ_pos n))
      exact int_add_nonneg_pos (int_sq_nonneg _) (Int.mul_pos hdet hypos)
  exact int_pos_of_mul_pos_left a (quad2 a b c x y) ha hscaled

/-- Decidable 2x2 LDL^T PSD checker (`0 < a` and `0 <= a*c - b^2`). -/
def checkLDLT2 (a b c : Int) : Bool :=
  decide (0 < a) && decide (0 ≤ a * c - b * b)

/-- Soundness of executable `checkLDLT2` for all `(x, y)`. -/
theorem checkLDLT2_sound (a b c : Int) (h : checkLDLT2 a b c = true) (x y : Int) :
    0 ≤ quad2 a b c x y := by
  unfold checkLDLT2 at h
  simp only [Bool.and_eq_true] at h
  exact ldlt2_psd_sound a b c x y (of_decide_eq_true h.1) (of_decide_eq_true h.2)

-- ============================================================================
-- PART 2: ARBITRARY-DIMENSION RECURSIVE n x n EXACT INTEGER LDL^T PSD SOUNDNESS
-- ============================================================================

def dotL : List Int → List Int → Int
  | [], _ => 0
  | _ :: _, [] => 0
  | a :: as, b :: bs => a * b + dotL as bs

def matVecL : List (List Int) → List Int → List Int
  | [], _ => []
  | r :: rs, v => dotL r v :: matVecL rs v

def quadMatL (M : List (List Int)) (x : List Int) : Int :=
  dotL x (matVecL M x)

/-- Weighted sum-of-squares form of an explicit integer `L D L^T` factorization. -/
def ldltWeightedSOS : List Int → List (List Int) → List Int → Int
  | [], _, _ => 0
  | _ :: _, [], _ => 0
  | d :: ds, row :: rows, x =>
      let z := dotL row x
      d * (z * z) + ldltWeightedSOS ds rows x

/-- Any explicit `L D L^T` factorization with non-negative pivot weights `d >= 0` is PSD. -/
theorem ldlt_weighted_sos_nonneg :
    ∀ (ds : List Int) (rows : List (List Int)) (x : List Int),
      (∀ d ∈ ds, 0 ≤ d) → 0 ≤ ldltWeightedSOS ds rows x
  | [], _, _, _ => Int.le_refl 0
  | _ :: _, [], _, _ => Int.le_refl 0
  | d :: ds, row :: rows, x, hall => by
    simp only [ldltWeightedSOS]
    have hd : 0 ≤ d := hall d (List.mem_cons_self ..)
    have hrest : 0 ≤ ldltWeightedSOS ds rows x :=
      ldlt_weighted_sos_nonneg ds rows x (fun y hy => hall y (List.mem_cons_of_mem d hy))
    exact Int.add_nonneg (Int.mul_nonneg hd (int_sq_nonneg (dotL row x))) hrest

private theorem dotL_nil_right : ∀ u : List Int, dotL u [] = 0
  | [] => rfl
  | _ :: _ => rfl

private theorem dotL_comm : ∀ u v : List Int, dotL u v = dotL v u
  | [], [] => rfl
  | [], _ :: _ => rfl
  | _ :: _, [] => rfl
  | a :: as, b :: bs => by
    simp only [dotL, Int.mul_comm a b, dotL_comm as bs]

/-- Row-level cleared-denominator Schur complement entry: `a * c_j - b_i * b_j`. -/
def subScaledRow (a bi : Int) : List Int → List Int → List Int
  | [], _ => []
  | _ :: _, [] => []
  | c :: cs, b :: bs => (a * c - bi * b) :: subScaledRow a bi cs bs

def schurMatAux (a : Int) (bFull : List Int) : List Int → List (List Int) → List (List Int)
  | [], _ => []
  | _ :: _, [] => []
  | bi :: bis, crow :: crows => subScaledRow a bi crow bFull :: schurMatAux a bFull bis crows

/-- Cleared-denominator Schur complement `a * C - b * b^T` of a bordered matrix. -/
def schurMat (a : Int) (b : List Int) (C : List (List Int)) : List (List Int) :=
  schurMatAux a b b C

/-- Symmetric bordered block quadratic form `a*x0^2 + 2*x0*(b·xr) + xr^T C xr`. -/
def blockQuad (a : Int) (b : List Int) (C : List (List Int)) (x0 : Int) (xr : List Int) : Int :=
  a * (x0 * x0) + 2 * x0 * dotL b xr + quadMatL C xr

private theorem int_sub_add_sub (p q r s : Int) : (p - q) + (r - s) = (p + r) - (q + s) := by
  rw [Int.sub_eq_add_neg, Int.sub_eq_add_neg, Int.sub_eq_add_neg, Int.neg_add]
  calc (p + -q) + (r + -s)
      = p + (-q + (r + -s)) := Int.add_assoc p (-q) (r + -s)
    _ = p + ((r + -q) + -s) := by
        rw [← Int.add_assoc (-q) r (-s), Int.add_comm (-q) r]
    _ = p + (r + (-q + -s)) := by rw [Int.add_assoc r (-q) (-s)]
    _ = (p + r) + (-q + -s) := (Int.add_assoc p r (-q + -s)).symm

private theorem dotL_subScaledRow (a bi : Int) :
    ∀ (crow bFull v : List Int),
      crow.length = bFull.length →
      dotL (subScaledRow a bi crow bFull) v = a * dotL crow v - bi * dotL bFull v
  | [], [], _, _ => by
    simp only [subScaledRow, dotL, Int.mul_zero, Int.sub_self]
  | [], _ :: _, _, hlen => by cases hlen
  | _ :: _, [], _, hlen => by cases hlen
  | _ :: _, _ :: _, [], _ => by
    simp only [subScaledRow, dotL, Int.mul_zero, Int.sub_self]
  | c :: cs, b :: bs, x :: xs, hlen => by
    have htail : cs.length = bs.length := Nat.succ.inj hlen
    simp only [subScaledRow, dotL]
    rw [dotL_subScaledRow a bi cs bs xs htail]
    rw [Int.sub_eq_add_neg, Int.add_mul, Int.neg_mul, ← Int.sub_eq_add_neg]
    rw [Int.mul_assoc a c x, Int.mul_assoc bi b x]
    rw [int_sub_add_sub, Int.mul_add, Int.mul_add]

private theorem dotL_matVecL_schurMatAux (a : Int) (bFull v : List Int) :
    ∀ (bis : List Int) (C : List (List Int)) (u : List Int),
      bis.length = C.length →
      (∀ r ∈ C, r.length = bFull.length) →
      dotL u (matVecL (schurMatAux a bFull bis C) v) =
        a * dotL u (matVecL C v) - dotL u bis * dotL bFull v
  | [], [], u, _, _ => by
    simp only [schurMatAux, matVecL, dotL_nil_right, Int.mul_zero, Int.zero_mul, Int.sub_self]
  | [], _ :: _, _, hlen, _ => by cases hlen
  | _ :: _, [], _, hlen, _ => by cases hlen
  | _ :: _, _ :: _, [], _, _ => by
    simp only [dotL, Int.mul_zero, Int.zero_mul, Int.sub_self]
  | bi :: bs, crow :: cs, ui :: us, hlen, hrows => by
    have htail : bs.length = cs.length := Nat.succ.inj hlen
    have hcrow : crow.length = bFull.length := hrows crow (List.mem_cons_self ..)
    have hcs : ∀ r ∈ cs, r.length = bFull.length := fun r hr => hrows r (List.mem_cons_of_mem crow hr)
    simp only [schurMatAux, matVecL, dotL]
    rw [dotL_subScaledRow a bi crow bFull v hcrow]
    rw [dotL_matVecL_schurMatAux a bFull v bs cs us htail hcs]
    have hterm : ui * (a * dotL crow v - bi * dotL bFull v) =
        a * (ui * dotL crow v) - (ui * bi) * dotL bFull v := by
      rw [Int.sub_eq_add_neg, Int.mul_add, Int.mul_neg, ← Int.sub_eq_add_neg]
      rw [← Int.mul_assoc ui a (dotL crow v), Int.mul_comm ui a, Int.mul_assoc a ui (dotL crow v)]
      rw [← Int.mul_assoc ui bi (dotL bFull v)]
    rw [hterm, int_sub_add_sub, Int.mul_add, Int.add_mul]

/-- Exact cleared-denominator block Schur complement identity for arbitrary dimension `n`. -/
theorem blockQuad_schur_identity (a : Int) (b : List Int) (C : List (List Int))
    (x0 : Int) (xr : List Int)
    (hlen : b.length = C.length) (hrows : ∀ r ∈ C, r.length = b.length) :
    a * blockQuad a b C x0 xr =
      (a * x0 + dotL b xr) * (a * x0 + dotL b xr) + quadMatL (schurMat a b C) xr := by
  unfold blockQuad quadMatL schurMat
  rw [dotL_matVecL_schurMatAux a b xr b C xr hlen hrows, dotL_comm xr b]
  generalize dotL b xr = d
  generalize dotL xr (matVecL C xr) = qC
  have h1 : a * (a * (x0 * x0)) = (a * x0) * (a * x0) := (int_mul_pair_sq a x0).symm
  have h2 : a * (2 * x0 * d) = (a * x0) * d + (a * x0) * d := by
    have htwo : (2 : Int) * x0 = x0 + x0 := by
      rw [show (2 : Int) = 1 + 1 from rfl, Int.add_mul, Int.one_mul]
    rw [htwo, Int.add_mul, Int.mul_add, ← Int.mul_assoc a x0 d]
  rw [Int.mul_add, Int.mul_add, h1, h2, int_sq_expand_add, Int.sub_eq_add_neg]
  generalize (a * x0) * (a * x0) + ((a * x0) * d + (a * x0) * d) = p
  generalize d * d = dd
  generalize a * qC = aq
  calc p + aq
      = p + (0 + aq) := by rw [Int.zero_add]
    _ = p + ((dd + -dd) + aq) := by rw [Int.add_right_neg]
    _ = p + (dd + (-dd + aq)) := by rw [Int.add_assoc dd (-dd) aq]
    _ = p + (dd + (aq + -dd)) := by rw [Int.add_comm (-dd) aq]
    _ = (p + dd) + (aq + -dd) := (Int.add_assoc p dd (aq + -dd)).symm

/-- Inductive Schur-complement step: `a > 0` and PSD Schur complement imply bordered block is PSD. -/
theorem schur_step_psd_sound (a : Int) (b : List Int) (C : List (List Int))
    (ha : 0 < a) (hlen : b.length = C.length) (hrows : ∀ r ∈ C, r.length = b.length)
    (hschur : ∀ xr : List Int, 0 ≤ quadMatL (schurMat a b C) xr)
    (x0 : Int) (xr : List Int) :
    0 ≤ blockQuad a b C x0 xr := by
  have hscaled : a * 0 ≤ a * blockQuad a b C x0 xr := by
    rw [Int.mul_zero, blockQuad_schur_identity a b C x0 xr hlen hrows]
    exact Int.add_nonneg (int_sq_nonneg (a * x0 + dotL b xr)) (hschur xr)
  exact Int.le_of_mul_le_mul_left hscaled ha

/-- Peel first column from the trailing rows of an `n x n` matrix. -/
def splitCol0 : List (List Int) → Option (List Int × List (List Int))
  | [] => some ([], [])
  | [] :: _ => none
  | (h :: t) :: rest =>
      match splitCol0 rest with
      | none => none
      | some (col0, tailMat) => some (h :: col0, t :: tailMat)

def allRowLen (k : Nat) : List (List Int) → Bool
  | [] => true
  | r :: rs => decide (r.length = k) && allRowLen k rs

private theorem allRowLen_sound (k : Nat) :
    ∀ (M : List (List Int)), allRowLen k M = true → ∀ r ∈ M, r.length = k
  | [], _, _, hr => by cases hr
  | r :: rs, h, x, hx => by
    simp only [allRowLen, Bool.and_eq_true] at h
    cases List.mem_cons.mp hx with
    | inl heq =>
      subst heq
      exact of_decide_eq_true h.1
    | inr hmem =>
      exact allRowLen_sound k rs h.2 x hmem

private theorem splitCol0_len :
    ∀ (rest : List (List Int)) (col0 : List Int) (C : List (List Int)),
      splitCol0 rest = some (col0, C) → col0.length = C.length
  | [], _, _, h => by
    injection h with hpair
    injection hpair with h1 h2
    subst h1; subst h2; rfl
  | [] :: _, _, _, h => by cases h
  | (a :: t) :: rs, col0, C, h => by
    unfold splitCol0 at h
    cases hrec : splitCol0 rs with
    | none => rw [hrec] at h; cases h
    | some p =>
      rw [hrec] at h
      injection h with hpair
      injection hpair with h1 h2
      subst h1; subst h2
      simp only [List.length_cons]
      exact congrArg Nat.succ (splitCol0_len rs p.1 p.2 hrec)

private theorem dotL_matVecL_splitCol0 (x0 : Int) (xr : List Int) :
    ∀ (rest : List (List Int)) (col0 : List Int) (C : List (List Int)) (u : List Int),
      splitCol0 rest = some (col0, C) →
      dotL u (matVecL rest (x0 :: xr)) = x0 * dotL u col0 + dotL u (matVecL C xr)
  | [], _, _, u, h => by
    injection h with hpair
    injection hpair with h1 h2
    subst h1; subst h2
    simp only [matVecL, dotL_nil_right, Int.mul_zero, Int.add_zero]
  | [] :: _, _, _, _, h => by cases h
  | (a :: t) :: rs, col0, C, [], h => by
    unfold splitCol0 at h
    cases hrec : splitCol0 rs with
    | none => rw [hrec] at h; cases h
    | some p =>
      rw [hrec] at h
      injection h with hpair
      injection hpair with h1 h2
      subst h1; subst h2
      simp only [dotL, Int.mul_zero, Int.add_zero]
  | (a :: t) :: rs, col0, C, ui :: us, h => by
    unfold splitCol0 at h
    cases hrec : splitCol0 rs with
    | none => rw [hrec] at h; cases h
    | some p =>
      rw [hrec] at h
      injection h with hpair
      injection hpair with h1 h2
      subst h1; subst h2
      simp only [matVecL, dotL]
      rw [dotL_matVecL_splitCol0 x0 xr rs p.1 p.2 us hrec]
      have hfirst : ui * (a * x0 + dotL t xr) = x0 * (ui * a) + ui * dotL t xr := by
        rw [Int.mul_add, ← Int.mul_assoc ui a x0, Int.mul_comm (ui * a) x0]
      rw [hfirst, Int.mul_add]
      generalize x0 * (ui * a) = t1
      generalize ui * dotL t xr = t2
      generalize x0 * dotL us p.1 = t3
      generalize dotL us (matVecL p.2 xr) = t4
      calc (t1 + t2) + (t3 + t4)
          = t1 + (t2 + (t3 + t4)) := Int.add_assoc t1 t2 (t3 + t4)
        _ = t1 + ((t3 + t2) + t4) := by rw [← Int.add_assoc t2 t3 t4, Int.add_comm t2 t3]
        _ = t1 + (t3 + (t2 + t4)) := by rw [Int.add_assoc t3 t2 t4]
        _ = (t1 + t3) + (t2 + t4) := (Int.add_assoc t1 t3 (t2 + t4)).symm

private theorem quadMatL_cons_eq_blockQuad (a : Int) (b : List Int) (rest : List (List Int))
    (C : List (List Int)) (x0 : Int) (xr : List Int)
    (hsplit : splitCol0 rest = some (b, C)) :
    quadMatL ((a :: b) :: rest) (x0 :: xr) = blockQuad a b C x0 xr := by
  unfold quadMatL blockQuad
  simp only [matVecL, dotL]
  rw [dotL_matVecL_splitCol0 x0 xr rest b C xr hsplit, dotL_comm xr b]
  have h1 : x0 * (a * x0 + dotL b xr) = a * (x0 * x0) + x0 * dotL b xr := by
    rw [Int.mul_add, ← Int.mul_assoc x0 a x0, Int.mul_comm x0 a, Int.mul_assoc a x0 x0]
  have htwo : 2 * x0 * dotL b xr = x0 * dotL b xr + x0 * dotL b xr := by
    rw [show (2 : Int) = 1 + 1 from rfl, Int.add_mul, Int.one_mul, Int.add_mul]
  rw [h1, htwo, ← Int.add_assoc, Int.add_assoc (a * (x0 * x0))]
  rfl

/-- Structural-recursion exact integer `n x n` Schur / LDL^T PSD checker (ZERO `WellFounded.fix`). -/
def checkRecLDLTPsdAux : Nat → List (List Int) → Bool
  | _, [] => true
  | 0, _ :: _ => false
  | _ + 1, [] :: _ => false
  | fuel + 1, (a :: b) :: rest =>
      match splitCol0 rest with
      | none => false
      | some (col0, C) =>
          decide (0 < a) &&
          decide (col0 = b) &&
          allRowLen b.length C &&
          checkRecLDLTPsdAux fuel (schurMat a b C)

/-- Top-level executable recursive `n x n` exact integer LDL^T PSD checker. -/
def checkRecLDLTPsd (M : List (List Int)) : Bool :=
  checkRecLDLTPsdAux M.length M

private theorem checkRecLDLTPsdAux_sound :
    ∀ (fuel : Nat) (M : List (List Int)),
      checkRecLDLTPsdAux fuel M = true → ∀ (x : List Int), 0 ≤ quadMatL M x
  | _, [], _, x => by
    unfold quadMatL matVecL
    cases x <;> exact Int.le_refl 0
  | 0, _ :: _, h, _ => by cases h
  | _ + 1, [] :: _, h, _ => by cases h
  | _ + 1, (a :: b) :: rest, h, [] => by
    unfold quadMatL; exact Int.le_refl 0
  | fuel + 1, (a :: b) :: rest, h, x0 :: xr => by
    unfold checkRecLDLTPsdAux at h
    cases hsplit : splitCol0 rest with
    | none => rw [hsplit] at h; cases h
    | some p =>
      rcases p with ⟨col0, C⟩
      rw [hsplit] at h
      simp only [Bool.and_eq_true] at h
      have ha : 0 < a := of_decide_eq_true h.1.1.1
      have hcol : col0 = b := of_decide_eq_true h.1.1.2
      have hrows : ∀ r ∈ C, r.length = b.length := allRowLen_sound b.length C h.1.2
      have hsub : checkRecLDLTPsdAux fuel (schurMat a b C) = true := h.2
      have hlen_col : col0.length = C.length := splitCol0_len rest col0 C hsplit
      rw [hcol] at hlen_col hsplit
      have hih : ∀ yr : List Int, 0 ≤ quadMatL (schurMat a b C) yr :=
        checkRecLDLTPsdAux_sound fuel (schurMat a b C) hsub
      rw [quadMatL_cons_eq_blockQuad a b rest C x0 xr hsplit]
      exact schur_step_psd_sound a b C ha hlen_col hrows hih x0 xr

/-- Unconditional recursive `n x n` exact integer LDL^T PSD soundness for all `x : List Int`. -/
theorem checkRecLDLTPsd_sound (M : List (List Int)) (h : checkRecLDLTPsd M = true)
    (x : List Int) : 0 ≤ quadMatL M x :=
  checkRecLDLTPsdAux_sound M.length M h x

-- ============================================================================
-- PART 3: LIPSCHITZ SNAP-MARGIN SEPARATION SOUNDNESS
-- ============================================================================

private theorem int_lt_of_sub_le_lt {x_hat x_true m : Int}
    (hdiff : x_hat - x_true ≤ m) (hgt : m < x_hat) : 0 < x_true := by
  have h1 : x_hat ≤ m + x_true := by
    have hadd := Int.add_le_add_right hdiff x_true
    rw [Int.sub_eq_add_neg, Int.add_assoc, Int.add_left_neg, Int.add_zero] at hadd
    exact hadd
  have h2 : m + 0 < m + x_true := by
    rw [Int.add_zero]
    exact Int.lt_of_lt_of_le hgt h1
  have h3 := Int.add_lt_add_left h2 (-m)
  rw [← Int.add_assoc, Int.add_left_neg, Int.zero_add, ← Int.add_assoc, Int.add_left_neg, Int.zero_add] at h3
  exact h3

/-- Core Lipschitz snap-margin soundness (matches Z3 Law C2):
    `eps >= 0`, `lip >= 1`, `x_hat - x_true <= lip * eps`, and `x_hat > lip * eps` imply
    `1 <= x_true`, `1 <= x_true + lip * eps`, and `1 <= lip * x_true`. -/
theorem lipschitz_snap_margin_sound (x_hat x_true eps lip : Int)
    (heps : 0 ≤ eps) (hlip : 1 ≤ lip)
    (hbound : x_hat - x_true ≤ lip * eps) (hmargin : lip * eps < x_hat) :
    1 ≤ x_true ∧ 1 ≤ x_true + lip * eps ∧ 1 ≤ lip * x_true := by
  have hpos : 0 < x_true := int_lt_of_sub_le_lt hbound hmargin
  have h1 : 1 ≤ x_true := hpos
  have hle_nn : 0 ≤ lip * eps := Int.mul_nonneg (Int.le_trans (Int.natCast_nonneg 1) hlip) heps
  have h2 : 1 ≤ x_true + lip * eps := by
    have ha := Int.add_le_add_left hle_nn x_true
    rw [Int.add_zero] at ha
    exact Int.le_trans h1 ha
  have h3 : 1 ≤ lip * x_true := by
    have hmul := Int.mul_le_mul_of_nonneg_right hlip (Int.le_of_lt hpos)
    rw [Int.one_mul] at hmul
    exact Int.le_trans h1 hmul
  exact ⟨h1, h2, h3⟩

private theorem lipschitz_snap_threshold_sound (x_hat x_true tau eps lip : Int)
    (hbound : x_hat - x_true ≤ lip * eps) (hmargin : tau + lip * eps < x_hat) :
    tau < x_true := by
  have h1 : x_hat ≤ lip * eps + x_true := by
    have ha := Int.add_le_add_right hbound x_true
    rw [Int.sub_eq_add_neg, Int.add_assoc, Int.add_left_neg, Int.add_zero] at ha
    exact ha
  have h2 : lip * eps + tau < lip * eps + x_true := by
    rw [Int.add_comm (lip * eps) tau]
    exact Int.lt_of_lt_of_le hmargin h1
  have h3 := Int.add_lt_add_left h2 (-(lip * eps))
  rw [← Int.add_assoc, Int.add_left_neg, Int.zero_add, ← Int.add_assoc, Int.add_left_neg, Int.zero_add] at h3
  exact h3

/-- Cleared-denominator rational Lipschitz snap-margin soundness for exact scale `S > 0`. -/
theorem scaled_lipschitz_snap_sound (S x_hat x_true tau lip eps : Int)
    (hS : 0 < S)
    (hbound : S * x_hat - S * x_true ≤ lip * eps)
    (hmargin : S * tau + lip * eps < S * x_hat) :
    tau < x_true := by
  have hSt : S * tau < S * x_true :=
    lipschitz_snap_threshold_sound (S * x_hat) (S * x_true) (S * tau) eps lip hbound hmargin
  have hdiff : 0 < S * (x_true - tau) := by
    rw [Int.sub_eq_add_neg, Int.mul_add, Int.mul_neg]
    have ha := Int.add_lt_add_right hSt (-(S * tau))
    rw [Int.add_right_neg] at ha
    exact ha
  have hpos : 0 < x_true - tau := int_pos_of_mul_pos_left S (x_true - tau) hS hdiff
  have ha := Int.add_lt_add_right hpos tau
  rw [Int.zero_add, Int.sub_eq_add_neg, Int.add_assoc, Int.add_left_neg, Int.add_zero] at ha
  exact ha

/-- Executable Lipschitz snap-margin checker. -/
def checkSnapMargin (x_hat tau lip eps : Int) : Bool :=
  decide (0 ≤ eps) && decide (0 ≤ lip) && decide (tau + lip * eps < x_hat)

/-- Soundness of executable `checkSnapMargin`. -/
theorem checkSnapMargin_sound (x_hat x_true tau lip eps : Int)
    (h : checkSnapMargin x_hat tau lip eps = true)
    (hbound : x_hat - x_true ≤ lip * eps) :
    tau < x_true := by
  unfold checkSnapMargin at h
  simp only [Bool.and_eq_true] at h
  exact lipschitz_snap_threshold_sound x_hat x_true tau eps lip hbound (of_decide_eq_true h.2)

-- ============================================================================
-- PART 4: ZERO-PHANTOM DECOY QUARANTINE SOUNDNESS
-- ============================================================================

/-- Non-negative decoy objective plus non-negative tolerance `tau >= 0` never crosses below `0`. -/
theorem decoy_nonneg_margin_sound (f_decoy tau : Int) (hf : 0 ≤ f_decoy) (htau : 0 ≤ tau) :
    0 ≤ f_decoy + tau ∧ ¬ (f_decoy + tau < 0) := by
  have hnn : 0 ≤ f_decoy + tau := Int.add_nonneg hf htau
  exact ⟨hnn, fun hlt => Int.lt_irrefl 0 (Int.lt_of_le_of_lt hnn hlt)⟩

/-- Zero-phantom decoy quarantine theorem: if every valid witness of a true conjecture (decoy)
    satisfies `0 <= obj w`, then no sound certification gate (`hypValid w ∧ obj w < 0`) can
    ever certify a phantom counterexample. -/
theorem decoy_quarantine_zero_phantom {W : Type} (hypValid : W → Prop) (obj : W → Int)
    (hTrueConjecture : ∀ w, hypValid w → 0 ≤ obj w)
    (w : W) (hHyp : hypValid w) (hClaim : obj w < 0) : False := by
  have hnn : 0 ≤ obj w := hTrueConjecture w hHyp
  exact Int.lt_irrefl 0 (Int.lt_of_le_of_lt hnn hClaim)

/-- Executable batch decoy quarantine verifier: asserts every decoy score is `>= 0`. -/
def checkAllDecoysQuarantined : List Int → Bool
  | [] => true
  | v :: vs => decide (0 ≤ v) && checkAllDecoysQuarantined vs

/-- Soundness of `checkAllDecoysQuarantined`: every inspected decoy score is non-negative. -/
theorem checkAllDecoysQuarantined_sound :
    ∀ (vals : List Int), checkAllDecoysQuarantined vals = true → ∀ v ∈ vals, 0 ≤ v
  | [], _, _, hv => by cases hv
  | u :: us, h, v, hv => by
    simp only [checkAllDecoysQuarantined, Bool.and_eq_true] at h
    cases List.mem_cons.mp hv with
    | inl heq =>
      subst heq
      exact of_decide_eq_true h.1
    | inr hmem =>
      exact checkAllDecoysQuarantined_sound us h.2 v hmem

/-- Batch zero-phantom quarantine guarantee with tolerance `tau >= 0`. -/
theorem decoy_batch_zero_phantoms (vals : List Int) (tau : Int)
    (hcheck : checkAllDecoysQuarantined vals = true) (htau : 0 ≤ tau) :
    ∀ v ∈ vals, 0 ≤ v + tau ∧ ¬ (v + tau < 0) := fun v hv =>
  decoy_nonneg_margin_sound v tau (checkAllDecoysQuarantined_sound vals hcheck v hv) htau

end SnapGateSoundness
