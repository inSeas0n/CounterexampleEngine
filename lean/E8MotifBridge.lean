/-
  E8MotifBridge.lean — Pure-Init Lean 4 Constructive E8 Proof-Canon Reuse Library
  for CounterexampleEngine.

  ZERO Mathlib, ZERO `sorryAx`, ZERO `Classical.choice`, ZERO `native_decide`.
  Provides verified cross-repo E8 proof primitives (`int_sq_nonneg`, `normSqL`,
  `dotInt`, `diagProd`, `quadForm_expand`, arbitrary-length `cauchy_schwarz_list`,
  and structural pair-checker soundness) cleanly alongside `SpectralCertLib.lean`.
-/

namespace E8MotifBridge

theorem int_sq_nonneg (x : Int) : 0 <= x * x := by
  match x with
  | Int.ofNat n => exact Int.natCast_nonneg (n * n)
  | Int.negSucc n =>
    have h : Int.negSucc n * Int.negSucc n = Int.ofNat ((n + 1) * (n + 1)) := rfl
    rw [h]
    exact Int.natCast_nonneg ((n + 1) * (n + 1))

theorem int_sq_pos_of_pos (x : Int) (hx : 0 < x) : 0 < x * x :=
  Int.mul_pos hx hx

theorem int_le_of_mul_le_mul_pos (c a b : Int) (hc : 0 < c) (h : c * a <= c * b) : a <= b :=
  Int.le_of_mul_le_mul_left h hc

private theorem int_sq_eq_zero_imp (x : Int) (h : x * x = 0) : x = 0 := by
  match x with
  | Int.ofNat 0 => rfl
  | Int.ofNat (n + 1) =>
    have hpos : 0 < Int.ofNat (n + 1) * Int.ofNat (n + 1) :=
      Int.mul_pos (Int.natCast_pos.mpr (Nat.succ_pos n)) (Int.natCast_pos.mpr (Nat.succ_pos n))
    rw [h] at hpos
    exact False.elim (Int.lt_irrefl 0 hpos)
  | Int.negSucc n =>
    have hpos : 0 < Int.negSucc n * Int.negSucc n := by
      have heq : Int.negSucc n * Int.negSucc n = Int.ofNat ((n + 1) * (n + 1)) := rfl
      rw [heq]
      exact Int.natCast_pos.mpr (Nat.mul_pos (Nat.succ_pos n) (Nat.succ_pos n))
    rw [h] at hpos
    exact False.elim (Int.lt_irrefl 0 hpos)

private theorem int_add_eq_zero_of_nonneg {a b : Int} (ha : 0 <= a) (hb : 0 <= b) (hab : a + b = 0) :
    a = 0 ∧ b = 0 := by
  have ha_le : a <= 0 := by
    have h := Int.add_le_add_left hb a
    rw [Int.add_zero, hab] at h
    exact h
  have ha0 : a = 0 := Int.le_antisymm ha_le ha
  rw [ha0, Int.zero_add] at hab
  exact ⟨ha0, hab⟩

def minInt (a b : Int) : Int :=
  if a <= b then a else b

theorem minInt_le_left (a b : Int) : minInt a b <= a := by
  unfold minInt
  split
  · exact Int.le_refl a
  · next h => exact Int.le_of_lt (Int.lt_of_not_ge h)

theorem minInt_le_right (a b : Int) : minInt a b <= b := by
  unfold minInt
  split
  · next h => exact h
  · exact Int.le_refl b

def normSqL : List Int -> Int
  | [] => 0
  | x :: xs => x * x + normSqL xs

theorem normSqL_nonneg : ∀ xs : List Int, 0 <= normSqL xs
  | [] => Int.le_refl 0
  | x :: xs => by
    simp only [normSqL]
    exact Int.add_nonneg (int_sq_nonneg x) (normSqL_nonneg xs)

def dotPair (a1 a2 b1 b2 : Int) : Int :=
  a1 * b1 + a2 * b2

theorem dotPair_comm (a1 a2 b1 b2 : Int) : dotPair a1 a2 b1 b2 = dotPair b1 b2 a1 a2 := by
  unfold dotPair
  rw [Int.mul_comm a1 b1, Int.mul_comm a2 b2]

def dotInt : List Int -> List Int -> Int
  | [], _ => 0
  | _, [] => 0
  | x :: xs, y :: ys => x * y + dotInt xs ys

def scaleList (c : Int) : List Int -> List Int
  | [] => []
  | x :: xs => (c * x) :: scaleList c xs

theorem dotInt_scale_left (c : Int) : ∀ xs ys : List Int, dotInt (scaleList c xs) ys = c * dotInt xs ys
  | [], [] => by simp [scaleList, dotInt]
  | [], _ :: _ => by simp [scaleList, dotInt]
  | _ :: _, [] => by simp [scaleList, dotInt]
  | x :: xs, y :: ys => by
    simp only [scaleList, dotInt, dotInt_scale_left c xs ys]
    rw [Int.mul_add, Int.mul_assoc]

private theorem normSqL_zero_imp_dot_zero :
    ∀ xs ys : List Int, normSqL xs = 0 -> dotInt xs ys = 0
  | [], _, _ => rfl
  | _ :: _, [], _ => rfl
  | x :: xs, y :: ys, h => by
    simp only [normSqL] at h
    have hboth := int_add_eq_zero_of_nonneg (int_sq_nonneg x) (normSqL_nonneg xs) h
    have hx0 : x = 0 := int_sq_eq_zero_imp x hboth.1
    have hrest : dotInt xs ys = 0 := normSqL_zero_imp_dot_zero xs ys hboth.2
    simp only [dotInt, hx0, hrest, Int.zero_mul, Int.add_zero]

def diagProd : List Int -> Int
  | [] => 1
  | x :: xs => x * diagProd xs

theorem diagProd_nonneg_of_nonneg : ∀ xs : List Int, (∀ x ∈ xs, 0 <= x) -> 0 <= diagProd xs
  | [], _ => Int.natCast_nonneg 1
  | x :: xs, hall => by
    simp only [diagProd]
    have hx : 0 <= x := hall x (by simp)
    have hxs : 0 <= diagProd xs := diagProd_nonneg_of_nonneg xs (fun y hy => hall y (by simp [hy]))
    exact Int.mul_nonneg hx hxs

def quadForm (a b c x y : Int) : Int :=
  a * (x * x) + 2 * b * (x * y) + c * (y * y)

theorem quadForm_expand (a b c x y : Int) :
    quadForm a b c x y = a * (x * x) + b * (x * y) + b * (x * y) + c * (y * y) := by
  unfold quadForm
  have h2 : (2 : Int) * b * (x * y) = b * (x * y) + b * (x * y) := by
    rw [show (2 : Int) = 1 + 1 from rfl, Int.add_mul, Int.one_mul, Int.add_mul]
  rw [h2, ← Int.add_assoc]

private theorem mul_four_perm (u v w z : Int) : (u * v) * (w * z) = (u * z) * (w * v) := by
  calc (u * v) * (w * z)
      = u * (v * (w * z)) := Int.mul_assoc u v (w * z)
    _ = u * ((w * z) * v) := by rw [Int.mul_comm v (w * z)]
    _ = u * (w * (z * v)) := by rw [Int.mul_assoc w z v]
    _ = u * (w * (v * z)) := by rw [Int.mul_comm z v]
    _ = u * ((w * v) * z) := by rw [← Int.mul_assoc w v z]
    _ = u * (z * (w * v)) := by rw [Int.mul_comm (w * v) z]
    _ = (u * z) * (w * v) := (Int.mul_assoc u z (w * v)).symm

private theorem sq_mul_pair (u v : Int) : (u * v) * (u * v) = (u * u) * (v * v) := by
  have h := mul_four_perm u v v u
  rw [Int.mul_comm v u] at h
  exact h

private theorem int_add_sq_form (u v : Int) : (u + v) * (u + v) = u * u + (u * v + u * v) + v * v := by
  rw [Int.add_mul, Int.mul_add, Int.mul_add, Int.mul_comm v u]
  rw [Int.add_assoc (u * u), ← Int.add_assoc (u * v), ← Int.add_assoc (u * u)]

private theorem int_sub_sq_form (u v : Int) : (u - v) * (u - v) = u * u + -(u * v + u * v) + v * v := by
  rw [Int.sub_eq_add_neg, Int.add_mul, Int.mul_add, Int.mul_add]
  rw [Int.mul_neg, Int.neg_mul, Int.neg_mul, Int.mul_neg, Int.neg_neg, Int.mul_comm v u]
  rw [Int.add_assoc (u * u), ← Int.add_assoc (-(u * v)), ← Int.neg_add, ← Int.add_assoc (u * u)]

private theorem cancel_cross_sum (t1 t2 t3 t4 tc : Int) :
    (t1 + tc + t2) + (t3 + -tc + t4) = (t1 + t2) + (t3 + t4) := by
  calc (t1 + tc + t2) + (t3 + -tc + t4)
      = ((t1 + t2) + tc) + ((t3 + t4) + -tc) := by
        rw [Int.add_assoc t1 tc t2, Int.add_comm tc t2, ← Int.add_assoc t1 t2 tc]
        rw [Int.add_assoc t3 (-tc) t4, Int.add_comm (-tc) t4, ← Int.add_assoc t3 t4 (-tc)]
    _ = (t1 + t2) + (tc + (-tc + (t3 + t4))) := by
        rw [Int.add_assoc (t1 + t2) tc, Int.add_comm (t3 + t4) (-tc)]
    _ = (t1 + t2) + ((tc + -tc) + (t3 + t4)) := by
        rw [← Int.add_assoc tc (-tc) (t3 + t4)]
    _ = (t1 + t2) + (0 + (t3 + t4)) := by rw [Int.add_right_neg]
    _ = (t1 + t2) + (t3 + t4) := by rw [Int.zero_add]

private theorem lagrange_2d_identity (a1 a2 b1 b2 : Int) :
    dotPair a1 a2 b1 b2 * dotPair a1 a2 b1 b2 + (a1 * b2 - a2 * b1) * (a1 * b2 - a2 * b1) =
      (a1 * a1 + a2 * a2) * (b1 * b1 + b2 * b2) := by
  unfold dotPair
  have hcross : (a1 * b1) * (a2 * b2) = (a1 * b2) * (a2 * b1) := mul_four_perm a1 b1 a2 b2
  rw [int_add_sq_form, int_sub_sq_form, sq_mul_pair, sq_mul_pair, sq_mul_pair, sq_mul_pair, hcross]
  rw [cancel_cross_sum]
  rw [Int.add_mul, Int.mul_add, Int.mul_add]
  calc ((a1 * a1) * (b1 * b1) + (a2 * a2) * (b2 * b2)) + ((a1 * a1) * (b2 * b2) + (a2 * a2) * (b1 * b1))
      = (a1 * a1) * (b1 * b1) + ((a2 * a2) * (b2 * b2) + ((a1 * a1) * (b2 * b2) + (a2 * a2) * (b1 * b1))) :=
        Int.add_assoc _ _ _
    _ = (a1 * a1) * (b1 * b1) + ((a1 * a1) * (b2 * b2) + ((a2 * a2) * (b1 * b1) + (a2 * a2) * (b2 * b2))) := by
        rw [Int.add_comm ((a2 * a2) * (b2 * b2)), Int.add_assoc ((a1 * a1) * (b2 * b2))]
    _ = ((a1 * a1) * (b1 * b1) + (a1 * a1) * (b2 * b2)) + ((a2 * a2) * (b1 * b1) + (a2 * a2) * (b2 * b2)) :=
        (Int.add_assoc _ _ _).symm

theorem cauchy_schwarz_pair (a1 a2 b1 b2 : Int) :
    dotPair a1 a2 b1 b2 * dotPair a1 a2 b1 b2 <=
      (a1 * a1 + a2 * a2) * (b1 * b1 + b2 * b2) := by
  have hsq : 0 <= (a1 * b2 - a2 * b1) * (a1 * b2 - a2 * b1) := int_sq_nonneg (a1 * b2 - a2 * b1)
  have hle := Int.add_le_add_left hsq (dotPair a1 a2 b1 b2 * dotPair a1 a2 b1 b2)
  rw [Int.add_zero, lagrange_2d_identity] at hle
  exact hle

private theorem cs_step_scaled_identity (x y A B D : Int) :
    A * ((x * y + D) * (x * y + D)) + ((y * A - x * D) * (y * A - x * D) + (x * x + A) * (A * B - D * D)) =
      A * ((x * x + A) * (y * y + B)) := by
  have hxy : A * ((x * y) * (x * y)) = (A * (x * x)) * (y * y) := by
    rw [sq_mul_pair, ← Int.mul_assoc]
  have hxd : (x * D) * (x * D) = (x * x) * (D * D) := sq_mul_pair x D
  have hya : (y * A) * (y * A) = (A * A) * (y * y) := by
    rw [sq_mul_pair, Int.mul_comm (y * y) (A * A)]
  have hcross : A * ((x * y) * D) = (y * A) * (x * D) := by
    calc A * ((x * y) * D)
        = A * (x * (y * D)) := by rw [Int.mul_assoc]
      _ = (A * y) * (x * D) := by
          rw [Int.mul_comm x (y * D), ← Int.mul_assoc, ← Int.mul_assoc A y D, Int.mul_assoc (A * y) D x, Int.mul_comm D x]
      _ = (y * A) * (x * D) := by rw [Int.mul_comm A y]
  have hl1 :
      A * ((x * y + D) * (x * y + D)) =
        (A * (x * x)) * (y * y) + ((y * A) * (x * D) + (y * A) * (x * D)) + A * (D * D) := by
    rw [int_add_sq_form, Int.mul_add, Int.mul_add, Int.mul_add, hxy, hcross]
  have hl2 :
      (y * A - x * D) * (y * A - x * D) =
        (A * A) * (y * y) + -((y * A) * (x * D) + (y * A) * (x * D)) + (x * x) * (D * D) := by
    rw [int_sub_sq_form, hya, hxd]
  have hl3 :
      (x * x + A) * (A * B - D * D) =
        ((x * x) * (A * B) + A * (A * B)) + (-((x * x) * (D * D)) + -(A * (D * D))) := by
    rw [Int.sub_eq_add_neg, Int.add_mul, Int.mul_add, Int.mul_add, Int.mul_neg, Int.mul_neg]
    calc ((x * x) * (A * B) + -((x * x) * (D * D))) + (A * (A * B) + -(A * (D * D)))
        = (x * x) * (A * B) + (-((x * x) * (D * D)) + (A * (A * B) + -(A * (D * D)))) :=
          Int.add_assoc _ _ _
      _ = (x * x) * (A * B) + (A * (A * B) + (-((x * x) * (D * D)) + -(A * (D * D)))) := by
          rw [← Int.add_assoc (-((x * x) * (D * D))), Int.add_comm (-((x * x) * (D * D))) (A * (A * B)), Int.add_assoc]
      _ = ((x * x) * (A * B) + A * (A * B)) + (-((x * x) * (D * D)) + -(A * (D * D))) :=
          (Int.add_assoc _ _ _).symm
  have hrhs :
      A * ((x * x + A) * (y * y + B)) =
        ((A * (x * x)) * (y * y) + (A * A) * (y * y)) + ((x * x) * (A * B) + A * (A * B)) := by
    rw [Int.add_mul, Int.mul_add, Int.mul_add, Int.mul_add, Int.mul_add, Int.mul_add]
    rw [← Int.mul_assoc A (x * x) (y * y), ← Int.mul_assoc A A (y * y)]
    have hxb : A * ((x * x) * B) = (x * x) * (A * B) := by
      rw [← Int.mul_assoc, Int.mul_comm A (x * x), Int.mul_assoc]
    rw [hxb]
    calc ((A * (x * x)) * (y * y) + (x * x) * (A * B)) + ((A * A) * (y * y) + A * (A * B))
        = (A * (x * x)) * (y * y) + ((x * x) * (A * B) + ((A * A) * (y * y) + A * (A * B))) :=
          Int.add_assoc _ _ _
      _ = (A * (x * x)) * (y * y) + ((A * A) * (y * y) + ((x * x) * (A * B) + A * (A * B))) := by
          rw [← Int.add_assoc ((x * x) * (A * B)), Int.add_comm ((x * x) * (A * B)) ((A * A) * (y * y)), Int.add_assoc]
      _ = ((A * (x * x)) * (y * y) + (A * A) * (y * y)) + ((x * x) * (A * B) + A * (A * B)) :=
          (Int.add_assoc _ _ _).symm
  rw [← Int.add_assoc, hl1, hl2, cancel_cross_sum, hl3, hrhs]
  generalize (A * (x * x)) * (y * y) = u1
  generalize A * (D * D) = d1
  generalize (A * A) * (y * y) = u2
  generalize (x * x) * (D * D) = d2
  generalize (x * x) * (A * B) + A * (A * B) = bsum
  calc ((u1 + d1) + (u2 + d2)) + (bsum + (-d2 + -d1))
      = ((u1 + u2) + (d1 + d2)) + (bsum + (-d2 + -d1)) := by
        have hre : (u1 + d1) + (u2 + d2) = (u1 + u2) + (d1 + d2) := by
          rw [Int.add_assoc u1 d1, ← Int.add_assoc d1 u2 d2, Int.add_comm d1 u2, Int.add_assoc u2 d1 d2, ← Int.add_assoc u1 u2]
        rw [hre]
    _ = (u1 + u2) + ((d1 + d2) + (bsum + (-d2 + -d1))) := Int.add_assoc _ _ _
    _ = (u1 + u2) + (bsum + ((d1 + d2) + (-d2 + -d1))) := by
        rw [← Int.add_assoc (d1 + d2) bsum, Int.add_comm (d1 + d2) bsum, Int.add_assoc bsum (d1 + d2)]
    _ = (u1 + u2) + (bsum + 0) := by
        have hzero : (d1 + d2) + (-d2 + -d1) = 0 := by
          rw [Int.add_assoc d1 d2 (-d2 + -d1), ← Int.add_assoc d2 (-d2) (-d1), Int.add_right_neg, Int.zero_add, Int.add_right_neg]
        rw [hzero]
    _ = (u1 + u2) + bsum := by rw [Int.add_zero]

/-- Arbitrary-length constructive Cauchy-Schwarz inequality over `List Int` (ZERO `Classical.choice`). -/
theorem cauchy_schwarz_list :
    ∀ xs ys : List Int, dotInt xs ys * dotInt xs ys <= normSqL xs * normSqL ys
  | [], _ => by
    simp only [dotInt, normSqL, Int.zero_mul]
    exact Int.le_refl 0
  | x :: xs, [] => by
    simp only [dotInt, normSqL, Int.mul_zero]
    exact Int.le_refl 0
  | x :: xs, y :: ys => by
    simp only [dotInt, normSqL]
    have hA_nn : 0 <= normSqL xs := normSqL_nonneg xs
    have hB_nn : 0 <= normSqL ys := normSqL_nonneg ys
    match hAval : normSqL xs with
    | Int.ofNat 0 =>
      have hD0 : dotInt xs ys = 0 := normSqL_zero_imp_dot_zero xs ys hAval
      rw [hD0, show Int.ofNat 0 = (0 : Int) from rfl, Int.add_zero, Int.add_zero, sq_mul_pair, Int.mul_add]
      have hxb : 0 <= (x * x) * normSqL ys := Int.mul_nonneg (int_sq_nonneg x) hB_nn
      have hle := Int.add_le_add_left hxb ((x * x) * (y * y))
      rw [Int.add_zero] at hle
      exact hle
    | Int.negSucc k =>
      rw [hAval] at hA_nn
      exact False.elim (Int.not_le.mpr (Int.negSucc_lt_zero k) hA_nn)
    | Int.ofNat (k + 1) =>
      have hA_pos : 0 < Int.ofNat (k + 1) := Int.natCast_pos.mpr (Nat.succ_pos k)
      have hih : dotInt xs ys * dotInt xs ys <= Int.ofNat (k + 1) * normSqL ys := by
        rw [← hAval]
        exact cauchy_schwarz_list xs ys
      have hdiff_nn : 0 <= Int.ofNat (k + 1) * normSqL ys - dotInt xs ys * dotInt xs ys := by
        have hsub := Int.add_le_add_right hih (-(dotInt xs ys * dotInt xs ys))
        rw [Int.add_right_neg, ← Int.sub_eq_add_neg] at hsub
        exact hsub
      have hterm1 :
          0 <= (y * Int.ofNat (k + 1) - x * dotInt xs ys) * (y * Int.ofNat (k + 1) - x * dotInt xs ys) :=
        int_sq_nonneg (y * Int.ofNat (k + 1) - x * dotInt xs ys)
      have hterm2 :
          0 <= (x * x + Int.ofNat (k + 1)) * (Int.ofNat (k + 1) * normSqL ys - dotInt xs ys * dotInt xs ys) :=
        Int.mul_nonneg (Int.add_nonneg (int_sq_nonneg x) (Int.natCast_nonneg (k + 1))) hdiff_nn
      have hsum_nn :
          0 <= (y * Int.ofNat (k + 1) - x * dotInt xs ys) * (y * Int.ofNat (k + 1) - x * dotInt xs ys) +
            (x * x + Int.ofNat (k + 1)) * (Int.ofNat (k + 1) * normSqL ys - dotInt xs ys * dotInt xs ys) :=
        Int.add_nonneg hterm1 hterm2
      have hscaled :=
        Int.add_le_add_left hsum_nn (Int.ofNat (k + 1) * ((x * y + dotInt xs ys) * (x * y + dotInt xs ys)))
      rw [Int.add_zero, cs_step_scaled_identity] at hscaled
      exact int_le_of_mul_le_mul_pos (Int.ofNat (k + 1)) _ _ hA_pos hscaled

def checkOneNatPair (bound : Nat) (p : Prod Nat Nat) : Bool :=
  decide (p.1 + p.2 <= bound)

theorem checkOneNatPair_sound (bound : Nat) (p : Prod Nat Nat) (h : checkOneNatPair bound p = true) :
    p.1 + p.2 <= bound := by
  unfold checkOneNatPair at h
  exact of_decide_eq_true h

def checkAllNatPairs (bound : Nat) : List (Prod Nat Nat) -> Bool
  | [] => true
  | p :: ps => checkOneNatPair bound p && checkAllNatPairs bound ps

theorem checkAllNatPairs_sound (bound : Nat) :
    ∀ ps : List (Prod Nat Nat), checkAllNatPairs bound ps = true -> ∀ p ∈ ps, p.1 + p.2 <= bound
  | [], _, _, hp => by cases hp
  | q :: qs, h, p, hp => by
    simp only [checkAllNatPairs, Bool.and_eq_true] at h
    cases List.mem_cons.mp hp with
    | inl heq =>
      subst heq
      exact checkOneNatPair_sound bound p h.1
    | inr hmem =>
      exact checkAllNatPairs_sound bound qs h.2 p hmem

def checkAllValid (pred : Nat -> Bool) : List Nat -> Bool
  | [] => true
  | x :: xs => pred x && checkAllValid pred xs

theorem checkAllValid_sound (pred : Nat -> Bool) :
    ∀ xs : List Nat, checkAllValid pred xs = true -> ∀ x ∈ xs, pred x = true
  | [], _, _, hx => by cases hx
  | y :: ys, h, x, hx => by
    simp only [checkAllValid, Bool.and_eq_true] at h
    cases List.mem_cons.mp hx with
    | inl heq =>
      subst heq
      exact h.1
    | inr hmem =>
      exact checkAllValid_sound pred ys h.2 x hmem

end E8MotifBridge
