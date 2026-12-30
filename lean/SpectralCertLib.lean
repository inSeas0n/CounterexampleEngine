/-
  SpectralCertLib.lean — Pure Init-Only Lean 4.36.0 Universal Spectral Soundness
  & Structural-Recursion Certificate Verification Library.

  ZERO Mathlib, ZERO `sorryAx`, ZERO `native_decide` (`Lean.ofReduceBool`).
  - Part 1 (`class LOR` + `namespace S`): Universal soundness theorems proved over
    ANY LinearOrderedCommRing `R` (`collatz_wielandt_sound`, `cholesky_gershgorin_sos_sound`,
    `eig_pos_of_pd`, `rayleigh_lower_sound`, `rayleigh_eig_lower_sound`, `gram_psd_sound`).
    Supplying `instance : LOR ℝ` via the Layer-B Mathlib wrapper bridges every
    kernel-checked integer certificate directly to real/Hermitian eigenvalues.
  - Part 2 (`namespace Check`): Pure structural-recursion executable checkers
    (ZERO `WellFounded.fix`, ZERO opaque `Array` indexing) so `by decide` reduces
    strictly inside Lean 4.36.0's trusted kernel in milliseconds.
-/

set_option linter.unusedVariables false

-- ============================================================================
-- PART 1: UNIVERSAL SPECTRAL SOUNDNESS OVER ANY LINEAR ORDERED COMM RING (LOR)
-- ============================================================================

class LOR (R : Type) where
  z : R
  o : R
  a : R → R → R
  n : R → R
  m : R → R → R
  le : R → R → Prop
  lt : R → R → Prop
  aa : ∀ x y w, a (a x y) w = a x (a y w)
  ac : ∀ x y, a x y = a y x
  za : ∀ x, a z x = x
  an : ∀ x, a x (n x) = z
  ma : ∀ x y w, m (m x y) w = m x (m y w)
  mc : ∀ x y, m x y = m y x
  om : ∀ x, m o x = x
  ld : ∀ x y w, m x (a y w) = a (m x y) (m x w)
  lr : ∀ x, le x x
  ltr : ∀ {x y w}, le x y → le y w → le x w
  las : ∀ {x y}, le x y → le y x → x = y
  ltot : ∀ x y, le x y ∨ le y x
  ltiff : ∀ x y, lt x y ↔ le x y ∧ ¬ le y x
  ala : ∀ {x y}, le x y → ∀ c, le (a c x) (a c y)
  mnn : ∀ {x y}, le z x → le z y → le z (m x y)
  mpos : ∀ {x y}, lt z x → lt z y → lt z (m x y)
  zlo : lt z o

namespace S

variable {R : Type} [O : LOR R]
local notation "𝟘" => O.z
local notation "𝟙" => O.o
local infixl:65 " ⊞ " => O.a
local prefix:75 "⊖" => O.n
local infixl:70 " ⊗ " => O.m
local infix:50 " ≼ " => O.le
local infix:50 " ≺ " => O.lt

def sub (x y : R) : R := x ⊞ (⊖y)
local infixl:65 " ⊝ " => sub

theorem az (x : R) : x ⊞ 𝟘 = x := by rw [O.ac, O.za]
theorem rd (x y w : R) : (x ⊞ y) ⊗ w = (x ⊗ w) ⊞ (y ⊗ w) := by
  rw [O.mc, O.ld, O.mc w x, O.mc w y]

theorem zm (x : R) : 𝟘 ⊗ x = 𝟘 := by
  have h : (𝟘 ⊗ x) ⊞ (𝟘 ⊗ x) = 𝟘 ⊗ x := by rw [← rd, O.za]
  have h2 := congrArg (fun w => (⊖(𝟘 ⊗ x)) ⊞ w) h
  rw [← O.aa, O.ac (⊖(𝟘 ⊗ x)), O.an, O.za] at h2; exact h2

theorem mz (x : R) : x ⊗ 𝟘 = 𝟘 := by rw [O.mc, zm]

theorem nm (x y : R) : (⊖x) ⊗ y = ⊖(x ⊗ y) := by
  have h : (x ⊗ y) ⊞ ((⊖x) ⊗ y) = 𝟘 := by rw [← rd, O.an, zm]
  have h2 := congrArg (fun w => (⊖(x ⊗ y)) ⊞ w) h
  rw [← O.aa, O.ac (⊖(x ⊗ y)), O.an, O.za, az] at h2; exact h2

theorem mn (x y : R) : x ⊗ (⊖y) = ⊖(x ⊗ y) := by rw [O.mc, nm, O.mc]

theorem nn (x : R) : ⊖(⊖x) = x := by
  have h : (⊖x) ⊞ x = 𝟘 := by rw [O.ac, O.an]
  have h2 := congrArg (fun w => (⊖(⊖x)) ⊞ w) h
  rw [← O.aa, O.ac (⊖(⊖x)), O.an, O.za, az] at h2; exact h2.symm

theorem neg0 : ⊖(𝟘 : R) = 𝟘 := by have h := O.an (𝟘 : R); rw [O.za] at h; exact h

theorem na (x y : R) : ⊖(x ⊞ y) = (⊖x) ⊞ (⊖y) := by
  have h : (x ⊞ y) ⊞ ((⊖x) ⊞ (⊖y)) = 𝟘 := by
    rw [O.aa, ← O.aa y (⊖x) (⊖y), O.ac y (⊖x), O.aa (⊖x) y (⊖y), O.an, az, O.an]
  have h2 := congrArg (fun w => (⊖(x ⊞ y)) ⊞ w) h
  rw [← O.aa, O.ac (⊖(x ⊞ y)), O.an, O.za, az] at h2; exact h2.symm

theorem ale {a b c d : R} (h1 : a ≼ b) (h2 : c ≼ d) : (a ⊞ c) ≼ (b ⊞ d) := by
  have h1' := O.ala h1 c; rw [O.ac c a, O.ac c b] at h1'; exact O.ltr h1' (O.ala h2 b)

theorem ltl {a b c : R} (h1 : a ≼ b) (h2 : b ≺ c) : a ≺ c := by
  rw [O.ltiff] at h2 ⊢; exact ⟨O.ltr h1 h2.1, fun hc => h2.2 (O.ltr hc h1)⟩

theorem llt {a b c : R} (h1 : a ≺ b) (h2 : b ≼ c) : a ≺ c := by
  rw [O.ltiff] at h1 ⊢; exact ⟨O.ltr h1.1 h2, fun hc => h1.2 (O.ltr h2 hc)⟩

theorem lelt {a b : R} (h : a ≺ b) : a ≼ b := ((O.ltiff a b).mp h).1
theorem ltir (a : R) : ¬ (a ≺ a) := fun h => ((O.ltiff a a).mp h).2 (O.lr a)
theorem ltrans {a b c : R} (h1 : a ≺ b) (h2 : b ≺ c) : a ≺ c := ltl (lelt h1) h2

theorem snn {a b : R} (h : a ≼ b) : 𝟘 ≼ (b ⊝ a) := by
  have h1 := O.ala h (⊖a); rw [O.ac (⊖a) a, O.an, O.ac (⊖a) b] at h1; exact h1

theorem lsn {a b : R} (h : 𝟘 ≼ (b ⊝ a)) : a ≼ b := by
  have h1 := O.ala h a; rw [az] at h1
  have h2 : a ⊞ (b ⊝ a) = b := by unfold sub; rw [O.ac b (⊖a), ← O.aa, O.an, O.za]
  rw [h2] at h1; exact h1

theorem spos {a b : R} (h : a ≺ b) : 𝟘 ≺ (b ⊝ a) := by
  rw [O.ltiff] at h ⊢; refine ⟨snn h.1, fun hba => h.2 ?_⟩
  have h1 := O.ala hba a; rw [az] at h1
  have h2 : a ⊞ (b ⊝ a) = b := by unfold sub; rw [O.ac b (⊖a), ← O.aa, O.an, O.za]
  rw [h2] at h1; exact h1

theorem ltsp {a b : R} (h : 𝟘 ≺ (b ⊝ a)) : a ≺ b := by
  rw [O.ltiff] at h ⊢; refine ⟨lsn h.1, fun hba => h.2 ?_⟩
  have h1 := O.ala hba (⊖a); rw [O.ac (⊖a) a, O.an, O.ac (⊖a) b] at h1; exact h1

theorem mlml {a b c : R} (h : a ≼ b) (hc : 𝟘 ≼ c) : (c ⊗ a) ≼ (c ⊗ b) := by
  apply lsn; have h1 := O.mnn hc (snn h)
  have h2 : c ⊗ (b ⊝ a) = (c ⊗ b) ⊝ (c ⊗ a) := by unfold sub; rw [O.ld, mn]
  rw [← h2]; exact h1

theorem mltl {a b c : R} (h : a ≺ b) (hc : 𝟘 ≺ c) : (c ⊗ a) ≺ (c ⊗ b) := by
  apply ltsp; have h1 := O.mpos hc (spos h)
  have h2 : c ⊗ (b ⊝ a) = (c ⊗ b) ⊝ (c ⊗ a) := by unfold sub; rw [O.ld, mn]
  rw [← h2]; exact h1

theorem lt_of_mlt {a b c : R} (h : (c ⊗ a) ≺ (c ⊗ b)) (hc : 𝟘 ≺ c) : a ≺ b := by
  rcases O.ltot b a with hba | hab
  · exact absurd (llt h (mlml hba (lelt hc))) (ltir _)
  · exact (O.ltiff a b).mpr ⟨hab, fun hba => ltir _ (llt h (mlml hba (lelt hc)))⟩

theorem le_of_mle {a b c : R} (h : (c ⊗ a) ≼ (c ⊗ b)) (hc : 𝟘 ≺ c) : a ≼ b := by
  rcases O.ltot a b with hab | hba
  · exact hab
  · by_cases heq : a = b
    · rw [heq]; exact O.lr b
    · exfalso
      have hlt : b ≺ a := (O.ltiff b a).mpr ⟨hba, fun hab => heq (O.las hab hba)⟩
      exact ltir _ (llt (mltl hlt hc) h)

theorem nnn {a : R} (h : a ≼ 𝟘) : 𝟘 ≼ (⊖a) := by
  have h1 := O.ala h (⊖a); rw [O.ac (⊖a) a, O.an, az] at h1; exact h1

theorem npos {a : R} (h : a ≺ 𝟘) : 𝟘 ≺ (⊖a) := by
  have h1 := spos h; unfold sub at h1; rw [O.za] at h1; exact h1

theorem sqnn (a : R) : 𝟘 ≼ (a ⊗ a) := by
  rcases O.ltot 𝟘 a with h | h
  · exact O.mnn h h
  · have hm := O.mnn (nnn h) (nnn h); rw [nm, mn, nn] at hm; exact hm

theorem sqpos {a : R} (hne : a ≠ 𝟘) : 𝟘 ≺ (a ⊗ a) := by
  rcases O.ltot 𝟘 a with h | h
  · exact O.mpos ((O.ltiff _ _).mpr ⟨h, fun h0 => hne (O.las h0 h)⟩)
      ((O.ltiff _ _).mpr ⟨h, fun h0 => hne (O.las h0 h)⟩)
  · have hn := npos ((O.ltiff _ _).mpr ⟨h, fun h0 => hne (O.las h h0)⟩)
    have hm := O.mpos hn hn; rw [nm, mn, nn] at hm; exact hm

theorem apn {a b : R} (ha : 𝟘 ≺ a) (hb : 𝟘 ≼ b) : 𝟘 ≺ (a ⊞ b) := by
  have h1 := O.ala hb a; rw [az] at h1; exact llt ha h1

def fsum : (k : Nat) → (Fin k → R) → R
  | 0, _ => 𝟘
  | k + 1, f => fsum k (fun i => f i.castSucc) ⊞ f (Fin.last k)

theorem fsum_nn : ∀ (k : Nat) (f : Fin k → R), (∀ i, 𝟘 ≼ f i) → 𝟘 ≼ fsum k f
  | 0, _, _ => O.lr 𝟘
  | k + 1, f, hf => by
    unfold fsum
    have h := ale (fsum_nn k _ (fun i => hf i.castSucc)) (hf (Fin.last k))
    rw [O.za] at h; exact h

theorem fsum_pos : ∀ (k : Nat) (f : Fin k → R), (∀ i, 𝟘 ≼ f i) → (∃ i, 𝟘 ≺ f i) → 𝟘 ≺ fsum k f
  | 0, _, _, ⟨i, _⟩ => Fin.elim0 i
  | k + 1, f, hf, ⟨i, hi⟩ => by
    unfold fsum; refine Fin.lastCases ?_ ?_ i hi
    · intro hl; rw [O.ac]; exact apn hl (fsum_nn k _ (fun j => hf j.castSucc))
    · intro j hj; exact apn (fsum_pos k _ (fun r => hf r.castSucc) ⟨j, hj⟩) (hf (Fin.last k))

theorem fsum_le : ∀ (k : Nat) (f g : Fin k → R), (∀ i, f i ≼ g i) → fsum k f ≼ fsum k g
  | 0, _, _, _ => O.lr 𝟘
  | k + 1, f, g, h => by unfold fsum; exact ale (fsum_le k _ _ (fun i => h i.castSucc)) (h (Fin.last k))

theorem fsum_add : ∀ (k : Nat) (f g : Fin k → R), fsum k (fun i => f i ⊞ g i) = fsum k f ⊞ fsum k g
  | 0, _, _ => by unfold fsum; rw [O.za]
  | k + 1, f, g => by
    unfold fsum; rw [fsum_add k]
    have rearr : ∀ a b c d : R, (a ⊞ b) ⊞ (c ⊞ d) = (a ⊞ c) ⊞ (b ⊞ d) := by
      intro a b c d; rw [O.aa, ← O.aa b c d, O.ac b c, O.aa c b d, ← O.aa]
    exact rearr _ _ _ _

theorem fsum_ml : ∀ (k : Nat) (c : R) (f : Fin k → R), c ⊗ fsum k f = fsum k (fun i => c ⊗ f i)
  | 0, c, _ => by unfold fsum; exact mz c
  | k + 1, c, f => by unfold fsum; rw [O.ld, fsum_ml k]

theorem fsum_mr (k : Nat) (f : Fin k → R) (c : R) : fsum k f ⊗ c = fsum k (fun i => f i ⊗ c) := by
  rw [O.mc, fsum_ml]; congr 1; funext i; exact O.mc c (f i)

theorem fsum_zero : ∀ (k : Nat), fsum k (fun _ => 𝟘) = 𝟘
  | 0 => rfl
  | k + 1 => by unfold fsum; rw [fsum_zero k, O.za]

theorem fsum_comm : ∀ (p q : Nat) (f : Fin p → Fin q → R),
    fsum p (fun i => fsum q (fun j => f i j)) = fsum q (fun j => fsum p (fun i => f i j))
  | 0, q, _ => by change 𝟘 = fsum q (fun _ => 𝟘); exact (fsum_zero q).symm
  | p + 1, q, f => by
    change fsum p (fun i => fsum q (fun j => f i.castSucc j)) ⊞ fsum q (fun j => f (Fin.last p) j) = _
    rw [fsum_comm p q (fun i j => f i.castSucc j), ← fsum_add q]; rfl

structure AbsS (x ax : R) : Prop where
  nn : 𝟘 ≼ ax
  lp : x ≼ ax
  ln : (⊖x) ≼ ax
  cs : ax = x ∨ ax = ⊖x

theorem abs_mul {x ax y ay : R} (hx : AbsS x ax) (hy : AbsS y ay) : AbsS (x ⊗ y) (ax ⊗ ay) := by
  have hneg_le : ∀ w : R, 𝟘 ≼ w → (⊖w) ≼ w := fun w hw => by
    have h1 := O.ala hw (⊖w); rw [az, O.ac (⊖w), O.an] at h1; exact O.ltr h1 hw
  have hnn : 𝟘 ≼ (ax ⊗ ay) := O.mnn hx.nn hy.nn
  have hcases : ax ⊗ ay = x ⊗ y ∨ ax ⊗ ay = ⊖(x ⊗ y) := by
    rcases hx.cs with hx1 | hx2 <;> rcases hy.cs with hy1 | hy2
    · exact Or.inl (by rw [hx1, hy1])
    · exact Or.inr (by rw [hx1, hy2, mn])
    · exact Or.inr (by rw [hx2, hy1, nm])
    · exact Or.inl (by rw [hx2, hy2, nm, mn, nn])
  refine ⟨hnn, ?_, ?_, hcases⟩
  · rcases hcases with heq | heq
    · rw [heq]; exact O.lr _
    · have h1 := hneg_le (ax ⊗ ay) hnn
      have h2 : ⊖(ax ⊗ ay) = x ⊗ y := by rw [heq, nn]
      rw [h2] at h1; exact h1
  · rcases hcases with heq | heq
    · have h1 := hneg_le (ax ⊗ ay) hnn
      have h2 : ⊖(ax ⊗ ay) = ⊖(x ⊗ y) := congrArg O.n heq
      rw [h2] at h1; exact h1
    · rw [heq]; exact O.lr _

theorem abs_fsum {k : Nat} (f af : Fin k → R) {s as : R}
    (haf : ∀ i, AbsS (f i) (af i)) (hs : s = fsum k f) (has : AbsS s as) : as ≼ fsum k af := by
  have hneg : ∀ (m : Nat) (g : Fin m → R), ⊖(fsum m g) = fsum m (fun i => ⊖(g i)) := by
    intro m g; induction m with
    | zero => unfold fsum; exact neg0
    | succ m ih => unfold fsum; rw [na, ih]
  rcases has.cs with h | h
  · rw [h, hs]; exact fsum_le k f af (fun i => (haf i).lp)
  · rw [h, hs, hneg]; exact fsum_le k _ af (fun i => (haf i).ln)

theorem ex_rmax : ∀ (k : Nat) (_hk : 0 < k) (ax v : Fin k → R),
    (∀ i, 𝟘 ≺ v i) → ∃ r : Fin k, ∀ i : Fin k, (ax i ⊗ v r) ≼ (ax r ⊗ v i)
  | 0, hk, _, _, _ => absurd hk (Nat.lt_irrefl 0)
  | 1, _, ax, v, _ => ⟨⟨0, Nat.zero_lt_one⟩, fun i => by
      have hi : i = ⟨0, Nat.zero_lt_one⟩ := Fin.ext (Nat.lt_one_iff.mp i.isLt)
      rw [hi]; exact O.lr _⟩
  | k + 2, _, ax, v, hv => by
    have ⟨r0, hr0⟩ := ex_rmax (k + 1) (Nat.succ_pos k) (fun i => ax i.castSucc) (fun i => v i.castSucc) (fun i => hv i.castSucc)
    let lst : Fin (k + 2) := Fin.last (k + 1)
    let r0' : Fin (k + 2) := r0.castSucc
    rcases O.ltot (ax lst ⊗ v r0') (ax r0' ⊗ v lst) with hle | hle
    · exact ⟨r0', fun i => Fin.lastCases hle (fun j => hr0 j) i⟩
    · refine ⟨lst, fun i => Fin.lastCases (O.lr _) (fun j => ?_) i⟩
      have h1 : (ax j.castSucc ⊗ v r0') ⊗ v lst ≼ (ax r0' ⊗ v j.castSucc) ⊗ v lst := by
        rw [O.mc _ (v lst), O.mc _ (v lst)]; exact mlml (hr0 j) (lelt (hv lst))
      have h2 : (ax r0' ⊗ v lst) ⊗ v j.castSucc ≼ (ax lst ⊗ v r0') ⊗ v j.castSucc := by
        rw [O.mc _ (v j.castSucc), O.mc _ (v j.castSucc)]; exact mlml hle (lelt (hv j.castSucc))
      have heq1 : (ax r0' ⊗ v j.castSucc) ⊗ v lst = (ax r0' ⊗ v lst) ⊗ v j.castSucc := by
        rw [O.ma, O.mc (v j.castSucc) (v lst), ← O.ma]
      have h12 := O.ltr h1 (heq1 ▸ h2)
      have m3 : ∀ a b c : R, (a ⊗ b) ⊗ c = b ⊗ (a ⊗ c) := by intro a b c; rw [O.mc a b, O.ma]
      rw [m3 (ax j.castSucc) (v r0') (v lst), m3 (ax lst) (v r0') (v j.castSucc)] at h12
      exact le_of_mle h12 (hv r0')

/-- Theorem 1 (Collatz-Wielandt Upper Spectral Bound):
    For entrywise-nonnegative `A` and positive `v > 0`, `q * (A v)_i < p * v_i` implies `q * |λ| < p`. -/
theorem collatz_wielandt_sound
    {n : Nat} (A : Fin n → Fin n → R) (v x ax : Fin n → R) (p q lam alam : R)
    (hA : ∀ i j, 𝟘 ≼ A i j) (hv : ∀ i, 𝟘 ≺ v i) (hq : 𝟘 ≺ q)
    (hCW : ∀ i, q ⊗ fsum n (fun j => A i j ⊗ v j) ≺ p ⊗ v i)
    (hax : ∀ i, AbsS (x i) (ax i)) (halam : AbsS lam alam) (hne : ∃ i, x i ≠ 𝟘)
    (heig : ∀ i, fsum n (fun j => A i j ⊗ x j) = lam ⊗ x i) : (q ⊗ alam) ≺ p := by
  have hn : 0 < n := by rcases hne with ⟨i, _⟩; exact Nat.lt_of_le_of_lt (Nat.zero_le i.val) i.isLt
  have ⟨k, hk⟩ := ex_rmax n hn ax v hv
  have hax_k_pos : 𝟘 ≺ ax k := by
    rcases hne with ⟨i0, hi0⟩
    have hi0p : 𝟘 ≺ ax i0 := by
      refine (O.ltiff _ _).mpr ⟨(hax i0).nn, fun hle => hi0 ?_⟩
      have h0 := O.las hle (hax i0).nn
      rcases (hax i0).cs with hc | hc
      · exact hc.symm.trans h0
      · have h1 := congrArg (fun w => ⊖w) (hc.symm.trans h0); rw [nn, neg0] at h1; exact h1
    have hp := llt (O.mpos hi0p (hv k)) (hk i0); rw [O.mc] at hp
    have h0 : v i0 ⊗ 𝟘 ≺ v i0 ⊗ ax k := by rw [mz]; exact hp
    exact lt_of_mlt h0 (hv i0)
  have habs_eig : (alam ⊗ ax k) ≼ fsum n (fun j => A k j ⊗ ax j) :=
    abs_fsum (fun j => A k j ⊗ x j) (fun j => A k j ⊗ ax j)
      (fun j => abs_mul ⟨hA k j, O.lr _, by have h1 := O.ala (hA k j) (⊖(A k j)); rw [az, O.ac (⊖_), O.an] at h1; exact O.ltr h1 (hA k j), Or.inl rfl⟩ (hax j))
      (heig k).symm (abs_mul halam (hax k))
  have step1 := mlml habs_eig (lelt (O.mpos hq (hv k)))
  have step2 : (q ⊗ v k) ⊗ fsum n (fun j => A k j ⊗ ax j) ≼ ax k ⊗ (q ⊗ fsum n (fun j => A k j ⊗ v j)) := by
    rw [fsum_ml, fsum_ml, fsum_ml]; apply fsum_le; intro j
    have hkj := mlml (hk j) (O.mnn (lelt hq) (hA k j))
    have hl : (q ⊗ v k) ⊗ (A k j ⊗ ax j) = (q ⊗ A k j) ⊗ (ax j ⊗ v k) := by
      rw [O.ma q (v k), ← O.ma (v k) (A k j) (ax j), O.mc (v k) (A k j), O.ma (A k j) (v k) (ax j), O.mc (v k) (ax j), ← O.ma q (A k j)]
    have hr : ax k ⊗ (q ⊗ (A k j ⊗ v j)) = (q ⊗ A k j) ⊗ (ax k ⊗ v j) := by
      rw [O.mc (ax k), O.ma q, O.ma (A k j), O.mc (v j) (ax k), ← O.ma q (A k j)]
    rw [hl, hr]; exact hkj
  have chain := ltl (O.ltr step1 step2) (mltl (hCW k) hax_k_pos)
  have hL : (q ⊗ v k) ⊗ (alam ⊗ ax k) = (v k ⊗ ax k) ⊗ (q ⊗ alam) := by
    rw [O.ma, ← O.ma (v k) alam (ax k), O.mc (v k) alam, O.ma alam (v k) (ax k), ← O.ma q alam, O.mc (q ⊗ alam)]
  have hR : ax k ⊗ (p ⊗ v k) = (v k ⊗ ax k) ⊗ p := by rw [O.mc (ax k), O.ma p (v k) (ax k), O.mc p]
  rw [hL, hR] at chain
  exact lt_of_mlt chain (O.mpos (hv k) hax_k_pos)

def qf (n : Nat) (M : Fin n → Fin n → R) (x : Fin n → R) : R :=
  fsum n (fun i => fsum n (fun j => x i ⊗ (M i j ⊗ x j)))

def normSq (n : Nat) (x : Fin n → R) : R :=
  fsum n (fun i => x i ⊗ x i)

theorem normSq_pos {n : Nat} (x : Fin n → R) (hne : ∃ i, x i ≠ 𝟘) : 𝟘 ≺ normSq n x :=
  fsum_pos n _ (fun i => sqnn (x i)) (let ⟨i0, hi0⟩ := hne; ⟨i0, sqpos hi0⟩)

/-- Theorem 2 (Shifted Cholesky + Gershgorin SOS Positive-Definiteness):
    If `S^2 * M = L L^T + E` with `E` strictly diagonally dominant, then `x^T M x > 0` for all `x ≠ 0`. -/
theorem cholesky_gershgorin_sos_sound
    {n : Nat} (M L E aE : Fin n → Fin n → R) (S : R) (x : Fin n → R)
    (hS : 𝟘 ≺ S) (hdec : ∀ i j, (S ⊗ S) ⊗ M i j = fsum n (fun k => L i k ⊗ L j k) ⊞ E i j)
    (haE : ∀ i j, AbsS (E i j) (aE i j)) (haEsym : ∀ i j, aE i j = aE j i)
    (hdiag : ∀ i, fsum n (fun j => if i = j then 𝟘 else aE i j) ≺ E i i) (hne : ∃ i, x i ≠ 𝟘) :
    𝟘 ≺ qf n M x := by
  have hsplit : (S ⊗ S) ⊗ qf n M x =
      fsum n (fun k => (fsum n (fun i => L i k ⊗ x i)) ⊗ (fsum n (fun i => L i k ⊗ x i))) ⊞ qf n E x := by
    unfold qf; rw [fsum_ml]
    have hrow : (fun i => (S ⊗ S) ⊗ fsum n (fun j => x i ⊗ (M i j ⊗ x j))) =
        (fun i => fsum n (fun j => x i ⊗ (fsum n (fun k => L i k ⊗ L j k) ⊗ x j))
                ⊞ fsum n (fun j => x i ⊗ (E i j ⊗ x j))) := by
      funext i; rw [fsum_ml, ← fsum_add]; congr 1; funext j
      have : (S ⊗ S) ⊗ (x i ⊗ (M i j ⊗ x j)) = x i ⊗ (((S ⊗ S) ⊗ M i j) ⊗ x j) := by
        rw [← O.ma (S ⊗ S) (x i), O.mc (S ⊗ S) (x i), O.ma (x i), ← O.ma (S ⊗ S) (M i j)]
      rw [this, hdec i j, rd, O.ld]
    rw [hrow, fsum_add]; congr 1
    have hL1 : ∀ i, fsum n (fun j => x i ⊗ (fsum n (fun k => L i k ⊗ L j k) ⊗ x j)) =
        fsum n (fun k => (L i k ⊗ x i) ⊗ fsum n (fun j => L j k ⊗ x j)) := by
      intro i
      have hi : (fun j => x i ⊗ (fsum n (fun k => L i k ⊗ L j k) ⊗ x j)) =
          (fun j => fsum n (fun k => (L i k ⊗ x i) ⊗ (L j k ⊗ x j))) := by
        funext j; rw [fsum_mr, fsum_ml]; congr 1; funext k
        rw [← O.ma (x i), ← O.ma (x i), O.mc (x i) (L i k), O.ma (L i k ⊗ x i)]
      rw [hi, fsum_comm]; congr 1; funext k; rw [fsum_ml]
    rw [funext hL1, fsum_comm]; congr 1; funext k; rw [fsum_mr]
  have hSOS := fsum_nn n (fun k => (fsum n (fun i => L i k ⊗ x i)) ⊗ (fsum n (fun i => L i k ⊗ x i))) (fun k => sqnn _)
  let two : R := 𝟙 ⊞ 𝟙
  have h2p : 𝟘 ≺ two := apn O.zlo (lelt O.zlo)
  have hpair : ∀ i j, 𝟘 ≼ ((aE i j ⊗ (x i ⊗ x i ⊞ x j ⊗ x j)) ⊞ (two ⊗ (x i ⊗ (E i j ⊗ x j)))) := by
    intro i j
    have hterm : E i j ⊗ (x i ⊗ x j) = x i ⊗ (E i j ⊗ x j) := by rw [← O.ma, O.mc (E i j) (x i), O.ma]
    have h2t : two ⊗ (x i ⊗ (E i j ⊗ x j)) = (E i j ⊗ (x i ⊗ x j)) ⊞ (E i j ⊗ (x i ⊗ x j)) := by
      unfold two; rw [rd, O.om, hterm]
    rcases (haE i j).cs with hc | hc
    · have hsq := O.mnn (haE i j).nn (sqnn (x i ⊞ x j))
      have hexp : (x i ⊞ x j) ⊗ (x i ⊞ x j) = (x i ⊗ x i ⊞ x j ⊗ x j) ⊞ ((x i ⊗ x j) ⊞ (x i ⊗ x j)) := by
        rw [O.ld, rd, rd, O.mc (x j) (x i), O.aa, ← O.aa (x i ⊗ x j) (x i ⊗ x j),
            O.ac ((x i ⊗ x j) ⊞ (x i ⊗ x j)), ← O.aa (x i ⊗ x i)]
      have hpos_t : E i j ⊗ ((x i ⊗ x j) ⊞ (x i ⊗ x j)) = (E i j ⊗ (x i ⊗ x j)) ⊞ (E i j ⊗ (x i ⊗ x j)) := O.ld _ _ _
      rw [hc, hexp, O.ld (E i j), hpos_t, ← h2t] at hsq; rw [hc]; exact hsq
    · have hsq := O.mnn (haE i j).nn (sqnn (x i ⊞ ⊖(x j)))
      have hexp : (x i ⊞ ⊖(x j)) ⊗ (x i ⊞ ⊖(x j)) = (x i ⊗ x i ⊞ x j ⊗ x j) ⊞ (⊖(x i ⊗ x j) ⊞ ⊖(x i ⊗ x j)) := by
        rw [O.ld, rd, rd, mn (x i) (x j), nm (x j) (x i), O.mc (x j) (x i),
            nm (x j) (⊖(x j)), mn (x j) (x j), nn,
            O.aa, ← O.aa (⊖(x i ⊗ x j)) (⊖(x i ⊗ x j)),
            O.ac (⊖(x i ⊗ x j) ⊞ ⊖(x i ⊗ x j)), ← O.aa (x i ⊗ x i)]
      have hneg_t : (⊖(E i j)) ⊗ (⊖(x i ⊗ x j) ⊞ ⊖(x i ⊗ x j)) = (E i j ⊗ (x i ⊗ x j)) ⊞ (E i j ⊗ (x i ⊗ x j)) := by
        rw [O.ld, nm, mn, nn]
      rw [hc, hexp, O.ld (⊖(E i j)), hneg_t, ← h2t] at hsq; rw [hc]; exact hsq
  let mg : Fin n → R := fun i => E i i ⊝ fsum n (fun j => if i = j then 𝟘 else aE i j)
  have hdp : 𝟘 ≺ fsum n (fun i => two ⊗ (mg i ⊗ (x i ⊗ x i))) := by
    apply fsum_pos
    · intro i; exact O.mnn (lelt h2p) (O.mnn (lelt (spos (hdiag i))) (sqnn (x i)))
    · rcases hne with ⟨i0, hi0⟩; exact ⟨i0, O.mpos h2p (O.mpos (spos (hdiag i0)) (sqpos hi0))⟩
  have hop : 𝟘 ≼ fsum n (fun i => fsum n (fun j => if i = j then 𝟘 else ((aE i j ⊗ (x i ⊗ x i ⊞ x j ⊗ x j)) ⊞ (two ⊗ (x i ⊗ (E i j ⊗ x j)))))) := by
    apply fsum_nn; intro i; apply fsum_nn; intro j; by_cases h : i = j <;> simp [h]; exact O.lr 𝟘; exact hpair i j
  have hEi : two ⊗ qf n E x = fsum n (fun i => two ⊗ (mg i ⊗ (x i ⊗ x i))) ⊞
      fsum n (fun i => fsum n (fun j => if i = j then 𝟘 else ((aE i j ⊗ (x i ⊗ x i ⊞ x j ⊗ x j)) ⊞ (two ⊗ (x i ⊗ (E i j ⊗ x j)))))) := by
    have hsym : fsum n (fun i => fsum n (fun j => if i = j then 𝟘 else aE i j ⊗ (x j ⊗ x j))) =
        fsum n (fun i => fsum n (fun j => if i = j then 𝟘 else aE i j ⊗ (x i ⊗ x i))) := by
      rw [fsum_comm]; congr 1; funext i; congr 1; funext j
      by_cases h : j = i
      · subst h; simp
      · have h2 : ¬ (i = j) := fun hc => h hc.symm; simp [h, h2, haEsym j i]
    have hsp : ∀ i, fsum n (fun j => if i = j then 𝟘 else ((aE i j ⊗ (x i ⊗ x i ⊞ x j ⊗ x j)) ⊞ (two ⊗ (x i ⊗ (E i j ⊗ x j))))) =
        (fsum n (fun j => if i = j then 𝟘 else aE i j ⊗ (x i ⊗ x i)) ⊞ fsum n (fun j => if i = j then 𝟘 else aE i j ⊗ (x j ⊗ x j)))
        ⊞ fsum n (fun j => if i = j then 𝟘 else two ⊗ (x i ⊗ (E i j ⊗ x j))) := by
      intro i; rw [← fsum_add, ← fsum_add]; congr 1; funext j; by_cases h : i = j <;> simp [h, O.za, O.ld]
    rw [funext hsp, fsum_add, fsum_add, hsym]
    have hdbl : (fsum n (fun i => fsum n (fun j => if i = j then 𝟘 else aE i j ⊗ (x i ⊗ x i)))
               ⊞ fsum n (fun i => fsum n (fun j => if i = j then 𝟘 else aE i j ⊗ (x i ⊗ x i)))) =
        fsum n (fun i => two ⊗ (fsum n (fun j => if i = j then 𝟘 else aE i j) ⊗ (x i ⊗ x i))) := by
      rw [← fsum_add]; congr 1; funext i
      have hra : fsum n (fun j => if i = j then 𝟘 else aE i j ⊗ (x i ⊗ x i)) =
          fsum n (fun j => if i = j then 𝟘 else aE i j) ⊗ (x i ⊗ x i) := by
        rw [fsum_mr]; congr 1; funext j; by_cases h : i = j <;> simp [h, zm]
      rw [hra]; unfold two; rw [rd, O.om]
    rw [hdbl, ← O.aa, ← fsum_add]
    have hcan : fsum n (fun i => two ⊗ (mg i ⊗ (x i ⊗ x i)) ⊞ two ⊗ (fsum n (fun j => if i = j then 𝟘 else aE i j) ⊗ (x i ⊗ x i))) =
        fsum n (fun i => two ⊗ (x i ⊗ (E i i ⊗ x i))) := by
      congr 1; funext i; rw [← O.ld two, ← rd]
      have hm : mg i ⊞ fsum n (fun j => if i = j then 𝟘 else aE i j) = E i i := by
        unfold mg sub; rw [O.aa, O.ac (⊖_), O.an, az]
      rw [hm]
      have hx : E i i ⊗ (x i ⊗ x i) = x i ⊗ (E i i ⊗ x i) :=
        (O.ma (E i i) (x i) (x i)).symm.trans
          ((congrArg (fun w => w ⊗ x i) (O.mc (E i i) (x i))).trans (O.ma (x i) (E i i) (x i)))
      exact congrArg (O.m two) hx
    rw [hcan, ← fsum_add]; unfold qf; rw [fsum_ml]; congr 1; funext i; rw [fsum_ml]
    have hpick : ∀ (m : Nat) (k : Fin m) (f : Fin m → R), f k ⊞ fsum m (fun j => if k = j then 𝟘 else f j) = fsum m f := by
      intro m; induction m with
      | zero => intro k; exact Fin.elim0 k
      | succ m ih =>
        intro k f; refine Fin.lastCases ?_ ?_ k
        · unfold fsum; simp only [↓reduceIte, az]
          have hne' : (fun j : Fin m => if Fin.last m = j.castSucc then 𝟘 else f j.castSucc) = (fun j => f j.castSucc) := by
            funext j; have : Fin.last m ≠ j.castSucc := fun h => Nat.ne_of_gt j.isLt (congrArg Fin.val h); simp [this]
          rw [hne', O.ac]
        · intro k'; unfold fsum
          have hne' : k'.castSucc ≠ Fin.last m := fun h => Nat.ne_of_lt k'.isLt (congrArg Fin.val h)
          simp only [hne', ↓reduceIte]
          have hc : (fun j : Fin m => if k'.castSucc = j.castSucc then 𝟘 else f j.castSucc) = (fun j => if k' = j then 𝟘 else f j.castSucc) := by
            funext j; by_cases h : k' = j
            · subst h; simp
            · have h2 : k'.castSucc ≠ j.castSucc := fun eq => h (Fin.ext (congrArg (fun z : Fin (m + 1) => z.val) eq))
              simp [h, h2]
          rw [hc, ← O.aa, ih k' (fun j => f j.castSucc)]
    exact (hpick n i (fun j => two ⊗ (x i ⊗ (E i j ⊗ x j)))).symm
  have h2E : 𝟘 ≺ (two ⊗ qf n E x) := by rw [hEi]; exact apn hdp hop
  have hE : 𝟘 ≺ qf n E x := lt_of_mlt (by rw [mz]; exact h2E) h2p
  have hS2M : 𝟘 ≺ ((S ⊗ S) ⊗ qf n M x) := by rw [hsplit, O.ac]; exact apn hE hSOS
  exact lt_of_mlt (by rw [mz]; exact hS2M) (O.mpos hS hS)

/-- Theorem 3 (Positive-Definite Implies Positive Eigenvalue):
    If `x^T M x > 0`, `x ≠ 0`, and `M x = λ x`, then `λ > 0`. -/
theorem eig_pos_of_pd
    {n : Nat} (M : Fin n → Fin n → R) (x : Fin n → R) (lam : R)
    (hpd : 𝟘 ≺ qf n M x) (hne : ∃ i, x i ≠ 𝟘)
    (heig : ∀ i, fsum n (fun j => M i j ⊗ x j) = lam ⊗ x i) : 𝟘 ≺ lam := by
  have hqf : qf n M x = lam ⊗ normSq n x := by
    unfold qf normSq
    have h1 : (fun i => fsum n (fun j => x i ⊗ (M i j ⊗ x j))) = (fun i => lam ⊗ (x i ⊗ x i)) := by
      funext i; rw [← fsum_ml, heig i, ← O.ma, O.mc (x i) lam, O.ma]
    rw [h1, ← fsum_ml]
  rw [hqf, O.mc] at hpd
  exact lt_of_mlt (by rw [mz]; exact hpd) (normSq_pos x hne)

/-- Theorem 4 (Rayleigh Quotient Lower Bound Soundness):
    If `u` upper-bounds the Rayleigh quotient (`v^T A v <= u * (v^T v)`) and a nonzero witness
    `v` satisfies `p * (v^T v) < q * (v^T A v)` with `q > 0`, then `p < q * u` (so `λ_max > p / q`). -/
theorem rayleigh_lower_sound
    {n : Nat} (A : Fin n → Fin n → R) (v : Fin n → R) (p q u : R)
    (hq : 𝟘 ≺ q) (hne : ∃ i, v i ≠ 𝟘)
    (hub : qf n A v ≼ u ⊗ normSq n v)
    (hray : p ⊗ normSq n v ≺ q ⊗ qf n A v) : p ≺ q ⊗ u := by
  have h1 : q ⊗ qf n A v ≼ q ⊗ (u ⊗ normSq n v) := mlml hub (lelt hq)
  have h2 : p ⊗ normSq n v ≺ (q ⊗ u) ⊗ normSq n v := by
    have hchain := llt hray h1
    rw [← O.ma] at hchain
    exact hchain
  rw [O.mc p, O.mc (q ⊗ u)] at h2
  exact lt_of_mlt h2 (normSq_pos v hne)

/-- Theorem 4b (Direct Eigenpair Rayleigh Lower Bound):
    For an eigenpair `A x = λ x` (`x ≠ 0`), `p * (x^T x) < q * (x^T A x)` (`q > 0`) implies `p < q * λ`. -/
theorem rayleigh_eig_lower_sound
    {n : Nat} (A : Fin n → Fin n → R) (x : Fin n → R) (p q lam : R)
    (hq : 𝟘 ≺ q) (hne : ∃ i, x i ≠ 𝟘)
    (heig : ∀ i, fsum n (fun j => A i j ⊗ x j) = lam ⊗ x i)
    (hray : p ⊗ normSq n x ≺ q ⊗ qf n A x) : p ≺ q ⊗ lam := by
  have hqf : qf n A x = lam ⊗ normSq n x := by
    unfold qf normSq
    have h1 : (fun i => fsum n (fun j => x i ⊗ (A i j ⊗ x j))) = (fun i => lam ⊗ (x i ⊗ x i)) := by
      funext i; rw [← fsum_ml, heig i, ← O.ma, O.mc (x i) lam, O.ma]
    rw [h1, ← fsum_ml]
  exact rayleigh_lower_sound A x p q lam hq hne (hqf ▸ O.lr _) hray

/-- Theorem 5 (Gram Matrix Positive Semidefiniteness):
    Any Gram factorization `M = Z Z^T` has `x^T M x >= 0` for all `x`. -/
theorem gram_psd_sound
    {n r : Nat} (Z : Fin n → Fin r → R) (x : Fin n → R) :
    𝟘 ≼ qf n (fun i j => fsum r (fun k => Z i k ⊗ Z j k)) x := by
  have hEq : qf n (fun i j => fsum r (fun k => Z i k ⊗ Z j k)) x =
      fsum r (fun k => (fsum n (fun i => Z i k ⊗ x i)) ⊗ (fsum n (fun i => Z i k ⊗ x i))) := by
    unfold qf
    have hL1 : ∀ i, fsum n (fun j => x i ⊗ (fsum r (fun k => Z i k ⊗ Z j k) ⊗ x j)) =
        fsum r (fun k => (Z i k ⊗ x i) ⊗ fsum n (fun j => Z j k ⊗ x j)) := by
      intro i
      have hi : (fun j => x i ⊗ (fsum r (fun k => Z i k ⊗ Z j k) ⊗ x j)) =
          (fun j => fsum r (fun k => (Z i k ⊗ x i) ⊗ (Z j k ⊗ x j))) := by
        funext j; rw [fsum_mr, fsum_ml]; congr 1; funext k
        rw [← O.ma (x i), ← O.ma (x i), O.mc (x i) (Z i k), O.ma (Z i k ⊗ x i)]
      rw [hi, fsum_comm]; congr 1; funext k; rw [fsum_ml]
    rw [funext hL1, fsum_comm]; congr 1; funext k; rw [fsum_mr]
  rw [hEq]
  exact fsum_nn r _ (fun k => sqnn _)

end S

-- ============================================================================
-- PART 2: PURE STRUCTURAL-RECURSION KERNEL CHECKERS (ZERO WellFounded.fix!)
-- ============================================================================

namespace Check

def absI (x : Int) : Int := if x < 0 then -x else x

def dotL : List Int → List Int → Int
  | a :: as, b :: bs => a * b + dotL as bs
  | _, _ => 0

def normSqL (v : List Int) : Int := dotL v v

/-- Nested single-argument structural sparse lookup & dot product (ZERO WellFounded.fix). -/
def lookupS (k : Nat) : List (Nat × Int) → Int
  | [] => 0
  | (k2, v2) :: r2 => if k == k2 then v2 else if k < k2 then 0 else lookupS k r2

def dotS : List (Nat × Int) → List (Nat × Int) → Int
  | [], _ => 0
  | (k1, v1) :: r1, l2 => v1 * lookupS k1 l2 + dotS r1 l2

def matVecL : List (List Int) → List Int → List Int
  | [], _ => []
  | row :: rest, v => dotL row v :: matVecL rest v

def quadFormL (M : List (List Int)) (v : List Int) : Int :=
  dotL v (matVecL M v)

/-- Check all entries strictly positive (for Collatz-Wielandt Perron vector `v > 0`). -/
def allPosL : List Int → Bool
  | [] => true
  | x :: rest => decide (0 < x) && allPosL rest

def allNonnegRowL : List Int → Bool
  | [] => true
  | x :: rest => decide (0 ≤ x) && allNonnegRowL rest

def allNonnegMatL : List (List Int) → Bool
  | [] => true
  | r :: rest => allNonnegRowL r && allNonnegMatL rest

def checkCWVec (p q : Int) : List Int → List Int → Bool
  | [], [] => true
  | avi :: avs, vi :: vs => decide (q * avi < p * vi) && checkCWVec p q avs vs
  | _, _ => false

/-- Collatz-Wielandt upper bound checker: `A >= 0`, `v > 0`, `q > 0`, `q * (A v)_i < p * v_i`. -/
def checkCW (A : List (List Int)) (v : List Int) (p q : Int) : Bool :=
  decide (0 < q) && decide (v.length > 0) && decide (A.length == v.length) &&
  allNonnegMatL A && allPosL v && checkCWVec p q (matVecL A v) v

/-- Integer Rayleigh quotient lower bound checker: `v^T v > 0` and `q * (v^T A v) > p * (v^T v)`. -/
def checkRayleighInt (A : List (List Int)) (v : List Int) (p q : Int) : Bool :=
  let ns := normSqL v
  let qv := quadFormL A v
  decide (0 < q) && decide (0 < ns) && decide (p * ns < q * qv)

/-- Squared Rayleigh bound checker for spectral radius: `(q * v^T A v)^2 > p * (v^T v)^2`. -/
def checkRayleighSqInt (A : List (List Int)) (v : List Int) (p q : Int) : Bool :=
  let ns := normSqL v
  let qv := quadFormL A v
  decide (0 < q) && decide (0 < ns) && decide (p * (ns * ns) < (q * qv) * (q * qv))

/-- Dense per-row shifted Cholesky Gershgorin checker: `scaleSq * M = L L^T + E`, `E` strictly diag-dom. -/
def checkCholeskyRowDense (scaleSq : Int) (li : List Int) (i : Nat) :
    Nat → List Int → List (List Int) → Int → Int → Bool
  | _, [], _, dE, oS => decide (oS < dE)
  | _, _, [], dE, oS => decide (oS < dE)
  | j, mij :: mr, lj :: lr, dE, oS =>
      let e := scaleSq * mij - dotL li lj
      if j == i then checkCholeskyRowDense scaleSq li i (j + 1) mr lr e oS
      else checkCholeskyRowDense scaleSq li i (j + 1) mr lr dE (oS + absI e)

def checkCholeskyDenseAux (scaleSq : Int) (Lall : List (List Int)) :
    Nat → List (List Int) → List (List Int) → Bool
  | _, [], [] => true
  | i, mrow :: mrest, lrow :: lrest =>
      checkCholeskyRowDense scaleSq lrow i 0 mrow Lall 0 0 &&
      checkCholeskyDenseAux scaleSq Lall (i + 1) mrest lrest
  | _, _, _ => false

def checkCholeskyDense (scaleSq : Int) (M L : List (List Int)) : Bool :=
  decide (0 < scaleSq) && decide (M.length > 0) && decide (M.length == L.length) &&
  checkCholeskyDenseAux scaleSq L 0 M L

/-- Sparse per-row shifted Cholesky Gershgorin checker (nested `dotS`, ZERO WellFounded.fix). -/
def checkCholeskyRowSparse (scaleSq : Int) (li : List (Nat × Int)) (i : Nat) :
    Nat → List Int → List (List (Nat × Int)) → Int → Int → Bool
  | _, [], _, dE, oS => decide (oS < dE)
  | _, _, [], dE, oS => decide (oS < dE)
  | j, mij :: mr, lj :: lr, dE, oS =>
      let e := scaleSq * mij - dotS li lj
      if j == i then checkCholeskyRowSparse scaleSq li i (j + 1) mr lr e oS
      else checkCholeskyRowSparse scaleSq li i (j + 1) mr lr dE (oS + absI e)

def checkCholeskySparseAux (scaleSq : Int) (Lall : List (List (Nat × Int))) :
    Nat → List (List Int) → List (List (Nat × Int)) → Bool
  | _, [], [] => true
  | i, mrow :: mrest, lrow :: lrest =>
      checkCholeskyRowSparse scaleSq lrow i 0 mrow Lall 0 0 &&
      checkCholeskySparseAux scaleSq Lall (i + 1) mrest lrest
  | _, _, _ => false

def checkCholeskySparse (scaleSq : Int) (M : List (List Int)) (L : List (List (Nat × Int))) : Bool :=
  decide (0 < scaleSq) && decide (M.length > 0) && decide (M.length == L.length) &&
  checkCholeskySparseAux scaleSq L 0 M L

/-- Squared inner-product checker for Grassmannian line packings (`certQ * d^2 < certP * |u|^2 * |v|^2`). -/
def checkOnePair (certP certQ : Int) (u : List Int) : List (List Int) → Bool
  | [] => true
  | v :: rest =>
      let d := dotL u v
      decide (certQ * (d * d) < certP * normSqL u * normSqL v) && checkOnePair certP certQ u rest

def checkAllPairsList (certP certQ : Int) : List (List Int) → Bool
  | [] => true
  | u :: rest =>
      decide (0 < normSqL u) && checkOnePair certP certQ u rest && checkAllPairsList certP certQ rest

/-- Kissing-number spherical code checker: `<u,v> <= 0` or `4 * <u,v>^2 <= |u|^2 * |v|^2` (angle >= 60 deg). -/
def checkOneKissingPair (u : List Int) : List (List Int) → Bool
  | [] => true
  | v :: rest =>
      let d := dotL u v
      (decide (d ≤ 0) || decide (4 * (d * d) ≤ normSqL u * normSqL v)) && checkOneKissingPair u rest

def checkKissingPairsList : List (List Int) → Bool
  | [] => true
  | u :: rest =>
      decide (0 < normSqL u) && checkOneKissingPair u rest && checkKissingPairsList rest

/-- Pure structural simple-graph adjacency checkers. -/
def nthInt : Nat → List Int → Int
  | _, [] => 0
  | 0, x :: _ => x
  | k + 1, _ :: xs => nthInt k xs

def nthRow : Nat → List (List Int) → List Int
  | _, [] => []
  | 0, r :: _ => r
  | k + 1, _ :: rs => nthRow k rs

def adjAtL (G : List (List Int)) (i j : Nat) : Int := nthInt j (nthRow i G)

def checkRow01Sym (G : List (List Int)) (i : Nat) : Nat → List Int → Bool
  | _, [] => true
  | j, a :: rest =>
      (a == 0 || a == 1) &&
      (if i == j then a == 0 else a == adjAtL G j i) &&
      checkRow01Sym G i (j + 1) rest

def checkSimpleGraphAux (G : List (List Int)) (n : Nat) : Nat → List (List Int) → Bool
  | _, [] => true
  | i, row :: rest =>
      decide (row.length == n) && checkRow01Sym G i 0 row && checkSimpleGraphAux G n (i + 1) rest

def checkSimpleGraph (G : List (List Int)) (n : Nat) : Bool :=
  decide (G.length == n) && checkSimpleGraphAux G n 0 G

/-- Structural triangle-free check: for every edge (i, j) with i < j, `dotL row_i row_j == 0`. -/
def checkTriFreeRow (G : List (List Int)) (ri : List Int) (i : Nat) : Nat → List Int → Bool
  | _, [] => true
  | j, aij :: rest =>
      (if i < j && aij == 1 then dotL ri (nthRow j G) == 0 else true) &&
      checkTriFreeRow G ri i (j + 1) rest

def checkTriFreeAux (G : List (List Int)) : Nat → List (List Int) → Bool
  | _, [] => true
  | i, ri :: rest => checkTriFreeRow G ri i 0 ri && checkTriFreeAux G (i + 1) rest

def checkTriFree (G : List (List Int)) : Bool := checkTriFreeAux G 0 G

/-- Exact weighted K4^(3)-free palette blow-up checker (EXT-01: pi(K4^(3)) > 5/9).
    Weights are exact non-negative integers `w` summing to `W > 0`.
    `e3` lists sorted triples `(a,b,c)` with `a < b < c`;
    `e21` lists ordered pairs `(a,b)` with `a ≠ b`;
    `recParts` lists recursive parts `r`. -/
def memNat (x : Nat) : List Nat → Bool
  | [] => false
  | y :: ys => (x == y) || memNat x ys

def memPair (a b : Nat) : List (Nat × Nat) → Bool
  | [] => false
  | (x, y) :: rest => (a == x && b == y) || memPair a b rest

def memTriple (a b c : Nat) : List (Nat × Nat × Nat) → Bool
  | [] => false
  | (x, y, z) :: rest => (a == x && b == y && c == z) || memTriple a b c rest

def sumIntL : List Int → Int
  | [] => 0
  | x :: xs => x + sumIntL xs

def sumCubesSelected (w : List Int) : List Nat → Int
  | [] => 0
  | r :: rs =>
      let wr := nthInt r w
      wr * wr * wr + sumCubesSelected w rs

def numE3 (w : List Int) : List (Nat × Nat × Nat) → Int
  | [] => 0
  | (a, b, c) :: rest => 6 * nthInt a w * nthInt b w * nthInt c w + numE3 w rest

def numE21 (w : List Int) : List (Nat × Nat) → Int
  | [] => 0
  | (a, b) :: rest =>
      let wa := nthInt a w
      3 * wa * wa * nthInt b w + numE21 w rest

def checkNo21Rec (e21 : List (Nat × Nat)) : List Nat → Bool
  | [] => true
  | r :: rs => (e21.all (fun (a, _) => a != r)) && checkNo21Rec e21 rs

def checkNo21Mutual (e21 : List (Nat × Nat)) : List (Nat × Nat) → Bool
  | [] => true
  | (a, b) :: rest => (a != b) && !(memPair b a e21) && checkNo21Mutual e21 rest

def checkNo211K4 (e21 : List (Nat × Nat)) : List (Nat × Nat × Nat) → Bool
  | [] => true
  | (a, b, c) :: rest =>
      !(memPair a b e21 && memPair a c e21) &&
      !(memPair b a e21 && memPair b c e21) &&
      !(memPair c a e21 && memPair c b e21) &&
      checkNo211K4 e21 rest

def checkNo1111K4 (k : Nat) (e3 : List (Nat × Nat × Nat)) : Bool :=
  (List.range k).all (fun a =>
    (List.range k).all (fun b =>
      if a < b then
        (List.range k).all (fun c =>
          if b < c && memTriple a b c e3 then
            (List.range k).all (fun d =>
              if c < d && memTriple a b d e3 && memTriple a c d e3 && memTriple b c d e3 then false
              else true)
          else true)
      else true))

/-- Verifies all 4 K4^(3)-free palette axioms and `d_iter > thrNum / thrDen`. -/
def checkValidWeightedBlowup
    (w : List Int) (e3 : List (Nat × Nat × Nat)) (e21 : List (Nat × Nat))
    (recParts : List Nat) (thrNum thrDen : Int) : Bool :=
  let k := w.length
  let W := sumIntL w
  let den := W * W * W - sumCubesSelected w recParts
  let num := numE3 w e3 + numE21 w e21
  decide (0 < W) && decide (0 < den) && decide (0 < thrDen) &&
  allNonnegRowL w &&
  checkNo21Rec e21 recParts &&
  checkNo21Mutual e21 e21 &&
  checkNo211K4 e21 e3 &&
  checkNo1111K4 k e3 &&
  decide (thrNum * den < thrDen * num)

/-- Exact pairwise orthogonality + cleared-denominator Ky-Fan lower-bound checker:
    Checks `u_i ≠ 0`, `<u_i, u_j> = 0` (`i ≠ j`), and `∑_i (u_i^T M u_i) / |u_i|^2 > p / q`. -/
def checkOrthAgainst (u : List Int) : List (List Int) → Bool
  | [] => true
  | v :: rest => decide (dotL u v == 0) && checkOrthAgainst u rest

def checkPairwiseOrth : List (List Int) → Bool
  | [] => true
  | u :: rest => decide (0 < normSqL u) && checkOrthAgainst u rest && checkPairwiseOrth rest

/-- Accumulates exact rational sum `(num, den)` of `(u_i^T M u_i) / |u_i|^2`. -/
def kyFanSumRat (M : List (List Int)) : List (List Int) → Int × Int
  | [] => (0, 1)
  | u :: rest =>
      let (rn, rd) := kyFanSumRat M rest
      let ui := quadFormL M u
      let di := normSqL u
      (ui * rd + rn * di, di * rd)

def checkOrthogonalKyFan (M : List (List Int)) (U : List (List Int)) (p q : Int) : Bool :=
  let (sn, sd) := kyFanSumRat M U
  decide (0 < q) && decide (U.length > 0) &&
  checkPairwiseOrth U && decide (0 < sd) && decide (p * sd < q * sn)

/-- Pure structural rooted-tree validity & exact independence polynomial DP (no Array.getD). -/
def polyAdd : List Nat → List Nat → List Nat
  | [], bs => bs
  | as, [] => as
  | a :: as, b :: bs => (a + b) :: polyAdd as bs

def polyScale (c : Nat) : List Nat → List Nat
  | [] => []
  | x :: xs => if c == 0 then [] else (c * x) :: polyScale c xs

def polyMul : List Nat → List Nat → List Nat
  | [], _ => []
  | a :: as, bs => polyAdd (polyScale a bs) (0 :: polyMul as bs)

def checkTopoRest : Nat → List Nat → Bool
  | _, [] => true
  | idx, pv :: rest => decide (pv < idx) && checkTopoRest (idx + 1) rest

def isValidTopoTree : List Nat → Bool
  | [] => false
  | p0 :: rest => decide (p0 == 0) && checkTopoRest 1 rest

def nthPair : Nat → List (List Nat × List Nat) → List Nat × List Nat
  | _, [] => ([1], [0, 1])
  | 0, x :: _ => x
  | k + 1, _ :: xs => nthPair k xs

def updatePair : Nat → (List Nat × List Nat → List Nat × List Nat) →
    List (List Nat × List Nat) → List (List Nat × List Nat)
  | _, _, [] => []
  | 0, f, x :: xs => f x :: xs
  | k + 1, f, x :: xs => x :: updatePair k f xs

def nthNat : Nat → List Nat → Nat
  | _, [] => 0
  | 0, x :: _ => x
  | k + 1, _ :: xs => nthNat k xs

def treeIndepPolyAux (parents : List Nat) : Nat → List (List Nat × List Nat) → List Nat
  | 0, dp =>
      let (iOut0, iIn0) := nthPair 0 dp
      polyAdd iOut0 iIn0
  | v + 1, dp =>
      let (iOutV, iInV) := nthPair (v + 1) dp
      let iTotV := polyAdd iOutV iInV
      let p := nthNat (v + 1) parents
      let dp' := updatePair p (fun (pOut, pIn) => (polyMul pOut iTotV, polyMul pIn iOutV)) dp
      treeIndepPolyAux parents v dp'

def treeIndepPoly (parents : List Nat) : List Nat :=
  match parents.length with
  | 0 => [1]
  | n + 1 => treeIndepPolyAux parents n (List.replicate (n + 1) ([1], [0, 1]))

def coeffAt (p : List Nat) (k : Nat) : Nat := nthNat k p

-- Built-in smoke self-tests verified strictly in kernel via `decide`
def smokeA3 : List (List Int) := [[0, 1, 1], [1, 0, 1], [1, 1, 0]]
def smokeM2 : List (List Int) := [[5, 2], [2, 5]]
def smokeL2 : List (List Int) := [[20, 0], [8, 18]] -- S=10, S^2=100; L L^T = [[400,160],[160,388]]; E=[[100,40],[40,112]] strictly DD!

private theorem int_mul_self_nonneg (x : Int) : 0 ≤ x * x := by
  match x with
  | Int.ofNat n => exact Int.natCast_nonneg (n * n)
  | Int.negSucc n =>
    have h : Int.negSucc n * Int.negSucc n = Int.ofNat ((n + 1) * (n + 1)) := rfl
    rw [h]
    exact Int.natCast_nonneg ((n + 1) * (n + 1))

/-- Executable `Check.dotL` vanishes when its right operand is empty (zero axioms). -/
theorem dotL_nil_right : ∀ xs : List Int, dotL xs [] = 0
  | [] => rfl
  | _ :: _ => rfl

/-- Executable `Check.normSqL` is non-negative for every integer vector (zero axioms). -/
theorem normSqL_nonneg : ∀ xs : List Int, 0 ≤ normSqL xs
  | [] => Int.le_refl 0
  | x :: xs => by
    unfold normSqL
    simp only [dotL]
    exact Int.add_nonneg (int_mul_self_nonneg x) (normSqL_nonneg xs)

/-- Executable `Check.matVecL` preserves matrix row count (zero axioms). -/
theorem matVecL_length : ∀ (M : List (List Int)) (v : List Int), (matVecL M v).length = M.length
  | [], _ => rfl
  | _ :: rest, v => congrArg Nat.succ (matVecL_length rest v)

theorem smoke_cw_k3 : checkCW smokeA3 [1, 1, 1] 21 10 = true := by decide
theorem smoke_rayleigh_k3 : checkRayleighInt smokeA3 [1, 1, 1] 19 10 = true := by decide
theorem smoke_cholesky_m2 : checkCholeskyDense 100 smokeM2 smokeL2 = true := by decide
theorem smoke_kyfan_m2 : checkOrthogonalKyFan smokeM2 [[1, 1], [1, -1]] 99 10 = true := by decide

end Check

#print axioms S.collatz_wielandt_sound
#print axioms S.cholesky_gershgorin_sos_sound
#print axioms S.eig_pos_of_pd
#print axioms S.rayleigh_lower_sound
#print axioms S.rayleigh_eig_lower_sound
#print axioms S.gram_psd_sound
#print axioms Check.dotL_nil_right
#print axioms Check.normSqL_nonneg
#print axioms Check.matVecL_length
#print axioms Check.smoke_cw_k3
#print axioms Check.smoke_rayleigh_k3
#print axioms Check.smoke_cholesky_m2
#print axioms Check.smoke_kyfan_m2
