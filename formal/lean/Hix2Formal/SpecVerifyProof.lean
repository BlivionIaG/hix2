/-!
# Speculative Rejection Sampling & Prefix Verification Proofs

Formalizes and proves the exact discrete mass-conservation and rollback-safety
invariants used across `hix2` speculative decoding (MTP / DFlash2 / eagle-style
prefix verification):
1. Exact integer/scaled-mass discrete rejection sampling:
   - `accept(x) = min(p(x), q(x))`, `residual(x) = p(x) - min(p(x), q(x))`
   - Pointwise and finite-support conservation (`accept + residual = p`)
   - Zero-rejection identity when `q = p`
   - Residual vs rejected draft mass balance when total masses match
   - Exact rescaled marginal recovery
2. Speculative prefix verification & rollback invariants:
   - `accepted ≤ nDraft ≤ maxDraft`
   - `lastTargetRow = accepted` (never points to a rejected draft slot `> accepted`)
   - Monotonic bounded `kvLen' = kvLen + accepted + 1`
   - Equivalence of speculative write + rollback + bonus commit
   - Confidence-gating shortening (`n' ≤ nDraft`) preserves all invariants
   - Multi-step `kvLen` upper bound
-/

namespace Hix2Formal.SpecVerify

/-! ## 1. Discrete Scaled-Mass Rejection Sampling Conservation -/

/-- Accepted mass at token `x` under target mass `px` and draft mass `qx`. -/
def acceptMass (px qx : Nat) : Nat :=
  min px qx

/-- Unnormalized residual mass at token `x`: `p(x) - min(p(x), q(x))`. -/
def residualMass (px qx : Nat) : Nat :=
  px - min px qx

theorem accept_le_target (px qx : Nat) : acceptMass px qx ≤ px := by
  unfold acceptMass
  omega

theorem accept_le_draft (px qx : Nat) : acceptMass px qx ≤ qx := by
  unfold acceptMass
  omega

theorem accept_add_residual_eq (px qx : Nat) :
    acceptMass px qx + residualMass px qx = px := by
  unfold acceptMass residualMass
  omega

theorem residual_pos_iff (px qx : Nat) :
    0 < residualMass px qx ↔ qx < px := by
  unfold residualMass
  omega

theorem residual_eq_zero_of_le (px qx : Nat) (h : px ≤ qx) :
    residualMass px qx = 0 := by
  unfold residualMass
  omega

/-- When draft equals target (`q = p`), rejection probability is identically zero. -/
theorem zero_rejection_when_eq (px : Nat) :
    acceptMass px px = px ∧ residualMass px px = 0 := by
  unfold acceptMass residualMass
  omega

/-- Sum of target/draft masses over a finite support list. -/
def sumMass {α : Type} (f : α → Nat) : List α → Nat
  | [] => 0
  | x :: xs => f x + sumMass f xs

/-- Sum of accepted masses over a finite support list. -/
def sumAccept {α : Type} (p q : α → Nat) : List α → Nat
  | [] => 0
  | x :: xs => acceptMass (p x) (q x) + sumAccept p q xs

/-- Sum of residual masses over a finite support list. -/
def sumResidual {α : Type} (p q : α → Nat) : List α → Nat
  | [] => 0
  | x :: xs => residualMass (p x) (q x) + sumResidual p q xs

theorem sumAccept_le_sumTarget {α : Type} (p q : α → Nat) (xs : List α) :
    sumAccept p q xs ≤ sumMass p xs := by
  induction xs with
  | nil => simp [sumAccept, sumMass]
  | cons x xs ih =>
    simp only [sumAccept, sumMass]
    have hx := accept_le_target (p x) (q x)
    omega

theorem sumAccept_le_sumDraft {α : Type} (p q : α → Nat) (xs : List α) :
    sumAccept p q xs ≤ sumMass q xs := by
  induction xs with
  | nil => simp [sumAccept, sumMass]
  | cons x xs ih =>
    simp only [sumAccept, sumMass]
    have hx := accept_le_draft (p x) (q x)
    omega

/-- Finite-support pointwise conservation: `sumAccept + sumResidual = sumMass p`. -/
theorem sumAccept_add_sumResidual_eq {α : Type} (p q : α → Nat) (xs : List α) :
    sumAccept p q xs + sumResidual p q xs = sumMass p xs := by
  induction xs with
  | nil => simp [sumAccept, sumResidual, sumMass]
  | cons x xs ih =>
    simp only [sumAccept, sumResidual, sumMass]
    have hx := accept_add_residual_eq (p x) (q x)
    omega

/-- Total residual mass over any finite support equals `total_p - sum accept`. -/
theorem sumResidual_eq_sub {α : Type} (p q : α → Nat) (xs : List α) :
    sumResidual p q xs = sumMass p xs - sumAccept p q xs := by
  have h := sumAccept_add_sumResidual_eq p q xs
  omega

/-- Zero-rejection identity over any finite support when `q = p`. -/
theorem zero_rejection_support {α : Type} (p : α → Nat) (xs : List α) :
    sumAccept p p xs = sumMass p xs ∧ sumResidual p p xs = 0 := by
  induction xs with
  | nil => simp [sumAccept, sumResidual, sumMass]
  | cons x xs ih =>
    simp only [sumAccept, sumResidual, sumMass]
    have hx := zero_rejection_when_eq (p x)
    omega

/-- When target and draft share total mass, total residual mass equals total rejected draft mass. -/
theorem residual_eq_rejected_draft_mass {α : Type} (p q : α → Nat) (xs : List α)
    (hTot : sumMass p xs = sumMass q xs) :
    sumResidual p q xs = sumMass q xs - sumAccept p q xs := by
  have h := sumResidual_eq_sub p q xs
  omega

/--
Exact normalized rejection-sampling marginal identity matching `src/spec/verify_core.zig:527-558`:
for target `p(x) / Z`, draft `q(x) / Z`, and nonzero total rejection probability `R / Z`
(`R = sumResidual p q xs > 0`), the algorithm accepts with unconditional mass `min(p(x), q(x)) / Z`
and, conditional on rejecting (event probability `R / Z`), resamples with probability
`residual(x) / R`. The `R` cancels identically to recover `p(x) / Z`.
(The accepted branch is NOT multiplied by `R`.)
-/
theorem normalized_marginal_eq_target {α : Type} (p q : α → Nat) (xs : List α) (x : α)
    (Z : Nat) (hR : 0 < sumResidual p q xs) :
    let R := sumResidual p q xs
    let pAcc : Rat := (acceptMass (p x) (q x) : Rat) / (Z : Rat)
    let pRej : Rat := (R : Rat) / (Z : Rat)
    let pCond : Rat := (residualMass (p x) (q x) : Rat) / (R : Rat)
    pAcc + pRej * pCond = (p x : Rat) / (Z : Rat) := by
  dsimp only
  have hRne : (sumResidual p q xs : Rat) ≠ 0 := by
    exact_mod_cast Nat.ne_of_gt hR
  have hCancel :
      ((sumResidual p q xs : Rat) / (Z : Rat)) *
        ((residualMass (p x) (q x) : Rat) / (sumResidual p q xs : Rat)) =
      (residualMass (p x) (q x) : Rat) / (Z : Rat) := by
    rw [Rat.div_def, Rat.div_def, Rat.div_def]
    calc
      ((sumResidual p q xs : Rat) * (Z : Rat)⁻¹) *
          ((residualMass (p x) (q x) : Rat) * (sumResidual p q xs : Rat)⁻¹)
        = (Z : Rat)⁻¹ * ((sumResidual p q xs : Rat) *
            ((residualMass (p x) (q x) : Rat) * (sumResidual p q xs : Rat)⁻¹)) := by
            rw [Rat.mul_comm (sumResidual p q xs : Rat) (Z : Rat)⁻¹, Rat.mul_assoc]
      _ = (Z : Rat)⁻¹ * (((sumResidual p q xs : Rat) * (sumResidual p q xs : Rat)⁻¹) *
            (residualMass (p x) (q x) : Rat)) := by
            rw [Rat.mul_comm (residualMass (p x) (q x) : Rat), Rat.mul_assoc]
      _ = (Z : Rat)⁻¹ * (1 * (residualMass (p x) (q x) : Rat)) := by
            rw [Rat.mul_inv_cancel _ hRne]
      _ = (residualMass (p x) (q x) : Rat) * (Z : Rat)⁻¹ := by
            rw [Rat.one_mul, Rat.mul_comm]
  rw [hCancel, Rat.div_def, Rat.div_def, Rat.div_def, ← Rat.add_mul]
  have hNat : acceptMass (p x) (q x) + residualMass (p x) (q x) = p x :=
    accept_add_residual_eq (p x) (q x)
  rw [← Rat.natCast_add, hNat]

/--
Same normalized marginal identity written directly in terms of integer-scaled `accept` and
conditional rejection `R * residual`: when `R = sumResidual p q xs > 0`, dividing out `R`
gives `min(p(x), q(x)) + (R * residual(x)) / R = p(x)`.
-/
theorem scaled_conditional_marginal_eq_target {α : Type} (p q : α → Nat) (xs : List α) (x : α)
    (hR : 0 < sumResidual p q xs) :
    acceptMass (p x) (q x) + (sumResidual p q xs * residualMass (p x) (q x)) / sumResidual p q xs = p x := by
  rw [Nat.mul_div_cancel_left _ hR, accept_add_residual_eq]

/--
When total rejection mass is zero (`sumResidual p q xs = 0`), every token in the support
has `acceptMass (p x) (q x) = p x`, so the accept-only normalized marginal equals `p(x) / Z`.
-/
theorem normalized_marginal_zero_reject {α : Type} (p q : α → Nat) (xs : List α) (x : α)
    (Z : Nat) (hx : x ∈ xs) (hR0 : sumResidual p q xs = 0) :
    (acceptMass (p x) (q x) : Rat) / (Z : Rat) = (p x : Rat) / (Z : Rat) := by
  have hResZero : ∀ ys : List α, x ∈ ys → sumResidual p q ys = 0 → residualMass (p x) (q x) = 0 := by
    intro ys
    induction ys with
    | nil => intro h; simp at h
    | cons y rest ih =>
      intro hMem hSum
      simp only [sumResidual] at hSum
      have hY : residualMass (p y) (q y) = 0 := by omega
      have hRest : sumResidual p q rest = 0 := by omega
      cases hMem with
      | head => exact hY
      | tail _ hIn => exact ih hIn hRest
  have hRx : residualMass (p x) (q x) = 0 := hResZero xs hx hR0
  have hAccEq : acceptMass (p x) (q x) = p x := by
    have h := accept_add_residual_eq (p x) (q x)
    omega
  rw [hAccEq]

/-! ## 2. Speculative Prefix Verification & Rollback Invariants -/

/-- State of one speculative prefix verification step. -/
structure VerifyStep where
  kvLen : Nat
  maxDraft : Nat
  nDraft : Nat
  accepted : Nat
  hDraftLe : nDraft ≤ maxDraft
  hAccLe : accepted ≤ nDraft
  deriving DecidableEq, Repr

/-- Target verification row index corresponding to the last verified/bonus token. -/
def lastTargetRow (accepted : Nat) : Nat :=
  accepted

/-- Updated KV-cache length after committing `accepted` draft tokens plus 1 target token. -/
def nextKvLen (kvLen accepted : Nat) : Nat :=
  kvLen + accepted + 1

/-- Core acceptance bounds: `accepted ≤ nDraft ≤ maxDraft`. -/
theorem verify_accepted_bounds (s : VerifyStep) :
    s.accepted ≤ s.nDraft ∧ s.nDraft ≤ s.maxDraft ∧ s.accepted ≤ s.maxDraft := by
  have := s.hDraftLe
  have := s.hAccLe
  omega

/-- `lastTargetRow` equals `accepted`, is within draft bounds, and never exceeds `accepted`. -/
theorem last_target_row_safe (s : VerifyStep) :
    lastTargetRow s.accepted = s.accepted ∧
    lastTargetRow s.accepted ≤ s.nDraft ∧
    lastTargetRow s.accepted ≤ s.maxDraft ∧
    ¬ (lastTargetRow s.accepted > s.accepted) := by
  unfold lastTargetRow
  have := s.hDraftLe
  have := s.hAccLe
  omega

/-- Any rejected draft slot `slot > accepted` is never selected as `lastTargetRow`. -/
theorem no_rejected_draft_slot_selected (s : VerifyStep) (slot : Nat)
    (hRej : s.accepted < slot) :
    lastTargetRow s.accepted ≠ slot := by
  unfold lastTargetRow
  omega

/-- `kv_len' = kv_len + accepted + 1` strictly increases and is bounded by `nDraft` and `maxDraft`. -/
theorem kv_len_monotone_and_bounded (s : VerifyStep) :
    s.kvLen < nextKvLen s.kvLen s.accepted ∧
    nextKvLen s.kvLen s.accepted ≤ s.kvLen + s.nDraft + 1 ∧
    nextKvLen s.kvLen s.accepted ≤ s.kvLen + s.maxDraft + 1 := by
  unfold nextKvLen
  have := s.hDraftLe
  have := s.hAccLe
  omega

/-- Writing `nDraft` speculative KV slots, rolling back `nDraft - accepted`, and appending 1 yields `nextKvLen`. -/
theorem rollback_kv_len_exact (s : VerifyStep) :
    (s.kvLen + s.nDraft) - (s.nDraft - s.accepted) + 1 = nextKvLen s.kvLen s.accepted := by
  unfold nextKvLen
  have := s.hAccLe
  omega

/--
Confidence-gating shortening: reducing `nDraft` to `n' ≤ nDraft` and clamping `accepted`
to `min accepted n'` preserves all verification, row-index, and KV-length bounds.
-/
def confidenceGate (s : VerifyStep) (n' : Nat) (hShort : n' ≤ s.nDraft) : VerifyStep where
  kvLen := s.kvLen
  maxDraft := s.maxDraft
  nDraft := n'
  accepted := min s.accepted n'
  hDraftLe := Nat.le_trans hShort s.hDraftLe
  hAccLe := Nat.min_le_right s.accepted n'

theorem confidence_gate_preserves_invariants (s : VerifyStep) (n' : Nat)
    (hShort : n' ≤ s.nDraft) :
    let s' := confidenceGate s n' hShort
    s'.accepted ≤ s'.nDraft ∧
    s'.nDraft ≤ s.nDraft ∧
    s'.nDraft ≤ s.maxDraft ∧
    lastTargetRow s'.accepted = s'.accepted ∧
    nextKvLen s'.kvLen s'.accepted ≤ nextKvLen s.kvLen s.accepted := by
  simp only [confidenceGate, lastTargetRow, nextKvLen]
  have := s.hDraftLe
  have := s.hAccLe
  refine ⟨by omega, hShort, Nat.le_trans hShort s.hDraftLe, ?_, by omega⟩
  trivial

/-- Multi-step KV length upper bound after `k` verify steps capped by `maxDraft`. -/
def advanceKvLenList (kvLen : Nat) : List Nat → Nat
  | [] => kvLen
  | acc :: rest => advanceKvLenList (nextKvLen kvLen acc) rest

theorem multi_step_kv_len_bound (kvLen maxDraft : Nat) (accs : List Nat)
    (hAll : ∀ a ∈ accs, a ≤ maxDraft) :
    kvLen ≤ advanceKvLenList kvLen accs ∧
    advanceKvLenList kvLen accs ≤ kvLen + accs.length * (maxDraft + 1) := by
  induction accs generalizing kvLen with
  | nil =>
    simp [advanceKvLenList]
  | cons a rest ih =>
    have ha : a ≤ maxDraft := hAll a (by simp)
    have hRest : ∀ x ∈ rest, x ≤ maxDraft := fun x hx => hAll x (by simp [hx])
    have ⟨hLo, hHi⟩ := ih (nextKvLen kvLen a) hRest
    simp only [advanceKvLenList, List.length_cons, nextKvLen] at *
    have hMul : (rest.length + 1) * (maxDraft + 1) = rest.length * (maxDraft + 1) + (maxDraft + 1) := by
      rw [Nat.add_mul, Nat.one_mul]
    omega

end Hix2Formal.SpecVerify
