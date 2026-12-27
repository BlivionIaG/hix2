/-!
# KV Ring Anti-Aliasing & VRAM Budget Arbiter Proofs

Formalizes and proves the memory-safety invariants across `src/mem/kv_o1.zig`
and `src/mem/vram_arbiter.zig`:
1. SWA speculative ring anti-aliasing: for window `W`, max draft `D`, and ring
   capacity `C ≥ W + D`, every speculative draft position `pos + d` (`d < D`)
   maps to a distinct slot from every live window position `t` (`(pos + d) % C ≠ t % C`).
   Includes an explicit counterexample theorem showing collision when `C = W` and `D ≥ 1`.
2. `KirKvO1` ring-slot non-aliasing for any active window of length `≤ cap`, plus
   disjointness of Tier-0 episodic ring and Tier-1 landmark address ranges.
3. `VramBudgetArbiter` grant/release conservation invariant: guarded `grant`
   (`used + req ≤ budget`) and `release` (`req ≤ used`) preserve `used ≤ budget`
   (protecting the KFD safety reserve watermark) and `used = sum(activeGrants)`
   across arbitrary operation traces, including capped auxiliary arenas.
-/

namespace Hix2Formal.KvRingArbiter

/-! ## 1. SWA Speculative Ring Anti-Aliasing (`C ≥ W + D`) -/

/-- Ring slot mapping `pos % cap`. -/
def ringSlot (cap pos : Nat) : Nat :=
  pos % cap

theorem ringSlot_lt_cap {cap pos : Nat} (hCap : 0 < cap) :
    ringSlot cap pos < cap := by
  unfold ringSlot
  exact Nat.mod_lt pos hCap

/-- Two positions separated by `0 < delta < cap` map to distinct ring slots. -/
theorem ringSlot_ne_of_diff_lt_cap {cap a b : Nat}
    (hLt : a < b) (hSpan : b - a < cap) :
    ringSlot cap a ≠ ringSlot cap b := by
  unfold ringSlot
  intro hEq
  have hPos : 0 < cap := by omega
  have hDivA := Nat.div_add_mod a cap
  have hDivB := Nat.div_add_mod b cap
  have hQlt : a / cap < b / cap := by
    have hLe : a / cap ≤ b / cap := Nat.div_le_div_right (Nat.le_of_lt hLt)
    rcases Nat.lt_or_eq_of_le hLe with h | hEqQ
    · exact h
    · rw [hEqQ] at hDivA
      omega
  have hQdiff : cap * (b / cap) ≥ cap * (a / cap) + cap := by
    have hStep : a / cap + 1 ≤ b / cap := hQlt
    calc
      cap * (b / cap) ≥ cap * (a / cap + 1) := Nat.mul_le_mul_left cap hStep
      _ = cap * (a / cap) + cap := by rw [Nat.mul_add, Nat.mul_one]
  omega

/--
SWA speculative ring anti-aliasing theorem (steady state `pos ≥ W`):
when `C ≥ W + D`, every speculative draft write `pos + d` (`d < D`) maps to a
distinct ring slot from every live window position `t ∈ [pos - W, pos)`.
-/
theorem swa_spec_ring_no_alias (W D C pos d t : Nat)
    (hCap : W + D ≤ C)
    (hDraft : d < D)
    (hWinLo : pos - W ≤ t)
    (hWinHi : t < pos) :
    ringSlot C (pos + d) ≠ ringSlot C t := by
  intro hEq
  have hSpan : (pos + d) - t < C := by omega
  exact ringSlot_ne_of_diff_lt_cap (by omega : t < pos + d) hSpan hEq.symm

/--
SWA speculative ring anti-aliasing during short prefix (`pos < W`):
every draft write `pos + d` (`d < D`) is distinct from every prior token `t < pos`.
-/
theorem swa_spec_ring_no_alias_prefix (W D C pos d t : Nat)
    (hCap : W + D ≤ C)
    (hPosLtW : pos < W)
    (hDraft : d < D)
    (hPrior : t < pos) :
    ringSlot C (pos + d) ≠ ringSlot C t := by
  exact swa_spec_ring_no_alias W D C pos d t hCap hDraft (by omega) hPrior

/-- Distinct draft offsets `d1 ≠ d2 < D` map to distinct ring slots when `C ≥ W + D`. -/
theorem swa_spec_ring_drafts_distinct (W D C pos d1 d2 : Nat)
    (hCap : W + D ≤ C)
    (hd1 : d1 < D) (hd2 : d2 < D)
    (hNe : d1 ≠ d2) :
    ringSlot C (pos + d1) ≠ ringSlot C (pos + d2) := by
  rcases Nat.lt_or_gt_of_ne hNe with hLt | hGt
  · exact ringSlot_ne_of_diff_lt_cap (by omega : pos + d1 < pos + d2) (by omega)
  · intro hEq
    exact ringSlot_ne_of_diff_lt_cap (by omega : pos + d2 < pos + d1) (by omega) hEq.symm

/--
Explicit counterexample when `C = W` (missing the `+ D` headroom):
for any `W > 0`, `D ≥ 1`, and `pos ≥ W`, draft slot `d = 0` overwrites live
window position `t = pos - W`.
-/
theorem swa_spec_ring_collision_when_cap_eq_W (W D pos : Nat)
    (hW : 0 < W) (hD : 1 ≤ D) (hPos : W ≤ pos) :
    let d := 0
    let t := pos - W
    d < D ∧ pos - W ≤ t ∧ t < pos ∧ ringSlot W (pos + d) = ringSlot W t := by
  refine ⟨by omega, Nat.le_refl _, by omega, ?_⟩
  unfold ringSlot
  have hEq : pos + 0 = (pos - W) + W := by omega
  rw [hEq, Nat.add_mod_right]

/-- Concrete collision instance: `W = 4, D = 1, C = 4, pos = 4` aliases draft `pos=4` with `t=0`. -/
theorem swa_spec_ring_collision_concrete :
    ringSlot 4 (4 + 0) = ringSlot 4 0 := by
  decide

/-! ## 2. `KirKvO1` Ring Non-Aliasing & Disjoint Tier-0 / Tier-1 Ranges -/

/-- Any active `KirKvO1` window of length `len ≤ cap` has pairwise distinct ring slots. -/
theorem kirKvO1_window_non_aliasing (cap start len p1 p2 : Nat)
    (hLen : len ≤ cap)
    (hp1 : start ≤ p1 ∧ p1 < start + len)
    (hp2 : start ≤ p2 ∧ p2 < start + len)
    (hSlotEq : ringSlot cap p1 = ringSlot cap p2) :
    p1 = p2 := by
  rcases Nat.lt_trichotomy p1 p2 with hLt | hEq | hGt
  · exact False.elim (ringSlot_ne_of_diff_lt_cap hLt (by omega) hSlotEq)
  · exact hEq
  · exact False.elim (ringSlot_ne_of_diff_lt_cap hGt (by omega) hSlotEq.symm)

/-- Linear byte address for a slot-indexed Tier-0 ring entry. -/
def tier0Addr (base slot recBytes off : Nat) : Nat :=
  base + slot * recBytes + off

/-- Linear byte address for a Tier-1 landmark entry. -/
def tier1Addr (base lmIdx lmBytes off : Nat) : Nat :=
  base + lmIdx * lmBytes + off

theorem tier0Addr_in_bounds {base cap slot recBytes off : Nat}
    (hSlot : slot < cap) (hOff : off < recBytes) :
    base ≤ tier0Addr base slot recBytes off ∧
    tier0Addr base slot recBytes off < base + cap * recBytes := by
  unfold tier0Addr
  have hStep : (slot + 1) * recBytes ≤ cap * recBytes := Nat.mul_le_mul_right recBytes hSlot
  rw [Nat.add_mul, Nat.one_mul] at hStep
  omega

theorem tier1Addr_in_bounds {base lmCap lmIdx lmBytes off : Nat}
    (hIdx : lmIdx < lmCap) (hOff : off < lmBytes) :
    base ≤ tier1Addr base lmIdx lmBytes off ∧
    tier1Addr base lmIdx lmBytes off < base + lmCap * lmBytes := by
  unfold tier1Addr
  have hStep : (lmIdx + 1) * lmBytes ≤ lmCap * lmBytes := Nat.mul_le_mul_right lmBytes hIdx
  rw [Nat.add_mul, Nat.one_mul] at hStep
  omega

/-- Disjointness of Tier-0 episodic ring and Tier-1 landmark buffer address spaces. -/
theorem tier0_tier1_ranges_disjoint
    {t0Base t0Cap t0RecBytes t1Base t1Cap t1LmBytes : Nat}
    {slot lmIdx off0 off1 : Nat}
    (hSep : t0Base + t0Cap * t0RecBytes ≤ t1Base)
    (hSlot : slot < t0Cap) (hOff0 : off0 < t0RecBytes)
    (hIdx : lmIdx < t1Cap) (hOff1 : off1 < t1LmBytes) :
    tier0Addr t0Base slot t0RecBytes off0 ≠ tier1Addr t1Base lmIdx t1LmBytes off1 := by
  have ⟨_, h0Hi⟩ := tier0Addr_in_bounds (base := t0Base) hSlot hOff0
  have ⟨h1Lo, _⟩ := tier1Addr_in_bounds (base := t1Base) hIdx hOff1
  omega

/-- Combined `KirKvO1` theorem: distinct active positions map to disjoint Tier-0 byte addresses. -/
theorem kirKvO1_tier0_active_addrs_disjoint
    {t0Base cap recBytes start len p1 p2 off1 off2 : Nat}
    (_hCap : 0 < cap) (hLen : len ≤ cap)
    (hp1 : start ≤ p1 ∧ p1 < start + len)
    (hp2 : start ≤ p2 ∧ p2 < start + len)
    (hOff1 : off1 < recBytes) (hOff2 : off2 < recBytes)
    (hNe : p1 ≠ p2) :
    tier0Addr t0Base (ringSlot cap p1) recBytes off1 ≠
    tier0Addr t0Base (ringSlot cap p2) recBytes off2 := by
  intro hEq
  unfold tier0Addr at hEq
  have hMulEq : ringSlot cap p1 * recBytes + off1 = ringSlot cap p2 * recBytes + off2 :=
    Nat.add_left_cancel (n := t0Base) (by simpa [Nat.add_assoc] using hEq)
  have hOffEq : off1 = off2 := by
    have hm := congrArg (· % recBytes) hMulEq
    simpa [Nat.add_mod, Nat.mul_mod_left, Nat.mod_eq_of_lt hOff1, Nat.mod_eq_of_lt hOff2] using hm
  subst hOffEq
  have hPos : 0 < recBytes := Nat.lt_of_le_of_lt (Nat.zero_le _) hOff1
  have hSlotEq : ringSlot cap p1 = ringSlot cap p2 :=
    Nat.eq_of_mul_eq_mul_right hPos (Nat.add_right_cancel hMulEq)
  exact hNe (kirKvO1_window_non_aliasing cap start len p1 p2 hLen hp1 hp2 hSlotEq)

/-! ## 3. `VramBudgetArbiter` Grant / Release Conservation Invariant -/

/-- Sum of all active grant sizes. -/
def sumGrants : List Nat → Nat
  | [] => 0
  | g :: gs => g + sumGrants gs

/--
State of `VramBudgetArbiter`:
- `budget = totalVram - kfdSafetyReserve`
- `used` tracks total allocated bytes across all classes (including auxiliary arenas)
- `auxUsed` tracks bytes allocated inside a growth-capped auxiliary arena (`auxUsed ≤ auxCap`)
- `activeGrants` records the multiset of outstanding grant sizes
-/
structure ArbiterState where
  totalVram : Nat
  kfdReserve : Nat
  auxCap : Nat
  used : Nat
  auxUsed : Nat
  activeGrants : List Nat
  hReserve : kfdReserve ≤ totalVram
  hUsedLe : used ≤ totalVram - kfdReserve
  hSumEq : used = sumGrants activeGrants
  hAuxLe : auxUsed ≤ auxCap
  hAuxInUsed : auxUsed ≤ used

/-- Usable VRAM headroom above the hard KFD safety reserve watermark. -/
def ArbiterState.budget (s : ArbiterState) : Nat :=
  s.totalVram - s.kfdReserve

/-- Construct an empty arbiter state with zero allocations. -/
def ArbiterState.init (totalVram kfdReserve auxCap : Nat) (hRes : kfdReserve ≤ totalVram) :
    ArbiterState where
  totalVram := totalVram
  kfdReserve := kfdReserve
  auxCap := auxCap
  used := 0
  auxUsed := 0
  activeGrants := []
  hReserve := hRes
  hUsedLe := Nat.zero_le _
  hSumEq := rfl
  hAuxLe := Nat.zero_le _
  hAuxInUsed := Nat.zero_le _

/-- Guarded `grant`: succeeds iff `used + req ≤ budget`. -/
def tryGrant (s : ArbiterState) (req : Nat) : Option ArbiterState :=
  if h : s.used + req ≤ s.budget then
    some {
      s with
      used := s.used + req
      activeGrants := req :: s.activeGrants
      hUsedLe := h
      hSumEq := by simp [sumGrants, s.hSumEq]; omega
      hAuxInUsed := Nat.le_trans s.hAuxInUsed (Nat.le_add_right s.used req)
    }
  else
    none

/-- Guarded growth-capped auxiliary arena grant: enforces both `auxUsed + req ≤ auxCap` and `used + req ≤ budget`. -/
def tryGrantAux (s : ArbiterState) (req : Nat) : Option ArbiterState :=
  if h : s.used + req ≤ s.budget ∧ s.auxUsed + req ≤ s.auxCap then
    some {
      s with
      used := s.used + req
      auxUsed := s.auxUsed + req
      activeGrants := req :: s.activeGrants
      hUsedLe := h.1
      hSumEq := by simp [sumGrants, s.hSumEq]; omega
      hAuxLe := h.2
      hAuxInUsed := Nat.add_le_add_right s.hAuxInUsed req
    }
  else
    none

/-- Exact `sumGrants` lemma for removing a present grant element. -/
theorem sumGrants_erase_of_mem {gs : List Nat} {req : Nat} (hMem : req ∈ gs) :
    req ≤ sumGrants gs ∧ sumGrants (gs.erase req) = sumGrants gs - req := by
  induction gs with
  | nil => simp at hMem
  | cons g rest ih =>
    simp only [List.erase_cons]
    by_cases hEq : (g == req) = true
    · have hGR : g = req := eq_of_beq hEq
      subst hGR
      simp [sumGrants]
    · have hNe : g ≠ req := fun h => hEq (beq_iff_eq.mpr h)
      have hRest : req ∈ rest := by
        simp [hNe.symm] at hMem
        exact hMem
      have ⟨hLe, hEr⟩ := ih hRest
      simp only [hEq, Bool.false_eq_true, ↓reduceIte, sumGrants, hEr]
      omega

/-- Guarded `release` of an active grant `req`: succeeds iff `req ∈ activeGrants` and `req ≤ used`. -/
def tryRelease (s : ArbiterState) (req : Nat) : Option ArbiterState :=
  if h : req ∈ s.activeGrants ∧ req ≤ s.used ∧ req + s.auxUsed ≤ s.used then
    some {
      s with
      used := s.used - req
      activeGrants := s.activeGrants.erase req
      hUsedLe := Nat.le_trans (Nat.sub_le s.used req) s.hUsedLe
      hSumEq := by
        have ⟨_, hEr⟩ := sumGrants_erase_of_mem h.1
        rw [hEr, ← s.hSumEq]
      hAuxInUsed := by omega
    }
  else
    none

/-- Guarded `release` from the auxiliary arena. -/
def tryReleaseAux (s : ArbiterState) (req : Nat) : Option ArbiterState :=
  if h : req ∈ s.activeGrants ∧ req ≤ s.auxUsed then
    some {
      s with
      used := s.used - req
      auxUsed := s.auxUsed - req
      activeGrants := s.activeGrants.erase req
      hUsedLe := Nat.le_trans (Nat.sub_le s.used req) s.hUsedLe
      hSumEq := by
        have ⟨_, hEr⟩ := sumGrants_erase_of_mem h.1
        rw [hEr, ← s.hSumEq]
      hAuxLe := Nat.le_trans (Nat.sub_le s.auxUsed req) s.hAuxLe
      hAuxInUsed := by
        have := s.hAuxInUsed
        omega
    }
  else
    none

/-- Arbiters' core safety predicate: reserve protected, exact sum conservation, aux bound. -/
def arbiterInv (s : ArbiterState) : Prop :=
  s.used ≤ s.budget ∧
  s.kfdReserve ≤ s.totalVram - s.used ∧
  s.used = sumGrants s.activeGrants ∧
  s.auxUsed ≤ s.auxCap

theorem arbiterState_satisfies_inv (s : ArbiterState) : arbiterInv s := by
  have hRes := s.hReserve
  have hUsed := s.hUsedLe
  refine ⟨hUsed, ?_, s.hSumEq, s.hAuxLe⟩
  unfold ArbiterState.budget at *
  omega

theorem tryGrant_rejects_over_budget (s : ArbiterState) (req : Nat)
    (hOver : s.budget < s.used + req) :
    tryGrant s req = none := by
  unfold tryGrant
  have hNot : ¬ (s.used + req ≤ s.budget) := by omega
  simp [hNot]

theorem tryGrantAux_rejects_over_cap (s : ArbiterState) (req : Nat)
    (hOver : s.auxCap < s.auxUsed + req) :
    tryGrantAux s req = none := by
  unfold tryGrantAux
  have hNot : ¬ (s.used + req ≤ s.budget ∧ s.auxUsed + req ≤ s.auxCap) := by omega
  simp [hNot]

/-- Operations on `VramBudgetArbiter`. -/
inductive ArbiterOp where
  | grant (req : Nat)
  | grantAux (req : Nat)
  | release (req : Nat)
  | releaseAux (req : Nat)
  deriving DecidableEq, Repr

/-- Apply a single operation; rejected ops leave state unchanged (fail-closed). -/
def applyOp (s : ArbiterState) (op : ArbiterOp) : ArbiterState :=
  let next := match op with
    | .grant req => tryGrant s req
    | .grantAux req => tryGrantAux s req
    | .release req => tryRelease s req
    | .releaseAux req => tryReleaseAux s req
  next.getD s

/-- Apply an arbitrary sequence of grant/release operations. -/
def applyTrace (s : ArbiterState) : List ArbiterOp → ArbiterState
  | [] => s
  | op :: ops => applyTrace (applyOp s op) ops

/-- Conservation theorem: every arbitrary grant/release trace preserves all arbiter invariants. -/
theorem applyTrace_preserves_inv (s : ArbiterState) (ops : List ArbiterOp) :
    arbiterInv (applyTrace s ops) :=
  arbiterState_satisfies_inv (applyTrace s ops)

/-- Trace never alters `totalVram`, `kfdReserve`, or `auxCap`. -/
theorem applyTrace_preserves_limits (s : ArbiterState) (ops : List ArbiterOp) :
    (applyTrace s ops).totalVram = s.totalVram ∧
    (applyTrace s ops).kfdReserve = s.kfdReserve ∧
    (applyTrace s ops).auxCap = s.auxCap := by
  induction ops generalizing s with
  | nil => exact ⟨rfl, rfl, rfl⟩
  | cons op ops ih =>
    have hStep : (applyOp s op).totalVram = s.totalVram ∧
                 (applyOp s op).kfdReserve = s.kfdReserve ∧
                 (applyOp s op).auxCap = s.auxCap := by
      cases op <;> simp only [applyOp, tryGrant, tryGrantAux, tryRelease, tryReleaseAux] <;>
        split <;> exact ⟨rfl, rfl, rfl⟩
    have ⟨h1, h2, h3⟩ := ih (applyOp s op)
    exact ⟨h1.trans hStep.1, h2.trans hStep.2.1, h3.trans hStep.2.2⟩

end Hix2Formal.KvRingArbiter
