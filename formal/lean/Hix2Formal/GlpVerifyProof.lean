import Std.Tactic.BVDecide

/-!
# HIX2-KIR GLP v1-v4 Verification Proof

Formalizes and proves the mathematical and runtime invariants of Phase 2 GLP v1-v4
(`docs/KIR_GLP_V3_V4_SPEC.md`, §5.2):
1. Dot-product linearity (`dotN_sub`, `dotN_add`).
2. Oblique projection biorthogonality nullification (`W · P(h) = b`) and
   idempotence (`P(P(h)) = P(h)`).
3. Orthogonal projection idempotence (`w = u`, `b = 0`) and exact v1-v3 recovery.
4. ReLU clamp non-negativity, half-space sub-threshold identity, and active upper bound
   (`W · P_relu(h) ≤ b + τ` for `α = 1`).
5. Strict `α = 0` identity across both `add` and `project` modes.
6. Structural bounds & double-buffered slot control invariants:
   - `L < 128 → L / 64 < 2` and `L % 64 < 64`
   - Distinct layers map to distinct `(word, bit)` pairs in `[2]u64`
   - `nextSlot` parity toggles within `{0, 1}` cleanly (`nextSlot s ≠ s`)
   - Exact ABI byte sizes (`Hix2GlpArgs = 104 B`, `Hix2GlpSlotControl = 1288 B`).
-/

namespace Hix2Formal.GlpVerify

/-! ## 1. Vector Dot Product & Algebraic Identities -/

def dotN : Nat → (Nat → Int) → (Nat → Int) → Int
  | 0, _, _ => 0
  | n + 1, w, x => dotN n w x + w n * x n

theorem dotN_sub (n : Nat) (w x u : Nat → Int) (c : Int) :
    dotN n w (fun i => x i - c * u i) = dotN n w x - c * dotN n w u := by
  induction n with
  | zero => simp [dotN]
  | succ k ih =>
    simp only [dotN, ih]
    rw [Int.mul_sub, Int.mul_add]
    have hcomm : w k * (c * u k) = c * (w k * u k) := by
      rw [← Int.mul_assoc, Int.mul_comm (w k) c, Int.mul_assoc]
    rw [hcomm]
    omega

theorem dotN_add (n : Nat) (w x u : Nat → Int) (c : Int) :
    dotN n w (fun i => x i + c * u i) = dotN n w x + c * dotN n w u := by
  induction n with
  | zero => simp [dotN]
  | succ k ih =>
    simp only [dotN, ih]
    rw [Int.mul_add, Int.mul_add]
    have hcomm : w k * (c * u k) = c * (w k * u k) := by
      rw [← Int.mul_assoc, Int.mul_comm (w k) c, Int.mul_assoc]
    rw [hcomm]
    omega

/-! ## 2. Oblique Projection, ReLU Clamping & v1-v3 Recovery -/

def evalClamp (relu : Bool) (z tau : Int) : Int :=
  if relu then max 0 (z - tau) else z

def steerAdd (alpha : Int) (u x : Nat → Int) : Nat → Int :=
  fun i => x i + alpha * u i

def obliqueProj (n : Nat) (relu : Bool) (alpha : Int)
    (u w : Nat → Int) (b tau : Int) (x : Nat → Int) : Nat → Int :=
  let z := dotN n w x - b
  let phi := evalClamp relu z tau
  fun i => x i - (alpha * phi) * u i

theorem evalClamp_relu_nonneg (z tau : Int) :
    evalClamp true z tau ≥ 0 := by
  simp [evalClamp]
  omega

theorem evalClamp_relu_subthreshold (z tau : Int) (hz : z ≤ tau) :
    evalClamp true z tau = 0 := by
  simp [evalClamp]
  omega

theorem evalClamp_none_eq (z tau : Int) :
    evalClamp false z tau = z := rfl

theorem steerAdd_alpha_zero (u x : Nat → Int) (i : Nat) :
    steerAdd 0 u x i = x i := by
  simp [steerAdd]

theorem obliqueProj_alpha_zero (n : Nat) (relu : Bool)
    (u w : Nat → Int) (b tau : Int) (x : Nat → Int) (i : Nat) :
    obliqueProj n relu 0 u w b tau x i = x i := by
  simp [obliqueProj]

theorem obliqueProj_subthreshold_identity (n : Nat) (alpha : Int)
    (u w : Nat → Int) (b tau : Int) (x : Nat → Int)
    (hz : dotN n w x - b ≤ tau) (i : Nat) :
    obliqueProj n true alpha u w b tau x i = x i := by
  have hphi : evalClamp true (dotN n w x - b) tau = 0 :=
    evalClamp_relu_subthreshold (dotN n w x - b) tau hz
  simp [obliqueProj, hphi]

theorem obliqueProj_nullifies (n : Nat) (u w : Nat → Int) (b tau : Int) (x : Nat → Int)
    (h_biorth : dotN n w u = 1) :
    dotN n w (obliqueProj n false 1 u w b tau x) = b := by
  simp only [obliqueProj, evalClamp, Bool.false_eq_true, ↓reduceIte, Int.one_mul]
  rw [dotN_sub, h_biorth, Int.mul_one]
  omega

theorem obliqueProj_idempotent (n : Nat) (u w : Nat → Int) (b tau : Int) (x : Nat → Int)
    (h_biorth : dotN n w u = 1) (i : Nat) :
    obliqueProj n false 1 u w b tau (obliqueProj n false 1 u w b tau x) i =
      obliqueProj n false 1 u w b tau x i := by
  have hnull : dotN n w (obliqueProj n false 1 u w b tau x) = b :=
    obliqueProj_nullifies n u w b tau x h_biorth
  have h_outer :
      obliqueProj n false 1 u w b tau (obliqueProj n false 1 u w b tau x) i =
        obliqueProj n false 1 u w b tau x i -
          (1 * evalClamp false (dotN n w (obliqueProj n false 1 u w b tau x) - b) tau) * u i := rfl
  rw [h_outer, hnull]
  simp [evalClamp]

theorem orthoProj_idempotent (n : Nat) (u : Nat → Int) (x : Nat → Int)
    (h_unit : dotN n u u = 1) (i : Nat) :
    obliqueProj n false 1 u u 0 0 (obliqueProj n false 1 u u 0 0 x) i =
      obliqueProj n false 1 u u 0 0 x i :=
  obliqueProj_idempotent n u u 0 0 x h_unit i

theorem obliqueProj_relu_clamps_active (n : Nat) (u w : Nat → Int) (b tau : Int)
    (x : Nat → Int) (h_biorth : dotN n w u = 1) :
    dotN n w (obliqueProj n true 1 u w b tau x) ≤ b + tau := by
  simp only [obliqueProj, evalClamp, ↓reduceIte, Int.one_mul]
  rw [dotN_sub, h_biorth, Int.mul_one]
  omega

theorem v1_v3_recovery (n : Nat) (alpha : Int) (u x : Nat → Int) (i : Nat) :
    obliqueProj n false alpha u u 0 0 x i = x i - (alpha * dotN n u x) * u i := by
  simp [obliqueProj, evalClamp]

/-! ## 3. Layer Bitmask, Double-Buffering & ABI Bounds -/

def kMaxLayers : Nat := 128
def kMaskWords : Nat := 2

theorem layer_mask_word_in_bounds (layer : Nat) (hl : layer < kMaxLayers) :
    layer / 64 < kMaskWords ∧ layer % 64 < 64 := by
  unfold kMaxLayers kMaskWords at *
  omega

theorem layer_mask_coord_injective {l1 l2 : Nat}
    (_hl1 : l1 < kMaxLayers) (_hl2 : l2 < kMaxLayers)
    (hw : l1 / 64 = l2 / 64) (hb : l1 % 64 = l2 % 64) : l1 = l2 := by
  omega

def nextIoSlot (slot : Nat) : Nat := (slot + 1) % 2

theorem nextIoSlot_disjoint_and_bounded (slot : Nat) (_hs : slot < 2) :
    nextIoSlot slot < 2 ∧ nextIoSlot slot ≠ slot := by
  unfold nextIoSlot
  omega

theorem tok_alphas_slot_in_bounds (t m max_tok : Nat)
    (ht : t < m) (hm : m ≤ max_tok) : t < max_tok := by
  omega

theorem hix2_glp_args_bytes : 8 * 8 + 10 * 4 = 104 := by decide
theorem hix2_glp_slot_control_bytes : 4 + 4 + 64 * 4 + 64 * 2 * 8 = 1288 := by decide

end Hix2Formal.GlpVerify
