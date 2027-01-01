import Mathlib
import Arche.Core

/-!
# THEIA Silicon Symbolic ROBDD Quotient, Hybrid Mode-A/B Co-Processor & Generic ISA Lifter Laws (`TheiaSilicon.SymbolicAndHybridLifterLaws`)

Machine-checked, `0 sorry`, `0` warning formalization (`[propext, Classical.choice, Quot.sound]`)
of the six algebraic and symbolic-bisimulation laws backing THEIA's scale-free Symbolic ROBDD
Quotient (`theia.core.quotient`), Hybrid Mode-A/B Co-Processor Synthesis
(`theia_silicon.coprocessor`), and Generic Bounded-ISA Machine-Code
Slice Lifter (`SHL_01–SHL_06`):

1. **`SHL_01` (`SHL_01_symbolic_bisimulation_inductive_fixed_point_implies_all_word_trace_equality`):**
   Any symbolic relation `E : S → S → Prop` closed under 1-step Mealy output equality and
   next-state transition closure preserves `E` and exact observable outputs across all finite
   input words `ws : List A`.
2. **`SHL_02` (`SHL_02_symbolic_unobservable_register_projection_soundness_across_arbitrary_width`):**
   When an arbitrarily wide unobservable/cosmetic register bank `U` (e.g., 16-bit cosmetic timers or free-running tick counters)
   is invariant under symbolic Mealy bisimulation `E` across a transition-closed reachable kernel
   predicate `RK`, projecting `U` to any constant `u0` preserves exact all-time observable traces.
3. **`SHL_03` (`SHL_03_symbolic_clone_substitution_preserves_all_time_mealy_trace`):**
   When two state registers `(c1, c2) : C × C` satisfy `c1 = c2` across an inductively invariant
   reachable predicate `R`, eliminating the shadow register and substituting the canonical register
   preserves exact all-time state trajectories and observable Mealy traces.
4. **`SHL_04` (`SHL_04_positive_cone_coprocessor_busy_interlock_holds_caller_latch_and_blocks_commit`):**
   In a pure positive-cone (`s ∈ {0, +1}`) Hybrid Mode-A + Mode-B `OneLawCSR`, while `done_pin = 0`
   during co-processor execution, every Mode-A caller state latch `q_call` remains trapped inside
   its `z_hold` holding basin while the commit transfer coordinate `tr_commit` outputs identically `0`.
5. **`SHL_05` (`SHL_05_positive_cone_coprocessor_done_handover_commits_result_vs_stuck_busy_quench`):**
   When the Mode-B co-processor asserts `done_pin ≥ d_lo` and clears `busy_pin = 0`, `tr_commit`
   cleanly transfers `res_pin ≥ r_lo` above `out_lo`, whereas a stuck `busy_pin ≥ b_hi` pure
   denominator shunt quenches `tr_commit` into the `shrinkTau` deadzone (`= 0`).
6. **`SHL_06` (`SHL_06_isa_scratch_register_overwrite_induces_exact_mealy_bisimulation`):**
   When a lifted bounded-ISA step subroutine overwrites CPU scratch registers and ALU
   flags `R` before reading them on every cycle (`hoverwrite`), the projected state-memory kernel `W`
   simulates the full `(W × R)` CPU+memory machine with zero observable drift across all input traces.

All theorems rest solely on `[propext, Classical.choice, Quot.sound]`.
-/

set_option autoImplicit false

namespace TheiaSilicon.SymbolicAndHybridLifterLaws

open Real
open Arche.Core

private lemma self_div_monotone {gL a b : ℝ} (hgL : 0 < gL) (ha : 0 ≤ a) (hab : a ≤ b) :
    a / (gL + a) ≤ b / (gL + b) := by
  have hda : 0 < gL + a := by linarith
  have hdb : 0 < gL + b := by linarith
  rw [div_le_div_iff₀ hda hdb]
  nlinarith

private lemma shrinkTau_ge_of_ge_add {tau y out_lo : ℝ}
    (hout : 0 < out_lo) (hy : out_lo + tau ≤ y) :
    out_lo ≤ shrinkTau tau y := by
  unfold shrinkTau
  have hlt : tau < y := by linarith
  rw [if_pos hlt]
  linarith

private lemma shrinkTau_eq_zero_of_nonneg_le {tau y : ℝ}
    (htau : 0 ≤ tau) (hy0 : 0 ≤ y) (hyle : y ≤ tau) :
    shrinkTau tau y = 0 := by
  unfold shrinkTau
  have h1 : ¬ (tau < y) := not_lt.mpr hyle
  have h2 : ¬ (y < -tau) := not_lt.mpr (by linarith)
  rw [if_neg h1, if_neg h2]

/-! ## §1. Scale-Free Symbolic ROBDD Bisimulation, Register Projection & Clone Folding (`SHL_01–SHL_03`) -/

private lemma bisim_foldl
    {S A O : Type*} (step : S → A → S) (obs : S → A → O) (E : S → S → Prop)
    (hbisim : ∀ s1 s2, E s1 s2 → ∀ a, obs s1 a = obs s2 a ∧ E (step s1 a) (step s2 a)) :
    ∀ (ws : List A) {s1 s2 : S}, E s1 s2 → E (ws.foldl step s1) (ws.foldl step s2) := by
  intro ws
  induction ws with
  | nil =>
    intro s1 s2 h0
    exact h0
  | cons b bs ih =>
    intro s1 s2 h0
    simp only [List.foldl_cons]
    exact ih ((hbisim s1 s2 h0 b).2)

/-- **`SHL_01`: Symbolic Mealy Bisimulation Fixed Point Implies All-Word Trace Equality.** -/
theorem SHL_01_symbolic_bisimulation_inductive_fixed_point_implies_all_word_trace_equality
    {S A O : Type*} (step : S → A → S) (obs : S → A → O) (E : S → S → Prop)
    (hbisim : ∀ s1 s2, E s1 s2 → ∀ a, obs s1 a = obs s2 a ∧ E (step s1 a) (step s2 a))
    {s1 s2 : S} (h0 : E s1 s2) (ws : List A) (a : A) :
    E (ws.foldl step s1) (ws.foldl step s2) ∧
      obs (ws.foldl step s1) a = obs (ws.foldl step s2) a := by
  have hE : E (ws.foldl step s1) (ws.foldl step s2) :=
    bisim_foldl step obs E hbisim ws h0
  exact ⟨hE, (hbisim _ _ hE a).1⟩

private lemma unobs_proj_foldl
    {K U A O : Type*} (step : K × U → A → K × U) (obs : K × U → A → O)
    (RK : K → Prop) (E : K × U → K × U → Prop) (u0 : U)
    (hbisim : ∀ s1 s2, E s1 s2 → ∀ a, obs s1 a = obs s2 a ∧ E (step s1 a) (step s2 a))
    (htrans : ∀ x y z, E x y → E y z → E x z)
    (hunobs : ∀ k u1 u2, RK k → E (k, u1) (k, u2))
    (hclosed : ∀ k a, RK k → RK (step (k, u0) a).1) :
    ∀ (ws : List A) (k : K) (s : K × U),
      RK k → E s (k, u0) →
      E (ws.foldl step s) (ws.foldl (fun k' b => (step (k', u0) b).1) k, u0) := by
  intro ws
  induction ws with
  | nil =>
    intro k s _ hs
    exact hs
  | cons b bs ih =>
    intro k s hk hs
    simp only [List.foldl_cons]
    have h1 : E (step s b) (step (k, u0) b) := (hbisim s (k, u0) hs b).2
    have hk' : RK (step (k, u0) b).1 := hclosed k b hk
    have h2 : E (step (k, u0) b) ((step (k, u0) b).1, u0) := by
      have hp : step (k, u0) b = ((step (k, u0) b).1, (step (k, u0) b).2) :=
        Prod.ext rfl rfl
      rw [hp]
      exact hunobs (step (k, u0) b).1 (step (k, u0) b).2 u0 hk'
    exact ih (step (k, u0) b).1 (step s b) hk' (htrans _ _ _ h1 h2)

/-- **`SHL_02`: Symbolic Unobservable-Register Projection Soundness Across Arbitrary Bit-Widths.** -/
theorem SHL_02_symbolic_unobservable_register_projection_soundness_across_arbitrary_width
    {K U A O : Type*} (step : K × U → A → K × U) (obs : K × U → A → O)
    (RK : K → Prop) (E : K × U → K × U → Prop) (u0 : U)
    (hbisim : ∀ s1 s2, E s1 s2 → ∀ a, obs s1 a = obs s2 a ∧ E (step s1 a) (step s2 a))
    (htrans : ∀ x y z, E x y → E y z → E x z)
    (hunobs : ∀ k u1 u2, RK k → E (k, u1) (k, u2))
    (hclosed : ∀ k a, RK k → RK (step (k, u0) a).1)
    (k : K) (u : U) (hk : RK k) (ws : List A) (a : A) :
    obs (ws.foldl step (k, u)) a =
      obs (ws.foldl (fun k' b => (step (k', u0) b).1) k, u0) a := by
  have h0 : E (k, u) (k, u0) := hunobs k u u0 hk
  have hfin :=
    unobs_proj_foldl step obs RK E u0 hbisim htrans hunobs hclosed ws k (k, u) hk h0
  exact (hbisim _ _ hfin a).1

private lemma clone_subst_foldl
    {K C A : Type*} (step : K × C × C → A → K × C × C)
    (R : K × C × C → Prop)
    (hinv : ∀ s a, R s → R (step s a))
    (hclone : ∀ k c1 c2, R (k, c1, c2) → c1 = c2) :
    ∀ (ws : List A) (k : K) (c : C),
      R (k, c, c) →
      ws.foldl step (k, c, c) =
        (let p := ws.foldl (fun kc b => ((step (kc.1, kc.2, kc.2) b).1, (step (kc.1, kc.2, kc.2) b).2.1)) (k, c);
          (p.1, p.2, p.2)) := by
  intro ws
  induction ws with
  | nil =>
    intro k c _
    rfl
  | cons b bs ih =>
    intro k c hR0
    simp only [List.foldl_cons]
    have hR1 : R (step (k, c, c) b) := hinv (k, c, c) b hR0
    have hdecomp :
        step (k, c, c) b =
          ((step (k, c, c) b).1, (step (k, c, c) b).2.1, (step (k, c, c) b).2.2) :=
      Prod.ext rfl (Prod.ext rfl rfl)
    have hR1' :
        R ((step (k, c, c) b).1, (step (k, c, c) b).2.1, (step (k, c, c) b).2.2) := by
      rw [← hdecomp]
      exact hR1
    have hceq : (step (k, c, c) b).2.1 = (step (k, c, c) b).2.2 :=
      hclone _ _ _ hR1'
    have hstep_eq :
        step (k, c, c) b =
          ((step (k, c, c) b).1, (step (k, c, c) b).2.1, (step (k, c, c) b).2.1) := by
      rw [hdecomp, ← hceq]
    have hR_next :
        R ((step (k, c, c) b).1, (step (k, c, c) b).2.1, (step (k, c, c) b).2.1) := by
      rw [← hstep_eq]
      exact hR1
    rw [hstep_eq]
    exact ih (step (k, c, c) b).1 (step (k, c, c) b).2.1 hR_next

/-- **`SHL_03`: Symbolic Reachable Clone Substitution Preserves Exact All-Time Mealy Trace.** -/
theorem SHL_03_symbolic_clone_substitution_preserves_all_time_mealy_trace
    {K C A O : Type*} (step : K × C × C → A → K × C × C) (obs : K × C × C → A → O)
    (R : K × C × C → Prop)
    (hinv : ∀ s a, R s → R (step s a))
    (hclone : ∀ k c1 c2, R (k, c1, c2) → c1 = c2)
    (k : K) (c : C) (hR0 : R (k, c, c)) (ws : List A) (a : A) :
    ws.foldl step (k, c, c) =
      (let p := ws.foldl (fun kc b => ((step (kc.1, kc.2, kc.2) b).1, (step (kc.1, kc.2, kc.2) b).2.1)) (k, c);
        (p.1, p.2, p.2)) ∧
    obs (ws.foldl step (k, c, c)) a =
      (let p := ws.foldl (fun kc b => ((step (kc.1, kc.2, kc.2) b).1, (step (kc.1, kc.2, kc.2) b).2.1)) (k, c);
        obs (p.1, p.2, p.2) a) := by
  have hst := clone_subst_foldl step R hinv hclone ws k c hR0
  refine ⟨hst, ?_⟩
  rw [hst]

/-! ## §2. Positive-Cone Hybrid Mode-A/B Co-Processor `REQ / BUSY / DONE` Interlock (`SHL_04–SHL_05`) -/

/-- **`SHL_04`: Positive-Cone Co-Processor `BUSY` Interlock Holds Caller Latch & Blocks Commit.** -/
theorem SHL_04_positive_cone_coprocessor_busy_interlock_holds_caller_latch_and_blocks_commit
    {N : ℕ} (G : OneLawHypergraph N) (g gL tau z_hold : ℝ) (m_hold m_tr m_shunt : ℕ)
    (q_call tr_commit done_pin res_pin busy_pin : Fin N) (u z : Fin N → ℝ)
    (hg : 0 < g) (hgL : 0 < gL) (htau : 0 ≤ tau) (hhold_pos : 0 < z_hold)
    (hG_call : G.incoming q_call = [⟨TermSign.pos, m_hold, [q_call, q_call]⟩])
    (hG_tr : G.incoming tr_commit =
      [⟨TermSign.pos, m_tr, [done_pin, res_pin]⟩, ⟨TermSign.zero, m_shunt, [busy_pin]⟩])
    (hu_call : u q_call = 0) (hu_tr : u tr_commit = 0)
    (hz_call : z_hold ≤ z q_call) (hdone_zero : z done_pin = 0)
    (hhold : z_hold + tau ≤
      (g * ((m_hold : ℝ) * z_hold ^ 2)) / (gL + g * ((m_hold : ℝ) * z_hold ^ 2))) :
    z_hold ≤ ol1Step g gL tau G u z q_call ∧ ol1Step g gL tau G u z tr_commit = 0 := by
  constructor
  · have hz_nn : 0 ≤ z q_call := le_trans hhold_pos.le hz_call
    have hsq_nn : 0 ≤ z q_call * z q_call := mul_nonneg hz_nn hz_nn
    have hsq_le : z_hold ^ 2 ≤ z q_call * z q_call := by
      rw [sq]
      exact mul_le_mul hz_call hz_call hhold_pos.le hz_nn
    have hsum : G.signedSum z q_call = (m_hold : ℝ) * (z q_call * z q_call) := by
      unfold OneLawHypergraph.signedSum OneLawTerm.evalProd
      rw [hG_call]
      simp [TermSign.toReal]
    have hden : G.denomSum z q_call = (m_hold : ℝ) * (z q_call * z q_call) := by
      unfold OneLawHypergraph.denomSum OneLawTerm.evalProd
      rw [hG_call]
      simp [abs_of_nonneg hsq_nn]
    have htarget :
        ol1Target g gL G u z q_call =
          (g * ((m_hold : ℝ) * (z q_call * z q_call))) /
            (gL + g * ((m_hold : ℝ) * (z q_call * z q_call))) := by
      unfold ol1Target
      rw [hu_call, hsum, hden]
      simp
    have hA_nn : 0 ≤ g * ((m_hold : ℝ) * z_hold ^ 2) :=
      mul_nonneg hg.le (mul_nonneg (Nat.cast_nonneg _) (sq_nonneg _))
    have hAB : g * ((m_hold : ℝ) * z_hold ^ 2) ≤ g * ((m_hold : ℝ) * (z q_call * z q_call)) :=
      mul_le_mul_of_nonneg_left
        (mul_le_mul_of_nonneg_left hsq_le (Nat.cast_nonneg _)) hg.le
    exact shrinkTau_ge_of_ge_add hhold_pos
      (by rw [htarget]; exact hhold.trans (self_div_monotone hgL hA_nn hAB))
  · have hsum_tr : G.signedSum z tr_commit = 0 := by
      unfold OneLawHypergraph.signedSum OneLawTerm.evalProd
      rw [hG_tr]
      simp [TermSign.toReal, hdone_zero]
    have htarget_tr : ol1Target g gL G u z tr_commit = 0 := by
      unfold ol1Target
      rw [hu_tr, hsum_tr]
      simp
    unfold ol1Step
    rw [htarget_tr]
    exact shrinkTau_eq_zero_of_nonneg_le htau le_rfl htau

/-- **`SHL_05`: Positive-Cone Co-Processor `DONE` Handover Commits Result vs. Stuck-`BUSY` Quench.** -/
theorem SHL_05_positive_cone_coprocessor_done_handover_commits_result_vs_stuck_busy_quench
    {N : ℕ} (G : OneLawHypergraph N) (g gL tau d_lo r_lo out_lo b_hi : ℝ)
    (m_tr m_shunt : ℕ) (tr_commit done_pin res_pin busy_pin : Fin N)
    (u z_done z_stuck : Fin N → ℝ)
    (hg : 0 < g) (hgL : 0 < gL) (htau : 0 ≤ tau) (hout : 0 < out_lo)
    (hG_tr : G.incoming tr_commit =
      [⟨TermSign.pos, m_tr, [done_pin, res_pin]⟩, ⟨TermSign.zero, m_shunt, [busy_pin]⟩])
    (hu_tr : u tr_commit = 0) (hbusy_clr : z_done busy_pin = 0)
    (hd0 : 0 ≤ d_lo) (hd_hi : d_lo ≤ z_done done_pin)
    (hr0 : 0 ≤ r_lo) (hr_hi : r_lo ≤ z_done res_pin)
    (hdrive : out_lo + tau ≤
      (g * ((m_tr : ℝ) * (d_lo * r_lo))) / (gL + g * ((m_tr : ℝ) * (d_lo * r_lo))))
    (hs_d_nn : 0 ≤ z_stuck done_pin) (hs_r_nn : 0 ≤ z_stuck res_pin)
    (hb0 : 0 ≤ b_hi) (hb_stuck : b_hi ≤ z_stuck busy_pin)
    (hquench :
      (g * ((m_tr : ℝ) * (z_stuck done_pin * z_stuck res_pin))) /
        (gL + g * ((m_tr : ℝ) * (z_stuck done_pin * z_stuck res_pin) + (m_shunt : ℝ) * b_hi)) ≤ tau) :
    out_lo ≤ ol1Step g gL tau G u z_done tr_commit ∧ ol1Step g gL tau G u z_stuck tr_commit = 0 := by
  constructor
  · have hzd_nn : 0 ≤ z_done done_pin := le_trans hd0 hd_hi
    have hzr_nn : 0 ≤ z_done res_pin := le_trans hr0 hr_hi
    have hp_nn : 0 ≤ z_done done_pin * z_done res_pin := mul_nonneg hzd_nn hzr_nn
    have hprod_le : d_lo * r_lo ≤ z_done done_pin * z_done res_pin :=
      mul_le_mul hd_hi hr_hi hr0 hzd_nn
    have hsum : G.signedSum z_done tr_commit = (m_tr : ℝ) * (z_done done_pin * z_done res_pin) := by
      unfold OneLawHypergraph.signedSum OneLawTerm.evalProd
      rw [hG_tr]
      simp [TermSign.toReal]
    have hden : G.denomSum z_done tr_commit = (m_tr : ℝ) * (z_done done_pin * z_done res_pin) := by
      unfold OneLawHypergraph.denomSum OneLawTerm.evalProd
      rw [hG_tr]
      simp [hbusy_clr, abs_of_nonneg hp_nn]
    have htarget :
        ol1Target g gL G u z_done tr_commit =
          (g * ((m_tr : ℝ) * (z_done done_pin * z_done res_pin))) /
            (gL + g * ((m_tr : ℝ) * (z_done done_pin * z_done res_pin))) := by
      unfold ol1Target
      rw [hu_tr, hsum, hden]
      simp
    have hA_nn : 0 ≤ g * ((m_tr : ℝ) * (d_lo * r_lo)) :=
      mul_nonneg hg.le (mul_nonneg (Nat.cast_nonneg _) (mul_nonneg hd0 hr0))
    have hAB :
        g * ((m_tr : ℝ) * (d_lo * r_lo)) ≤
          g * ((m_tr : ℝ) * (z_done done_pin * z_done res_pin)) :=
      mul_le_mul_of_nonneg_left
        (mul_le_mul_of_nonneg_left hprod_le (Nat.cast_nonneg _)) hg.le
    exact shrinkTau_ge_of_ge_add hout
      (by rw [htarget]; exact hdrive.trans (self_div_monotone hgL hA_nn hAB))
  · have hsp_nn : 0 ≤ z_stuck done_pin * z_stuck res_pin := mul_nonneg hs_d_nn hs_r_nn
    have hzb_nn : 0 ≤ z_stuck busy_pin := le_trans hb0 hb_stuck
    have hsum_s :
        G.signedSum z_stuck tr_commit =
          (m_tr : ℝ) * (z_stuck done_pin * z_stuck res_pin) := by
      unfold OneLawHypergraph.signedSum OneLawTerm.evalProd
      rw [hG_tr]
      simp [TermSign.toReal]
    have hden_s :
        G.denomSum z_stuck tr_commit =
          (m_tr : ℝ) * (z_stuck done_pin * z_stuck res_pin) +
            (m_shunt : ℝ) * z_stuck busy_pin := by
      unfold OneLawHypergraph.denomSum OneLawTerm.evalProd
      rw [hG_tr]
      simp [abs_of_nonneg hsp_nn, abs_of_nonneg hzb_nn]
    have htarget_s :
        ol1Target g gL G u z_stuck tr_commit =
          (g * ((m_tr : ℝ) * (z_stuck done_pin * z_stuck res_pin))) /
            (gL + g * ((m_tr : ℝ) * (z_stuck done_pin * z_stuck res_pin) +
              (m_shunt : ℝ) * z_stuck busy_pin)) := by
      unfold ol1Target
      rw [hu_tr, hsum_s, hden_s]
      simp
    have hP_nn : 0 ≤ (m_tr : ℝ) * (z_stuck done_pin * z_stuck res_pin) :=
      mul_nonneg (Nat.cast_nonneg _) hsp_nn
    have hnum_nn : 0 ≤ g * ((m_tr : ℝ) * (z_stuck done_pin * z_stuck res_pin)) :=
      mul_nonneg hg.le hP_nn
    have hB_lo_nn : 0 ≤ (m_shunt : ℝ) * b_hi :=
      mul_nonneg (Nat.cast_nonneg _) hb0
    have hB_le : (m_shunt : ℝ) * b_hi ≤ (m_shunt : ℝ) * z_stuck busy_pin :=
      mul_le_mul_of_nonneg_left hb_stuck (Nat.cast_nonneg _)
    have hden_lo_pos :
        0 < gL + g * ((m_tr : ℝ) * (z_stuck done_pin * z_stuck res_pin) + (m_shunt : ℝ) * b_hi) := by
      have : 0 ≤ g * ((m_tr : ℝ) * (z_stuck done_pin * z_stuck res_pin) + (m_shunt : ℝ) * b_hi) :=
        mul_nonneg hg.le (add_nonneg hP_nn hB_lo_nn)
      linarith
    have hden_le :
        gL + g * ((m_tr : ℝ) * (z_stuck done_pin * z_stuck res_pin) + (m_shunt : ℝ) * b_hi) ≤
          gL + g * ((m_tr : ℝ) * (z_stuck done_pin * z_stuck res_pin) +
            (m_shunt : ℝ) * z_stuck busy_pin) := by
      have h1 :
          (m_tr : ℝ) * (z_stuck done_pin * z_stuck res_pin) + (m_shunt : ℝ) * b_hi ≤
            (m_tr : ℝ) * (z_stuck done_pin * z_stuck res_pin) + (m_shunt : ℝ) * z_stuck busy_pin := by
        linarith
      have h2 := mul_le_mul_of_nonneg_left h1 hg.le
      linarith
    have hden_hi_pos :
        0 < gL + g * ((m_tr : ℝ) * (z_stuck done_pin * z_stuck res_pin) +
          (m_shunt : ℝ) * z_stuck busy_pin) :=
      lt_of_lt_of_le hden_lo_pos hden_le
    have hy0 : 0 ≤ ol1Target g gL G u z_stuck tr_commit := by
      rw [htarget_s]
      exact div_nonneg hnum_nn hden_hi_pos.le
    have hy_le_tau : ol1Target g gL G u z_stuck tr_commit ≤ tau := by
      rw [htarget_s]
      have hdiv_le :
          (g * ((m_tr : ℝ) * (z_stuck done_pin * z_stuck res_pin))) /
              (gL + g * ((m_tr : ℝ) * (z_stuck done_pin * z_stuck res_pin) +
                (m_shunt : ℝ) * z_stuck busy_pin)) ≤
            (g * ((m_tr : ℝ) * (z_stuck done_pin * z_stuck res_pin))) /
              (gL + g * ((m_tr : ℝ) * (z_stuck done_pin * z_stuck res_pin) +
                (m_shunt : ℝ) * b_hi)) :=
        div_le_div_of_nonneg_left hnum_nn hden_lo_pos hden_le
      exact hdiv_le.trans hquench
    unfold ol1Step
    exact shrinkTau_eq_zero_of_nonneg_le htau hy0 hy_le_tau

/-! ## §3. Generic ISA Scratch-Register Overwrite Bisimulation (`SHL_06`) -/

private lemma isa_scratch_foldl
    {W R J O : Type*} (stepFrame : W × R → J → W × R) (obsFrame : W × R → J → O) (r0 : R)
    (hoverwrite : ∀ w r1 r2 j,
      (stepFrame (w, r1) j).1 = (stepFrame (w, r2) j).1 ∧
        obsFrame (w, r1) j = obsFrame (w, r2) j) :
    ∀ (js : List J) (w : W) (r : R),
      (js.foldl stepFrame (w, r)).1 =
        js.foldl (fun w' a => (stepFrame (w', r0) a).1) w := by
  intro js
  induction js with
  | nil =>
    intro w r
    rfl
  | cons b bs ih =>
    intro w r
    simp only [List.foldl_cons]
    have hpair : stepFrame (w, r) b = ((stepFrame (w, r) b).1, (stepFrame (w, r) b).2) :=
      Prod.ext rfl rfl
    rw [hpair, ih (stepFrame (w, r) b).1 (stepFrame (w, r) b).2]
    rw [(hoverwrite w r r0 b).1]

/-- **`SHL_06`: Generic ISA CPU Scratch-Register Overwrite Induces Exact State-Memory Mealy Bisimulation.** -/
theorem SHL_06_isa_scratch_register_overwrite_induces_exact_mealy_bisimulation
    {W R J O : Type*} (stepFrame : W × R → J → W × R) (obsFrame : W × R → J → O) (r0 : R)
    (hoverwrite : ∀ w r1 r2 j,
      (stepFrame (w, r1) j).1 = (stepFrame (w, r2) j).1 ∧
        obsFrame (w, r1) j = obsFrame (w, r2) j)
    (w : W) (r_init : R) (js : List J) (j : J) :
    (js.foldl stepFrame (w, r_init)).1 = js.foldl (fun w' a => (stepFrame (w', r0) a).1) w ∧
      obsFrame (js.foldl stepFrame (w, r_init)) j =
        obsFrame (js.foldl (fun w' a => (stepFrame (w', r0) a).1) w, r0) j := by
  have hw := isa_scratch_foldl stepFrame obsFrame r0 hoverwrite js w r_init
  refine ⟨hw, ?_⟩
  have hfin_pair :
      js.foldl stepFrame (w, r_init) =
        ((js.foldl stepFrame (w, r_init)).1, (js.foldl stepFrame (w, r_init)).2) :=
    Prod.ext rfl rfl
  rw [hfin_pair, hw]
  exact (hoverwrite _ (js.foldl stepFrame (w, r_init)).2 r0 j).2

end TheiaSilicon.SymbolicAndHybridLifterLaws
