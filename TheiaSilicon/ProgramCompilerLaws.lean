import Mathlib
import Arche.Core

/-!
# THEIA Program-to-One-Law Compiler & Exact Quotient Laws (`TheiaSilicon.ProgramCompilerLaws`)

Machine-checked, `0 sorry`, `0` warning formalization (`[propext, Classical.choice, Quot.sound]`)
of the six algebraic and bisimulation-soundness invariants backing THEIA's Program-to-One-Law
Compiler (`theia_silicon.compiler`, `PC_01–PC_06`):

1. **`PC_01` (`PC_01_dual_rail_shannon_mux_selects_active_rail_with_zero_bleed`):**
   Exact dual-rail positive-cone Shannon MUX lowering selects the active rail above `out_lo`
   with identically `0` bleed on the inactive rail.
2. **`PC_02` (`PC_02_quadratic_fanout_repeater_preserves_latch_and_propagates_without_read_disturb`):**
   An `R3_05` quadratic fan-out repeater preserves the source latch's holding basin, propagates
   high above `z_rep` when the source is latched, and outputs identically `0` when the source is off.
3. **`PC_03` (`PC_03_ol3_sensory_power_gated_motor_relay_zero_dark_and_powered_readout`):**
   An `OL3` sensory-power-gated motor readout relay `(pos, m_mot, [sig, u_pwr])` outputs
   identically `0` under dark input (`z_dark u_pwr = 0`) and cleanly exceeds `out_lo` when powered.
4. **`PC_04` (`PC_04_backward_active_cone_elimination_preserves_all_time_trajectory`):**
   Backward active-cone pruning preserves exact all-time `ol1Iter` trajectories on every node
   inside any backward-closed `Active` set.
5. **`PC_05` (`PC_05_forward_bisimulation_quotient_preserves_observable_trace`):**
   Any forward bisimulation quotient `(stepQ, obsQ, q)` preserves observable traces identically
   across all finite input words `ws : List A`.
6. **`PC_06` (`PC_06_cegar_leaking_witness_forbids_sound_quotient_merge`):**
   A CEGAR `leaking_witness` (`s1, s2, ws` with diverging observable traces) makes any quotient
   map merging `q s1 = q s2` provably unsound (`False`).

All theorems rest solely on `[propext, Classical.choice, Quot.sound]`.
-/

set_option autoImplicit false

namespace TheiaSilicon.ProgramCompilerLaws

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

/-! ## §1. Dual-Rail Positive-Cone Lowering & Stage-4 Legalization (`PC_01–PC_03`) -/

/-- **`PC_01`: Exact Dual-Rail Positive-Cone Shannon MUX Selection with Zero Bleed.** -/
theorem PC_01_dual_rail_shannon_mux_selects_active_rail_with_zero_bleed
    {N : ℕ} (G : OneLawHypergraph N) (g gL tau s_lo v_lo out_lo : ℝ) (m_mux : ℕ)
    (sel_lo sel_hi lo0 lo1 hi0 hi1 out0 out1 : Fin N) (u z : Fin N → ℝ)
    (hg : 0 < g) (hgL : 0 < gL) (htau : 0 ≤ tau) (hout : 0 < out_lo)
    (hG0 : G.incoming out0 =
      [⟨TermSign.pos, m_mux, [sel_lo, lo0]⟩, ⟨TermSign.pos, m_mux, [sel_hi, hi0]⟩])
    (hG1 : G.incoming out1 =
      [⟨TermSign.pos, m_mux, [sel_lo, lo1]⟩, ⟨TermSign.pos, m_mux, [sel_hi, hi1]⟩])
    (hu0 : u out0 = 0) (hu1 : u out1 = 0)
    (hs0 : z sel_lo = 0) (hhi0 : z hi0 = 0)
    (hs_nn : 0 ≤ s_lo) (hs_hi : s_lo ≤ z sel_hi)
    (hv_nn : 0 ≤ v_lo) (hv_hi : v_lo ≤ z hi1)
    (hdrive : out_lo + tau ≤
      (g * ((m_mux : ℝ) * (s_lo * v_lo))) / (gL + g * ((m_mux : ℝ) * (s_lo * v_lo)))) :
    out_lo ≤ ol1Step g gL tau G u z out1 ∧ ol1Step g gL tau G u z out0 = 0 := by
  constructor
  · have hz_s_nn : 0 ≤ z sel_hi := le_trans hs_nn hs_hi
    have hz_v_nn : 0 ≤ z hi1 := le_trans hv_nn hv_hi
    have hp_nn : 0 ≤ z sel_hi * z hi1 := mul_nonneg hz_s_nn hz_v_nn
    have hprod_le : s_lo * v_lo ≤ z sel_hi * z hi1 :=
      mul_le_mul hs_hi hv_hi hv_nn hz_s_nn
    have hsum1 : G.signedSum z out1 = (m_mux : ℝ) * (z sel_hi * z hi1) := by
      unfold OneLawHypergraph.signedSum OneLawTerm.evalProd
      rw [hG1]
      simp [TermSign.toReal, hs0]
    have hden1 : G.denomSum z out1 = (m_mux : ℝ) * (z sel_hi * z hi1) := by
      unfold OneLawHypergraph.denomSum OneLawTerm.evalProd
      rw [hG1]
      simp [hs0, abs_of_nonneg hp_nn]
    have htarget1 :
        ol1Target g gL G u z out1 =
          (g * ((m_mux : ℝ) * (z sel_hi * z hi1))) /
            (gL + g * ((m_mux : ℝ) * (z sel_hi * z hi1))) := by
      unfold ol1Target
      rw [hu1, hsum1, hden1]
      simp
    have hA_nn : 0 ≤ g * ((m_mux : ℝ) * (s_lo * v_lo)) :=
      mul_nonneg hg.le (mul_nonneg (Nat.cast_nonneg _) (mul_nonneg hs_nn hv_nn))
    have hAB : g * ((m_mux : ℝ) * (s_lo * v_lo)) ≤ g * ((m_mux : ℝ) * (z sel_hi * z hi1)) :=
      mul_le_mul_of_nonneg_left
        (mul_le_mul_of_nonneg_left hprod_le (Nat.cast_nonneg _)) hg.le
    have hy : out_lo + tau ≤ ol1Target g gL G u z out1 := by
      rw [htarget1]
      exact hdrive.trans (self_div_monotone hgL hA_nn hAB)
    exact shrinkTau_ge_of_ge_add hout hy
  · have hsum0 : G.signedSum z out0 = 0 := by
      unfold OneLawHypergraph.signedSum OneLawTerm.evalProd
      rw [hG0]
      simp [TermSign.toReal, hs0, hhi0]
    have hden0 : G.denomSum z out0 = 0 := by
      unfold OneLawHypergraph.denomSum OneLawTerm.evalProd
      rw [hG0]
      simp [hs0, hhi0]
    unfold ol1Step ol1Target
    rw [hu0, hsum0, hden0]
    simp [shrinkTau_zero htau]

/-- **`PC_02`: `R3_05` Quadratic Fan-Out Repeater Preserves Latch & Propagates Without Read Disturb.** -/
theorem PC_02_quadratic_fanout_repeater_preserves_latch_and_propagates_without_read_disturb
    {N : ℕ} (G : OneLawHypergraph N) (g gL tau z_hold z_rep : ℝ) (m_hold m_rep : ℕ)
    (src rep : Fin N) (u z z_off : Fin N → ℝ)
    (hg : 0 < g) (hgL : 0 < gL) (htau : 0 ≤ tau)
    (hhold_pos : 0 < z_hold) (hrep_pos : 0 < z_rep)
    (hG_src : G.incoming src = [⟨TermSign.pos, m_hold, [src, src]⟩])
    (hG_rep : G.incoming rep = [⟨TermSign.pos, m_rep, [src, src]⟩])
    (hu_src : u src = 0) (hu_rep : u rep = 0)
    (hz_src : z_hold ≤ z src) (hz_off : z_off src = 0)
    (hhold : z_hold + tau ≤
      (g * ((m_hold : ℝ) * z_hold ^ 2)) / (gL + g * ((m_hold : ℝ) * z_hold ^ 2)))
    (hrep : z_rep + tau ≤
      (g * ((m_rep : ℝ) * z_hold ^ 2)) / (gL + g * ((m_rep : ℝ) * z_hold ^ 2))) :
    z_hold ≤ ol1Step g gL tau G u z src ∧
      z_rep ≤ ol1Step g gL tau G u z rep ∧
      ol1Step g gL tau G u z_off rep = 0 := by
  have hz_nn : 0 ≤ z src := le_trans hhold_pos.le hz_src
  have hsq_nn : 0 ≤ z src * z src := mul_nonneg hz_nn hz_nn
  have hsq_le : z_hold ^ 2 ≤ z src * z src := by
    rw [sq]
    exact mul_le_mul hz_src hz_src hhold_pos.le hz_nn
  refine ⟨?_, ?_, ?_⟩
  · have hsum : G.signedSum z src = (m_hold : ℝ) * (z src * z src) := by
      unfold OneLawHypergraph.signedSum OneLawTerm.evalProd
      rw [hG_src]
      simp [TermSign.toReal]
    have hden : G.denomSum z src = (m_hold : ℝ) * (z src * z src) := by
      unfold OneLawHypergraph.denomSum OneLawTerm.evalProd
      rw [hG_src]
      simp [abs_of_nonneg hsq_nn]
    have htarget :
        ol1Target g gL G u z src =
          (g * ((m_hold : ℝ) * (z src * z src))) /
            (gL + g * ((m_hold : ℝ) * (z src * z src))) := by
      unfold ol1Target
      rw [hu_src, hsum, hden]
      simp
    have hA_nn : 0 ≤ g * ((m_hold : ℝ) * z_hold ^ 2) :=
      mul_nonneg hg.le (mul_nonneg (Nat.cast_nonneg _) (sq_nonneg _))
    have hAB : g * ((m_hold : ℝ) * z_hold ^ 2) ≤ g * ((m_hold : ℝ) * (z src * z src)) :=
      mul_le_mul_of_nonneg_left
        (mul_le_mul_of_nonneg_left hsq_le (Nat.cast_nonneg _)) hg.le
    exact shrinkTau_ge_of_ge_add hhold_pos
      (by rw [htarget]; exact hhold.trans (self_div_monotone hgL hA_nn hAB))
  · have hsum : G.signedSum z rep = (m_rep : ℝ) * (z src * z src) := by
      unfold OneLawHypergraph.signedSum OneLawTerm.evalProd
      rw [hG_rep]
      simp [TermSign.toReal]
    have hden : G.denomSum z rep = (m_rep : ℝ) * (z src * z src) := by
      unfold OneLawHypergraph.denomSum OneLawTerm.evalProd
      rw [hG_rep]
      simp [abs_of_nonneg hsq_nn]
    have htarget :
        ol1Target g gL G u z rep =
          (g * ((m_rep : ℝ) * (z src * z src))) /
            (gL + g * ((m_rep : ℝ) * (z src * z src))) := by
      unfold ol1Target
      rw [hu_rep, hsum, hden]
      simp
    have hA_nn : 0 ≤ g * ((m_rep : ℝ) * z_hold ^ 2) :=
      mul_nonneg hg.le (mul_nonneg (Nat.cast_nonneg _) (sq_nonneg _))
    have hAB : g * ((m_rep : ℝ) * z_hold ^ 2) ≤ g * ((m_rep : ℝ) * (z src * z src)) :=
      mul_le_mul_of_nonneg_left
        (mul_le_mul_of_nonneg_left hsq_le (Nat.cast_nonneg _)) hg.le
    exact shrinkTau_ge_of_ge_add hrep_pos
      (by rw [htarget]; exact hrep.trans (self_div_monotone hgL hA_nn hAB))
  · have hsum : G.signedSum z_off rep = 0 := by
      unfold OneLawHypergraph.signedSum OneLawTerm.evalProd
      rw [hG_rep]
      simp [TermSign.toReal, hz_off]
    have hden : G.denomSum z_off rep = 0 := by
      unfold OneLawHypergraph.denomSum OneLawTerm.evalProd
      rw [hG_rep]
      simp [hz_off]
    unfold ol1Step ol1Target
    rw [hu_rep, hsum, hden]
    simp [shrinkTau_zero htau]

/-- **`PC_03`: `OL3` Sensory-Power-Gated Motor Relay Guarantees Zero Dark Output & Powered Readout.** -/
theorem PC_03_ol3_sensory_power_gated_motor_relay_zero_dark_and_powered_readout
    {N : ℕ} (G : OneLawHypergraph N) (g gL tau s_lo p_lo out_lo : ℝ) (m_mot : ℕ)
    (sig u_pwr mot : Fin N) (u z_dark z_pwr : Fin N → ℝ)
    (hg : 0 < g) (hgL : 0 < gL) (htau : 0 ≤ tau) (hout : 0 < out_lo)
    (hG : G.incoming mot = [⟨TermSign.pos, m_mot, [sig, u_pwr]⟩])
    (hu : u mot = 0) (hdark : z_dark u_pwr = 0)
    (hs0 : 0 ≤ s_lo) (hs_pwr : s_lo ≤ z_pwr sig)
    (hp0 : 0 ≤ p_lo) (hp_pwr : p_lo ≤ z_pwr u_pwr)
    (hdrive : out_lo + tau ≤
      (g * ((m_mot : ℝ) * (s_lo * p_lo))) / (gL + g * ((m_mot : ℝ) * (s_lo * p_lo)))) :
    ol1Step g gL tau G u z_dark mot = 0 ∧ out_lo ≤ ol1Step g gL tau G u z_pwr mot := by
  constructor
  · have hsum : G.signedSum z_dark mot = 0 := by
      unfold OneLawHypergraph.signedSum OneLawTerm.evalProd
      rw [hG]
      simp [TermSign.toReal, hdark]
    have hden : G.denomSum z_dark mot = 0 := by
      unfold OneLawHypergraph.denomSum OneLawTerm.evalProd
      rw [hG]
      simp [hdark]
    unfold ol1Step ol1Target
    rw [hu, hsum, hden]
    simp [shrinkTau_zero htau]
  · have hz_s_nn : 0 ≤ z_pwr sig := le_trans hs0 hs_pwr
    have hz_p_nn : 0 ≤ z_pwr u_pwr := le_trans hp0 hp_pwr
    have hp_nn : 0 ≤ z_pwr sig * z_pwr u_pwr := mul_nonneg hz_s_nn hz_p_nn
    have hprod_le : s_lo * p_lo ≤ z_pwr sig * z_pwr u_pwr :=
      mul_le_mul hs_pwr hp_pwr hp0 hz_s_nn
    have hsum : G.signedSum z_pwr mot = (m_mot : ℝ) * (z_pwr sig * z_pwr u_pwr) := by
      unfold OneLawHypergraph.signedSum OneLawTerm.evalProd
      rw [hG]
      simp [TermSign.toReal]
    have hden : G.denomSum z_pwr mot = (m_mot : ℝ) * (z_pwr sig * z_pwr u_pwr) := by
      unfold OneLawHypergraph.denomSum OneLawTerm.evalProd
      rw [hG]
      simp [abs_of_nonneg hp_nn]
    have htarget :
        ol1Target g gL G u z_pwr mot =
          (g * ((m_mot : ℝ) * (z_pwr sig * z_pwr u_pwr))) /
            (gL + g * ((m_mot : ℝ) * (z_pwr sig * z_pwr u_pwr))) := by
      unfold ol1Target
      rw [hu, hsum, hden]
      simp
    have hA_nn : 0 ≤ g * ((m_mot : ℝ) * (s_lo * p_lo)) :=
      mul_nonneg hg.le (mul_nonneg (Nat.cast_nonneg _) (mul_nonneg hs0 hp0))
    have hAB : g * ((m_mot : ℝ) * (s_lo * p_lo)) ≤ g * ((m_mot : ℝ) * (z_pwr sig * z_pwr u_pwr)) :=
      mul_le_mul_of_nonneg_left
        (mul_le_mul_of_nonneg_left hprod_le (Nat.cast_nonneg _)) hg.le
    exact shrinkTau_ge_of_ge_add hout
      (by rw [htarget]; exact hdrive.trans (self_div_monotone hgL hA_nn hAB))

/-! ## §2. Exact Active-Cone Pruning, Bisimulation Quotients & CEGAR Witnesses (`PC_04–PC_06`) -/

/-- **`PC_04`: Backward Active-Cone Elimination Preserves Exact All-Time `ol1Iter` Trajectory.** -/
theorem PC_04_backward_active_cone_elimination_preserves_all_time_trajectory
    {N : ℕ} (G1 G2 : OneLawHypergraph N) (Active : Fin N → Prop)
    (g gL tau : ℝ) (u1 u2 : ℕ → Fin N → ℝ) (z01 z02 : Fin N → ℝ)
    (hG_eq : ∀ v : Fin N, Active v → G1.incoming v = G2.incoming v)
    (hclosed : ∀ v : Fin N, Active v → ∀ e ∈ G1.incoming v, ∀ f ∈ e.factors, Active f)
    (hu_eq : ∀ (t : ℕ) (v : Fin N), Active v → u1 t v = u2 t v)
    (hz_eq : ∀ v : Fin N, Active v → z01 v = z02 v) :
    ∀ (t : ℕ) (v : Fin N), Active v →
      ol1Iter g gL tau G1 u1 z01 t v = ol1Iter g gL tau G2 u2 z02 t v := by
  intro t
  induction t with
  | zero =>
    intro v hv
    exact hz_eq v hv
  | succ t ih =>
    intro v hv
    unfold ol1Iter ol1Step ol1Target
    have hprod : ∀ e ∈ G1.incoming v,
        e.evalProd (ol1Iter g gL tau G1 u1 z01 t) =
          e.evalProd (ol1Iter g gL tau G2 u2 z02 t) := fun e he =>
      OneLawTerm.evalProd_congr e fun f hf => ih f (hclosed v hv e he f hf)
    have hsum :
        G1.signedSum (ol1Iter g gL tau G1 u1 z01 t) v =
          G2.signedSum (ol1Iter g gL tau G2 u2 z02 t) v := by
      unfold OneLawHypergraph.signedSum
      rw [← hG_eq v hv]
      congr 1
      exact List.map_congr_left fun e he => by rw [hprod e he]
    have hden :
        G1.denomSum (ol1Iter g gL tau G1 u1 z01 t) v =
          G2.denomSum (ol1Iter g gL tau G2 u2 z02 t) v := by
      unfold OneLawHypergraph.denomSum
      rw [← hG_eq v hv]
      congr 1
      exact List.map_congr_left fun e he => by rw [hprod e he]
    rw [hu_eq t v hv, hsum, hden]

private lemma foldl_commutes_of_step
    {S Q A : Type*} (stepS : S → A → S) (stepQ : Q → A → Q) (q : S → Q)
    (hstep : ∀ s a, q (stepS s a) = stepQ (q s) a) :
    ∀ (ws : List A) (s : S), q (ws.foldl stepS s) = ws.foldl stepQ (q s) := by
  intro ws
  induction ws with
  | nil => intro s; rfl
  | cons a as ih =>
    intro s
    simp only [List.foldl_cons]
    rw [ih (stepS s a), hstep s a]

/-- **`PC_05`: Forward Bisimulation Quotient Preserves Exact Observable Trace Across All Words.** -/
theorem PC_05_forward_bisimulation_quotient_preserves_observable_trace
    {S Q A O : Type*} (stepS : S → A → S) (obsS : S → O)
    (stepQ : Q → A → Q) (obsQ : Q → O) (q : S → Q)
    (hstep : ∀ s a, q (stepS s a) = stepQ (q s) a)
    (hobs : ∀ s, obsS s = obsQ (q s))
    (ws : List A) (s : S) :
    obsS (ws.foldl stepS s) = obsQ (ws.foldl stepQ (q s)) := by
  rw [hobs (ws.foldl stepS s), foldl_commutes_of_step stepS stepQ q hstep ws s]

/-- **`PC_06`: A CEGAR `leaking_witness` Forbids Any Sound Bisimulation Quotient Merge.** -/
theorem PC_06_cegar_leaking_witness_forbids_sound_quotient_merge
    {S Q A O : Type*} (stepS : S → A → S) (obsS : S → O)
    (stepQ : Q → A → Q) (obsQ : Q → O) (q : S → Q)
    (s1 s2 : S) (ws : List A)
    (hmerge : q s1 = q s2)
    (hstep : ∀ s a, q (stepS s a) = stepQ (q s) a)
    (hobs : ∀ s, obsS s = obsQ (q s))
    (hdiv : obsS (ws.foldl stepS s1) ≠ obsS (ws.foldl stepS s2)) :
    False := by
  have h1 := PC_05_forward_bisimulation_quotient_preserves_observable_trace
    stepS obsS stepQ obsQ q hstep hobs ws s1
  have h2 := PC_05_forward_bisimulation_quotient_preserves_observable_trace
    stepS obsS stepQ obsQ q hstep hobs ws s2
  rw [hmerge] at h1
  exact hdiv (h1.trans h2.symm)

end TheiaSilicon.ProgramCompilerLaws
