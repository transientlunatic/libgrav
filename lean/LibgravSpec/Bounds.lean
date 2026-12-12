import LibgravSpec.Identities

/-!
# Physical ranges of the mass parameters

`η ∈ (0, 1/4]` with `η = 1/4` exactly at equal mass, `q ∈ (0, 1]` under the
`m1 ≥ m2` convention, and `0 < 𝓜 ≤ 4^{-3/5} M < M`.
-/

namespace Libgrav

open Real

theorem symmetricMassRatio_pos {m1 m2 : ℝ} (h1 : 0 < m1) (h2 : 0 < m2) :
    0 < symmetricMassRatio m1 m2 := by
  unfold symmetricMassRatio; positivity

theorem symmetricMassRatio_le_quarter {m1 m2 : ℝ} (h1 : 0 < m1) (h2 : 0 < m2) :
    symmetricMassRatio m1 m2 ≤ 1 / 4 := by
  have := one_sub_four_symmetricMassRatio h1 h2
  nlinarith [sq_nonneg ((m1 - m2) / (m1 + m2))]

theorem symmetricMassRatio_eq_quarter_iff {m1 m2 : ℝ} (h1 : 0 < m1) (h2 : 0 < m2) :
    symmetricMassRatio m1 m2 = 1 / 4 ↔ m1 = m2 := by
  have h := one_sub_four_symmetricMassRatio h1 h2
  have hM : 0 < m1 + m2 := by linarith
  constructor
  · intro he
    rw [he] at h
    have : (m1 - m2) / (m1 + m2) = 0 := by nlinarith [sq_nonneg ((m1 - m2) / (m1 + m2))]
    rw [div_eq_zero_iff] at this
    rcases this with h' | h' <;> linarith
  · rintro rfl
    unfold symmetricMassRatio
    field_simp
    ring

theorem massRatio_pos {m1 m2 : ℝ} (h1 : 0 < m1) (h2 : 0 < m2) : 0 < massRatio m1 m2 :=
  div_pos h2 h1

theorem massRatio_le_one {m1 m2 : ℝ} (h1 : 0 < m1) (h21 : m2 ≤ m1) : massRatio m1 m2 ≤ 1 :=
  (div_le_one h1).mpr h21

theorem chirpMass_pos {m1 m2 : ℝ} (h1 : 0 < m1) (h2 : 0 < m2) : 0 < chirpMass m1 m2 := by
  unfold chirpMass
  have : 0 < m1 + m2 := by linarith
  have : 0 < m1 * m2 := mul_pos h1 h2
  positivity

/-- The chirp mass is at most `4^{-3/5} M ≈ 0.435 M`, with equality only at equal mass. -/
theorem chirpMass_le {m1 m2 : ℝ} (h1 : 0 < m1) (h2 : 0 < m2) :
    chirpMass m1 m2 ≤ (1 / 4 : ℝ) ^ (3 / 5 : ℝ) * totalMass m1 m2 := by
  rw [chirpMass_eq_totalMass_mul m1 m2 h1 h2, mul_comm]
  have hM : 0 < totalMass m1 m2 := by unfold totalMass; linarith
  gcongr
  · exact (symmetricMassRatio_pos h1 h2).le
  · exact symmetricMassRatio_le_quarter h1 h2

theorem chirpMass_lt_totalMass {m1 m2 : ℝ} (h1 : 0 < m1) (h2 : 0 < m2) :
    chirpMass m1 m2 < totalMass m1 m2 := by
  have hM : 0 < totalMass m1 m2 := by unfold totalMass; linarith
  have hq : (1 / 4 : ℝ) ^ (3 / 5 : ℝ) < 1 :=
    Real.rpow_lt_one (by norm_num) (by norm_num) (by norm_num)
  calc chirpMass m1 m2 ≤ (1 / 4 : ℝ) ^ (3 / 5 : ℝ) * totalMass m1 m2 := chirpMass_le h1 h2
    _ < 1 * totalMass m1 m2 := by gcongr
    _ = totalMass m1 m2 := one_mul _

/-- `masses_from_chirp_mass_q` returns `m1 ≥ m2 > 0` whenever `q ∈ (0, 1]`. -/
theorem massesFromChirpMassQ_ordered (mc q : ℝ) (hmc : 0 < mc) (hq : 0 < q) (hq1 : q ≤ 1) :
    0 < (massesFromChirpMassQ mc q).2 ∧
    (massesFromChirpMassQ mc q).2 ≤ (massesFromChirpMassQ mc q).1 := by
  rw [massesFromChirpMassQ_eq mc q hq]
  simp only
  have h1q : 0 < 1 + q := by linarith
  have hm1 : 0 < mc * (1 + q) ^ (1 / 5 : ℝ) / q ^ (3 / 5 : ℝ) := by positivity
  exact ⟨mul_pos hm1 hq, mul_le_of_le_one_right hm1.le hq1⟩

end Libgrav
