import LibgravSpec.Rpow

/-!
# Identities of the mass block

* `𝓜 = M η^{3/5}` and `η = q/(1+q)²`;
* a closed form for `masses_from_chirp_mass_q`;
* `1 - 4η = ((m1 - m2)/M)²`.
-/

namespace Libgrav

open Real

/-- The defining identity `𝓜 = M η^{3/5}`. -/
theorem chirpMass_eq_totalMass_mul (m1 m2 : ℝ) (h1 : 0 < m1) (h2 : 0 < m2) :
    chirpMass m1 m2 = totalMass m1 m2 * symmetricMassRatio m1 m2 ^ (3 / 5 : ℝ) := by
  have hM : 0 < m1 + m2 := by linarith
  have hP : 0 < m1 * m2 := mul_pos h1 h2
  unfold chirpMass totalMass symmetricMassRatio
  rw [Real.div_rpow hP.le (by positivity), Real.mul_rpow hM.le hM.le,
    rpow_three_fifths hM.le]
  set a := (m1 + m2) ^ (1 / 5 : ℝ) with ha
  have ha0 : 0 < a := Real.rpow_pos_of_pos hM _
  have h5 : m1 + m2 = a ^ 5 := (rpow_one_fifth_pow_five hM.le).symm
  rw [h5]
  field_simp

/-- `η = q / (1 + q)²`. -/
theorem symmetricMassRatio_eq_massRatio (m1 m2 : ℝ) (h1 : 0 < m1) (h2 : 0 < m2) :
    symmetricMassRatio m1 m2 = massRatio m1 m2 / (1 + massRatio m1 m2) ^ 2 := by
  unfold symmetricMassRatio massRatio
  have : 0 < m1 + m2 := by linarith
  field_simp

/-- Closed form of `masses_from_chirp_mass_q`:
`m1 = 𝓜 (1+q)^{1/5} / q^{3/5}`, `m2 = q m1`. -/
theorem massesFromChirpMassQ_eq (mc q : ℝ) (hq : 0 < q) :
    massesFromChirpMassQ mc q =
      (mc * (1 + q) ^ (1 / 5 : ℝ) / q ^ (3 / 5 : ℝ),
       mc * (1 + q) ^ (1 / 5 : ℝ) / q ^ (3 / 5 : ℝ) * q) := by
  have h1q : 0 < 1 + q := by linarith
  unfold massesFromChirpMassQ
  simp only
  rw [Real.div_rpow hq.le (by positivity), sq_rpow_three_fifths h1q.le]
  set b := (1 + q) ^ (1 / 5 : ℝ)
  have hb : 0 < b := Real.rpow_pos_of_pos h1q _
  have hb5 : 1 + q = b ^ 5 := (rpow_one_fifth_pow_five h1q.le).symm
  have hc : 0 < q ^ (3 / 5 : ℝ) := Real.rpow_pos_of_pos hq _
  rw [hb5]
  ext <;> simp only <;> field_simp

/-- `1 - 4η = ((m1 - m2)/M)²`, the discriminant used by the η-inverse. -/
theorem one_sub_four_symmetricMassRatio {m1 m2 : ℝ} (h1 : 0 < m1) (h2 : 0 < m2) :
    1 - 4 * symmetricMassRatio m1 m2 = ((m1 - m2) / (m1 + m2)) ^ 2 := by
  unfold symmetricMassRatio
  have : 0 < m1 + m2 := by linarith
  field_simp
  ring

end Libgrav
