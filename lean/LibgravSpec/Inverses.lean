import LibgravSpec.Bounds

/-!
# Inverse mass transforms

Both round trips between `(m1, m2)` and `(𝓜, q)`, and both round trips
between `(m1, m2)` and `(𝓜, η)`.  The η-inverse only recovers the ordered
pair, so its forward round trip needs `m2 ≤ m1`.
-/

namespace Libgrav

open Real

/-- Inverse direction: `(𝓜, q) ↦ (m1, m2) ↦ (𝓜, q)` is the identity. -/
theorem chirpMass_massRatio_massesFromChirpMassQ (mc q : ℝ) (hmc : 0 < mc) (hq : 0 < q) :
    chirpMass (massesFromChirpMassQ mc q).1 (massesFromChirpMassQ mc q).2 = mc ∧
    massRatio (massesFromChirpMassQ mc q).1 (massesFromChirpMassQ mc q).2 = q := by
  rw [massesFromChirpMassQ_eq mc q hq]
  simp only
  have h1q : 0 < 1 + q := by linarith
  have hm1 : 0 < mc * (1 + q) ^ (1 / 5 : ℝ) / q ^ (3 / 5 : ℝ) := by positivity
  refine ⟨?_, ?_⟩
  · unfold chirpMass
    set m1 := mc * (1 + q) ^ (1 / 5 : ℝ) / q ^ (3 / 5 : ℝ) with hm1def
    rw [show m1 * (m1 * q) = m1 ^ 2 * q by ring, show m1 + m1 * q = m1 * (1 + q) by ring,
      Real.mul_rpow (by positivity) hq.le, Real.mul_rpow hm1.le h1q.le,
      sq_rpow_three_fifths hm1.le]
    have e1 : m1 = (m1 ^ (1 / 5 : ℝ)) ^ 5 := (rpow_one_fifth_pow_five hm1.le).symm
    set r := m1 ^ (1 / 5 : ℝ)
    have hr : 0 < r := Real.rpow_pos_of_pos hm1 _
    set b := (1 + q) ^ (1 / 5 : ℝ)
    have hb : 0 < b := Real.rpow_pos_of_pos h1q _
    set c := q ^ (3 / 5 : ℝ)
    have hc : 0 < c := Real.rpow_pos_of_pos hq _
    -- r^5 = mc * b / c
    have e2 : r ^ 5 * c = mc * b := by rw [← e1, hm1def]; field_simp
    have e3 : mc = r ^ 5 * c / b := by field_simp; linarith
    rw [e3]
    field_simp
  · unfold massRatio
    field_simp

/-- Forward direction: `(m1, m2) ↦ (𝓜, q) ↦ (m1, m2)` is the identity. -/
theorem massesFromChirpMassQ_chirpMass_massRatio (m1 m2 : ℝ) (h1 : 0 < m1) (h2 : 0 < m2) :
    massesFromChirpMassQ (chirpMass m1 m2) (massRatio m1 m2) = (m1, m2) := by
  have hq : 0 < massRatio m1 m2 := div_pos h2 h1
  rw [massesFromChirpMassQ_eq _ _ hq]
  unfold chirpMass massRatio
  have hM : 0 < m1 + m2 := by linarith
  rw [show 1 + m2 / m1 = (m1 + m2) / m1 by field_simp,
    Real.div_rpow hM.le h1.le, Real.div_rpow h2.le h1.le, Real.mul_rpow h1.le h2.le,
    rpow_three_fifths h1.le, rpow_three_fifths h2.le]
  set r1 := m1 ^ (1 / 5 : ℝ)
  set r2 := m2 ^ (1 / 5 : ℝ)
  set s := (m1 + m2) ^ (1 / 5 : ℝ)
  have hr1 : 0 < r1 := Real.rpow_pos_of_pos h1 _
  have hr2 : 0 < r2 := Real.rpow_pos_of_pos h2 _
  have hs : 0 < s := Real.rpow_pos_of_pos hM _
  have e1 : m1 = r1 ^ 5 := (rpow_one_fifth_pow_five h1.le).symm
  have e2 : m2 = r2 ^ 5 := (rpow_one_fifth_pow_five h2.le).symm
  ext
  · simp only
    rw [e1]
    field_simp
  · simp only
    rw [e1, e2]
    field_simp

/-- `(m1, m2) ↦ (𝓜, η) ↦ (m1, m2)` for `m1 ≥ m2 > 0`.  The `min(0.25)` clamp
and `max(0)` guard in the Rust code are both inactive on this domain. -/
theorem massesFromChirpMassEta_chirpMass_symmetricMassRatio (m1 m2 : ℝ)
    (h2 : 0 < m2) (h21 : m2 ≤ m1) :
    massesFromChirpMassEta (chirpMass m1 m2) (symmetricMassRatio m1 m2) = (m1, m2) := by
  have h1 : 0 < m1 := lt_of_lt_of_le h2 h21
  have hM : 0 < m1 + m2 := by linarith
  have heta := symmetricMassRatio_pos h1 h2
  have hle := symmetricMassRatio_le_quarter h1 h2
  have hdisc := one_sub_four_symmetricMassRatio h1 h2
  have hsq : Real.sqrt (((m1 - m2) / (m1 + m2)) ^ 2) = (m1 - m2) / (m1 + m2) :=
    Real.sqrt_sq (div_nonneg (by linarith) hM.le)
  have hm : chirpMass m1 m2 / symmetricMassRatio m1 m2 ^ (3 / 5 : ℝ) = m1 + m2 := by
    rw [chirpMass_eq_totalMass_mul m1 m2 h1 h2]
    unfold totalMass
    have : 0 < symmetricMassRatio m1 m2 ^ (3 / 5 : ℝ) := Real.rpow_pos_of_pos heta _
    field_simp
  unfold massesFromChirpMassEta
  simp only [min_eq_left hle, hdisc, max_eq_left (sq_nonneg _), hsq, hm]
  ext <;> simp only <;> field_simp <;> ring

/-- `(𝓜, η) ↦ (m1, m2) ↦ (𝓜, η)` for `η ∈ (0, 1/4]`. -/
theorem chirpMass_symmetricMassRatio_massesFromChirpMassEta (mc eta : ℝ)
    (hmc : 0 < mc) (heta : 0 < eta) (hle : eta ≤ 1 / 4) :
    chirpMass (massesFromChirpMassEta mc eta).1 (massesFromChirpMassEta mc eta).2 = mc ∧
    symmetricMassRatio (massesFromChirpMassEta mc eta).1 (massesFromChirpMassEta mc eta).2
      = eta := by
  unfold massesFromChirpMassEta
  simp only [min_eq_left hle]
  have hd0 : 0 ≤ 1 - 4 * eta := by linarith
  rw [max_eq_left hd0]
  set d := Real.sqrt (1 - 4 * eta) with hd
  have hd2 : d ^ 2 = 1 - 4 * eta := Real.sq_sqrt hd0
  have hdnn : 0 ≤ d := Real.sqrt_nonneg _
  have hd1 : d < 1 := by nlinarith
  set m := mc / eta ^ (3 / 5 : ℝ) with hmdef
  have hm : 0 < m := div_pos hmc (Real.rpow_pos_of_pos heta _)
  have hp1 : 0 < m * (1 + d) / 2 := by positivity
  have hp2 : 0 < m * (1 - d) / 2 := div_pos (mul_pos hm (by linarith)) two_pos
  have hsum : m * (1 + d) / 2 + m * (1 - d) / 2 = m := by ring
  have heta' : symmetricMassRatio (m * (1 + d) / 2) (m * (1 - d) / 2) = eta := by
    unfold symmetricMassRatio
    rw [hsum]
    field_simp
    nlinarith [hd2]
  refine ⟨?_, heta'⟩
  rw [chirpMass_eq_totalMass_mul _ _ hp1 hp2, heta']
  unfold totalMass
  rw [hsum, hmdef]
  field_simp

end Libgrav
