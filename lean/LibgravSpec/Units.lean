import LibgravSpec.Rpow

/-!
# Units: homogeneity under a change of mass unit `m ↦ λ m`

Mass-valued functions are homogeneous of degree 1 and dimensionless ones of
degree 0.  This is the statement that the formulae are dimensionally
consistent: rescaling the unit of mass (kg ↔ M☉, say) by `λ > 0` rescales
every mass output by `λ` and leaves every ratio unchanged.  It is the
real-valued content of physlib's `scaleUnit` invariance for a mass dimension. -/


namespace Libgrav

open Real

theorem totalMass_smul (l m1 m2 : ℝ) : totalMass (l * m1) (l * m2) = l * totalMass m1 m2 := by
  unfold totalMass; ring

theorem massRatio_smul {l : ℝ} (hl : l ≠ 0) (m1 m2 : ℝ) :
    massRatio (l * m1) (l * m2) = massRatio m1 m2 := by
  unfold massRatio; rw [mul_div_mul_left _ _ hl]

theorem symmetricMassRatio_smul {l : ℝ} (hl : l ≠ 0) (m1 m2 : ℝ) :
    symmetricMassRatio (l * m1) (l * m2) = symmetricMassRatio m1 m2 := by
  unfold symmetricMassRatio
  rw [show l * m1 * (l * m2) = (l * l) * (m1 * m2) by ring,
    show (l * m1 + l * m2) * (l * m1 + l * m2) = (l * l) * ((m1 + m2) * (m1 + m2)) by ring,
    mul_div_mul_left _ _ (mul_ne_zero hl hl)]

theorem chirpMass_smul {l m1 m2 : ℝ} (hl : 0 < l) (h1 : 0 ≤ m1) (h2 : 0 ≤ m2) :
    chirpMass (l * m1) (l * m2) = l * chirpMass m1 m2 := by
  unfold chirpMass
  rw [show l * m1 * (l * m2) = l ^ 2 * (m1 * m2) by ring,
    show l * m1 + l * m2 = l * (m1 + m2) by ring,
    Real.mul_rpow (by positivity) (by positivity), Real.mul_rpow hl.le (by positivity),
    sq_rpow_three_fifths hl.le]
  have e : l = (l ^ (1 / 5 : ℝ)) ^ 5 := (rpow_one_fifth_pow_five hl.le).symm
  have hr : 0 < l ^ (1 / 5 : ℝ) := Real.rpow_pos_of_pos hl _
  set r := l ^ (1 / 5 : ℝ)
  rw [e]
  rcases eq_or_lt_of_le (Real.rpow_nonneg (add_nonneg h1 h2) (1 / 5 : ℝ)) with h | h
  · rw [← h]; simp
  · field_simp

theorem massesFromChirpMassQ_smul (l mc q : ℝ) :
    massesFromChirpMassQ (l * mc) q =
      (l * (massesFromChirpMassQ mc q).1, l * (massesFromChirpMassQ mc q).2) := by
  unfold massesFromChirpMassQ
  simp only [Prod.mk.injEq]
  constructor <;> ring

theorem massesFromChirpMassEta_smul (l mc eta : ℝ) :
    massesFromChirpMassEta (l * mc) eta =
      (l * (massesFromChirpMassEta mc eta).1, l * (massesFromChirpMassEta mc eta).2) := by
  unfold massesFromChirpMassEta
  simp only [Prod.mk.injEq]
  constructor <;> ring

end Libgrav
