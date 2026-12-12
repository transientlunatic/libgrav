import LibgravSpec.Bounds

/-!
# Exchange symmetry and equal-mass values

`M`, `η` and `𝓜` are symmetric under `m1 ↔ m2`; `q` maps to `1/q`.  The
equal-mass values are the ones used in the Rust doc-tests.
-/

namespace Libgrav

open Real

theorem totalMass_comm (m1 m2 : ℝ) : totalMass m1 m2 = totalMass m2 m1 := add_comm _ _

theorem symmetricMassRatio_comm (m1 m2 : ℝ) :
    symmetricMassRatio m1 m2 = symmetricMassRatio m2 m1 := by
  unfold symmetricMassRatio; ring

theorem chirpMass_comm (m1 m2 : ℝ) : chirpMass m1 m2 = chirpMass m2 m1 := by
  unfold chirpMass; rw [mul_comm m1, add_comm m1]

theorem massRatio_swap (m1 m2 : ℝ) : massRatio m2 m1 = (massRatio m1 m2)⁻¹ := by
  unfold massRatio; rw [inv_div]

/-! ### Equal-mass values (the doc-test cases) -/

theorem massRatio_self {m : ℝ} (hm : 0 < m) : massRatio m m = 1 := div_self hm.ne'

theorem symmetricMassRatio_self {m : ℝ} (hm : 0 < m) : symmetricMassRatio m m = 1 / 4 :=
  (symmetricMassRatio_eq_quarter_iff hm hm).mpr rfl

theorem chirpMass_self {m : ℝ} (hm : 0 < m) :
    chirpMass m m = 2 * m * (1 / 4 : ℝ) ^ (3 / 5 : ℝ) := by
  rw [chirpMass_eq_totalMass_mul m m hm hm, symmetricMassRatio_self hm]
  unfold totalMass; ring

end Libgrav
