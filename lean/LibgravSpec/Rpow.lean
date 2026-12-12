import LibgravSpec.Spec

/-! Small `rpow` lemmas for fifth roots, used throughout. -/

namespace Libgrav

open Real

theorem rpow_fifths {x : ℝ} (hx : 0 ≤ x) (k : ℕ) :
    x ^ ((k : ℝ) / 5) = (x ^ (1 / 5 : ℝ)) ^ k := by
  rw [← Real.rpow_natCast, ← Real.rpow_mul hx]; ring_nf

theorem rpow_three_fifths {x : ℝ} (hx : 0 ≤ x) :
    x ^ (3 / 5 : ℝ) = (x ^ (1 / 5 : ℝ)) ^ 3 := by
  simpa using rpow_fifths hx 3

theorem rpow_one_fifth_pow_five {x : ℝ} (hx : 0 ≤ x) :
    (x ^ (1 / 5 : ℝ)) ^ 5 = x := by
  rw [← Real.rpow_natCast, ← Real.rpow_mul hx]; norm_num

theorem sq_rpow_three_fifths {x : ℝ} (hx : 0 ≤ x) :
    (x ^ 2) ^ (3 / 5 : ℝ) = (x ^ (1 / 5 : ℝ)) ^ 6 := by
  rw [← Real.rpow_natCast x 2, ← Real.rpow_mul hx, ← Real.rpow_natCast, ← Real.rpow_mul hx]
  norm_num

end Libgrav
