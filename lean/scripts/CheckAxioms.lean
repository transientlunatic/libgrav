import LibgravSpec

/-! Prints the axioms each headline theorem depends on.  CI fails if any
output mentions `sorryAx`; the expected set is Lean's standard
`propext`, `Classical.choice`, `Quot.sound`. -/

open Libgrav

#print axioms chirpMass_eq_totalMass_mul
#print axioms massesFromChirpMassQ_chirpMass_massRatio
#print axioms chirpMass_massRatio_massesFromChirpMassQ
#print axioms massesFromChirpMassEta_chirpMass_symmetricMassRatio
#print axioms chirpMass_symmetricMassRatio_massesFromChirpMassEta
#print axioms symmetricMassRatio_le_quarter
#print axioms symmetricMassRatio_eq_quarter_iff
#print axioms chirpMass_le
#print axioms chirpMass_smul
#print axioms massesFromChirpMassQ_smul
#print axioms chirpMass_comm
#print axioms abs_det_jacobian
#print axioms hasFDerivAt_toComponentMasses
#print axioms integral_image_toComponentMasses
#print axioms volume_image_toComponentMasses
