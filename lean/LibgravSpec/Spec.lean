/-
Real-valued specification of the libgrav mass block
(`crates/grav/src/binary.rs`).

Every definition here mirrors one Rust function line by line, with `f64`
replaced by `ℝ` and `uom::Mass` replaced by its value in kilograms.  Nothing
in this file mentions measure theory or derivatives, so a future
Rust-to-Lean extraction (e.g. Anneal, once it admits `f64`) only has to prove
`rust_fn = Libgrav.fn` against these definitions to inherit every theorem in
this library.
-/
import Mathlib.Analysis.SpecialFunctions.Pow.Real

namespace Libgrav

noncomputable section

/-- `total_mass`: `M = m1 + m2`. -/
def totalMass (m1 m2 : ℝ) : ℝ := m1 + m2

/-- `mass_ratio`: `q = m2 / m1`. -/
def massRatio (m1 m2 : ℝ) : ℝ := m2 / m1

/-- `symmetric_mass_ratio`: `η = m1 m2 / M²`. -/
def symmetricMassRatio (m1 m2 : ℝ) : ℝ :=
  m1 * m2 / ((m1 + m2) * (m1 + m2))

/-- `chirp_mass`: `𝓜 = (m1 m2)^{3/5} / M^{1/5}`. -/
def chirpMass (m1 m2 : ℝ) : ℝ :=
  (m1 * m2) ^ (3 / 5 : ℝ) / (m1 + m2) ^ (1 / 5 : ℝ)

/-- `masses_from_chirp_mass_q`, transcribed step by step. -/
def massesFromChirpMassQ (mc q : ℝ) : ℝ × ℝ :=
  let eta := q / (1 + q) ^ 2
  let m := mc / eta ^ (3 / 5 : ℝ)
  let m1 := m / (1 + q)
  let m2 := m1 * q
  (m1, m2)

/-- `masses_from_chirp_mass_eta`, transcribed step by step, including the
`min(0.25)` clamp and the `max(0.0)` before the square root (`Real.sqrt`
already returns `0` on negative input, but we keep the `max` to match the
Rust source). -/
def massesFromChirpMassEta (mc eta : ℝ) : ℝ × ℝ :=
  let eta := min eta (1 / 4)
  let m := mc / eta ^ (3 / 5 : ℝ)
  let disc := Real.sqrt (max (1 - 4 * eta) 0)
  (m * (1 + disc) / 2, m * (1 - disc) / 2)

end

end Libgrav
