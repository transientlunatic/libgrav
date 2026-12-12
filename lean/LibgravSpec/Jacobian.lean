import LibgravSpec.Inverses
import Mathlib.Analysis.SpecialFunctions.Pow.Deriv
import Mathlib.MeasureTheory.Function.Jacobian

/-!
# The `(𝓜, q) → (m1, m2)` Jacobian and the prior change of variables

`toComponentMasses (𝓜, q) = masses_from_chirp_mass_q 𝓜 q`.  On `q > 0` it is
differentiable with derivative `jacobian x`, and

  `det (∂(m1, m2) / ∂(𝓜, q)) = m1² / 𝓜`.

Feeding this to Mathlib's change-of-variables theorem gives the prior
reweighting used in parameter estimation: a density `p(m1, m2)` on component
masses becomes `p(m1(𝓜,q), m2(𝓜,q)) · m1² / 𝓜` on `(𝓜, q)`.
-/

namespace Libgrav

open Real MeasureTheory

noncomputable section

/-- `(𝓜, q) ↦ (m1, m2)`, the Rust `masses_from_chirp_mass_q` as a map on the plane. -/
def toComponentMasses (x : ℝ × ℝ) : ℝ × ℝ := massesFromChirpMassQ x.1 x.2

/-- `∂m1/∂𝓜 = (1+q)^{1/5} / q^{3/5}`, so that `m1 = 𝓜 · dm1dMc`. -/
def dm1dMc (x : ℝ × ℝ) : ℝ := (1 + x.2) ^ (1 / 5 : ℝ) / x.2 ^ (3 / 5 : ℝ)

/-- Primary mass in closed form. -/
def primaryMass (x : ℝ × ℝ) : ℝ := x.1 * dm1dMc x

/-- `∂m1/∂q = m1 (1/(5(1+q)) − 3/(5q))`. -/
def dm1dq (x : ℝ × ℝ) : ℝ := primaryMass x * (1 / (5 * (1 + x.2)) - 3 / (5 * x.2))

/-- The Jacobian matrix
`[[∂m1/∂𝓜, ∂m1/∂q], [q ∂m1/∂𝓜, m1 + q ∂m1/∂q]]` as a linear map. -/
def jacobian (x : ℝ × ℝ) : ℝ × ℝ →L[ℝ] ℝ × ℝ :=
  (Matrix.toLin (.finTwoProd ℝ) (.finTwoProd ℝ)
    !![dm1dMc x, dm1dq x; x.2 * dm1dMc x, primaryMass x + x.2 * dm1dq x]).toContinuousLinearMap

/-- The `q`-dependent factor `k(q) = (1+q)^{1/5} / q^{3/5}`, so `m1 = 𝓜 k(q)`. -/
def massFactor (q : ℝ) : ℝ := (1 + q) ^ (1 / 5 : ℝ) / q ^ (3 / 5 : ℝ)

end

theorem toComponentMasses_eq {x : ℝ × ℝ} (hq : 0 < x.2) :
    toComponentMasses x = (primaryMass x, primaryMass x * x.2) := by
  unfold toComponentMasses primaryMass dm1dMc
  rw [massesFromChirpMassQ_eq _ _ hq, mul_div_assoc]

/-- `det J = ∂m1/∂𝓜 · m1`. -/
theorem det_jacobian (x : ℝ × ℝ) :
    (jacobian x).det = dm1dMc x * primaryMass x := by
  unfold jacobian
  simp only [LinearMap.det_toContinuousLinearMap, LinearMap.det_toLin, Matrix.det_fin_two_of]
  ring

/-- **The Jacobian**: `|det ∂(m1, m2)/∂(𝓜, q)| = m1² / 𝓜`. -/
theorem abs_det_jacobian {x : ℝ × ℝ} (hmc : 0 < x.1) (hq : 0 < x.2) :
    |(jacobian x).det| = (toComponentMasses x).1 ^ 2 / x.1 := by
  rw [det_jacobian, toComponentMasses_eq hq]
  have : 0 < dm1dMc x := by unfold dm1dMc; have := hq; positivity
  unfold primaryMass
  rw [abs_of_pos (by positivity)]
  field_simp

/-- `k'(q) = k(q) (1/(5(1+q)) − 3/(5q))`. -/
theorem hasDerivAt_massFactor {q : ℝ} (hq : 0 < q) :
    HasDerivAt massFactor (massFactor q * (1 / (5 * (1 + q)) - 3 / (5 * q))) q := by
  have h1q : 0 < 1 + q := by linarith
  have hn : HasDerivAt (fun q : ℝ => (1 + q) ^ (1 / 5 : ℝ))
      ((1 / 5 : ℝ) * (1 + q) ^ ((1 / 5 : ℝ) - 1)) q := by
    simpa using ((hasDerivAt_id q).const_add 1).rpow_const (p := (1 / 5 : ℝ)) (Or.inl h1q.ne')
  have hd : HasDerivAt (fun q : ℝ => q ^ (3 / 5 : ℝ)) ((3 / 5 : ℝ) * q ^ ((3 / 5 : ℝ) - 1)) q :=
    Real.hasDerivAt_rpow_const (Or.inl hq.ne')
  have hc : 0 < q ^ (3 / 5 : ℝ) := Real.rpow_pos_of_pos hq _
  unfold massFactor
  convert hn.div hd hc.ne' using 1
  rw [Real.rpow_sub_one h1q.ne', Real.rpow_sub_one hq.ne']
  have : 0 < (1 + q) ^ (1 / 5 : ℝ) := Real.rpow_pos_of_pos h1q _
  field_simp

/-- `toComponentMasses` is differentiable on `q > 0` with derivative `jacobian`. -/
theorem hasFDerivAt_toComponentMasses {x : ℝ × ℝ} (hq : 0 < x.2) :
    HasFDerivAt toComponentMasses (jacobian x) x := by
  have hs : HasFDerivAt (Prod.snd : ℝ × ℝ → ℝ) (ContinuousLinearMap.snd ℝ ℝ ℝ) x :=
    hasFDerivAt_snd
  have hf : HasFDerivAt (Prod.fst : ℝ × ℝ → ℝ) (ContinuousLinearMap.fst ℝ ℝ ℝ) x :=
    hasFDerivAt_fst
  have hk := (hasDerivAt_massFactor hq).comp_hasFDerivAt x hs
  have hm1 := hf.mul hk
  have hm2 := hm1.mul hs
  have hev : (fun y : ℝ × ℝ => (y.1 * massFactor y.2, y.1 * massFactor y.2 * y.2))
      =ᶠ[nhds x] toComponentMasses := by
    filter_upwards [(isOpen_lt continuous_const continuous_snd).mem_nhds
      (show x ∈ {b : ℝ × ℝ | 0 < b.2} from hq)] with y hy
    rw [toComponentMasses_eq hy]
    rfl
  refine HasFDerivAt.congr_of_eventuallyEq ?_ hev.symm
  unfold jacobian
  rw [Matrix.toLin_finTwoProd_toContinuousLinearMap]
  refine (hm1.prodMk hm2).congr_fderiv ?_
  refine ContinuousLinearMap.ext fun v => Prod.ext ?_ ?_ <;>
    simp [dm1dq, primaryMass, dm1dMc, massFactor] <;> ring

/-- `toComponentMasses` is injective on `𝓜, q > 0`: `chirp_mass` and
`mass_ratio` undo it. -/
theorem injOn_toComponentMasses :
    Set.InjOn toComponentMasses {x : ℝ × ℝ | 0 < x.1 ∧ 0 < x.2} := by
  rintro ⟨a, b⟩ ⟨ha, hb⟩ ⟨c, d⟩ ⟨hc, hd⟩ h
  have h1 := chirpMass_massRatio_massesFromChirpMassQ a b ha hb
  have h2 := chirpMass_massRatio_massesFromChirpMassQ c d hc hd
  unfold toComponentMasses at h
  simp only at h
  rw [h] at h1
  exact Prod.ext (h1.1.symm.trans h2.1) (h1.2.symm.trans h2.2)

/-- See through `volume = volume.prod volume` on the plane (as in Mathlib's `PolarCoord`). -/
instance : Measure.IsAddHaarMeasure volume (G := ℝ × ℝ) :=
  Measure.prod.instIsAddHaarMeasure _ _

/-- **Prior change of variables.**  For any measurable region `s` of `(𝓜, q)`
space with `𝓜, q > 0`, and any integrand `g` on component-mass space,
`∫_{f(s)} g(m1, m2) dm1 dm2 = ∫_s g(m1(𝓜,q), m2(𝓜,q)) · m1²/𝓜 d𝓜 dq`.
Taking `g` to be a prior density `p(m1, m2)` shows that the induced density
on `(𝓜, q)` is `p · m1²/𝓜`. -/
theorem integral_image_toComponentMasses {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]
    {s : Set (ℝ × ℝ)} (hs : MeasurableSet s) (hpos : s ⊆ {x | 0 < x.1 ∧ 0 < x.2})
    (g : ℝ × ℝ → E) :
    ∫ m in toComponentMasses '' s, g m =
      ∫ x in s, ((toComponentMasses x).1 ^ 2 / x.1) • g (toComponentMasses x) := by
  rw [integral_image_eq_integral_abs_det_fderiv_smul volume hs
    (fun x hx => (hasFDerivAt_toComponentMasses (hpos hx).2).hasFDerivWithinAt)
    (injOn_toComponentMasses.mono hpos)]
  refine setIntegral_congr_fun hs fun x hx => ?_
  rw [abs_det_jacobian (hpos hx).1 (hpos hx).2]

/-- The same statement for volumes: the Lebesgue area of the image of `s` in
`(m1, m2)` space is `∫_s m1²/𝓜 d𝓜 dq`. -/
theorem volume_image_toComponentMasses {s : Set (ℝ × ℝ)} (hs : MeasurableSet s)
    (hpos : s ⊆ {x | 0 < x.1 ∧ 0 < x.2}) :
    volume (toComponentMasses '' s) =
      ∫⁻ x in s, ENNReal.ofReal ((toComponentMasses x).1 ^ 2 / x.1) := by
  rw [← lintegral_abs_det_fderiv_eq_addHaar_image volume hs
    (fun x hx => (hasFDerivAt_toComponentMasses (hpos hx).2).hasFDerivWithinAt)
    (injOn_toComponentMasses.mono hpos)]
  refine setLIntegral_congr_fun hs fun x hx => ?_
  rw [abs_det_jacobian (hpos hx).1 (hpos hx).2]

end Libgrav
