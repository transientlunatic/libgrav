# LibgravSpec: Lean 4 proofs for the libgrav mass block

Machine-checked proofs (Lean 4 + Mathlib) of the real-valued mathematics behind
the mass functions in `crates/grav/src/binary.rs`.

```bash
cd lean
lake exe cache get   # download prebuilt Mathlib
lake build           # checks every proof
lake env lean scripts/CheckAxioms.lean   # list axioms (no sorryAx)
```

Toolchain: Lean `v4.36.0`, Mathlib `v4.36.0`. This is the same pin as
[physlib](https://physlib.io), so a physlib bridge can be added later without a
toolchain bump.

## What is proved

Every statement is over `ℝ`, with masses as their value in kilograms (any unit
works; see *Units*).

| Rust function | Lean definition |
|---|---|
| `total_mass` | `Libgrav.totalMass` |
| `mass_ratio` | `Libgrav.massRatio` |
| `symmetric_mass_ratio` | `Libgrav.symmetricMassRatio` |
| `chirp_mass` | `Libgrav.chirpMass` |
| `masses_from_chirp_mass_q` | `Libgrav.massesFromChirpMassQ` |
| `masses_from_chirp_mass_eta` | `Libgrav.massesFromChirpMassEta` (including the `min(0.25)` clamp and `max(0)` guard) |

| File | Main results |
|---|---|
| `Spec.lean` | The definitions above, transcribed step by step from Rust |
| `Identities.lean` | `𝓜 = M η^{3/5}`; `η = q/(1+q)²`; closed form `m1 = 𝓜 (1+q)^{1/5} / q^{3/5}`; `1 − 4η = ((m1−m2)/M)²` |
| `Inverses.lean` | Both round trips `(m1,m2) ↔ (𝓜,q)` for all positive inputs; both round trips `(m1,m2) ↔ (𝓜,η)` for `m1 ≥ m2` and `η ∈ (0,1/4]` |
| `Bounds.lean` | `0 < η ≤ 1/4` with equality iff `m1 = m2`; `0 < q ≤ 1`; `0 < 𝓜 ≤ 4^{-3/5} M < M`; `masses_from_chirp_mass_q` returns `m1 ≥ m2 > 0` for `q ∈ (0,1]` |
| `Symmetry.lean` | `M`, `η`, `𝓜` symmetric under `m1 ↔ m2`; `q ↦ 1/q`; the equal-mass values used in the doc-tests |
| `Units.lean` | Homogeneity: `chirpMass_smul`, `totalMass_smul` (degree 1), `massRatio_smul`, `symmetricMassRatio_smul` (degree 0), `massesFromChirpMassQ_smul`, `massesFromChirpMassEta_smul` |
| `Jacobian.lean` | `hasFDerivAt_toComponentMasses`, `abs_det_jacobian`: `|det ∂(m1,m2)/∂(𝓜,q)| = m1²/𝓜`; `integral_image_toComponentMasses` and `volume_image_toComponentMasses` (prior change of variables) |

### Units

A change of mass unit is `m ↦ λm` for `λ > 0`. The `*_smul` theorems say
that every mass-valued output scales by `λ` and every ratio is unchanged, which
is the dimensional-consistency check for these formulae. This is the
real-valued content of physlib's `scaleUnit` invariance for a mass dimension.
The Rust physics proptests (`prop_mass_scaling_homogeneity`) check the same property numerically.

### Prior change of variables

`integral_image_toComponentMasses` states, for any measurable region `s` of
`(𝓜, q)` with `𝓜, q > 0` and any integrand `g`,

    ∫_{f(s)} g(m1, m2) dm1 dm2 = ∫_s g(m1(𝓜,q), m2(𝓜,q)) · m1²/𝓜 d𝓜 dq,

so a prior density `p(m1, m2)` becomes `p · m1²/𝓜` in `(𝓜, q)`.

## What is not proved

* **Floating point.** These are statements about real numbers. They do not
  say anything about `f64` rounding, overflow or `powf` accuracy.
* **The Rust code itself.** `Spec.lean` is a hand transcription. There is no
  extraction from Rust yet.

## Path to a Rust connection (Anneal)

`Spec.lean` imports only `Pow.Real` and contains no measure theory, so it is
the single place a Rust-to-Lean extraction needs to meet. When Anneal (or
another extractor) can capture `f64` code, the plan is:

1. Extract `binary.rs` into Lean.
2. Prove `extracted_fn = Libgrav.fn` (exactly, under a real-number model of
   `f64`, or up to an error bound under an IEEE model).
3. Every theorem here then applies to the extracted code.

As of December 2026 Anneal refuses libgrav: the `uom` dependency, `f64`
arithmetic and `libm` calls are all rejected at capture.

## Not yet covered

The spin functions (`chi_eff`, `chi_p`, `spin_components`, ...).  A natural
next theorem is `chi_p` at equal mass, which would pin the secondary-spin
weight to `q(4q+3)/(4+3q)`.
