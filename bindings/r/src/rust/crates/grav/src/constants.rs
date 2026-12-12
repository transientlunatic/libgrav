//! Physical constants, in SI units.
//!
//! This module is the single source of truth for every constant libgrav
//! uses, in Rust and in all bindings.  `scripts/check_constants.py` checks
//! in CI that each binding's copy matches.
//!
//! # Choice of solar mass
//!
//! The Sun's mass is not measured directly: what solar-system dynamics
//! determines to ~10 significant figures is the product $G M_\odot$, while $G$
//! itself is known only to ~2×10⁻⁵.  IAU 2015 Resolution B3 therefore fixes a
//! *nominal* solar mass parameter
//!
//! $$(\mathcal{GM})^\mathrm{N}_\odot = 1.327\,124\,4 \times 10^{20}\ \mathrm{m^3\,s^{-2}}$$
//!
//! as an exact conversion constant, and recommends that a solar mass in kg be
//! derived from it as $M_\odot = (\mathcal{GM})^\mathrm{N}_\odot / G$.
//!
//! libgrav follows that recommendation with the CODATA 2018 value of $G$
//! (unchanged in CODATA 2022).  The result, [`MSUN`], is bit-for-bit equal to
//! LALSuite's `LAL_MSUN_SI` and to astropy's `M_sun` within one ulp,
//! and [`MTSUN`] $= G M_\odot / c^3$ agrees with `LAL_MTSUN_SI`.  Because
//! waveform physics depends on $G M_\odot$ rather than on $M_\odot$ alone,
//! this choice makes masses in M☉ interchangeable with LALSuite and bilby.
//!
//! [`MSUN_LEGACY`] is the value libgrav used before this change
//! (1.988416×10³⁰ kg).  It differs from [`MSUN`] by 3.1×10⁻⁶ and is kept only
//! so earlier results can be reproduced; the CLI selects it with
//! `--legacy-msun`.

/// Speed of light in vacuum, m s⁻¹ (exact, SI 2019).
pub const C: f64 = 299_792_458.0;

/// Newtonian constant of gravitation, m³ kg⁻¹ s⁻² (CODATA 2018 and 2022).
pub const G: f64 = 6.674_30e-11;

/// Nominal solar mass parameter $(\mathcal{GM})^\mathrm{N}_\odot$, m³ s⁻²
/// (IAU 2015 Resolution B3, exact by definition).
pub const GM_SUN: f64 = 1.327_124_4e20;

/// Solar mass in kg, $M_\odot = (\mathcal{GM})^\mathrm{N}_\odot / G$.
///
/// Bit-for-bit equal to LALSuite's `LAL_MSUN_SI`; astropy's `M_sun` agrees
/// to within one ulp.
pub const MSUN: f64 = 1.988_409_870_698_050_731_911_960_804_878_414_216e30;

/// Solar mass in seconds, $G M_\odot / c^3$.
///
/// Identical to LALSuite's `LAL_MTSUN_SI`.
pub const MTSUN: f64 = 4.925_490_947_641_266_978_197_229_498_498_379_006e-6;

/// Solar mass used by libgrav before v0.2, in kg.
///
/// Kept only to reproduce earlier results.  It differs from [`MSUN`] by
/// 3.1×10⁻⁶ in relative terms and is not consistent with [`G`] and
/// [`GM_SUN`]; prefer [`MSUN`].
pub const MSUN_LEGACY: f64 = 1.988_416e30;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn msun_is_nominal_gm_over_g() {
        assert!((G * MSUN / GM_SUN - 1.0).abs() < 1e-15);
    }

    #[test]
    fn mtsun_is_g_msun_over_c_cubed() {
        assert!((G * MSUN / C.powi(3) / MTSUN - 1.0).abs() < 1e-15);
        assert!((GM_SUN / C.powi(3) / MTSUN - 1.0).abs() < 1e-15);
    }

    #[test]
    fn legacy_msun_offset() {
        let rel = MSUN_LEGACY / MSUN - 1.0;
        assert!(rel > 3.0e-6 && rel < 3.2e-6, "rel={rel}");
    }
}
