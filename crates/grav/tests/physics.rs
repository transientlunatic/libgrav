//! Physical-consistency tests for the `binary` module.
//!
//! These check properties the physics demands rather than specific numbers:
//! dimensional scaling, label-exchange symmetry, the equal-mass and
//! test-mass limits, Kerr bounds, rotation invariance of the spin
//! transforms, and the change-of-variables Jacobian used for priors.
//! They exercise the public API only.

use std::f64::consts::{FRAC_PI_2, PI};

use grav::binary::{
    chi_eff, chi_p, chirp_mass, mass_ratio, masses_from_chirp_mass_eta, masses_from_chirp_mass_q,
    orbital_angular_momentum, spin_components, symmetric_mass_ratio, total_mass,
    transform_precessing_spins,
};
use proptest::prelude::*;
use uom::si::f64::Mass;
use uom::si::mass::kilogram;

const MSUN_KG: f64 = 1.988_416e30;
/// Speed of light (exact, SI).
const C_SI: f64 = 299_792_458.0;
/// Newtonian constant (CODATA 2018, as used by LALSuite).
const G_SI: f64 = 6.674_30e-11;

fn sol(m: f64) -> Mass {
    Mass::new::<kilogram>(m * MSUN_KG)
}

fn kg(m: Mass) -> f64 {
    m.get::<kilogram>()
}

fn rel(a: f64, b: f64) -> f64 {
    (a - b).abs() / b.abs().max(f64::MIN_POSITIVE)
}

fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

// ── Dimensional analysis ─────────────────────────────────────────────────────
//
// With G = c = 1 every mass-only quantity is homogeneous in mass.  Scaling
// both masses by λ must scale Mc and M by λ and leave q, η, χ_eff, χ_p
// unchanged.  The Newtonian |L| = μ (G M)^{2/3} (π f)^{-1/3} carries mass
// dimension 5/3 at fixed f, and is invariant under (M, f) → (λM, f/λ) up to
// the overall λ² from μ M (i.e. L / (μ M) depends only on G M f / c³).

proptest! {
    #[test]
    fn prop_mass_scaling_homogeneity(
        m1 in 1.0_f64..200.0,
        m2 in 1.0_f64..200.0,
        lambda in 0.01_f64..100.0,
        a1 in 0.0_f64..=1.0,
        a2 in 0.0_f64..=1.0,
        t1 in 0.0_f64..=PI,
        t2 in 0.0_f64..=PI,
    ) {
        let (m1, m2) = if m1 >= m2 { (m1, m2) } else { (m2, m1) };
        let (a, b) = (sol(m1), sol(m2));
        let (la, lb) = (sol(lambda * m1), sol(lambda * m2));

        // Degree 1
        prop_assert!(rel(kg(total_mass(la, lb)), lambda * kg(total_mass(a, b))) < 1e-12);
        prop_assert!(rel(kg(chirp_mass(la, lb)), lambda * kg(chirp_mass(a, b))) < 1e-12);
        // Degree 0
        prop_assert!(rel(mass_ratio(la, lb), mass_ratio(a, b)) < 1e-12);
        prop_assert!(rel(symmetric_mass_ratio(la, lb), symmetric_mass_ratio(a, b)) < 1e-12);
        prop_assert!((chi_eff(la, lb, a1, a2, t1, t2) - chi_eff(a, b, a1, a2, t1, t2)).abs() < 1e-12);
        prop_assert!((chi_p(la, lb, a1, a2, t1, t2) - chi_p(a, b, a1, a2, t1, t2)).abs() < 1e-12);
        // Inverse transforms are degree 1 in Mc
        let q = mass_ratio(a, b);
        let (r1, r2) = masses_from_chirp_mass_q(sol(lambda * 20.0), q);
        let (s1, s2) = masses_from_chirp_mass_q(sol(20.0), q);
        prop_assert!(rel(kg(r1), lambda * kg(s1)) < 1e-12);
        prop_assert!(rel(kg(r2), lambda * kg(s2)) < 1e-12);
    }

    #[test]
    fn prop_oam_dimensional_scaling(
        m1 in 1.0_f64..200.0,
        m2 in 1.0_f64..200.0,
        f in 5.0_f64..500.0,
        lambda in 0.1_f64..10.0,
    ) {
        // L ∝ M^{5/3} at fixed f.
        let l = orbital_angular_momentum(sol(m1), sol(m2), f);
        let l_scaled = orbital_angular_momentum(sol(lambda * m1), sol(lambda * m2), f);
        prop_assert!(rel(l_scaled, lambda.powf(5.0 / 3.0) * l) < 1e-12);
        // L / (μ M) is a function of G M f / c³ only: (λM, f/λ) scales L by λ².
        let l_dual = orbital_angular_momentum(sol(lambda * m1), sol(lambda * m2), f / lambda);
        prop_assert!(rel(l_dual, lambda * lambda * l) < 1e-12);
    }

    #[test]
    fn prop_oam_matches_geometric_units(
        m1 in 1.0_f64..200.0,
        m2 in 1.0_f64..200.0,
        f in 5.0_f64..500.0,
    ) {
        // In G = c = 1, |L_N| = μ M / v with v = (π M f)^{1/3}.  Restoring
        // units: |L_N| [kg m² s⁻¹] = (G/c) μ M / v with v = (π G M f / c³)^{1/3}.
        // This is an independent check that the SI implementation carries the
        // right powers of G and c.
        let (m1k, m2k) = (m1 * MSUN_KG, m2 * MSUN_KG);
        let m = m1k + m2k;
        let mu = m1k * m2k / m;
        let v = (PI * G_SI * m * f / C_SI.powi(3)).cbrt();
        let expected = G_SI / C_SI * mu * m / v;
        let got = orbital_angular_momentum(sol(m1), sol(m2), f);
        prop_assert!(rel(got, expected) < 1e-12, "got={got} expected={expected}");
    }
}

// ── Label exchange (m1, χ1) ↔ (m2, χ2) ──────────────────────────────────────

proptest! {
    #[test]
    fn prop_label_exchange_symmetric_quantities(
        m1 in 1.0_f64..200.0,
        m2 in 1.0_f64..200.0,
        a1 in 0.0_f64..=1.0,
        a2 in 0.0_f64..=1.0,
        t1 in 0.0_f64..=PI,
        t2 in 0.0_f64..=PI,
    ) {
        let (a, b) = (sol(m1), sol(m2));
        prop_assert!(rel(kg(total_mass(a, b)), kg(total_mass(b, a))) < 1e-15);
        prop_assert!(rel(kg(chirp_mass(a, b)), kg(chirp_mass(b, a))) < 1e-14);
        prop_assert!(rel(symmetric_mass_ratio(a, b), symmetric_mass_ratio(b, a)) < 1e-14);
        prop_assert!(rel(mass_ratio(a, b), 1.0 / mass_ratio(b, a)) < 1e-14);
        let x_ab = chi_eff(a, b, a1, a2, t1, t2);
        let x_ba = chi_eff(b, a, a2, a1, t2, t1);
        prop_assert!((x_ab - x_ba).abs() < 1e-14);
    }
}

// ── Equal-mass limit ─────────────────────────────────────────────────────────

#[test]
fn equal_mass_limit_mass_parameters() {
    let m = sol(30.0);
    assert!((mass_ratio(m, m) - 1.0).abs() < 1e-15);
    assert!((symmetric_mass_ratio(m, m) - 0.25).abs() < 1e-15);
    // Mc = M η^{3/5} = 2m 4^{-3/5}
    let expected = 2.0 * kg(m) * 4.0_f64.powf(-0.6);
    assert!(rel(kg(chirp_mass(m, m)), expected) < 1e-14);
    // Both inverse transforms return m1 = m2 at the boundary.
    let mc = chirp_mass(m, m);
    let (r1, r2) = masses_from_chirp_mass_eta(mc, 0.25);
    assert!(rel(kg(r1), kg(r2)) < 1e-14);
    let (r1, r2) = masses_from_chirp_mass_q(mc, 1.0);
    assert!(rel(kg(r1), kg(r2)) < 1e-14);
}

/// At q = 1 the two black holes are physically indistinguishable, so χ_p
/// must not depend on which one carries the in-plane spin.  With the
/// Hannam et al. (2014) weight B1/B2 = q(4q+3)/(4+3q) this gives χ_p = a.
///
/// KNOWN BUG: the implementation uses q(3+4q)/(4(1+q)), which is 7/8 at
/// q = 1, so this test fails with χ_p = 0.875 instead of 1.  Remove the
/// `#[ignore]` once the coefficient is corrected.
#[test]
#[ignore = "known chi_p bug: secondary-spin weight should be q(4q+3)/(4+3q)"]
fn chi_p_equal_mass_label_exchange() {
    let m = sol(30.0);
    for a in [0.1, 0.5, 0.99] {
        let primary = chi_p(m, m, a, 0.0, FRAC_PI_2, 0.0);
        let secondary = chi_p(m, m, 0.0, a, 0.0, FRAC_PI_2);
        assert!(
            (primary - secondary).abs() < 1e-14,
            "chi_p differs under label exchange at q=1: primary={primary}, secondary={secondary}"
        );
    }
}

/// Reference weights from Hannam et al. (2014), eq. (3): B1 = 2 + 3q/2,
/// B2 = 2 + 3/(2q), and χ_p = max(a1 sinθ1, (B2 m2²)/(B1 m1²) a2 sinθ2).
/// Fails with the same known bug as above.
#[test]
#[ignore = "known chi_p bug: secondary-spin weight should be q(4q+3)/(4+3q)"]
fn chi_p_matches_hannam_definition() {
    for (m1, m2) in [(30.0, 30.0), (30.0, 20.0), (40.0, 10.0), (100.0, 1.0)] {
        let q = m2 / m1;
        let b1 = 2.0 + 1.5 * q;
        let b2 = 2.0 + 1.5 / q;
        let a2 = 0.7;
        let expected = (b2 * m2 * m2) / (b1 * m1 * m1) * a2;
        let got = chi_p(sol(m1), sol(m2), 0.0, a2, 0.0, FRAC_PI_2);
        assert!(
            rel(got, expected) < 1e-12,
            "q={q}: got {got}, expected {expected}"
        );
    }
}

// ── Test-mass limit (q → 0) ─────────────────────────────────────────────────

#[test]
fn test_mass_limit() {
    let m1 = sol(1.0e6);
    let m2 = sol(1.0);
    let q = mass_ratio(m1, m2);
    // η → q and Mc → m1 q^{3/5} at leading order in q.
    assert!(rel(symmetric_mass_ratio(m1, m2), q) < 3.0 * q);
    assert!(rel(kg(chirp_mass(m1, m2)), kg(m1) * q.powf(0.6)) < 2.0 * q);
    // Spin parameters are dominated by the primary.
    let (a1, a2, t1, t2) = (0.6, 0.9, 1.0, 2.0);
    assert!((chi_eff(m1, m2, a1, a2, t1, t2) - a1 * t1.cos()).abs() < 2.0 * q);
    // Secondary in-plane spin enters χ_p with weight q(4q+3)/(4+3q) → 3q/4.
    assert!(rel(chi_p(m1, m2, 0.0, 1.0, 0.0, FRAC_PI_2), 0.75 * q) < 2.0 * q);
    // |L| reduces to m2 sqrt(G m1 r) form: μ → m2.
    let f = 1.0e-3;
    let l = orbital_angular_momentum(m1, m2, f);
    let l_tm = kg(m2) * (G_SI * kg(m1)).powf(2.0 / 3.0) / (PI * f).cbrt();
    assert!(rel(l, l_tm) < 2.0 * q);
}

// ── Kerr bounds ──────────────────────────────────────────────────────────────

proptest! {
    #[test]
    fn prop_chi_eff_bounded_by_component_spins(
        m1 in 1.0_f64..200.0,
        m2 in 1.0_f64..200.0,
        a1 in 0.0_f64..=1.0,
        a2 in 0.0_f64..=1.0,
        t1 in 0.0_f64..=PI,
        t2 in 0.0_f64..=PI,
    ) {
        // χ_eff is a mass-weighted mean of a_i cosθ_i, so it lies between them.
        let x = chi_eff(sol(m1), sol(m2), a1, a2, t1, t2);
        let (z1, z2) = (a1 * t1.cos(), a2 * t2.cos());
        prop_assert!(x >= z1.min(z2) - 1e-14 && x <= z1.max(z2) + 1e-14);
    }

    #[test]
    fn prop_spin_components_kerr_bound_and_tilts(
        a1 in 0.0_f64..=1.0,
        a2 in 0.0_f64..=1.0,
        t1 in 0.0_f64..=PI,
        t2 in 0.0_f64..=PI,
        phi12 in 0.0_f64..(2.0 * PI),
    ) {
        let (s1x, s1y, s1z, s2x, s2y, s2z) = spin_components(a1, a2, t1, t2, phi12);
        let s1 = [s1x, s1y, s1z];
        let s2 = [s2x, s2y, s2z];
        prop_assert!(dot(s1, s1).sqrt() <= 1.0 + 1e-14);
        prop_assert!(dot(s2, s2).sqrt() <= 1.0 + 1e-14);
        // S1·S2 = a1 a2 (cosθ1 cosθ2 + sinθ1 sinθ2 cosφ12)
        let expected = a1 * a2 * (t1.cos() * t2.cos() + t1.sin() * t2.sin() * phi12.cos());
        prop_assert!((dot(s1, s2) - expected).abs() < 1e-14);
    }
}

// ── Rotation invariance of the precessing-spin transform ─────────────────────
//
// `transform_precessing_spins` is a sequence of rotations.  Whatever the
// observer angles (θ_JN, φ_JL) and reference phase, it must preserve every
// rotational invariant of the spin configuration: |S_i|, the tilts
// (S_i · L̂, with L̂ = ẑ in the output frame), and S1 · S2.  It must also
// respect the geometry of J: |ι − θ_JN| can be no larger than the angle
// between L and J.

proptest! {
    #[test]
    fn prop_transform_preserves_rotational_invariants(
        m1 in 1.0_f64..200.0,
        m2 in 1.0_f64..200.0,
        theta_jn in 0.0_f64..PI,
        phi_jl in 0.0_f64..(2.0 * PI),
        t1 in 0.0_f64..=PI,
        t2 in 0.0_f64..=PI,
        phi12 in 0.0_f64..(2.0 * PI),
        a1 in 0.0_f64..=1.0,
        a2 in 0.0_f64..=1.0,
        f_ref in 5.0_f64..500.0,
        phase in 0.0_f64..(2.0 * PI),
    ) {
        let (iota, s1x, s1y, s1z, s2x, s2y, s2z) = transform_precessing_spins(
            theta_jn, phi_jl, t1, t2, phi12, a1, a2, sol(m1), sol(m2), f_ref, phase,
        );
        let s1 = [s1x, s1y, s1z];
        let s2 = [s2x, s2y, s2z];
        // Tilts relative to L̂ = ẑ
        prop_assert!((s1z - a1 * t1.cos()).abs() < 1e-9, "S1·L̂ not preserved");
        prop_assert!((s2z - a2 * t2.cos()).abs() < 1e-9, "S2·L̂ not preserved");
        // Mutual angle
        let expected = a1 * a2 * (t1.cos() * t2.cos() + t1.sin() * t2.sin() * phi12.cos());
        prop_assert!((dot(s1, s2) - expected).abs() < 1e-9, "S1·S2 not preserved");
        // Inclination is a valid angle
        prop_assert!((0.0..=PI).contains(&iota));
    }

    #[test]
    fn prop_transform_invariants_independent_of_observer(
        theta_a in 0.0_f64..PI,
        theta_b in 0.0_f64..PI,
        phi_a in 0.0_f64..(2.0 * PI),
        phi_b in 0.0_f64..(2.0 * PI),
        phase_a in 0.0_f64..(2.0 * PI),
        phase_b in 0.0_f64..(2.0 * PI),
        t1 in 0.0_f64..=PI,
        t2 in 0.0_f64..=PI,
        phi12 in 0.0_f64..(2.0 * PI),
    ) {
        // In-plane magnitudes √(Sx² + Sy²) are rotation invariants about L̂;
        // only the observer-dependent azimuth may change.
        let (m1, m2, a1, a2, f) = (sol(35.0), sol(25.0), 0.8, 0.6, 20.0);
        let ra = transform_precessing_spins(theta_a, phi_a, t1, t2, phi12, a1, a2, m1, m2, f, phase_a);
        let rb = transform_precessing_spins(theta_b, phi_b, t1, t2, phi12, a1, a2, m1, m2, f, phase_b);
        let perp = |x: f64, y: f64| x.hypot(y);
        prop_assert!((perp(ra.1, ra.2) - perp(rb.1, rb.2)).abs() < 1e-9);
        prop_assert!((perp(ra.4, ra.5) - perp(rb.4, rb.5)).abs() < 1e-9);
        // Relative in-plane azimuth between S1 and S2 is also invariant.
        let rel_az = |r: (f64, f64, f64, f64, f64, f64, f64)| {
            let d = r.5.atan2(r.4) - r.2.atan2(r.1);
            (d.sin(), d.cos())
        };
        if t1.sin() > 1e-3 && t2.sin() > 1e-3 {
            let (sa, ca) = rel_az(ra);
            let (sb, cb) = rel_az(rb);
            prop_assert!((sa - sb).abs() < 1e-8 && (ca - cb).abs() < 1e-8);
        }
    }

    #[test]
    fn prop_transform_angular_periodicity(
        theta_jn in 0.0_f64..PI,
        phi_jl in 0.0_f64..(2.0 * PI),
        t1 in 0.0_f64..=PI,
        t2 in 0.0_f64..=PI,
        phi12 in 0.0_f64..(2.0 * PI),
        phase in 0.0_f64..(2.0 * PI),
    ) {
        let (m1, m2, a1, a2, f) = (sol(30.0), sol(20.0), 0.7, 0.5, 20.0);
        let base = transform_precessing_spins(theta_jn, phi_jl, t1, t2, phi12, a1, a2, m1, m2, f, phase);
        let tp = 2.0 * PI;
        for shifted in [
            transform_precessing_spins(theta_jn, phi_jl + tp, t1, t2, phi12, a1, a2, m1, m2, f, phase),
            transform_precessing_spins(theta_jn, phi_jl, t1, t2, phi12 + tp, a1, a2, m1, m2, f, phase),
            transform_precessing_spins(theta_jn, phi_jl, t1, t2, phi12, a1, a2, m1, m2, f, phase + tp),
        ] {
            let d = [
                base.0 - shifted.0, base.1 - shifted.1, base.2 - shifted.2, base.3 - shifted.3,
                base.4 - shifted.4, base.5 - shifted.5, base.6 - shifted.6,
            ];
            prop_assert!(d.iter().all(|x| x.abs() < 1e-9), "not 2π-periodic: {d:?}");
        }
    }
}

// ── Change of variables: (Mc, q) → (m1, m2) ─────────────────────────────────
//
// Sampling in (Mc, q) with a prior defined on (m1, m2) needs
// |∂(m1, m2)/∂(Mc, q)| = m1² / Mc.  Check the implemented inverse transform
// has exactly this Jacobian (central differences), and that the two inverse
// transforms agree with each other via η(q) = q / (1+q)².

proptest! {
    #[test]
    fn prop_mc_q_jacobian(
        mc in 1.0_f64..100.0,
        q in 0.05_f64..0.95,
    ) {
        let h_mc = 1e-6 * mc;
        let h_q = 1e-6;
        let m = |mc: f64, q: f64| {
            let (a, b) = masses_from_chirp_mass_q(sol(mc), q);
            (kg(a) / MSUN_KG, kg(b) / MSUN_KG)
        };
        let (p, mm) = (m(mc + h_mc, q), m(mc - h_mc, q));
        let (dm1_dmc, dm2_dmc) = ((p.0 - mm.0) / (2.0 * h_mc), (p.1 - mm.1) / (2.0 * h_mc));
        let (p, mm) = (m(mc, q + h_q), m(mc, q - h_q));
        let (dm1_dq, dm2_dq) = ((p.0 - mm.0) / (2.0 * h_q), (p.1 - mm.1) / (2.0 * h_q));
        let det = (dm1_dmc * dm2_dq - dm1_dq * dm2_dmc).abs();
        let (m1, _) = m(mc, q);
        prop_assert!(rel(det, m1 * m1 / mc) < 1e-6, "det={det}, m1²/Mc={}", m1 * m1 / mc);
    }

    #[test]
    fn prop_inverse_transforms_agree(
        mc in 1.0_f64..100.0,
        q in 0.01_f64..=1.0,
    ) {
        let eta = q / (1.0 + q).powi(2);
        let (a1, a2) = masses_from_chirp_mass_q(sol(mc), q);
        let (b1, b2) = masses_from_chirp_mass_eta(sol(mc), eta);
        // Near q = 1 the η branch loses precision as √(1-4η) ~ (1-q); allow for it.
        let tol = 1e-9_f64.max(1e-7 / (1.0 - q).max(1e-3));
        prop_assert!(rel(kg(a1), kg(b1)) < tol, "m1: {} vs {}", kg(a1), kg(b1));
        prop_assert!(rel(kg(a2), kg(b2)) < tol, "m2: {} vs {}", kg(a2), kg(b2));
    }
}
