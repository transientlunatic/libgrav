"""Unit handling at the Python boundary.

Quantities must be converted to SI, and a quantity with the wrong
dimension must raise rather than pass its bare magnitude through.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

import libgrav
from libgrav import _libgrav
from libgrav.units import to_dimensionless, to_hz, to_kg, to_rad


def test_percent_is_converted_to_dimensionless():
    u = pytest.importorskip("astropy.units")
    assert to_dimensionless(50 * u.percent)[0] == pytest.approx(0.5)


def test_pint_percent_is_converted_to_dimensionless():
    pint = pytest.importorskip("pint")
    ureg = pint.UnitRegistry()
    assert to_dimensionless(50 * ureg.percent)[0] == pytest.approx(0.5)


def test_dimensionful_quantity_rejected_as_dimensionless():
    u = pytest.importorskip("astropy.units")
    with pytest.raises(u.UnitConversionError):
        to_dimensionless(3 * u.kg)


def test_pint_dimensionful_quantity_rejected_as_dimensionless():
    pint = pytest.importorskip("pint")
    ureg = pint.UnitRegistry()
    with pytest.raises(pint.DimensionalityError):
        to_dimensionless(3 * ureg.kg)


def test_spin_with_units_rejected():
    u = pytest.importorskip("astropy.units")
    m = 30 * u.M_sun
    with pytest.raises(u.UnitConversionError):
        libgrav.chi_eff(m, m, 0.5 * u.kg, 0.5, 0.0, 0.0)


@pytest.mark.parametrize(
    "fn, q, expected_unit",
    [(to_kg, "s", "mass"), (to_rad, "kg", "angle"), (to_hz, "m", "frequency")],
)
def test_wrong_dimension_rejected(fn, q, expected_unit):
    u = pytest.importorskip("astropy.units")
    with pytest.raises(u.UnitConversionError):
        fn(1.0 * u.Unit(q))


def test_degrees_converted_to_radians():
    u = pytest.importorskip("astropy.units")
    assert to_rad(180 * u.deg)[0] == pytest.approx(math.pi)


@pytest.mark.parametrize(
    "name, args",
    [
        ("chirp_mass", (np.ones(3), np.ones(2))),
        ("masses_from_chirp_mass_q", (np.ones(3), np.full(2, 0.5))),
        ("chi_eff", (np.ones(3), np.ones(3), np.ones(3), np.ones(3), np.ones(2), np.ones(3))),
        ("chi_p", (np.ones(3), np.ones(3), np.ones(3), np.ones(2), np.ones(3), np.ones(3))),
        ("spin_components", (np.ones(3), np.ones(3), np.ones(3), np.ones(3), np.ones(2))),
        ("orbital_angular_momentum", (np.ones(3), np.ones(3), np.ones(2))),
    ],
)
def test_mismatched_lengths_raise(name, args):
    """The Rust layer must not truncate to the shortest array or panic."""
    with pytest.raises(ValueError, match="same length"):
        getattr(_libgrav, name)(*args)


# ── constants ─────────────────────────────────────────────────────────────────


def test_msun_matches_astropy_iau2015():
    const = pytest.importorskip("astropy.constants")
    # astropy computes GM_sun / G at import time, so it can differ by 1 ulp.
    assert math.isclose(libgrav.MSUN, const.M_sun.to_value("kg"), rel_tol=1e-15)


def test_msun_matches_lalsuite():
    lal = pytest.importorskip("lal")
    assert libgrav.MSUN == lal.MSUN_SI
    assert libgrav.constants.MTSUN == lal.MTSUN_SI
    assert libgrav.constants.G == lal.G_SI
    assert libgrav.constants.GM_SUN == lal.GMSUN_SI


def test_msun_is_nominal_gm_over_g():
    from libgrav import constants as c

    assert math.isclose(c.G * c.MSUN, c.GM_SUN, rel_tol=1e-15)
    assert math.isclose(c.GM_SUN / c.C**3, c.MTSUN, rel_tol=1e-15)


def test_legacy_msun_available():
    assert libgrav.MSUN_LEGACY == 1.988416e30
    assert 3.0e-6 < libgrav.MSUN_LEGACY / libgrav.MSUN - 1.0 < 3.2e-6
