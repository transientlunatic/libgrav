"""libgrav — mathematical and physical primitives for gravitational-wave astronomy.

Public API
----------
Functions are organised into submodules by physics domain:

* :mod:`libgrav.binary` – compact binary parameter conversions (masses, spins)

All functions are also importable directly from the top-level ``libgrav``
namespace for convenience.  They accept:

* plain ``float`` or ``numpy.ndarray`` (assumed SI: kg, rad, dimensionless)
* ``astropy.units.Quantity``
* ``pint.Quantity``
* ``jax.Array`` (routes automatically to the JAX-compatible backend)

Scalar inputs are broadcast to 1-D arrays.  All functions return
``numpy.ndarray`` (Rust backend) or ``jax.Array`` (JAX backend).

Mass functions return values in **kilograms**.  ``libgrav.MSUN`` is the
solar mass in kg (IAU 2015 nominal GM_sun / CODATA G, identical to LALSuite
and astropy); see :mod:`libgrav.constants`.

Examples
--------
>>> import numpy as np
>>> import libgrav.binary
>>> libgrav.binary.chirp_mass(30 * libgrav.MSUN, 30 * libgrav.MSUN)   # plain SI
array([...])

>>> from astropy import units as u
>>> libgrav.binary.chirp_mass(30 * u.Msun, 30 * u.Msun)
array([...])

>>> from libgrav import chirp_mass          # top-level shortcut still works
>>> chirp_mass(30 * libgrav.MSUN, 30 * libgrav.MSUN)
array([...])
"""

from __future__ import annotations

# ── submodule ─────────────────────────────────────────────────────────────────

from libgrav import binary  # noqa: F401 — expose as libgrav.binary
from libgrav import constants  # noqa: F401
from libgrav.constants import MSUN, MSUN_LEGACY  # noqa: F401

# ── top-level re-exports (backward-compatible shortcuts) ─────────────────────

from libgrav.binary import (  # noqa: F401
    total_mass,
    mass_ratio,
    symmetric_mass_ratio,
    chirp_mass,
    masses_from_chirp_mass_q,
    masses_from_chirp_mass_eta,
    chi_eff,
    chi_p,
    spin_components,
    orbital_angular_momentum,
    transform_precessing_spins,
)

__all__ = [
    "binary",
    "constants",
    "MSUN",
    "MSUN_LEGACY",
    "total_mass",
    "mass_ratio",
    "symmetric_mass_ratio",
    "chirp_mass",
    "masses_from_chirp_mass_q",
    "masses_from_chirp_mass_eta",
    "chi_eff",
    "chi_p",
    "spin_components",
    "orbital_angular_momentum",
    "transform_precessing_spins",
]
