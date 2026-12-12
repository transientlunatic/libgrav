"""Physical constants in SI units.

These are read from the compiled Rust core (``grav::constants``), so every
libgrav binding uses the same values.

* ``MSUN`` -- solar mass in kg, the IAU 2015 nominal GM_sun divided by the
  CODATA 2018 G.  Bit-for-bit equal to LALSuite's ``LAL_MSUN_SI``; astropy's
  ``M_sun`` agrees to within one ulp.
* ``MTSUN`` -- G * MSUN / c**3 in seconds (``LAL_MTSUN_SI``).
* ``GM_SUN`` -- IAU 2015 nominal solar mass parameter, m^3 s^-2 (exact).
* ``G`` -- CODATA 2018 Newtonian constant, m^3 kg^-1 s^-2.
* ``C`` -- speed of light, m s^-1 (exact).
* ``MSUN_LEGACY`` -- the solar mass libgrav used before v0.2 (1.988416e30 kg).
  Use it only to reproduce earlier results.
"""

from libgrav._libgrav import C, G, GM_SUN, MSUN, MSUN_LEGACY, MTSUN

__all__ = ["C", "G", "GM_SUN", "MSUN", "MTSUN", "MSUN_LEGACY"]
