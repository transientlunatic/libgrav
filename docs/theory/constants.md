# Physical constants

All libgrav bindings use the constants in `crates/grav/src/constants.rs`.
Python reads them from the compiled core (`libgrav.constants`).  The C
header, Fortran module, Julia, R and WASM packages carry literal copies,
and CI (`scripts/check_constants.py`) checks that they match.

| Name | Value | Source |
|---|---|---|
| `C` | 299 792 458 m s⁻¹ | SI 2019, exact |
| `G` | 6.674 30 × 10⁻¹¹ m³ kg⁻¹ s⁻² | CODATA 2018 (unchanged in 2022) |
| `GM_SUN` | 1.327 124 4 × 10²⁰ m³ s⁻² | IAU 2015 Resolution B3, exact |
| `MSUN` | `GM_SUN / G` = 1.988 409 870 698 05 × 10³⁰ kg | derived |
| `MTSUN` | `GM_SUN / C³` = 4.925 490 947 641 27 × 10⁻⁶ s | derived |
| `MSUN_LEGACY` | 1.988 416 × 10³⁰ kg | libgrav before v0.2 |

## Why this solar mass

Planetary ephemerides measure the product $G M_\odot$ to about ten
significant figures.  $G$ alone is known only to about $2\times10^{-5}$.
So a solar mass in kilograms is a *derived* quantity, and different
"best" values of $M_\odot$ really differ in the $G$ they assume.

IAU 2015 Resolution B3 fixes the nominal parameter
$(\mathcal{GM})^\mathrm{N}_\odot = 1.327\,124\,4\times10^{20}\ \mathrm{m^3\,s^{-2}}$
as an exact conversion constant.  It recommends quoting masses as
multiples of it, and deriving kilograms by dividing by the current
CODATA $G$.  libgrav does exactly this.  The result is bit-for-bit
LALSuite's `LAL_MSUN_SI` (checked against lalsuite 8.0.1), and agrees
with astropy's `M_sun` to within one ulp.  A mass in M☉ therefore means
the same thing in libgrav, LALSimulation, bilby and PESummary.

What enters the physics is $G M$.  For example, the PN velocity is
$v = (\pi G M f / c^3)^{1/3} = (\pi\, T_\odot\, (M/M_\odot)\, f)^{1/3}$.
So with a consistent pair ($G$, $M_\odot$), every result in solar-mass
units is exact, whatever the uncertainty in $G$.

## The legacy value

Before v0.2, libgrav used $1.988\,416\times10^{30}$ kg.  That is 3.1 × 10⁻⁶
larger than `MSUN`, and it is not consistent with `G` and `GM_SUN`.  It is
kept as `MSUN_LEGACY` in every binding, and the CLI's `--legacy-msun`
flag uses it, so earlier results can be reproduced.  Mass-only quantities
in solar-mass units (chirp mass, ratios, spins) do not depend on the
choice.  Anything that combines a mass with $G$ or $c$ does, at the
3 × 10⁻⁶ level: `orbital_angular_momentum`, and
`transform_precessing_spins` given masses in kg.
