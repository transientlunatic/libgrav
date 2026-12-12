"""Check every hand-written JAX VJP against central finite differences.

The JAX wrapper registers a ``jax.custom_vjp`` for each Rust kernel, with
derivatives written out by hand.  A wrong derivative gives wrong gradients
for HMC/NUTS samplers and wrong Jacobians for prior transforms, without any
change in forward values.  Here each VJP is compared with central
differences of the Rust forward function, for a random cotangent, at
points spread across the physical parameter space.
"""

from __future__ import annotations

import numpy as np
import pytest

jax = pytest.importorskip("jax")
import jax.numpy as jnp  # noqa: E402

import libgrav  # noqa: E402
import libgrav.jax_wrapper as jw  # noqa: E402
from conftest import MSUN_KG  # noqa: E402

RNG = np.random.default_rng(20261212)
N = 8  # points per test


def _fd_vjp(fn, args, cot, rel_step=1e-6):
    """Central-difference VJP of ``fn`` (numpy in, tuple-or-array out)."""
    grads = []
    for i, x in enumerate(args):
        h = rel_step * np.maximum(np.abs(x), 1.0)
        up = [a.copy() for a in args]
        dn = [a.copy() for a in args]
        up[i] = x + h
        dn[i] = x - h
        fu = fn(*up)
        fd = fn(*dn)
        fu = fu if isinstance(fu, tuple) else (fu,)
        fd = fd if isinstance(fd, tuple) else (fd,)
        g = sum(c * (u - d) / (2.0 * h) for c, u, d in zip(cot, fu, fd))
        grads.append(g)
    return grads


def _jax_vjp(fn, args, cot):
    with jax.enable_x64(True):
        jargs = [jnp.asarray(a, dtype=jnp.float64) for a in args]
        out, pullback = jax.vjp(fn, *jargs)
        if isinstance(out, tuple):
            ct = tuple(jnp.asarray(c, dtype=jnp.float64) for c in cot)
        else:
            ct = jnp.asarray(cot[0], dtype=jnp.float64)
        return [np.asarray(g) for g in pullback(ct)]


def _check(name, jax_fn, np_fn, args, n_out=1, rtol=1e-5):
    cot = [RNG.uniform(0.5, 1.5, size=N) for _ in range(n_out)]
    want = _fd_vjp(np_fn, args, cot)
    got = _jax_vjp(jax_fn, args, cot)
    for i, (g, w) in enumerate(zip(got, want)):
        scale = np.maximum(np.abs(w), 1e-6 * np.max(np.abs(w)) + 1e-300)
        err = np.abs(g - w) / scale
        assert np.all(err < rtol), (
            f"{name}: d/d(arg {i}) VJP disagrees with finite differences\n"
            f"  jax = {g}\n  fd  = {w}\n  rel err = {err}"
        )


def _masses():
    m2 = RNG.uniform(2.0, 60.0, size=N)
    m1 = m2 + RNG.uniform(0.5, 60.0, size=N)  # m1 > m2, away from q = 1
    return m1 * MSUN_KG, m2 * MSUN_KG


def _spins():
    a1 = RNG.uniform(0.1, 0.95, size=N)
    a2 = RNG.uniform(0.1, 0.95, size=N)
    t1 = RNG.uniform(0.2, np.pi - 0.2, size=N)
    t2 = RNG.uniform(0.2, np.pi - 0.2, size=N)
    return a1, a2, t1, t2


R = libgrav._libgrav  # Rust kernels, plain float64 numpy


@pytest.mark.parametrize("name", ["total_mass", "mass_ratio", "symmetric_mass_ratio", "chirp_mass"])
def test_mass_vjps(name):
    m1, m2 = _masses()
    _check(name, getattr(jw, name), getattr(R, name), [m1, m2])


def test_chi_eff_vjp():
    m1, m2 = _masses()
    _check("chi_eff", jw.chi_eff, R.chi_eff, [m1, m2, *_spins()])


@pytest.mark.parametrize("branch", ["primary", "secondary"])
def test_chi_p_vjp(branch):
    m1, m2 = _masses()
    a1, a2, t1, t2 = _spins()
    # Make one term clearly dominate so χ_p is differentiable at the point.
    if branch == "primary":
        a2 = a2 * 0.05
    else:
        a1 = a1 * 0.05
        m2 = m1 * RNG.uniform(0.6, 0.95, size=N)
    _check(f"chi_p[{branch}]", jw.chi_p, R.chi_p, [m1, m2, a1, a2, t1, t2])


def test_masses_from_chirp_mass_q_vjp():
    mc = RNG.uniform(5.0, 60.0, size=N) * MSUN_KG
    q = RNG.uniform(0.1, 0.9, size=N)
    _check("masses_from_chirp_mass_q", jw.masses_from_chirp_mass_q,
           R.masses_from_chirp_mass_q, [mc, q], n_out=2)


def test_masses_from_chirp_mass_eta_vjp():
    mc = RNG.uniform(5.0, 60.0, size=N) * MSUN_KG
    eta = RNG.uniform(0.05, 0.24, size=N)  # away from the η = 1/4 branch point
    _check("masses_from_chirp_mass_eta", jw.masses_from_chirp_mass_eta,
           R.masses_from_chirp_mass_eta, [mc, eta], n_out=2)


def test_spin_components_vjp():
    a1, a2, t1, t2 = _spins()
    phi12 = RNG.uniform(0.1, 2 * np.pi - 0.1, size=N)
    _check("spin_components", jw.spin_components, R.spin_components,
           [a1, a2, t1, t2, phi12], n_out=6)


def test_orbital_angular_momentum_vjp():
    m1, m2 = _masses()
    f = RNG.uniform(5.0, 200.0, size=N)
    _check("orbital_angular_momentum", jw.orbital_angular_momentum,
           R.orbital_angular_momentum, [m1, m2, f])
