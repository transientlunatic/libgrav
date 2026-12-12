"""Shared test fixtures for the libgrav Python binding tests."""

from __future__ import annotations

import numpy as np

from libgrav.constants import MSUN as MSUN_KG


def sol(m):
    """Return mass m (solar masses) as a plain SI float array (kg)."""
    return np.atleast_1d(np.float64(m * MSUN_KG))
