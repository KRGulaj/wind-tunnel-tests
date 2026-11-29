# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Kajetan R. Gulaj
# Created: 2026-11-30
"""Shared test helpers for building analytic NACA four-digit test contours."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from wind_tunnel.geometry.airfoil import Airfoil, from_surfaces


def make_naca4(designation: str, x: NDArray[np.float64]) -> Airfoil:
    """Build a NACA four-digit section from Abbott & von Doenhoff eqs. (6.2) and (6.4).

    Args:
        designation: Four digits: camber [% c], camber position [tenths of c], thickness [% c].
        x: Chord stations from 0 to 1, ascending [chord fraction].

    Returns:
        Closed contour in Selig order named "NACA <designation>".
    """
    m = int(designation[0]) / 100.0
    p = int(designation[1]) / 10.0
    t = int(designation[2:]) / 100.0
    y_t = (t / 0.20) * (
        0.29690 * np.sqrt(x)
        - 0.12600 * x
        - 0.35160 * x**2
        + 0.28430 * x**3
        - 0.10150 * x**4
    )
    if m == 0.0:
        y_c = np.zeros_like(x)
        dyc = np.zeros_like(x)
    else:
        fwd = x <= p
        y_c = np.where(
            fwd,
            m / p**2 * (2.0 * p * x - x**2),
            m / (1.0 - p) ** 2 * ((1.0 - 2.0 * p) + 2.0 * p * x - x**2),
        )
        dyc = np.where(
            fwd,
            2.0 * m / p**2 * (p - x),
            2.0 * m / (1.0 - p) ** 2 * (p - x),
        )
    theta = np.arctan(dyc)
    xu = x - y_t * np.sin(theta)
    yu = y_c + y_t * np.cos(theta)
    xl = x + y_t * np.sin(theta)
    yl = y_c - y_t * np.cos(theta)
    return from_surfaces(f"NACA {designation}", xu, yu, xl, yl)
