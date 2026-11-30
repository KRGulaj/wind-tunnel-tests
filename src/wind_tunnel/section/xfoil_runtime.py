# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Kajetan R. Gulaj
# Created: 2026-11-30
"""XFoil runtime: process setup, one configured session per run, polar and Cp sweeps.

The XFoil Python binding is the patched xfoil-python build from externals/xfoil-python. Its
`XFoil.a(alpha)` returns (cl, cd, cm, cp_min, diverged, rms_bl): `diverged` is True only if the
boundary-layer Newton solve stopped on a NaN, and `rms_bl` is the final RMS residual of that
system. Setting `reynolds = 0.0` switches XFoil to inviscid potential-flow mode (`LVIsc = .false.`).

Every XFoil call in this package goes through this module, so the process setup below always
runs before the binding is imported.
"""

from __future__ import annotations

import contextlib
import ctypes
import logging
import math
import os
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

import numpy as np
from numpy.typing import NDArray

from wind_tunnel.geometry.airfoil import Airfoil
from wind_tunnel.section.polar import CpDistribution, Polar, RunInfo

logger = logging.getLogger(__name__)

MINGW_BIN: Final[Path] = Path(r"C:\msys64\mingw64\bin")
"""MinGW runtime (libgfortran, libgcc_s_seh, libwinpthread, libquadmath) that libxfoil.dll
links against."""

MIN_PANEL_NODES: Final[int] = 40
MAX_PANEL_NODES: Final[int] = 600
"""Upper bound below the XFoil array size IQX = 640 of the vendored build (i_xfoil.f90)."""

_state: dict[str, bool] = {"ready": False}


class XfoilSetupError(RuntimeError):
    """Raised when the XFoil binding cannot be prepared for use."""


@dataclass(frozen=True)
class FlowConditions:
    """Flow condition of a 2D section analysis.

    Use ``reynolds=0.0`` and ``ncrit=0.0`` for an inviscid potential-flow run.

    Attributes:
        reynolds: Chord Reynolds number [-]; 0.0 selects inviscid mode.
        mach: Free-stream Mach number [-].
        ncrit: e^N transition criterion [-]; 0.0 for inviscid mode, > 0 for viscous mode.
    """

    reynolds: float
    mach: float
    ncrit: float

    def __post_init__(self) -> None:
        """Validate physical bounds on the flow condition."""
        if not (math.isfinite(self.reynolds) and self.reynolds >= 0.0):
            raise ValueError(f"reynolds must be finite and >= 0, got {self.reynolds!r}")
        if not (math.isfinite(self.mach) and 0.0 <= self.mach < 1.0):
            raise ValueError(f"mach must be in [0, 1), got {self.mach!r}")
        if self.reynolds == 0.0:
            if not (self.ncrit == 0.0):
                raise ValueError(
                    f"ncrit must be 0.0 for an inviscid run (reynolds=0), got {self.ncrit!r}"
                )
        elif not (math.isfinite(self.ncrit) and self.ncrit > 0.0):
            raise ValueError(f"ncrit must be finite and > 0 for viscous runs, got {self.ncrit!r}")

    @property
    def is_inviscid(self) -> bool:
        """True if the condition selects XFoil's inviscid mode."""
        return self.reynolds == 0.0


@dataclass(frozen=True)
class XfoilSettings:
    """Numerical settings of one XFoil polar sweep.

    Attributes:
        panel_nodes: Number of panel nodes after repanelling [-].
        max_iter: Viscous Newton iteration limit per angle of attack [-].
        alpha_low_deg: Lowest angle of attack of the sweep [deg].
        alpha_high_deg: Highest angle of attack of the sweep [deg].
        alpha_step_deg: Angle-of-attack step [deg].
        stop_after_failures: Consecutive non-converged points that end a sweep leg [-].
    """

    panel_nodes: int
    max_iter: int
    alpha_low_deg: float
    alpha_high_deg: float
    alpha_step_deg: float
    stop_after_failures: int

    def __post_init__(self) -> None:
        """Validate panel count, iteration limit, and sweep range."""
        if not (MIN_PANEL_NODES <= self.panel_nodes <= MAX_PANEL_NODES):
            raise ValueError(
                f"panel_nodes must be in [{MIN_PANEL_NODES}, {MAX_PANEL_NODES}], "
                f"got {self.panel_nodes!r}"
            )
        if not (self.max_iter > 0):
            raise ValueError(f"max_iter must be > 0, got {self.max_iter!r}")
        if not (math.isfinite(self.alpha_low_deg) and math.isfinite(self.alpha_high_deg)
                and self.alpha_low_deg < 0.0 < self.alpha_high_deg):
            raise ValueError(
                "sweep starts at 0 deg, so alpha_low_deg < 0 < alpha_high_deg is required; "
                f"got ({self.alpha_low_deg!r}, {self.alpha_high_deg!r})"
            )
        if not (math.isfinite(self.alpha_step_deg)
                and 0.0 < self.alpha_step_deg <= (self.alpha_high_deg - self.alpha_low_deg) / 2.0):
            raise ValueError(
                f"alpha_step_deg must be > 0 and at most half the sweep range, "
                f"got {self.alpha_step_deg!r}"
            )
        if not (self.stop_after_failures > 0):
            raise ValueError(
                f"stop_after_failures must be > 0, got {self.stop_after_failures!r}"
            )


def ensure_xfoil_ready(mingw_bin: Path = MINGW_BIN) -> None:
    """Prepare the process for the XFoil binding. Safe to call more than once.

    1. Register the MinGW runtime directory with the Windows DLL loader. Since Python 3.8,
       ctypes does not search PATH for the dependencies of a loaded DLL, so the directory must be
       added with `os.add_dll_directory` before `import xfoil`.
    2. Declare `kernel32.FreeLibrary(HMODULE)` with a pointer argument. The binding's
       `XFoil.__del__` calls it without argtypes, ctypes then passes the 64-bit handle as a
       32-bit int, the call fails, and every instance leaks its DLL handle and its temporary DLL
       copy.

    Args:
        mingw_bin: Directory of the MinGW runtime DLLs.

    Raises:
        XfoilSetupError: If the directory does not exist.
    """
    if not mingw_bin.is_dir():
        raise XfoilSetupError(f"MinGW runtime directory not found: {mingw_bin}. libxfoil.dll "
                              "needs its gfortran/gcc runtime DLLs from there.")
    if _state["ready"]:
        return
    os.add_dll_directory(str(mingw_bin))
    ctypes.windll.kernel32.FreeLibrary.argtypes = [ctypes.c_void_p]  # type: ignore[attr-defined,unused-ignore]
    ctypes.windll.kernel32.FreeLibrary.restype = ctypes.c_int  # type: ignore[attr-defined,unused-ignore]
    _state["ready"] = True


@contextlib.contextmanager
def xfoil_session(airfoil: Airfoil, conditions: FlowConditions,
                  settings: XfoilSettings) -> Iterator[Any]:
    """Yield a fresh XFoil instance configured for one run.

    A new instance per run keeps boundary-layer state from one airfoil or condition out of the
    next. The geometry is repanelled with XFoil's `PANE` distribution to `settings.panel_nodes`
    nodes, so the result does not depend on the point spacing of the coordinate file.

    Args:
        airfoil: Section contour, unit chord, Selig order.
        conditions: Reynolds number (0.0 for inviscid), Mach number, Ncrit.
        settings: Panel nodes and iteration limit.

    Yields:
        The configured `xfoil.XFoil` instance.
    """
    ensure_xfoil_ready()
    # Imported here, not at module level: the import must follow ensure_xfoil_ready().
    from xfoil import XFoil
    from xfoil.model import Airfoil as XfoilAirfoil

    xf = XFoil()
    try:
        xf.print = False
        xf.airfoil = XfoilAirfoil(np.array(airfoil.x), np.array(airfoil.y))
        xf.repanel(n_nodes=settings.panel_nodes)
        xf.Re = conditions.reynolds
        xf.M = conditions.mach
        if not conditions.is_inviscid:
            xf.n_crit = conditions.ncrit
        xf.max_iter = settings.max_iter
        yield xf
    finally:
        del xf


def alpha_legs(settings: XfoilSettings) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Angles of the upward and downward sweep legs, both starting at 0 deg.

    Angles are integer multiples of the step, so no rounding drift accumulates.

    Args:
        settings: Sweep range and step.

    Returns:
        (upward leg 0 -> alpha_high, downward leg 0 -> alpha_low) [deg].
    """
    step = settings.alpha_step_deg
    n_up = math.floor(settings.alpha_high_deg / step + 1e-9)
    n_down = math.floor(-settings.alpha_low_deg / step + 1e-9)
    return step * np.arange(n_up + 1, dtype=np.float64), -step * np.arange(n_down + 1,
                                                                           dtype=np.float64)


def run_leg(xf: Any, alphas: NDArray[np.float64], stop_after_failures: int
            ) -> list[tuple[float, float, float, float, float, bool, bool, float]]:
    """Run one leg, one angle at a time, in the given order.

    Each converged point warm-starts the next. After a failed point the boundary layer is reset,
    so one bad solution does not seed the next. The leg ends after `stop_after_failures`
    consecutive failures: past that point the sweep is beyond breakdown.

    Args:
        xf: Configured XFoil instance.
        alphas: Angles in sweep order [deg].
        stop_after_failures: Consecutive failures that end the leg.

    Returns:
        Rows (alpha, cl, cd, cm, cp_min, converged, diverged, rms_bl).
    """
    rows: list[tuple[float, float, float, float, float, bool, bool, float]] = []
    failures = 0
    for alpha in alphas:
        cl, cd, cm, cp_min, diverged, rms_bl = xf.a(float(alpha))
        converged = bool(np.isfinite(cl))
        rows.append((float(alpha), float(cl), float(cd), float(cm), float(cp_min), converged,
                     bool(diverged), float(rms_bl)))
        logger.debug("alpha %.2f: converged=%s cl=%.4f rms_bl=%.3g", alpha, converged, cl, rms_bl)
        if converged:
            failures = 0
            continue
        failures += 1
        xf.reset_bls()
        if failures >= stop_after_failures:
            logger.info("leg stopped at alpha %.2f after %d consecutive failures", alpha, failures)
            break
    return rows


def run_polar(airfoil: Airfoil, conditions: FlowConditions, settings: XfoilSettings) -> Polar:
    """Full polar as two warm-started legs from 0 deg, upward and downward, merged.

    A cold start at a large angle often diverges for several points and can use up the failure
    budget before a convergent point is reached. Starting both legs at 0 deg avoids that, so the
    failure that ends a leg is the real breakdown near stall. Each leg uses its own session, so a
    post-stall excursion on one leg cannot affect the other.

    Args:
        airfoil: Section contour, unit chord, Selig order.
        conditions: Reynolds number (0.0 for inviscid), Mach number, Ncrit.
        settings: Sweep and numerical settings.

    Returns:
        The merged polar, ascending in angle of attack.
    """
    up, down = alpha_legs(settings)
    logger.info("%s: Re=%.4g M=%.3f Ncrit=%.1f nodes=%d", airfoil.name, conditions.reynolds,
                conditions.mach, conditions.ncrit, settings.panel_nodes)
    with xfoil_session(airfoil, conditions, settings) as xf:
        rows_up = run_leg(xf, up, settings.stop_after_failures)
    with xfoil_session(airfoil, conditions, settings) as xf:
        rows_down = run_leg(xf, down, settings.stop_after_failures)[1:]  # 0 deg is in rows_up

    return _build_polar(airfoil, conditions, settings, rows_down + rows_up)


def run_polar_and_cp_at_alphas(
    airfoil: Airfoil,
    conditions: FlowConditions,
    settings: XfoilSettings,
    alphas_deg: NDArray[np.float64],
) -> tuple[Polar, list[CpDistribution]]:
    """Evaluate polar points and surface Cp distributions at specific angles of attack.

    Sweeps upward (alpha >= 0) and downward (alpha <= 0) in two separate sessions anchored at
    0 deg, so every requested angle is warm-started from attached flow.

    Args:
        airfoil: Section contour, unit chord, Selig order.
        conditions: Reynolds number (0.0 for inviscid), Mach number, Ncrit.
        settings: Panel nodes, iteration limit, and failure budget.
        alphas_deg: Unique requested angles of attack [deg], strictly ascending.

    Returns:
        (polar at requested angles, Cp distributions for all converged requested angles).

    Raises:
        ValueError: If `alphas_deg` is empty, non-finite, or not strictly ascending.
    """
    req = np.asarray(alphas_deg, dtype=np.float64)
    if req.ndim != 1 or req.size == 0 or not bool(np.all(np.isfinite(req))):
        raise ValueError("alphas_deg must be a non-empty 1-D array of finite angles")
    if not bool(np.all(np.diff(req) > 0.0)):
        raise ValueError("alphas_deg must be strictly ascending")

    up_targets = req[req >= 0.0]
    down_targets = req[req < 0.0][::-1]

    up_sweep = _densify_leg(up_targets, settings.alpha_step_deg)
    down_sweep = _densify_leg(down_targets, settings.alpha_step_deg)

    rows: list[tuple[float, float, float, float, float, bool, bool, float]] = []
    cps: list[CpDistribution] = []

    if up_targets.size > 0:
        with xfoil_session(airfoil, conditions, settings) as xf:
            r_up, c_up = _run_leg_with_cp(
                xf, up_sweep, set(float(a) for a in up_targets), settings.stop_after_failures
            )
            rows.extend(r_up)
            cps.extend(c_up)

    if down_targets.size > 0:
        with xfoil_session(airfoil, conditions, settings) as xf:
            r_dn, c_dn = _run_leg_with_cp(
                xf, down_sweep, set(float(a) for a in down_targets), settings.stop_after_failures
            )
            rows.extend(r_dn)
            cps.extend(c_dn)

    cps.sort(key=lambda d: d.alpha_deg)
    return _build_polar(airfoil, conditions, settings, rows), cps


def _densify_leg(targets: NDArray[np.float64], max_step: float) -> NDArray[np.float64]:
    """Build a sweep starting at 0 deg that hits every target with steps <= max_step."""
    if targets.size == 0:
        return np.array([], dtype=np.float64)
    pts: list[float] = [0.0]
    for target in targets:
        t = float(target)
        prev = pts[-1]
        gap = abs(t - prev)
        if gap <= 1e-12:
            continue
        n_sub = max(1, math.ceil(gap / max_step - 1e-9))
        for k in range(1, n_sub):
            pts.append(prev + (t - prev) * (k / n_sub))
        pts.append(t)
    return np.array(pts, dtype=np.float64)


def _run_leg_with_cp(
    xf: Any,
    alphas: NDArray[np.float64],
    keep: set[float],
    stop_after_failures: int,
) -> tuple[list[tuple[float, float, float, float, float, bool, bool, float]], list[CpDistribution]]:
    """Run one sweep leg, recording polar rows and Cp distributions for angles in `keep`."""
    rows: list[tuple[float, float, float, float, float, bool, bool, float]] = []
    cps: list[CpDistribution] = []
    failures = 0
    for alpha in alphas:
        a = float(alpha)
        cl, cd, cm, cp_min, diverged, rms_bl = xf.a(a)
        converged = bool(np.isfinite(cl))
        if a in keep:
            rows.append((a, float(cl), float(cd), float(cm), float(cp_min), converged,
                         bool(diverged), float(rms_bl)))
            if converged:
                x_raw, y_raw, cp_raw = xf.get_cp_distribution()
                x_arr = np.asarray(x_raw, dtype=np.float64)
                y_arr = np.asarray(y_raw, dtype=np.float64)
                cp_arr = np.asarray(cp_raw, dtype=np.float64)
                i_le = int(np.argmin(x_arr))
                surface = tuple("upper" if idx <= i_le else "lower" for idx in range(x_arr.size))
                cps.append(CpDistribution(alpha_deg=a, x_c=x_arr, y_c=y_arr, cp=cp_arr,
                                          surface=surface))
        if converged:
            failures = 0
            continue
        failures += 1
        xf.reset_bls()
        if failures >= stop_after_failures:
            logger.info("leg stopped at alpha %.2f after %d consecutive failures", a, failures)
            break
    return rows, cps


def _build_polar(
    airfoil: Airfoil,
    conditions: FlowConditions,
    settings: XfoilSettings,
    rows: list[tuple[float, float, float, float, float, bool, bool, float]],
) -> Polar:
    """Sort rows by ascending angle of attack and assemble a Polar."""
    ordered = sorted(rows, key=lambda r: r[0])
    cols = list(zip(*ordered, strict=True))
    info = RunInfo(airfoil=airfoil.name, reynolds=conditions.reynolds, mach=conditions.mach,
                   ncrit=conditions.ncrit, panel_nodes=settings.panel_nodes)
    return Polar(
        info=info,
        alpha_deg=np.array(cols[0], dtype=np.float64),
        cl=np.array(cols[1], dtype=np.float64),
        cd=np.array(cols[2], dtype=np.float64),
        cm=np.array(cols[3], dtype=np.float64),
        cp_min=np.array(cols[4], dtype=np.float64),
        converged=np.array(cols[5], dtype=np.bool_),
        diverged=np.array(cols[6], dtype=np.bool_),
        rms_bl=np.array(cols[7], dtype=np.float64),
    )
