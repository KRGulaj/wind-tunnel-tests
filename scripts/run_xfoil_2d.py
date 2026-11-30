# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Kajetan R. Gulaj
# Created: 2026-11-30
"""Generate 2D XFoil polars, Cp distributions, and sensitivity tables for SD6060.

Run from the repository root:
    python -m scripts.run_xfoil_2d

Inputs:
    input/SD6060-104-88_180.dat  SD6060 contour coordinates (Selig order).
    input/raw_2D_Data.txt        2D SLT wind-tunnel measurements (for exact test angles).

Outputs (written to results/xfoil/):
    sd6060_polar_viscous_fine.csv        Viscous polar, Re=2.006e5, M=0.055, Ncrit=9.0, 0.25 deg.
    sd6060_polar_viscous_exp_alphas.csv  Viscous polar at exact unique test angles.
    sd6060_polar_inviscid_fine.csv       Inviscid polar, M=0.055, 0.25 deg.
    sd6060_polar_inviscid_exp_alphas.csv Inviscid polar at exact unique test angles.
    sd6060_polar_viscous_ncrit7.csv      Viscous polar at Ncrit=7.0 (higher disturbance check).
    sd6060_polar_viscous_ncrit11.csv     Viscous polar at Ncrit=11.0 (lower disturbance check).
    sd6060_cp_viscous.csv                Viscous surface Cp(x/c) at converged test angles.
    sd6060_cp_inviscid.csv               Inviscid surface Cp(x/c) at test angles.
    sd6060_sensitivity.csv               Panel-node and Ncrit sensitivity summary.
    sd6060_summary_metrics.csv           Key aerodynamic characteristics for all main runs.
"""

from __future__ import annotations

import csv
import dataclasses
import logging
import math
from pathlib import Path
from typing import Final

import numpy as np
from numpy.typing import NDArray

from wind_tunnel.geometry.airfoil import read_dat
from wind_tunnel.section.polar import Polar, write_cp_csv, write_csv
from wind_tunnel.section.xfoil_runtime import (
    FlowConditions,
    XfoilSettings,
    run_polar,
    run_polar_and_cp_at_alphas,
)

logger = logging.getLogger("scripts.run_xfoil_2d")

ROOT: Final[Path] = Path(__file__).resolve().parents[1]
AIRFOIL_PATH: Final[Path] = ROOT / "input" / "SD6060-104-88_180.dat"
RAW_2D_PATH: Final[Path] = ROOT / "input" / "raw_2D_Data.txt"
OUT_DIR: Final[Path] = ROOT / "results" / "xfoil"

REYNOLDS: Final[float] = 2.006e5
"""Chord Reynolds number matching Experimental Results section 3.1 [-]."""
MACH: Final[float] = 0.055
"""Free-stream Mach number at U_inf = 19.03 m/s and T = 296.45 K [-]."""
NCRIT_PRIMARY: Final[float] = 9.0
"""Primary e^N transition criterion (free transition, XFoil standard) [-]."""
NCRIT_SENSITIVITY: Final[tuple[float, ...]] = (7.0, 9.0, 11.0)
"""Symmetric Ncrit sensitivity bracket around Ncrit = 9.0 [-]."""
PANEL_NODES_PRIMARY: Final[int] = 200
"""Production panel node count after XFoil repanelling [-]."""
PANEL_SENSITIVITY: Final[tuple[int, ...]] = (120, 160, 200, 260, 320)
"""Panel node counts for grid-independence check [-]."""

LINEAR_ALPHA_MIN_DEG: Final[float] = 1.0
LINEAR_ALPHA_MAX_DEG: Final[float] = 6.0
"""Attached linear range above the low-Re bubble kink for lift slope and mean cm_c/4 [deg]."""

STALL_MIN_DROP: Final[float] = 0.02
STALL_SUSTAIN_POINTS: Final[int] = 3

SETTINGS_PRIMARY: Final[XfoilSettings] = XfoilSettings(
    panel_nodes=PANEL_NODES_PRIMARY,
    max_iter=250,
    alpha_low_deg=-10.0,
    alpha_high_deg=16.0,
    alpha_step_deg=0.25,
    stop_after_failures=8,
)


def read_experimental_alphas(path: Path) -> NDArray[np.float64]:
    """Read unique sorted angles of attack from the SLT 2D raw data file.

    Args:
        path: Path to raw_2D_Data.txt.

    Returns:
        Sorted unique angles of attack [deg].

    Raises:
        ValueError: If the file cannot be parsed or holds no angles.
    """
    lines = path.read_text(encoding="utf-8").splitlines()
    if len(lines) < 3:
        raise ValueError(f"{path}: expected header, units, and data rows")
    headers = [h.strip() for h in lines[0].split("\t")]
    if "Alpha" not in headers:
        raise ValueError(f"{path}: 'Alpha' column not found")
    idx = headers.index("Alpha")
    vals = sorted({float(row.split("\t")[idx]) for row in lines[2:] if row.strip()})
    if not vals:
        raise ValueError(f"{path}: no angle-of-attack rows found")
    return np.array(vals, dtype=np.float64)


def extract_metrics(polar: Polar, label: str) -> dict[str, str]:
    """Compute core aerodynamic characteristics from converged points of a polar.

    Args:
        polar: Section polar.
        label: Run label for the output table.

    Returns:
        Row dict of summary metrics with units in column names.
    """
    c = polar.converged_only()
    lin = (c.alpha_deg >= LINEAR_ALPHA_MIN_DEG) & (c.alpha_deg <= LINEAR_ALPHA_MAX_DEG)
    x_lin = c.alpha_deg[lin]
    y_lin = c.cl[lin]
    slope_deg, intercept = np.polyfit(x_lin, y_lin, 1)
    a0_deg = float(slope_deg)
    a0_rad = a0_deg * 180.0 / math.pi
    y_pred = intercept + slope_deg * x_lin
    ss_res = float(np.sum((y_lin - y_pred) ** 2))
    ss_tot = float(np.sum((y_lin - np.mean(y_lin)) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0.0 else math.nan
    alpha_0l_deg = _zero_lift_angle(c)
    cm_lin = float(np.mean(c.cm[lin]))

    cl_max, alpha_stall, stall_det = _stall_peak(c)
    is_inviscid = polar.info.reynolds == 0.0

    if is_inviscid:
        cd_min = math.nan
        cl_at_cd_min = math.nan
        ld_max = math.nan
        alpha_at_ld_max = math.nan
    else:
        i_cd = int(np.argmin(c.cd))
        cd_min = float(c.cd[i_cd])
        cl_at_cd_min = float(c.cl[i_cd])
        pos = c.cl > 0.0
        ratios = np.where(pos, c.cl / c.cd, -np.inf)
        i_ld = int(np.argmax(ratios))
        ld_max = float(ratios[i_ld])
        alpha_at_ld_max = float(c.alpha_deg[i_ld])

    return {
        "run": label,
        "reynolds": f"{polar.info.reynolds:g}",
        "mach": f"{polar.info.mach:g}",
        "ncrit": f"{polar.info.ncrit:g}",
        "panel_nodes": str(polar.info.panel_nodes),
        "converged": f"{int(polar.converged.sum())}/{polar.converged.size}",
        "a0_per_deg": f"{a0_deg:.6f}",
        "a0_per_rad": f"{a0_rad:.6f}",
        "lift_fit_r2": f"{r2:.6f}",
        "alpha_0l_deg": f"{alpha_0l_deg:.4f}",
        "cl_max": f"{cl_max:.5f}",
        "alpha_stall_deg": f"{alpha_stall:.2f}",
        "stall_detected": str(stall_det),
        "cd_min": f"{cd_min:.6f}" if math.isfinite(cd_min) else "nan",
        "cl_at_cd_min": f"{cl_at_cd_min:.5f}" if math.isfinite(cl_at_cd_min) else "nan",
        "ld_max": f"{ld_max:.3f}" if math.isfinite(ld_max) else "nan",
        "alpha_at_ld_max_deg": (
            f"{alpha_at_ld_max:.2f}" if math.isfinite(alpha_at_ld_max) else "nan"
        ),
        "cm_c4_linear": f"{cm_lin:.5f}",
    }


def _zero_lift_angle(c: Polar) -> float:
    """Linearly interpolate the zero-lift angle alpha_0L [deg] at the cl = 0 crossing."""
    for i in range(c.cl.size - 1):
        c0, c1 = float(c.cl[i]), float(c.cl[i + 1])
        if c0 <= 0.0 <= c1 and c1 > c0:
            a0, a1 = float(c.alpha_deg[i]), float(c.alpha_deg[i + 1])
            return a0 + (-c0) * (a1 - a0) / (c1 - c0)
    return math.nan


def _stall_peak(c: Polar) -> tuple[float, float, bool]:
    """Find cl_max at the first sustained drop in cl for alpha >= 0 deg."""
    m = c.alpha_deg >= 0.0
    alpha = c.alpha_deg[m]
    cl = c.cl[m]
    peak = float(cl[0])
    peak_alpha = float(alpha[0])
    for i in range(1, alpha.size):
        if cl[i] > peak:
            peak = float(cl[i])
            peak_alpha = float(alpha[i])
        elif peak - cl[i] >= STALL_MIN_DROP and bool(
            np.all(cl[i : i + STALL_SUSTAIN_POINTS] <= peak - STALL_MIN_DROP)
        ):
            return peak, peak_alpha, True
    return peak, peak_alpha, False


def _write_table(path: Path, rows: list[dict[str, str]]) -> None:
    """Write a list of dicts to CSV with LF line endings."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    """Run all 2D XFoil simulations and write CSV datasets to results/xfoil/."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    airfoil = read_dat(AIRFOIL_PATH)
    exp_alphas = read_experimental_alphas(RAW_2D_PATH)
    logger.info("Loaded %s (%d points) and %d unique test angles", airfoil.name, airfoil.x.size,
                exp_alphas.size)

    visc_primary = FlowConditions(reynolds=REYNOLDS, mach=MACH, ncrit=NCRIT_PRIMARY)
    inviscid = FlowConditions(reynolds=0.0, mach=MACH, ncrit=0.0)

    # 1. Production viscous & inviscid fine polars
    polar_visc_fine = run_polar(airfoil, visc_primary, SETTINGS_PRIMARY)
    write_csv(polar_visc_fine, OUT_DIR / "sd6060_polar_viscous_fine.csv")

    polar_inv_fine = run_polar(airfoil, inviscid, SETTINGS_PRIMARY)
    write_csv(polar_inv_fine, OUT_DIR / "sd6060_polar_inviscid_fine.csv")

    # 2. Exact experimental angles: polars + surface Cp distributions
    polar_visc_exp, cp_visc = run_polar_and_cp_at_alphas(
        airfoil, visc_primary, SETTINGS_PRIMARY, exp_alphas
    )
    write_csv(polar_visc_exp, OUT_DIR / "sd6060_polar_viscous_exp_alphas.csv")
    write_cp_csv(cp_visc, polar_visc_exp.info, OUT_DIR / "sd6060_cp_viscous.csv")

    polar_inv_exp, cp_inv = run_polar_and_cp_at_alphas(
        airfoil, inviscid, SETTINGS_PRIMARY, exp_alphas
    )
    write_csv(polar_inv_exp, OUT_DIR / "sd6060_polar_inviscid_exp_alphas.csv")
    write_cp_csv(cp_inv, polar_inv_exp.info, OUT_DIR / "sd6060_cp_inviscid.csv")

    # 3. Ncrit sensitivity polars
    ncrit_polars: dict[float, Polar] = {NCRIT_PRIMARY: polar_visc_fine}
    for nc in NCRIT_SENSITIVITY:
        if nc == NCRIT_PRIMARY:
            continue
        cond = FlowConditions(reynolds=REYNOLDS, mach=MACH, ncrit=nc)
        pol = run_polar(airfoil, cond, SETTINGS_PRIMARY)
        ncrit_polars[nc] = pol
        tag = f"{nc:g}".replace(".", "p")
        write_csv(pol, OUT_DIR / f"sd6060_polar_viscous_ncrit{tag}.csv")

    # 4. Panel-count and Ncrit sensitivity summary table
    sens_rows: list[dict[str, str]] = []
    for n_nodes in PANEL_SENSITIVITY:
        if n_nodes == PANEL_NODES_PRIMARY:
            pol = polar_visc_fine
        else:
            s_var = dataclasses.replace(SETTINGS_PRIMARY, panel_nodes=n_nodes)
            pol = run_polar(airfoil, visc_primary, s_var)
        sens_rows.append(extract_metrics(pol, f"panel_{n_nodes}"))
    for nc in NCRIT_SENSITIVITY:
        sens_rows.append(extract_metrics(ncrit_polars[nc], f"ncrit_{nc:g}"))
    _write_table(OUT_DIR / "sd6060_sensitivity.csv", sens_rows)

    # 5. Summary metrics for main runs
    summary_rows = [
        extract_metrics(polar_visc_fine, "viscous_ncrit_9"),
        extract_metrics(ncrit_polars[7.0], "viscous_ncrit_7"),
        extract_metrics(ncrit_polars[11.0], "viscous_ncrit_11"),
        extract_metrics(polar_inv_fine, "inviscid"),
    ]
    _write_table(OUT_DIR / "sd6060_summary_metrics.csv", summary_rows)

    logger.info("Finished writing 2D XFoil CSV datasets to %s", OUT_DIR)


if __name__ == "__main__":
    main()
