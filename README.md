<!--
SPDX-License-Identifier: GPL-3.0-or-later
Copyright (C) 2026 Kajetan R. Gulaj
Created: 2026-12-01
-->

# Low-Speed Wind Tunnel Test (AE2130-II) — 2D XFoil Simulations

This repository computes 2D XFoil aerodynamic data for the SD6060 airfoil.
It supports Group 7 of the TU Delft AE2130-II Low-Speed Wind Tunnel Test.
The code runs viscous and inviscid panel simulations at the wind-tunnel test condition.
It exports CSV datasets for direct comparison against experimental pressure and force data.

## Simulation Conditions

The primary 2D simulation matches the measured flow condition in the Small Low Turbulence (SLT) wind tunnel:

- **Airfoil**: `SD6060-104-88_180` (`input/SD6060-104-88_180.dat`, chord $c = 0.160\text{ m}$).
- **Reynolds number**: $\text{Re} = 2.006 \times 10^5$ (viscous) and $\text{Re} = 0$ (inviscid).
- **Mach number**: $M = 0.055$.
- **Transition**: Free transition with primary $N_{\text{crit}} = 9.0$.
- **Sensitivity checks**: $N_{\text{crit}} \in \{7.0, 9.0, 11.0\}$ and panel counts $N \in \{120, 160, 200, 260, 320\}$.
- **Production discretization**: 200 panel nodes via XFoil repanelling (`PANE`), maximum 250 viscous iterations per angle.

## Setup

### 1. Create the Conda Environment

Run the following command from the repository root:

```powershell
& "C:\ProgramData\miniforge3\Scripts\conda.exe" env create -f environment.yml
```

Install the local `wind_tunnel` package in editable mode:

```powershell
& "$env:USERPROFILE\.conda\envs\wind_tunnel\python.exe" -m pip install -e . --no-deps --no-build-isolation
```


### 2. Build XFoil

The Python binding builds from the vendored source in `externals/xfoil-python`.
This source comes from [DARcorporation/xfoil-python](https://github.com/DARcorporation/xfoil-python) (commit `0a8c2fc`, GPL-3.0) with local Windows build and diagnostic patches.
XFoil uses Fortran 90, so the build requires `gfortran` and CMake.

Prerequisites on Windows:

- MSYS2 at `C:\msys64` with MinGW Fortran and Make (`pacman -S mingw-w64-x86_64-gcc-fortran mingw-w64-x86_64-make`).
- CMake at `C:\Program Files\CMake`.

Build and install the binding from PowerShell at the repository root:

```powershell
$env:Path = "C:\msys64\mingw64\bin;C:\Program Files\CMake\bin;" + $env:Path
$py = "$env:USERPROFILE\.conda\envs\wind_tunnel\python.exe"
& $py -m pip install --no-build-isolation --no-deps .\externals\xfoil-python
```

Local patches in `externals/xfoil-python`:

| File | Change | Reason |
|---|---|---|
| `pyproject.toml` | Use `setuptools` build backend instead of `scikit-build` | Visual Studio has no Fortran compiler |
| `setup.py` | Select CMake generator `MinGW Makefiles` on Windows | Build with MSYS2 `gfortran` |
| `src/api.f90`, `xfoil/xfoil.py` | Return `diverged` and `rms_bl` from `alfa_` and `XFoil.a()` | Separate non-convergence from boundary-layer NaN divergence |

Runtime note: `wind_tunnel.section.xfoil_runtime` registers `C:\msys64\mingw64\bin` with `os.add_dll_directory` before importing `xfoil`.
It also sets `ctypes.c_void_p` on `kernel32.FreeLibrary` so temporary DLL handles release cleanly on 64-bit Windows.

## How to Run

Run the full 2D XFoil simulation suite from the repository root.

In PowerShell:

```powershell
& "$env:USERPROFILE\.conda\envs\wind_tunnel\python.exe" -m scripts.run_xfoil_2d
```

In Git Bash:

```bash
"$USERPROFILE/.conda/envs/wind_tunnel/python.exe" -m scripts.run_xfoil_2d
```

The script reads `input/SD6060-104-88_180.dat` and the unique test angles from `input/raw_2D_Data.txt`.
It writes all CSV datasets to `results/xfoil/`.

## Output CSV Files

Polar and $C_p$ files start with five `#` metadata lines (`airfoil`, `reynolds`, `mach`, `ncrit`, `panel_nodes`).
In pandas, load any of these files with `pandas.read_csv(path, comment="#")`.

| File in `results/xfoil/` | Description |
|---|---|
| `sd6060_polar_viscous_fine.csv` | Viscous polar, $\alpha \in [-10^\circ, 16^\circ]$, $0.25^\circ$ step, $N_{\text{crit}} = 9.0$ |
| `sd6060_polar_viscous_exp_alphas.csv` | Viscous polar at the 34 unique wind-tunnel test angles |
| `sd6060_polar_inviscid_fine.csv` | Inviscid polar, $\alpha \in [-10^\circ, 16^\circ]$, $0.25^\circ$ step |
| `sd6060_polar_inviscid_exp_alphas.csv` | Inviscid polar at the 34 unique wind-tunnel test angles |
| `sd6060_polar_viscous_ncrit7.csv` | Viscous polar at $N_{\text{crit}} = 7.0$ |
| `sd6060_polar_viscous_ncrit11.csv` | Viscous polar at $N_{\text{crit}} = 11.0$ |
| `sd6060_cp_viscous.csv` | Viscous surface $C_p(x/c)$ at all converged test angles |
| `sd6060_cp_inviscid.csv` | Inviscid surface $C_p(x/c)$ at all 34 test angles |
| `sd6060_sensitivity.csv` | Panel-count and $N_{\text{crit}}$ sensitivity summary |
| `sd6060_summary_metrics.csv` | Aerodynamic summary metrics ($c_{l,\alpha}$, $\alpha_{0L}$, $c_{l,\max}$, $c_{d,\min}$, $(c_l/c_d)_{\max}$, $c_{m,c/4}$) |

### Column Definitions

- **Polar CSVs**: `alpha_deg`, `cl`, `cd`, `cm`, `cp_min`, `converged`, `diverged`, `rms_bl`. Non-converged angles keep `NaN` values so convergence records stay explicit.
- **$C_p$ CSVs**: `alpha_deg`, `surface` (`upper` or `lower`), `x_c`, `y_c`, `cp`.

## Verification

Run the test suite and strict type checker from the repository root:

```powershell
& "$env:USERPROFILE\.conda\envs\wind_tunnel\python.exe" -m pytest
& "$env:USERPROFILE\.conda\envs\wind_tunnel\python.exe" -m mypy
```

Both commands must pass with zero errors.

## Repository Layout

```text
externals/xfoil-python/  Vendored XFoil Fortran/Python binding (GPL-3.0)
input/                   SD6060 coordinates and raw SLT 2D wind-tunnel data
results/xfoil/           Generated CSV polars, Cp tables, and sensitivity summaries
scripts/                 Runnable simulation entry points
src/wind_tunnel/
  geometry/              Airfoil contour container and .dat file I/O
  section/               XFoil runtime wrapper and polar/Cp CSV I/O
tests/                   Unit tests mirroring src/wind_tunnel/
```

## License

This project uses the GNU General Public License v3.0 or later ([LICENSE](LICENSE)).
The vendored source in `externals/xfoil-python/` keeps its own GPL-3.0 license.
