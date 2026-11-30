# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Kajetan R. Gulaj
# Created: 2026-12-01

SD6060 2D XFOIL results (Re = 2.006e5, M = 0.055, 200 nodes, free transition).
Polar and Cp CSVs start with 5 '#' metadata lines: use pandas.read_csv(file, comment="#").

Format:
- Polar CSVs: alpha_deg, cl, cd, cm, cp_min, converged, diverged, rms_bl
  Non-converged angles have converged=False and NaN values; filter converged==True before plotting.
- Cp CSVs: alpha_deg, surface (upper/lower), x_c, y_c, cp
  Includes converged angles only.

Convergence notes (sweeps stop after 8 consecutive failures):
- inviscid_fine: 105/105 converged [-10.0, 16.0] deg.
- inviscid_exp_alphas / cp_inviscid: 34/34 converged [-10.0, 15.0] deg.
- viscous_fine (Ncrit=9): 82/104 converged [-7.75, 14.75] deg; gaps at -4.75, -4.25, 14.5; fails below -5.75 (except -6.25, -7.75) and above 14.75.
- viscous_exp_alphas / cp_viscous (Ncrit=9): 28/34 test angles converged [-7.32, 14.0] deg; missing/failed: -10.0, -9.0, -7.0, -6.0, 14.5, 15.0.
- viscous_ncrit7: 92/100 converged [-6.75, 16.0] deg; fails below -6.75.
- viscous_ncrit11: 66/83 converged [-5.0, 11.5] deg; gap at -1.75; fails below -5.0 and above 11.5.

Notes:
- Inviscid runs have cd = 0 and no stall.
- XFOIL is steady 2D and does not model experimental stall hysteresis.
