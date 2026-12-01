#!/usr/bin/env python3
import os
import re
import shutil
import numpy as np
import pandas as pd
from scipy.stats import qmc

# ==============================================================================
# 1. CONFIGURATION & DISCRETE PARAMETER LEVELS
# ==============================================================================
N_CASES = 40
TEMPLATE_DIR = "template_heat"   # Clean base OpenFOAM case
OUTPUT_ROOT = "cases_sweep"      # Output directory

# Fixed geometry (must match blockMeshDict / topoSetDict)
T_WALL = 0.00635      # wall thickness [m]
W_TOTAL = 0.2032      # full tank width [m]

# Mesh: target cell size [m]. 2.54e-3 = coarse/fast, 1.27e-3 = fine (~4x cells)
DX_TARGET = 2.54e-3

# Discrete levels (human-friendly units)
h_tank_mm   = np.round(np.arange(254.0, 508.0 + 1e-9, 25.4), 1)   # 11 levels
q_flux      = np.arange(50.0, 5000.0 + 1e-9, 50.0)                # 100 levels
d_ullage_mm = np.arange(5.0, 40.0 + 1e-9, 5.0)                    # 8 levels

LEVELS = [h_tank_mm, q_flux, d_ullage_mm]
n_levels = [len(l) for l in LEVELS]
total_combos = int(np.prod(n_levels))
print(f"[*] Discrete grid: {n_levels} levels -> {total_combos} possible combinations")

if N_CASES > total_combos:
    raise ValueError("N_CASES exceeds the number of unique combinations.")

# ==============================================================================
# 2. LATIN HYPERCUBE SAMPLING SNAPPED TO DISCRETE LEVELS
# ==============================================================================
def draw_discrete_lhs(n_cases, seed):
    sampler = qmc.LatinHypercube(d=3, seed=seed)
    u = sampler.random(n=n_cases)
    idx = np.floor(u * np.array(n_levels)).astype(int)
    return np.clip(idx, 0, np.array(n_levels) - 1)

seed = 42
while True:
    idx = draw_discrete_lhs(N_CASES, seed)
    if len({tuple(r) for r in idx}) == N_CASES:
        break
    seed += 1
print(f"[*] Using LHS seed {seed} (all {N_CASES} cases unique)")

df_cases = pd.DataFrame({
    "h_tank_mm":   h_tank_mm[idx[:, 0]],
    "q_flux":      q_flux[idx[:, 1]],
    "d_ullage_mm": d_ullage_mm[idx[:, 2]],
})
df_cases.index.name = "case_id"

# SI units for OpenFOAM
df_cases["h_tank"]   = df_cases["h_tank_mm"] / 1e3     # m
df_cases["d_ullage"] = df_cases["d_ullage_mm"] / 1e3   # m

# ==============================================================================
# 3. MESH CELL COUNTS (constant cell size, aligned with region boundaries)
# ==============================================================================
def ncells(length, dx=DX_TARGET, nmin=2):
    return max(nmin, int(np.ceil(length / dx - 1e-9)))

df_cases["nx_wall"]   = ncells(T_WALL)
df_cases["nx_fluid"]  = ncells(W_TOTAL - 2 * T_WALL)
df_cases["ny_wall"]   = ncells(T_WALL)
df_cases["ny_fuel"]   = [ncells(H - d - 2 * T_WALL)
                         for H, d in zip(df_cases["h_tank"], df_cases["d_ullage"])]
df_cases["ny_ullage"] = [ncells(d, nmin=4) for d in df_cases["d_ullage"]]

# Total 2D cell count: columns (wall + fluid + wall) x rows (wall + fuel + ullage + wall)
df_cases["n_cells_total"] = (
    (2 * df_cases["nx_wall"] + df_cases["nx_fluid"])
    * (2 * df_cases["ny_wall"] + df_cases["ny_fuel"] + df_cases["ny_ullage"])
)

os.makedirs(OUTPUT_ROOT, exist_ok=True)
csv_path = os.path.join(OUTPUT_ROOT, "dataset_design_matrix_40.csv")
df_cases.to_csv(csv_path)
print(f"[✓] Saved DOE design table: {csv_path}")
print(f"[*] Cells per case: min {df_cases['n_cells_total'].min()}, "
      f"max {df_cases['n_cells_total'].max()}")

# ==============================================================================
# 4. TEMPLATE FILE REPLACEMENT HELPER
# ==============================================================================
def replace_placeholders(filepath, mapping):
    with open(filepath, "r") as f:
        content = f.read()
    for token, val in mapping.items():
        content = content.replace(token, str(val))
    with open(filepath, "w") as f:
        f.write(content)

    leftover = re.findall(r"__[A-Z_]+__", content)
    if leftover:
        print(f"[!] Unreplaced placeholders in {filepath}: {set(leftover)}")

# ==============================================================================
# 5. CASE DIRECTORY GENERATOR
# ==============================================================================
print(f"[*] Generating {N_CASES} OpenFOAM directories...")

if not os.path.isdir(TEMPLATE_DIR):
    raise FileNotFoundError(f"Template directory '{TEMPLATE_DIR}' not found.")

for case_idx, row in df_cases.iterrows():
    case_name = f"case_{int(case_idx):03d}"
    case_path = os.path.join(OUTPUT_ROOT, case_name)

    if os.path.exists(case_path):
        shutil.rmtree(case_path)
    shutil.copytree(TEMPLATE_DIR, case_path)

    replacements = {
        "__TANK_HEIGHT__": f"{row['h_tank']:.6f}",     # m
        "__ULLAGE_DIST__": f"{row['d_ullage']:.6f}",   # m
        "__HEAT_FLUX__":   f"{row['q_flux']:.2f}",     # W/m2
        "__NX_WALL__":     int(row["nx_wall"]),
        "__NX_FLUID__":    int(row["nx_fluid"]),
        "__NY_WALL__":     int(row["ny_wall"]),
        "__NY_FUEL__":     int(row["ny_fuel"]),
        "__NY_ULLAGE__":   int(row["ny_ullage"]),
    }

    target_files = [
        os.path.join(case_path, "system", "blockMeshDict"),
        os.path.join(case_path, "system", "topoSetDict"),
        os.path.join(case_path, "0.orig", "tankWall", "T"),
        os.path.join(case_path, "0", "tankWall", "T"),
    ]
    for f_path in target_files:
        if os.path.isfile(f_path):
            replace_placeholders(f_path, replacements)

    if (case_idx + 1) % 10 == 0 or case_idx == N_CASES - 1:
        print(f"    - Generated {case_idx + 1}/{N_CASES} cases...")

print(f"\n[✓] All {N_CASES} simulation cases created successfully.")