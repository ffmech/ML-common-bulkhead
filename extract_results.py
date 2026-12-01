#!/usr/bin/env python3
"""
Extract fuel-region results from the OpenFOAM sweep:
  - minimum fuel temperature at 30 min and 1 h
  - volume fraction of fuel colder than -30 C at those times
  - volume-weighted mean fuel temperature (extra, cheap)
Merges them with the design matrix and writes one CSV for ML training.
"""
import glob
import gzip
import os
import re
import numpy as np
import pandas as pd

# ==============================================================================
# CONFIGURATION
# ==============================================================================
SWEEP_DIR   = "cases_sweep"
DESIGN_CSV  = os.path.join(SWEEP_DIR, "dataset_design_matrix_40.csv")  # change to your CSV name
OUT_CSV     = os.path.join(SWEEP_DIR, "results_fuel_temperature.csv")
REGION      = "fluid_fuel"
FIELD       = "T"
TIMES_S     = {"30min": 1800.0, "1h": 3600.0}   # simulation times [s]
T_THRESH_C  = -30.0                              # fraction-below threshold [deg C]
T_LIMIT_C   = -40.0                              # safety limit for the margin column
FIELD_UNIT  = "K"                                # units of T in the case: "K" or "C"

def to_celsius(arr):
    return arr - 273.15 if FIELD_UNIT.upper() == "K" else arr

# ==============================================================================
# OPENFOAM ASCII FIELD READER
# ==============================================================================
def read_internal_field(path):
    """Return a float array (nonuniform) or a single float (uniform)."""
    opener = gzip.open if path.endswith(".gz") else open
    with opener(path, "rt") as f:
        text = f.read()

    if re.search(r"format\s+binary", text):
        raise ValueError(f"{path} is binary; set 'writeFormat ascii;' in controlDict")

    m = re.search(r"internalField\s+uniform\s+([^;]+);", text)
    if m:
        return float(m.group(1))

    m = re.search(r"internalField\s+nonuniform\s+List<scalar>\s*(\d+)\s*\(", text)
    if not m:
        raise ValueError(f"Could not parse internalField in {path}")
    n = int(m.group(1))
    body = text[m.end():].split(")", 1)[0]
    vals = np.array(body.split(), dtype=float)
    if len(vals) != n:
        raise ValueError(f"{path}: expected {n} values, found {len(vals)}")
    return vals

def find_field_file(case_dir, time_s, region, field):
    """Locate <time>/<region>/<field>, matching the time numerically."""
    for d in os.listdir(case_dir):
        try:
            t = float(d)
        except ValueError:
            continue
        if abs(t - time_s) < 1e-6:
            for ext in ("", ".gz"):
                p = os.path.join(case_dir, d, region, field + ext)
                if os.path.isfile(p):
                    return p
    return None

# ==============================================================================
# PER-CASE EXTRACTION
# ==============================================================================
def extract_case(case_dir):
    out = {}
    for label, t_s in TIMES_S.items():
        keys = [f"Tmin_C_{label}", f"frac_below_{abs(int(T_THRESH_C))}C_{label}",
                f"Tmean_C_{label}"]
        tpath = find_field_file(case_dir, t_s, REGION, FIELD)
        if tpath is None:
            print(f"    [!] {os.path.basename(case_dir)}: no {FIELD} at t={t_s:.0f}s")
            out.update({k: np.nan for k in keys})
            continue

        T = read_internal_field(tpath)
        if np.isscalar(T):                       # uniform field
            Tc = to_celsius(np.array([T]))
            w = np.array([1.0])
        else:
            Tc = to_celsius(T)
            w = np.ones_like(Tc)
            # Use real cell volumes if writeCellVolumes was run, else equal weights
            # (valid here: the fuel block has uniform grading -> equal cell sizes).
            vpath = find_field_file(case_dir, t_s, REGION, "V")
            if vpath:
                V = read_internal_field(vpath)
                if not np.isscalar(V) and len(V) == len(Tc):
                    w = V
                else:
                    print(f"    [!] V size mismatch in {vpath}; using equal weights")

        out[keys[0]] = float(Tc.min())
        out[keys[1]] = float(w[Tc < T_THRESH_C].sum() / w.sum())
        out[keys[2]] = float(np.average(Tc, weights=w))
    return out

# ==============================================================================
# MAIN
# ==============================================================================
def main():
    design = pd.read_csv(DESIGN_CSV, index_col="case_id")
    rows = {}
    for case_dir in sorted(glob.glob(os.path.join(SWEEP_DIR, "case_*"))):
        if not os.path.isdir(case_dir):
            continue
        cid = int(os.path.basename(case_dir).split("_")[1])
        try:
            rows[cid] = extract_case(case_dir)
        except Exception as e:
            print(f"    [✗] case_{cid:03d}: {e}")
        rows.setdefault(cid, {})
        rows[cid]["completed"] = os.path.isfile(os.path.join(case_dir, "DONE"))

    res = pd.DataFrame.from_dict(rows, orient="index")
    res.index.name = "case_id"

    for label in TIMES_S:
        res[f"margin_C_{label}"] = res[f"Tmin_C_{label}"] - T_LIMIT_C   # <0 = limit crossed

    df = design.join(res, how="left")
    df.to_csv(OUT_CSV)
    print(f"[✓] Saved {len(df)} cases to {OUT_CSV}")
    print(f"    Cases with data at all times: "
          f"{int(df[[f'Tmin_C_{l}' for l in TIMES_S]].notna().all(axis=1).sum())}")
    print(df.filter(like="Tmin_C").describe().round(2))

if __name__ == "__main__":
    main()
