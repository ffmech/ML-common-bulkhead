#!/usr/bin/env python3
"""
Surrogate model for fuel temperature (Gaussian process, one model per target).

Train (re-run whenever you add cases):
    python fuel_temp_surrogate.py train --csv cases_sweep/results_fuel_temperature.csv

Predict:
    python fuel_temp_surrogate.py predict --h 381 --q 2500 --u 20
      h = tank height [mm], q = heat flux [W/m2], u = ullage [mm]

Minimum heat flux that keeps the fuel above a target temperature:
    python fuel_temp_surrogate.py minflux --h 381 --u 20 --T -40 --when 1h
      --when 30min or 1h, --T target minimum fuel temperature [deg C],
      --k safety factor in standard deviations (default 2)

Or from Python:
    from fuel_temp_surrogate import predict, min_heat_flux
    predict(381, 2500, 20)
    min_heat_flux(381, 20, T_target_C=-40, when="1h")
"""
import argparse
import warnings
import joblib
import numpy as np
import pandas as pd
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, WhiteKernel, ConstantKernel as C
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

FEATURES   = ["h_tank_mm", "q_flux", "d_ullage_mm"]
TARGETS    = ["Tmin_C_30min", "Tmean_C_30min", "Tmin_C_1h"]   # columns to model
MODEL_FILE = "fuel_temp_model.joblib"
T_LIMIT_C  = -40.0

warnings.filterwarnings("ignore", category=UserWarning)

def make_model():
    kernel = (C(1.0) * RBF(length_scale=[1.0, 1.0, 1.0], length_scale_bounds=(1e-2, 1e2))
              + WhiteKernel(1e-2, (1e-6, 1.0)))
    return make_pipeline(
        StandardScaler(),
        GaussianProcessRegressor(kernel, normalize_y=True,
                                 n_restarts_optimizer=5, random_state=0))

# ------------------------------------------------------------------------------
def train(csv_path, out_file=MODEL_FILE, plot=True):
    df = pd.read_csv(csv_path)
    bundle = {"features": FEATURES, "models": {}, "n_cases": {}, "bounds": {}, "cv": {}}
    cv_tables = {}

    for tgt in TARGETS:
        d = df.dropna(subset=FEATURES + [tgt])
        if len(d) < 10:
            print(f"[!] {tgt}: only {len(d)} cases, skipping")
            continue
        X, y = d[FEATURES].values, d[tgt].values

        # Leave-one-out cross-validation (each case predicted by a model that never saw it)
        mu, sd = np.zeros(len(y)), np.zeros(len(y))
        for i in range(len(y)):
            m = make_model().fit(np.delete(X, i, axis=0), np.delete(y, i))
            mu[i], sd[i] = [v[0] for v in m.predict(X[i:i+1], return_std=True)]
        err = mu - y
        rmse, mae = np.sqrt(np.mean(err**2)), np.mean(np.abs(err))
        cover = np.mean(np.abs(err) <= 1.96 * sd)
        cold = y <= np.quantile(y, 0.25)                    # coldest quarter of cases
        rmse_cold = np.sqrt(np.mean(err[cold]**2))
        print(f"{tgt:14s} n={len(y):3d}  LOO RMSE {rmse:5.2f}  MAE {mae:5.2f}  "
              f"coldest-25% RMSE {rmse_cold:5.2f}  95% interval coverage {cover:4.0%}")

        bundle["models"][tgt] = make_model().fit(X, y)
        bundle["n_cases"][tgt] = len(y)
        bundle["bounds"][tgt] = (X.min(axis=0), X.max(axis=0))
        bundle["cv"][tgt] = dict(rmse=rmse, mae=mae, rmse_cold=rmse_cold, coverage=cover)
        cv_tables[tgt] = pd.DataFrame({"case_id": d.get("case_id", d.index),
                                       "actual": y, "predicted": mu, "sigma": sd})

    joblib.dump(bundle, out_file)
    print(f"[✓] Saved model to {out_file}")

    if plot and cv_tables:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(1, len(cv_tables), figsize=(5 * len(cv_tables), 4.5))
        axes = np.atleast_1d(axes)
        for ax, (tgt, t) in zip(axes, cv_tables.items()):
            ax.errorbar(t.actual, t.predicted, yerr=1.96 * t.sigma, fmt="o", ms=4, alpha=.8)
            lo, hi = t.actual.min(), t.actual.max()
            ax.plot([lo, hi], [lo, hi], "k--", lw=1)
            ax.set(xlabel="CFD [°C]", ylabel="Predicted (LOO) [°C]", title=tgt)
        fig.tight_layout()
        fig.savefig("cv_parity.png", dpi=150)
        print("[✓] Saved cross-validation plot: cv_parity.png")

# ------------------------------------------------------------------------------
def predict(h_tank_mm, q_flux, d_ullage_mm, model_file=MODEL_FILE, verbose=True):
    bundle = joblib.load(model_file)
    x = np.array([[h_tank_mm, q_flux, d_ullage_mm]], dtype=float)
    results = {}
    for tgt, model in bundle["models"].items():
        lo, hi = bundle["bounds"][tgt]
        outside = [f for f, v, a, b in zip(FEATURES, x[0], lo, hi) if v < a or v > b]
        mu, sd = model.predict(x, return_std=True)
        results[tgt] = dict(mean=float(mu[0]), sigma=float(sd[0]), outside_range=outside)
        if verbose:
            line = f"{tgt:14s} {mu[0]:7.2f} °C  ± {1.96*sd[0]:.2f} (95%)"
            if tgt.startswith("Tmin"):
                line += f"   margin to {T_LIMIT_C:.0f} °C: {mu[0]-T_LIMIT_C:+.1f} " \
                        f"(worst case {mu[0]-1.96*sd[0]-T_LIMIT_C:+.1f})"
            print(line)
            if outside:
                print(f"   [!] {', '.join(outside)} outside training range: extrapolating, "
                      f"do not trust this value")
    return results

# ------------------------------------------------------------------------------
def min_heat_flux(h_tank_mm, d_ullage_mm, T_target_C=T_LIMIT_C, when="30min",
                  k=2.0, step=50.0, model_file=MODEL_FILE, verbose=True):
    """Smallest heat flux q [W/m2] for which the minimum fuel temperature at `when`
    ("30min" or "1h") stays >= T_target_C.
      nominal      : predicted mean >= target
      conservative : predicted mean - k*sigma >= target  (accounts for model uncertainty)
    q is rounded UP to a multiple of `step` (your 50 W/m2 grid). Only searches inside
    the training range of q; says so when the answer lies outside it."""
    bundle = joblib.load(model_file)
    tgt = f"Tmin_C_{when}"
    if tgt not in bundle["models"]:
        raise ValueError(f"No model for {tgt}; available: {list(bundle['models'])}")
    model = bundle["models"][tgt]
    lo, hi = bundle["bounds"][tgt]
    q_lo, q_hi = float(lo[1]), float(hi[1])

    warn = [f for f, v, a, b in zip(FEATURES, (h_tank_mm, 0, d_ullage_mm), lo, hi)
            if f != "q_flux" and (v < a or v > b)]
    qs = np.arange(q_lo, q_hi + 1e-9, 1.0)
    X = np.column_stack([np.full_like(qs, h_tank_mm), qs, np.full_like(qs, d_ullage_mm)])
    mu, sd = model.predict(X, return_std=True)
    monotonic = bool(np.all(np.diff(mu) >= -0.05))

    out = {"target": tgt, "T_target_C": T_target_C, "monotonic": monotonic,
           "outside_range": warn}
    for label, kk in (("nominal", 0.0), ("conservative", k)):
        ok = (mu - kk * sd) >= T_target_C
        if ok.all():
            res = {"status": "below_range", "q": None}
        elif not ok[-1]:
            res = {"status": "not_achievable", "q": None}
        else:
            i = int(np.where(~ok)[0].max()) + 1           # first q after the last violation
            q = float(np.ceil(qs[i] / step) * step)
            if q > q_hi:
                res = {"status": "not_achievable", "q": None}
            else:
                j = int(np.argmin(np.abs(qs - q)))
                res = {"status": "ok", "q": q, "T_at_q": float(mu[j]), "sigma_at_q": float(sd[j])}
        out[label] = res

    if verbose:
        print(f"Height {h_tank_mm:g} mm, ullage {d_ullage_mm:g} mm: "
              f"keep min fuel T >= {T_target_C:g} °C at {when}")
        for label, kk in (("nominal", 0.0), ("conservative", k)):
            r = out[label]
            tag = f"{label:12s}" + ("" if kk == 0 else f" (mean - {kk:g} sigma)")
            if r["status"] == "ok":
                print(f"  {tag}: q >= {r['q']:.0f} W/m2   "
                      f"(predicted T {r['T_at_q']:.1f} ± {1.96*r['sigma_at_q']:.1f} °C there)")
            elif r["status"] == "below_range":
                print(f"  {tag}: satisfied even at the lowest flux simulated "
                      f"({q_lo:.0f} W/m2); the minimum lies below the data, cannot say how far")
            else:
                print(f"  {tag}: NOT achievable up to {q_hi:.0f} W/m2 (the highest simulated)")
        if warn:
            print(f"  [!] {', '.join(warn)} outside training range: extrapolating")
        if not monotonic:
            print("  [!] predicted T is not increasing with q here; check this result")
    return out

# ------------------------------------------------------------------------------
if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("--csv", required=True)
    t.add_argument("--out", default=MODEL_FILE)
    p = sub.add_parser("predict")
    p.add_argument("--h", type=float, required=True, help="tank height [mm]")
    p.add_argument("--q", type=float, required=True, help="heat flux [W/m2]")
    p.add_argument("--u", type=float, required=True, help="ullage [mm]")
    p.add_argument("--model", default=MODEL_FILE)
    m = sub.add_parser("minflux")
    m.add_argument("--h", type=float, required=True, help="tank height [mm]")
    m.add_argument("--u", type=float, required=True, help="ullage [mm]")
    m.add_argument("--T", type=float, default=T_LIMIT_C, help="target min fuel T [deg C]")
    m.add_argument("--when", choices=["30min", "1h"], default="30min")
    m.add_argument("--k", type=float, default=2.0, help="safety factor (sigmas)")
    m.add_argument("--model", default=MODEL_FILE)
    a = ap.parse_args()
    if a.cmd == "train":
        train(a.csv, a.out)
    elif a.cmd == "minflux":
        min_heat_flux(a.h, a.u, a.T, a.when, a.k, model_file=a.model)
    else:
        predict(a.h, a.q, a.u, a.model)
