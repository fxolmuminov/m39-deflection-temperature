"""Temperature correction of lever-arm deflections and comparison of type A/B mixtures.

Reproduces every number, table and figure of the paper
"Statistical Modelling and Cross-Validation of the Temperature Dependence of
Asphalt Pavement Deflection in a Hot Climate".

Usage:  python deflection_analysis.py            (writes results/ and figures/)
Requires: numpy, pandas, scipy, matplotlib
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
DATA, RES, FIG = ROOT / "data", ROOT / "results", ROOT / "figures"
RES.mkdir(exist_ok=True); FIG.mkdir(exist_ok=True)
SEED = 20261229
P_MPA, D_MM, MU = 0.6, 360.0, 0.3          # tyre pressure, contact diameter, Poisson's ratio
K_E = P_MPA * D_MM * (1 - MU ** 2)          # E = K_E / l  (E in MPa, l in mm)
T_REF = 20.0
L_ALLOW = {10000: 0.69, 5000: 0.73, 2000: 0.78, 1000: 0.85}   # mm, capital pavement


def ols(X, y):
    b, *_ = np.linalg.lstsq(X, y, rcond=None)
    r = y - X @ b
    s2 = r @ r / (len(y) - X.shape[1])
    return b, s2 * np.linalg.inv(X.T @ X), r, s2


def loo_rmse(X, y, log=True):
    """Leave-one-out RMSE of deflection in mm (exact hat-matrix shortcut)."""
    b, _, r, _ = ols(X, y)
    h = np.diag(X @ np.linalg.inv(X.T @ X) @ X.T)
    pred = y - r / (1 - h)
    obs = np.exp(y) if log else y
    prd = np.exp(pred) if log else pred
    return float(np.sqrt(np.mean((obs - prd) ** 2)))


# ---------- 1. input and checks ----------
df = pd.read_csv(DATA / "field_deflections_M39.csv")
df["l_check"] = (df.l1_mm - df.l2_mm).round(2)
df["E_MPa"] = K_E / df.deflection_mm
checks = {
    "readings_where_l1_minus_l2_differs": df.loc[df.l_check != df.deflection_mm, "no"].tolist(),
    "max_rel_diff_reported_vs_recomputed_E_pct": round(float((abs(df.E_reported_MPa - df.E_MPa) / df.E_MPa * 100).max()), 2),
}
T = df.surface_temp_C.values.astype(float)
S = (df.series.values == 2).astype(float)
l = df.deflection_mm.values
y = np.log(l)
n = len(y)

# ---------- 2-3. candidate models (all compared on the deflection scale) ----------
designs = {
    "M1": (np.c_[np.ones(n), T], True),
    "M2L": (np.c_[np.ones(n), T, S], False),
    "M2": (np.c_[np.ones(n), T, S], True),
    "M3L": (np.c_[np.ones(n), T, S, T * S], False),
    "M3": (np.c_[np.ones(n), T, S, T * S], True),
}
models = {}
for name, (X, log) in designs.items():
    yy = y if log else l
    b, cov, r, s2 = ols(X, yy)
    k = X.shape[1]
    fit = np.exp(yy - r) if log else yy - r
    sig2 = (r @ r) / n
    # Gaussian log-likelihood of the deflections; the Jacobian term makes log models comparable
    ll = -n / 2 * (np.log(2 * np.pi * sig2) + 1) - (np.sum(y) if log else 0.0)
    se = np.sqrt(np.diag(cov))
    models[name] = dict(
        k=k, R2_deflection=round(float(1 - np.sum((l - fit) ** 2) / np.sum((l - l.mean()) ** 2)), 3),
        AIC_deflection=round(float(-2 * ll + 2 * (k + 1)), 1),
        RMSE_mm=round(float(np.sqrt(np.mean((l - fit) ** 2))), 4),
        loo_rmse_mm=round(loo_rmse(X, yy, log), 4),
        p_values=[float(2 * stats.t.sf(abs(bi / si), n - k)) for bi, si in zip(b, se)])
pd.DataFrame(models).T.to_csv(RES / "table1_model_comparison.csv")

# ---------- 4-5. per-series parameters with t and bootstrap CIs ----------
rng = np.random.default_rng(SEED)
series = {}
for s in (1, 2):
    g = df[df.series == s]
    Ts, ys = g.surface_temp_C.values.astype(float), np.log(g.deflection_mm.values)
    X = np.c_[np.ones(len(Ts)), Ts]
    b, cov, r, s2 = ols(X, ys)
    tq = stats.t.ppf(0.975, len(Ts) - 2)
    boot, bootE, bootT = [], [], []
    for _ in range(10000):
        ii = rng.integers(0, len(Ts), len(Ts))
        if np.ptp(Ts[ii]) > 0:
            sl, ic = np.polyfit(Ts[ii], ys[ii], 1)
            boot.append(sl)
            bootE.append(np.mean(K_E / (g.deflection_mm.values * np.exp(-sl * (Ts - T_REF)))))
            bootT.append((np.log(0.69) - ic) / sl)
    beta = b[1]
    # readings needed for a 95 % interval of beta within +-20 % / +-10 % (same scatter and temperature spread)
    need = {}
    for rel in (0.2, 0.1):
        m = 4
        while stats.t.ppf(0.975, m - 2) * np.sqrt(s2) / (np.sqrt(m - 1) * np.std(Ts, ddof=1)) > rel * beta:
            m += 1
        need[f"pm{int(rel * 100)}pct"] = m
    l20 = g.deflection_mm.values * np.exp(-beta * (Ts - T_REF))
    E20 = K_E / l20
    t_cross = {f"{v}": (np.log(v) - b[0]) / beta for v in L_ALLOW.values()}
    series[s] = dict(
        n=len(Ts), T_range=[float(Ts.min()), float(Ts.max())], a_ln=round(float(b[0]), 3), exp_a_mm=round(float(np.exp(b[0])), 3),
        beta=round(float(beta), 5),
        beta_ci_t=[round(float(beta - tq * np.sqrt(cov[1, 1])), 4), round(float(beta + tq * np.sqrt(cov[1, 1])), 4)],
        beta_ci_boot=[round(float(x), 4) for x in np.percentile(boot, [2.5, 97.5])],
        increase_pct_per_10C=round(float((np.exp(10 * beta) - 1) * 100), 1),
        r2_log=round(float(1 - (r @ r) / ((ys - ys.mean()) @ (ys - ys.mean()))), 2),
        l20_mean_sd=[round(float(l20.mean()), 3), round(float(l20.std(ddof=1)), 3)],
        E20_mean_sd=[round(float(E20.mean())), round(float(E20.std(ddof=1)))],
        E20_mean_ci_boot=[round(float(x)) for x in np.percentile(bootE, [2.5, 97.5])],
        T_at_069mm_ci_boot=[round(float(x), 1) for x in np.percentile(bootT, [2.5, 97.5])],
        readings_needed=need,
        E20_over_E50=round(float(np.exp(30 * beta)), 2),
        K_T_60C=round(float(np.exp(-beta * 40)), 2), K_T_70C=round(float(np.exp(-beta * 50)), 2),
        # temperature at which l reaches l_r; reported only inside the measured range
        T_reaching_limit_C={k: (round(float(v), 1) if v <= Ts.max() else None) for k, v in t_cross.items()},
    )
pd.DataFrame(series).to_csv(RES / "table2_series_parameters.csv")
beta_pooled = float(ols(designs["M2"][0], y)[0][1])

# ---------- 7. sensitivity: point 17 recorded as 0.70 mm ----------
g2 = df[df.series == 2].copy()
g2.loc[g2.no == 17, "deflection_mm"] = 0.70
b17 = np.polyfit(g2.surface_temp_C.values.astype(float), np.log(g2.deflection_mm.values), 1)[0]

# ---------- LTPP comparison (wheel path) ----------
ltpp = {}
for t_cm in (8, 10, 12, 15, 18):
    alpha = 3.67e-4 * (t_cm / 2.54) ** 1.4635          # log10 per degF
    k_c = alpha * np.log(10) * 1.8                     # ln per degC
    ltpp[t_cm] = round(float((np.exp(10 * k_c) - 1) * 100), 1)

# ---------- laboratory and cost ----------
lab = pd.read_csv(DATA / "lab_mixtures_A_B.csv").set_index("property")
lab["A_vs_B_pct"] = ((lab.type_A - lab.type_B) / lab.type_B * 100).round(1)
ratios = {m: dict(R20_R50=round(lab.loc["R20_MPa", m] / lab.loc["R50_MPa", m], 2),
                  R0_R50=round(lab.loc["R0_MPa", m] / lab.loc["R50_MPa", m], 2)) for m in ("type_A", "type_B")}
lab.to_csv(RES / "table3_mixtures.csv")
c = pd.read_csv(DATA / "cost_inputs.csv").set_index("item").value
vol = c["layer_length_m"] * c["layer_width_m"] * c["layer_thickness_m"]           # 450 m3
mass = {m: vol * lab.loc["bulk_density_g_cm3", m] for m in ("type_A", "type_B")}  # t (g/cm3 = t/m3)
ratio_AB = c["type_A_price_UZS_per_t_earlier"] / c["type_B_price_UZS_per_t_earlier"]
pA = round(c["type_B_price_UZS_per_t_2026"] * ratio_AB, -2)
area = c["layer_length_m"] * c["layer_width_m"]
cost = {"mass_t": {k: round(float(v), 2) for k, v in mass.items()}}
for label, pa, pb in (("2026", pA, c["type_B_price_UZS_per_t_2026"]),
                      ("earlier", c["type_A_price_UZS_per_t_earlier"], c["type_B_price_UZS_per_t_earlier"])):
    A, B = mass["type_A"] * pa, mass["type_B"] * pb
    cost[label] = dict(price_A=pa, price_B=pb, A_mln_per_km=round(A / 1e6, 1), B_mln_per_km=round(B / 1e6, 1),
                       diff_mln=round((A - B) / 1e6, 1), diff_pct=round((A - B) / B * 100, 2),
                       A_per_m2=round(A / area), B_per_m2=round(B / area))

summary = dict(checks=checks, models=models, series=series, beta_pooled_M2=round(beta_pooled, 5),
               K_T_pooled_60C=round(float(np.exp(-beta_pooled * 40)), 2), K_T_pooled_70C=round(float(np.exp(-beta_pooled * 50)), 2),
               sensitivity_point17_beta=round(float(b17), 5), ltpp_increase_pct_per_10C_by_thickness_cm=ltpp,
               mixture_ratios=ratios, cost=cost, seed=SEED)
(RES / "summary.json").write_text(json.dumps(summary, indent=1, default=float))

# ---------- figures ----------
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 400})
cols, marks = {1: "#1f5fa8", 2: "#c2571a"}, {1: "o", 2: "s"}
names = {1: "Series 1 (8 July)", 2: "Series 2 (10 July)"}
fig, ax = plt.subplots(figsize=(3.5, 2.6), layout="constrained")
for s in (1, 2):
    g = df[df.series == s]
    Ts, ys = g.surface_temp_C.values.astype(float), np.log(g.deflection_mm.values)
    X = np.c_[np.ones(len(Ts)), Ts]
    b, cov, _, _ = ols(X, ys)
    tt = np.linspace(Ts.min(), Ts.max(), 100); Xt = np.c_[np.ones(100), tt]
    se = np.sqrt(np.einsum("ij,jk,ik->i", Xt, cov, Xt)); q = stats.t.ppf(0.975, len(Ts) - 2)
    ax.fill_between(tt, np.exp(Xt @ b - q * se), np.exp(Xt @ b + q * se), color=cols[s], alpha=0.15, lw=0)
    ax.plot(tt, np.exp(Xt @ b), color=cols[s], lw=1.4)
    ax.plot(Ts, g.deflection_mm, marks[s], color=cols[s], ms=4.5, mfc="white" if s == 1 else cols[s],
            label=f"{names[s]}, n = {len(Ts)}")
ax.set_xlabel("Pavement surface temperature (°C)"); ax.set_ylabel("Elastic deflection (mm)")
ax.legend(loc="upper left", frameon=False); ax.margins(0.04)
fig.savefig(FIG / "fig1_deflection_temperature.png"); plt.close(fig)

fig, ax = plt.subplots(figsize=(3.5, 2.6), layout="constrained")
tt = np.linspace(20, 70, 100)
for s in (1, 2):
    bb = series[s]["beta"]; lo, hi = series[s]["beta_ci_boot"]
    ax.fill_between(tt, np.exp(-hi * (tt - 20)), np.exp(-lo * (tt - 20)), color=cols[s], alpha=0.15, lw=0)
    ax.plot(tt, np.exp(-bb * (tt - 20)), color=cols[s], lw=1.4, label=names[s])
ax.plot(tt, np.exp(-beta_pooled * (tt - 20)), color="#555555", lw=1.1, ls="--", label="Pooled slope (M2)")
ax.set_xlabel("Pavement surface temperature (°C)"); ax.set_ylabel("Correction factor to 20 °C, $K_T$")
ax.legend(loc="lower left", frameon=False); ax.margins(0.04)
fig.savefig(FIG / "fig2_correction_factor.png"); plt.close(fig)

print(json.dumps(summary, indent=1, default=float))
