"""Which models give MORE THAN 90% accuracy on the electricity dataset?
Accuracy % = 100 - MAPE (MAPE = average % error of daily demand predictions).
Usage: python accuracy90.py merged_electricity_2026_v2.xlsx   (needs model_accuracy.py in same folder)"""
import argparse, warnings, numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from sklearn.metrics import r2_score, mean_absolute_error
import model_accuracy as ma
warnings.filterwarnings("ignore")
ap = argparse.ArgumentParser(); ap.add_argument("file"); ap.add_argument("--split", default="2026-08-01")
ap.add_argument("--target", default="Gross Energy Demand (MU)"); a = ap.parse_args()
raw, df, dm = ma.load(a.file, a.target)
base = ["lag1","lag2","lag7","avg7","dow","month"] + dm
sets = {"A": base, "B": base + ["gen","cen"]}
tr, te = df[df.date < a.split], df[df.date >= a.split]
P = {"Naive (yesterday)": te.lag1, "Naive (7-day avg)": te.avg7}
for fs, cols in sets.items():
    for n, m in ma.get_models().items():
        P[f"{n}"] = P.get(n) if False else None  # placeholder to keep order simple
P = {"Naive (yesterday)": te.lag1, "Naive (7-day avg)": te.avg7}
cand = {}
for fs, cols in sets.items():
    for n, m in ma.get_models().items():
        m.fit(tr[cols], tr.y); cand[(n, fs)] = pd.Series(m.predict(te[cols]), index=te.index)
if ma.SARIMAX:
    p = pd.Series(index=te.index, dtype=float)
    for st in te.state.unique():
        s = raw[raw.state == st].set_index("date").y.asfreq("D").interpolate()
        fit = ma.SARIMAX(s[s.index < a.split], order=(1,0,1), seasonal_order=(1,0,0,7)).fit(disp=False)
        fc = fit.apply(s).get_prediction().predicted_mean
        idx = te.index[te.state == st]; p[idx] = fc.loc[te.loc[idx, "date"]].values
    cand[("SARIMA", "-")] = p
for k, v in P.items(): cand[(k, "-")] = v
rows = []
for (n, fs), p in cand.items():
    for st in ["ALL"] + sorted(te.state.unique()):
        d = te if st == "ALL" else te[te.state == st]; q = p[d.index]
        mape = (abs(d.y - q) / d.y).mean() * 100
        rows.append([n, fs, st, round(100 - mape, 2), round(mape, 2), round(mean_absolute_error(d.y, q), 2), round(r2_score(d.y, q), 3)])
r = pd.DataFrame(rows, columns=["Model","Inputs","State","Accuracy % (100-MAPE)","MAPE %","MAE (MU)","R2"])
r["Above 90%?"] = np.where(r["Accuracy % (100-MAPE)"] > 90, "YES", "no")
best = r.loc[r.groupby(["Model","State"])["Accuracy % (100-MAPE)"].idxmax()]
ov = best[best.State == "ALL"].sort_values("Accuracy % (100-MAPE)", ascending=False)
print("OVERALL (all states), best inputs per model:\n", ov.drop(columns="State").to_string(index=False))
print("\nModels above 90% in EVERY state:")
ps = best[best.State != "ALL"].pivot(index="Model", columns="State", values="Accuracy % (100-MAPE)")
ps["Lowest state"] = ps.min(axis=1); ps = ps.sort_values("Lowest state", ascending=False); print(ps.round(1).to_string())
with pd.ExcelWriter("accuracy_above_90.xlsx") as w:
    ov.drop(columns="State").to_excel(w, sheet_name="Overall", index=False); ps.round(2).to_excel(w, sheet_name="Per state")
    r.to_excel(w, sheet_name="All results", index=False)
fig, ax = plt.subplots(1, 2, figsize=(16, 7))
o = ov.sort_values("Accuracy % (100-MAPE)"); ax[0].barh(o.Model, o["Accuracy % (100-MAPE)"], color=["#2e7d32" if v > 90 else "#9aa5b1" for v in o["Accuracy % (100-MAPE)"]])
for i, v in enumerate(o["Accuracy % (100-MAPE)"]): ax[0].text(v + .3, i, f"{v:.1f}", va="center", fontsize=8)
ax[0].axvline(90, color="red", ls="--"); ax[0].set_xlim(0, 105); ax[0].set_title("Overall accuracy % (green = above 90%)")
x = np.arange(len(ps)); col = {"Himachal Pradesh": "#2e7d32", "Uttar Pradesh": "#e8743b", "Uttarakhand": "#1f4e78"}
for k, st in enumerate(["Himachal Pradesh", "Uttar Pradesh", "Uttarakhand"]):
    ax[1].bar(x + (k - 1) * .27, ps[st], .27, label=st, color=col[st])
ax[1].axhline(90, color="red", ls="--"); ax[1].set_ylim(60, 100); ax[1].set_xticks(x); ax[1].set_xticklabels(ps.index, rotation=75, ha="right", fontsize=8)
ax[1].set_title("Accuracy % per state"); ax[1].legend(loc="lower left", fontsize=8); plt.tight_layout(); plt.savefig("accuracy_above_90.png", dpi=150)
