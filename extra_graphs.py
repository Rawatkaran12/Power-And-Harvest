"""Extra project graphs (state comparison, monthly trends, supply gap, agriculture overview).
Usage: python extra_graphs.py <merged_electricity_xlsx> <agriculture_xlsx>   (writes PNGs in the current folder)"""
import sys, numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
E_, A_ = sys.argv[1], sys.argv[2]
S = ["Himachal Pradesh", "Uttar Pradesh", "Uttarakhand"]; C = {"Himachal Pradesh": "#1f9e8f", "Uttar Pradesh": "#d9692f", "Uttarakhand": "#3567a6"}
LBL = {s: s + ("\n(actual)" if s == "Uttarakhand" else "\n(synthetic)") for s in S}
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.alpha": .3})
e = pd.read_excel(E_, sheet_name="Daily Data"); e.columns = ["date","state","gen","cen","avail","dem","sur","iex","bank","plan","over","ui","amt"]
e["date"] = pd.to_datetime(e["date"]); e["m"] = e.date.dt.month
def bars(ax, vals, title, fmt="%.1f", ylab=""):
    b = ax.bar(range(3), vals, color=[C[s] for s in S], width=.6)
    for r, s in zip(b, S):
        if s != "Uttarakhand": r.set_hatch("//"); r.set_edgecolor("white")
    ax.bar_label(b, fmt=fmt, fontsize=9); ax.set_xticks(range(3)); ax.set_xticklabels([LBL[s] for s in S], fontsize=8.5)
    ax.set_title(title, loc="left", fontweight="bold"); ax.set_ylabel(ylab)
g = e.groupby("state").dem
fig, ax = plt.subplots(1, 3, figsize=(15, 4.6))
bars(ax[0], [g.mean()[s] for s in S], "Average daily demand", ylab="MU per day")
bars(ax[1], [g.max()[s] for s in S], "Peak daily demand", ylab="MU")
bars(ax[2], [g.max()[s] / g.mean()[s] for s in S], "Peak ÷ average demand", fmt="%.2fx")
plt.suptitle("Electricity demand: state comparison (hatched bars = synthetic data)", fontweight="bold"); plt.tight_layout(); plt.savefig("state_comparison_electricity.png", dpi=150); plt.close()
mo = ["Jan","Feb","Mar","Apr","May","Jun","Jul","Aug","Sep","Oct"]
fig, ax = plt.subplots(1, 3, figsize=(16, 4.4))
for a, s in zip(ax, S):
    v = [e[(e.state == s) & (e.m == m)].dem.mean() if ((e.state == s) & (e.m == m)).any() else np.nan for m in range(1, 11)]
    a.plot(mo, v, marker="o", color=C[s], lw=2.2); a.set_title(s + (" (actual)" if s == "Uttarakhand" else " (synthetic)"), loc="left", fontweight="bold"); a.set_ylabel("MU per day")
    if s == "Uttarakhand": a.text(.02, .04, "No May/June data; Oct = 1-14 Oct only", transform=a.transAxes, fontsize=8.5, color="#555")
plt.suptitle("Monthly average daily demand (each panel has its own scale)", fontweight="bold"); plt.tight_layout(); plt.savefig("monthly_trends_electricity.png", dpi=150); plt.close()
fig, ax = plt.subplots(figsize=(11, 4.8)); w = .27
for k, s in enumerate(S):
    d = e[e.state == s]; v = []
    for m in range(1, 11):
        x = d[d.m == m]; v.append(x.sur.mean() / x.dem.mean() * 100 if len(x) and x.sur.notna().any() else np.nan)
    ax.bar(np.arange(10) + (k - 1) * w, v, w, color=C[s], label=s)
ax.axhline(0, color="#444", lw=.8); ax.set_xticks(range(10)); ax.set_xticklabels(mo); ax.set_ylabel("Surplus (+) / shortage (-), % of demand"); ax.legend(frameon=False)
ax.set_title("Supply gap as a share of demand (Uttarakhand reports it only for Jan-Apr)", loc="left", fontweight="bold"); plt.tight_layout(); plt.savefig("supply_gap_electricity.png", dpi=150); plt.close()
a = pd.read_excel(A_, sheet_name=0); cats = ["Cereal","Millet","Pulse","Oilseed","Vegetable","Fruit","Cash crop"]
fig, ax = plt.subplots(1, 3, figsize=(17, 4.8)); w = .27
for k, s in enumerate(S):
    v = [a[(a.State == s) & (a["Crop Category"] == c)]["Estimated Yield (kg/ha)"].mean() for c in cats]
    ax[0].bar(np.arange(7) + (k - 1) * w, v, w, color=C[s], label=s)
ax[0].set_yscale("log"); ax[0].set_xticks(range(7)); ax[0].set_xticklabels(cats, rotation=30, ha="right"); ax[0].set_ylabel("kg/ha (log scale)"); ax[0].legend(frameon=False, fontsize=8)
ax[0].set_title("Average yield by crop category", loc="left", fontweight="bold")
ar = a.groupby("State")["Cultivated Area (ha)"].sum()[S]; pr = a.groupby("State")["Estimated Production (tonnes)"].sum()[S]
x = np.arange(3); b1 = ax[1].bar(x - .2, ar / 1000, .4, color="#8fa3b8", label="Area (thousand ha)"); b2 = ax[1].bar(x + .2, pr / 1000, .4, color="#3567a6", label="Production (thousand t)")
ax[1].bar_label(b1, fmt="%.1f", fontsize=8); ax[1].bar_label(b2, fmt="%.0f", fontsize=8); ax[1].set_xticks(x); ax[1].set_xticklabels(S, fontsize=8.5); ax[1].legend(frameon=False, fontsize=8)
ax[1].set_title("Area and production (selected districts)", loc="left", fontweight="bold")
left = np.zeros(3)
for k, col in [("Low", "#4c9a5a"), ("Moderate", "#d9a441"), ("High", "#c4553f")]:
    v = np.array([(a[(a.State == s)]["Climate Risk"] == k).mean() * 100 for s in S]); ax[2].barh(S, v, left=left, color=col, label=k); left += v
ax[2].set_xlabel("% of crop records"); ax[2].legend(frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(.5, -.18)); ax[2].set_title("Climate risk rating", loc="left", fontweight="bold")
plt.suptitle("Agriculture overview (all records synthetic)", fontweight="bold"); plt.tight_layout(); plt.savefig("agriculture_overview.png", dpi=150); plt.close()
print("Saved 4 graphs")
