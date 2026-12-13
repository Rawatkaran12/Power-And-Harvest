"""
Gradient Boosting model for the electricity dataset (predicts daily Gross Energy Demand, MU).

Usage:
    pip install pandas openpyxl xlsxwriter scikit-learn matplotlib joblib
    python gradient_boosting_electricity.py merged_electricity_2026_v2.xlsx
    python gradient_boosting_electricity.py merged_electricity_2026_v2.xlsx --split 2026-08-01

How it works:
    * Inputs: demand yesterday, 2 days ago and 7 days ago, the 7-day average, day of week, month, and state.
    * Trains on days BEFORE --split (default 1 Aug 2026) and tests on days on/after it.
    * Accuracy % = 100 - MAPE (MAPE = average error as a % of actual demand).

Output:
    gradient_boosting_results.xlsx   accuracy (overall + per state), predictions, feature importance
    gradient_boosting_graphs.png     actual vs predicted per state, accuracy bars, top inputs
    gradient_boosting_model.joblib   the trained model (load with joblib.load)
"""
import argparse, warnings
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
import joblib
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
warnings.filterwarnings("ignore")

ap = argparse.ArgumentParser()
ap.add_argument("file"); ap.add_argument("--split", default="2026-08-01")
ap.add_argument("--target", default="Gross Energy Demand (MU)")
a = ap.parse_args()

# ---- load and build inputs
df = pd.read_excel(a.file, sheet_name="Daily Data")
df = df.rename(columns={"Date": "date", "State": "state", a.target: "y"})
df["date"] = pd.to_datetime(df["date"])
df = df.dropna(subset=["y"]).sort_values(["state", "date"])
dup = df.duplicated(["state", "date"]).sum()
if dup:
    print(f"WARNING: {dup} duplicate state/date rows removed (check your spreadsheet)")
    df = df.drop_duplicates(["state", "date"])
df = df.reset_index(drop=True)
g = df.groupby("state")["y"]
for lag in (1, 2, 7):
    df[f"lag{lag}"] = g.shift(lag)
df["avg7"] = g.shift(1).groupby(df["state"]).transform(lambda s: s.rolling(7).mean())
df["dow"] = df["date"].dt.dayofweek
df["month"] = df["date"].dt.month
dummies = pd.get_dummies(df["state"], prefix="st").astype(int)
df = pd.concat([df, dummies], axis=1).dropna(subset=["lag7", "avg7"])
features = ["lag1", "lag2", "lag7", "avg7", "dow", "month"] + list(dummies.columns)

# ---- train / test by date (no random split, so no peeking at the future)
train, test = df[df.date < a.split], df[df.date >= a.split].copy()
model = GradientBoostingRegressor(random_state=0)
model.fit(train[features], train.y)
test["Predicted"] = model.predict(test[features]).round(2)
test["Error %"] = ((test["Predicted"] - test.y) / test.y * 100).round(2)
print(f"Train rows: {len(train)} | Test rows: {len(test)} | Target: {a.target}\n")

# ---- accuracy
def score(d):
    mape = (abs(d.y - d.Predicted) / d.y).mean() * 100
    return {"Rows": len(d), "Accuracy % (100-MAPE)": 100 - mape, "MAPE %": mape,
            "MAE (MU)": mean_absolute_error(d.y, d.Predicted),
            "RMSE (MU)": np.sqrt(mean_squared_error(d.y, d.Predicted)), "R2": r2_score(d.y, d.Predicted)}
res = pd.DataFrame({"ALL STATES": score(test), **{s: score(d) for s, d in test.groupby("state")}}).T.round(3)
print("GRADIENT BOOSTING: accuracy on test period\n"); print(res.to_string())
imp = pd.Series(model.feature_importances_, index=features).sort_values(ascending=False).round(4).rename("Importance")
print("\nTop inputs:\n", imp.head(6).to_string())

with pd.ExcelWriter("gradient_boosting_results.xlsx") as w:
    res.to_excel(w, sheet_name="Accuracy")
    test[["date", "state", "y", "Predicted", "Error %"]].rename(columns={"y": "Actual demand (MU)"}).to_excel(w, sheet_name="Predictions", index=False)
    imp.to_frame().to_excel(w, sheet_name="Input importance")
joblib.dump({"model": model, "features": features}, "gradient_boosting_model.joblib")

# ---- graphs
states = sorted(test.state.unique()); col = {"Himachal Pradesh": "#2e7d32", "Uttar Pradesh": "#e8743b", "Uttarakhand": "#1f4e78"}
fig = plt.figure(figsize=(17, 11)); gs = fig.add_gridspec(3, 2, width_ratios=[2.2, 1])
for i, s in enumerate(states):
    ax = fig.add_subplot(gs[i, 0]); d = test[test.state == s]
    ax.plot(d.date, d.y, color="black", lw=2, label="Actual"); ax.plot(d.date, d.Predicted, color=col.get(s, "tab:blue"), lw=1.6, ls="--", label="Gradient Boosting")
    ax.set_title(f"{s}: accuracy {res.loc[s, 'Accuracy % (100-MAPE)']:.1f}%", loc="left", fontweight="bold"); ax.set_ylabel("Demand (MU)"); ax.grid(alpha=.3); ax.legend(fontsize=8, loc="upper right")
ax = fig.add_subplot(gs[0:2, 1]); acc = res["Accuracy % (100-MAPE)"]
bars = ax.bar(acc.index, acc.values, color=["#1f4e78"] + [col.get(s, "grey") for s in acc.index[1:]]); ax.bar_label(bars, fmt="%.1f", fontsize=9)
ax.axhline(90, color="red", ls="--", lw=1.2); ax.set_ylim(70, 100); ax.set_title("Accuracy % (red line = 90%)"); ax.tick_params(axis="x", labelsize=8, rotation=15)
ax = fig.add_subplot(gs[2, 1]); t = imp.head(7)[::-1]; ax.barh(t.index, t.values, color="#1f4e78"); ax.set_title("Top inputs (importance)")
plt.suptitle("Gradient Boosting: daily electricity demand prediction (test period)", fontweight="bold"); plt.tight_layout(); plt.savefig("gradient_boosting_graphs.png", dpi=150)
print("\nSaved: gradient_boosting_results.xlsx, gradient_boosting_graphs.png, gradient_boosting_model.joblib")
