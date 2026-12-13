"""
Extra Trees model for the agriculture dataset (predicts Estimated Yield, kg/ha).

Usage:
    pip install pandas openpyxl xlsxwriter scikit-learn matplotlib
    python extra_trees_agri.py uttarakhand_himachal_up_synthetic_agriculture_2025_26.xlsx

Output:
    extra_trees_results.xlsx   (accuracy overall + per state, predictions per row, feature importance)
    extra_trees_graphs.png     (predicted vs actual, accuracy per state, top features)

One model is trained on all three states together (State is an input).
Accuracy is measured with 5-fold cross-validation repeated 5 times, because the data has only 81 rows.
"""
import sys, warnings
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.model_selection import KFold, cross_val_predict
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error, mean_absolute_percentage_error

warnings.filterwarnings("ignore")
if len(sys.argv) < 2:
    sys.exit("Usage: python extra_trees_agri.py <agriculture_file.xlsx>")

TARGET = "Estimated Yield (kg/ha)"
d = pd.read_excel(sys.argv[1], sheet_name=0)

# Inputs. Production and Area are left out because yield is calculated directly from them.
drop = ["Record ID", "Agricultural Year", "Data Status", "Estimated Production (tonnes)",
        "Cultivated Area (ha)", TARGET, "Climate Risk", "Pest/Disease Pressure"]
X = d.drop(columns=drop)
cat = X.select_dtypes("object").columns.tolist()
prep = ColumnTransformer([("c", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat)], remainder="passthrough")
# Yields range from ~1,000 to ~90,000 kg/ha, so the model learns on log(yield)
model = TransformedTargetRegressor(
    Pipeline([("prep", prep), ("et", ExtraTreesRegressor(n_estimators=300, random_state=0))]),
    func=np.log, inverse_func=np.exp)

def scores(y, p):
    return {"R2": r2_score(y, p), "MAE (kg/ha)": mean_absolute_error(y, p),
            "RMSE (kg/ha)": np.sqrt(mean_squared_error(y, p)),
            "MAPE %": 100 * mean_absolute_percentage_error(y, p),
            "Accuracy % (100-MAPE)": 100 - 100 * mean_absolute_percentage_error(y, p)}

# 5-fold cross-validation, repeated 5 times with different shuffles
runs, preds = [], []
for seed in range(5):
    p = cross_val_predict(model, X, d[TARGET], cv=KFold(5, shuffle=True, random_state=seed))
    preds.append(p)
    for name, idx in [("ALL STATES", d.index)] + [(s, g.index) for s, g in d.groupby("State")]:
        runs.append({"Group": name, **scores(d.loc[idx, TARGET], p[idx])})
res = pd.DataFrame(runs).groupby("Group").mean().round(3).reindex(["ALL STATES"] + sorted(d.State.unique()))
res.insert(0, "Rows", [len(d)] + [int((d.State == s).sum()) for s in res.index[1:]])
d["Predicted yield"] = np.mean(preds, axis=0).round(1)
d["Error %"] = ((d["Predicted yield"] - d[TARGET]) / d[TARGET] * 100).round(1)

# Feature importance from a model fitted on all rows
model.fit(X, d[TARGET])
pipe = model.regressor_
imp = pd.Series(pipe["et"].feature_importances_, index=pipe["prep"].get_feature_names_out())
imp.index = [i.split("__")[-1] for i in imp.index]
imp = imp.sort_values(ascending=False).round(4).rename("Importance")

print("EXTRA TREES: accuracy (cross-validated)\n")
print(res.to_string())
print("\nTop 8 inputs:\n", imp.head(8).to_string())
with pd.ExcelWriter("extra_trees_results.xlsx") as w:
    res.to_excel(w, sheet_name="Accuracy")
    d[["Record ID", "State", "District", "Crop", TARGET, "Predicted yield", "Error %"]].to_excel(w, sheet_name="Predictions", index=False)
    imp.to_frame().to_excel(w, sheet_name="Feature importance")

# Graphs
col = {"Uttarakhand": "#1f4e78", "Himachal Pradesh": "#2e7d32", "Uttar Pradesh": "#e8743b"}
fig, ax = plt.subplots(1, 3, figsize=(18, 5.5))
for s, g in d.groupby("State"):
    ax[0].scatter(g[TARGET], g["Predicted yield"], c=col.get(s, "grey"), label=s, s=35, alpha=.85)
lim = [d[TARGET].min() * .8, d[TARGET].max() * 1.2]
ax[0].plot(lim, lim, "k--", lw=1); ax[0].set_xscale("log"); ax[0].set_yscale("log")
ax[0].set(xlabel="Actual yield (kg/ha)", ylabel="Predicted yield (kg/ha)", title="Predicted vs actual (log scale)")
ax[0].legend(); ax[0].grid(alpha=.3)
g = res.iloc[1:]; x = np.arange(len(g)); w_ = .38
b1 = ax[1].bar(x - w_/2, g["R2"] * 100, w_, label="R² × 100", color="#2e7d32")
b2 = ax[1].bar(x + w_/2, g["Accuracy % (100-MAPE)"], w_, label="100 − MAPE", color="#9aa5b1")
ax[1].bar_label(b1, fmt="%.1f", fontsize=8); ax[1].bar_label(b2, fmt="%.1f", fontsize=8)
ax[1].axhline(90, color="red", ls="--", lw=1.2); ax[1].set_xticks(x); ax[1].set_xticklabels(g.index)
ax[1].set_ylim(0, 110); ax[1].set_title("Accuracy per state (red line = 90%)"); ax[1].legend(loc="lower right")
t = imp.head(10)[::-1]; ax[2].barh(t.index, t.values, color="#1f4e78"); ax[2].set_title("Top 10 inputs (importance)")
plt.suptitle("Extra Trees: yield prediction on synthetic agriculture data", fontweight="bold"); plt.tight_layout()
plt.savefig("extra_trees_graphs.png", dpi=150)
print("\nSaved: extra_trees_results.xlsx and extra_trees_graphs.png")
