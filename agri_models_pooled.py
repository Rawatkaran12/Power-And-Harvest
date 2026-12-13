"""Agriculture: test many ML models on crop yield (regression) and Climate Risk (classification).
Accuracy is scored on ALL cross-validated predictions together (5-fold, repeated 5 times), which is stricter than averaging small folds.
Usage: python agri_models_pooled.py <agriculture_xlsx>   (writes agri_all_models.xlsx and agri_model_accuracy.png here)"""
import sys, warnings, numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor as TTR
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler, LabelEncoder
from sklearn.model_selection import KFold, StratifiedKFold, cross_val_predict
from sklearn.linear_model import LinearRegression, Ridge, Lasso, ElasticNet, LogisticRegression
from sklearn.neighbors import KNeighborsRegressor, KNeighborsClassifier
from sklearn.svm import SVR, SVC
from sklearn.tree import DecisionTreeRegressor, DecisionTreeClassifier
from sklearn.ensemble import (RandomForestRegressor, ExtraTreesRegressor, AdaBoostRegressor, GradientBoostingRegressor,
                              RandomForestClassifier, ExtraTreesClassifier, AdaBoostClassifier, GradientBoostingClassifier)
from sklearn.naive_bayes import GaussianNB
from sklearn.neural_network import MLPRegressor, MLPClassifier
from sklearn.metrics import r2_score, mean_absolute_percentage_error
from xgboost import XGBRegressor, XGBClassifier
from lightgbm import LGBMRegressor, LGBMClassifier
warnings.filterwarnings("ignore")
d = pd.read_excel(sys.argv[1], sheet_name=0); Y = "Estimated Yield (kg/ha)"
drop = ["Record ID","Agricultural Year","Data Status","Estimated Production (tonnes)","Cultivated Area (ha)",Y,"Climate Risk","Pest/Disease Pressure"]
X = d.drop(columns=drop); cat = X.select_dtypes("object").columns.tolist(); num = [c for c in X if c not in cat]
prep = lambda sc: ColumnTransformer([("c", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat), ("n", StandardScaler() if sc else "passthrough", num)])
reg = lambda m, sc=True: TTR(Pipeline([("p", prep(sc)), ("m", m)]), func=np.log, inverse_func=np.exp)
R = {"Linear Regression": reg(LinearRegression()), "Ridge": reg(Ridge(1)), "Lasso": reg(Lasso(.001)), "ElasticNet": reg(ElasticNet(.001)),
     "KNN": reg(KNeighborsRegressor(5)), "SVR": reg(SVR(C=10, epsilon=.05)), "Decision Tree": reg(DecisionTreeRegressor(random_state=0), False),
     "Random Forest": reg(RandomForestRegressor(300, random_state=0), False), "Extra Trees": reg(ExtraTreesRegressor(300, random_state=0), False),
     "AdaBoost": reg(AdaBoostRegressor(random_state=0), False), "Gradient Boosting": reg(GradientBoostingRegressor(random_state=0), False),
     "XGBoost": reg(XGBRegressor(n_estimators=300, learning_rate=.05, max_depth=3, verbosity=0), False),
     "LightGBM": reg(LGBMRegressor(n_estimators=200, learning_rate=.05, num_leaves=8, min_child_samples=3, verbose=-1), False),
     "MLP Neural Net": reg(MLPRegressor(hidden_layer_sizes=(64,32), max_iter=3000, random_state=0))}
rows = []
for n, m in R.items():
    r2, ac = [], []
    for seed in range(5):
        p = cross_val_predict(m, X, d[Y], cv=KFold(5, shuffle=True, random_state=seed))
        r2.append(r2_score(d[Y], p)); ac.append(100 - 100 * mean_absolute_percentage_error(d[Y], p))
    rows.append([n, np.mean(r2), np.mean(ac)])
yr = pd.DataFrame(rows, columns=["Model", "R2", "Accuracy % (100-MAPE)"]).sort_values("R2", ascending=False).round(3)
clf = lambda m, sc=True: Pipeline([("p", prep(sc)), ("m", m)])
C = {"Logistic Regression": clf(LogisticRegression(max_iter=3000)), "KNN": clf(KNeighborsClassifier(5)), "SVM": clf(SVC()), "Naive Bayes": clf(GaussianNB()),
     "Decision Tree": clf(DecisionTreeClassifier(random_state=0), False), "Random Forest": clf(RandomForestClassifier(300, random_state=0), False),
     "Extra Trees": clf(ExtraTreesClassifier(300, random_state=0), False), "AdaBoost": clf(AdaBoostClassifier(random_state=0), False),
     "Gradient Boosting": clf(GradientBoostingClassifier(random_state=0), False), "XGBoost": clf(XGBClassifier(n_estimators=200, max_depth=3, verbosity=0), False),
     "LightGBM": clf(LGBMClassifier(n_estimators=200, num_leaves=8, min_child_samples=3, verbose=-1), False), "MLP Neural Net": clf(MLPClassifier(hidden_layer_sizes=(64,32), max_iter=3000, random_state=0))}
yc = LabelEncoder().fit_transform(d["Climate Risk"]); rows = []
for n, m in C.items():
    a = [(cross_val_predict(m, X, yc, cv=StratifiedKFold(5, shuffle=True, random_state=s)) == yc).mean() * 100 for s in range(5)]; rows.append([n, np.mean(a)])
cr = pd.DataFrame(rows, columns=["Model", "Accuracy %"]).sort_values("Accuracy %", ascending=False).round(1)
with pd.ExcelWriter("agri_all_models.xlsx") as w:
    yr.to_excel(w, sheet_name="Yield models", index=False); cr.to_excel(w, sheet_name="Climate risk classifiers", index=False)
print("YIELD (pooled cross-validated predictions)\n", yr.to_string(index=False)); print("\nCLIMATE RISK classification\n", cr.to_string(index=False))
fig, ax = plt.subplots(1, 3, figsize=(18, 6.5))
for a_, col, t, lab in [(ax[0], "R2", "Crop yield: R² × 100", "R² × 100"), (ax[1], "Accuracy % (100-MAPE)", "Crop yield: accuracy (100 − MAPE)", "%")]:
    s = yr.sort_values(col); v = s[col] * (100 if col == "R2" else 1); a_.barh(s.Model, v.clip(lower=0), color=["#2f7d3a" if x >= 90 else "#9aa5b1" for x in v])
    for i, x in enumerate(v): a_.text(max(x, 0) + .8, i, f"{x:.1f}", va="center", fontsize=8)
    a_.axvline(90, color="#b83a2e", ls="--"); a_.set_xlim(0, 108); a_.set_title(t, loc="left", fontweight="bold"); a_.set_xlabel(lab)
s = cr.sort_values("Accuracy %"); ax[2].barh(s.Model, s["Accuracy %"], color=["#2f7d3a" if x >= 90 else "#d9692f" for x in s["Accuracy %"]])
for i, x in enumerate(s["Accuracy %"]): ax[2].text(x + .8, i, f"{x:.1f}", va="center", fontsize=8)
ax[2].axvline(90, color="#b83a2e", ls="--"); ax[2].axvline(33.3, color="#555", ls=":"); ax[2].text(34, -.9, "chance (33%)", fontsize=8, color="#555"); ax[2].set_xlim(0, 108)
ax[2].set_title("Climate risk classification: accuracy %", loc="left", fontweight="bold")
for a_ in ax: a_.spines[["top", "right"]].set_visible(False)
plt.suptitle("Agriculture models vs the 90% line (green = at or above 90%); 5×5-fold cross-validation, synthetic data", fontweight="bold"); plt.tight_layout(); plt.savefig("agri_model_accuracy.png", dpi=150)
