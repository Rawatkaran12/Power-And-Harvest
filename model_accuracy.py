"""
Model accuracy tester for the merged electricity spreadsheet.

Usage:
    pip install pandas openpyxl xlsxwriter scikit-learn xgboost lightgbm statsmodels
    python model_accuracy.py merged_electricity_2026_v2.xlsx
    python model_accuracy.py merged_electricity_2026_v2.xlsx --target "Gross Energy Demand (MU)" --split 2026-08-01 --out results.xlsx

What it does:
  1. Loads the 'Daily Data' sheet and builds features (lags, 7-day average, calendar, state).
  2. Trains every model on days BEFORE --split and tests on days ON/AFTER it (time-based split, no leakage).
  3. Reports MAE, RMSE, MAPE and R2 per model, overall and per state, and saves an Excel file.
"""
import argparse, warnings
import numpy as np, pandas as pd
from sklearn.linear_model import Ridge, Lasso, ElasticNet, LinearRegression, BayesianRidge
from sklearn.ensemble import (RandomForestRegressor, GradientBoostingRegressor,
                              ExtraTreesRegressor, AdaBoostRegressor)
from sklearn.tree import DecisionTreeRegressor
from sklearn.neighbors import KNeighborsRegressor
from sklearn.svm import SVR
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

warnings.filterwarnings("ignore")

# Optional libraries: skipped automatically if not installed
try:
    from xgboost import XGBRegressor
except ImportError:
    XGBRegressor = None
try:
    from lightgbm import LGBMRegressor
except ImportError:
    LGBMRegressor = None
try:
    from statsmodels.tsa.statespace.sarimax import SARIMAX
except ImportError:
    SARIMAX = None


def load(path, target):
    df = pd.read_excel(path, sheet_name="Daily Data")
    df = df.rename(columns={"Date": "date", "State": "state", target: "y",
                            "State Generation (MU)": "gen", "Central Share (MU)": "cen"})
    df["date"] = pd.to_datetime(df["date"])
    df = df.dropna(subset=["y"]).sort_values(["state", "date"])
    dups = df.duplicated(["state", "date"], keep="first").sum()
    if dups:
        print(f"WARNING: {dups} duplicate state/date rows found and removed (check your spreadsheet).")
        df = df.drop_duplicates(["state", "date"], keep="first")
    df = df.reset_index(drop=True)
    g = df.groupby("state")["y"]
    for lag in (1, 2, 7):
        df[f"lag{lag}"] = g.shift(lag)
    df["avg7"] = g.shift(1).groupby(df["state"]).transform(lambda s: s.rolling(7).mean())
    df["dow"] = df["date"].dt.dayofweek
    df["month"] = df["date"].dt.month
    raw = df.copy()
    dummies = pd.get_dummies(df["state"], prefix="st").astype(int)
    df = pd.concat([df, dummies], axis=1).dropna(subset=["lag7", "avg7"])
    return raw, df, list(dummies.columns)


def get_models():
    scaled = lambda m: make_pipeline(StandardScaler(), m)
    models = {
        "Linear Regression": LinearRegression(),
        "Ridge": Ridge(1),
        "Lasso": scaled(Lasso(0.05)),
        "ElasticNet": scaled(ElasticNet(0.05)),
        "Bayesian Ridge": BayesianRidge(),
        "KNN": scaled(KNeighborsRegressor(7)),
        "SVR": scaled(SVR(C=50)),
        "MLP Neural Net": scaled(MLPRegressor(hidden_layer_sizes=(64, 32), max_iter=3000, random_state=0)),
        "Decision Tree": DecisionTreeRegressor(max_depth=5, random_state=0),
        "Random Forest": RandomForestRegressor(300, min_samples_leaf=2, random_state=0),
        "Extra Trees": ExtraTreesRegressor(300, min_samples_leaf=2, random_state=0),
        "AdaBoost": AdaBoostRegressor(random_state=0),
        "Gradient Boosting": GradientBoostingRegressor(random_state=0),
    }
    if XGBRegressor:
        models["XGBoost"] = XGBRegressor(n_estimators=300, learning_rate=0.05, max_depth=3, verbosity=0)
    if LGBMRegressor:
        models["LightGBM"] = LGBMRegressor(n_estimators=300, learning_rate=0.05, num_leaves=8,
                                           min_child_samples=5, verbose=-1)
    return models


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("file")
    ap.add_argument("--target", default="Gross Energy Demand (MU)")
    ap.add_argument("--split", default="2026-08-01", help="test starts on this date")
    ap.add_argument("--out", default="model_accuracy.xlsx")
    ap.add_argument("--all", action="store_true", help="show every model (default: only the best model per state)")
    a = ap.parse_args()

    raw, df, dummy_cols = load(a.file, a.target)
    base = ["lag1", "lag2", "lag7", "avg7", "dow", "month"] + dummy_cols
    feature_sets = {"A: history only": base, "B: + Gen & Central": base + ["gen", "cen"]}
    train, test = df[df.date < a.split], df[df.date >= a.split]
    print(f"Train rows: {len(train)} | Test rows: {len(test)} | Target: {a.target}\n")

    rows = []

    def evaluate(fs, name, pred):
        pred = pd.Series(pred, index=test.index)
        for st in list(test.state.unique()) + ["ALL"]:
            m = (test.state == st) if st != "ALL" else slice(None)
            y, p = test.y[m], pred[m]
            rows.append([fs, name, st, mean_absolute_error(y, p),
                         np.sqrt(mean_squared_error(y, p)),
                         (abs(y - p) / y).mean() * 100, r2_score(y, p)])

    evaluate("Baseline", "Naive (yesterday)", test.lag1.values)
    evaluate("Baseline", "Naive (7-day avg)", test.avg7.values)

    for fs, cols in feature_sets.items():
        for name, model in get_models().items():
            model.fit(train[cols], train.y)
            evaluate(fs, name, model.predict(test[cols]))

    if SARIMAX:  # one-step-ahead forecasts, weekly seasonality, fitted on training period only
        pred = pd.Series(index=test.index, dtype=float)
        for st in test.state.unique():
            s = raw[raw.state == st].set_index("date").y.asfreq("D")
            s = s.interpolate()
            fit = SARIMAX(s[s.index < a.split], order=(1, 0, 1), seasonal_order=(1, 0, 0, 7)).fit(disp=False)
            fc = fit.apply(s).get_prediction().predicted_mean
            idx = test.index[test.state == st]
            pred[idx] = fc.loc[test.loc[idx, "date"]].values
        evaluate("Time series", "SARIMA(1,0,1)(1,0,0,7)", pred.values)

    res = pd.DataFrame(rows, columns=["Feature set", "Model", "State", "MAE", "RMSE", "MAPE %", "R2"]).round(3)
    per_state = res[res.State != "ALL"].sort_values(["State", "MAPE %"])
    best = per_state.groupby("State").head(1).reset_index(drop=True)
    overall = res[res.State == "ALL"].drop(columns="State").sort_values("MAPE %")

    print("\n=== BEST MODEL PER STATE (lowest MAPE) ===")
    print(best.to_string(index=False))
    if a.all:
        print("\n=== ALL MODELS, OVERALL ===")
        print(overall.to_string(index=False))
    else:
        overall, per_state = overall.head(1), best

    with pd.ExcelWriter(a.out) as w:
        overall.to_excel(w, sheet_name="Overall", index=False)
        per_state.to_excel(w, sheet_name="Per State", index=False)
        for ws in w.sheets.values():
            ws.freeze_panes(1, 0); ws.set_column(0, 1, 26); ws.set_column(2, 7, 12)
    print(f"\nSaved: {a.out}")


if __name__ == "__main__":
    main()
