"""Build dashboard/dashboard.html (one offline file, Chart.js inlined) from data/ and outputs/.
Run from the project's outputs folder (run_all.py does this):  python ../code/build_dashboard.py"""
import json, os, numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); P = lambda *a: os.path.join(HERE, "..", *a)
S = ["Himachal Pradesh", "Uttar Pradesh", "Uttarakhand"]
e = pd.read_excel(P("data", "merged_electricity_2026_v2.xlsx"), sheet_name="Daily Data"); e.columns = ["date","state","gen","cen","avail","dem","sur","iex","bank","plan","over","ui","amt"]
e["date"] = pd.to_datetime(e["date"]); e["m"] = e.date.dt.month
a = pd.read_excel(P("data", "uttarakhand_himachal_up_synthetic_agriculture_2025_26.xlsx"), sheet_name=0)
r = lambda v, n=2: None if pd.isna(v) else round(float(v), n)
D = {"months": ["Jan","Feb","Mar","Apr","May","Jun","Jul","Aug","Sep","Oct"], "monthly": {}, "stats": []}
for s in S:
    d = e[e.state == s]; D["monthly"][s] = [r(d[d.m == m].dem.mean()) if (d.m == m).any() else None for m in range(1, 11)]
    g = d.sur.dropna(); pk = d.loc[d.dem.idxmax()]
    D["stats"].append(dict(state=s, actual=s == "Uttarakhand", days=len(d), mean=r(d.dem.mean()), median=r(d.dem.median()), min=r(d.dem.min()), max=r(d.dem.max()),
        std=r(d.dem.std()), peak_date=pk.date.strftime("%d %b"), ratio=r(d.dem.max() / d.dem.mean()),
        gap=r(g.sum() / d.loc[g.index, "dem"].sum() * 100) if len(g) else None, short_days=int((g < 0).sum()), gap_n=len(g), first=d.date.min().strftime("%d %b"), last=d.date.max().strftime("%d %b")))
ov = pd.read_excel(P("outputs", "accuracy_above_90.xlsx"), sheet_name="Overall"); ps = pd.read_excel(P("outputs", "accuracy_above_90.xlsx"), sheet_name="Per state")
D["models"] = [[m, float(v)] for m, v in zip(ov.Model, ov["Accuracy % (100-MAPE)"])]
D["model_state"] = {s: [[m, float(v)] for m, v in zip(ps.Model, ps[s])] for s in S}
gb = pd.ExcelFile(P("outputs", "gradient_boosting_results.xlsx")); ga = gb.parse("Accuracy"); ga = ga.rename(columns={ga.columns[0]: "g"})
D["gb_acc"] = {x.g: dict(acc=r(x["Accuracy % (100-MAPE)"]), mae=r(x["MAE (MU)"]), n=int(x.Rows)) for _, x in ga.iterrows()}
gp = gb.parse("Predictions"); D["gb_pred"] = {s: dict(d=[x.strftime("%d %b") for x in gp[gp.state == s].date], a=[r(v) for v in gp[gp.state == s]["Actual demand (MU)"]], p=[r(v) for v in gp[gp.state == s]["Predicted"]]) for s in S}
gi = gb.parse("Input importance"); D["gb_imp"] = [[k, float(v)] for k, v in zip(gi.iloc[:, 0], gi.Importance)]
cats = ["Cereal","Millet","Pulse","Oilseed","Vegetable","Fruit","Cash crop"]; D["cats"] = cats
Y = "Estimated Yield (kg/ha)"
D["agri_state"] = [dict(state=s, n=int((a.State == s).sum()), area=r(a[a.State == s]["Cultivated Area (ha)"].sum(), 0), prod=r(a[a.State == s]["Estimated Production (tonnes)"].sum(), 0), yld=r(a[a.State == s][Y].mean(), 0)) for s in S]
D["yield_cat"] = {s: [r(a[(a.State == s) & (a["Crop Category"] == c)][Y].mean(), 0) for c in cats] for s in S}
def share(col):
    lv = sorted(a[col].unique()); return {"levels": lv, "data": {s: [r((a[a.State == s][col] == l).mean() * 100, 1) for l in lv] for s in S}}
D["climate"] = share("Climate Risk"); D["pest"] = share("Pest/Disease Pressure")
ep = pd.ExcelFile(P("outputs", "extra_trees_results.xlsx")); pr = ep.parse("Predictions")
D["et_scatter"] = {s: [[r(x[Y]), r(x["Predicted yield"]), x.Crop] for _, x in pr[pr.State == s].iterrows()] for s in S}
ea = ep.parse("Accuracy"); D["et_acc"] = [[x.Group, r(x.R2 * 100, 1), r(x["Accuracy % (100-MAPE)"], 1)] for _, x in ea.iterrows()]
ei = ep.parse("Feature importance").head(10); D["et_imp"] = [[k, float(v)] for k, v in zip(ei.iloc[:, 0], ei.Importance)]
am = pd.read_excel(P("outputs", "agri_all_models.xlsx"), sheet_name="Yield models"); D["agri_models"] = [[m, float(x), float(y)] for m, x, y in zip(am.Model, am.R2, am["Accuracy % (100-MAPE)"])]
D["n_above90"] = int((ov["Accuracy % (100-MAPE)"] >= 90).sum()); D["n_models"] = len(ov)
chart = open(P("code", "assets", "chart.umd.js"), encoding="utf-8").read().replace("</script", "<\\/script")
html = open(os.path.join(HERE, "dashboard_template.html"), encoding="utf-8").read().replace("/*__CHART__*/", chart).replace("/*__DATA__*/null", json.dumps(D))
os.makedirs(P("dashboard"), exist_ok=True); open(P("dashboard", "dashboard.html"), "w", encoding="utf-8").write(html); print("dashboard written:", round(len(html) / 1024), "KB")
