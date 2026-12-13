"""Export the combined electricity dataset as CSV (standard names, ISO dates, ACTUAL/SYNTHETIC label).
Usage: python make_csv.py <merged_electricity_xlsx> <out_csv>"""
import sys, pandas as pd
src, out = sys.argv[1], sys.argv[2]
d = pd.read_excel(src, sheet_name="Daily Data")
d.columns = ["date","state","state_generation_mu","central_share_mu","energy_availability_mu","gross_energy_demand_mu",
             "energy_surplus_shortage_mu","iex_pxil_purchase_mu","banking_power_mu","planned_emergency_outage_mu",
             "energy_overdrawal_mu","ui_rate_rs_per_unit","approx_amount_rs_crore"]
d["date"] = pd.to_datetime(d["date"]).dt.strftime("%Y-%m-%d")
d.insert(2, "data_type", d["state"].map(lambda s: "ACTUAL" if s == "Uttarakhand" else "SYNTHETIC"))
d["coverage"] = d["energy_availability_mu"].map(lambda v: "full_11_indicators" if pd.notna(v) else "reduced_6_indicators")
d = d.sort_values(["state", "date"])
assert not d.duplicated(["state", "date"]).any()
d.to_csv(out, index=False)
print(f"Saved {out}: {len(d)} rows"); print(d.groupby(["state","data_type","coverage"]).size().to_string())
