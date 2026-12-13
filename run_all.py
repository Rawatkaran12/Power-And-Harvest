"""Run the whole project: models -> graphs -> dashboard. Usage (from anywhere): python code/run_all.py
Needs: pip install -r code/requirements.txt   (takes a few minutes)"""
import os, subprocess, sys
H = os.path.dirname(os.path.abspath(__file__)); O = os.path.join(H, "..", "outputs"); D = os.path.join(H, "..", "data")
E_ = os.path.join(D, "merged_electricity_2026_v2.xlsx"); A_ = os.path.join(D, "uttarakhand_himachal_up_synthetic_agriculture_2025_26.xlsx")
os.makedirs(O, exist_ok=True)
steps = [("make_csv.py", [E_, os.path.join(D, "combined_electricity_dataset.csv")]), ("gradient_boosting_electricity.py", [E_]), ("extra_trees_agri.py", [A_]),
         ("accuracy90.py", [E_]), ("agri_models_pooled.py", [A_]), ("extra_graphs.py", [E_, A_]), ("combine_graphs.py", []), ("build_dashboard.py", [])]
for s, args in steps:
    print(f"\n=== {s} ==="); r = subprocess.run([sys.executable, os.path.join(H, s)] + args, cwd=O)
    if r.returncode: sys.exit(f"{s} failed")
print("\nDone. Open dashboard/dashboard.html in a browser; graphs and result files are in outputs/.")
