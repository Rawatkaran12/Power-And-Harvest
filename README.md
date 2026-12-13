# Power & Harvest — Electricity and Agriculture ML Project
Uttarakhand, Himachal Pradesh and Uttar Pradesh · Graphic Era Hill University · Team Avengers

## Open first
`dashboard/dashboard.html` — double-click it (works offline, no install). Tabs: Overview, Electricity, Agriculture.

## What is inside
| Folder | Contents |
|---|---|
| `dashboard/` | Interactive dashboard (one HTML file) |
| `data/` | `merged_electricity_2026_v2.xlsx` (772 daily rows, 3 states), `combined_electricity_dataset.csv` (same data, clean column names, ACTUAL/SYNTHETIC label), agriculture workbook (81 crop-district records) |
| `outputs/` | All graphs (PNG) and result tables (XLSX) |
| `code/` | Python scripts; `run_all.py` re-creates everything |

## Key graphs (in `outputs/`)
- `both_datasets_graphs.png` — electricity and agriculture models in one picture
- `state_comparison_electricity.png`, `monthly_trends_electricity.png`, `supply_gap_electricity.png`
- `accuracy_above_90.png` — 18 electricity models vs the 90% line (table: `accuracy_above_90.xlsx`)
- `gradient_boosting_graphs.png` — best electricity model, actual vs predicted
- `agri_model_accuracy.png` — 14 agriculture models and climate-risk classifiers (table: `agri_all_models.xlsx`)
- `extra_trees_graphs.png`, `agriculture_overview.png`

## Results
**Electricity (predict next-day gross demand; train Jan–Jul, test Aug–Oct 2026; accuracy = 100 − MAPE)**
| Model | All | Himachal | Uttar Pradesh | Uttarakhand |
|---|---|---|---|---|
| Gradient Boosting (recommended) | 92.5% | 90.8% | 92.4% | 94.0% |

16 of 18 setups pass 90% overall. A plain 7-day average scores 92.7%, so the models add little beyond it.

**Agriculture (predict crop yield; 5×5-fold cross-validation, pooled predictions)**
Extra Trees: R² 0.904 (accuracy 83.4% by 100 − MAPE). Only Lasso (0.915), Extra Trees and Decision Tree (0.904) pass 0.90 on R²; no model passes 90% on 100 − MAPE. Climate-risk classification reaches only about 40% (chance is 33%).

## Limits (please state these in the report)
1. Only Uttarakhand electricity is actual government data. Himachal Pradesh, Uttar Pradesh and all agriculture data are synthetic, so results show the method works, not how the real states perform.
2. Electricity R² is high only because states differ in size; inside one state it is near zero or negative.
3. Agriculture accuracy mostly reflects crop identity (vegetables and sugarcane vs cereals).
4. Uttarakhand: no May–June data, October covers 1–14 only, and July–October reports only 6 of 11 measures.
5. No population or distribution-loss data exists, so per-capita use and losses are not computed.

## How to run
```
pip install -r code/requirements.txt
python code/run_all.py        # a few minutes; rebuilds outputs/ and dashboard/
```
Single scripts: see the first lines of each file in `code/`. Chart.js 4.4.1 (MIT) is bundled in `code/assets/`.
