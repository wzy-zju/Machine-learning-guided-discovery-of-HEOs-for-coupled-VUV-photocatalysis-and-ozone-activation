# Multi-Objective Pareto Screening of Six-Component HEO Candidates

This directory contains the candidate inference script (`predict_candidates.py`) and the multi-objective Pareto-front screening script (`pareto_screening_analysis.py`) used to identify HEO-195 (balanced), HEO-116 ($\text{H}_2\text{O}$-activation favored), and HEO-54 ($\text{O}_3$-activation favored).

---

## Files

- `predict_candidates.py`: Inference script to load a trained XGBoost model from `../02_ml_models/` and predict $\Delta E_{\text{H}_2\text{O}}$ or $\Delta G_{*\text{O}_3}$ for any 25-feature candidate CSV.
- `pareto_screening_analysis.py`: Reads a combined candidate prediction Excel file (`196_result.xlsx`, containing columns `sample_id`, `predicted_label_deltaG_O3_eV`, and `predicted_label_deltaE_diss_eV`), performs min–max normalization, Pareto-front identification, and ideal-point Euclidean distance ranking, and outputs the ranked table (`pareto_screening_results.csv` / `.xlsx`), summary (`pareto_summary.txt`), and scatter plots.

---

## Usage

```bash
# 1. Run XGBoost inference on a 25-feature candidate CSV
python predict_candidates.py \
  --input candidates.csv \
  --model ../02_ml_models/deltaE_H2O/model/xgboost_model.joblib \
  --target label_deltaE_diss_eV \
  --output predictions_deltaE.csv

# 2. Run Pareto-front and ideal-point ranking on the combined candidate predictions (196_result.xlsx)
python pareto_screening_analysis.py
```
