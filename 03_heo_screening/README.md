# Multi-Objective Pareto Screening of 196 Six-Component HEO Candidates

This directory contains the inference script, the 196-candidate predicted descriptor table (`196_result.xlsx`), and the Pareto-front screening script (`pareto_screening_analysis.py`) used to identify HEO-195 (balanced), HEO-116 ($\text{H}_2\text{O}$-activation favored), and HEO-54 ($\text{O}_3$-activation favored).

---

## Files

- `196_result.xlsx`: Predicted $\Delta E_{\text{H}_2\text{O}}$ and $\Delta G_{*\text{O}_3}$ values (in eV) for the 196 six-component (Ti–V–Cr–Nb–Mo–W) HEO candidate compositions.
- `predict_candidates.py`: Inference script to load a trained XGBoost model from `../02_ml_models/` and predict $\Delta E_{\text{H}_2\text{O}}$ or $\Delta G_{*\text{O}_3}$ for any candidate feature CSV.
- `pareto_screening_analysis.py`: Performs min–max normalization, Pareto-front identification, ideal-point Euclidean distance ranking, and outputs the ranked table (`pareto_screening_results.csv` / `.xlsx`), summary (`pareto_summary.txt`), and publication-style scatter plots (`pareto_scatter_raw.png`, `pareto_scatter_normalized.png`, `pareto_scatter_normalized_no_sample_labels.png`, and `pareto_legend.png`). Can be executed from any working directory.

---

## Usage

```bash
# Run Pareto-front and ideal-point ranking on the 196 candidates
python pareto_screening_analysis.py

# Optional: run XGBoost inference on any 25-feature CSV (e.g., using all_data.csv to verify)
python predict_candidates.py \
  --input ../02_ml_models/deltaE_H2O/data/all_data.csv \
  --model ../02_ml_models/deltaE_H2O/model/xgboost_model.joblib \
  --target label_deltaE_diss_eV \
  --output predictions_deltaE.csv
```
