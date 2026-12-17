# Machine Learning Models for HEO Reaction Descriptor Prediction

This directory contains the train/test splitting scripts, regression training scripts (XGBoost, Random Forest, MLP, SVR), SHAP interpretability scripts, and the trained XGBoost models (`xgboost_model.joblib`) for predicting the two catalytic activation descriptors:

- `deltaE_H2O/`: $\text{H}_2\text{O}$ dissociation descriptor ($\Delta E_{\text{H}_2\text{O}}$, in eV)
- `deltaG_O3/`: $\text{O}_3$ activation descriptor ($\Delta G_{*\text{O}_3}$, in eV)

---

## Directory Structure

```text
02_ml_models/
├── README.md
├── deltaE_H2O/
│   ├── data/
│   │   └── split_data.py             # Split input CSV into 80% train / 20% test sets
│   ├── model/
│   │   └── xgboost_model.joblib      # Trained XGBoost model for ΔE_H2O
│   └── src/
│       ├── train_xgboost.py          # XGBoost training with CV grid search & early stopping
│       ├── shap_analysis.py          # SHAP summary and bar feature-importance plots
│       ├── train_random_forest.py    # Random Forest baseline
│       ├── train_mlp.py              # Multilayer Perceptron (MLP) baseline
│       └── train_svr.py              # Support Vector Regression (SVR) baseline
└── deltaG_O3/
    ├── data/
    │   └── split_data.py             # Split input CSV into 80% train / 20% test sets
    ├── model/
    │   └── xgboost_model.joblib      # Trained XGBoost model for ΔG_*O3
    └── src/
        ├── train_xgboost.py          # XGBoost training with CV grid search & early stopping
        ├── shap_analysis.py          # SHAP summary and bar feature-importance plots
        ├── train_random_forest.py    # Random Forest baseline
        ├── train_mlp.py              # Multilayer Perceptron (MLP) baseline
        └── train_svr.py              # Support Vector Regression (SVR) baseline
```

---

## Input Feature Format (25 Features)

Both trained XGBoost models take the following 25 structural and electronic descriptors (in order):

1. `surface_avg_dband`, `bader_avg_Fe_Mn`, `band_gap`
2. Elemental fractions (10): `ratio_Fe`, `ratio_Ti`, `ratio_V`, `ratio_Cr`, `ratio_Nb`, `ratio_Mo`, `ratio_W`, `ratio_Cu`, `ratio_Al`, `ratio_Mn`
3. `ox_avg_Fe_Mn`, `valence_avg_Fe_Mn`
4. Active-site one-hot encoding (10): `site_Fe`, `site_Ti`, `site_V`, `site_Cr`, `site_Nb`, `site_Mo`, `site_W`, `site_Cu`, `site_Al`, `site_Mn`

Target column names expected by the training scripts are `label_deltaE_diss_eV` (in `deltaE_H2O/`) and `label_deltaG_O3_eV` (in `deltaG_O3/`).

---

## Quick Start

1. **Dependencies:** Python >= 3.9, `numpy`, `pandas`, `scikit-learn`, `xgboost`, `shap`, `joblib`, `matplotlib`.
2. **Direct inference with the trained XGBoost models:** Load `model/xgboost_model.joblib` via `joblib.load(...)` and pass an `(N, 25)` feature array ordered as listed above (or use `../03_heo_screening/predict_candidates.py`).
3. **Training from scratch on an extracted descriptor CSV (`data/all_data.csv`):**
   ```bash
   cd deltaE_H2O/data
   python split_data.py
   cd ../src
   python train_xgboost.py
   python shap_analysis.py
   ```
   Repeat the same steps inside `deltaG_O3/` for $\Delta G_{*\text{O}_3}$.
