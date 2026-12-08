# Machine Learning Models for HEO Reaction Descriptor Prediction

This directory contains the 574-model DFT datasets, train/test splitting scripts, regression training scripts (XGBoost, Random Forest, MLP, SVR), SHAP interpretability scripts, and the trained XGBoost models (`xgboost_model.joblib`) for predicting the two catalytic activation descriptors:

- `deltaE_H2O/`: $\text{H}_2\text{O}$ dissociation descriptor ($\Delta E_{\text{H}_2\text{O}}$, in eV)
- `deltaG_O3/`: $\text{O}_3$ activation descriptor ($\Delta G_{*\text{O}_3}$, in eV)

---

## Directory Structure

```text
02_ml_models/
├── README.md
├── deltaE_H2O/
│   ├── data/
│   │   ├── all_data.csv              # 574 valid HEO models with features and ΔE_H2O labels
│   │   └── split_data.py             # Split all_data.csv into 80% train / 20% test sets
│   ├── model/
│   │   └── xgboost_model.joblib      # Trained XGBoost model (Test R^2 = 0.911)
│   └── src/
│       ├── train_xgboost.py          # XGBoost training with CV grid search & early stopping
│       ├── shap_analysis.py          # SHAP summary and bar feature-importance plots
│       ├── train_random_forest.py    # Random Forest baseline
│       ├── train_mlp.py              # Multilayer Perceptron (MLP) baseline
│       └── train_svr.py              # Support Vector Regression (SVR) baseline
└── deltaG_O3/
    ├── data/
    │   ├── all_data.csv              # 574 valid HEO models with features and ΔG_*O3 labels
    │   └── split_data.py             # Split all_data.csv into 80% train / 20% test sets
    ├── model/
    │   └── xgboost_model.joblib      # Trained XGBoost model (Test R^2 = 0.873)
    └── src/
        ├── train_xgboost.py          # XGBoost training with CV grid search & early stopping
        ├── shap_analysis.py          # SHAP summary and bar feature-importance plots
        ├── train_random_forest.py    # Random Forest baseline
        ├── train_mlp.py              # Multilayer Perceptron (MLP) baseline
        └── train_svr.py              # Support Vector Regression (SVR) baseline
```

---

## Quick Start

1. **Dependencies:** Python >= 3.9, `numpy`, `pandas`, `scikit-learn`, `xgboost`, `shap`, `joblib`, `matplotlib`.
2. **Generate the 80%/20% train/test split:**
   ```bash
   cd deltaE_H2O/data
   python split_data.py
   ```
3. **Train XGBoost (or baseline models) and run SHAP analysis:**
   ```bash
   cd ../src
   python train_xgboost.py
   python shap_analysis.py
   ```
4. **Repeat the same steps inside `deltaG_O3/`** to reproduce the $\Delta G_{*\text{O}_3}$ model and SHAP plots.
5. **Direct inference & reproducibility note:** Load the provided `model/xgboost_model.joblib` via `joblib.load(...)` with the 25 input features listed in `src/train_xgboost.py` to reproduce the exact manuscript test metrics ($\Delta E_{\text{H}_2\text{O}}$: $R^2 = 0.911$, $\text{MAE} = 0.117\text{ eV}$; $\Delta G_{*\text{O}_3}$: $R^2 = 0.873$, $\text{MAE} = 0.222\text{ eV}$). Retraining from scratch with `train_xgboost.py` under newer major versions of `xgboost` may produce minor floating-point or early-stopping variations.
