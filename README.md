# Machine-Learning-Guided Discovery of High-Entropy Oxides for Coupled VUV Photocatalysis and Ozone Activation

This repository provides the computational workflow, datasets, machine-learning training scripts, trained XGBoost models, and Pareto-front screening code supporting the manuscript:

> **Machine-learning-guided discovery of high-entropy oxides for coupled VUV photocatalysis and ozone activation in gaseous toluene oxidation**

---

## Repository Overview

```text
.
├── 01_dft_workflow/    # VASP high-throughput slab generation, adsorption placement, and descriptor extraction scripts
├── 02_ml_models/       # 574-model DFT datasets, train/test split, XGBoost/RF/MLP/SVR training, SHAP analysis, and trained XGBoost models
└── 03_heo_screening/   # Candidate inference script, 196-candidate predictions, and Pareto-front ideal-point screening
```

Please see the `README.md` inside each subdirectory for detailed usage instructions.

## Software Requirements

- Python >= 3.9
- `numpy`, `pandas`, `scikit-learn`, `xgboost`, `shap`, `joblib`, `matplotlib`, `openpyxl`
- `pymatgen` (for `01_dft_workflow/`)
- VASP 5.4.4 (for running DFT calculations; see Supporting Information Section S1 and Table S2 for full settings)
