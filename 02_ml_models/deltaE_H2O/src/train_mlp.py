import argparse
import json
from pathlib import Path

import warnings
from sklearn.exceptions import ConvergenceWarning

import numpy as np
import pandas as pd
from joblib import dump
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, KFold
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler


warnings.filterwarnings("ignore", category=ConvergenceWarning)
BASE_DIR = Path(__file__).resolve().parents[1]

FEATURE_GROUP_COLUMNS = {
    "dband": ["surface_avg_dband"],
    "bader": ["bader_Fe", "bader_Ti", "bader_V", "bader_Cr", "bader_Nb", "bader_Mo", "bader_W", "bader_Cu", "bader_Al", "bader_Mn"],
    "band_gap": ["band_gap"],
    "ratio": ["ratio_Fe", "ratio_Ti", "ratio_V", "ratio_Cr", "ratio_Nb", "ratio_Mo", "ratio_W", "ratio_Cu", "ratio_Al", "ratio_Mn"],
    "ox": ["ox_Fe", "ox_Ti", "ox_V", "ox_Cr", "ox_Nb", "ox_Mo", "ox_W", "ox_Cu", "ox_Al", "ox_Mn"],
    "valence": ["valence_Fe", "valence_Ti", "valence_V", "valence_Cr", "valence_Nb", "valence_Mo", "valence_W", "valence_Cu", "valence_Al", "valence_Mn"],
    "bader_avg": ["bader_avg_Fe_Mn"],
    "ratio_avg": ["ratio_avg_Fe_Mn"],
    "ox_avg": ["ox_avg_Fe_Mn"],
    "valence_avg": ["valence_avg_Fe_Mn"],
    "site_metal_distance_to_h2o_O": ["site_metal_distance_to_h2o_O"],
    "site_metal": ["site_Fe", "site_Ti", "site_V", "site_Cr", "site_Nb", "site_Mo", "site_W", "site_Cu", "site_Al", "site_Mn"],
    "site_valence_electrons": ["site_valence_electrons"],
    "site_bader_charge": ["site_bader_charge"],
}

SELECTED_FEATURE_GROUPS = [
    "dband", "bader_avg", "band_gap", "ratio",
    "site_metal_distance_to_h2o_O", "site_metal", "site_valence_electrons", "site_bader_charge"
]
# SELECTED_FEATURE_GROUPS = ["dband", "bader", "band_gap", "ratio", "ox", "valence", "bader_avg", "ratio_avg", "ox_avg", "valence_avg"]


def load_xy(csv_path: str, target_col: str):
    df = pd.read_csv(csv_path)
    if target_col not in df.columns:
        raise ValueError(f"Target column '{target_col}' not in {csv_path}")

    invalid_groups = [g for g in SELECTED_FEATURE_GROUPS if g not in FEATURE_GROUP_COLUMNS]
    if invalid_groups:
        raise ValueError(f"Unknown feature groups in SELECTED_FEATURE_GROUPS: {invalid_groups}")

    feature_cols = []
    for group in SELECTED_FEATURE_GROUPS:
        for col in FEATURE_GROUP_COLUMNS[group]:
            if col not in feature_cols:
                feature_cols.append(col)

    missing_cols = [c for c in feature_cols if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing feature columns in {csv_path}: {missing_cols}")

    x = df[feature_cols].replace([np.inf, -np.inf], np.nan)
    y = df[target_col]

    valid_mask = y.notna()
    if valid_mask.sum() != len(y):
        print(f"[WARN] {csv_path}: dropped {len(y) - valid_mask.sum()} rows with NaN target '{target_col}'.")
    x = x.loc[valid_mask]
    y = y.loc[valid_mask]
    return x, y, feature_cols


def calc_metrics(y_true, y_pred):
    return {
        "r2": float(r2_score(y_true, y_pred)),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="MLP 10-fold CV + feature-group selection + periodic train/test logs.")
    parser.add_argument("--train", type=str, default=str(BASE_DIR / "data" / "train_80.csv"))
    parser.add_argument("--val", type=str, default=str(BASE_DIR / "data" / "test_20.csv"))
    parser.add_argument("--target", type=str, default="label_deltaE_diss_eV")
    parser.add_argument("--model-out", type=str, default=str(BASE_DIR / "model" / "mlp_model.joblib"))
    parser.add_argument("--metrics-out", type=str, default=str(BASE_DIR / "model" / "mlp_metrics.json"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n-jobs", type=int, default=-1)
    parser.add_argument("--epochs", type=int, default=500)
    parser.add_argument("--log-every", type=int, default=20)
    args = parser.parse_args()

    x_train, y_train, feature_cols = load_xy(args.train, args.target)
    x_val, y_val, _ = load_xy(args.val, args.target)

    cv_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            (
                "mlp",
                MLPRegressor(
                    max_iter=500,
                    random_state=args.seed,
                    early_stopping=True,
                    n_iter_no_change=30,
                ),
            ),
        ]
    )

    # param_grid = {
    #     "mlp__hidden_layer_sizes": [(64, 32), (128, 64), (128, 64, 32)],
    #     "mlp__alpha": [1e-5, 1e-4, 1e-3],
    #     "mlp__learning_rate_init": [1e-3, 3e-4],
    #     "mlp__batch_size": [16, 32],
    # }


    param_grid = {
        "mlp__hidden_layer_sizes": [(128, 64, 32)],
        "mlp__alpha": [1e-4],
        "mlp__learning_rate_init": [1e-3],
        "mlp__batch_size": [32],
    }

    kf = KFold(n_splits=10, shuffle=True, random_state=args.seed)
    scoring = {
        "r2": "r2",
        "mae": "neg_mean_absolute_error",
        "rmse": "neg_root_mean_squared_error",
    }

    grid = GridSearchCV(
        estimator=cv_pipeline,
        param_grid=param_grid,
        scoring=scoring,
        refit="rmse",
        cv=kf,
        n_jobs=args.n_jobs,
        verbose=1,
        return_train_score=False,
    )
    grid.fit(x_train, y_train)

    best_params = grid.best_params_

    imputer = SimpleImputer(strategy="median")
    scaler = StandardScaler()
    x_train_imputed = imputer.fit_transform(x_train)
    x_val_imputed = imputer.transform(x_val)
    x_train_scaled = scaler.fit_transform(x_train_imputed)
    x_val_scaled = scaler.transform(x_val_imputed)

    final_model = MLPRegressor(
        hidden_layer_sizes=best_params["mlp__hidden_layer_sizes"],
        alpha=best_params["mlp__alpha"],
        learning_rate_init=best_params["mlp__learning_rate_init"],
        batch_size=best_params["mlp__batch_size"],
        solver="adam",
        max_iter=1,
        warm_start=True,
        random_state=args.seed,
        shuffle=True,
    )

    history = []
    for epoch in range(1, args.epochs + 1):
        final_model.fit(x_train_scaled, y_train)
        if epoch % args.log_every == 0 or epoch == 1 or epoch == args.epochs:
            train_pred = final_model.predict(x_train_scaled)
            val_pred = final_model.predict(x_val_scaled)
            train_metrics = calc_metrics(y_train, train_pred)
            val_metrics = calc_metrics(y_val, val_pred)
            history.append(
                {
                    "epoch": epoch,
                    "train": train_metrics,
                    "test": val_metrics,
                }
            )
            print(
                f"[Epoch {epoch:4d}] "
                f"Train R2={train_metrics['r2']:.4f}, MAE={train_metrics['mae']:.4f}, RMSE={train_metrics['rmse']:.4f} | "
                f"Test R2={val_metrics['r2']:.4f}, MAE={val_metrics['mae']:.4f}, RMSE={val_metrics['rmse']:.4f}"
            )

    val_pred = final_model.predict(x_val_scaled)
    test_metrics = calc_metrics(y_val, val_pred)

    best_idx = grid.best_index_
    cv_r2_mean = float(grid.cv_results_["mean_test_r2"][best_idx])
    cv_r2_std = float(grid.cv_results_["std_test_r2"][best_idx])
    cv_mae_mean = float(-grid.cv_results_["mean_test_mae"][best_idx])
    cv_rmse_mean = float(-grid.cv_results_["mean_test_rmse"][best_idx])

    Path(args.model_out).parent.mkdir(parents=True, exist_ok=True)
    dump({"imputer": imputer, "scaler": scaler, "model": final_model, "feature_cols": feature_cols}, args.model_out)

    metrics = {
        "model": "mlp",
        "target": args.target,
        "selected_feature_groups": SELECTED_FEATURE_GROUPS,
        "feature_columns": feature_cols,
        "grid_refit_metric": "rmse",
        "best_params": best_params,
        "cv_r2_mean": cv_r2_mean,
        "cv_r2_std": cv_r2_std,
        "cv_mae_mean": cv_mae_mean,
        "cv_rmse_mean": cv_rmse_mean,
        "test_r2": test_metrics["r2"],
        "test_mae": test_metrics["mae"],
        "test_rmse": test_metrics["rmse"],
        "epochs": args.epochs,
        "log_every": args.log_every,
        "training_history": history,
        "model_path": args.model_out,
    }
    Path(args.metrics_out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.metrics_out, "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)

    print("=== MLP ===")
    print(f"Best Params            : {metrics['best_params']}")
    print(f"10-fold CV mean R2     : {metrics['cv_r2_mean']:.6f}")
    print(f"10-fold CV mean MAE    : {metrics['cv_mae_mean']:.6f}")
    print(f"10-fold CV mean RMSE   : {metrics['cv_rmse_mean']:.6f}")
    print(f"Test R2                : {metrics['test_r2']:.6f}")
    print(f"Test MAE               : {metrics['test_mae']:.6f}")
    print(f"Test RMSE              : {metrics['test_rmse']:.6f}")
    print(f"Model saved            : {args.model_out}")
    print(f"Metrics saved          : {args.metrics_out}")


if __name__ == "__main__":
    main()
