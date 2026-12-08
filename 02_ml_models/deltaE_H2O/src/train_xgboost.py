import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import dump
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, KFold
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

BASE_DIR = Path(__file__).resolve().parents[1]
USE_SCALER = False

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
    "E_H2O_eV": ["E_H2O_eV"],
    "E_H_plus_OH_eV": ["E_H_plus_OH_eV"]

}

SELECTED_FEATURE_GROUPS = [ "dband", "bader_avg", "band_gap", "ratio", "ox_avg", "valence_avg", "site_metal"] 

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

    y = df[target_col]
    x = df[feature_cols]
    return x, y, feature_cols


def load_x(csv_path: str, feature_cols):
    df = pd.read_csv(csv_path)
    missing_cols = [c for c in feature_cols if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing feature columns in {csv_path}: {missing_cols}")
    x = df[feature_cols]
    return df, x


def main() -> None:
    parser = argparse.ArgumentParser(description="XGBoost 10-fold CV + grid search on 80% set.")
    parser.add_argument("--train", type=str, default=str(BASE_DIR / "data" / "train_80.csv"))
    parser.add_argument("--val", type=str, default=str(BASE_DIR / "data" / "test_20.csv"))
    parser.add_argument("--target", type=str, default="label_deltaE_diss_eV")
    parser.add_argument("--model-out", type=str, default=str(BASE_DIR / "model" / "xgboost_model.joblib"))
    parser.add_argument("--metrics-out", type=str, default=str(BASE_DIR / "model" / "xgboost_metrics.json"))
    parser.add_argument("--all-data", type=str, default=str(BASE_DIR / "data" / "all_data.csv"))
    parser.add_argument("--pred-out", type=str, default=str(BASE_DIR / "model" / "all_600_predictions.csv"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n-jobs", type=int, default=-1)
    args = parser.parse_args()

    x_train, y_train, feature_cols = load_xy(args.train, args.target)
    x_val, y_val, _ = load_xy(args.val, args.target)

    if USE_SCALER:
        scaler = StandardScaler()
        x_train_used = scaler.fit_transform(x_train)
        x_val_used = scaler.transform(x_val)
    else:
        scaler = None
        x_train_used = x_train.values
        x_val_used = x_val.values

    base_model = XGBRegressor(
        objective="reg:squarederror",
        subsample=0.8,
        colsample_bytree=0.8,
        reg_alpha=0.1,
        reg_lambda=2,
        gamma=0.1,
        random_state=args.seed,
    )

    # param_grid = {
    #     "n_estimators": [100, 200, 300, 500],
    #     "max_depth": [3, 4, 5, 6],
    #     "learning_rate": [0.01, 0.03, 0.05, 0.1],
    #     "min_child_weight": [1, 3, 5, 7],
    # }

    param_grid = {
        "n_estimators": [600],
        "max_depth": [4],
        "learning_rate": [0.01],
        "min_child_weight": [1],
    }

    kf = KFold(n_splits=5, shuffle=True, random_state=args.seed)
    scoring = {
        "r2": "r2",
        "mae": "neg_mean_absolute_error",
        "rmse": "neg_root_mean_squared_error",
    }

    grid = GridSearchCV(
        estimator=base_model,
        param_grid=param_grid,
        scoring=scoring,
        refit="rmse",
        cv=kf,
        n_jobs=args.n_jobs,
        verbose=1,
        return_train_score=False,
    )
    grid.fit(x_train_used, y_train)

    best_params = grid.best_params_

    model = XGBRegressor(
        objective="reg:squarederror",
        subsample=0.8,
        colsample_bytree=0.8,
        reg_alpha=0.1,
        reg_lambda=2,
        gamma=0.1,
        random_state=args.seed,
        eval_metric=["rmse", "mae"],
        early_stopping_rounds=150,
        **best_params,
    )

    model.fit(
        x_train_used,
        y_train,
        eval_set=[(x_train_used, y_train), (x_val_used, y_val)],
        verbose=10,
    )

    val_pred = model.predict(x_val_used)
    val_r2 = r2_score(y_val, val_pred)
    val_mae = mean_absolute_error(y_val, val_pred)
    val_rmse = float(np.sqrt(mean_squared_error(y_val, val_pred)))

    best_idx = grid.best_index_
    cv_r2_mean = float(grid.cv_results_["mean_test_r2"][best_idx])
    cv_r2_std = float(grid.cv_results_["std_test_r2"][best_idx])
    cv_mae_mean = float(-grid.cv_results_["mean_test_mae"][best_idx])
    cv_rmse_mean = float(-grid.cv_results_["mean_test_rmse"][best_idx])

    evals_result = model.evals_result()

    Path(args.model_out).parent.mkdir(parents=True, exist_ok=True)
    dump(model, args.model_out)

    metrics = {
        "model": "xgboost",
        "target": args.target,
        "use_scaler": USE_SCALER,
        "selected_feature_groups": SELECTED_FEATURE_GROUPS,
        "feature_columns": feature_cols,
        "grid_refit_metric": "rmse",
        "best_params": best_params,
        "cv_r2_mean": cv_r2_mean,
        "cv_r2_std": cv_r2_std,
        "cv_mae_mean": cv_mae_mean,
        "cv_rmse_mean": cv_rmse_mean,
        "test_r2": float(val_r2),
        "test_mae": float(val_mae),
        "test_rmse": float(val_rmse),
        "best_iteration": int(model.best_iteration) if hasattr(model, "best_iteration") and model.best_iteration is not None else None,
        "evals_result": evals_result,
        "model_path": args.model_out,
    }


    Path(args.metrics_out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.metrics_out, "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)

    all_df, x_all = load_x(args.all_data, feature_cols)
    if USE_SCALER:
        x_all_used = scaler.transform(x_all)
    else:
        x_all_used = x_all.values
    all_pred = model.predict(x_all_used)

    pred_df = pd.DataFrame()
    if "sample_id" in all_df.columns:
        pred_df["sample_id"] = all_df["sample_id"]
    if args.target in all_df.columns:
        pred_df[args.target] = all_df[args.target]
    pred_df["predicted_" + args.target] = all_pred

    Path(args.pred_out).parent.mkdir(parents=True, exist_ok=True)
    pred_df.to_csv(args.pred_out, index=False)

    print("=== XGBoost ===")
    print(f"Best Params            : {metrics['best_params']}")
    print(f"10-fold CV mean R2     : {metrics['cv_r2_mean']:.6f}")
    print(f"10-fold CV mean MAE    : {metrics['cv_mae_mean']:.6f}")
    print(f"10-fold CV mean RMSE   : {metrics['cv_rmse_mean']:.6f}")
    print(f"Test R2          : {metrics['test_r2']:.6f}")
    print(f"Test MAE         : {metrics['test_mae']:.6f}")
    print(f"Test RMSE        : {metrics['test_rmse']:.6f}")
    print(f"Model saved            : {args.model_out}")
    print(f"Metrics saved          : {args.metrics_out}")
    print(f"All-data predictions   : {args.pred_out}")


if __name__ == "__main__":
    main()
