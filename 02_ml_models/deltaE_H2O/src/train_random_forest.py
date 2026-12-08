import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import dump
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler

BASE_DIR = Path(__file__).resolve().parents[1]

RF_N_ESTIMATORS = 500

RF_MAX_DEPTH = None
RF_MIN_SAMPLES_SPLIT = 2
RF_MIN_SAMPLES_LEAF = 1
CV_FOLDS = 5
SAVE_MODEL = False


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


def get_selected_feature_cols(df: pd.DataFrame):
    feature_cols = []
    for group in SELECTED_FEATURE_GROUPS:
        if group not in FEATURE_GROUP_COLUMNS:
            raise ValueError(f"Unknown feature group: {group}")
        feature_cols.extend(FEATURE_GROUP_COLUMNS[group])
    if not feature_cols:
        raise ValueError("No feature groups selected. Please set SELECTED_FEATURE_GROUPS.")
    missing = [col for col in feature_cols if col not in df.columns]
    if missing:
        raise ValueError(f"Missing feature columns: {missing}")
    return feature_cols


def load_xy(csv_path: str, target_col: str):
    df = pd.read_csv(csv_path)
    if target_col not in df.columns:
        raise ValueError(f"Target column '{target_col}' not in {csv_path}")
    feature_cols = get_selected_feature_cols(df)
    y = df[target_col]
    x = df[feature_cols]
    return x, y


def resolve_all_data_path(all_data_arg: str) -> Path:
    candidate = Path(all_data_arg)
    if candidate.exists():
        return candidate

    default_in_folder = BASE_DIR / "data" / "all_data.csv"
    if default_in_folder.exists():
        return default_in_folder

    matched = sorted(BASE_DIR.parent.glob("data/all_data.csv"))
    if matched:
        return matched[0]

    raise FileNotFoundError(f"All-data CSV not found: {all_data_arg}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Random Forest 10-fold CV on 80% set.")
    parser.add_argument("--train", type=str, default=str(BASE_DIR / "data" / "train_80.csv"))
    parser.add_argument("--val", type=str, default=str(BASE_DIR / "data" / "test_20.csv"))
    parser.add_argument("--target", type=str, default="label_deltaE_diss_eV")
    parser.add_argument("--model-out", type=str, default=str(BASE_DIR / "model" / "random_forest_model.joblib"))
    parser.add_argument("--metrics-out", type=str, default=str(BASE_DIR / "model" / "random_forest_metrics.json"))
    parser.add_argument("--cv-dir", type=str, default=str(BASE_DIR / "cv_results"))
    parser.add_argument("--cv-file", type=str, default="cv_results.csv")
    parser.add_argument("--all-data", type=str, default=str(BASE_DIR / "data" / "all_data.csv"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    x_train, y_train = load_xy(args.train, args.target)
    x_val, y_val = load_xy(args.val, args.target)

    model = Pipeline(
        [
            ("scaler", MinMaxScaler()),
            (
                "rf",
                RandomForestRegressor(
                    n_estimators=RF_N_ESTIMATORS,
                    max_depth=RF_MAX_DEPTH,
                    min_samples_split=RF_MIN_SAMPLES_SPLIT,
                    min_samples_leaf=RF_MIN_SAMPLES_LEAF,
                    random_state=args.seed,
                    n_jobs=-1,
                ),
            ),
        ]
    )

    model.fit(x_train, y_train)
    val_pred = model.predict(x_val)
    val_r2 = r2_score(y_val, val_pred)
    val_mae = mean_absolute_error(y_val, val_pred)
    val_rmse = float(np.sqrt(mean_squared_error(y_val, val_pred)))

    kf = KFold(n_splits=CV_FOLDS, shuffle=True, random_state=args.seed)
    scores = cross_validate(
        model,
        x_train,
        y_train,
        cv=kf,
        scoring=("r2", "neg_mean_absolute_error", "neg_root_mean_squared_error"),
        n_jobs=-1,
    )

    if SAVE_MODEL:
        Path(args.model_out).parent.mkdir(parents=True, exist_ok=True)
        dump(model, args.model_out)

    metrics = {
        "model": "random_forest",
        "target": args.target,
        "cv_r2_mean": float(scores["test_r2"].mean()),
        "cv_r2_std": float(scores["test_r2"].std()),
        "cv_mae_mean": float(-scores["test_neg_mean_absolute_error"].mean()),
        "cv_rmse_mean": float(-scores["test_neg_root_mean_squared_error"].mean()),
        "test_r2": float(val_r2),
        "test_mae": float(val_mae),
        "test_rmse": float(val_rmse),
        "model_path": args.model_out if SAVE_MODEL else "",
    }
    Path(args.metrics_out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.metrics_out, "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)

    cv_dir = Path(args.cv_dir)
    cv_dir.mkdir(parents=True, exist_ok=True)
    cv_file_path = cv_dir / args.cv_file
    new_row = pd.DataFrame(
        [
            {
                "model": "random-forest",
                "target": args.target,
                "cv_r2_mean": metrics["cv_r2_mean"],
                "cv_r2_std": metrics["cv_r2_std"],
                "cv_mae_mean": metrics["cv_mae_mean"],
                "cv_rmse_mean": metrics["cv_rmse_mean"],
                "test_r2": metrics["test_r2"],
                "test_mae": metrics["test_mae"],
                "test_rmse": metrics["test_rmse"],
            }
        ]
    )
    if cv_file_path.exists():
        old_df = pd.read_csv(cv_file_path)
        pd.concat([new_row, old_df], ignore_index=True).to_csv(cv_file_path, index=False)
    else:
        new_row.to_csv(cv_file_path, index=False)

    all_data_path = resolve_all_data_path(args.all_data)
    all_df = pd.read_csv(all_data_path)
    if "sample_id" not in all_df.columns:
        raise ValueError("Column 'sample_id' is required in all-data CSV.")
    if args.target not in all_df.columns:
        raise ValueError(f"Target column '{args.target}' not found in all-data CSV.")
    all_feature_cols = get_selected_feature_cols(all_df)
    all_x = all_df[all_feature_cols]
    all_pred = model.predict(all_x)
    all_pred_df = pd.DataFrame(
        {
            "sample_id": all_df["sample_id"],
            "label-y": all_df[args.target],
            "pred-y": all_pred,
        }
    )
    all_pred_path = cv_dir / "random-forest-all-data.csv"
    all_pred_df.to_csv(all_pred_path, index=False)

    print("=== Random Forest ===")
    print(f"CV mean R2            : {metrics['cv_r2_mean']:.6f}")
    print(f"CV mean MAE           : {metrics['cv_mae_mean']:.6f}")
    print(f"CV mean RMSE          : {metrics['cv_rmse_mean']:.6f}")
    print(f"Test R2               : {metrics['test_r2']:.6f}")
    print(f"Test MAE              : {metrics['test_mae']:.6f}")
    print(f"Test RMSE             : {metrics['test_rmse']:.6f}")
    print(f"Model saved           : {args.model_out if SAVE_MODEL else 'disabled (SAVE_MODEL=False)'}")
    print(f"Metrics saved         : {args.metrics_out}")
    print(f"CV result written: {cv_file_path}")
    print(f"All-data prediction written: {all_pred_path}")


if __name__ == "__main__":
    main()
