import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import dump
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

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
    "E_H2O_eV": ["E_H2O_eV"],
    "E_H_plus_OH_eV": ["E_H_plus_OH_eV"],
}

SELECTED_FEATURE_GROUPS = ["dband", "bader_avg", "band_gap", "ratio", "ox_avg", "valence_avg", "site_metal"]


def get_selected_feature_cols(df: pd.DataFrame):
    feature_cols = []
    for group in SELECTED_FEATURE_GROUPS:
        if group not in FEATURE_GROUP_COLUMNS:
            raise ValueError(f"Unknown feature group: {group}")
        for col in FEATURE_GROUP_COLUMNS[group]:
            if col not in feature_cols:
                feature_cols.append(col)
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


def main() -> None:
    parser = argparse.ArgumentParser(description="SVR 10-fold CV on 80% set.")
    parser.add_argument("--train", type=str, default=str(BASE_DIR / "data" / "train_80.csv"))
    parser.add_argument("--val", type=str, default=str(BASE_DIR / "data" / "test_20.csv"))
    parser.add_argument("--target", type=str, default="label_deltaE_diss_eV")
    parser.add_argument("--model-out", type=str, default=str(BASE_DIR / "model" / "svr_model.joblib"))
    parser.add_argument("--metrics-out", type=str, default=str(BASE_DIR / "model" / "svr_metrics.json"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    x_train, y_train = load_xy(args.train, args.target)
    x_val, y_val = load_xy(args.val, args.target)

    model = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("svr", SVR(C=10.0, epsilon=0.1, kernel="rbf", gamma="scale")),
        ]
    )

    model.fit(x_train, y_train)
    val_pred = model.predict(x_val)
    val_r2 = r2_score(y_val, val_pred)
    val_mae = mean_absolute_error(y_val, val_pred)
    val_rmse = float(np.sqrt(mean_squared_error(y_val, val_pred)))

    kf = KFold(n_splits=10, shuffle=True, random_state=args.seed)
    scores = cross_validate(
        model,
        x_train,
        y_train,
        cv=kf,
        scoring=("r2", "neg_mean_absolute_error", "neg_root_mean_squared_error"),
        n_jobs=-1,
    )

    Path(args.model_out).parent.mkdir(parents=True, exist_ok=True)
    dump(model, args.model_out)

    metrics = {
        "model": "svr",
        "target": args.target,
        "selected_feature_groups": SELECTED_FEATURE_GROUPS,
        "cv_r2_mean": float(scores["test_r2"].mean()),
        "cv_r2_std": float(scores["test_r2"].std()),
        "cv_mae_mean": float(-scores["test_neg_mean_absolute_error"].mean()),
        "cv_rmse_mean": float(-scores["test_neg_root_mean_squared_error"].mean()),
        "test_r2": float(val_r2),
        "test_mae": float(val_mae),
        "test_rmse": float(val_rmse),
        "model_path": args.model_out,
    }
    Path(args.metrics_out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.metrics_out, "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)

    print("=== SVR ===")
    print(f"Test R2 (train80 -> test20): {val_r2:.6f}")
    print(f"Test MAE                   : {val_mae:.6f}")
    print(f"Test RMSE                  : {val_rmse:.6f}")
    print(f"CV R2 mean/std             : {scores['test_r2'].mean():.6f} / {scores['test_r2'].std():.6f}")
    print(
        "CV MAE mean/std            : "
        f"{-scores['test_neg_mean_absolute_error'].mean():.6f} / "
        f"{scores['test_neg_mean_absolute_error'].std():.6f}"
    )
    print(
        "CV RMSE mean/std           : "
        f"{-scores['test_neg_root_mean_squared_error'].mean():.6f} / "
        f"{scores['test_neg_root_mean_squared_error'].std():.6f}"
    )
    print(f"Model saved                : {args.model_out}")
    print(f"Metrics saved              : {args.metrics_out}")


if __name__ == "__main__":
    main()
