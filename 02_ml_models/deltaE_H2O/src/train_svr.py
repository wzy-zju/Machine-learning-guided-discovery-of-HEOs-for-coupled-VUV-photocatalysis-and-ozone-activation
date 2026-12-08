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


def load_xy(csv_path: str, target_col: str):
    df = pd.read_csv(csv_path)
    if target_col not in df.columns:
        raise ValueError(f"Target column '{target_col}' not in {csv_path}")
    if "surface_avg_dband" not in df.columns or "valence_Mn" not in df.columns:
        raise ValueError("Required feature range surface_avg_dband..valence_Mn not found.")
    feature_cols = df.loc[:, "surface_avg_dband":"valence_Mn"].columns.tolist()
    y = df[target_col]
    x = df[feature_cols]
    return x, y


def main() -> None:
    parser = argparse.ArgumentParser(description="SVR 10-fold CV on 80% set.")
    parser.add_argument("--train", type=str, default=str(BASE_DIR / "data" / "train_80.csv"))
    parser.add_argument("--val", type=str, default=str(BASE_DIR / "data" / "val_20.csv"))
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
        "cv_r2_mean": float(scores["test_r2"].mean()),
        "cv_r2_std": float(scores["test_r2"].std()),
        "cv_mae_mean": float(-scores["test_neg_mean_absolute_error"].mean()),
        "cv_rmse_mean": float(-scores["test_neg_root_mean_squared_error"].mean()),
        "val_r2": float(val_r2),
        "val_mae": float(val_mae),
        "val_rmse": float(val_rmse),
        "model_path": args.model_out,
    }
    Path(args.metrics_out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.metrics_out, "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)

    print("=== SVR ===")
    print(f"Validation R2 (train80 -> val20): {val_r2:.6f}")
    print(f"CV R2 mean/std: {scores['test_r2'].mean():.6f} / {scores['test_r2'].std():.6f}")
    print(
        "CV MAE mean/std: "
        f"{-scores['test_neg_mean_absolute_error'].mean():.6f} / "
        f"{scores['test_neg_mean_absolute_error'].std():.6f}"
    )
    print(
        "CV RMSE mean/std: "
        f"{-scores['test_neg_root_mean_squared_error'].mean():.6f} / "
        f"{scores['test_neg_root_mean_squared_error'].std():.6f}"
    )
    print(f"Model saved: {args.model_out}")
    print(f"Metrics saved: {args.metrics_out}")


if __name__ == "__main__":
    main()
