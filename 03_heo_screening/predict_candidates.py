import argparse
import json
from pathlib import Path

import pandas as pd
from joblib import load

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
    "E_H_plus_OH_eV": ["E_H_plus_OH_eV"],
}

SELECTED_FEATURE_GROUPS = ["dband", "bader_avg", "band_gap", "ratio", "ox_avg", "valence_avg", "site_metal"]


def get_feature_cols():
    invalid_groups = [g for g in SELECTED_FEATURE_GROUPS if g not in FEATURE_GROUP_COLUMNS]
    if invalid_groups:
        raise ValueError(f"Unknown feature groups in SELECTED_FEATURE_GROUPS: {invalid_groups}")

    feature_cols = []
    for group in SELECTED_FEATURE_GROUPS:
        for col in FEATURE_GROUP_COLUMNS[group]:
            if col not in feature_cols:
                feature_cols.append(col)
    return feature_cols


def main() -> None:
    parser = argparse.ArgumentParser(description="Load trained XGBoost model and predict ΔE_diss for input CSV.")
    parser.add_argument("--input", type=str, default=str(BASE_DIR / "data" / "132_data.csv"))
    parser.add_argument("--model", type=str, default=str(BASE_DIR / "model" / "xgboost_model.joblib"))
    parser.add_argument("--metrics", type=str, default=str(BASE_DIR / "model" / "xgboost_metrics.json"))
    parser.add_argument("--target", type=str, default="label_deltaE_diss_eV")
    parser.add_argument("--output", type=str, default=str(BASE_DIR / "predictions_132_deltaE_diss.csv"))
    args = parser.parse_args()

    df = pd.read_csv(args.input)

    feature_cols = get_feature_cols()
    metrics_path = Path(args.metrics)
    if metrics_path.exists():
        with open(metrics_path, "r", encoding="utf-8") as f:
            metrics = json.load(f)
        metrics_feature_cols = metrics.get("feature_columns")
        if metrics_feature_cols:
            feature_cols = metrics_feature_cols

    missing_cols = [c for c in feature_cols if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing feature columns in {args.input}: {missing_cols}")

    model = load(args.model)
    x = df[feature_cols]
    x_used = x.values if not USE_SCALER else x

    pred = model.predict(x_used)

    out_df = pd.DataFrame()
    if "sample_id" in df.columns:
        out_df["sample_id"] = df["sample_id"]
    if args.target in df.columns:
        out_df[args.target] = df[args.target]
    out_df["predicted_" + args.target] = pred

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(args.output, index=False)

    print(f"Input data     : {args.input}")
    print(f"Model loaded   : {args.model}")
    print(f"Rows predicted : {len(out_df)}")
    print(f"Output saved   : {args.output}")


if __name__ == "__main__":
    main()

