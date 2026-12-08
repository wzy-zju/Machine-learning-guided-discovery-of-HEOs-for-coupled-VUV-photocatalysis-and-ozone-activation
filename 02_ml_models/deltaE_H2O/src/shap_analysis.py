import argparse
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator
import pandas as pd
import shap

BASE_DIR = Path(__file__).resolve().parents[1]
DEFAULT_FONT_FAMILY = "Arial"
DEFAULT_FONT_SIZE = 18
DEFAULT_FONT_WEIGHT = "bold"
X_AXIS_LINEWIDTH = 2.5
SUMMARY_X_TICK_INTERVAL = 0.3
BAR_X_TICK_INTERVAL = 0.04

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

DEFAULT_SELECTED_FEATURES = [
    "site_Ti",
    "site_V",
    "site_Cr",
    "site_Fe",
    "site_W",
    "site_Mo",
    "ratio_V",
]


def build_feature_cols(df: pd.DataFrame):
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
        raise ValueError(f"Missing feature columns in data: {missing_cols}")
    return feature_cols


def load_model_bundle(model_path: str):
    obj = joblib.load(model_path)
    if isinstance(obj, dict) and "model" in obj:
        return obj["model"], obj.get("scaler", None), obj.get("feature_cols", None)
    return obj, None, None


def configure_plot_style(font_family: str, font_size: int) -> None:
    plt.rcParams.update(
        {
            "font.family": font_family,
            "font.size": font_size,
            "axes.labelsize": font_size,
            "axes.titlesize": font_size,
            "axes.labelweight": DEFAULT_FONT_WEIGHT,
            "axes.titleweight": DEFAULT_FONT_WEIGHT,
            "xtick.labelsize": font_size,
            "ytick.labelsize": font_size,
            "legend.fontsize": font_size,
            "figure.titlesize": font_size,
            "font.weight": DEFAULT_FONT_WEIGHT,
            "axes.unicode_minus": False,
        }
    )


def apply_plot_style(fig, font_family: str, font_size: int) -> None:
    for ax in fig.axes:
        ax.title.set_fontfamily(font_family)
        ax.title.set_fontsize(font_size)
        ax.title.set_fontweight(DEFAULT_FONT_WEIGHT)
        ax.xaxis.label.set_fontfamily(font_family)
        ax.xaxis.label.set_fontsize(font_size)
        ax.xaxis.label.set_fontweight(DEFAULT_FONT_WEIGHT)
        ax.yaxis.label.set_fontfamily(font_family)
        ax.yaxis.label.set_fontsize(font_size)
        ax.yaxis.label.set_fontweight(DEFAULT_FONT_WEIGHT)
        ax.spines["bottom"].set_linewidth(X_AXIS_LINEWIDTH)

        for label in ax.get_xticklabels() + ax.get_yticklabels():
            label.set_fontfamily(font_family)
            label.set_fontsize(font_size)
            label.set_fontweight(DEFAULT_FONT_WEIGHT)

        legend = ax.get_legend()
        if legend is not None:
            for text in legend.get_texts():
                text.set_fontfamily(font_family)
                text.set_fontsize(font_size)
                text.set_fontweight(DEFAULT_FONT_WEIGHT)

        for text in ax.texts:
            text.set_fontfamily(font_family)
            text.set_fontsize(font_size)
            text.set_fontweight(DEFAULT_FONT_WEIGHT)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate SHAP plots for trained XGBoost model.")
    parser.add_argument("--data", type=str, default=str(BASE_DIR / "data" / "train_80.csv"))
    parser.add_argument("--model", type=str, default=str(BASE_DIR / "model" / "xgboost_model.joblib"))
    parser.add_argument("--target", type=str, default="label_deltaE_diss_eV")
    parser.add_argument("--max-display", type=int, default=20)
    parser.add_argument("--summary-out", type=str, default=str(BASE_DIR / "model" / "shap_summary.png"))
    parser.add_argument("--bar-out", type=str, default=str(BASE_DIR / "model" / "shap_bar.png"))
    parser.add_argument(
        "--selected-features",
        type=str,
        default=",".join(DEFAULT_SELECTED_FEATURES),
        help="Comma-separated feature names to display in SHAP plots, e.g. site_Ti,ratio_V",
    )
    parser.add_argument("--font-family", type=str, default=DEFAULT_FONT_FAMILY)
    parser.add_argument("--font-size", type=int, default=DEFAULT_FONT_SIZE)
    args = parser.parse_args()
    configure_plot_style(args.font_family, args.font_size)

    model, scaler, saved_feature_cols = load_model_bundle(args.model)
    df = pd.read_csv(args.data)

    if saved_feature_cols is not None:
        feature_cols = saved_feature_cols
        missing_cols = [c for c in feature_cols if c not in df.columns]
        if missing_cols:
            raise ValueError(f"Missing feature columns in data: {missing_cols}")
    else:
        feature_cols = build_feature_cols(df)

    x = df[feature_cols]
    if scaler is not None:
        x_for_model = scaler.transform(x)
    else:
        x_for_model = x

    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(x_for_model)

    plot_x = x
    plot_shap_values = shap_values
    if args.selected_features.strip():
        selected_features = [c.strip() for c in args.selected_features.split(",") if c.strip()]
        invalid_selected = [c for c in selected_features if c not in x.columns]
        if invalid_selected:
            raise ValueError(f"Unknown feature(s) in --selected-features: {invalid_selected}")
        if not selected_features:
            raise ValueError("--selected-features is empty after parsing.")

        selected_idx = [x.columns.get_loc(c) for c in selected_features]
        plot_x = x[selected_features]
        plot_shap_values = shap_values[:, selected_idx]

    Path(args.summary_out).parent.mkdir(parents=True, exist_ok=True)

    plt.figure(figsize=(12, 8), dpi=180)
    shap.summary_plot(plot_shap_values, plot_x, max_display=args.max_display, show=False)
    plt.gca().xaxis.set_major_locator(MultipleLocator(SUMMARY_X_TICK_INTERVAL))
    apply_plot_style(plt.gcf(), args.font_family, args.font_size)
    plt.tight_layout()
    plt.savefig(args.summary_out, bbox_inches="tight")
    plt.close()

    plt.figure(figsize=(12, 8), dpi=180)
    shap.summary_plot(plot_shap_values, plot_x, plot_type="bar", max_display=args.max_display, show=False)
    plt.gca().set_xlabel("Feature Importance")
    plt.gca().xaxis.set_major_locator(MultipleLocator(BAR_X_TICK_INTERVAL))
    apply_plot_style(plt.gcf(), args.font_family, args.font_size)
    plt.tight_layout()
    plt.savefig(args.bar_out, bbox_inches="tight")
    plt.close()

    print(f"SHAP summary saved: {args.summary_out}")
    print(f"SHAP bar saved    : {args.bar_out}")


if __name__ == "__main__":
    main()
