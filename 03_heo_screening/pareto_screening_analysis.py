import math
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


BASE_DIR = Path(__file__).resolve().parent
FONT_FAMILY = "Arial"
plt.rcParams["font.family"] = FONT_FAMILY

INPUT_FILE = BASE_DIR / "196_result.xlsx"
OUTPUT_EXCEL = BASE_DIR / "pareto_screening_results.xlsx"
OUTPUT_CSV = BASE_DIR / "pareto_screening_results.csv"
RAW_PLOT = BASE_DIR / "pareto_scatter_raw.png"
NORM_PLOT = BASE_DIR / "pareto_scatter_normalized.png"
NORM_PLOT_NO_LABELS = BASE_DIR / "pareto_scatter_normalized_no_sample_labels.png"
NORM_LEGEND = BASE_DIR / "pareto_legend.png"
SUMMARY_FILE = BASE_DIR / "pareto_summary.txt"

SAMPLE_COL = "sample_id"
G_COL = "predicted_label_deltaG_O3_eV"
E_COL = "predicted_label_deltaE_diss_eV"
NORMALIZED_HIGHLIGHT_IDS = ["HEO-116", "HEO-54"]
NORMALIZED_STAR_ID = "HEO-195"
AXIS_FONT_SIZE = 24
ANNOTATION_FONT_SIZE = 20
LEGEND_FONT_SIZE = 23
TEXT_FONT_WEIGHT = "bold"
AXIS_SPINE_WIDTH = 2.4
NORMALIZED_X_LIMITS = (-0.18, 1.05)
NORMALIZED_Y_LIMITS = (-0.18, 1.05)


def min_max_normalize(series: pd.Series) -> pd.Series:
    min_value = series.min()
    max_value = series.max()
    if pd.isna(min_value) or pd.isna(max_value):
        raise ValueError(f"Column {series.name} contains only missing values.")
    if math.isclose(max_value, min_value):
        raise ValueError(f"Column {series.name} has identical values and cannot be normalized.")
    return (series - min_value) / (max_value - min_value)


def identify_pareto_front(df: pd.DataFrame, g_col: str, e_col: str) -> pd.Series:
    values = df[[g_col, e_col]].to_numpy()
    n_samples = len(values)
    is_pareto = [True] * n_samples

    for i in range(n_samples):
        for j in range(n_samples):
            if i == j:
                continue
            dominates = (
                values[j][0] <= values[i][0]
                and values[j][1] <= values[i][1]
                and (values[j][0] < values[i][0] or values[j][1] < values[i][1])
            )
            if dominates:
                is_pareto[i] = False
                break

    return pd.Series(is_pareto, index=df.index, name="is_pareto_front")


def add_overall_rank(df: pd.DataFrame) -> pd.DataFrame:
    ranked = df.copy()
    ranked["pareto_priority"] = (~ranked["is_pareto_front"]).astype(int)
    ranked = ranked.sort_values(
        by=["pareto_priority", "ideal_distance", SAMPLE_COL],
        ascending=[True, True, True],
        kind="mergesort",
    ).reset_index(drop=True)
    ranked["overall_rank"] = range(1, len(ranked) + 1)
    return ranked.drop(columns=["pareto_priority"])


def annotate_points(ax, data: pd.DataFrame, x_col: str, y_col: str, color: str) -> None:
    for _, row in data.iterrows():
        ax.annotate(
            str(row[SAMPLE_COL]),
            (row[x_col], row[y_col]),
            textcoords="offset points",
            xytext=(5, 4),
            fontsize=ANNOTATION_FONT_SIZE,
            fontfamily=FONT_FAMILY,
            fontweight=TEXT_FONT_WEIGHT,
            color=color,
        )


def style_axes_text_and_spines(ax) -> None:
    ax.xaxis.label.set_fontweight(TEXT_FONT_WEIGHT)
    ax.yaxis.label.set_fontweight(TEXT_FONT_WEIGHT)
    ax.title.set_fontweight(TEXT_FONT_WEIGHT)
    for tick_label in ax.get_xticklabels() + ax.get_yticklabels():
        tick_label.set_fontweight(TEXT_FONT_WEIGHT)
    for spine in ax.spines.values():
        spine.set_linewidth(AXIS_SPINE_WIDTH)
    ax.tick_params(axis="both", width=AXIS_SPINE_WIDTH)


def plot_raw_space(df: pd.DataFrame, best_row: pd.Series) -> None:
    plt.figure(figsize=(10, 7))
    plt.scatter(df[E_COL], df[G_COL], c="#9aa0a6", s=55, alpha=0.8, label="All samples")

    pareto_df = df[df["is_pareto_front"]]
    plt.scatter(
        pareto_df[E_COL],
        pareto_df[G_COL],
        c="#d94841",
        s=85,
        alpha=0.95,
        label="Extreme Pareto candidates",
    )
    plt.scatter(
        best_row[E_COL],
        best_row[G_COL],
        c="#1f77b4",
        s=180,
        marker="*",
        edgecolors="black",
        linewidths=0.8,
        label="Best overall",
    )

    annotate_points(plt.gca(), pareto_df, E_COL, G_COL, "#8c2d04")
    annotate_points(plt.gca(), pd.DataFrame([best_row]), E_COL, G_COL, "#0b3c6f")

    plt.xlabel("predicted_label_deltaE_diss_eV")
    plt.ylabel("predicted_label_deltaG_O3_eV")
    plt.title("Pareto Screening in Raw Objective Space")
    style_axes_text_and_spines(plt.gca())
    plt.grid(True, linestyle="--", alpha=0.25)
    plt.legend(prop={"size": LEGEND_FONT_SIZE, "weight": TEXT_FONT_WEIGHT})
    plt.tight_layout()
    plt.savefig(RAW_PLOT, dpi=300)
    plt.close()


def plot_normalized_space(
    df: pd.DataFrame,
    output_path: Path,
    show_sample_labels: bool,
) -> None:
    fig, ax = plt.subplots(figsize=(10, 7))
    ax.scatter(df["E_norm"], df["G_norm"], c="#9aa0a6", s=55, alpha=0.8, label="All samples")

    highlight_ids = NORMALIZED_HIGHLIGHT_IDS + [NORMALIZED_STAR_ID]
    highlight_df = df[df[SAMPLE_COL].isin(NORMALIZED_HIGHLIGHT_IDS)]
    star_df = df[df[SAMPLE_COL] == NORMALIZED_STAR_ID]
    missing_highlights = sorted(set(highlight_ids) - set(df[SAMPLE_COL]))
    if missing_highlights:
        raise ValueError(f"Missing highlighted sample IDs: {missing_highlights}")

    ax.scatter(
        highlight_df["E_norm"],
        highlight_df["G_norm"],
        c="#d94841",
        s=95,
        alpha=0.95,
        edgecolors="black",
        linewidths=0.8,
        label="Pareto candidates",
    )
    ax.scatter(
        star_df["E_norm"],
        star_df["G_norm"],
        c="#1f77b4",
        s=180,
        marker="*",
        alpha=0.95,
        edgecolors="black",
        linewidths=0.8,
        label="Best overall",
    )
    if show_sample_labels:
        annotate_points(ax, highlight_df, "E_norm", "G_norm", "#8c2d04")
        annotate_points(ax, star_df, "E_norm", "G_norm", "#0b3c6f")

    ax.set_xlabel(r"Normalized predicted $\mathbf{\Delta E_{\mathbf{H_2O}}}$", fontsize=AXIS_FONT_SIZE)
    ax.set_ylabel(r"Normalized predicted $\mathbf{\Delta G_{*\mathbf{O_3}}}$", fontsize=AXIS_FONT_SIZE)
    ax.tick_params(axis="both", labelsize=AXIS_FONT_SIZE)
    style_axes_text_and_spines(ax)
    ax.grid(False)
    ax.set_xlim(NORMALIZED_X_LIMITS)
    ax.set_ylim(NORMALIZED_Y_LIMITS)
    fig.tight_layout()
    fig.savefig(output_path, dpi=300)
    plt.close()


def plot_normalized_legend(output_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(10, 1.4))
    ax.set_axis_off()

    ax.scatter([], [], c="#9aa0a6", s=55, alpha=0.8, label="All samples")
    ax.scatter(
        [],
        [],
        c="#d94841",
        s=95,
        alpha=0.95,
        edgecolors="black",
        linewidths=0.8,
        label="Pareto candidates",
    )
    ax.scatter(
        [],
        [],
        c="#1f77b4",
        s=180,
        marker="*",
        alpha=0.95,
        edgecolors="black",
        linewidths=0.8,
        label="Best overall",
    )
    fig.legend(
        *ax.get_legend_handles_labels(),
        loc="center",
        ncol=3,
        prop={"size": LEGEND_FONT_SIZE, "weight": TEXT_FONT_WEIGHT},
        framealpha=0.9,
        markerscale=1.3,
        handletextpad=0.7,
        columnspacing=1.8,
    )
    fig.savefig(
        output_path,
        dpi=300,
        transparent=True,
        bbox_inches="tight",
        pad_inches=0.04,
    )
    plt.close(fig)


def build_summary_text(pareto_df: pd.DataFrame, best_row: pd.Series, top5_df: pd.DataFrame) -> str:
    explanation = (
        "Why use 'Pareto front + ideal distance' instead of directly adding E and G:\n"
        "Both indicators are important, but there is no sufficient basis to assign manual weights.\n"
        "A direct sum of E + G would implicitly introduce subjective weighting and can be distorted by different numerical ranges.\n"
        "Pareto front screening first keeps only non-dominated samples that remain competitive on both objectives.\n"
        "Ideal distance then selects the samples closest to the joint ideal target, giving a balanced ranking across both indicators.\n"
    )

    pareto_lines = ["Pareto front samples sorted by ideal_distance:"]
    for _, row in pareto_df.iterrows():
        pareto_lines.append(
            f"{row[SAMPLE_COL]} | {G_COL}={row[G_COL]:.6f} | {E_COL}={row[E_COL]:.6f} | "
            f"G_norm={row['G_norm']:.6f} | E_norm={row['E_norm']:.6f} | ideal_distance={row['ideal_distance']:.6f}"
        )

    top5_lines = ["", "Top 5 overall candidates:"]
    for _, row in top5_df.iterrows():
        top5_lines.append(
            f"rank {int(row['overall_rank'])}: {row[SAMPLE_COL]} | {G_COL}={row[G_COL]:.6f} | "
            f"{E_COL}={row[E_COL]:.6f} | ideal_distance={row['ideal_distance']:.6f} | pareto={row['is_pareto_front']}"
        )

    best_line = (
        f"\nBest overall sample: {best_row[SAMPLE_COL]} | {G_COL}={best_row[G_COL]:.6f} | "
        f"{E_COL}={best_row[E_COL]:.6f} | ideal_distance={best_row['ideal_distance']:.6f}"
    )

    return "\n".join([explanation] + pareto_lines + top5_lines + [best_line])


def main() -> None:
    df = pd.read_excel(INPUT_FILE)

    required_columns = [SAMPLE_COL, G_COL, E_COL]
    missing_columns = [col for col in required_columns if col not in df.columns]
    if missing_columns:
        raise KeyError(f"Missing required columns: {missing_columns}")

    missing_counts = df[required_columns].isna().sum()
    if missing_counts.any():
        raise ValueError(
            "Missing values detected:\n"
            + missing_counts[missing_counts > 0].to_string()
        )

    analysis_df = df[required_columns].copy()
    analysis_df[SAMPLE_COL] = analysis_df[SAMPLE_COL].astype(str).str.replace(r"^\d+HEO-", "HEO-", regex=True)
    analysis_df["G_norm"] = min_max_normalize(analysis_df[G_COL])
    analysis_df["E_norm"] = min_max_normalize(analysis_df[E_COL])
    analysis_df["is_pareto_front"] = identify_pareto_front(analysis_df, "G_norm", "E_norm")
    analysis_df["ideal_distance"] = (
        analysis_df["G_norm"].pow(2) + analysis_df["E_norm"].pow(2)
    ).pow(0.5)

    ranked_df = add_overall_rank(analysis_df)

    output_columns = [
        SAMPLE_COL,
        G_COL,
        E_COL,
        "G_norm",
        "E_norm",
        "is_pareto_front",
        "ideal_distance",
        "overall_rank",
    ]
    ranked_df = ranked_df[output_columns]

    pareto_df = ranked_df[ranked_df["is_pareto_front"]].sort_values(
        by=["ideal_distance", SAMPLE_COL], ascending=[True, True], kind="mergesort"
    )
    best_row = pareto_df.iloc[0]
    top5_df = ranked_df.head(5)

    ranked_df.to_excel(OUTPUT_EXCEL, index=False)
    ranked_df.to_csv(OUTPUT_CSV, index=False, encoding="utf-8-sig")

    plot_raw_space(ranked_df, best_row)
    plot_normalized_space(ranked_df, NORM_PLOT, show_sample_labels=True)
    plot_normalized_space(ranked_df, NORM_PLOT_NO_LABELS, show_sample_labels=False)
    plot_normalized_legend(NORM_LEGEND)

    summary_text = build_summary_text(pareto_df, best_row, top5_df)
    SUMMARY_FILE.write_text(summary_text, encoding="utf-8")

    print(f"Missing value check passed for {len(ranked_df)} samples.")
    print(f"Pareto front sample count: {len(pareto_df)}")
    print(f"Best overall sample_id: {best_row[SAMPLE_COL]}")
    print("Top 5 sample_ids: " + ", ".join(top5_df[SAMPLE_COL].astype(str).tolist()))


if __name__ == "__main__":
    main()
