"""Headless figures generated from the same aggregate tables as the CSV reports."""

from pathlib import Path

import matplotlib as mpl
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure
from matplotlib.patches import Patch
from matplotlib.ticker import PercentFormatter

from .schema import LABELS, SCENARIOS

INK = "#162D43"
MUTED = "#50657A"
GRID = "#DEE6EE"
MODELS = {"Logistic Regression": "#08776C", "Decision Tree": "#B65A26", "Random Forest": "#375FA4"}
OUTCOMES = ["#9F402C", "#6750A4", "#087569"]
BLUES = LinearSegmentedColormap.from_list("ocean", ["#F1F6FA", "#9FCED9", "#176386", "#103350"])


def canvas(height, title, subtitle):
    fig = Figure(figsize=(12, height), facecolor="white")
    fig.text(0.035, 1 - 0.44 / height, title, fontsize=19, weight="bold", color=INK)
    fig.text(0.035, 1 - 0.78 / height, subtitle, fontsize=11, color=MUTED)
    return fig


def save(fig, path):
    fig.savefig(path, dpi=160, facecolor="white", metadata={"Software": "Matplotlib"})
    fig.clear()


def legend(fig, colors, y):
    items = [Patch(color=color, label=name) for name, color in colors.items()]
    fig.legend(
        handles=items,
        loc="upper left",
        bbox_to_anchor=(0.026, y),
        ncol=3,
        frameon=False,
        labelcolor=INK,
        fontsize=11,
        columnspacing=2.2,
    )


def comparison(scores, classes, path):
    full = scores[scores.scenario == "Full benchmark"].set_index("model")
    enrolled = classes[(classes.scenario == "Full benchmark") & (classes["class"] == "Enrolled")]
    n = classes[classes.scenario == "Full benchmark"].groupby("model").support.sum().iloc[0]
    metrics = {
        "Accuracy": full.accuracy,
        "Balanced accuracy": full.balanced_accuracy,
        "Weighted F1": full.weighted_f1,
        "Enrolled recall": enrolled.set_index("model").recall,
    }
    fig = canvas(
        6.6,
        "How well does each model identify student outcomes?",
        f"Full benchmark   /   {len(SCENARIOS['Full benchmark'])} inputs   /   "
        f"{n:,} test students   /   Enrolled recall uses the {enrolled.support.iloc[0]} still enrolled",
    )
    legend(fig, MODELS, 0.86)
    ax = fig.add_axes([0.228, 0.085, 0.72, 0.68])
    y = np.arange(len(metrics))
    for offset, (name, color) in zip([-0.23, 0, 0.23], MODELS.items(), strict=True):
        values = [series[name] for series in metrics.values()]
        bars = ax.barh(y + offset, values, height=0.175, color=color)
        ax.bar_label(
            bars,
            labels=[f"{v:.1%}" for v in values],
            padding=6,
            color=color,
            fontsize=10,
            weight="bold",
        )
    ax.set_yticks(y, metrics.keys(), fontsize=12, weight="medium")
    ax.tick_params(axis="y", pad=15, labelcolor=INK)
    ax.set(xlim=(0, 1), ylim=(len(y) - 0.54, -0.46))
    ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    save(fig, path)


def horizons(scores, path):
    fig = canvas(
        5.1,
        "Balanced accuracy by available information",
        "Mean recall across the three outcomes on the same holdout. The full benchmark adds six context fields.",
    )
    ax = fig.add_axes([0.23, 0.14, 0.73, 0.54])
    results = scores.pivot(index="model", columns="scenario", values="balanced_accuracy")
    values = results.loc[list(MODELS), list(SCENARIOS)].to_numpy()
    ax.imshow(values, cmap=BLUES, vmin=1 / 3, vmax=0.80, aspect="auto")
    ticks = [f"{name}\n{len(cols)} inputs" for name, cols in SCENARIOS.items()]
    ax.set_xticks(range(len(ticks)), ticks, fontsize=11)
    ax.xaxis.tick_top()
    ax.set_yticks(range(len(MODELS)), MODELS.keys(), fontsize=12)
    ax.tick_params(pad=10, labelcolor=INK)
    for (row, col), value in np.ndenumerate(values):
        ax.text(
            col,
            row,
            f"{value:.1%}",
            ha="center",
            va="center",
            weight="bold",
            color="white" if value >= 0.59 else INK,
            fontsize=14,
        )
    for x in (0.5, 1.5, 2.5):
        ax.axvline(x, color="white", lw=4 if x == 2.5 else 1.5)
    for y in (0.5, 1.5):
        ax.axhline(y, color="white", lw=1.5)
    fig.text(
        0.035,
        0.045,
        "A classifier that always predicts Graduate has 33.3% balanced accuracy.",
        fontsize=10,
        color=MUTED,
    )
    save(fig, path)


def confusion(matrices, path):
    fig = canvas(
        5.2,
        "Where the classifiers make mistakes",
        "Full benchmark   /   Rows show actual outcomes, columns show predictions. Percentages sum to 100% per row before rounding.",
    )
    for i, name in enumerate(MODELS):
        subset = matrices[(matrices.scenario == "Full benchmark") & (matrices.model == name)]
        counts = subset.set_index("actual").loc[LABELS, LABELS].to_numpy()
        rates = counts / counts.sum(axis=1, keepdims=True)
        ax = fig.add_axes([0.105 + 0.298 * i, 0.13, 0.273, 0.60])
        ax.imshow(rates, vmin=0, vmax=1, cmap=BLUES, aspect="auto")
        ax.set_title(name, fontsize=13, color=MODELS[name], pad=12, weight="bold")
        ax.set_xticks(range(3), LABELS)
        ax.set_yticks(range(3), LABELS if not i else [""] * 3)
        ax.tick_params(pad=8, labelcolor=INK)
        for (row, col), rate in np.ndenumerate(rates):
            color = "white" if rate >= 0.56 else INK
            ax.text(
                col,
                row - 0.11,
                str(counts[row, col]),
                color=color,
                ha="center",
                va="center",
                fontsize=15,
                weight="bold",
            )
            ax.text(col, row + 0.16, f"{rate:.1%}", color=color, ha="center", va="center")
    save(fig, path)


def finances(outcomes, path):
    fig = canvas(
        5.8,
        "Student outcomes by financial status",
        "Each row shows the outcome mix within a group. Tuition and debt describe overlapping groups of students.",
    )
    legend(fig, dict(zip(LABELS, OUTCOMES, strict=True)), 0.84)
    ax = fig.add_axes([0.246, 0.115, 0.713, 0.615])
    counts = outcomes.set_index("group")[LABELS]
    totals = counts.sum(axis=1)
    shares = counts.div(totals, axis=0)
    y = [0, 1.35, 2.35, 3.70, 4.70]
    left = np.zeros(len(y))
    for label, color in zip(LABELS, OUTCOMES, strict=True):
        values = shares[label].to_numpy()
        bars = ax.barh(y, values, left=left, color=color, height=0.74, edgecolor="white")
        ax.bar_label(
            bars,
            labels=[f"{v:.1%}" for v in values],
            label_type="center",
            fontsize=9,
            weight="bold",
            color="white",
        )
        left += values
    ax.set_yticks(y, [f"{name}   (n={n:,})" for name, n in totals.items()], fontsize=11)
    ax.tick_params(axis="y", pad=12, labelcolor=INK)
    ax.set(xlim=(0, 1), ylim=(5.25, -0.55))
    ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    save(fig, path)


def academic(by_outcome, path):
    fig = canvas(
        6.5,
        "Academic progress and age by outcome",
        "Dots show medians. Horizontal lines span the middle 50% of each group. Recorded zero grades are included.",
    )
    legend(fig, dict(zip(LABELS, OUTCOMES, strict=True)), 0.86)
    summary = by_outcome.set_index(["feature", "outcome"])
    for i, (metric, title, ticks) in enumerate(
        [
            ("approved", "Units passed", [0, 2, 4, 6, 8]),
            ("grade", "Grade out of 20", [0, 5, 10, 15, 20]),
            ("age", "Age at enrollment", [15, 20, 25, 30, 35]),
        ]
    ):
        ax = fig.add_axes([0.14 + i * 0.306, 0.14, 0.225, 0.53])
        ax.set_title(title, fontsize=13, pad=15, weight="bold", color=INK)
        features = (
            ["Age at enrollment"]
            if metric == "age"
            else [f"Curricular units {term} sem ({metric})" for term in ("1st", "2nd")]
        )
        positions = [0.5] if metric == "age" else [0, 1]
        for feature, position in zip(features, positions, strict=True):
            for j, (name, color) in enumerate(zip(LABELS, OUTCOMES, strict=True)):
                row = summary.loc[feature, name]
                y = position + (j - 1) * 0.245
                ax.plot(
                    [row["25%"], row["75%"]],
                    [y, y],
                    color=color,
                    lw=5,
                    alpha=0.50,
                    solid_capstyle="round",
                )
                ax.plot(row["50%"], y, "o", ms=10, color=color, markeredgecolor="white")
                value = f"{row['50%']:.1f}".removesuffix(".0")
                ax.annotate(
                    value,
                    (row["50%"], y),
                    xytext=(0, -17),
                    textcoords="offset points",
                    ha="center",
                    color=color,
                    weight="bold",
                )
        ax.set_xticks(ticks)
        ax.set_yticks(positions, ["Semester 1", "Semester 2"] if not i else [""] * len(positions))
        ax.tick_params(axis="y", pad=12, labelcolor=INK, labelsize=11)
        ax.set(xlim=(ticks[0] - 0.4, ticks[-1] + 0.4), ylim=(1.54, -0.4))
        ax.grid(axis="x", color=GRID)
    fig.text(
        0.035,
        0.04,
        "Age is measured once, at entry. The semester panels summarize the same students at two time points.",
        fontsize=10,
        color=MUTED,
    )
    save(fig, path)


def correlations(table, path):
    fig = canvas(
        10,
        "Correlations among numeric features",
        "Pearson correlation across the full cohort. Labels mark pairs with an absolute correlation of at least 0.60.",
    )
    ax = fig.add_axes([0.215, 0.215, 0.71, 0.66])
    matrix = table.set_index("feature")
    names = [
        name.replace("Curricular units 1st sem ", "S1 ")
        .replace("Curricular units 2nd sem ", "S2 ")
        .replace("Previous qualification (grade)", "Prior grade")
        .replace("without evaluations", "unevaluated")
        .replace("(", "")
        .replace(")", "")
        for name in matrix.columns
    ]
    values = matrix.to_numpy()
    mask = np.triu(np.ones_like(values, dtype=bool), k=1)
    im = ax.imshow(np.ma.masked_array(values, mask), vmin=-1, vmax=1, cmap="RdBu", aspect="auto")
    ax.set_xticks(range(len(names)), names, rotation=50, ha="right", rotation_mode="anchor")
    ax.set_yticks(range(len(names)), names)
    ax.tick_params(labelsize=10, pad=7, labelcolor=INK)
    for row, col in np.argwhere(np.tril(abs(values), k=-1) >= 0.60):
        ax.text(
            col,
            row,
            f"{values[row, col]:.2f}",
            color="white",
            ha="center",
            va="center",
            fontsize=8,
            weight="bold",
        )
    fig.colorbar(
        im,
        cax=fig.add_axes([0.69, 0.805, 0.23, 0.018]),
        orientation="horizontal",
        ticks=[-1, -0.5, 0, 0.5, 1],
    )
    save(fig, path)


def render(tables: dict, folder: Path) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    with mpl.rc_context(
        {
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.spines.left": False,
            "axes.spines.bottom": False,
            "axes.axisbelow": True,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "xtick.major.size": 0,
            "ytick.major.size": 0,
        }
    ):
        comparison(tables["metrics"], tables["per_class"], folder / "model_comparison.png")
        horizons(tables["metrics"], folder / "horizons.png")
        confusion(tables["confusion_matrices"], folder / "confusion_matrices.png")
        finances(tables["outcomes"], folder / "financial_status.png")
        academic(tables["by_outcome"], folder / "academic_progress.png")
        correlations(tables["correlations"], folder / "correlations.png")
