"""Descriptive cohort summaries. These tables never feed the estimators."""

import pandas as pd

from .schema import BINARY, CATEGORICAL, LABELS, NUMERIC, SCENARIOS, TARGET


def outcome_counts(data: pd.DataFrame) -> pd.DataFrame:
    groups = {"All students": data}
    for column, names in [
        ("Tuition fees up to date", ("Tuition overdue", "Tuition current")),
        ("Debtor", ("No debt", "In debt")),
    ]:
        for value, name in enumerate(names):
            groups[name] = data[data[column] == value]
    counts = pd.DataFrame(
        {name: subset[TARGET].value_counts() for name, subset in groups.items()}
    ).T
    return counts[LABELS].rename_axis("group")


def summarize(data: pd.DataFrame) -> dict[str, pd.DataFrame]:
    roles = {"binary": BINARY, "categorical": CATEGORICAL, "numeric": NUMERIC}
    features = []
    for role, fields in roles.items():
        for name in fields:
            features.append(
                {
                    "feature": name,
                    "role": role,
                    "distinct_values": data[name].nunique(),
                    "first_included": next(key for key, cols in SCENARIOS.items() if name in cols),
                }
            )
    summary = data[NUMERIC].describe().T.rename_axis("feature")
    summary["count"] = summary["count"].astype(int)
    summary["missing"] = data[NUMERIC].isna().sum()
    by_outcome = data.groupby(TARGET)[NUMERIC].describe().stack(level=0)
    by_outcome["count"] = by_outcome["count"].astype(int)
    by_outcome.index.names = ["outcome", "feature"]
    return {
        "feature_inventory": pd.DataFrame(features),
        "outcomes": outcome_counts(data).reset_index(),
        "numeric_summary": summary.reset_index(),
        "by_outcome": by_outcome.reset_index(),
        "correlations": data[NUMERIC].corr().rename_axis("feature").reset_index(),
    }
