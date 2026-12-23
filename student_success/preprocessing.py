"""Training-only feature transforms shared across the three classifiers."""

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .schema import CATEGORICAL


def build_pipeline(classifier, columns: list[str], *, scale: bool) -> Pipeline:
    # Preserve the course script's order: untouched columns, then indicator blocks.
    continuous_and_flags = [column for column in columns if column not in CATEGORICAL]
    encoder = ColumnTransformer(
        [
            ("values", "passthrough", continuous_and_flags),
            ("codes", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL),
        ],
        remainder="drop",
    )
    return Pipeline(
        [
            ("encode", encoder),
            ("scale", StandardScaler() if scale else "passthrough"),
            ("model", classifier),
        ]
    )
