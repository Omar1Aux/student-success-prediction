"""Fail closed on schema drift and invalid records. Preserve source anomalies for review."""

import numpy as np
import pandas as pd

from .schema import (
    BINARY,
    CATEGORICAL,
    ENTRY_NUMBERS,
    FEATURES,
    FIRST,
    LABELS,
    SECOND,
    TARGET,
)


def validate(data: pd.DataFrame) -> dict:
    expected = set(FEATURES + [TARGET])
    if not data.columns.is_unique or set(data.columns) != expected:
        raise ValueError(f"Unexpected schema. Differing fields {sorted(expected ^ set(data))}")
    if data.isna().any().any() or not np.isfinite(data[FEATURES].to_numpy(dtype=float)).all():
        raise ValueError("Missing or non-finite values")
    if data.duplicated().any():
        raise ValueError("Duplicate rows")
    if set(data[TARGET]) != set(LABELS):
        raise ValueError(f"Expected target classes {LABELS}")
    if not data[BINARY].isin([0, 1]).all().all():
        raise ValueError("Binary features must be 0 or 1")

    counts = [name for name in FIRST + SECOND if not name.endswith("(grade)")]
    integers = data[CATEGORICAL + counts + ["Age at enrollment"]]
    if ((integers < 0) | (integers % 1 != 0)).any().any():
        raise ValueError("Category codes, unit counts and ages must be non-negative integers")

    bounds = {
        ENTRY_NUMBERS[0]: (0, 200),
        "Admission grade": (0, 200),
        "Age at enrollment": (15, 100),
        "Unemployment rate": (0, 100),
        "Marital status": (1, 6),
        "Application order": (0, 9),
        "Application mode": (1, 57),
        "Course": (1, 9991),
        "Nacionality": (1, 109),
        "Previous qualification": (1, 43),
        "Mother's qualification": (1, 44),
        "Father's qualification": (1, 44),
        "Mother's occupation": (0, 195),
        "Father's occupation": (0, 195),
    }
    warnings = {}
    for term in ("1st", "2nd"):
        prefix = f"Curricular units {term} sem"
        bounds[f"{prefix} (grade)"] = (0, 20)
        enrolled = data[f"{prefix} (enrolled)"]
        for field in ("approved", "credited"):
            if (data[f"{prefix} ({field})"] > enrolled).any():
                raise ValueError(f"{prefix} {field} exceeds enrollment")
        # Flag, but do not assume the definitions permit us to correct these rows.
        excess = data[f"{prefix} (without evaluations)"] > enrolled
        warnings[f"{term}_semester_without_evaluations_above_enrolled"] = int(excess.sum())
    for name, limits in bounds.items():
        if not data[name].between(*limits).all():
            raise ValueError(f"{name} outside {limits}")

    return {
        "rows": len(data),
        "columns": len(data.columns),
        "missing_values": int(data.isna().sum().sum()),
        "duplicate_rows": int(data.duplicated().sum()),
        "duplicate_feature_vectors": int(data.duplicated(subset=FEATURES).sum()),
        "class_counts": data[TARGET].value_counts().to_dict(),
        "review_flags": warnings,
    }
