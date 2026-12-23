"""Run every comparison on the same rows, with a new pipeline for every fit."""

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from threadpoolctl import threadpool_limits

from .evaluation import evaluate
from .preprocessing import build_pipeline
from .schema import CATEGORICAL, LABELS, SCENARIOS, SEED, TARGET


def split(data: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    train, test = train_test_split(data, test_size=0.30, random_state=SEED, stratify=data[TARGET])
    return train, test


def models():
    return {
        "Logistic Regression": LogisticRegression(max_iter=10_000, random_state=SEED),
        "Decision Tree": DecisionTreeClassifier(random_state=SEED),
        "Random Forest": RandomForestClassifier(n_estimators=100, random_state=SEED, n_jobs=1),
    }


def compare(data: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict]:
    train, test = split(data)
    scores, class_scores, matrices = [], [], []
    audit = {
        "seed": SEED,
        "train": train[TARGET].value_counts().reindex(LABELS).to_dict(),
        "test": test[TARGET].value_counts().reindex(LABELS).to_dict(),
        "test_only_categories": {
            name: len(set(test[name]) - set(train[name])) for name in CATEGORICAL
        },
        "scenarios": {},
    }
    # Keep linear algebra deterministic and avoid oversubscription on small arrays.
    with threadpool_limits(limits=1):
        for scenario, allowed in SCENARIOS.items():
            columns = [column for column in data if column in allowed]
            x_train, x_test = train[columns], test[columns]
            scenario_audit = {
                "inputs": len(columns),
                "shared_feature_vectors": len(
                    x_train.drop_duplicates().merge(x_test.drop_duplicates(), on=columns)
                ),
            }
            audit["scenarios"][scenario] = scenario_audit
            for name, estimator in models().items():
                pipeline = build_pipeline(
                    estimator, columns, scale=isinstance(estimator, LogisticRegression)
                )
                pipeline.fit(x_train, train[TARGET])
                scenario_audit["encoded"] = estimator.n_features_in_
                predictions = pipeline.predict(x_test)
                metrics, per_class, matrix = evaluate(test[TARGET], predictions)
                key = {"scenario": scenario, "model": name}
                scores.append({**key, **metrics})
                for table in (per_class, matrix):
                    table.insert(0, "model", name)
                    table.insert(0, "scenario", scenario)
                class_scores.append(per_class)
                matrices.append(matrix)

    return (
        pd.DataFrame(scores),
        pd.concat(class_scores, ignore_index=True),
        pd.concat(matrices, ignore_index=True),
        audit,
    )
