"""Regression checks for parsing, leakage safeguards, and the published benchmarks."""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report

from student_success.__main__ import run
from student_success.data import clean_csv, uci_csv
from student_success.preprocessing import build_pipeline
from student_success.schema import (
    CATEGORICAL,
    ENTRY,
    FEATURES,
    FIRST,
    LABELS,
    SCENARIOS,
    SECOND,
    TARGET,
)
from student_success.training import split
from student_success.validation import validate

ROOT = Path(__file__).resolve().parents[1]


class ParsingTests(unittest.TestCase):
    def test_course_export_and_uci_header(self):
        for header in ['"A;""B\t"";Target"', 'A;"B\t";Target']:
            df = clean_csv(("\ufeff" + header + "\n2;4; Graduate \n").encode())
            self.assertEqual(list(df.columns), ["A", "B", "Target"])
            self.assertEqual(df.iloc[0].tolist(), [2, 4, "Graduate"])

    def test_bad_rows_and_header_collisions(self):
        for source in [b"A;A ;Target\n1;2;Dropout", b"A;Target\n3;4;Enrolled"]:
            with self.assertRaises(ValueError):
                clean_csv(source)

    def test_corrupt_cache_is_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            cache = Path(folder) / "data.csv"
            cache.write_bytes(b"wrong release")
            with self.assertRaisesRegex(ValueError, "checksum"):
                uci_csv(cache)


class ReleaseTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.content = uci_csv(ROOT / "data/raw/data.csv")
        cls.data = clean_csv(cls.content)

    def test_data_quality(self):
        audit = validate(self.data)
        self.assertEqual(self.data.shape, (4424, 37))
        self.assertEqual(
            audit["class_counts"], {"Graduate": 2209, "Enrolled": 794, "Dropout": 1421}
        )
        self.assertEqual(
            audit["review_flags"]["2nd_semester_without_evaluations_above_enrolled"], 3
        )
        self.assertEqual(audit["duplicate_feature_vectors"], 0)

    def test_invalid_records_are_rejected(self):
        for column, value in [
            ("Target", "Unclear"),
            ("Debtor", 2),
            ("Admission grade", np.nan),
            ("Course", -1),
            ("GDP", np.inf),
            ("Curricular units 2nd sem (grade)", 21),
            ("Curricular units 1st sem (approved)", 99),
        ]:
            with self.subTest(column=column), self.assertRaises(ValueError):
                bad = self.data.copy()
                bad.loc[0, column] = value
                validate(bad)
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            validate(pd.concat([self.data, self.data.iloc[:1]]))
        with self.assertRaisesRegex(ValueError, "schema"):
            validate(self.data.assign(unexpected=0))

    def test_allowed_features(self):
        for features in SCENARIOS.values():
            self.assertNotIn(TARGET, features)
            self.assertEqual(len(features), len(set(features)))
        self.assertFalse(any(" sem " in column for column in ENTRY))
        self.assertFalse(
            set(ENTRY)
            & {
                "Debtor",
                "Tuition fees up to date",
                "Scholarship holder",
                "Unemployment rate",
                "Inflation rate",
                "GDP",
            }
        )
        self.assertEqual(SCENARIOS["Semester 1"], ENTRY + FIRST)
        self.assertFalse(set(SCENARIOS["Semester 1"]) & set(SECOND))
        self.assertEqual(SCENARIOS["Semester 2"], ENTRY + FIRST + SECOND)

    def test_split_and_transformers(self):
        train, test = split(self.data)
        self.assertFalse(set(train.index) & set(test.index))
        self.assertEqual((len(train), len(test)), (3096, 1328))
        self.assertEqual(test[TARGET].value_counts()[LABELS].tolist(), [427, 238, 663])
        self.assertTrue(split(self.data)[1].index.equals(test.index))

        pipeline = build_pipeline(LogisticRegression(), FEATURES, scale=True)[:-1]
        transformed = pipeline.fit_transform(train[FEATURES])
        self.assertEqual(transformed.shape, (3096, 240))
        self.assertEqual(pipeline.transform(test[FEATURES]).shape, (1328, 240))
        categories = pipeline.named_steps["encode"].named_transformers_["codes"].categories_
        unseen = 0
        for column, learned in zip(CATEGORICAL, categories, strict=True):
            self.assertEqual(set(learned), set(train[column]))
            unseen += len(set(test[column]) - set(learned))
        self.assertEqual(unseen, 14)
        self.assertEqual(pipeline.named_steps["scale"].n_samples_seen_, len(train))
        np.testing.assert_allclose(transformed.mean(axis=0), 0, atol=1e-10)

    def test_rebuild_reports_from_scratch(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            run(self.content, root)
            pd.testing.assert_frame_equal(
                pd.read_csv(root / "data/processed/academic_success_clean.csv"), self.data
            )
            reports = root / "reports"
            published = ROOT / "reports"
            self.assertEqual(
                json.loads((reports / "audit.json").read_text()),
                json.loads((published / "audit.json").read_text()),
            )
            for path in published.glob("*.csv"):
                with self.subTest(report=path.name):
                    pd.testing.assert_frame_equal(
                        pd.read_csv(reports / path.name), pd.read_csv(path), atol=1e-7, rtol=0
                    )
            figures = list((reports / "figures").glob("*.png"))
            self.assertEqual(len(figures), 6)
            for path in figures:
                with Image.open(path) as figure:
                    self.assertGreaterEqual(figure.width, 1200)
                    figure.verify()

    def test_metrics_match_confusion_counts(self):
        reports = ROOT / "reports"
        keys = ["scenario", "model"]
        scores = pd.read_csv(reports / "metrics.csv").set_index(keys)
        matrices = pd.read_csv(reports / "confusion_matrices.csv").set_index(keys)
        classes = pd.read_csv(reports / "per_class.csv").set_index(keys)
        self.assertEqual(len(scores), 12)
        for key, row in scores.iterrows():
            with self.subTest(run=key):
                matrix = matrices.loc[[key]].set_index("actual").loc[LABELS, LABELS].to_numpy()
                np.testing.assert_array_equal(matrix.sum(axis=1), [427, 238, 663])
                actual, predicted = np.indices(matrix.shape).reshape(2, -1)
                check = classification_report(
                    np.repeat(actual, matrix.ravel()),
                    np.repeat(predicted, matrix.ravel()),
                    target_names=LABELS,
                    output_dict=True,
                    zero_division=0,
                )
                self.assertAlmostEqual(row.accuracy, check["accuracy"])
                self.assertAlmostEqual(row.balanced_accuracy, check["macro avg"]["recall"])
                self.assertAlmostEqual(row.macro_f1, check["macro avg"]["f1-score"])
                details = classes.loc[[key]].set_index("class")
                for metric in ["precision", "recall", "f1"]:
                    field = "f1-score" if metric == "f1" else metric
                    self.assertAlmostEqual(row[f"weighted_{metric}"], check["weighted avg"][field])
                    for label in LABELS:
                        self.assertAlmostEqual(details.loc[label, metric], check[label][field])
                        self.assertEqual(details.loc[label, "support"], check[label]["support"])
