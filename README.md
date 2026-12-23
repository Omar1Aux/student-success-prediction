# Predicting student dropout and graduation

**When does a student's academic record become useful for predicting their outcome?** I compared three classifiers at enrollment, after each semester of the first year, and with all 36 fields in the [UCI dataset](https://doi.org/10.24432/C5MC89). The target is a student's status at the end of the normal duration of their degree program.

The largest gain came after the first semester. Logistic Regression improved from **48.26% to 61.78% balanced accuracy** when the first six academic measurements became available. In the full benchmark, Random Forest got more predictions right overall, while Logistic Regression identified **28 more of the 238 students still enrolled**.

![Accuracy, balanced accuracy, weighted F1 and Enrolled recall for three models](reports/figures/model_comparison.png)

## Test results

The same 1,328 students appear in every test set. These are the **full benchmark** results, including both semesters. Precision, recall and F1 use class-support weights. Macro F1 and balanced accuracy give each class equal weight.

| Classifier | Accuracy | Balanced accuracy | Precision | Recall | F1 | Macro F1 |
|---|---:|---:|---:|---:|---:|---:|
| Logistic Regression | 76.20% | **68.53%** | 75.04% | 76.20% | **75.39%** | **69.21%** |
| Decision Tree | 67.47% | 60.75% | 67.47% | 67.47% | 67.46% | 60.63% |
| Random Forest | **77.11%** | 66.79% | **75.64%** | **77.11%** | 74.83% | 67.65% |

A majority-class rule that always predicts Graduate gets 49.92% accuracy and 33.33% balanced accuracy on this split. Weighted recall equals accuracy in this single-label task. Balanced accuracy is the mean of the three class recalls.

**Why I would start with Logistic Regression for further study.** It correctly classified 96 of 238 Enrolled students, versus 68 for Random Forest. The forest recognized more graduates (625 versus 591) and dropouts (331 versus 325). Even the highest Enrolled recall was only 40.34%, so all three models miss most students in that group.

![Confusion matrices with counts and within-class percentages for the full benchmark](reports/figures/confusion_matrices.png)

[All 12 runs](reports/metrics.csv) · [Per-class scores](reports/per_class.csv) · [Confusion matrix counts](reports/confusion_matrices.csv)

## Prediction timing and leakage

The label **Enrolled** means the student was still studying at the end of the standard program duration. It does not record whether they eventually graduated.

| Feature set | Inputs | Information available to the model |
|---|---:|---|
| Enrollment | 18 | Application, prior education, admission, family background and demographic fields |
| Semester 1 | 24 | Enrollment plus six first-semester measures, including units passed and grades |
| Semester 2 | 30 | Semester 1 plus the equivalent six second-semester measures |
| Full benchmark | 36 | Semester 2 plus tuition, debt, scholarship, unemployment, inflation and GDP |

![Balanced accuracy for every classifier at each stage of the feature comparison](reports/figures/horizons.png)

The first three rows use conservative [feature lists](student_success/schema.py). The six extra fields are reserved for the original benchmark because the CSV lacks individual timestamps to verify financial status and the publication dates of economic indicators. The last column changes the inputs at the same horizon.

Using semester results at enrollment would expose future information. Even after semester two, zero grades or no activity may reflect a withdrawal that has already happened. The file lacks withdrawal dates, so I cannot isolate students still at risk on a given day. These results describe **retrospective classification**. An early-warning evaluation would need dated snapshots, a cohort still enrolled at each cutoff and a later intake for testing.

## What the data shows

The [dataset authors](https://doi.org/10.3390/data7110146) describe a single higher education institution in Portugal. Among **4,424 students**, 2,209 graduated, 1,421 dropped out and 794 remained enrolled. The following summaries cover the full cohort. They do not determine the fitted transforms or model settings.

- **Academic progress.** Median second-semester units passed were 0 for Dropout, 4 for Enrolled and 6 for Graduate. The median first-semester grade for Dropout was 10.9 out of 20, falling to 0 in semester two. [Academic progress and age](reports/figures/academic_progress.png)
- **Financial status.** The dropout share was 86.6% among students with overdue tuition (457 of 528) and 24.7% among those with current tuition (964 of 3,896). The larger group had more dropouts in absolute numbers. Comparing rates changes the interpretation. [Within-group percentages](reports/figures/financial_status.png) · [Counts](reports/outcomes.csv)
- **Overlapping signals.** The number of units passed in semesters one and two had a Pearson correlation of about 0.90. Treat these measures as related evidence. [Correlation heatmap](reports/figures/correlations.png)

These associations do not establish causes. The data includes sensitive demographic and socioeconomic features. I have not established subgroup fairness, calibration or generalization to other institutions. The results are unsuitable for individual decisions about admissions, funding or support.

## How the pipeline works

1. **Ingest and validate.** Fetch the [official UCI release](https://archive.ics.uci.edu/dataset/697/predict+students+dropout+and+academic+success), verify the CSV checksum and normalize its semicolon format, encoding, quotes and tabbed header. Check the schema, class labels, missing values, duplicates, binary flags, code ranges, grades and unit counts. The source already has no missing values or exact duplicates. All 4,424 records remain. Three second-semester rows report more units without evaluations than enrolled units. The [audit](reports/audit.json) flags them for review.
2. **Split once.** Preserve the university project's stratified 70/30 split with `random_state=42`. Training has 3,096 rows. Testing has 427 Dropout, 238 Enrolled and 663 Graduate rows. No exact feature vectors cross the split in any scenario.
3. **Fit on training data.** Each scikit-learn `Pipeline` uses a `ColumnTransformer` to one-hot encode 10 coded fields and pass through the other inputs. Fourteen category values across five columns appear only in the test set. `handle_unknown="ignore"` gives them all-zero indicator blocks. The full model uses 240 encoded features. Logistic Regression standardizes the entire encoded matrix, as in the coursework. Both tree models use unscaled inputs.
4. **Train and evaluate.** Fit Logistic Regression (up to 10,000 iterations), a Decision Tree and a 100-tree Random Forest with fixed seeds. No hyperparameters were tuned on the test data. Report class metrics, weighted averages and confusion counts. Results come from one random holdout, so small differences may change across splits.

### Academic context

I developed **Academic Success** as a university project and completed the full workflow independently, from data preparation and exploratory analysis through model training and evaluation. The original course practicals informed the choice of classifiers and metrics. This repository adds modular code, automated checks and a comparison across prediction horizons.

The original script created indicator columns before splitting, giving it a 254-column vocabulary. I reran that version to verify the coursework results, then moved encoding inside each fitted pipeline. With 14 fewer columns the tree models can choose different splits, even with the same seed. The results above come from the corrected pipeline.

## Reproduce the analysis

Use **Python 3.11** and Git. The first run needs internet access to install the pinned packages and retrieve the UCI data. Subsequent runs reuse a checksum-verified cache.

```bash
git clone https://github.com/Omar1Aux/student-success-prediction.git
cd student-success-prediction
python -m venv .venv
```

Activate the environment with `.\.venv\Scripts\Activate.ps1` in Windows PowerShell or `source .venv/bin/activate` in macOS or Linux shells. Then run the following from the repository root.

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python -m student_success
```

The tests rebuild the reports in a temporary directory, compare the numeric outputs with the published files and reconstruct the scores from confusion counts. The final command refreshes `reports/` and writes the local cleaned dataset to `data/processed/academic_success_clean.csv`. No notebook, Excel installation or credentials are required.

To run offline with an existing semicolon-delimited UCI CSV or the original course export, supply the file explicitly. This bypasses the download and records the actual input checksum. A separate output folder keeps the published results intact.

```bash
python -m student_success --input path/to/data.csv --output build
```

| Location | Contents |
|---|---|
| [student_success/](student_success/) | Input handling, schema, validation, exploratory summaries, preprocessing, training, scoring and plots |
| [tests/](tests/) | Input, leakage, reproducibility and metric checks |
| [reports/](reports/) | Aggregate CSVs, [feature inventory](reports/feature_inventory.csv), audit and six figures |
| `data/` | Ignored raw and processed records, created locally |

## Data attribution

Valentim Realinho, Mónica Vieira Martins, Jorge Machado and Luís Baptista (2021). *Predict Students' Dropout and Academic Success*. UCI Machine Learning Repository. [DOI 10.24432/C5MC89](https://doi.org/10.24432/C5MC89).

The dataset is licensed under [Creative Commons Attribution 4.0 International (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/). I normalized headers and CSV formatting, encoded features for modeling and produced aggregate summaries, model evaluations and figures. The repository excludes student-level data, original coursework documents and the macro-enabled workbook.
