"""Feature roles and availability for the UCI 697 release."""

TARGET = "Target"
LABELS = ["Dropout", "Enrolled", "Graduate"]
SEED = 42

CATEGORICAL = [
    "Marital status",
    "Application mode",
    "Application order",
    "Course",
    "Previous qualification",
    "Nacionality",  # UCI spelling
    "Mother's qualification",
    "Father's qualification",
    "Mother's occupation",
    "Father's occupation",
]
ENTRY_FLAGS = [
    "Daytime/evening attendance",
    "Displaced",
    "Educational special needs",
    "Gender",
    "International",
]
FINANCE = ["Debtor", "Tuition fees up to date", "Scholarship holder"]
BINARY = ENTRY_FLAGS + FINANCE
ENTRY_NUMBERS = ["Previous qualification (grade)", "Admission grade", "Age at enrollment"]
ECONOMY = ["Unemployment rate", "Inflation rate", "GDP"]


def semester(term: str) -> list[str]:
    measures = ("credited", "enrolled", "evaluations", "approved", "grade", "without evaluations")
    return [f"Curricular units {term} sem ({measure})" for measure in measures]


FIRST = semester("1st")
SECOND = semester("2nd")
NUMERIC = ENTRY_NUMBERS + FIRST + SECOND + ECONOMY
FEATURES = CATEGORICAL + BINARY + NUMERIC

# Use explicit allowlists so that a new field cannot leak into an earlier horizon.
ENTRY = CATEGORICAL + ENTRY_FLAGS + ENTRY_NUMBERS
SCENARIOS = {
    "Enrollment": ENTRY,
    "Semester 1": ENTRY + FIRST,
    "Semester 2": ENTRY + FIRST + SECOND,
    "Full benchmark": FEATURES,
}
