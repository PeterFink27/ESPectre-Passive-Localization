import pandas as pd
import numpy as np

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
)


# ============================================================
# CONFIGURATION
# ============================================================

CSV_FILE = "training_data/apartment_training_data.csv"

SENSOR_COLUMNS = [
    "esp32_1",
    "esp32_2",
    "esp32_3",
]

TARGET = "label"
GROUP = "session_id"

# ESPectre data is collected every 0.5 seconds
SAMPLE_INTERVAL = 0.5

# 20 samples * 0.5 seconds = 10 seconds
WINDOW_SIZE = 20
WINDOW_SECONDS = WINDOW_SIZE * SAMPLE_INTERVAL

# With ~37 sessions, 4 folds gives roughly
# 27-28 training sessions and 9-10 testing sessions per fold.
N_SPLITS = 4

RANDOM_STATE = 42


# ============================================================
# LOAD DATA
# ============================================================

print()
print("======================================")
print("  STRATIFIED GROUP CROSS-VALIDATION")
print("======================================")
print()

df = pd.read_csv(CSV_FILE)

print(f"Loaded {len(df)} raw samples.")
print(f"Sessions: {df[GROUP].nunique()}")
print(f"Window size: {WINDOW_SIZE} samples")
print(f"Window duration: {WINDOW_SECONDS:.1f} seconds")

print()
print("Raw samples per label:")
print(df[TARGET].value_counts())

print()
print("Sessions per label:")
print(
    df.groupby(TARGET)[GROUP]
    .nunique()
    .sort_values(ascending=False)
)


# ============================================================
# VALIDATE REQUIRED COLUMNS
# ============================================================

required_columns = (
    SENSOR_COLUMNS
    + [
        TARGET,
        GROUP,
        "timestamp",
    ]
)

missing_columns = [
    column
    for column in required_columns
    if column not in df.columns
]

if missing_columns:
    raise ValueError(
        f"CSV is missing required columns: {missing_columns}"
    )


# ============================================================
# CONVERT AND SORT TIMESTAMPS
# ============================================================

df["timestamp"] = pd.to_datetime(
    df["timestamp"]
)

df = df.sort_values(
    by=[GROUP, "timestamp"]
).reset_index(drop=True)


# ============================================================
# CHECK SESSION LABELS
# ============================================================

print()
print("======================================")
print("        CHECKING SESSIONS")
print("======================================")
print()

invalid_sessions = []

for session_id, session_df in df.groupby(GROUP):

    unique_labels = session_df[TARGET].unique()

    if len(unique_labels) != 1:
        invalid_sessions.append(session_id)


if invalid_sessions:

    print(
        "WARNING: These sessions contain multiple labels:"
    )

    for session_id in invalid_sessions:
        print(f"  {session_id}")

else:

    print(
        "All sessions contain exactly one label: PASSED"
    )


# ============================================================
# CREATE WINDOW FEATURES
# ============================================================

print()
print("======================================")
print(
    f"    CREATING {WINDOW_SECONDS:.1f}-SECOND WINDOWS"
)
print("======================================")
print()

window_rows = []

skipped_short_sessions = []


for session_id, session_df in df.groupby(GROUP):

    session_df = (
        session_df
        .sort_values("timestamp")
        .reset_index(drop=True)
    )

    unique_labels = session_df[TARGET].unique()

    # Skip invalid sessions
    if len(unique_labels) != 1:
        continue

    session_label = unique_labels[0]

    # A session must contain at least WINDOW_SIZE samples
    # to create one complete window.

    if len(session_df) < WINDOW_SIZE:

        skipped_short_sessions.append(
            (
                session_id,
                session_label,
                len(session_df),
            )
        )

        continue

    # --------------------------------------------------------
    # SLIDING WINDOWS
    # --------------------------------------------------------
    #
    # Window 1: samples 0-19
    # Window 2: samples 1-20
    # Window 3: samples 2-21
    #
    # Windows overlap, but sessions never overlap between
    # training and testing.

    for start in range(
        0,
        len(session_df) - WINDOW_SIZE + 1
    ):

        end = start + WINDOW_SIZE

        window = session_df.iloc[start:end]

        row = {
            GROUP: session_id,
            TARGET: session_label,
        }

        # ----------------------------------------------------
        # TEMPORAL FEATURES
        # ----------------------------------------------------

        for sensor in SENSOR_COLUMNS:

            values = window[sensor]

            row[f"{sensor}_mean"] = values.mean()

            row[f"{sensor}_std"] = values.std()

            row[f"{sensor}_min"] = values.min()

            row[f"{sensor}_max"] = values.max()

            row[f"{sensor}_range"] = (
                values.max()
                - values.min()
            )

        window_rows.append(row)


# ============================================================
# REPORT SKIPPED SESSIONS
# ============================================================

if skipped_short_sessions:

    print(
        "Sessions skipped because they were shorter "
        f"than {WINDOW_SIZE} samples:"
    )

    for (
        session_id,
        label,
        sample_count,
    ) in skipped_short_sessions:

        print(
            f"  {session_id} | "
            f"{label} | "
            f"{sample_count} samples"
        )

    print()


# ============================================================
# CREATE WINDOW DATAFRAME
# ============================================================

window_df = pd.DataFrame(
    window_rows
)

if len(window_df) == 0:
    raise RuntimeError(
        "No valid windows were created."
    )


print(
    f"Created {len(window_df)} "
    f"{WINDOW_SECONDS:.1f}-second windows."
)

print()

print("Windows per label:")
print(
    window_df[TARGET].value_counts()
)

print()

print(
    "Usable sessions after windowing:"
)

print(
    window_df.groupby(TARGET)[GROUP]
    .nunique()
    .sort_values(ascending=False)
)


# ============================================================
# DEFINE FEATURES
# ============================================================

FEATURES = []

for sensor in SENSOR_COLUMNS:

    FEATURES.extend([
        f"{sensor}_mean",
        f"{sensor}_std",
        f"{sensor}_min",
        f"{sensor}_max",
        f"{sensor}_range",
    ])


print()
print(
    f"Number of model features: {len(FEATURES)}"
)

print()

for feature in FEATURES:
    print(f"  {feature}")


# ============================================================
# PREPARE MODEL DATA
# ============================================================

X = window_df[FEATURES]

y = window_df[TARGET]

groups = window_df[GROUP]

labels = sorted(
    y.unique()
)


# ============================================================
# CREATE STRATIFIED GROUP CROSS-VALIDATION
# ============================================================

cv = StratifiedGroupKFold(
    n_splits=N_SPLITS,
    shuffle=True,
    random_state=RANDOM_STATE,
)


# ============================================================
# RESULT STORAGE
# ============================================================

fold_accuracies = []

fold_class_accuracies = {
    label: []
    for label in labels
}

total_confusion_matrix = np.zeros(
    (
        len(labels),
        len(labels),
    ),
    dtype=int,
)

all_true = []
all_predictions = []


# ============================================================
# START CROSS-VALIDATION
# ============================================================

print()
print("======================================")
print("       STARTING CROSS-VALIDATION")
print("======================================")
print()


for fold_number, (
    train_indices,
    test_indices,
) in enumerate(
    cv.split(
        X,
        y,
        groups=groups,
    ),
    start=1,
):

    print()
    print("======================================")
    print(
        f"               FOLD {fold_number}"
    )
    print("======================================")
    print()

    # --------------------------------------------------------
    # SPLIT DATA
    # --------------------------------------------------------

    X_train = X.iloc[
        train_indices
    ]

    X_test = X.iloc[
        test_indices
    ]

    y_train = y.iloc[
        train_indices
    ]

    y_test = y.iloc[
        test_indices
    ]

    train_groups = groups.iloc[
        train_indices
    ]

    test_groups = groups.iloc[
        test_indices
    ]


    # --------------------------------------------------------
    # CHECK SESSION LEAKAGE
    # --------------------------------------------------------

    train_sessions = set(
        train_groups.unique()
    )

    test_sessions = set(
        test_groups.unique()
    )

    overlap = (
        train_sessions
        .intersection(
            test_sessions
        )
    )

    if overlap:

        raise RuntimeError(
            f"Session leakage detected "
            f"in Fold {fold_number}: {overlap}"
        )


    # --------------------------------------------------------
    # BASIC FOLD INFORMATION
    # --------------------------------------------------------

    print(
        f"Training sessions: "
        f"{len(train_sessions)}"
    )

    print(
        f"Testing sessions:  "
        f"{len(test_sessions)}"
    )

    print(
        f"Training windows:  "
        f"{len(X_train)}"
    )

    print(
        f"Testing windows:   "
        f"{len(X_test)}"
    )

    print()

    print("Training labels:")
    print(
        y_train.value_counts()
    )

    print()

    print("Testing labels:")
    print(
        y_test.value_counts()
    )


    # --------------------------------------------------------
    # CHECK CLASS COVERAGE
    # --------------------------------------------------------

    train_label_set = set(
        y_train.unique()
    )

    test_label_set = set(
        y_test.unique()
    )

    missing_train_labels = (
        set(labels)
        - train_label_set
    )

    missing_test_labels = (
        set(labels)
        - test_label_set
    )


    if missing_train_labels:

        print()
        print(
            "WARNING: Training fold is missing: "
            f"{missing_train_labels}"
        )


    if missing_test_labels:

        print()
        print(
            "WARNING: Testing fold is missing: "
            f"{missing_test_labels}"
        )


    if (
        not missing_train_labels
        and not missing_test_labels
    ):

        print()
        print(
            "Class coverage check: PASSED"
        )


    # --------------------------------------------------------
    # CREATE RANDOM FOREST
    # --------------------------------------------------------

    model = RandomForestClassifier(

        n_estimators=300,

        random_state=RANDOM_STATE,

        class_weight="balanced",

        n_jobs=-1,
    )


    # --------------------------------------------------------
    # TRAIN
    # --------------------------------------------------------

    model.fit(
        X_train,
        y_train
    )


    # --------------------------------------------------------
    # PREDICT
    # --------------------------------------------------------

    predictions = model.predict(
        X_test
    )


    # --------------------------------------------------------
    # ACCURACY
    # --------------------------------------------------------

    accuracy = accuracy_score(
        y_test,
        predictions
    )

    fold_accuracies.append(
        accuracy
    )


    print()
    print(
        f"Fold {fold_number} accuracy: "
        f"{accuracy * 100:.2f}%"
    )


    # --------------------------------------------------------
    # CONFUSION MATRIX
    # --------------------------------------------------------

    fold_matrix = confusion_matrix(
        y_test,
        predictions,
        labels=labels,
    )

    total_confusion_matrix += (
        fold_matrix
    )


    matrix_df = pd.DataFrame(

        fold_matrix,

        index=[
            f"Actual_{label}"
            for label in labels
        ],

        columns=[
            f"Pred_{label}"
            for label in labels
        ],
    )


    print()
    print("Confusion Matrix:")
    print()

    print(
        matrix_df
    )


    # --------------------------------------------------------
    # PER-CLASS ACCURACY
    # --------------------------------------------------------

    print()
    print("Per-Class Accuracy:")
    print()


    for i, label in enumerate(labels):

        total_actual = (
            fold_matrix[i].sum()
        )

        correct = (
            fold_matrix[i][i]
        )

        if total_actual > 0:

            class_accuracy = (
                correct
                / total_actual
            )

            fold_class_accuracies[
                label
            ].append(
                class_accuracy
            )

            print(
                f"{label}: "
                f"{class_accuracy * 100:.2f}% "
                f"({correct}/{total_actual})"
            )

        else:

            print(
                f"{label}: "
                "Not present in this fold"
            )


    # --------------------------------------------------------
    # SAVE PREDICTIONS
    # --------------------------------------------------------

    all_true.extend(
        y_test.tolist()
    )

    all_predictions.extend(
        predictions.tolist()
    )


    # --------------------------------------------------------
    # TEST SESSION INFORMATION
    # --------------------------------------------------------

    print()
    print("Test Sessions:")
    print()


    test_session_df = df[
        df[GROUP].isin(
            test_sessions
        )
    ]


    aggregation = {
        "label": (
            TARGET,
            "first",
        ),

        "samples": (
            TARGET,
            "size",
        ),
    }


    # Only include fan information if the
    # column exists in the CSV.

    if "bedroom_a_fan" in df.columns:

        aggregation["fan"] = (
            "bedroom_a_fan",
            "first",
        )


    test_session_info = (
        test_session_df
        .groupby(GROUP)
        .agg(**aggregation)
    )


    print(
        test_session_info.to_string()
    )


# ============================================================
# CROSS-VALIDATION RESULTS
# ============================================================

print()
print()
print("======================================")
print("      CROSS-VALIDATION RESULTS")
print("======================================")
print()


for i, accuracy in enumerate(
    fold_accuracies,
    start=1,
):

    print(
        f"Fold {i}: "
        f"{accuracy * 100:.2f}%"
    )


# ============================================================
# MEAN AND STANDARD DEVIATION
# ============================================================

mean_accuracy = np.mean(
    fold_accuracies
)

std_accuracy = np.std(
    fold_accuracies
)


print()

print(
    f"Mean fold accuracy: "
    f"{mean_accuracy * 100:.2f}%"
)

print(
    f"Fold standard deviation: "
    f"{std_accuracy * 100:.2f} "
    "percentage points"
)


# ============================================================
# AVERAGE PER-CLASS ACCURACY
# ============================================================

print()
print("======================================")
print("      AVERAGE PER-CLASS ACCURACY")
print("======================================")
print()


for label in labels:

    scores = (
        fold_class_accuracies[
            label
        ]
    )

    if scores:

        mean_class_accuracy = (
            np.mean(scores)
        )

        std_class_accuracy = (
            np.std(scores)
        )

        print(
            f"{label}: "
            f"{mean_class_accuracy * 100:.2f}% "
            f"+/- "
            f"{std_class_accuracy * 100:.2f}"
        )


# ============================================================
# COMBINED CONFUSION MATRIX
# ============================================================

combined_matrix_df = pd.DataFrame(

    total_confusion_matrix,

    index=[
        f"Actual_{label}"
        for label in labels
    ],

    columns=[
        f"Pred_{label}"
        for label in labels
    ],
)


print()
print("======================================")
print("      COMBINED CONFUSION MATRIX")
print("======================================")
print()

print(
    combined_matrix_df
)


# ============================================================
# OVERALL CLASSIFICATION REPORT
# ============================================================

print()
print("======================================")
print("    OVERALL CLASSIFICATION REPORT")
print("======================================")
print()


print(
    classification_report(
        all_true,
        all_predictions,
        labels=labels,
        zero_division=0,
    )
)


# ============================================================
# OVERALL HELD-OUT ACCURACY
# ============================================================

overall_accuracy = accuracy_score(
    all_true,
    all_predictions
)


print(
    f"Overall accuracy across all "
    f"held-out predictions: "
    f"{overall_accuracy * 100:.2f}%"
)


# ============================================================
# FINAL SUMMARY
# ============================================================

print()
print("======================================")
print("              SUMMARY")
print("======================================")
print()

print(
    f"Raw samples: "
    f"{len(df)}"
)

print(
    f"Raw sessions: "
    f"{df[GROUP].nunique()}"
)

print(
    f"Usable windowed sessions: "
    f"{window_df[GROUP].nunique()}"
)

print(
    f"Window size: "
    f"{WINDOW_SIZE} samples"
)

print(
    f"Window duration: "
    f"{WINDOW_SECONDS:.1f} seconds"
)

print(
    f"Number of folds: "
    f"{N_SPLITS}"
)

print()

print(
    f"Mean fold accuracy: "
    f"{mean_accuracy * 100:.2f}%"
)

print(
    f"Fold standard deviation: "
    f"{std_accuracy * 100:.2f} "
    "percentage points"
)

print(
    f"Overall held-out accuracy: "
    f"{overall_accuracy * 100:.2f}%"
)

print()

print(
    "Previous 10-second single-split "
    "accuracy: 86.08%"
)

print()