import pandas as pd
import numpy as np
import joblib

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
)


# ============================================================
# CONFIGURATION
# ============================================================

CSV_FILE = "training_data/apartment_training_data.csv"
MODEL_FILE = "models/room_windowed_random_forest.pkl"
MODEL_INFO_FILE = "models/room_windowed_model_info.pkl"

SENSOR_COLUMNS = [
    "esp32_1",
    "esp32_2",
    "esp32_3",
]

TARGET = "label"
GROUP = "session_id"

# Data is collected every 0.5 seconds.
# 10 samples = 5 seconds.
WINDOW_SIZE = 20

TEST_SIZE = 0.25
MAX_SPLIT_ATTEMPTS = 1000

RANDOM_FOREST_STATE = 42


# ============================================================
# LOAD DATA
# ============================================================

print()
print("======================================")
print("     WINDOWED ROOM MODEL TRAINING")
print("======================================")
print()

df = pd.read_csv(CSV_FILE)

print(f"Loaded {len(df)} raw samples.")
print(f"Sessions: {df[GROUP].nunique()}")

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
# SORT DATA
# ============================================================

# Make sure samples within each session are in
# chronological order.

df["timestamp"] = pd.to_datetime(
    df["timestamp"]
)

df = df.sort_values(
    by=[GROUP, "timestamp"]
).reset_index(drop=True)


# ============================================================
# CREATE WINDOW FEATURES
# ============================================================

print()
print("======================================")
print("        CREATING 5-SECOND WINDOWS")
print("======================================")
print()

window_rows = []


# Process each recording session separately.
# This prevents a window from containing samples
# from two different recording sessions.

for session_id, session_df in df.groupby(GROUP):

    session_df = (
        session_df
        .sort_values("timestamp")
        .reset_index(drop=True)
    )

    # Get the label for this recording session.
    session_label = session_df[TARGET].iloc[0]

    # Safety check: every session should have one label.
    unique_labels = session_df[TARGET].unique()

    if len(unique_labels) != 1:

        print(
            f"WARNING: Session {session_id} "
            "contains multiple labels."
        )

        continue

    # --------------------------------------------------------
    # SLIDING WINDOW
    # --------------------------------------------------------

    # Move forward ONE sample at a time.
    #
    # Example:
    # Window 1 = samples 0-9
    # Window 2 = samples 1-10
    # Window 3 = samples 2-11
    #
    # This gives us overlapping 5-second windows.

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
        # CREATE FEATURES FOR EACH ESP32
        # ----------------------------------------------------

        for sensor in SENSOR_COLUMNS:

            values = window[sensor]

            row[f"{sensor}_mean"] = (
                values.mean()
            )

            row[f"{sensor}_std"] = (
                values.std()
            )

            row[f"{sensor}_min"] = (
                values.min()
            )

            row[f"{sensor}_max"] = (
                values.max()
            )

            row[f"{sensor}_range"] = (
                values.max()
                - values.min()
            )

        window_rows.append(row)


# ============================================================
# CREATE WINDOWED DATAFRAME
# ============================================================

window_df = pd.DataFrame(
    window_rows
)

print(
    f"Created {len(window_df)} "
    "5-second windows."
)

print()
print("Windows per label:")
print(
    window_df[TARGET].value_counts()
)


# ============================================================
# DEFINE MODEL FEATURES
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
    f"Number of model features: "
    f"{len(FEATURES)}"
)

print()
print("Features:")

for feature in FEATURES:
    print(f"  {feature}")


# ============================================================
# PREPARE X, Y, AND GROUPS
# ============================================================

X = window_df[FEATURES]
y = window_df[TARGET]

groups = window_df[GROUP]

all_labels = set(
    y.unique()
)


# ============================================================
# FIND VALID SESSION-BASED SPLIT
# ============================================================

print()
print("======================================")
print("      FINDING SESSION-BASED SPLIT")
print("======================================")
print()

valid_split_found = False
selected_random_state = None


for random_state in range(
    MAX_SPLIT_ATTEMPTS
):

    splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=TEST_SIZE,
        random_state=random_state,
    )

    train_indices, test_indices = next(
        splitter.split(
            X,
            y,
            groups=groups,
        )
    )

    y_train_candidate = (
        y.iloc[train_indices]
    )

    y_test_candidate = (
        y.iloc[test_indices]
    )

    train_labels = set(
        y_train_candidate.unique()
    )

    test_labels = set(
        y_test_candidate.unique()
    )

    # Every class must appear in BOTH
    # training and testing.

    if (
        train_labels == all_labels
        and test_labels == all_labels
    ):

        valid_split_found = True
        selected_random_state = random_state
        break


if not valid_split_found:

    raise RuntimeError(
        "Could not find a valid "
        "session-based split."
    )


print(
    "Valid split found with "
    f"random_state="
    f"{selected_random_state}"
)


# ============================================================
# CREATE TRAIN / TEST SETS
# ============================================================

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


train_sessions = (
    window_df
    .iloc[train_indices][GROUP]
    .unique()
)

test_sessions = (
    window_df
    .iloc[test_indices][GROUP]
    .unique()
)


# ============================================================
# DISPLAY DATASET SPLIT
# ============================================================

print()
print("======================================")
print("          DATASET SPLIT")
print("======================================")
print()

print(
    f"Training windows: "
    f"{len(X_train)}"
)

print(
    f"Testing windows:  "
    f"{len(X_test)}"
)

print()

print(
    f"Training sessions: "
    f"{len(train_sessions)}"
)

print(
    f"Testing sessions:  "
    f"{len(test_sessions)}"
)

print()

print("Training label counts:")
print(
    y_train.value_counts()
)

print()

print("Testing label counts:")
print(
    y_test.value_counts()
)


# ============================================================
# VERIFY NO SESSION LEAKAGE
# ============================================================

train_session_set = set(
    train_sessions
)

test_session_set = set(
    test_sessions
)

overlap = (
    train_session_set
    .intersection(
        test_session_set
    )
)


if overlap:

    raise RuntimeError(
        "ERROR: Session leakage detected!"
    )


print()
print(
    "Session leakage check: PASSED"
)


# ============================================================
# CREATE RANDOM FOREST
# ============================================================

print()
print("======================================")
print("          TRAINING MODEL")
print("======================================")
print()


model = RandomForestClassifier(

    n_estimators=300,

    random_state=RANDOM_FOREST_STATE,

    class_weight="balanced",

    n_jobs=-1,
)


# ============================================================
# TRAIN MODEL
# ============================================================

model.fit(
    X_train,
    y_train
)

print(
    "Training complete."
)


# ============================================================
# TRAINING PREDICTIONS
# ============================================================

train_predictions = (
    model.predict(
        X_train
    )
)

train_accuracy = (
    accuracy_score(
        y_train,
        train_predictions
    )
)


# ============================================================
# TEST PREDICTIONS
# ============================================================

test_predictions = (
    model.predict(
        X_test
    )
)

test_accuracy = (
    accuracy_score(
        y_test,
        test_predictions
    )
)


# ============================================================
# RESULTS
# ============================================================

print()
print("======================================")
print("             RESULTS")
print("======================================")
print()

print(
    f"Training accuracy: "
    f"{train_accuracy * 100:.2f}%"
)

print(
    f"Testing accuracy:  "
    f"{test_accuracy * 100:.2f}%"
)

print()

print(
    "Baseline instantaneous model: "
    "65.72%"
)

print(
    f"Windowed model:               "
    f"{test_accuracy * 100:.2f}%"
)

print()

improvement = (
    test_accuracy * 100
    - 65.72
)

print(
    f"Difference from baseline: "
    f"{improvement:+.2f} "
    "percentage points"
)


# ============================================================
# CLASSIFICATION REPORT
# ============================================================

print()
print("Classification Report:")
print()

print(
    classification_report(
        y_test,
        test_predictions,
        zero_division=0,
    )
)


# ============================================================
# CONFUSION MATRIX
# ============================================================

labels = sorted(
    y.unique()
)

matrix = confusion_matrix(
    y_test,
    test_predictions,
    labels=labels,
)

matrix_df = pd.DataFrame(
    matrix,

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


# ============================================================
# PER-CLASS ACCURACY
# ============================================================

print()
print(
    "Per-Class Accuracy:"
)
print()


for i, label in enumerate(labels):

    total_actual = (
        matrix[i].sum()
    )

    correct = (
        matrix[i][i]
    )

    if total_actual > 0:

        class_accuracy = (
            correct
            / total_actual
        )

        print(
            f"{label}: "
            f"{class_accuracy * 100:.2f}% "
            f"({correct}/{total_actual})"
        )


# ============================================================
# FEATURE IMPORTANCE
# ============================================================

importance_df = pd.DataFrame({

    "feature":
        FEATURES,

    "importance":
        model.feature_importances_,
})


importance_df = (
    importance_df
    .sort_values(
        by="importance",
        ascending=False,
    )
)


print()
print("======================================")
print("         FEATURE IMPORTANCE")
print("======================================")
print()

print(
    importance_df.to_string(
        index=False
    )
)


# ============================================================
# SENSOR-LEVEL IMPORTANCE
# ============================================================

sensor_importance = {}

for sensor in SENSOR_COLUMNS:

    sensor_features = [
        feature
        for feature in FEATURES
        if feature.startswith(sensor)
    ]

    total_importance = (
        importance_df[
            importance_df["feature"].isin(
                sensor_features
            )
        ]["importance"].sum()
    )

    sensor_importance[sensor] = (
        total_importance
    )


print()
print(
    "Total Importance by ESP32:"
)
print()


for sensor, importance in sorted(
    sensor_importance.items(),
    key=lambda x: x[1],
    reverse=True,
):

    print(
        f"{sensor}: "
        f"{importance:.4f}"
    )


# ============================================================
# DISPLAY TEST SESSIONS
# ============================================================

print()
print("======================================")
print("           TEST SESSIONS")
print("======================================")
print()


test_session_ids = set(
    test_sessions
)

test_session_info = (
    df[
        df[GROUP].isin(
            test_session_ids
        )
    ]
    .groupby(GROUP)
    .agg(
        label=(TARGET, "first"),
        samples=(TARGET, "size"),
        fan=("bedroom_a_fan", "first"),
    )
)


print(
    test_session_info.to_string()
)


# ============================================================
# SAVE MODEL
# ============================================================

joblib.dump(
    model,
    MODEL_FILE
)


# ============================================================
# SAVE MODEL INFORMATION
# ============================================================

model_info = {

    "features":
        FEATURES,

    "sensor_columns":
        SENSOR_COLUMNS,

    "window_size":
        WINDOW_SIZE,

    "window_seconds":
        WINDOW_SIZE * 0.5,

    "labels":
        labels,

    "training_windows":
        len(X_train),

    "testing_windows":
        len(X_test),

    "training_sessions":
        len(train_sessions),

    "testing_sessions":
        len(test_sessions),

    "test_accuracy":
        test_accuracy,

    "split_random_state":
        selected_random_state,
}


joblib.dump(
    model_info,
    MODEL_INFO_FILE
)


# ============================================================
# FINISHED
# ============================================================

print()
print("======================================")
print("            MODEL SAVED")
print("======================================")
print()

print(
    f"Model saved to: "
    f"{MODEL_FILE}"
)

print(
    f"Model information saved to: "
    f"{MODEL_INFO_FILE}"
)

print()