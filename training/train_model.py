import pandas as pd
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
MODEL_FILE = "models/room_random_forest.pkl"

FEATURES = [
    "esp32_1",
    "esp32_2",
    "esp32_3",
]

TARGET = "label"
GROUP = "session_id"

TEST_SIZE = 0.25
MAX_SPLIT_ATTEMPTS = 1000


# ============================================================
# LOAD DATA
# ============================================================

print()
print("======================================")
print("       ROOM MODEL TRAINING")
print("======================================")
print()

df = pd.read_csv(CSV_FILE)

print(f"Loaded {len(df)} samples.")
print(f"Sessions: {df[GROUP].nunique()}")

print()
print("Samples per label:")
print(df[TARGET].value_counts())

print()
print("Sessions per label:")
print(
    df.groupby(TARGET)[GROUP]
    .nunique()
    .sort_values(ascending=False)
)


# ============================================================
# PREPARE FEATURES
# ============================================================

X = df[FEATURES]
y = df[TARGET]

# session_id is NOT given to the model.
# It is only used to make sure an entire recording session
# stays in either training or testing.
groups = df[GROUP]

all_labels = set(y.unique())


# ============================================================
# FIND VALID TRAIN / TEST SPLIT
# ============================================================

print()
print("======================================")
print("      FINDING SESSION-BASED SPLIT")
print("======================================")
print()

valid_split_found = False
selected_random_state = None

for random_state in range(MAX_SPLIT_ATTEMPTS):

    splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=TEST_SIZE,
        random_state=random_state,
    )

    train_indices, test_indices = next(
        splitter.split(
            X,
            y,
            groups=groups
        )
    )

    y_train_candidate = y.iloc[train_indices]
    y_test_candidate = y.iloc[test_indices]

    train_labels = set(
        y_train_candidate.unique()
    )

    test_labels = set(
        y_test_candidate.unique()
    )

    # We only accept the split if EVERY class appears
    # in BOTH training and testing.
    if (
        train_labels == all_labels
        and test_labels == all_labels
    ):

        valid_split_found = True
        selected_random_state = random_state
        break


if not valid_split_found:

    raise RuntimeError(
        "Could not find a valid session-based split "
        f"after {MAX_SPLIT_ATTEMPTS} attempts."
    )


print(
    "Valid split found with "
    f"random_state={selected_random_state}"
)


# ============================================================
# CREATE TRAIN / TEST DATA
# ============================================================

X_train = X.iloc[train_indices]
X_test = X.iloc[test_indices]

y_train = y.iloc[train_indices]
y_test = y.iloc[test_indices]

train_sessions = df.iloc[
    train_indices
][GROUP].unique()

test_sessions = df.iloc[
    test_indices
][GROUP].unique()


# ============================================================
# DISPLAY SPLIT
# ============================================================

print()
print("======================================")
print("          DATASET SPLIT")
print("======================================")
print()

print(
    f"Training samples: {len(X_train)}"
)

print(
    f"Testing samples:  {len(X_test)}"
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
print(y_train.value_counts())

print()
print("Testing label counts:")
print(y_test.value_counts())


# ============================================================
# VERIFY NO SESSION LEAKAGE
# ============================================================

train_session_set = set(train_sessions)
test_session_set = set(test_sessions)

overlap = (
    train_session_set
    .intersection(test_session_set)
)

if overlap:

    raise RuntimeError(
        "ERROR: A session appears in both "
        "training and testing!"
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

    # Number of decision trees
    n_estimators=300,

    # Keeps results reproducible
    random_state=42,

    # Helps account for different numbers
    # of samples in each room
    class_weight="balanced",

    # Use all available CPU cores
    n_jobs=-1,
)


# ============================================================
# TRAIN MODEL
# ============================================================

model.fit(
    X_train,
    y_train
)

print("Training complete.")


# ============================================================
# TRAINING ACCURACY
# ============================================================

train_predictions = model.predict(
    X_train
)

train_accuracy = accuracy_score(
    y_train,
    train_predictions
)


# ============================================================
# TEST PREDICTIONS
# ============================================================

test_predictions = model.predict(
    X_test
)

test_accuracy = accuracy_score(
    y_test,
    test_predictions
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

print(matrix_df)


# ============================================================
# PER-CLASS ACCURACY
# ============================================================

print()
print("Per-Class Accuracy:")
print()

for i, label in enumerate(labels):

    total_actual = matrix[i].sum()

    correct = matrix[i][i]

    if total_actual > 0:

        class_accuracy = (
            correct / total_actual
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

    "feature": FEATURES,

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
print("Feature Importance:")
print()

print(
    importance_df.to_string(
        index=False
    )
)


# ============================================================
# DISPLAY TEST SESSIONS
# ============================================================

print()
print("======================================")
print("           TEST SESSIONS")
print("======================================")
print()

test_session_info = (
    df.iloc[test_indices]
    .groupby(GROUP)
    .agg(
        label=(TARGET, "first"),
        samples=(TARGET, "size"),
        fan=("bedroom_a_fan", "first"),
    )
)

print(test_session_info.to_string())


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

    "features": FEATURES,

    "labels": labels,

    "training_samples":
        len(X_train),

    "testing_samples":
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
    "models/room_model_info.pkl"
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
    "Model information saved to: "
    "models/room_model_info.pkl"
)

print()