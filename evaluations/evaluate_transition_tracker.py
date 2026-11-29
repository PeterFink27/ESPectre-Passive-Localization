import sys
from pathlib import Path

import pandas as pd
import numpy as np

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
)

sys.path.insert(
    0,
    str(Path(__file__).resolve().parent.parent),
)

from room_tracker import RoomStateTracker

# ============================================================
# CONFIGURATION
# ============================================================

STATIC_DATA_FILE = "training_data/apartment_training_data.csv"
TRANSITION_DATA_FILE = "training_data/transition_training_data.csv"

SAMPLE_INTERVAL = 0.5

# 20 samples * 0.5 seconds = 10-second window
WINDOW_SIZE = 20

RANDOM_STATE = 42

SENSOR_COLUMNS = [
    "esp32_1",
    "esp32_2",
    "esp32_3",
]

ALL_LABELS = [
    "No_Movement",
    "Hallway",
    "Bedroom_A",
    "Bathroom_A",
]


# ============================================================
# FEATURE EXTRACTION
# ============================================================

def extract_features(window):
    """
    Convert one sensor window into the same 15 temporal
    features used by the static Random Forest.

    For each ESP32:
        mean
        standard deviation
        minimum
        maximum
        range
    """

    features = []

    for sensor in SENSOR_COLUMNS:
        values = window[sensor].values.astype(float)

        mean_value = np.mean(values)
        std_value = np.std(values)
        min_value = np.min(values)
        max_value = np.max(values)
        range_value = max_value - min_value

        features.extend([
            mean_value,
            std_value,
            min_value,
            max_value,
            range_value,
        ])

    return features


def get_feature_names():
    feature_names = []

    for sensor in SENSOR_COLUMNS:
        feature_names.extend([
            f"{sensor}_mean",
            f"{sensor}_std",
            f"{sensor}_min",
            f"{sensor}_max",
            f"{sensor}_range",
        ])

    return feature_names


# ============================================================
# STATIC TRAINING DATA
# ============================================================

def create_static_windows(df):
    """
    Create training windows from the static dataset.

    Windows never cross session boundaries.

    Each static session should contain one room label.
    """

    X = []
    y = []

    skipped_sessions = []

    for session_id, session in df.groupby("session_id"):
        session = session.reset_index(drop=True)

        if len(session) < WINDOW_SIZE:
            skipped_sessions.append(session_id)
            continue

        labels = session["label"].unique()

        if len(labels) != 1:
            print(
                f"WARNING: Static session {session_id} "
                f"contains multiple labels: {labels}"
            )
            continue

        label = labels[0]

        # Sliding window with stride 1.
        for start in range(0, len(session) - WINDOW_SIZE + 1):
            end = start + WINDOW_SIZE

            window = session.iloc[start:end]

            features = extract_features(window)

            X.append(features)
            y.append(label)

    if skipped_sessions:
        print()
        print("Skipped static sessions shorter than the window:")
        for session_id in skipped_sessions:
            print(f"  {session_id}")

    return np.array(X), np.array(y)


# ============================================================
# TRANSITION DATA
# ============================================================

def create_transition_windows(df):
    """
    Replay transition sessions chronologically.

    Each prediction uses the previous WINDOW_SIZE samples.

    The ground-truth label for the window is the label of
    the LAST sample in the window.

    This is intentional because we want to ask:

        "Given the last 10 seconds of sensor data,
         where is the person NOW?"

    The output remains ordered by session and time.
    """

    rows = []

    for session_id, session in df.groupby("session_id", sort=False):
        session = session.reset_index(drop=True)

        if len(session) < WINDOW_SIZE:
            print(
                f"Skipping transition session {session_id}: "
                f"only {len(session)} samples."
            )
            continue

        for end_index in range(WINDOW_SIZE - 1, len(session)):
            start_index = end_index - WINDOW_SIZE + 1

            window = session.iloc[start_index:end_index + 1]

            features = extract_features(window)

            current_row = session.iloc[end_index]

            rows.append({
                "session_id": session_id,
                "timestamp": current_row["timestamp"],
                "elapsed_seconds": current_row["elapsed_seconds"],
                "true_label": current_row["label"],
                "features": features,
            })

    return rows


# ============================================================
# TRANSITION DELAY
# ============================================================

def calculate_transition_delays(results_df, prediction_column):
    """
    Measure how long the tracker takes to recognize each
    ground-truth room transition.

    Example:

        TRUE:
        Hallway -> Bedroom_A

        Doorway label changes at 20.0 seconds.

        Tracker first predicts Bedroom_A at 23.5 seconds.

        Delay = 3.5 seconds

    Search stops if another true transition occurs before
    the model recognizes the target room.
    """

    transition_results = []

    for session_id, session in results_df.groupby(
        "session_id",
        sort=False
    ):

        session = session.reset_index(drop=True)

        for i in range(1, len(session)):

            previous_true = session.loc[i - 1, "true_label"]
            current_true = session.loc[i, "true_label"]

            # No actual transition.
            if previous_true == current_true:
                continue

            transition_time = float(
                session.loc[i, "elapsed_seconds"]
            )

            detected_time = None

            # Search forward for the first correct prediction.
            for j in range(i, len(session)):

                # If another real transition happens before
                # detection, stop searching.
                if (
                    j > i
                    and session.loc[j, "true_label"]
                    != current_true
                ):
                    break

                if session.loc[j, prediction_column] == current_true:
                    detected_time = float(
                        session.loc[j, "elapsed_seconds"]
                    )
                    break

            if detected_time is None:
                delay = np.nan
                detected = False

            else:
                delay = detected_time - transition_time
                detected = True

            transition_results.append({
                "session_id": session_id,
                "from_state": previous_true,
                "to_state": current_true,
                "transition_time": transition_time,
                "detected": detected,
                "detected_time": detected_time,
                "delay_seconds": delay,
            })

    return pd.DataFrame(transition_results)


# ============================================================
# REPORTING
# ============================================================

def print_confusion(title, y_true, y_pred):
    print()
    print("=" * 70)
    print(title)
    print("=" * 70)

    matrix = confusion_matrix(
        y_true,
        y_pred,
        labels=ALL_LABELS,
    )

    matrix_df = pd.DataFrame(
        matrix,
        index=[f"Actual_{label}" for label in ALL_LABELS],
        columns=[f"Pred_{label}" for label in ALL_LABELS],
    )

    print(matrix_df)


def print_transition_delay_report(delay_df, title):
    print()
    print("=" * 70)
    print(title)
    print("=" * 70)

    if len(delay_df) == 0:
        print("No transitions found.")
        return

    total = len(delay_df)
    detected = delay_df["detected"].sum()

    print(f"Transitions: {total}")
    print(f"Detected:    {detected}")
    print(
        f"Detection rate: "
        f"{100 * detected / total:.2f}%"
    )

    successful = delay_df[
        delay_df["detected"]
    ]

    if len(successful) > 0:
        print(
            f"Average delay: "
            f"{successful['delay_seconds'].mean():.2f} sec"
        )

        print(
            f"Median delay:  "
            f"{successful['delay_seconds'].median():.2f} sec"
        )

        print(
            f"Maximum delay: "
            f"{successful['delay_seconds'].max():.2f} sec"
        )

    print()
    print("Individual transitions:")

    for _, row in delay_df.iterrows():

        transition_name = (
            f"{row['from_state']} -> {row['to_state']}"
        )

        if row["detected"]:
            print(
                f"{transition_name:<35} "
                f"{row['delay_seconds']:.2f} sec"
            )
        else:
            print(
                f"{transition_name:<35} "
                f"NOT DETECTED"
            )


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 70)
    print("ESPectre Transition Tracker Evaluation")
    print("=" * 70)

    # --------------------------------------------------------
    # Load static training data
    # --------------------------------------------------------

    print()
    print(f"Loading static data: {STATIC_DATA_FILE}")

    static_df = pd.read_csv(STATIC_DATA_FILE)

    print(f"Raw static samples: {len(static_df)}")
    print(
        f"Static sessions: "
        f"{static_df['session_id'].nunique()}"
    )

    # --------------------------------------------------------
    # Create static training windows
    # --------------------------------------------------------

    print()
    print(
        f"Creating {WINDOW_SIZE}-sample "
        f"({WINDOW_SIZE * SAMPLE_INTERVAL:.1f}-second) "
        f"training windows..."
    )

    X_train, y_train = create_static_windows(static_df)

    print(f"Training windows: {len(X_train)}")

    print()
    print("Training-window labels:")

    unique, counts = np.unique(
        y_train,
        return_counts=True
    )

    for label, count in zip(unique, counts):
        print(f"  {label:<15} {count}")

    # --------------------------------------------------------
    # Train Random Forest
    # --------------------------------------------------------

    print()
    print("Training Random Forest...")

    model = RandomForestClassifier(
        n_estimators=300,
        random_state=RANDOM_STATE,
        class_weight="balanced",
        n_jobs=-1,
    )

    model.fit(X_train, y_train)

    print("Random Forest trained.")

    # --------------------------------------------------------
    # Load transition data
    # --------------------------------------------------------

    print()
    print(f"Loading transition data: {TRANSITION_DATA_FILE}")

    transition_df = pd.read_csv(TRANSITION_DATA_FILE)

    print(f"Transition samples: {len(transition_df)}")
    print(
        f"Transition sessions: "
        f"{transition_df['session_id'].nunique()}"
    )

    # --------------------------------------------------------
    # Build chronological transition windows
    # --------------------------------------------------------

    transition_rows = create_transition_windows(
        transition_df
    )

    if len(transition_rows) == 0:
        print("ERROR: No usable transition windows.")
        return

    X_transition = np.array(
        [row["features"] for row in transition_rows]
    )

    # --------------------------------------------------------
    # Raw RF predictions and probabilities
    # --------------------------------------------------------

    raw_predictions = model.predict(X_transition)
    probability_arrays = model.predict_proba(X_transition)

    results = []

    for row, prediction, probability_array in zip(
        transition_rows,
        raw_predictions,
        probability_arrays,
    ):

        probabilities = {
            class_name: float(probability)
            for class_name, probability in zip(
                model.classes_,
                probability_array,
            )
        }

        results.append({
            "session_id": row["session_id"],
            "timestamp": row["timestamp"],
            "elapsed_seconds": row["elapsed_seconds"],
            "true_label": row["true_label"],
            "raw_prediction": prediction,
            "probabilities": probabilities,
        })

    results_df = pd.DataFrame(results)

    # --------------------------------------------------------
    # Apply RoomStateTracker separately to each session
    # --------------------------------------------------------

    state_predictions = []

    for session_id, session in results_df.groupby(
        "session_id",
        sort=False
    ):

        tracker = RoomStateTracker()

        for probabilities in session["probabilities"]:

            state_predictions.append(
                tracker.update(probabilities)
            )

    results_df["state_prediction"] = state_predictions
    results_df = results_df.drop(
        columns=["probabilities"]
    )

    # --------------------------------------------------------
    # Accuracy
    # --------------------------------------------------------

    raw_accuracy = accuracy_score(
        results_df["true_label"],
        results_df["raw_prediction"],
    )

    state_accuracy = accuracy_score(
        results_df["true_label"],
        results_df["state_prediction"],
    )

    print()
    print("=" * 70)
    print("OVERALL RESULTS")
    print("=" * 70)

    print(
        f"Raw Random Forest accuracy: "
        f"{raw_accuracy * 100:.2f}%"
    )

    print(
        f"State-logic accuracy:       "
        f"{state_accuracy * 100:.2f}%"
    )

    difference = (
        state_accuracy - raw_accuracy
    ) * 100

    print(
        f"State logic change:         "
        f"{difference:+.2f} percentage points"
    )

    # --------------------------------------------------------
    # Classification reports
    # --------------------------------------------------------

    print()
    print("=" * 70)
    print("RAW RANDOM FOREST")
    print("=" * 70)

    print(
        classification_report(
            results_df["true_label"],
            results_df["raw_prediction"],
            labels=ALL_LABELS,
            zero_division=0,
        )
    )

    print()
    print("=" * 70)
    print("STATE LOGIC")
    print("=" * 70)

    print(
        classification_report(
            results_df["true_label"],
            results_df["state_prediction"],
            labels=ALL_LABELS,
            zero_division=0,
        )
    )

    # --------------------------------------------------------
    # Confusion matrices
    # --------------------------------------------------------

    print_confusion(
        "RAW RF CONFUSION MATRIX",
        results_df["true_label"],
        results_df["raw_prediction"],
    )

    print_confusion(
        "STATE LOGIC CONFUSION MATRIX",
        results_df["true_label"],
        results_df["state_prediction"],
    )

    # --------------------------------------------------------
    # Per-session accuracy
    # --------------------------------------------------------

    print()
    print("=" * 70)
    print("PER-SESSION ACCURACY")
    print("=" * 70)

    for session_id, session in results_df.groupby(
        "session_id",
        sort=False
    ):

        raw_session_accuracy = accuracy_score(
            session["true_label"],
            session["raw_prediction"],
        )

        state_session_accuracy = accuracy_score(
            session["true_label"],
            session["state_prediction"],
        )

        print()
        print(f"Session: {session_id}")

        print(
            f"  Raw RF:      "
            f"{raw_session_accuracy * 100:.2f}%"
        )

        print(
            f"  State logic: "
            f"{state_session_accuracy * 100:.2f}%"
        )

    # --------------------------------------------------------
    # Transition delays
    # --------------------------------------------------------

    raw_delays = calculate_transition_delays(
        results_df,
        "raw_prediction",
    )

    state_delays = calculate_transition_delays(
        results_df,
        "state_prediction",
    )

    print_transition_delay_report(
        raw_delays,
        "RAW RF TRANSITION DELAYS",
    )

    print_transition_delay_report(
        state_delays,
        "STATE LOGIC TRANSITION DELAYS",
    )

    # --------------------------------------------------------
    # Save predictions
    # --------------------------------------------------------

    output_file = "evaluations/transition_evaluation_results.csv"

    results_df.to_csv(
        output_file,
        index=False,
    )

    print()
    print("=" * 70)
    print("DONE")
    print("=" * 70)

    print(
        f"Detailed predictions saved to: "
        f"{output_file}"
    )


if __name__ == "__main__":
    main()