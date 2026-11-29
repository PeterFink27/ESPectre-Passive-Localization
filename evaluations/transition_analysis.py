import os

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score


# ============================================================
# CONFIGURATION
# ============================================================

STATIC_DATA_FILE = "training_data/apartment_training_data.csv"
TRANSITION_DATA_FILE = "training_data/transition_training_data.csv"

SAMPLE_INTERVAL = 0.5

# Window sizes to compare.
WINDOW_SECONDS = [
    2.5,
    5.0,
    7.5,
    10.0,
]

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

PLOT_FOLDER = "transition_plots"


# ============================================================
# FEATURE EXTRACTION
# ============================================================

def extract_features(window):
    """
    Extract the same five temporal features per ESP32:

        mean
        standard deviation
        minimum
        maximum
        range

    3 sensors * 5 features = 15 features.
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


# ============================================================
# STATIC TRAINING WINDOWS
# ============================================================

def create_static_windows(df, window_size):
    """
    Create sliding training windows from static sessions.

    Windows never cross session boundaries.
    """

    X = []
    y = []

    skipped = 0

    for session_id, session in df.groupby("session_id"):

        session = session.reset_index(drop=True)

        if len(session) < window_size:
            skipped += 1
            continue

        labels = session["label"].unique()

        if len(labels) != 1:
            print(
                f"WARNING: Static session {session_id} "
                f"has multiple labels. Skipping."
            )
            continue

        label = labels[0]

        for start in range(
            0,
            len(session) - window_size + 1
        ):

            end = start + window_size

            window = session.iloc[start:end]

            features = extract_features(window)

            X.append(features)
            y.append(label)

    return np.array(X), np.array(y), skipped


# ============================================================
# TRANSITION WINDOWS
# ============================================================

def create_transition_windows(df, window_size):
    """
    Create chronological transition windows.

    Ground truth = label at the END of the window.

    This simulates a real tracker asking:

        "Where is the person right now based on
         the most recent sensor history?"
    """

    rows = []

    for session_id, session in df.groupby(
        "session_id",
        sort=False
    ):

        session = session.reset_index(drop=True)

        if len(session) < window_size:
            continue

        for end_index in range(
            window_size - 1,
            len(session)
        ):

            start_index = (
                end_index - window_size + 1
            )

            window = session.iloc[
                start_index:end_index + 1
            ]

            current = session.iloc[end_index]

            rows.append({
                "session_id": session_id,
                "timestamp": current["timestamp"],
                "elapsed_seconds": float(
                    current["elapsed_seconds"]
                ),
                "true_label": current["label"],
                "features": extract_features(window),
            })

    return rows


# ============================================================
# TRANSITION DETECTION DELAY
# ============================================================

def calculate_transition_delays(results_df):
    """
    Measure how long after a true room change the RF first
    predicts the new room.

    If another real transition occurs before the RF recognizes
    the target room, that transition counts as missed.
    """

    transitions = []

    for session_id, session in results_df.groupby(
        "session_id",
        sort=False
    ):

        session = session.reset_index(drop=True)

        for i in range(1, len(session)):

            previous_label = session.loc[
                i - 1,
                "true_label"
            ]

            current_label = session.loc[
                i,
                "true_label"
            ]

            if previous_label == current_label:
                continue

            transition_time = float(
                session.loc[
                    i,
                    "elapsed_seconds"
                ]
            )

            detection_time = None

            for j in range(i, len(session)):

                # Stop if another true transition occurs.
                if (
                    j > i
                    and session.loc[
                        j,
                        "true_label"
                    ] != current_label
                ):
                    break

                if (
                    session.loc[
                        j,
                        "prediction"
                    ] == current_label
                ):

                    detection_time = float(
                        session.loc[
                            j,
                            "elapsed_seconds"
                        ]
                    )

                    break

            if detection_time is None:

                transitions.append({
                    "session_id": session_id,
                    "from_state": previous_label,
                    "to_state": current_label,
                    "detected": False,
                    "delay_seconds": np.nan,
                })

            else:

                transitions.append({
                    "session_id": session_id,
                    "from_state": previous_label,
                    "to_state": current_label,
                    "detected": True,
                    "delay_seconds":
                        detection_time
                        - transition_time,
                })

    return pd.DataFrame(transitions)


# ============================================================
# RUN ONE WINDOW SIZE
# ============================================================

def evaluate_window_size(
    static_df,
    transition_df,
    window_seconds
):
    """
    Train and evaluate one window length.
    """

    window_size = int(
        round(
            window_seconds
            / SAMPLE_INTERVAL
        )
    )

    print()
    print("=" * 70)
    print(
        f"WINDOW: {window_seconds:.1f} seconds "
        f"({window_size} samples)"
    )
    print("=" * 70)

    # --------------------------------------------------------
    # Static training windows
    # --------------------------------------------------------

    X_train, y_train, skipped = (
        create_static_windows(
            static_df,
            window_size
        )
    )

    print(
        f"Static training windows: "
        f"{len(X_train)}"
    )

    if skipped > 0:
        print(
            f"Short static sessions skipped: "
            f"{skipped}"
        )

    # --------------------------------------------------------
    # Train RF
    # --------------------------------------------------------

    model = RandomForestClassifier(
        n_estimators=300,
        random_state=RANDOM_STATE,
        class_weight="balanced",
        n_jobs=-1,
    )

    model.fit(
        X_train,
        y_train
    )

    # --------------------------------------------------------
    # Transition windows
    # --------------------------------------------------------

    transition_rows = (
        create_transition_windows(
            transition_df,
            window_size
        )
    )

    X_transition = np.array([
        row["features"]
        for row in transition_rows
    ])

    predictions = model.predict(
        X_transition
    )

    results = []

    for row, prediction in zip(
        transition_rows,
        predictions
    ):

        results.append({
            "session_id":
                row["session_id"],

            "timestamp":
                row["timestamp"],

            "elapsed_seconds":
                row["elapsed_seconds"],

            "true_label":
                row["true_label"],

            "prediction":
                prediction,
        })

    results_df = pd.DataFrame(results)

    # --------------------------------------------------------
    # Accuracy
    # --------------------------------------------------------

    accuracy = accuracy_score(
        results_df["true_label"],
        results_df["prediction"],
    )

    # --------------------------------------------------------
    # Transition delays
    # --------------------------------------------------------

    delays = calculate_transition_delays(
        results_df
    )

    total_transitions = len(delays)

    detected_transitions = int(
        delays["detected"].sum()
    )

    if total_transitions > 0:

        detection_rate = (
            detected_transitions
            / total_transitions
        )

    else:
        detection_rate = 0.0

    successful = delays[
        delays["detected"]
    ]

    if len(successful) > 0:

        average_delay = successful[
            "delay_seconds"
        ].mean()

        median_delay = successful[
            "delay_seconds"
        ].median()

    else:

        average_delay = np.nan
        median_delay = np.nan

    print(
        f"Transition accuracy: "
        f"{accuracy * 100:.2f}%"
    )

    print(
        f"Transitions detected: "
        f"{detected_transitions}/"
        f"{total_transitions}"
    )

    print(
        f"Detection rate: "
        f"{detection_rate * 100:.2f}%"
    )

    if not np.isnan(average_delay):

        print(
            f"Average detection delay: "
            f"{average_delay:.2f} sec"
        )

        print(
            f"Median detection delay: "
            f"{median_delay:.2f} sec"
        )

    else:

        print(
            "Average detection delay: N/A"
        )

    return {
        "window_seconds":
            window_seconds,

        "window_samples":
            window_size,

        "accuracy":
            accuracy,

        "total_transitions":
            total_transitions,

        "detected_transitions":
            detected_transitions,

        "detection_rate":
            detection_rate,

        "average_delay":
            average_delay,

        "median_delay":
            median_delay,

        "results_df":
            results_df,

        "delays_df":
            delays,

        "model":
            model,
    }


# ============================================================
# TIMELINE PLOTS
# ============================================================

def label_to_number(label):
    """
    Convert room labels to numeric values so they can be
    displayed on a timeline plot.
    """

    mapping = {
        "No_Movement": 0,
        "Hallway": 1,
        "Bedroom_A": 2,
        "Bathroom_A": 3,
    }

    return mapping[label]


def create_session_plots(
    transition_df,
    evaluation_results
):
    """
    Create one plot per transition session for each tested
    window size.

    Plot contains:
        ESP32-1
        ESP32-2
        ESP32-3
        true room
        RF prediction
    """

    os.makedirs(
        PLOT_FOLDER,
        exist_ok=True
    )

    for evaluation in evaluation_results:

        window_seconds = evaluation[
            "window_seconds"
        ]

        results_df = evaluation[
            "results_df"
        ]

        for session_id, raw_session in (
            transition_df.groupby(
                "session_id",
                sort=False
            )
        ):

            raw_session = (
                raw_session
                .reset_index(drop=True)
            )

            prediction_session = (
                results_df[
                    results_df[
                        "session_id"
                    ] == session_id
                ]
                .reset_index(drop=True)
            )

            if len(prediction_session) == 0:
                continue

            # ----------------------------------------------
            # Sensor plot
            # ----------------------------------------------

            fig, ax = plt.subplots(
                figsize=(14, 7)
            )

            ax.plot(
                raw_session[
                    "elapsed_seconds"
                ],
                raw_session[
                    "esp32_1"
                ],
                label="ESP32-1",
            )

            ax.plot(
                raw_session[
                    "elapsed_seconds"
                ],
                raw_session[
                    "esp32_2"
                ],
                label="ESP32-2",
            )

            ax.plot(
                raw_session[
                    "elapsed_seconds"
                ],
                raw_session[
                    "esp32_3"
                ],
                label="ESP32-3",
            )

            # ----------------------------------------------
            # True transition markers
            # ----------------------------------------------

            previous_label = (
                raw_session.loc[
                    0,
                    "label"
                ]
            )

            for i in range(
                1,
                len(raw_session)
            ):

                current_label = (
                    raw_session.loc[
                        i,
                        "label"
                    ]
                )

                if (
                    current_label
                    != previous_label
                ):

                    transition_time = (
                        raw_session.loc[
                            i,
                            "elapsed_seconds"
                        ]
                    )

                    ax.axvline(
                        transition_time,
                        linestyle="--",
                        alpha=0.5,
                    )

                    ax.text(
                        transition_time,
                        1.02,
                        current_label,
                        rotation=90,
                        verticalalignment="bottom",
                    )

                    previous_label = (
                        current_label
                    )

            ax.set_xlabel(
                "Elapsed Time (seconds)"
            )

            ax.set_ylabel(
                "Movement Score"
            )

            ax.set_title(
                f"Sensor Timeline\n"
                f"Session: {session_id}\n"
                f"Window: "
                f"{window_seconds:.1f} sec"
            )

            ax.legend()

            ax.grid(
                True,
                alpha=0.25
            )

            fig.tight_layout()

            sensor_filename = (
                f"{PLOT_FOLDER}/"
                f"{session_id}_"
                f"{window_seconds:.1f}s_"
                f"sensors.png"
            )

            fig.savefig(
                sensor_filename,
                dpi=150,
            )

            plt.close(fig)

            # ----------------------------------------------
            # Room prediction timeline
            # ----------------------------------------------

            fig, ax = plt.subplots(
                figsize=(14, 5)
            )

            true_values = [
                label_to_number(label)
                for label
                in prediction_session[
                    "true_label"
                ]
            ]

            predicted_values = [
                label_to_number(label)
                for label
                in prediction_session[
                    "prediction"
                ]
            ]

            times = prediction_session[
                "elapsed_seconds"
            ]

            ax.step(
                times,
                true_values,
                where="post",
                label="True Room",
                linewidth=2,
            )

            ax.step(
                times,
                predicted_values,
                where="post",
                label="RF Prediction",
                linewidth=2,
                alpha=0.8,
            )

            ax.set_yticks(
                [0, 1, 2, 3]
            )

            ax.set_yticklabels([
                "No Movement",
                "Hallway",
                "Bedroom A",
                "Bathroom A",
            ])

            ax.set_xlabel(
                "Elapsed Time (seconds)"
            )

            ax.set_ylabel(
                "Room"
            )

            ax.set_title(
                f"True Room vs RF Prediction\n"
                f"Session: {session_id}\n"
                f"Window: "
                f"{window_seconds:.1f} sec"
            )

            ax.legend()

            ax.grid(
                True,
                alpha=0.25
            )

            fig.tight_layout()

            prediction_filename = (
                f"{PLOT_FOLDER}/"
                f"{session_id}_"
                f"{window_seconds:.1f}s_"
                f"predictions.png"
            )

            fig.savefig(
                prediction_filename,
                dpi=150,
            )

            plt.close(fig)


# ============================================================
# SUMMARY
# ============================================================

def print_summary(evaluation_results):

    print()
    print()
    print("=" * 80)
    print("WINDOW SIZE COMPARISON")
    print("=" * 80)

    summary_rows = []

    for result in evaluation_results:

        summary_rows.append({
            "Window (sec)":
                result[
                    "window_seconds"
                ],

            "Accuracy":
                result[
                    "accuracy"
                ] * 100,

            "Detection Rate":
                result[
                    "detection_rate"
                ] * 100,

            "Avg Delay":
                result[
                    "average_delay"
                ],

            "Median Delay":
                result[
                    "median_delay"
                ],
        })

    summary_df = pd.DataFrame(
        summary_rows
    )

    print()
    print(
        summary_df.to_string(
            index=False,
            formatters={
                "Accuracy":
                    lambda x:
                    f"{x:.2f}%",

                "Detection Rate":
                    lambda x:
                    f"{x:.2f}%",

                "Avg Delay":
                    lambda x:
                    (
                        "N/A"
                        if pd.isna(x)
                        else f"{x:.2f}s"
                    ),

                "Median Delay":
                    lambda x:
                    (
                        "N/A"
                        if pd.isna(x)
                        else f"{x:.2f}s"
                    ),
            }
        )
    )

    # Save summary.
    summary_df.to_csv(
        "evaluations/transition_window_comparison.csv",
        index=False,
    )

    print()
    print(
        "Saved comparison to: "
        "evaluations/transition_window_comparison.csv"
    )


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 80)
    print("ESPectre Transition Window Analysis")
    print("=" * 80)

    # --------------------------------------------------------
    # Load data
    # --------------------------------------------------------

    print()
    print(
        f"Loading static data: "
        f"{STATIC_DATA_FILE}"
    )

    static_df = pd.read_csv(
        STATIC_DATA_FILE
    )

    print(
        f"Static samples: "
        f"{len(static_df)}"
    )

    print(
        f"Static sessions: "
        f"{static_df['session_id'].nunique()}"
    )

    print()
    print(
        f"Loading transition data: "
        f"{TRANSITION_DATA_FILE}"
    )

    transition_df = pd.read_csv(
        TRANSITION_DATA_FILE
    )

    print(
        f"Transition samples: "
        f"{len(transition_df)}"
    )

    print(
        f"Transition sessions: "
        f"{transition_df['session_id'].nunique()}"
    )

    # --------------------------------------------------------
    # Evaluate each window
    # --------------------------------------------------------

    evaluation_results = []

    for window_seconds in WINDOW_SECONDS:

        result = evaluate_window_size(
            static_df,
            transition_df,
            window_seconds,
        )

        evaluation_results.append(
            result
        )

    # --------------------------------------------------------
    # Summary table
    # --------------------------------------------------------

    print_summary(
        evaluation_results
    )

    # --------------------------------------------------------
    # Generate plots
    # --------------------------------------------------------

    print()
    print("=" * 80)
    print("GENERATING TIMELINE PLOTS")
    print("=" * 80)

    create_session_plots(
        transition_df,
        evaluation_results,
    )

    print()
    print(
        f"Plots saved in: "
        f"{PLOT_FOLDER}/"
    )

    print()
    print("=" * 80)
    print("DONE")
    print("=" * 80)


if __name__ == "__main__":
    main()