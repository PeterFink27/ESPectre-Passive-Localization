import argparse
import asyncio
import csv
import importlib.util
import os
import sys
import time
import uuid
from collections import deque
from datetime import datetime
from pathlib import Path

from evaluations.bathroom_entry_boost import (
    BOOST_COMPARISON_COLUMNS,
    boosted_bathroom_scores,
    print_boost_summary,
    validate_boost_factor,
)
from models.adapters import WINDOW_FEATURE_NAMES, build_default_registry

import aioesphomeapi
import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


# ============================================================
# CONFIGURATION
# ============================================================

STATIC_DATA_FILE = "training_data/apartment_training_data.csv"
OUTPUT_FILE = "evaluations/live_tracker_evaluation.csv"
COMPARISON_OUTPUT_FILE = "evaluations/live_model_comparison.csv"
CROSSING_LOG_FILE = "evaluations/bathroom_crossing_live_log.csv"
BOOST_COMPARISON_FILE = "evaluations/bathroom_entry_boost_comparison.csv"
CROSSING_DETECTOR_MODULE = (
    Path(__file__).resolve().parent
    / "evaluations"
    / "bathroom_crossing_detector.py"
)

DEVICES = {
    "ESP32_1": "espectre-s3.local",
    "ESP32_2": "espectre-s3-2.local",
    "ESP32_3": "espectre-s3-3.local",
}

SENSOR_COLUMNS = [
    "esp32_1",
    "esp32_2",
    "esp32_3",
]

SAMPLE_INTERVAL = 0.5

# Transition testing showed 2.5 seconds worked best.
WINDOW_SECONDS = 2.5
WINDOW_SIZE = int(WINDOW_SECONDS / SAMPLE_INTERVAL)

# Crossing detector needs 3 seconds of causal history, longer than the RF window.
CROSSING_HISTORY_SECONDS = 6.0
CROSSING_HISTORY_SIZE = int(CROSSING_HISTORY_SECONDS / SAMPLE_INTERVAL) + 2

RANDOM_STATE = 42


# ============================================================
# STATE LOGIC SETTINGS
# ============================================================

ROOM_SWITCH_THRESHOLD = 0.45
ROOM_SWITCH_CONFIRMATIONS = 2

NO_MOVEMENT_THRESHOLD = 0.65
NO_MOVEMENT_CONFIRMATIONS = 4

SENSOR_STALE_SECONDS = 3.0
DASHBOARD_HOST = "127.0.0.1"
DASHBOARD_PORT = 8765

LABEL_COMMANDS = {
    "n": "No_Movement",
    "h": "Hallway",
    "b": "Bedroom_A",
    "r": "Bathroom_A",
}


# ============================================================
# ROOM LABELS / TOPOLOGY
# ============================================================

ALL_LABELS = [
    "No_Movement",
    "Hallway",
    "Bedroom_A",
    "Bathroom_A",
]

PHYSICAL_ROOMS = {
    "Hallway",
    "Bedroom_A",
    "Bathroom_A",
}

# Physical topology:
#
# No_Movement <-> Hallway <-> Bedroom_A <-> Bathroom_A
#
# Only neighboring states may follow one another.
# Staying in the current state is always allowed.

ADJACENT_ROOMS = {
    "No_Movement": {
        "Hallway",
    },

    "Hallway": {
        "No_Movement",
        "Bedroom_A",
    },

    "Bedroom_A": {
        "Hallway",
        "Bathroom_A",
    },

    "Bathroom_A": {
        "Bedroom_A",
    },
}


# ============================================================
# LIVE SENSOR VALUES
# ============================================================

latest_scores = {
    "ESP32_1": 0.0,
    "ESP32_2": 0.0,
    "ESP32_3": 0.0,
}

received_first_value = {
    "ESP32_1": False,
    "ESP32_2": False,
    "ESP32_3": False,
}

last_sensor_seen = {
    "ESP32_1": None,
    "ESP32_2": None,
    "ESP32_3": None,
}


# ============================================================
# EVALUATION STATE
# ============================================================

current_true_label = "No_Movement"
recording = True
compare_models_enabled = False
dashboard_hub = None
active_model_id = "random_forest"

evaluation_rows = []
comparison_rows = []
boost_comparison_rows = []


# ============================================================
# FEATURE EXTRACTION
# ============================================================

def extract_features(window):
    """
    Extract 15 temporal features.

    For each ESP32:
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
# CREATE STATIC TRAINING WINDOWS
# ============================================================

def create_training_windows(df):

    X = []
    y = []

    skipped_sessions = []

    for session_id, session in df.groupby("session_id"):

        session = session.reset_index(drop=True)

        if len(session) < WINDOW_SIZE:

            skipped_sessions.append(
                session_id
            )

            continue

        labels = session["label"].unique()

        if len(labels) != 1:

            print(
                f"WARNING: Session {session_id} "
                f"contains multiple labels: {labels}"
            )

            continue

        label = labels[0]

        for start in range(
            0,
            len(session) - WINDOW_SIZE + 1
        ):

            end = start + WINDOW_SIZE

            window = session.iloc[start:end]

            features = extract_features(
                window
            )

            X.append(
                features
            )

            y.append(
                label
            )

    if skipped_sessions:

        print()
        print(
            "Skipped training sessions shorter "
            "than the window:"
        )

        for session_id in skipped_sessions:

            print(
                f"  {session_id}"
            )

    return (
        np.array(X),
        np.array(y)
    )


# ============================================================
# TRAIN RANDOM FOREST
# ============================================================

def train_model():

    print("=" * 70)
    print("TRAINING RANDOM FOREST")
    print("=" * 70)

    print()
    print(
        f"Loading: {STATIC_DATA_FILE}"
    )

    df = pd.read_csv(
        STATIC_DATA_FILE
    )

    print(
        f"Raw samples: {len(df)}"
    )

    print(
        f"Sessions: "
        f"{df['session_id'].nunique()}"
    )

    print()
    print(
        f"Creating {WINDOW_SECONDS}-second "
        f"({WINDOW_SIZE}-sample) windows..."
    )

    X, y = create_training_windows(
        df
    )

    print(
        f"Training windows: {len(X)}"
    )

    print()
    print("Training labels:")

    unique, counts = np.unique(
        y,
        return_counts=True
    )

    for label, count in zip(
        unique,
        counts
    ):

        print(
            f"  {label:<15} {count}"
        )

    print()
    print(
        "Training Random Forest..."
    )

    model = make_random_forest()

    model.fit(
        X,
        y
    )

    print(
        "Random Forest trained."
    )

    print()
    print(
        "Model classes:"
    )

    for class_name in model.classes_:

        print(
            f"  {class_name}"
        )

    return model


def train_logistic_model():

    print("=" * 70)
    print("TRAINING LOGISTIC REGRESSION")
    print("=" * 70)

    X, y = load_training_windows()

    print()
    print(
        "Training logistic regression "
        "(StandardScaler fit on training "
        "windows only)..."
    )

    model = make_logistic_regression()

    model.fit(
        X,
        y
    )

    print(
        "Logistic regression trained."
    )

    print()
    print(
        "Model classes:"
    )

    for class_name in model.classes_:

        print(
            f"  {class_name}"
        )

    return model


def get_model_registry():

    return build_default_registry(
        extract_features=extract_features,
        train_random_forest=train_model,
        train_logistic_regression=train_logistic_model,
        history_samples=WINDOW_SIZE,
        feature_names=WINDOW_FEATURE_NAMES,
    )


def load_training_windows():

    print()
    print(
        f"Loading: {STATIC_DATA_FILE}"
    )

    df = pd.read_csv(
        STATIC_DATA_FILE
    )

    print(
        f"Raw samples: {len(df)}"
    )

    print(
        f"Sessions: "
        f"{df['session_id'].nunique()}"
    )

    print()
    print(
        f"Creating {WINDOW_SECONDS}-second "
        f"({WINDOW_SIZE}-sample) windows..."
    )

    X, y = create_training_windows(
        df
    )

    print(
        f"Training windows: {len(X)}"
    )

    print()
    print("Training labels:")

    unique, counts = np.unique(
        y,
        return_counts=True
    )

    for label, count in zip(
        unique,
        counts
    ):

        print(
            f"  {label:<15} {count}"
        )

    return X, y


def make_random_forest():

    return RandomForestClassifier(
        n_estimators=300,
        random_state=RANDOM_STATE,
        class_weight="balanced",
        n_jobs=-1,
    )


def make_logistic_regression():

    return make_pipeline(
        StandardScaler(),
        LogisticRegression(
            max_iter=500,
            class_weight="balanced",
        ),
    )


def train_comparison_models():

    print("=" * 70)
    print("TRAINING COMPARISON MODELS")
    print("=" * 70)

    X, y = load_training_windows()

    print()
    print(
        "Training Random Forest..."
    )

    rf_model = make_random_forest()

    rf_model.fit(
        X,
        y
    )

    print(
        "Random Forest trained."
    )

    print()
    print(
        "Training logistic regression "
        "(StandardScaler fit on training "
        "windows only)..."
    )

    lr_model = make_logistic_regression()

    lr_model.fit(
        X,
        y
    )

    print(
        "Logistic regression trained."
    )

    print()
    print("Random Forest classes:")

    for class_name in rf_model.classes_:

        print(
            f"  {class_name}"
        )

    print()
    print("Logistic regression classes:")

    for class_name in lr_model.classes_:

        print(
            f"  {class_name}"
        )

    return (
        rf_model,
        lr_model
    )


def probabilities_from_model(
    model,
    features
):

    X = np.array([
        features
    ])

    probability_array = (
        model.predict_proba(X)[0]
    )

    probabilities = {}

    for class_name, probability in zip(
        model.classes_,
        probability_array
    ):

        probabilities[
            class_name
        ] = float(
            probability
        )

    raw_prediction = max(
        probabilities,
        key=probabilities.get
    )

    return (
        raw_prediction,
        probabilities
    )


# ============================================================
# ESP32 CONNECTION
# ============================================================

async def monitor_device(
    device_name,
    hostname
):

    api = aioesphomeapi.APIClient(
        hostname,
        6053
    )

    print(
        f"Connecting to {device_name} "
        f"({hostname})..."
    )

    try:

        await api.connect(
            login=True
        )

        print(
            f"{device_name}: Connected!"
        )

        entities, services = (
            await api.list_entities_services()
        )

        movement_key = None

        for entity in entities:

            if (
                entity.name.lower()
                == "movement score"
            ):

                movement_key = (
                    entity.key
                )

                break

        if movement_key is None:

            print(
                f"{device_name}: ERROR - "
                f"Movement Score not found"
            )

            return

        print(
            f"{device_name}: "
            f"Movement Score found "
            f"(key={movement_key})"
        )

        def state_callback(state):

            if state.key == movement_key:

                latest_scores[
                    device_name
                ] = float(
                    state.state
                )

                received_first_value[
                    device_name
                ] = True

                last_sensor_seen[
                    device_name
                ] = time.time()

        api.subscribe_states(
            state_callback
        )

        while True:

            await asyncio.sleep(1)

    except asyncio.CancelledError:

        pass

    except Exception as e:

        print(
            f"{device_name}: ERROR - {e}"
        )

    finally:

        try:

            await api.disconnect()

        except Exception:

            pass


async def wait_for_sensors():

    print()
    print(
        "Waiting for Movement Score "
        "from all sensors..."
    )

    while not all(
        received_first_value.values()
    ):

        missing = [
            device
            for device, received
            in received_first_value.items()
            if not received
        ]

        print(
            "Waiting for: "
            + ", ".join(missing)
        )

        await publish_dashboard(
            mode="live",
            waiting=True,
            history_ready=False,
            sensors=sensor_dashboard_status(),
            message="Waiting for sensors",
        )

        await asyncio.sleep(1)

    print()
    print(
        "All sensors are reporting."
    )

    print()


# ============================================================
# ROOM STATE TRACKER
# ============================================================

class RoomStateTracker:

    def __init__(
        self,
        initial_state=None,
        bathroom_exit_confirmations=ROOM_SWITCH_CONFIRMATIONS
    ):

        # Live tests pass initial_state="No_Movement" so the
        # first window uses the normal transition rules.
        # Offline replay leaves this None so the first window
        # still initializes from the model's top prediction.

        self.current_state = initial_state

        self.candidate_state = None
        self.candidate_count = 0

        self.bathroom_exit_confirmations = (
            bathroom_exit_confirmations
        )

    def reset_candidate(self):

        self.candidate_state = None
        self.candidate_count = 0

    def add_candidate(
        self,
        state
    ):

        if (
            self.candidate_state
            == state
        ):

            self.candidate_count += 1

        else:

            self.candidate_state = state
            self.candidate_count = 1

    def required_confirmations(
        self,
        proposed_state
    ):

        if proposed_state == "No_Movement":

            return NO_MOVEMENT_CONFIRMATIONS

        if (
            self.current_state == "Bathroom_A"
            and proposed_state == "Bedroom_A"
        ):

            return self.bathroom_exit_confirmations

        return ROOM_SWITCH_CONFIRMATIONS

    def initialize(
        self,
        probabilities
    ):

        best_state = max(
            probabilities,
            key=probabilities.get
        )

        self.current_state = (
            best_state
        )

        self.reset_candidate()

        return self.current_state

    def update(
        self,
        probabilities
    ):

        # ----------------------------------------------------
        # INITIAL STATE
        # ----------------------------------------------------

        if self.current_state is None:

            return self.initialize(
                probabilities
            )

        # ----------------------------------------------------
        # HIGHEST PROBABILITY RF CLASS
        # ----------------------------------------------------

        raw_prediction = max(
            probabilities,
            key=probabilities.get
        )

        raw_probability = (
            probabilities[
                raw_prediction
            ]
        )

        # ----------------------------------------------------
        # MODEL AGREES WITH CURRENT STATE
        # ----------------------------------------------------

        if (
            raw_prediction
            == self.current_state
        ):

            self.reset_candidate()

            return self.current_state

        # ----------------------------------------------------
        # REJECT ILLEGAL TRANSITIONS
        # ----------------------------------------------------

        allowed_rooms = (
            ADJACENT_ROOMS.get(
                self.current_state,
                set()
            )
        )

        if raw_prediction not in allowed_rooms:

            self.reset_candidate()

            return self.current_state

        # ----------------------------------------------------
        # LEGAL SWITCH INTO NO MOVEMENT
        # ----------------------------------------------------

        if (
            raw_prediction
            == "No_Movement"
        ):

            if (
                raw_probability
                < NO_MOVEMENT_THRESHOLD
            ):

                self.reset_candidate()

                return self.current_state

            self.add_candidate(
                "No_Movement"
            )

            if (
                self.candidate_count
                >= NO_MOVEMENT_CONFIRMATIONS
            ):

                self.current_state = (
                    "No_Movement"
                )

                self.reset_candidate()

            return self.current_state

        # ----------------------------------------------------
        # ANY OTHER LEGAL SWITCH
        # ----------------------------------------------------

        if (
            raw_probability
            < ROOM_SWITCH_THRESHOLD
        ):

            self.reset_candidate()

            return self.current_state

        self.add_candidate(
            raw_prediction
        )

        if (
            self.candidate_count
            >= self.required_confirmations(
                raw_prediction
            )
        ):

            self.current_state = (
                raw_prediction
            )

            self.reset_candidate()

        return self.current_state

    def update_from_label(
        self,
        raw_prediction
    ):
        """Topology + confirmation tracker for label-only models.

        Probability thresholds are skipped because the model did not
        supply scores. Display code must not invent confidence values.
        """

        if self.current_state is None:

            self.current_state = raw_prediction
            self.reset_candidate()
            return self.current_state

        if raw_prediction == self.current_state:

            self.reset_candidate()
            return self.current_state

        allowed_rooms = ADJACENT_ROOMS.get(
            self.current_state,
            set()
        )

        if raw_prediction not in allowed_rooms:

            self.reset_candidate()
            return self.current_state

        self.add_candidate(raw_prediction)

        if (
            self.candidate_count
            >= self.required_confirmations(
                raw_prediction
            )
        ):

            self.current_state = raw_prediction
            self.reset_candidate()

        return self.current_state


def apply_model_result(tracker, result):

    if result.scores:

        return tracker.update(result.scores)

    return tracker.update_from_label(result.raw_label)


def apply_manual_label(command):
    """Update ground truth from a terminal key or dashboard click.

    Manual labels are for display and evaluation only. They never
    change model predictions or tracker state.
    """

    global current_true_label
    global recording

    if command is None:

        return "unknown", None

    text = str(command).strip()

    if text in ALL_LABELS:

        current_true_label = text
        return "label", current_true_label

    key = text.lower()

    if key in LABEL_COMMANDS:

        current_true_label = LABEL_COMMANDS[key]
        return "label", current_true_label

    if key == "q":

        recording = False
        return "stop", None

    return "unknown", None


def sensor_dashboard_status():

    now = time.time()
    sensors = {}

    for name in DEVICES:

        last_seen = last_sensor_seen.get(name)

        if not received_first_value.get(name):

            status = "waiting"

        elif (
            last_seen is None
            or (now - last_seen) > SENSOR_STALE_SECONDS
        ):

            status = "stale"

        else:

            status = "ok"

        sensors[name] = {
            "value": latest_scores.get(name),
            "status": status,
            "label": name.replace("_", " "),
        }

    return sensors


def replay_sensor_status(row):

    return {
        "ESP32_1": {
            "value": row.get("esp32_1"),
            "status": "replay",
            "label": "ESP32 1",
        },
        "ESP32_2": {
            "value": row.get("esp32_2"),
            "status": "replay",
            "label": "ESP32 2",
        },
        "ESP32_3": {
            "value": row.get("esp32_3"),
            "status": "replay",
            "label": "ESP32 3",
        },
    }


async def publish_dashboard(**fields):

    if dashboard_hub is None:

        return

    fields.setdefault(
        "actual_label",
        current_true_label
    )

    await dashboard_hub.publish(**fields)


# ============================================================
# CSV
# ============================================================

def prepare_csv():

    if os.path.exists(
        OUTPUT_FILE
    ):

        return

    with open(
        OUTPUT_FILE,
        "w",
        newline=""
    ) as file:

        writer = csv.writer(
            file
        )

        writer.writerow([
            "session_id",
            "timestamp",
            "elapsed_seconds",

            "esp32_1",
            "esp32_2",
            "esp32_3",

            "true_label",

            "raw_prediction",
            "raw_confidence",

            "prob_no_movement",
            "prob_hallway",
            "prob_bedroom_a",
            "prob_bathroom_a",

            "tracker_prediction",

            "candidate_state",
            "candidate_count",
        ])


def load_crossing_detector_module():
    spec = importlib.util.spec_from_file_location(
        "bathroom_crossing_detector",
        CROSSING_DETECTOR_MODULE,
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def print_frozen_detector_info(frozen):
    sessions = frozen.get("training_sessions", [])
    loaded = frozen.get("loaded_existing", False)

    print()
    print("=" * 70)
    print("FROZEN BATHROOM-CROSSING DETECTOR")
    print("=" * 70)
    print()
    print(f"Path: {frozen.get('path', CROSSING_DETECTOR_MODULE)}")
    print(
        "Source: "
        + (
            "loaded existing freeze"
            if loaded
            else "fitted on existing labeled walks"
        )
    )
    print(f"Threshold: {frozen.get('threshold', float('nan')):.2f}")
    print(
        "Positive / negative windows: "
        f"{frozen.get('positive_windows', '?')} / "
        f"{frozen.get('negative_windows', '?')}"
    )
    print(f"Training sessions ({len(sessions)}):")
    for session_id in sessions:
        print(f"  {session_id}")
    print()
    print(
        "Log-only mode: the detector score is written to "
        f"{CROSSING_LOG_FILE} and does not change tracker state."
    )


def prepare_crossing_log_csv(path=CROSSING_LOG_FILE):
    if os.path.exists(path):
        return

    directory = os.path.dirname(path)
    if directory:
        os.makedirs(directory, exist_ok=True)

    with open(path, "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow([
            "session_id",
            "timestamp",
            "elapsed_seconds",
            "esp32_1",
            "esp32_2",
            "esp32_3",
            "true_label",
            "tracker_prediction",
            "rf_prob_bathroom_a",
            "crossing_score",
            "crossing_ready",
        ])


def write_crossing_log_row(row, path=CROSSING_LOG_FILE):
    with open(path, "a", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(row)


def append_crossing_sample(history, elapsed_seconds, sample):
    history.append({
        "elapsed_seconds": elapsed_seconds,
        "esp32_1": sample["esp32_1"],
        "esp32_2": sample["esp32_2"],
        "esp32_3": sample["esp32_3"],
    })


def live_crossing_score(crossing_module, frozen, history):
    if crossing_module is None or frozen is None:
        return None
    return crossing_module.score_crossing_history(frozen, list(history))


def log_bathroom_crossing_tick(
    *,
    crossing_module,
    frozen,
    history,
    session_id,
    timestamp,
    elapsed_seconds,
    sample,
    true_label,
    tracker_prediction,
    rf_prob_bathroom_a,
    path=CROSSING_LOG_FILE,
):
    score = live_crossing_score(crossing_module, frozen, history)
    ready = score is not None

    write_crossing_log_row(
        [
            session_id,
            timestamp,
            f"{elapsed_seconds:.3f}",
            sample["esp32_1"],
            sample["esp32_2"],
            sample["esp32_3"],
            true_label,
            tracker_prediction,
            f"{float(rf_prob_bathroom_a):.4f}",
            "" if score is None else f"{score:.6f}",
            int(ready),
        ],
        path=path,
    )

    return score


def write_csv_row(row):

    with open(
        OUTPUT_FILE,
        "a",
        newline=""
    ) as file:

        writer = csv.writer(
            file
        )

        writer.writerow(row)


def prepare_boost_comparison_csv(path=BOOST_COMPARISON_FILE):
    if os.path.exists(path):
        return

    directory = os.path.dirname(path)
    if directory:
        os.makedirs(directory, exist_ok=True)

    with open(path, "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(BOOST_COMPARISON_COLUMNS)


def write_boost_comparison_row(row, path=BOOST_COMPARISON_FILE):
    with open(path, "a", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(row)


def boost_experiment_dashboard_fields(
    factor,
    baseline_prediction,
    boosted_prediction,
):
    return {
        "experiment": "bathroom_entry_boost",
        "boost_factor": factor,
        "baseline_tracker_prediction": baseline_prediction,
        "boosted_tracker_prediction": boosted_prediction,
        "scores_caption": "Raw RF scores",
        "model": {
            "id": "random_forest",
            "name": (
                f"RF trackers, bathroom boost "
                f"×{factor:g}"
            ),
            "has_scores": True,
        },
    }


# ============================================================
# COMMAND LISTENER
# ============================================================

async def command_listener():

    global current_true_label
    global recording

    print()
    print("=" * 70)
    print("GROUND TRUTH CONTROLS")
    print("=" * 70)

    print()
    print(
        "Whenever you enter a new area, "
        "type the key and press ENTER:"
    )

    print()
    print(
        "n + ENTER = No Movement / all rooms empty"
    )

    print(
        "h + ENTER = Hallway"
    )

    print(
        "b + ENTER = Bedroom A"
    )

    print(
        "r + ENTER = Bathroom A"
    )

    print()
    print(
        "q + ENTER = Stop test"
    )

    print()

    while recording:

        try:

            command = await asyncio.to_thread(
                input,
                ""
            )

        except EOFError:

            recording = False
            return

        action, label = apply_manual_label(
            command
        )

        if action == "label":

            print()
            print(
                ">>> TRUE LOCATION: "
                f"{label}"
            )

            await publish_dashboard(
                actual_label=label,
                message="Manual label updated",
            )

        elif action == "stop":

            print()
            print(
                "Stopping evaluation..."
            )

            return

        else:

            print(
                "Unknown command. "
                "Use n, h, b, r, or q."
            )


# ============================================================
# FORMAT PROBABILITIES
# ============================================================

def format_probabilities(
    probabilities
):

    return (
        f"NoMove="
        f"{probabilities.get('No_Movement', 0):.2f} | "
        f"Hall="
        f"{probabilities.get('Hallway', 0):.2f} | "
        f"Bed="
        f"{probabilities.get('Bedroom_A', 0):.2f} | "
        f"Bath="
        f"{probabilities.get('Bathroom_A', 0):.2f}"
    )


# ============================================================
# LIVE EVALUATION
# ============================================================

async def run_tracker(
    model,
    session_id,
    bathroom_exit_confirmations=ROOM_SWITCH_CONFIRMATIONS,
    log_bathroom_crossing=False,
    frozen_detector=None,
    crossing_module=None,
    crossing_log_file=CROSSING_LOG_FILE,
    adapter=None,
    bathroom_entry_boost=None,
    boost_output_file=BOOST_COMPARISON_FILE,
):

    global recording
    global evaluation_rows
    global boost_comparison_rows

    print()
    print("=" * 70)
    print("LIVE TRACKER EVALUATION")
    print("=" * 70)

    print()
    print(
        f"Session: {session_id}"
    )

    print(
        f"True starting location: "
        f"{current_true_label}"
    )

    print(
        "Tracker starting state: "
        "No_Movement"
    )

    if adapter is not None:
        print(
            "Active model: "
            f"{adapter.display_name}"
        )

    print(
        f"Window: "
        f"{WINDOW_SECONDS} seconds"
    )

    print(
        "Bathroom_A -> Bedroom_A "
        "confirmations: "
        f"{bathroom_exit_confirmations}"
    )

    if log_bathroom_crossing:
        print(
            "Bathroom-crossing detector: "
            "LOG ONLY "
            f"({crossing_log_file})"
        )

    if bathroom_entry_boost is not None:
        print(
            "Bathroom-entry boost comparison: "
            f"factor={bathroom_entry_boost:g}. "
            "Baseline RF vs boosted RF tracker. "
            "Same raw scores; boost only in Bedroom_A."
        )

    print()
    print(
        "Start moving through the apartment."
    )

    print()

    history_size = (
        adapter.history_samples
        if adapter is not None
        else WINDOW_SIZE
    )

    sensor_history = deque(
        maxlen=history_size
    )

    crossing_history = deque(
        maxlen=CROSSING_HISTORY_SIZE
    )

    tracker = RoomStateTracker(
        initial_state="No_Movement",
        bathroom_exit_confirmations=(
            bathroom_exit_confirmations
        ),
    )

    boosted_tracker = None
    if bathroom_entry_boost is not None:
        boosted_tracker = RoomStateTracker(
            initial_state="No_Movement",
            bathroom_exit_confirmations=(
                bathroom_exit_confirmations
            ),
        )

    loop = asyncio.get_running_loop()

    start_time = loop.time()

    while recording:

        # ----------------------------------------------------
        # CURRENT SENSOR VALUES
        # ----------------------------------------------------

        sample = {
            "esp32_1":
                latest_scores[
                    "ESP32_1"
                ],

            "esp32_2":
                latest_scores[
                    "ESP32_2"
                ],

            "esp32_3":
                latest_scores[
                    "ESP32_3"
                ],
        }

        sensor_history.append(
            sample
        )

        elapsed_seconds = (
            loop.time()
            - start_time
        )

        if log_bathroom_crossing:
            append_crossing_sample(
                crossing_history,
                elapsed_seconds,
                sample,
            )

        # ----------------------------------------------------
        # WAIT FOR FULL WINDOW
        # ----------------------------------------------------

        if (
            len(sensor_history)
            < history_size
        ):

            print(
                f"[{elapsed_seconds:6.1f}s] "
                f"Building window "
                f"{len(sensor_history)}/"
                f"{history_size}"
            )

            wait_fields = {
                "mode": "live",
                "session_id": session_id,
                "elapsed_seconds": elapsed_seconds,
                "waiting": True,
                "history_ready": False,
                "sensors": sensor_dashboard_status(),
                "tracker_prediction": tracker.current_state,
                "raw_prediction": None,
                "message": "Waiting for a full sensor window",
            }
            if bathroom_entry_boost is not None:
                wait_fields.update(
                    boost_experiment_dashboard_fields(
                        bathroom_entry_boost,
                        tracker.current_state,
                        boosted_tracker.current_state,
                    )
                )
            await publish_dashboard(**wait_fields)

            await asyncio.sleep(
                SAMPLE_INTERVAL
            )

            continue

        # ----------------------------------------------------
        # EXTRACT FEATURES / INFER
        # ----------------------------------------------------

        window_df = pd.DataFrame(
            list(sensor_history)
        )

        if adapter is not None:

            result = adapter.predict(
                window_df
            )
            raw_prediction = result.raw_label
            probabilities = result.scores or {}
            raw_confidence = (
                max(probabilities.values())
                if probabilities
                else 0.0
            )
            previous_state = tracker.current_state
            tracker_prediction = apply_model_result(
                tracker,
                result,
            )

        else:

            features = extract_features(
                window_df
            )

            X = np.array([
                features
            ])

            probability_array = (
                model.predict_proba(X)[0]
            )

            probabilities = {}

            for class_name, probability in zip(
                model.classes_,
                probability_array
            ):

                probabilities[
                    class_name
                ] = float(
                    probability
                )

            raw_prediction = max(
                probabilities,
                key=probabilities.get
            )

            raw_confidence = (
                probabilities[
                    raw_prediction
                ]
            )

            previous_state = (
                tracker.current_state
            )

            tracker_prediction = (
                tracker.update(
                    probabilities
                )
            )

        previous_boosted_state = None
        boosted_prediction = None
        if boosted_tracker is not None:
            previous_boosted_state = boosted_tracker.current_state
            boosted_scores = boosted_bathroom_scores(
                probabilities,
                boosted_tracker.current_state,
                bathroom_entry_boost,
            )
            boosted_prediction = boosted_tracker.update(
                boosted_scores
            )

        # ----------------------------------------------------
        # STORE RESULT
        # ----------------------------------------------------

        row_data = {
            "session_id":
                session_id,

            "timestamp":
                datetime.now().isoformat(
                    timespec="milliseconds"
                ),

            "elapsed_seconds":
                elapsed_seconds,

            "esp32_1":
                sample["esp32_1"],

            "esp32_2":
                sample["esp32_2"],

            "esp32_3":
                sample["esp32_3"],

            "true_label":
                current_true_label,

            "raw_prediction":
                raw_prediction,

            "raw_confidence":
                raw_confidence,

            "prob_no_movement":
                probabilities.get(
                    "No_Movement",
                    0.0
                ),

            "prob_hallway":
                probabilities.get(
                    "Hallway",
                    0.0
                ),

            "prob_bedroom_a":
                probabilities.get(
                    "Bedroom_A",
                    0.0
                ),

            "prob_bathroom_a":
                probabilities.get(
                    "Bathroom_A",
                    0.0
                ),

            "tracker_prediction":
                tracker_prediction,

            "candidate_state":
                (
                    tracker.candidate_state
                    if tracker.candidate_state
                    is not None
                    else ""
                ),

            "candidate_count":
                tracker.candidate_count,
        }

        if bathroom_entry_boost is None:
            evaluation_rows.append(
                row_data
            )

            write_csv_row([
                row_data["session_id"],
                row_data["timestamp"],
                f"{row_data['elapsed_seconds']:.3f}",

                row_data["esp32_1"],
                row_data["esp32_2"],
                row_data["esp32_3"],

                row_data["true_label"],

                row_data["raw_prediction"],
                f"{row_data['raw_confidence']:.4f}",

                f"{row_data['prob_no_movement']:.4f}",
                f"{row_data['prob_hallway']:.4f}",
                f"{row_data['prob_bedroom_a']:.4f}",
                f"{row_data['prob_bathroom_a']:.4f}",

                row_data["tracker_prediction"],

                row_data["candidate_state"],
                row_data["candidate_count"],
            ])
        else:
            boost_row = {
                "session_id": session_id,
                "timestamp": row_data["timestamp"],
                "elapsed_seconds": elapsed_seconds,
                "esp32_1": sample["esp32_1"],
                "esp32_2": sample["esp32_2"],
                "esp32_3": sample["esp32_3"],
                "true_label": current_true_label,
                "boost_factor": bathroom_entry_boost,
                "raw_prediction": raw_prediction,
                "prob_no_movement": row_data["prob_no_movement"],
                "prob_hallway": row_data["prob_hallway"],
                "prob_bedroom_a": row_data["prob_bedroom_a"],
                "prob_bathroom_a": row_data["prob_bathroom_a"],
                "baseline_tracker_prediction": tracker_prediction,
                "boosted_tracker_prediction": boosted_prediction,
                "baseline_candidate_state": (
                    tracker.candidate_state
                    if tracker.candidate_state is not None
                    else ""
                ),
                "baseline_candidate_count": tracker.candidate_count,
                "boosted_candidate_state": (
                    boosted_tracker.candidate_state
                    if boosted_tracker.candidate_state is not None
                    else ""
                ),
                "boosted_candidate_count": boosted_tracker.candidate_count,
            }
            boost_comparison_rows.append(boost_row)
            write_boost_comparison_row(
                [
                    boost_row["session_id"],
                    boost_row["timestamp"],
                    f"{boost_row['elapsed_seconds']:.3f}",
                    boost_row["esp32_1"],
                    boost_row["esp32_2"],
                    boost_row["esp32_3"],
                    boost_row["true_label"],
                    f"{boost_row['boost_factor']:.6g}",
                    boost_row["raw_prediction"],
                    f"{boost_row['prob_no_movement']:.4f}",
                    f"{boost_row['prob_hallway']:.4f}",
                    f"{boost_row['prob_bedroom_a']:.4f}",
                    f"{boost_row['prob_bathroom_a']:.4f}",
                    boost_row["baseline_tracker_prediction"],
                    boost_row["boosted_tracker_prediction"],
                    boost_row["baseline_candidate_state"],
                    boost_row["baseline_candidate_count"],
                    boost_row["boosted_candidate_state"],
                    boost_row["boosted_candidate_count"],
                ],
                path=boost_output_file,
            )

        crossing_score = None
        if log_bathroom_crossing:
            crossing_score = log_bathroom_crossing_tick(
                crossing_module=crossing_module,
                frozen=frozen_detector,
                history=crossing_history,
                session_id=session_id,
                timestamp=row_data["timestamp"],
                elapsed_seconds=elapsed_seconds,
                sample=sample,
                true_label=current_true_label,
                tracker_prediction=tracker_prediction,
                rf_prob_bathroom_a=row_data["prob_bathroom_a"],
                path=crossing_log_file,
            )

        dashboard_fields = {
            "mode": "live",
            "session_id": session_id,
            "elapsed_seconds": elapsed_seconds,
            "waiting": False,
            "history_ready": True,
            "sensors": sensor_dashboard_status(),
            "raw_prediction": raw_prediction,
            "tracker_prediction": tracker_prediction,
            "scores": probabilities if probabilities else None,
            "candidate_state": tracker.candidate_state,
            "candidate_count": tracker.candidate_count,
            "message": "",
            "model": (
                adapter.describe()
                if adapter is not None
                else {
                    "id": "random_forest",
                    "name": "Random Forest",
                    "has_scores": True,
                }
            ),
        }
        if bathroom_entry_boost is not None:
            dashboard_fields.update(
                boost_experiment_dashboard_fields(
                    bathroom_entry_boost,
                    tracker_prediction,
                    boosted_prediction,
                )
            )
        await publish_dashboard(**dashboard_fields)

        # ----------------------------------------------------
        # PRINT
        # ----------------------------------------------------

        raw_correct = (
            raw_prediction
            == current_true_label
        )

        tracker_correct = (
            tracker_prediction
            == current_true_label
        )

        print("-" * 70)

        print(
            f"[{elapsed_seconds:6.1f}s]"
        )

        print(
            f"TRUE:    "
            f"{current_true_label}"
        )

        print(
            f"SENSORS: "
            f"{sample['esp32_1']:.3f} | "
            f"{sample['esp32_2']:.3f} | "
            f"{sample['esp32_3']:.3f}"
        )

        print(
            (
                "RAW RF SCORES: "
                if bathroom_entry_boost is not None
                else "PROBS:   "
            )
            + format_probabilities(
                probabilities
            )
        )

        raw_name = (
            adapter.display_name
            if adapter is not None
            else "RF"
        )

        print(
            f"RAW {raw_name}:  "
            f"{raw_prediction:<12} "
            f"({raw_confidence:.2f}) "
            f"{'CORRECT' if raw_correct else 'WRONG'}"
        )

        if bathroom_entry_boost is None:
            print(
                f"TRACKER: "
                f"{tracker_prediction:<12} "
                f"{'CORRECT' if tracker_correct else 'WRONG'}"
            )
        else:
            boosted_correct = (
                boosted_prediction == current_true_label
            )
            print(
                f"BASELINE RF: "
                f"{tracker_prediction:<12} "
                f"{'CORRECT' if tracker_correct else 'WRONG'}"
            )
            print(
                f"BOOSTED RF:  "
                f"{boosted_prediction:<12} "
                f"{'CORRECT' if boosted_correct else 'WRONG'}"
            )

        if log_bathroom_crossing:
            if crossing_score is None:
                crossing_text = "waiting"
            else:
                crossing_text = f"{crossing_score:.3f}"

            print(
                f"XING:    "
                f"{crossing_text:<12} "
                f"RF Bath="
                f"{row_data['prob_bathroom_a']:.2f}"
            )

        if (
            tracker.candidate_state
            is not None
        ):

            required = (
                tracker.required_confirmations(
                    tracker.candidate_state
                )
            )

            print(
                f"PENDING: "
                f"{tracker.candidate_state} "
                f"("
                f"{tracker.candidate_count}/"
                f"{required}"
                f")"
            )

        if (
            boosted_tracker is not None
            and boosted_tracker.candidate_state is not None
        ):

            required_boost = (
                boosted_tracker.required_confirmations(
                    boosted_tracker.candidate_state
                )
            )

            print(
                f"PENDING BOOST: "
                f"{boosted_tracker.candidate_state} "
                f"("
                f"{boosted_tracker.candidate_count}/"
                f"{required_boost}"
                f")"
            )

        if (
            previous_state is not None
            and tracker_prediction
            != previous_state
        ):

            print()
            if bathroom_entry_boost is not None:
                print(
                    f">>> BASELINE RF: "
                    f"{previous_state} "
                    f"-> "
                    f"{tracker_prediction}"
                )
            else:
                print(
                    f">>> TRACKER STATE CHANGE: "
                    f"{previous_state} "
                    f"-> "
                    f"{tracker_prediction}"
                )

        if (
            boosted_tracker is not None
            and previous_boosted_state is not None
            and boosted_prediction != previous_boosted_state
        ):

            print()
            print(
                f">>> BOOSTED RF: "
                f"{previous_boosted_state} "
                f"-> "
                f"{boosted_prediction}"
            )

        await asyncio.sleep(
            SAMPLE_INTERVAL
        )


# ============================================================
# FINAL EVALUATION
# ============================================================

def print_final_results():

    if len(evaluation_rows) == 0:

        print()
        print(
            "No evaluation predictions were recorded."
        )

        return

    df = pd.DataFrame(
        evaluation_rows
    )

    print()
    print()
    print("=" * 70)
    print("FINAL LIVE EVALUATION")
    print("=" * 70)

    print()
    print(
        f"Evaluated predictions: "
        f"{len(df)}"
    )

    print(
        f"Duration: "
        f"{df['elapsed_seconds'].max():.1f} seconds"
    )

    # --------------------------------------------------------
    # ACCURACY
    # --------------------------------------------------------

    raw_accuracy = accuracy_score(
        df["true_label"],
        df["raw_prediction"]
    )

    tracker_accuracy = accuracy_score(
        df["true_label"],
        df["tracker_prediction"]
    )

    improvement = (
        tracker_accuracy
        - raw_accuracy
    ) * 100

    print()
    print(
        f"Raw RF accuracy:  "
        f"{raw_accuracy * 100:.2f}%"
    )

    print(
        f"Tracker accuracy: "
        f"{tracker_accuracy * 100:.2f}%"
    )

    print(
        f"State logic change: "
        f"{improvement:+.2f} percentage points"
    )

    # --------------------------------------------------------
    # RAW RF REPORT
    # --------------------------------------------------------

    print()
    print("=" * 70)
    print("RAW RANDOM FOREST REPORT")
    print("=" * 70)

    print(
        classification_report(
            df["true_label"],
            df["raw_prediction"],
            labels=ALL_LABELS,
            zero_division=0,
        )
    )

    # --------------------------------------------------------
    # TRACKER REPORT
    # --------------------------------------------------------

    print()
    print("=" * 70)
    print("FINAL TRACKER REPORT")
    print("=" * 70)

    print(
        classification_report(
            df["true_label"],
            df["tracker_prediction"],
            labels=ALL_LABELS,
            zero_division=0,
        )
    )

    # --------------------------------------------------------
    # RAW CONFUSION MATRIX
    # --------------------------------------------------------

    print()
    print("=" * 70)
    print("RAW RF CONFUSION MATRIX")
    print("=" * 70)

    raw_matrix = confusion_matrix(
        df["true_label"],
        df["raw_prediction"],
        labels=ALL_LABELS,
    )

    raw_matrix_df = pd.DataFrame(
        raw_matrix,
        index=[
            f"Actual_{label}"
            for label in ALL_LABELS
        ],
        columns=[
            f"Pred_{label}"
            for label in ALL_LABELS
        ],
    )

    print(
        raw_matrix_df
    )

    # --------------------------------------------------------
    # TRACKER CONFUSION MATRIX
    # --------------------------------------------------------

    print()
    print("=" * 70)
    print("TRACKER CONFUSION MATRIX")
    print("=" * 70)

    tracker_matrix = confusion_matrix(
        df["true_label"],
        df["tracker_prediction"],
        labels=ALL_LABELS,
    )

    tracker_matrix_df = pd.DataFrame(
        tracker_matrix,
        index=[
            f"Actual_{label}"
            for label in ALL_LABELS
        ],
        columns=[
            f"Pred_{label}"
            for label in ALL_LABELS
        ],
    )

    print(
        tracker_matrix_df
    )

    # --------------------------------------------------------
    # PER-ROOM ACCURACY
    # --------------------------------------------------------

    print()
    print("=" * 70)
    print("PER-ROOM ACCURACY")
    print("=" * 70)

    for label in ALL_LABELS:

        room_df = df[
            df["true_label"]
            == label
        ]

        if len(room_df) == 0:

            continue

        raw_room_accuracy = (
            room_df[
                "raw_prediction"
            ]
            == label
        ).mean()

        tracker_room_accuracy = (
            room_df[
                "tracker_prediction"
            ]
            == label
        ).mean()

        print()
        print(
            f"{label}:"
        )

        print(
            f"  Samples: "
            f"{len(room_df)}"
        )

        print(
            f"  Raw RF:  "
            f"{raw_room_accuracy * 100:.2f}%"
        )

        print(
            f"  Tracker: "
            f"{tracker_room_accuracy * 100:.2f}%"
        )

    print()
    print("=" * 70)

    print(
        f"Full evaluation saved to: "
        f"{OUTPUT_FILE}"
    )

    print("=" * 70)


# ============================================================
# COMPARISON CSV
# ============================================================

COMPARISON_CSV_COLUMNS = [
    "session_id",
    "timestamp",
    "elapsed_seconds",
    "esp32_1",
    "esp32_2",
    "esp32_3",
    "true_label",
    "rf_raw_prediction",
    "rf_tracker_prediction",
    "lr_raw_prediction",
    "lr_tracker_prediction",
    "rf_prob_no_movement",
    "rf_prob_hallway",
    "rf_prob_bedroom_a",
    "rf_prob_bathroom_a",
    "lr_prob_no_movement",
    "lr_prob_hallway",
    "lr_prob_bedroom_a",
    "lr_prob_bathroom_a",
]


def prepare_comparison_csv(
    output_file=COMPARISON_OUTPUT_FILE
):

    if os.path.exists(
        output_file
    ):

        return

    with open(
        output_file,
        "w",
        newline=""
    ) as file:

        writer = csv.writer(
            file
        )

        writer.writerow(
            COMPARISON_CSV_COLUMNS
        )


def write_comparison_csv_row(
    row,
    output_file=COMPARISON_OUTPUT_FILE
):

    with open(
        output_file,
        "a",
        newline=""
    ) as file:

        writer = csv.writer(
            file
        )

        writer.writerow([
            row["session_id"],
            row["timestamp"],
            f"{row['elapsed_seconds']:.3f}",
            row["esp32_1"],
            row["esp32_2"],
            row["esp32_3"],
            row["true_label"],
            row["rf_raw_prediction"],
            row["rf_tracker_prediction"],
            row["lr_raw_prediction"],
            row["lr_tracker_prediction"],
            f"{row['rf_prob_no_movement']:.4f}",
            f"{row['rf_prob_hallway']:.4f}",
            f"{row['rf_prob_bedroom_a']:.4f}",
            f"{row['rf_prob_bathroom_a']:.4f}",
            f"{row['lr_prob_no_movement']:.4f}",
            f"{row['lr_prob_hallway']:.4f}",
            f"{row['lr_prob_bedroom_a']:.4f}",
            f"{row['lr_prob_bathroom_a']:.4f}",
        ])


def current_sensor_sample():

    return {
        "esp32_1":
            latest_scores[
                "ESP32_1"
            ],

        "esp32_2":
            latest_scores[
                "ESP32_2"
            ],

        "esp32_3":
            latest_scores[
                "ESP32_3"
            ],
    }


def pending_text(tracker):

    if tracker.candidate_state is None:

        return None

    required = tracker.required_confirmations(
        tracker.candidate_state
    )

    return (
        f"{tracker.candidate_state} "
        f"({tracker.candidate_count}/"
        f"{required})"
    )


def evaluate_comparison_window(
    features,
    rf_model,
    lr_model,
    rf_tracker,
    lr_tracker
):

    rf_raw, rf_probabilities = (
        probabilities_from_model(
            rf_model,
            features
        )
    )

    lr_raw, lr_probabilities = (
        probabilities_from_model(
            lr_model,
            features
        )
    )

    rf_tracked = rf_tracker.update(
        rf_probabilities
    )

    lr_tracked = lr_tracker.update(
        lr_probabilities
    )

    return {
        "features":
            list(features),

        "rf_raw_prediction":
            rf_raw,

        "rf_probabilities":
            rf_probabilities,

        "rf_tracker_prediction":
            rf_tracked,

        "lr_raw_prediction":
            lr_raw,

        "lr_probabilities":
            lr_probabilities,

        "lr_tracker_prediction":
            lr_tracked,
    }


# ============================================================
# LIVE MODEL COMPARISON
# ============================================================

async def run_comparison_tracker(
    rf_model,
    lr_model,
    session_id,
    output_file=COMPARISON_OUTPUT_FILE,
    bathroom_exit_confirmations=ROOM_SWITCH_CONFIRMATIONS,
    log_bathroom_crossing=False,
    frozen_detector=None,
    crossing_module=None,
    crossing_log_file=CROSSING_LOG_FILE,
    ui_model_id="random_forest",
):

    global recording
    global comparison_rows

    print()
    print("=" * 70)
    print("LIVE MODEL COMPARISON")
    print("=" * 70)

    print()
    print(
        f"Session: {session_id}"
    )

    print(
        f"True starting location: "
        f"{current_true_label}"
    )

    print(
        "Both trackers start in: "
        "No_Movement"
    )

    print(
        f"Window: "
        f"{WINDOW_SECONDS} seconds"
    )

    print(
        f"Comparison CSV: "
        f"{output_file}"
    )

    print(
        "Bathroom_A -> Bedroom_A "
        "confirmations: "
        f"{bathroom_exit_confirmations}"
    )

    if log_bathroom_crossing:
        print(
            "Bathroom-crossing detector: "
            "LOG ONLY "
            f"({crossing_log_file})"
        )

    print()
    print(
        "Start moving through the apartment."
    )

    print()

    sensor_history = deque(
        maxlen=WINDOW_SIZE
    )

    crossing_history = deque(
        maxlen=CROSSING_HISTORY_SIZE
    )

    rf_tracker = RoomStateTracker(
        initial_state="No_Movement",
        bathroom_exit_confirmations=(
            bathroom_exit_confirmations
        ),
    )

    lr_tracker = RoomStateTracker(
        initial_state="No_Movement",
        bathroom_exit_confirmations=(
            bathroom_exit_confirmations
        ),
    )

    loop = asyncio.get_running_loop()

    start_time = loop.time()

    while recording:

        sample = current_sensor_sample()

        sensor_history.append(
            sample
        )

        elapsed_seconds = (
            loop.time()
            - start_time
        )

        if log_bathroom_crossing:
            append_crossing_sample(
                crossing_history,
                elapsed_seconds,
                sample,
            )

        if (
            len(sensor_history)
            < WINDOW_SIZE
        ):

            print(
                f"[{elapsed_seconds:6.1f}s] "
                f"Building window "
                f"{len(sensor_history)}/"
                f"{WINDOW_SIZE}"
            )

            await asyncio.sleep(
                SAMPLE_INTERVAL
            )

            continue

        window_df = pd.DataFrame(
            list(sensor_history)
        )

        features = extract_features(
            window_df
        )

        previous_rf_state = (
            rf_tracker.current_state
        )

        previous_lr_state = (
            lr_tracker.current_state
        )

        result = evaluate_comparison_window(
            features,
            rf_model,
            lr_model,
            rf_tracker,
            lr_tracker,
        )

        rf_raw = result[
            "rf_raw_prediction"
        ]

        rf_probabilities = result[
            "rf_probabilities"
        ]

        rf_tracked = result[
            "rf_tracker_prediction"
        ]

        lr_raw = result[
            "lr_raw_prediction"
        ]

        lr_probabilities = result[
            "lr_probabilities"
        ]

        lr_tracked = result[
            "lr_tracker_prediction"
        ]

        row_data = {
            "session_id":
                session_id,

            "timestamp":
                datetime.now().isoformat(
                    timespec="milliseconds"
                ),

            "elapsed_seconds":
                elapsed_seconds,

            "esp32_1":
                sample["esp32_1"],

            "esp32_2":
                sample["esp32_2"],

            "esp32_3":
                sample["esp32_3"],

            "true_label":
                current_true_label,

            "rf_raw_prediction":
                rf_raw,

            "rf_tracker_prediction":
                rf_tracked,

            "lr_raw_prediction":
                lr_raw,

            "lr_tracker_prediction":
                lr_tracked,

            "rf_prob_no_movement":
                rf_probabilities.get(
                    "No_Movement",
                    0.0
                ),

            "rf_prob_hallway":
                rf_probabilities.get(
                    "Hallway",
                    0.0
                ),

            "rf_prob_bedroom_a":
                rf_probabilities.get(
                    "Bedroom_A",
                    0.0
                ),

            "rf_prob_bathroom_a":
                rf_probabilities.get(
                    "Bathroom_A",
                    0.0
                ),

            "lr_prob_no_movement":
                lr_probabilities.get(
                    "No_Movement",
                    0.0
                ),

            "lr_prob_hallway":
                lr_probabilities.get(
                    "Hallway",
                    0.0
                ),

            "lr_prob_bedroom_a":
                lr_probabilities.get(
                    "Bedroom_A",
                    0.0
                ),

            "lr_prob_bathroom_a":
                lr_probabilities.get(
                    "Bathroom_A",
                    0.0
                ),
        }

        comparison_rows.append(
            row_data
        )

        write_comparison_csv_row(
            row_data,
            output_file=output_file
        )

        crossing_score = None
        if log_bathroom_crossing:
            crossing_score = log_bathroom_crossing_tick(
                crossing_module=crossing_module,
                frozen=frozen_detector,
                history=crossing_history,
                session_id=session_id,
                timestamp=row_data["timestamp"],
                elapsed_seconds=elapsed_seconds,
                sample=sample,
                true_label=current_true_label,
                tracker_prediction=rf_tracked,
                rf_prob_bathroom_a=row_data["rf_prob_bathroom_a"],
                path=crossing_log_file,
            )

        print("-" * 70)

        print(
            f"[{elapsed_seconds:6.1f}s]"
        )

        print(
            f"TRUE:    "
            f"{current_true_label}"
        )

        print(
            f"SENSORS: "
            f"{sample['esp32_1']:.3f} | "
            f"{sample['esp32_2']:.3f} | "
            f"{sample['esp32_3']:.3f}"
        )

        print()
        print_model_tick(
            "RF",
            rf_raw,
            rf_probabilities,
            rf_tracked,
            rf_tracker,
        )

        print()
        print_model_tick(
            "LR",
            lr_raw,
            lr_probabilities,
            lr_tracked,
            lr_tracker,
        )

        if log_bathroom_crossing:
            if crossing_score is None:
                crossing_text = "waiting"
            else:
                crossing_text = f"{crossing_score:.3f}"

            print(
                f"XING:    "
                f"{crossing_text:<12} "
                f"RF Bath="
                f"{row_data['rf_prob_bathroom_a']:.2f}"
            )

        if (
            previous_rf_state
            != rf_tracked
        ):

            print()
            print(
                f">>> RF TRACKER: "
                f"{previous_rf_state} "
                f"-> {rf_tracked}"
            )

        if (
            previous_lr_state
            != lr_tracked
        ):

            print()
            print(
                f">>> LR TRACKER: "
                f"{previous_lr_state} "
                f"-> {lr_tracked}"
            )

        if ui_model_id == "logistic_regression":
            dash_raw = lr_raw
            dash_tracked = lr_tracked
            dash_probs = lr_probabilities
            dash_tracker = lr_tracker
            dash_name = "Logistic Regression"
        else:
            dash_raw = rf_raw
            dash_tracked = rf_tracked
            dash_probs = rf_probabilities
            dash_tracker = rf_tracker
            dash_name = "Random Forest"

        await publish_dashboard(
            mode="live",
            session_id=session_id,
            elapsed_seconds=elapsed_seconds,
            waiting=False,
            history_ready=True,
            sensors=sensor_dashboard_status(),
            raw_prediction=dash_raw,
            tracker_prediction=dash_tracked,
            scores=dash_probs,
            candidate_state=dash_tracker.candidate_state,
            candidate_count=dash_tracker.candidate_count,
            message="",
            model={
                "id": ui_model_id,
                "name": dash_name,
                "has_scores": True,
            },
        )

        await asyncio.sleep(
            SAMPLE_INTERVAL
        )


def print_model_tick(
    name,
    raw_prediction,
    probabilities,
    tracker_prediction,
    tracker
):

    raw_correct = (
        raw_prediction
        == current_true_label
    )

    tracker_correct = (
        tracker_prediction
        == current_true_label
    )

    raw_confidence = probabilities.get(
        raw_prediction,
        0.0
    )

    print(
        f"{name} PROBS: "
        + format_probabilities(
            probabilities
        )
    )

    print(
        f"{name} RAW:   "
        f"{raw_prediction:<12} "
        f"({raw_confidence:.2f}) "
        f"{'CORRECT' if raw_correct else 'WRONG'}"
    )

    print(
        f"{name} TRACK: "
        f"{tracker_prediction:<12} "
        f"{'CORRECT' if tracker_correct else 'WRONG'}"
    )

    pending = pending_text(
        tracker
    )

    if pending is not None:

        print(
            f"{name} PENDING: "
            f"{pending}"
        )


def recall_for_label(
    y_true,
    y_pred,
    label
):

    mask = (
        y_true
        == label
    )

    if mask.sum() == 0:

        return None

    return float(
        (y_pred[mask] == label).mean()
    )


def bedroom_as_bathroom_count(
    y_true,
    y_pred
):

    return int(
        (
            (y_true == "Bedroom_A")
            & (y_pred == "Bathroom_A")
        ).sum()
    )


def calculate_labeled_transition_delays(
    df,
    prediction_column
):

    results = []

    session = df.reset_index(
        drop=True
    )

    for i in range(1, len(session)):

        previous_true = session.loc[
            i - 1,
            "true_label"
        ]

        current_true = session.loc[
            i,
            "true_label"
        ]

        if previous_true == current_true:

            continue

        transition_time = float(
            session.loc[
                i,
                "elapsed_seconds"
            ]
        )

        detected_time = None

        for j in range(i, len(session)):

            if (
                j > i
                and session.loc[
                    j,
                    "true_label"
                ]
                != current_true
            ):

                break

            if (
                session.loc[
                    j,
                    prediction_column
                ]
                == current_true
            ):

                detected_time = float(
                    session.loc[
                        j,
                        "elapsed_seconds"
                    ]
                )

                break

        if detected_time is None:

            delay = None
            detected = False

        else:

            delay = (
                detected_time
                - transition_time
            )

            detected = True

        results.append({
            "from_state":
                previous_true,

            "to_state":
                current_true,

            "transition_time":
                transition_time,

            "detected":
                detected,

            "delay_seconds":
                delay,
        })

    return results


def format_percent(value):

    if value is None:

        return "n/a"

    return f"{value * 100:6.2f}%"


def print_comparison_summary(
    df=None,
    output_file=COMPARISON_OUTPUT_FILE
):

    if df is None:

        if len(comparison_rows) == 0:

            print()
            print(
                "No comparison predictions "
                "were recorded."
            )

            return

        df = pd.DataFrame(
            comparison_rows
        )

    print()
    print()
    print("=" * 78)
    print("LIVE MODEL COMPARISON SUMMARY")
    print("=" * 78)

    print()
    print(
        f"Evaluated windows: "
        f"{len(df)}"
    )

    print(
        f"Duration: "
        f"{df['elapsed_seconds'].max():.1f} seconds"
    )

    columns = {
        "RF raw":
            "rf_raw_prediction",

        "RF tracked":
            "rf_tracker_prediction",

        "LR raw":
            "lr_raw_prediction",

        "LR tracked":
            "lr_tracker_prediction",
    }

    y_true = df["true_label"]

    print()
    print(
        f"{'':<22}"
        f"{'RF raw':>12}"
        f"{'RF tracked':>12}"
        f"{'LR raw':>12}"
        f"{'LR tracked':>12}"
    )

    accuracies = []

    for name, column in columns.items():

        accuracies.append(
            accuracy_score(
                y_true,
                df[column]
            )
        )

    print(
        f"{'Overall accuracy':<22}"
        + "".join(
            f"{format_percent(value):>12}"
            for value in accuracies
        )
    )

    for label in ALL_LABELS:

        recalls = [
            recall_for_label(
                y_true,
                df[column],
                label
            )
            for column in columns.values()
        ]

        marker = (
            " <<"
            if label == "Bathroom_A"
            else ""
        )

        print(
            f"{label + ' recall':<22}"
            + "".join(
                f"{format_percent(value):>12}"
                for value in recalls
            )
            + marker
        )

    print()
    print("=" * 78)
    print(
        "BATHROOM A RECALL (highlighted above)"
    )
    print("=" * 78)

    for name, column in columns.items():

        value = recall_for_label(
            y_true,
            df[column],
            "Bathroom_A"
        )

        print(
            f"  {name:<12} "
            f"{format_percent(value)}"
        )

    print()
    print("=" * 78)
    print(
        "BEDROOM A MISTAKEN FOR BATHROOM A"
    )
    print("=" * 78)

    bedroom_count = int(
        (y_true == "Bedroom_A").sum()
    )

    print(
        f"Bedroom_A windows: "
        f"{bedroom_count}"
    )

    for name, column in columns.items():

        count = bedroom_as_bathroom_count(
            y_true,
            df[column]
        )

        if bedroom_count == 0:

            rate = None

        else:

            rate = (
                count
                / bedroom_count
            )

        print(
            f"  {name:<12} "
            f"{count} "
            f"({format_percent(rate).strip()})"
        )

    print()
    print("=" * 78)
    print(
        "TRACKER DELAY AFTER LABELED TRANSITIONS"
    )
    print("=" * 78)

    rf_delays = calculate_labeled_transition_delays(
        df,
        "rf_tracker_prediction",
    )

    lr_delays = calculate_labeled_transition_delays(
        df,
        "lr_tracker_prediction",
    )

    if len(rf_delays) == 0:

        print(
            "No labeled transitions in this session."
        )

    else:

        print()
        print(
            f"{'Transition':<35}"
            f"{'RF tracker':>14}"
            f"{'LR tracker':>14}"
        )

        for rf_row, lr_row in zip(
            rf_delays,
            lr_delays
        ):

            name = (
                f"{rf_row['from_state']} "
                f"-> {rf_row['to_state']}"
            )

            def delay_text(row):

                if not row["detected"]:

                    return "MISSED"

                return (
                    f"{row['delay_seconds']:.2f}s"
                )

            print(
                f"{name:<35}"
                f"{delay_text(rf_row):>14}"
                f"{delay_text(lr_row):>14}"
            )

    print()
    print("=" * 78)

    print(
        f"Comparison saved to: "
        f"{output_file}"
    )

    print("=" * 78)


# ============================================================
# MAIN
# ============================================================

async def run_replay(
    path,
    model_info,
    session_id=None,
    speed=1.0,
    model_id="random_forest",
):

    from dashboard.replay import iter_replay_rows, load_replay_frame

    global current_true_label
    global recording

    frame = load_replay_frame(
        path,
        session_id=session_id,
        model_id=model_id,
    )

    print()
    print("=" * 70)
    print("DASHBOARD REPLAY")
    print("=" * 70)
    print()
    print(f"Source CSV (read-only): {path}")
    print(f"Rows: {len(frame)}")
    if session_id:
        print(f"Session: {session_id}")
    print(f"Displayed model: {model_info.get('name', model_id)}")
    print()

    recording = True
    if dashboard_hub is not None:
        dashboard_hub.manual_override = False

    previous_elapsed = None

    for row in iter_replay_rows(frame):

        if not recording:
            break

        elapsed = row["elapsed_seconds"]
        if (
            previous_elapsed is not None
            and elapsed is not None
            and speed > 0
        ):
            delay = (elapsed - previous_elapsed) / speed
            if delay > 0:
                await asyncio.sleep(delay)
        previous_elapsed = elapsed

        if dashboard_hub is None or not dashboard_hub.manual_override:
            current_true_label = row["true_label"]

        await publish_dashboard(
            mode="replay",
            session_id=row["session_id"],
            elapsed_seconds=elapsed,
            waiting=False,
            history_ready=True,
            sensors=replay_sensor_status(row),
            raw_prediction=row["raw_prediction"],
            tracker_prediction=row["tracker_prediction"],
            scores=row["scores"],
            candidate_state=row["candidate_state"],
            candidate_count=row["candidate_count"],
            message="Replay",
            model=model_info,
        )

    print()
    print("Replay finished. Dashboard holds the last state.")

    if sys.stdin.isatty():
        print("Press q + ENTER to exit.")
        await command_listener()
    else:
        while recording:
            await asyncio.sleep(0.25)


def parse_args():

    registry = get_model_registry()
    model_ids = registry.available()

    parser = argparse.ArgumentParser(
        description=(
            "Live ESPectre room tracker. "
            "Use --ui for the local dashboard, "
            "--model to pick a live adapter, "
            "or --compare-models to run "
            "Random Forest and logistic "
            "regression on the same walk."
        )
    )

    parser.add_argument(
        "--compare-models",
        action="store_true",
        help=(
            "Train Random Forest and logistic "
            "regression on the same windows "
            "and compare them live."
        ),
    )

    parser.add_argument(
        "--bathroom-exit-confirmations",
        type=int,
        default=ROOM_SWITCH_CONFIRMATIONS,
        metavar="N",
        help=(
            "Consecutive qualifying windows "
            "required to leave Bathroom_A "
            "for Bedroom_A. Default: "
            f"{ROOM_SWITCH_CONFIRMATIONS}."
        ),
    )

    parser.add_argument(
        "--log-bathroom-crossing",
        action="store_true",
        help=(
            "Fit or load a frozen bathroom-"
            "crossing detector on existing "
            "labeled walks, then log its "
            "score next to RF Bathroom_A "
            "probability. Does not change "
            "tracker state."
        ),
    )

    parser.add_argument(
        "--model",
        default="random_forest",
        choices=model_ids,
        help=(
            "Live model adapter. Default: "
            "random_forest. Registered: "
            + ", ".join(model_ids)
        ),
    )

    parser.add_argument(
        "--ui",
        action="store_true",
        help=(
            "Serve a local dashboard at "
            "127.0.0.1. Sensor connections "
            "and inference stay in this "
            "process."
        ),
    )

    parser.add_argument(
        "--ui-port",
        type=int,
        default=DASHBOARD_PORT,
        metavar="PORT",
        help=(
            "Dashboard port. Default: "
            f"{DASHBOARD_PORT}."
        ),
    )

    parser.add_argument(
        "--replay",
        metavar="CSV",
        help=(
            "Drive the dashboard from an "
            "evaluation CSV without ESP32s. "
            "The source file is not modified."
        ),
    )

    parser.add_argument(
        "--replay-session",
        metavar="ID",
        help=(
            "Optional session_id to replay "
            "from the CSV."
        ),
    )

    parser.add_argument(
        "--replay-speed",
        type=float,
        default=1.0,
        metavar="N",
        help=(
            "Replay speed multiplier. "
            "0 plays every row immediately. "
            "Default: 1.0."
        ),
    )

    parser.add_argument(
        "--compare-bathroom-entry-boost",
        type=float,
        metavar="FACTOR",
        help=(
            "Run unmodified RF tracker vs a "
            "Bedroom_A bathroom-score boost "
            "on the same walk. FACTOR multiplies "
            "Bathroom_A only while the boosted "
            "tracker is in Bedroom_A."
        ),
    )

    args = parser.parse_args()

    if args.compare_bathroom_entry_boost is not None:
        try:
            args.compare_bathroom_entry_boost = (
                validate_boost_factor(
                    args.compare_bathroom_entry_boost
                )
            )
        except ValueError as exc:
            parser.error(str(exc))
        if args.compare_models:
            parser.error(
                "--compare-bathroom-entry-boost cannot be "
                "combined with --compare-models."
            )
        if args.model != "random_forest":
            parser.error(
                "--compare-bathroom-entry-boost requires "
                "the Random Forest adapter "
                "(not --model logistic_regression)."
            )
        if args.replay:
            parser.error(
                "--compare-bathroom-entry-boost cannot be "
                "combined with --replay."
            )

    return args


async def run_live_session(
    start_tracker
):

    global recording

    print()
    print("=" * 70)
    print("CONNECTING TO ESP32 DEVICES")
    print("=" * 70)

    print()

    device_tasks = []

    for device_name, hostname in (
        DEVICES.items()
    ):

        task = asyncio.create_task(
            monitor_device(
                device_name,
                hostname
            )
        )

        device_tasks.append(
            task
        )

    try:

        await wait_for_sensors()

        print(
            "Current sensor readings:"
        )

        for device_name in DEVICES:

            print(
                f"  {device_name}: "
                f"{latest_scores[device_name]:.3f}"
            )

        print()
        print("=" * 70)
        print("TEST INSTRUCTIONS")
        print("=" * 70)

        print()
        print(
            "Recommended test:"
        )

        print()
        print(
            "No_Movement"
        )

        print(
            "    -> Hallway"
        )

        print(
            "    -> Bedroom_A"
        )

        print(
            "    -> Bathroom_A"
        )

        print(
            "    -> Bedroom_A"
        )

        print(
            "    -> Hallway"
        )

        print(
            "    -> No_Movement"
        )

        print()
        print(
            "Stay in each location for about "
            "10 seconds."
        )

        print()
        print(
            "When you cross into a new location, "
            "enter its key and press ENTER."
        )

        print()
        print(
            "Try standing still for several seconds "
            "in at least Bedroom and Bathroom."
        )

        print()

        input(
            "Stay outside the tracked area "
            "(hallway and both rooms empty), "
            "then press ENTER to begin..."
        )

        recording = True

        tracker_task = asyncio.create_task(
            start_tracker()
        )

        command_task = asyncio.create_task(
            command_listener()
        )

        await command_task

        recording = False

        await tracker_task

    finally:

        for task in device_tasks:

            task.cancel()

        await asyncio.gather(
            *device_tasks,
            return_exceptions=True
        )


async def main(
    compare_models=False,
    bathroom_exit_confirmations=ROOM_SWITCH_CONFIRMATIONS,
    log_bathroom_crossing=False,
    model_id="random_forest",
    ui_enabled=False,
    ui_port=DASHBOARD_PORT,
    replay_path=None,
    replay_session=None,
    replay_speed=1.0,
    bathroom_entry_boost=None,
    boost_output_file=BOOST_COMPARISON_FILE,
):

    global current_true_label
    global recording
    global compare_models_enabled
    global dashboard_hub
    global active_model_id

    compare_models_enabled = (
        compare_models
    )
    active_model_id = model_id

    current_true_label = (
        "No_Movement"
    )

    session_id = (
        datetime.now().strftime(
            "%Y%m%d_%H%M%S"
        )
        + "_"
        + uuid.uuid4().hex[:6]
    )

    registry = get_model_registry()
    adapter = registry.get(model_id)
    model_info = adapter.describe()
    if replay_path:
        model_info["has_scores"] = True

    dashboard_server = None
    dashboard_task = None
    want_ui = ui_enabled or bool(replay_path)

    if want_ui:
        from dashboard.hub import DashboardHub
        from dashboard.server import dashboard_url, start_dashboard

        dashboard_hub = DashboardHub(
            model=model_info,
            mode="replay" if replay_path else "live",
        )
        dashboard_hub.label_handler = apply_manual_label
        dashboard_server, dashboard_task = await start_dashboard(
            dashboard_hub,
            host=DASHBOARD_HOST,
            port=ui_port,
        )
        url = dashboard_url(DASHBOARD_HOST, ui_port)
        print()
        print("=" * 70)
        print("DASHBOARD")
        print("=" * 70)
        print()
        print(f"Dashboard: {url}")
        print("Refresh reconnects to this process; it does not start another tracker.")
        print()
        initial_dashboard = {
            "mode": "replay" if replay_path else "live",
            "waiting": True,
            "history_ready": False,
            "message": (
                "Waiting for replay"
                if replay_path
                else "Waiting for tracker"
            ),
            "model": model_info,
            "sensors": (
                replay_sensor_status({})
                if replay_path
                else sensor_dashboard_status()
            ),
        }
        if bathroom_entry_boost is not None:
            initial_dashboard.update(
                boost_experiment_dashboard_fields(
                    bathroom_entry_boost,
                    "No_Movement",
                    "No_Movement",
                )
            )
        await publish_dashboard(**initial_dashboard)
        if replay_path:
            await asyncio.sleep(0.4)

    try:

        if replay_path:
            await run_replay(
                replay_path,
                model_info,
                session_id=replay_session,
                speed=replay_speed,
                model_id=model_id,
            )
            return

        frozen_detector = None
        crossing_module = None

        if log_bathroom_crossing:
            crossing_module = load_crossing_detector_module()
            frozen_detector = (
                crossing_module.fit_or_load_frozen_detector()
            )
            print_frozen_detector_info(frozen_detector)
            prepare_crossing_log_csv()

        if compare_models:

            rf_model, lr_model = (
                train_comparison_models()
            )

            prepare_comparison_csv()

            await run_live_session(
                lambda: run_comparison_tracker(
                    rf_model,
                    lr_model,
                    session_id,
                    bathroom_exit_confirmations=(
                        bathroom_exit_confirmations
                    ),
                    log_bathroom_crossing=(
                        log_bathroom_crossing
                    ),
                    frozen_detector=frozen_detector,
                    crossing_module=crossing_module,
                    ui_model_id=model_id,
                )
            )

            print_comparison_summary()

            return

        adapter.load()
        sklearn_model = adapter._model

        if bathroom_entry_boost is not None:
            prepare_boost_comparison_csv(path=boost_output_file)
            await run_live_session(
                lambda: run_tracker(
                    sklearn_model,
                    session_id,
                    bathroom_exit_confirmations=(
                        bathroom_exit_confirmations
                    ),
                    log_bathroom_crossing=(
                        log_bathroom_crossing
                    ),
                    frozen_detector=frozen_detector,
                    crossing_module=crossing_module,
                    adapter=adapter,
                    bathroom_entry_boost=bathroom_entry_boost,
                    boost_output_file=boost_output_file,
                )
            )
            if boost_comparison_rows:
                print_boost_summary(
                    pd.DataFrame(boost_comparison_rows),
                    bathroom_entry_boost,
                )
                print(
                    f"Boost comparison saved to: {boost_output_file}"
                )
            return

        prepare_csv()

        await run_live_session(
            lambda: run_tracker(
                sklearn_model,
                session_id,
                bathroom_exit_confirmations=(
                    bathroom_exit_confirmations
                ),
                log_bathroom_crossing=(
                    log_bathroom_crossing
                ),
                frozen_detector=frozen_detector,
                crossing_module=crossing_module,
                adapter=adapter,
            )
        )

        print_final_results()

    finally:

        recording = False
        if dashboard_server is not None:
            dashboard_server.should_exit = True
        if dashboard_task is not None:
            await dashboard_task


# ============================================================
# START
# ============================================================

if __name__ == "__main__":

    args = parse_args()

    try:

        asyncio.run(
            main(
                compare_models=(
                    args.compare_models
                ),
                bathroom_exit_confirmations=(
                    args.bathroom_exit_confirmations
                ),
                log_bathroom_crossing=(
                    args.log_bathroom_crossing
                ),
                model_id=args.model,
                ui_enabled=args.ui,
                ui_port=args.ui_port,
                replay_path=args.replay,
                replay_session=args.replay_session,
                replay_speed=args.replay_speed,
                bathroom_entry_boost=(
                    args.compare_bathroom_entry_boost
                ),
            )
        )

    except KeyboardInterrupt:

        recording = False

        print()
        print(
            "Tracker stopped."
        )

        if args.compare_models:

            print_comparison_summary()

        elif args.compare_bathroom_entry_boost is not None:
            if boost_comparison_rows:
                print_boost_summary(
                    pd.DataFrame(boost_comparison_rows),
                    args.compare_bathroom_entry_boost,
                )
                print(
                    "Boost comparison saved to: "
                    f"{BOOST_COMPARISON_FILE}"
                )

        else:

            print_final_results()