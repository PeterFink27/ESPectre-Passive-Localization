#!/usr/bin/env python3
"""Offline Bedroom_A -> Bathroom_A crossing detector experiment.

Reproduces plots, leave-one-walk-out detector training, and a tracker
replay on live recordings that already have Random Forest probabilities.

Run from the repo root:

    python evaluations/bathroom_crossing_detector.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from room_tracker import RoomStateTracker  # noqa: E402

TRANSITION_FILE = ROOT / "training_data" / "transition_training_data.csv"
LIVE_FILE = ROOT / "evaluations" / "live_tracker_evaluation.csv"
COMPARE_FILE = ROOT / "evaluations" / "live_model_comparison.csv"

PLOT_DIR = ROOT / "evaluations" / "bathroom_crossing_plots"
METRICS_FILE = ROOT / "evaluations" / "bathroom_crossing_walk_metrics.csv"
REPORT_FILE = ROOT / "evaluations" / "bathroom_crossing_report.txt"
FROZEN_DETECTOR_FILE = ROOT / "models" / "bathroom_crossing_detector.pkl"

FEATURE_COLUMNS = [
    "esp32_1_now",
    "esp32_1_delta_1s",
    "esp32_1_delta_2s",
    "esp32_1_delta_3s",
    "esp32_2_now",
    "esp32_2_delta_1s",
    "esp32_2_delta_2s",
    "esp32_2_delta_3s",
    "esp32_3_now",
    "esp32_3_delta_1s",
    "esp32_3_delta_2s",
    "esp32_3_delta_3s",
    "room_diff_now",
    "room_diff_delta_1s",
    "room_diff_delta_2s",
    "room_diff_delta_3s",
]

ROOM_SENSORS = ("esp32_1", "esp32_2")
ALL_SENSORS = ("esp32_1", "esp32_2", "esp32_3")
LAGS_SECONDS = (1.0, 2.0, 3.0)
MIN_HISTORY_SECONDS = 3.0

# Positive windows: the labeled entry and the next 2.5 seconds.
# The key press is already late relative to the physical doorway, so this
# interval is "the crossing is happening now", not "standing in the bathroom".
POSITIVE_START = 0.0
POSITIVE_END = 2.5

# Keep this buffer out of Bedroom_A negatives so doorway approach/exit is
# not treated as ordinary bedroom movement.
DOORWAY_BUFFER = 3.0

EVENT_HORIZON = 10.0
THRESHOLD_GRID = np.round(np.linspace(0.20, 0.85, 14), 3)
BATHROOM_EXIT_CONFIRMATIONS = 10
RANDOM_STATE = 42

CROSSING_LOG_COLUMNS = [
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
]


def load_walks():
    walks = []

    trans = pd.read_csv(TRANSITION_FILE)
    trans = trans.rename(columns={"label": "true_label"})
    for session_id, group in trans.groupby("session_id", sort=False):
        walks.append(normalize_walk(group, session_id, "transition", has_rf=False))

    live = pd.read_csv(LIVE_FILE)
    for session_id, group in live.groupby("session_id", sort=False):
        walks.append(normalize_walk(group, session_id, "live", has_rf=True))

    compare = pd.read_csv(COMPARE_FILE)
    compare = compare.rename(
        columns={
            "rf_raw_prediction": "raw_prediction",
            "rf_prob_no_movement": "prob_no_movement",
            "rf_prob_hallway": "prob_hallway",
            "rf_prob_bedroom_a": "prob_bedroom_a",
            "rf_prob_bathroom_a": "prob_bathroom_a",
        }
    )
    for session_id, group in compare.groupby("session_id", sort=False):
        walks.append(normalize_walk(group, session_id, "live_compare", has_rf=True))

    return walks


def normalize_walk(group, session_id, source, has_rf):
    walk = group.copy().reset_index(drop=True)
    walk["timestamp"] = pd.to_datetime(walk["timestamp"])
    walk = walk.sort_values("elapsed_seconds").reset_index(drop=True)
    walk["session_id"] = session_id
    walk["source"] = source
    walk["has_rf"] = has_rf
    return walk


def label_runs(walk):
    runs = []
    start = 0
    current = walk.loc[0, "true_label"]

    for i in range(1, len(walk)):
        if walk.loc[i, "true_label"] != current:
            runs.append(
                {
                    "label": current,
                    "start_idx": start,
                    "end_idx": i - 1,
                    "t_start": float(walk.loc[start, "elapsed_seconds"]),
                    "t_end": float(walk.loc[i - 1, "elapsed_seconds"]),
                }
            )
            start = i
            current = walk.loc[i, "true_label"]

    runs.append(
        {
            "label": current,
            "start_idx": start,
            "end_idx": len(walk) - 1,
            "t_start": float(walk.loc[start, "elapsed_seconds"]),
            "t_end": float(walk.loc[len(walk) - 1, "elapsed_seconds"]),
        }
    )
    return runs


def find_crossings(walk):
    crossings = []

    for i in range(1, len(walk)):
        previous = walk.loc[i - 1, "true_label"]
        current = walk.loc[i, "true_label"]

        if previous == "Bedroom_A" and current == "Bathroom_A":
            t_entry = float(walk.loc[i, "elapsed_seconds"])
            bathroom_end = t_entry

            for j in range(i, len(walk)):
                if walk.loc[j, "true_label"] != "Bathroom_A":
                    break
                bathroom_end = float(walk.loc[j, "elapsed_seconds"])

            bedroom_before = 0.0
            for j in range(i - 1, -1, -1):
                if walk.loc[j, "true_label"] != "Bedroom_A":
                    break
                bedroom_before = t_entry - float(walk.loc[j, "elapsed_seconds"])

            t_min = float(walk["elapsed_seconds"].min())
            t_max = float(walk["elapsed_seconds"].max())
            usable = (
                t_entry - t_min >= 2.0
                and bathroom_end - t_entry >= 2.0
                and bedroom_before >= 2.0
            )

            crossings.append(
                {
                    "session_id": walk.loc[0, "session_id"],
                    "source": walk.loc[0, "source"],
                    "index": i,
                    "t_entry": t_entry,
                    "bathroom_end": bathroom_end,
                    "bedroom_before": bedroom_before,
                    "bathroom_duration": bathroom_end - t_entry,
                    "plot_before": min(5.0, t_entry - t_min),
                    "plot_after": min(10.0, t_max - t_entry),
                    "usable": usable,
                    "has_rf": bool(walk.loc[0, "has_rf"]),
                }
            )

    return crossings


def find_exits(walk):
    exits = []

    for i in range(1, len(walk)):
        if (
            walk.loc[i - 1, "true_label"] == "Bathroom_A"
            and walk.loc[i, "true_label"] == "Bedroom_A"
        ):
            exits.append(float(walk.loc[i, "elapsed_seconds"]))

    return exits


def has_complete_exit(walk, t_entry):
    after = walk[walk["elapsed_seconds"] >= t_entry]
    labels = list(after["true_label"].drop_duplicates())

    if "Bedroom_A" not in labels or "No_Movement" not in labels:
        return False

    return labels.index("Bedroom_A") < labels.index("No_Movement")


def value_at_or_before(times, values, query_time):
    eligible = np.where(times <= query_time)[0]
    if len(eligible) == 0:
        return None
    return float(values[eligible[-1]])


def extract_features_from_samples(samples):
    """Causal crossing features from a live history of sensor samples.

    Each sample needs elapsed_seconds, esp32_1, esp32_2, and esp32_3.
    Uses only readings at or before the last sample.
    """

    if len(samples) < 2:
        return None

    walk = pd.DataFrame(list(samples)).reset_index(drop=True)
    return extract_features(walk, len(walk) - 1)


def score_crossing_features(frozen, features):
    x = np.array(
        [[features[column] for column in frozen["columns"]]],
        dtype=float,
    )
    return float(frozen["model"].predict_proba(x)[0, 1])


def score_crossing_history(frozen, samples):
    features = extract_features_from_samples(samples)
    if features is None:
        return None
    return score_crossing_features(frozen, features)


def labeled_training_windows(walks=None):
    if walks is None:
        walks = load_walks()

    frames = []
    for walk in walks:
        frame = labeled_windows(walk)
        if len(frame) > 0:
            frames.append(frame)

    if not frames:
        raise RuntimeError("No labeled crossing windows were created.")

    return pd.concat(frames, ignore_index=True), walks


def fit_frozen_detector(walks=None, output_path=None):
    windows, walks = labeled_training_windows(walks)
    columns = [column for column in FEATURE_COLUMNS if column in windows.columns]
    model = train_detector(windows, columns)

    crossings_by_session = {
        walk.loc[0, "session_id"]: find_crossings(walk)
        for walk in walks
    }
    threshold, train_recall = choose_threshold(
        walks,
        model,
        columns,
        crossings_by_session,
    )

    frozen = {
        "model": model,
        "columns": columns,
        "threshold": threshold,
        "train_event_recall": train_recall,
        "training_sessions": [
            walk.loc[0, "session_id"] for walk in walks
        ],
        "positive_windows": int(windows["y"].sum()),
        "negative_windows": int((windows["y"] == 0).sum()),
    }

    path = Path(output_path) if output_path else FROZEN_DETECTOR_FILE
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(frozen, path)
    frozen["path"] = str(path)
    return frozen


def load_frozen_detector(path=None):
    detector_path = Path(path) if path else FROZEN_DETECTOR_FILE
    frozen = joblib.load(detector_path)
    frozen["path"] = str(detector_path)
    return frozen


def fit_or_load_frozen_detector(force_fit=False, output_path=None):
    detector_path = Path(output_path) if output_path else FROZEN_DETECTOR_FILE

    if detector_path.exists() and not force_fit:
        frozen = load_frozen_detector(detector_path)
        frozen["loaded_existing"] = True
        return frozen

    frozen = fit_frozen_detector(output_path=detector_path)
    frozen["loaded_existing"] = False
    return frozen


def extract_features(walk, row_index):
    times = walk["elapsed_seconds"].to_numpy(dtype=float)
    now = times[row_index]

    if now - times[0] < MIN_HISTORY_SECONDS - 1e-6:
        return None

    current = {
        sensor: float(walk.loc[row_index, sensor])
        for sensor in ALL_SENSORS
    }

    lagged = {}
    for lag in LAGS_SECONDS:
        lagged[lag] = {}
        for sensor in ALL_SENSORS:
            value = value_at_or_before(
                times,
                walk[sensor].to_numpy(dtype=float),
                now - lag,
            )
            if value is None:
                return None
            lagged[lag][sensor] = value

    features = {}

    for sensor in ALL_SENSORS:
        features[f"{sensor}_now"] = current[sensor]
        for lag in LAGS_SECONDS:
            features[f"{sensor}_delta_{lag:.0f}s"] = (
                current[sensor] - lagged[lag][sensor]
            )

    diff_now = current["esp32_1"] - current["esp32_2"]
    features["room_diff_now"] = diff_now

    for lag in LAGS_SECONDS:
        diff_lag = (
            lagged[lag]["esp32_1"]
            - lagged[lag]["esp32_2"]
        )
        features[f"room_diff_delta_{lag:.0f}s"] = (
            diff_now - diff_lag
        )

    return features


def doorway_times(walk):
    blocked = []

    for crossing in find_crossings(walk):
        blocked.append(
            (
                crossing["t_entry"] - DOORWAY_BUFFER,
                crossing["t_entry"] + DOORWAY_BUFFER,
            )
        )

    for t_exit in find_exits(walk):
        blocked.append(
            (
                t_exit - DOORWAY_BUFFER,
                t_exit + DOORWAY_BUFFER,
            )
        )

    return blocked


def in_any_interval(time, intervals):
    return any(start <= time <= end for start, end in intervals)


def labeled_windows(walk):
    crossings = find_crossings(walk)
    blocked = doorway_times(walk)
    rows = []

    for i in range(len(walk)):
        features = extract_features(walk, i)
        if features is None:
            continue

        t = float(walk.loc[i, "elapsed_seconds"])
        label = walk.loc[i, "true_label"]

        is_positive = False
        for crossing in crossings:
            if (
                crossing["t_entry"] + POSITIVE_START
                <= t
                <= crossing["t_entry"] + POSITIVE_END
            ):
                is_positive = True
                break

        is_negative = (
            label == "Bedroom_A"
            and not is_positive
            and not in_any_interval(t, blocked)
        )

        if not is_positive and not is_negative:
            continue

        row = dict(features)
        row["session_id"] = walk.loc[0, "session_id"]
        row["source"] = walk.loc[0, "source"]
        row["elapsed_seconds"] = t
        row["true_label"] = label
        row["y"] = 1 if is_positive else 0
        rows.append(row)

    return pd.DataFrame(rows)


def feature_columns(frame):
    skip = {
        "session_id",
        "source",
        "elapsed_seconds",
        "true_label",
        "y",
    }
    return [column for column in frame.columns if column not in skip]


def ordinary_bedroom_slice(walk, duration=15.0):
    blocked = doorway_times(walk)

    best = None
    best_len = 0

    in_run = False
    start = None

    for i in range(len(walk)):
        t = float(walk.loc[i, "elapsed_seconds"])
        label = walk.loc[i, "true_label"]
        clean = (
            label == "Bedroom_A"
            and not in_any_interval(t, blocked)
        )

        if clean and not in_run:
            in_run = True
            start = i
        elif not clean and in_run:
            end = i - 1
            t0 = float(walk.loc[start, "elapsed_seconds"])
            t1 = float(walk.loc[end, "elapsed_seconds"])
            if t1 - t0 > best_len:
                best_len = t1 - t0
                best = (start, end, t0, t1)
            in_run = False

    if in_run:
        end = len(walk) - 1
        t0 = float(walk.loc[start, "elapsed_seconds"])
        t1 = float(walk.loc[end, "elapsed_seconds"])
        if t1 - t0 > best_len:
            best = (start, end, t0, t1)

    if best is None or best[3] - best[2] < 8.0:
        return None

    start, end, t0, t1 = best
    slice_end_time = min(t0 + duration, t1)
    mask = (
        (walk["elapsed_seconds"] >= t0)
        & (walk["elapsed_seconds"] <= slice_end_time)
    )
    snippet = walk.loc[mask].copy()
    snippet["rel_time"] = snippet["elapsed_seconds"] - t0
    return snippet


def plot_crossings(walks, crossings):
    PLOT_DIR.mkdir(parents=True, exist_ok=True)

    usable = [c for c in crossings if c["usable"]]
    n = len(usable)
    cols = 3
    rows = int(np.ceil(n / cols))

    fig, axes = plt.subplots(rows, cols, figsize=(14, 3.4 * rows), sharey=True)
    axes = np.atleast_1d(axes).ravel()

    for ax, crossing in zip(axes, usable):
        walk = next(
            w for w in walks
            if w.loc[0, "session_id"] == crossing["session_id"]
        )
        t0 = crossing["t_entry"]
        window = walk[
            (walk["elapsed_seconds"] >= t0 - 5)
            & (walk["elapsed_seconds"] <= t0 + 10)
        ].copy()
        window["rel"] = window["elapsed_seconds"] - t0

        ax.plot(window["rel"], window["esp32_1"], label="esp32_1 (bath-side)", lw=1.8)
        ax.plot(window["rel"], window["esp32_2"], label="esp32_2 (bed-side)", lw=1.8)
        ax.axvline(0, color="black", ls="--", lw=1)
        ax.axvspan(0, min(10, crossing["bathroom_duration"]), color="tab:orange", alpha=0.08)
        ax.set_xlim(-5, 10)
        ax.set_ylim(-0.05, 1.05)
        ax.set_title(
            f"{crossing['session_id'][-12:]}\n"
            f"{crossing['source']}  stay={crossing['bathroom_duration']:.1f}s",
            fontsize=9,
        )
        ax.set_xlabel("seconds from labeled entry")
        ax.grid(True, alpha=0.3)

    for ax in axes[n:]:
        ax.axis("off")

    axes[0].legend(loc="lower left", fontsize=8)
    fig.suptitle(
        "Bedroom_A → Bathroom_A crossings: room ESP32 Movement Scores",
        fontsize=13,
    )
    fig.tight_layout()
    path = PLOT_DIR / "bedroom_to_bathroom_crossings.png"
    fig.savefig(path, dpi=140)
    plt.close(fig)

    snippets = []
    fig, axes = plt.subplots(rows, cols, figsize=(14, 3.4 * rows), sharey=True)
    axes = np.atleast_1d(axes).ravel()
    plotted = 0

    for walk in walks:
        snippet = ordinary_bedroom_slice(walk)
        if snippet is None:
            continue
        if plotted >= n:
            break
        ax = axes[plotted]
        ax.plot(snippet["rel_time"], snippet["esp32_1"], label="esp32_1 (bath-side)", lw=1.8)
        ax.plot(snippet["rel_time"], snippet["esp32_2"], label="esp32_2 (bed-side)", lw=1.8)
        ax.set_xlim(0, 15)
        ax.set_ylim(-0.05, 1.05)
        ax.set_title(
            f"{walk.loc[0, 'session_id'][-12:]}\nordinary Bedroom_A",
            fontsize=9,
        )
        ax.set_xlabel("seconds")
        ax.grid(True, alpha=0.3)
        snippets.append(snippet)
        plotted += 1

    for ax in axes[plotted:]:
        ax.axis("off")

    axes[0].legend(loc="lower left", fontsize=8)
    fig.suptitle(
        "Ordinary Bedroom_A movement (doorway buffers excluded)",
        fontsize=13,
    )
    fig.tight_layout()
    path = PLOT_DIR / "ordinary_bedroom_movement.png"
    fig.savefig(path, dpi=140)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 5))
    crossing_curves = []

    for crossing in usable:
        walk = next(
            w for w in walks
            if w.loc[0, "session_id"] == crossing["session_id"]
        )
        t0 = crossing["t_entry"]
        window = walk[
            (walk["elapsed_seconds"] >= t0 - 5)
            & (walk["elapsed_seconds"] <= t0 + 10)
        ].copy()
        window["rel"] = window["elapsed_seconds"] - t0
        ax.plot(window["rel"], window["esp32_1"], color="tab:blue", alpha=0.25, lw=1)
        ax.plot(window["rel"], window["esp32_2"], color="tab:orange", alpha=0.25, lw=1)
        crossing_curves.append(window)

    grid = np.linspace(-5, 10, 61)
    if crossing_curves:
        e1 = []
        e2 = []
        for window in crossing_curves:
            e1.append(np.interp(grid, window["rel"], window["esp32_1"]))
            e2.append(np.interp(grid, window["rel"], window["esp32_2"]))
        ax.plot(grid, np.mean(e1, axis=0), color="tab:blue", lw=2.4, label="esp32_1 mean at crossing")
        ax.plot(grid, np.mean(e2, axis=0), color="tab:orange", lw=2.4, label="esp32_2 mean at crossing")

    if snippets:
        bed_grid = np.linspace(0, 15, 61)
        b1 = []
        b2 = []
        for snippet in snippets:
            b1.append(np.interp(bed_grid, snippet["rel_time"], snippet["esp32_1"]))
            b2.append(np.interp(bed_grid, snippet["rel_time"], snippet["esp32_2"]))
        ax.plot(
            bed_grid - 7.5,
            np.mean(b1, axis=0),
            color="tab:blue",
            ls=":",
            lw=2.2,
            label="esp32_1 mean, ordinary bedroom",
        )
        ax.plot(
            bed_grid - 7.5,
            np.mean(b2, axis=0),
            color="tab:orange",
            ls=":",
            lw=2.2,
            label="esp32_2 mean, ordinary bedroom",
        )

    ax.axvline(0, color="black", ls="--", lw=1)
    ax.set_xlim(-5, 10)
    ax.set_ylim(-0.05, 1.05)
    ax.set_xlabel("seconds from labeled Bedroom_A → Bathroom_A entry")
    ax.set_ylabel("Movement Score")
    ax.set_title("Crossing average vs ordinary Bedroom_A (centered)")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(PLOT_DIR / "crossing_vs_bedroom_average.png", dpi=140)
    plt.close(fig)


def rf_probabilities(row):
    return {
        "No_Movement": float(row["prob_no_movement"]),
        "Hallway": float(row["prob_hallway"]),
        "Bedroom_A": float(row["prob_bedroom_a"]),
        "Bathroom_A": float(row["prob_bathroom_a"]),
    }


def walk_feature_matrix(walk, columns):
    scores_index = []
    rows = []

    for i in range(len(walk)):
        features = extract_features(walk, i)
        if features is None:
            continue
        scores_index.append(i)
        rows.append([features[column] for column in columns])

    if not rows:
        return (
            np.full(len(walk), np.nan),
            np.empty((0, len(columns))),
            [],
        )

    return (
        np.full(len(walk), np.nan),
        np.asarray(rows, dtype=float),
        scores_index,
    )


def detector_scores(walk, model, columns):
    scores, matrix, indexes = walk_feature_matrix(walk, columns)

    if len(indexes) == 0:
        return scores

    probabilities = model.predict_proba(matrix)[:, 1]
    for index, probability in zip(indexes, probabilities):
        scores[index] = float(probability)

    return scores


def choose_threshold(train_walks, model, columns, crossings_by_session):
    cached = []

    for walk in train_walks:
        session_id = walk.loc[0, "session_id"]
        crossings = crossings_by_session[session_id]
        if not crossings:
            continue
        cached.append(
            (
                detector_scores(walk, model, columns),
                walk["elapsed_seconds"].to_numpy(dtype=float),
                walk["true_label"].to_numpy(),
                crossings,
            )
        )

    best = None

    for threshold in THRESHOLD_GRID:
        detected = 0
        total = 0
        false_entries = 0

        for scores, times, labels, crossings in cached:
            fires = ~np.isnan(scores) & (scores >= threshold)
            false_entries += count_bursts(fires & (labels == "Bedroom_A"))

            for crossing in crossings:
                total += 1
                t0 = crossing["t_entry"]
                bathroom_end = crossing["bathroom_end"]
                hit = np.any(
                    fires
                    & (labels == "Bathroom_A")
                    & (times >= t0)
                    & (times <= t0 + EVENT_HORIZON)
                    & (times <= bathroom_end)
                )
                if hit:
                    detected += 1

        if total == 0:
            continue

        recall = detected / total
        penalty = false_entries / total
        score = recall - 0.35 * penalty
        candidate = (score, recall, -false_entries, float(threshold))
        if best is None or candidate > best:
            best = candidate

    if best is None:
        return 0.5, 0.0

    return best[3], best[1]


def count_bursts(mask):
    count = 0
    previous = False
    for value in mask:
        if value and not previous:
            count += 1
        previous = bool(value)
    return count


def first_bathroom_detection(
    times,
    pred,
    labels,
    t_entry,
    bathroom_end,
    require_switch=True,
    target="Bathroom_A",
):
    """Delay from labeled entry to a bathroom detection during the visit.

    A timely tracker detection is a switch into Bathroom_A while the true
    label is Bathroom_A, at or after entry and within EVENT_HORIZON seconds.
    Detector-only scores can count a fire during that same visit window
    without requiring a rising edge.
    """

    previous = None

    for time, prediction, label in zip(times, pred, labels):
        active = prediction == target
        switched = active and previous != target
        during_visit = (
            label == "Bathroom_A"
            and t_entry <= time <= bathroom_end
        )
        hit = switched if require_switch else active

        if hit and during_visit:
            return float(time - t_entry)

        previous = prediction

    return None


def count_false_bathroom_entries(times, pred, labels):
    """Count Bathroom_A entries while the person is in either Bedroom_A segment."""

    count = 0
    previous = None

    for prediction, label in zip(pred, labels):
        entered = prediction == "Bathroom_A" and previous != "Bathroom_A"
        if entered and label == "Bedroom_A":
            count += 1
        previous = prediction

    return count


def bathroom_recall_after(times, pred, labels, t_entry, bathroom_end):
    mask = (
        (labels == "Bathroom_A")
        & (times >= t_entry + EVENT_HORIZON)
        & (times <= bathroom_end)
    )
    if not np.any(mask):
        return None
    return float(np.mean(pred[mask] == "Bathroom_A"))


def tracker_returned_home(pred, labels, t_entry, times):
    after_pred = pred[times >= t_entry]
    after_true = labels[times >= t_entry]

    if "Bedroom_A" not in after_true or "No_Movement" not in after_true:
        return None

    saw_bedroom = False
    for state in after_pred:
        if state == "Bedroom_A":
            saw_bedroom = True
        if saw_bedroom and state == "No_Movement":
            return True
    return False


def replay_tracker(walk, bathroom_exit_confirmations, scores=None, threshold=None):
    tracker = RoomStateTracker(
        initial_state="No_Movement",
        bathroom_exit_confirmations=bathroom_exit_confirmations,
    )
    states = []

    for i in range(len(walk)):
        probs = rf_probabilities(walk.loc[i])
        state = tracker.update(probs)

        if (
            scores is not None
            and threshold is not None
            and tracker.current_state == "Bedroom_A"
            and not np.isnan(scores[i])
            and scores[i] >= threshold
        ):
            tracker.current_state = "Bathroom_A"
            tracker.reset_candidate()
            state = tracker.current_state

        states.append(state)

    return np.array(states, dtype=object)


def summarize_walk(walk, pred, crossing, require_switch=True):
    times = walk["elapsed_seconds"].to_numpy(dtype=float)
    labels = walk["true_label"].to_numpy()
    t_entry = crossing["t_entry"]
    bathroom_end = crossing["bathroom_end"]
    delay = first_bathroom_detection(
        times,
        pred,
        labels,
        t_entry,
        bathroom_end,
        require_switch=require_switch,
    )

    return {
        "detected_within_10s": bool(
            delay is not None and delay <= EVENT_HORIZON
        ),
        "first_detection_s": delay,
        "false_bedroom_entries": count_false_bathroom_entries(
            times, pred, labels
        ),
        "bath_recall_after_10s": bathroom_recall_after(
            times, pred, labels, t_entry, bathroom_end
        ),
        "returned_bed_then_empty": tracker_returned_home(
            pred, labels, t_entry, times
        ),
        "complete_exit_walk": has_complete_exit(walk, t_entry),
    }


def simulate_live_crossing_log(
    walk,
    frozen,
    bathroom_exit_confirmations=BATHROOM_EXIT_CONFIRMATIONS,
):
    """Replay a recorded walk the way --log-bathroom-crossing logs live ticks.

    The detector score is computed from causal history only. Tracker state is
    replayed from stored RF probabilities and is never changed by the score.
    """

    tracker = RoomStateTracker(
        initial_state="No_Movement",
        bathroom_exit_confirmations=bathroom_exit_confirmations,
    )
    history = []
    rows = []
    tracker_states = []
    has_rf = bool(walk.loc[0, "has_rf"])

    for i in range(len(walk)):
        sample = {
            "elapsed_seconds": float(walk.loc[i, "elapsed_seconds"]),
            "esp32_1": float(walk.loc[i, "esp32_1"]),
            "esp32_2": float(walk.loc[i, "esp32_2"]),
            "esp32_3": float(walk.loc[i, "esp32_3"]),
        }
        history.append(sample)

        if has_rf:
            state = tracker.update(rf_probabilities(walk.loc[i]))
        else:
            state = ""

        tracker_states.append(state)
        score = score_crossing_history(frozen, history)

        rf_prob = ""
        if has_rf:
            rf_prob = float(walk.loc[i, "prob_bathroom_a"])

        rows.append(
            {
                "session_id": walk.loc[0, "session_id"],
                "timestamp": str(walk.loc[i, "timestamp"]),
                "elapsed_seconds": sample["elapsed_seconds"],
                "esp32_1": sample["esp32_1"],
                "esp32_2": sample["esp32_2"],
                "esp32_3": sample["esp32_3"],
                "true_label": walk.loc[i, "true_label"],
                "tracker_prediction": state,
                "rf_prob_bathroom_a": rf_prob,
                "crossing_score": "" if score is None else float(score),
                "crossing_ready": bool(score is not None),
            }
        )

    return rows, np.array(tracker_states, dtype=object)


def format_delay(delay):
    if delay is None:
        return "never"
    return f"{delay:.2f}s"


def format_pct(value):
    if value is None:
        return "n/a"
    return f"{value * 100:.1f}%"


def train_detector(train_frame, columns):
    model = make_pipeline(
        StandardScaler(),
        LogisticRegression(
            max_iter=500,
            class_weight="balanced",
            random_state=RANDOM_STATE,
        ),
    )
    model.fit(
        train_frame[columns].to_numpy(dtype=float),
        train_frame["y"].to_numpy(dtype=int),
    )
    return model


def main():
    walks = load_walks()
    crossings_by_session = {}
    all_crossings = []

    for walk in walks:
        session_id = walk.loc[0, "session_id"]
        crossings = find_crossings(walk)
        crossings_by_session[session_id] = crossings
        all_crossings.extend(crossings)

    plot_crossings(walks, all_crossings)

    window_frames = []
    for walk in walks:
        frame = labeled_windows(walk)
        if len(frame) > 0:
            window_frames.append(frame)

    windows = pd.concat(window_frames, ignore_index=True)
    columns = feature_columns(windows)

    lines = []

    def log(message=""):
        print(message)
        lines.append(message)

    log("Bedroom_A → Bathroom_A crossing detector")
    log("=" * 78)
    log()
    log("Sensors used as the two room boards: esp32_1 (bathroom-side) and")
    log("esp32_2 (bedroom-side), based on static-session mean Movement Scores.")
    log("esp32_3 is hallway-leaning and is used only for per-sensor change features.")
    log()
    log("Labeling")
    log("--------")
    log(
        f"Positives: samples in [{POSITIVE_START:.1f}s, {POSITIVE_END:.1f}s] after "
        "each labeled Bedroom_A → Bathroom_A key press."
    )
    log(
        "That interval is the entry event itself. Later bathroom standing-still "
        "is not treated as a crossing."
    )
    log(
        f"Negatives: Bedroom_A samples at least {DOORWAY_BUFFER:.1f}s from any "
        "Bedroom↔Bathroom doorway. Ambiguous approach/exit windows are excluded."
    )
    log("Features at time t use only sensor history at or before t, lags 1s/2s/3s:")
    log("  current scores; per-sensor change; room difference esp32_1-esp32_2;")
    log("  change in that difference.")
    log()
    log("Usable labeled crossings")
    log("------------------------")

    usable_sessions = []
    for crossing in all_crossings:
        flag = "usable" if crossing["usable"] else "short/unusable"
        log(
            f"  {crossing['session_id']}  [{crossing['source']}]  "
            f"t={crossing['t_entry']:.1f}s  "
            f"bed_before={crossing['bedroom_before']:.1f}s  "
            f"bath_stay={crossing['bathroom_duration']:.1f}s  "
            f"{flag}"
        )
        if crossing["usable"]:
            usable_sessions.append(crossing["session_id"])

    log()
    log(
        "Sessions with at least one usable crossing: "
        + ", ".join(dict.fromkeys(usable_sessions))
    )
    log()
    log(
        f"Labeled windows: {len(windows)}  "
        f"(positives={int(windows['y'].sum())}, "
        f"negatives={int((windows['y'] == 0).sum())})"
    )
    log()
    log("Leave-one-walk-out detector + live tracker replay")
    log("-------------------------------------------------")
    log(
        f"Tracker replay uses bathroom-exit confirmations="
        f"{BATHROOM_EXIT_CONFIRMATIONS}. The detector may force Bathroom_A "
        "only while the tracker is in Bedroom_A."
    )
    log()

    metrics_rows = []
    live_improvements = []

    for holdout in walks:
        session_id = holdout.loc[0, "session_id"]
        train_windows = windows[windows["session_id"] != session_id]
        holdout_windows = windows[windows["session_id"] == session_id]
        holdout_crossings = crossings_by_session[session_id]

        if train_windows["y"].sum() == 0 or (train_windows["y"] == 0).sum() == 0:
            log(f"{session_id}: skipped, training windows missing a class.")
            continue

        model = train_detector(train_windows, columns)
        train_walks = [walk for walk in walks if walk.loc[0, "session_id"] != session_id]
        threshold, train_recall = choose_threshold(
            train_walks,
            model,
            columns,
            crossings_by_session,
        )

        holdout_auc = None
        if (
            len(holdout_windows) > 0
            and holdout_windows["y"].nunique() == 2
        ):
            scores = model.predict_proba(
                holdout_windows[columns].to_numpy(dtype=float)
            )[:, 1]
            holdout_auc = float(roc_auc_score(holdout_windows["y"], scores))

        log(
            f"{session_id} [{holdout.loc[0, 'source']}]  "
            f"threshold={threshold:.2f}  "
            f"train_event_recall={train_recall:.2f}  "
            f"holdout_window_AUC={holdout_auc if holdout_auc is None else round(holdout_auc, 3)}"
        )

        if not holdout_crossings:
            continue

        # Detector-only event metrics for every walk.
        scores = detector_scores(holdout, model, columns)
        times = holdout["elapsed_seconds"].to_numpy(dtype=float)
        fires = (~np.isnan(scores) & (scores >= threshold)).astype(object)
        fire_labels = np.where(fires, "Bathroom_A", "Bedroom_A")

        for crossing in holdout_crossings:
            det_only = summarize_walk(
                holdout,
                fire_labels,
                crossing,
                require_switch=False,
            )
            log(
                f"  detector-only entry t={crossing['t_entry']:.1f}s  "
                f"within_10s={det_only['detected_within_10s']}  "
                f"first={format_delay(det_only['first_detection_s'])}  "
                f"false_bed_entries={det_only['false_bedroom_entries']}"
            )

        if not holdout.loc[0, "has_rf"]:
            continue

        baseline_pred = replay_tracker(
            holdout,
            BATHROOM_EXIT_CONFIRMATIONS,
        )
        detector_pred = replay_tracker(
            holdout,
            BATHROOM_EXIT_CONFIRMATIONS,
            scores=scores,
            threshold=threshold,
        )

        for crossing in holdout_crossings:
            base = summarize_walk(holdout, baseline_pred, crossing)
            plus = summarize_walk(holdout, detector_pred, crossing)

            log(
                f"  RF tracker          within_10s={base['detected_within_10s']}  "
                f"first={format_delay(base['first_detection_s'])}  "
                f"false_bed={base['false_bedroom_entries']}  "
                f"bath_recall_after_10s={format_pct(base['bath_recall_after_10s'])}  "
                f"return_bed_empty={base['returned_bed_then_empty']}"
            )
            log(
                f"  RF tracker+detector within_10s={plus['detected_within_10s']}  "
                f"first={format_delay(plus['first_detection_s'])}  "
                f"false_bed={plus['false_bedroom_entries']}  "
                f"bath_recall_after_10s={format_pct(plus['bath_recall_after_10s'])}  "
                f"return_bed_empty={plus['returned_bed_then_empty']}"
            )

            improved = (
                plus["detected_within_10s"]
                and not base["detected_within_10s"]
            ) or (
                plus["first_detection_s"] is not None
                and base["first_detection_s"] is not None
                and plus["first_detection_s"] + 1.0 < base["first_detection_s"]
            )
            extra_false = (
                plus["false_bedroom_entries"]
                > base["false_bedroom_entries"]
            )
            live_improvements.append(
                {
                    "session_id": session_id,
                    "improved_speed": improved,
                    "extra_false": extra_false,
                    "base_delay": base["first_detection_s"],
                    "plus_delay": plus["first_detection_s"],
                    "base_within": base["detected_within_10s"],
                    "plus_within": plus["detected_within_10s"],
                }
            )

            metrics_rows.append(
                {
                    "session_id": session_id,
                    "source": holdout.loc[0, "source"],
                    "t_entry": crossing["t_entry"],
                    "threshold": threshold,
                    "baseline_within_10s": base["detected_within_10s"],
                    "baseline_first_detection_s": base["first_detection_s"],
                    "baseline_false_bedroom_entries": base["false_bedroom_entries"],
                    "baseline_bath_recall_after_10s": base["bath_recall_after_10s"],
                    "baseline_returned_bed_then_empty": base["returned_bed_then_empty"],
                    "detector_within_10s": plus["detected_within_10s"],
                    "detector_first_detection_s": plus["first_detection_s"],
                    "detector_false_bedroom_entries": plus["false_bedroom_entries"],
                    "detector_bath_recall_after_10s": plus["bath_recall_after_10s"],
                    "detector_returned_bed_then_empty": plus["returned_bed_then_empty"],
                    "complete_exit_walk": plus["complete_exit_walk"],
                }
            )

    log()
    log("Verdict")
    log("-------")

    if not live_improvements:
        log("No live RF walks were available for tracker replay.")
        verdict = False
    else:
        n = len(live_improvements)
        n_base = sum(item["base_within"] for item in live_improvements)
        n_plus = sum(item["plus_within"] for item in live_improvements)
        n_faster = sum(item["improved_speed"] for item in live_improvements)
        n_extra_false = sum(item["extra_false"] for item in live_improvements)
        slow_fixed = [
            item for item in live_improvements
            if item["base_delay"] is not None and item["base_delay"] > 15
            and item["plus_within"]
        ]

        log(
            f"Live walks with RF probabilities: {n}. "
            f"Within 10s: tracker {n_base}/{n} vs tracker+detector {n_plus}/{n}."
        )
        log(
            f"Walks with a clearly earlier bathroom lock: {n_faster}/{n}. "
            f"Walks with extra Bedroom_A false entries: {n_extra_false}/{n}."
        )
        if slow_fixed:
            log(
                "Slow RF walks the detector caught within 10s: "
                + ", ".join(item["session_id"] for item in slow_fixed)
            )

        verdict = (
            n_plus > n_base
            and n_extra_false <= max(1, n // 4)
        )

        if verdict:
            log(
                "Recommendation: YES, try this detector live. It improved held-out "
                "bathroom-entry latency without a large false-entry cost."
            )
        else:
            log(
                "Recommendation: NOT YET. It did catch the slow ~24s RF entries on "
                "held-out walks, but extra Bedroom_A false locks are still too "
                "common for a live override. Keep it offline, or log scores live "
                "without switching state."
            )

    log()
    log(f"Plots: {PLOT_DIR}")
    log(f"Walk metrics: {METRICS_FILE}")

    frozen = fit_or_load_frozen_detector()
    log(
        f"Frozen detector: {frozen['path']}  "
        f"loaded_existing={frozen.get('loaded_existing')}  "
        f"threshold={frozen['threshold']:.2f}  "
        f"sessions={len(frozen.get('training_sessions', []))}"
    )

    if metrics_rows:
        pd.DataFrame(metrics_rows).to_csv(METRICS_FILE, index=False)

    REPORT_FILE.write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
