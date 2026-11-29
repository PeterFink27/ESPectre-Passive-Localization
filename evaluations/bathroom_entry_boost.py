"""Bathroom-entry score boost as a tracker experiment.

The Random Forest is unchanged. Two RoomStateTracker instances see the
same raw scores; the experimental one may reweight Bathroom_A only while
it is in Bedroom_A.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

CANONICAL_LABELS = (
    "No_Movement",
    "Hallway",
    "Bedroom_A",
    "Bathroom_A",
)

EVENT_HORIZON = 10.0
SAMPLE_INTERVAL = 0.5

BOOST_COMPARISON_COLUMNS = [
    "session_id",
    "timestamp",
    "elapsed_seconds",
    "esp32_1",
    "esp32_2",
    "esp32_3",
    "true_label",
    "boost_factor",
    "raw_prediction",
    "prob_no_movement",
    "prob_hallway",
    "prob_bedroom_a",
    "prob_bathroom_a",
    "baseline_tracker_prediction",
    "boosted_tracker_prediction",
    "baseline_candidate_state",
    "baseline_candidate_count",
    "boosted_candidate_state",
    "boosted_candidate_count",
]


def validate_boost_factor(factor):
    try:
        value = float(factor)
    except (TypeError, ValueError) as exc:
        raise ValueError("Bathroom-entry boost factor must be a number.") from exc
    if not math.isfinite(value) or value <= 0:
        raise ValueError(
            "Bathroom-entry boost factor must be a finite number greater than 0."
        )
    return value


def copy_scores(scores):
    return {
        label: float(scores.get(label, 0.0))
        for label in CANONICAL_LABELS
    }


def boosted_bathroom_scores(scores, current_state, factor):
    """Scores for the experimental tracker. Never mutates ``scores``.

    Boost applies only while that tracker is in Bedroom_A. Bathroom_A is
    multiplied by ``factor``. If it becomes the argmax class, the adjusted
    vector is normalized to sum to 1. Otherwise the original scores are
    returned. Factor 1.0 is an identity.
    """

    original = copy_scores(scores)
    factor = float(factor)

    if current_state != "Bedroom_A" or factor == 1.0:
        return original

    adjusted = dict(original)
    adjusted["Bathroom_A"] = original["Bathroom_A"] * factor

    if max(adjusted, key=adjusted.get) != "Bathroom_A":
        return original

    total = sum(adjusted.values())
    if total <= 0:
        return original

    return {label: value / total for label, value in adjusted.items()}


def label_runs(labels, times):
    runs = []
    if len(labels) == 0:
        return runs

    start = 0
    current = labels[0]
    for i in range(1, len(labels)):
        if labels[i] != current:
            runs.append(
                {
                    "label": current,
                    "start_idx": start,
                    "end_idx": i - 1,
                    "t_start": float(times[start]),
                    "t_end": float(times[i - 1]),
                }
            )
            start = i
            current = labels[i]
    runs.append(
        {
            "label": current,
            "start_idx": start,
            "end_idx": len(labels) - 1,
            "t_start": float(times[start]),
            "t_end": float(times[-1]),
        }
    )
    return runs


def first_bathroom_visit(labels, times):
    for i in range(1, len(labels)):
        if labels[i - 1] == "Bedroom_A" and labels[i] == "Bathroom_A":
            t_entry = float(times[i])
            t_end = t_entry
            for j in range(i, len(labels)):
                if labels[j] != "Bathroom_A":
                    break
                t_end = float(times[j])
            return t_entry, t_end
    return None, None


def first_switch_during(times, pred, labels, target, t_start, t_end):
    previous = None
    for time, prediction, label in zip(times, pred, labels):
        switched = prediction == target and previous != target
        during = t_start <= time <= t_end and label == target
        if switched and during:
            return float(time - t_start)
        previous = prediction
    return None


def already_or_switch_delay(times, pred, labels, target, t_start, t_end):
    """Delay until tracker is ``target`` during a labeled visit.

    0 if it is already there at the first sample of the visit.
    """

    in_visit = False
    previous = None
    for time, prediction, label in zip(times, pred, labels):
        during = label == target and t_start <= time <= t_end
        if during and not in_visit:
            if prediction == target:
                return 0.0
            in_visit = True
        if during:
            switched = prediction == target and previous != target
            if switched:
                return float(time - t_start)
        elif in_visit:
            break
        previous = prediction
    return None


def bathroom_recall_after(times, pred, labels, t_entry, bathroom_end):
    mask = (
        (labels == "Bathroom_A")
        & (times >= t_entry + EVENT_HORIZON)
        & (times <= bathroom_end)
    )
    if not np.any(mask):
        return None
    return float(np.mean(pred[mask] == "Bathroom_A"))


def false_bathroom_stats(times, pred, labels):
    switches = 0
    previous = None
    false_time = 0.0

    for i, (prediction, label) in enumerate(zip(pred, labels)):
        entered = prediction == "Bathroom_A" and previous != "Bathroom_A"
        if entered and label == "Bedroom_A":
            switches += 1
        if prediction == "Bathroom_A" and label == "Bedroom_A":
            if i + 1 < len(times):
                false_time += max(0.0, float(times[i + 1] - times[i]))
            else:
                false_time += SAMPLE_INTERVAL
        previous = prediction

    return switches, false_time


def return_outside_delay(times, pred, labels):
    runs = label_runs(labels, times)
    if not runs:
        return None

    start = 0
    if runs[0]["label"] == "No_Movement":
        start = 1

    for run in runs[start:]:
        if run["label"] != "No_Movement":
            continue
        return already_or_switch_delay(
            times,
            pred,
            labels,
            "No_Movement",
            run["t_start"],
            run["t_end"],
        )
    return None


def summarize_tracker(times, pred, labels):
    t_entry, bathroom_end = first_bathroom_visit(labels, times)
    false_switches, false_time = false_bathroom_stats(times, pred, labels)

    first_bath = None
    recall = None
    if t_entry is not None:
        first_bath = first_switch_during(
            times, pred, labels, "Bathroom_A", t_entry, bathroom_end
        )
        recall = bathroom_recall_after(
            times, pred, labels, t_entry, bathroom_end
        )

    return {
        "accuracy": float(np.mean(pred == labels)) if len(labels) else None,
        "first_bathroom_switch_s": first_bath,
        "bath_recall_after_10s": recall,
        "false_bathroom_switches": false_switches,
        "false_bathroom_time_s": false_time,
        "outside_settle_s": return_outside_delay(times, pred, labels),
        "t_entry": t_entry,
        "bathroom_end": bathroom_end,
    }


def summarize_boost_frame(frame):
    times = frame["elapsed_seconds"].to_numpy(dtype=float)
    labels = frame["true_label"].to_numpy()
    return {
        "baseline": summarize_tracker(
            times,
            frame["baseline_tracker_prediction"].to_numpy(),
            labels,
        ),
        "boosted": summarize_tracker(
            times,
            frame["boosted_tracker_prediction"].to_numpy(),
            labels,
        ),
        "raw": summarize_tracker(
            times,
            frame["raw_prediction"].to_numpy(),
            labels,
        ),
    }


def format_seconds(value):
    if value is None:
        return "never"
    return f"{value:.2f}s"


def format_pct(value):
    if value is None:
        return "n/a"
    return f"{value * 100:.1f}%"


def print_boost_summary(frame, factor):
    stats = summarize_boost_frame(frame)
    print()
    print("=" * 70)
    print("BATHROOM-ENTRY BOOST COMPARISON")
    print("=" * 70)
    print()
    print(f"Factor: {factor}")
    print(f"Windows: {len(frame)}")
    if len(frame):
        print(f"Duration: {frame['elapsed_seconds'].max():.1f} seconds")
    print()

    rows = [
        ("Raw RF", stats["raw"]),
        ("Baseline RF tracker", stats["baseline"]),
        ("Boosted RF tracker", stats["boosted"]),
    ]
    for name, item in rows:
        print(f"{name}:")
        acc = item["accuracy"]
        print(f"  Overall accuracy: {format_pct(acc)}")
        print(
            "  First Bathroom_A switch during visit: "
            f"{format_seconds(item['first_bathroom_switch_s'])}"
        )
        print(
            "  Bathroom_A recall after 10s: "
            f"{format_pct(item['bath_recall_after_10s'])}"
        )
        print(
            "  False Bathroom_A switches in Bedroom_A: "
            f"{item['false_bathroom_switches']}"
        )
        print(
            "  Time falsely in Bathroom_A while Bedroom_A: "
            f"{item['false_bathroom_time_s']:.2f}s"
        )
        print(
            "  Time to settle back to Outside: "
            f"{format_seconds(item['outside_settle_s'])}"
        )
        print()
