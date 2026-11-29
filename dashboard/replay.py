"""Read evaluation CSVs for dashboard replay. Never writes the source file."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from models.adapters import CANONICAL_LABELS

SCORE_KEYS = {
    "No_Movement": "prob_no_movement",
    "Hallway": "prob_hallway",
    "Bedroom_A": "prob_bedroom_a",
    "Bathroom_A": "prob_bathroom_a",
}

COMPARISON_PREFIX = {
    "random_forest": "rf",
    "logistic_regression": "lr",
}


def _optional(row, column, default=""):
    if column not in row.index:
        return default
    value = row[column]
    if pd.isna(value):
        return default
    return value


def _scores_from_row(row):
    scores = {}
    missing = 0
    for label, column in SCORE_KEYS.items():
        if column not in row.index:
            missing += 1
            continue
        value = row[column]
        if pd.isna(value):
            missing += 1
            continue
        scores[label] = float(value)
    if missing == len(SCORE_KEYS):
        return None
    return {label: float(scores.get(label, 0.0)) for label in CANONICAL_LABELS}


def _normalize_comparison(frame, model_id):
    prefix = COMPARISON_PREFIX.get(model_id)
    if prefix is None:
        raise ValueError(
            f"Comparison CSV replay needs --model random_forest or "
            f"logistic_regression, not {model_id!r}"
        )
    renamed = frame.rename(
        columns={
            f"{prefix}_raw_prediction": "raw_prediction",
            f"{prefix}_tracker_prediction": "tracker_prediction",
            f"{prefix}_prob_no_movement": "prob_no_movement",
            f"{prefix}_prob_hallway": "prob_hallway",
            f"{prefix}_prob_bedroom_a": "prob_bedroom_a",
            f"{prefix}_prob_bathroom_a": "prob_bathroom_a",
        }
    )
    return renamed


def load_replay_frame(path, session_id=None, model_id="random_forest"):
    source = Path(path)
    if not source.exists():
        raise FileNotFoundError(f"Replay CSV not found: {source}")

    frame = pd.read_csv(source)
    if "rf_tracker_prediction" in frame.columns:
        frame = _normalize_comparison(frame, model_id)

    required = {"true_label", "raw_prediction", "tracker_prediction"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(
            f"{source} is not a live evaluation or comparison CSV. "
            f"Missing columns: {sorted(missing)}"
        )

    if session_id:
        frame = frame[frame["session_id"].astype(str) == str(session_id)]
        if frame.empty:
            raise ValueError(
                f"No rows for session {session_id!r} in {source}"
            )

    return frame.reset_index(drop=True)


def iter_replay_rows(frame):
    for _, row in frame.iterrows():
        scores = _scores_from_row(row)
        yield {
            "session_id": str(_optional(row, "session_id")),
            "timestamp": str(_optional(row, "timestamp")),
            "elapsed_seconds": float(row["elapsed_seconds"])
            if "elapsed_seconds" in row.index and not pd.isna(row["elapsed_seconds"])
            else None,
            "esp32_1": float(row["esp32_1"]) if "esp32_1" in row.index else None,
            "esp32_2": float(row["esp32_2"]) if "esp32_2" in row.index else None,
            "esp32_3": float(row["esp32_3"]) if "esp32_3" in row.index else None,
            "true_label": str(row["true_label"]),
            "raw_prediction": str(row["raw_prediction"]),
            "tracker_prediction": str(row["tracker_prediction"]),
            "candidate_state": str(_optional(row, "candidate_state")) or None,
            "candidate_count": int(row["candidate_count"])
            if "candidate_count" in row.index and not pd.isna(row["candidate_count"])
            else 0,
            "scores": scores,
        }
