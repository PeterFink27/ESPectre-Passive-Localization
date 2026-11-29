#!/usr/bin/env python3
"""Offline checks for the bathroom-entry boost tracker experiment."""

from __future__ import annotations

import csv
import inspect
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from evaluations.bathroom_entry_boost import (  # noqa: E402
    BOOST_COMPARISON_COLUMNS,
    boosted_bathroom_scores,
    copy_scores,
    print_boost_summary,
    summarize_boost_frame,
    validate_boost_factor,
)
from dashboard.replay import load_replay_frame  # noqa: E402
import pandas as pd  # noqa: E402
import room_tracker  # noqa: E402
from room_tracker import RoomStateTracker  # noqa: E402


LIVE_EVAL = ROOT / "evaluations" / "live_tracker_evaluation.csv"
COMPARE_EVAL = ROOT / "evaluations" / "live_model_comparison.csv"
CROSSING_LOG = ROOT / "evaluations" / "bathroom_crossing_live_log.csv"
TRAINING = ROOT / "training_data" / "apartment_training_data.csv"

PRESERVED_PATHS = [
    LIVE_EVAL,
    COMPARE_EVAL,
    CROSSING_LOG,
    TRAINING,
    ROOT / "models" / "room_random_forest.pkl",
    ROOT / "models" / "room_windowed_random_forest.pkl",
    ROOT / "models" / "bathroom_crossing_detector.pkl",
]

LIVE_COLUMNS = [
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
]


def scores(**kwargs):
    values = {
        "No_Movement": 0.05,
        "Hallway": 0.05,
        "Bedroom_A": 0.50,
        "Bathroom_A": 0.40,
    }
    values.update(kwargs)
    return values


def parse_cli(argv):
    with mock.patch.object(sys, "argv", ["room_tracker.py", *argv]):
        return room_tracker.parse_args()


def parse_cli_error(argv):
    with mock.patch.object(sys, "argv", ["room_tracker.py", *argv]):
        with unittest.TestCase().assertRaises(SystemExit) as ctx:
            room_tracker.parse_args()
    return ctx.exception


def dual_update(baseline, boosted, raw, factor):
    snapshot = dict(raw)
    baseline_state_before = baseline.current_state
    baseline_pred = baseline.update(raw)
    boosted_input = boosted_bathroom_scores(
        raw,
        boosted.current_state,
        factor,
    )
    boosted_pred = boosted.update(boosted_input)
    return snapshot, baseline_state_before, baseline_pred, boosted_input, boosted_pred


class ValidateFactorTests(unittest.TestCase):
    def test_accepts_positive_finite_values(self):
        self.assertEqual(validate_boost_factor("1"), 1.0)
        self.assertEqual(validate_boost_factor(2.5), 2.5)

    def test_rejects_invalid_factors(self):
        for value in (0, -1, float("nan"), float("inf"), "abc"):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    validate_boost_factor(value)


class BoostScoreTests(unittest.TestCase):
    def test_never_mutates_original_dictionary(self):
        raw = scores()
        original_id = id(raw)
        snapshot = dict(raw)
        result = boosted_bathroom_scores(raw, "Bedroom_A", 3.0)
        self.assertEqual(raw, snapshot)
        self.assertEqual(id(raw), original_id)
        self.assertIsNot(result, raw)

    def test_factor_one_is_identity_copy(self):
        raw = scores(Bathroom_A=0.70, Bedroom_A=0.20)
        result = boosted_bathroom_scores(raw, "Bedroom_A", 1.0)
        self.assertEqual(result, copy_scores(raw))
        self.assertIsNot(result, raw)

    def test_boost_only_applies_in_bedroom(self):
        raw = scores(Bedroom_A=0.50, Bathroom_A=0.40)
        for state in ("No_Movement", "Hallway", "Bathroom_A"):
            result = boosted_bathroom_scores(raw, state, 10.0)
            self.assertEqual(result, copy_scores(raw), state)

    def test_passes_original_when_bathroom_is_not_argmax(self):
        raw = scores(Bedroom_A=0.60, Bathroom_A=0.20)
        result = boosted_bathroom_scores(raw, "Bedroom_A", 1.5)
        self.assertEqual(result, copy_scores(raw))

    def test_normalizes_when_bathroom_becomes_argmax(self):
        raw = scores(Bedroom_A=0.50, Bathroom_A=0.40)
        result = boosted_bathroom_scores(raw, "Bedroom_A", 2.0)
        self.assertIsNot(result, raw)
        self.assertEqual(raw["Bathroom_A"], 0.40)
        self.assertEqual(max(result, key=result.get), "Bathroom_A")
        self.assertAlmostEqual(sum(result.values()), 1.0)
        self.assertGreater(result["Bathroom_A"], raw["Bathroom_A"])


class DualTrackerTests(unittest.TestCase):
    def test_factor_one_matches_baseline_window_for_window(self):
        frame = pd.read_csv(LIVE_EVAL)
        mismatches = 0
        windows = 0
        for _, group in frame.groupby("session_id", sort=False):
            baseline = RoomStateTracker(initial_state="No_Movement")
            boosted = RoomStateTracker(initial_state="No_Movement")
            for _, row in group.iterrows():
                raw = {
                    "No_Movement": float(row["prob_no_movement"]),
                    "Hallway": float(row["prob_hallway"]),
                    "Bedroom_A": float(row["prob_bedroom_a"]),
                    "Bathroom_A": float(row["prob_bathroom_a"]),
                }
                snapshot = dict(raw)
                baseline_pred = baseline.update(raw)
                boosted_pred = boosted.update(
                    boosted_bathroom_scores(raw, boosted.current_state, 1.0)
                )
                self.assertEqual(raw, snapshot)
                self.assertEqual(baseline_pred, boosted_pred)
                self.assertEqual(baseline.current_state, boosted.current_state)
                self.assertEqual(
                    baseline.candidate_state,
                    boosted.candidate_state,
                )
                self.assertEqual(
                    baseline.candidate_count,
                    boosted.candidate_count,
                )
                windows += 1
                if baseline_pred != boosted_pred:
                    mismatches += 1
        self.assertGreater(windows, 100)
        self.assertEqual(mismatches, 0)

    def test_boost_requires_two_qualifying_windows_from_bedroom(self):
        raw = scores(Bedroom_A=0.50, Bathroom_A=0.40)
        baseline = RoomStateTracker(initial_state="Bedroom_A")
        boosted = RoomStateTracker(initial_state="Bedroom_A")

        snapshot, _, baseline_pred, boosted_input, boosted_pred = dual_update(
            baseline, boosted, raw, 2.0
        )
        self.assertEqual(snapshot, raw)
        self.assertEqual(baseline_pred, "Bedroom_A")
        self.assertEqual(boosted_pred, "Bedroom_A")
        self.assertEqual(baseline.candidate_state, None)
        self.assertEqual(boosted.candidate_state, "Bathroom_A")
        self.assertEqual(boosted.candidate_count, 1)
        self.assertEqual(max(boosted_input, key=boosted_input.get), "Bathroom_A")
        self.assertGreaterEqual(
            boosted_input["Bathroom_A"],
            room_tracker.ROOM_SWITCH_THRESHOLD,
        )

        _, _, baseline_pred, _, boosted_pred = dual_update(
            baseline, boosted, raw, 2.0
        )
        self.assertEqual(baseline_pred, "Bedroom_A")
        self.assertEqual(boosted_pred, "Bathroom_A")
        self.assertEqual(baseline.current_state, "Bedroom_A")
        self.assertEqual(boosted.current_state, "Bathroom_A")
        self.assertIsNone(baseline.candidate_state)
        self.assertEqual(baseline.candidate_count, 0)

    def test_boost_does_not_change_baseline_or_non_bedroom_states(self):
        raw = scores(
            No_Movement=0.05,
            Hallway=0.50,
            Bedroom_A=0.05,
            Bathroom_A=0.40,
        )
        baseline = RoomStateTracker(initial_state="Hallway")
        boosted = RoomStateTracker(initial_state="Hallway")
        control = RoomStateTracker(initial_state="Hallway")

        for _ in range(4):
            snapshot = dict(raw)
            control.update(dict(raw))
            baseline_pred = baseline.update(raw)
            boosted_pred = boosted.update(
                boosted_bathroom_scores(raw, boosted.current_state, 20.0)
            )
            self.assertEqual(raw, snapshot)
            self.assertEqual(baseline_pred, "Hallway")
            self.assertEqual(boosted_pred, "Hallway")
            self.assertEqual(baseline.current_state, control.current_state)
            self.assertEqual(baseline.candidate_count, control.candidate_count)

    def test_both_trackers_keep_exit_confirmation_setting(self):
        baseline = RoomStateTracker(
            initial_state="Bathroom_A",
            bathroom_exit_confirmations=10,
        )
        boosted = RoomStateTracker(
            initial_state="Bathroom_A",
            bathroom_exit_confirmations=10,
        )
        raw = scores(Bedroom_A=0.70, Bathroom_A=0.20)
        for _ in range(9):
            baseline.update(raw)
            boosted.update(
                boosted_bathroom_scores(raw, boosted.current_state, 5.0)
            )
            self.assertEqual(baseline.current_state, "Bathroom_A")
            self.assertEqual(boosted.current_state, "Bathroom_A")
        baseline.update(raw)
        boosted.update(
            boosted_bathroom_scores(raw, boosted.current_state, 5.0)
        )
        self.assertEqual(baseline.current_state, "Bedroom_A")
        self.assertEqual(boosted.current_state, "Bedroom_A")


class CliAndPathTests(unittest.TestCase):
    def test_default_cli_is_unchanged(self):
        args = parse_cli([])
        self.assertIsNone(args.compare_bathroom_entry_boost)
        self.assertFalse(args.compare_models)
        self.assertEqual(args.model, "random_forest")
        self.assertIsNone(args.replay)
        self.assertEqual(
            args.bathroom_exit_confirmations,
            room_tracker.ROOM_SWITCH_CONFIRMATIONS,
        )
        self.assertEqual(room_tracker.ROOM_SWITCH_CONFIRMATIONS, 2)
        self.assertEqual(room_tracker.ROOM_SWITCH_THRESHOLD, 0.45)

    def test_boost_flag_parses_factor(self):
        args = parse_cli(["--compare-bathroom-entry-boost", "2.5"])
        self.assertEqual(args.compare_bathroom_entry_boost, 2.5)
        with_ui = parse_cli(
            ["--ui", "--compare-bathroom-entry-boost", "1"]
        )
        self.assertTrue(with_ui.ui)
        self.assertEqual(with_ui.compare_bathroom_entry_boost, 1.0)

    def test_rejects_incompatible_combinations(self):
        cases = [
            ["--compare-bathroom-entry-boost", "0"],
            ["--compare-bathroom-entry-boost", "-2"],
            [
                "--compare-models",
                "--compare-bathroom-entry-boost",
                "2",
            ],
            [
                "--model",
                "logistic_regression",
                "--compare-bathroom-entry-boost",
                "2",
            ],
            [
                "--replay",
                str(LIVE_EVAL),
                "--compare-bathroom-entry-boost",
                "2",
            ],
        ]
        for argv in cases:
            with self.subTest(argv=argv):
                with mock.patch.object(sys, "stderr"):
                    exc = parse_cli_error(argv)
                self.assertEqual(exc.code, 2)

    def test_existing_flags_still_parse(self):
        compare = parse_cli(["--compare-models"])
        self.assertTrue(compare.compare_models)
        lr = parse_cli(["--model", "logistic_regression"])
        self.assertEqual(lr.model, "logistic_regression")
        replay = parse_cli(["--replay", str(LIVE_EVAL)])
        self.assertEqual(replay.replay, str(LIVE_EVAL))

    def test_main_paths_still_short_circuit(self):
        source = inspect.getsource(room_tracker.main)
        replay_at = source.find("await run_replay(")
        compare_at = source.find("train_comparison_models()")
        boost_at = source.find("prepare_boost_comparison_csv(")
        default_at = source.find("prepare_csv()")
        self.assertGreater(replay_at, -1)
        self.assertGreater(compare_at, -1)
        self.assertGreater(boost_at, -1)
        self.assertGreater(default_at, -1)
        self.assertLess(replay_at, boost_at)
        self.assertLess(compare_at, boost_at)
        self.assertGreater(default_at, boost_at)
        self.assertIn("print_comparison_summary()", source)
        self.assertIn("print_final_results()", source)

        compare_source = inspect.getsource(room_tracker.run_comparison_tracker)
        self.assertNotIn("bathroom_entry_boost", compare_source)
        replay_source = inspect.getsource(room_tracker.run_replay)
        self.assertNotIn("bathroom_entry_boost", replay_source)


class OutputSchemaTests(unittest.TestCase):
    def test_existing_evaluation_schemas_unchanged(self):
        with LIVE_EVAL.open(newline="") as handle:
            live_header = next(csv.reader(handle))
        self.assertEqual(live_header, LIVE_COLUMNS)

        with COMPARE_EVAL.open(newline="") as handle:
            compare_header = next(csv.reader(handle))
        self.assertEqual(compare_header, room_tracker.COMPARISON_CSV_COLUMNS)

        with CROSSING_LOG.open(newline="") as handle:
            crossing_header = next(csv.reader(handle))
        self.assertEqual(
            crossing_header,
            [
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
            ],
        )

    def test_replay_still_loads_live_and_comparison_csvs(self):
        live = load_replay_frame(LIVE_EVAL)
        self.assertIn("true_label", live.columns)
        self.assertIn("tracker_prediction", live.columns)
        comparison = load_replay_frame(
            COMPARE_EVAL,
            model_id="random_forest",
        )
        self.assertIn("tracker_prediction", comparison.columns)
        lr = load_replay_frame(
            COMPARE_EVAL,
            model_id="logistic_regression",
        )
        self.assertIn("tracker_prediction", lr.columns)

    def test_boost_csv_writes_to_temp_file_without_touching_live_outputs(self):
        before = {path: path.stat() for path in PRESERVED_PATHS if path.exists()}
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "bathroom_entry_boost_comparison.csv")
            room_tracker.prepare_boost_comparison_csv(path=path)
            room_tracker.write_boost_comparison_row(
                [
                    "session_test",
                    "2026-11-21T12:00:00.000",
                    "0.500",
                    0.1,
                    0.2,
                    0.3,
                    "Bedroom_A",
                    "2",
                    "Bedroom_A",
                    "0.0500",
                    "0.0500",
                    "0.5000",
                    "0.4000",
                    "Bedroom_A",
                    "Bedroom_A",
                    "",
                    0,
                    "Bathroom_A",
                    1,
                ],
                path=path,
            )
            with open(path, newline="") as handle:
                rows = list(csv.reader(handle))
            self.assertEqual(rows[0], BOOST_COMPARISON_COLUMNS)
            self.assertEqual(rows[1][0], "session_test")
            self.assertEqual(rows[1][7], "2")
            self.assertEqual(rows[1][13], "Bedroom_A")
            self.assertEqual(rows[1][14], "Bedroom_A")

            room_tracker.prepare_boost_comparison_csv(path=path)
            with open(path, newline="") as handle:
                again = list(csv.reader(handle))
            self.assertEqual(len(again), 2)

        for path, stats in before.items():
            current = path.stat()
            self.assertEqual(current.st_mtime_ns, stats.st_mtime_ns, path)
            self.assertEqual(current.st_size, stats.st_size, path)

        default_boost = ROOT / "evaluations" / "bathroom_entry_boost_comparison.csv"
        self.assertFalse(default_boost.exists())

    def test_summary_reports_requested_metrics(self):
        frame = pd.DataFrame(
            {
                "elapsed_seconds": [0.0, 0.5, 1.0, 11.5, 12.0, 12.5, 20.0],
                "true_label": [
                    "Bedroom_A",
                    "Bathroom_A",
                    "Bathroom_A",
                    "Bathroom_A",
                    "Bedroom_A",
                    "Bedroom_A",
                    "No_Movement",
                ],
                "raw_prediction": [
                    "Bedroom_A",
                    "Bathroom_A",
                    "Bathroom_A",
                    "Bathroom_A",
                    "Bedroom_A",
                    "Bathroom_A",
                    "No_Movement",
                ],
                "baseline_tracker_prediction": [
                    "Bedroom_A",
                    "Bedroom_A",
                    "Bathroom_A",
                    "Bathroom_A",
                    "Bathroom_A",
                    "Bathroom_A",
                    "Hallway",
                ],
                "boosted_tracker_prediction": [
                    "Bedroom_A",
                    "Bathroom_A",
                    "Bathroom_A",
                    "Bathroom_A",
                    "Bedroom_A",
                    "Bedroom_A",
                    "No_Movement",
                ],
            }
        )
        stats = summarize_boost_frame(frame)
        self.assertIsNotNone(stats["boosted"]["first_bathroom_switch_s"])
        self.assertEqual(stats["boosted"]["first_bathroom_switch_s"], 0.0)
        self.assertIsNotNone(stats["boosted"]["bath_recall_after_10s"])
        self.assertGreaterEqual(stats["boosted"]["bath_recall_after_10s"], 1.0)
        self.assertEqual(stats["baseline"]["false_bathroom_switches"], 0)
        self.assertGreater(stats["baseline"]["false_bathroom_time_s"], 0.0)
        print_boost_summary(frame, 2.0)


if __name__ == "__main__":
    unittest.main()
