# ESPectre Apartment Room Tracker — Full Project Summary

**Audience:** another AI / engineer picking this up with no prior context.
**Repo:** `/Users/peterfink/espectre-project`
**This document updated:** 2026-11-21
**Data collected:** 2026-10-05 onward (static set plus multiple live walks)
**Folders reorganized:** 2026-10-15 (paths in Python were then updated to match)

This is a WiFi CSI room-occupancy tracker for a small apartment layout. Three ESP32-S3 boards run [ESPectre](https://github.com/francescopace/espectre) (`detection_algorithm: high_accuracy`). A Python client reads each board’s **Movement Score** over the ESPHome native API and classifies which room a person is in (or `No_Movement` / Outside if tracked rooms are empty).

The current working live system is `room_tracker.py`. It retrains a windowed model on static per-room recordings, runs a topology-aware state machine, optionally serves a local 2D dashboard (`--ui`), and can replay recorded walks without ESP32s (`--replay`). Random Forest is the default model; logistic regression is selectable with `--model`.

---

## 1. Goal

Infer **which of a small set of rooms currently contains a moving person**, using only WiFi CSI movement scores from three ESP32s. No cameras, no wearables.

Current tracked labels:

| Label | Meaning |
|---|---|
| `No_Movement` | All tracked rooms empty / no occupancy of interest |
| `Hallway` | Person in hallway |
| `Bedroom_A` | Person in bedroom A |
| `Bathroom_A` | Person in bathroom A |

Physical topology used by the live tracker and dashboard:

```
Outside / No_Movement  <->  Hallway  <->  Bedroom_A  <->  Bathroom_A
```

`Hallway <-> Bathroom_A` is **impossible** without going through `Bedroom_A`. `No_Movement` only borders `Hallway` (you cannot appear in a bedroom or bathroom from empty without walking the hallway). Live tests start in `No_Movement`.

The collector UI still offers `Bedroom_B` and `Bathroom_B`, but **no training data exists for those rooms** and the live tracker does not use them. This looks like an earlier 5-room plan that was scoped down to 3 rooms + empty.

---

## 2. Hardware and firmware

### Devices

| Python name | mDNS hostname | ESPHome YAML |
|---|---|---|
| `ESP32_1` | `espectre-s3.local` | `ESP_YAML/espectre_s3.yaml` |
| `ESP32_2` | `espectre-s3-2.local` | `ESP_YAML/espectre_s3_2.yaml` |
| `ESP32_3` | `espectre-s3-3.local` | `ESP_YAML/espectre_s3_3.yaml` |

- Board: `esp32-s3-devkitc-1`, ESP-IDF
- API port: **6053** (ESPHome native API, `aioesphomeapi`)
- Feature used by all collectors/trackers: entity named **`Movement Score`** (looked up by name, not hardcoded key, in the main scripts)
- Firmware pulls ESPectre as an ESPHome external component from `https://github.com/francescopace/espectre` at `src/cpp/frontend/esphome/components`
- Algorithm: `espectre.detection_algorithm: high_accuracy`

### WiFi

YAML files contain a **plaintext WiFi SSID, password, and BSSID**. Do not paste those credentials into chats, PRs, or this summary. They should be moved to `secrets.yaml` (already gitignored) before sharing the repo. ESP32 #3 uses a different BSSID than #1 and #2 (likely a different AP radio / band-steering node on the same SSID).

### How a Python script talks to a board

1. `aioesphomeapi.APIClient(hostname, 6053)`
2. `await api.connect(login=True)`
3. `list_entities_services()`, find entity whose name lowercased is `"movement score"`
4. `subscribe_states(callback)` and store `float(state.state)` into a global `latest_scores` dict
5. A separate loop samples those globals every `SAMPLE_INTERVAL = 0.5` seconds

Movement scores are typically in `[0, 1]`. In the static dataset, many idle samples are near 0; occupied rooms often sit near 1 on the nearest ESP.

Empirical **mean scores by label** in `apartment_training_data.csv`:

| Label | esp32_1 | esp32_2 | esp32_3 |
|---|---:|---:|---:|
| Bathroom_A | 0.48 | 0.09 | 0.03 |
| Bedroom_A | 0.57 | 0.43 | 0.09 |
| Hallway | 0.06 | 0.20 | 0.39 |
| No_Movement | 0.005 | 0.0004 | 0.18 |

`esp32_3` still shows a non-trivial mean during `No_Movement` (~0.18). That is a known source of confusion between empty and hallway.

---

## 3. How the system works (end-to-end)

### 3.1 Collect static (per-room) data

`models/apartment_tracker.py` (name is misleading; it is a **data collector**, not a tracker).

Operator workflow:

1. Choose a single location label (`0`–`5`; B rooms unused in practice).
2. Record Bedroom A / Bedroom B ceiling-fan state (`y/n` → 0/1).
3. Script connects to all three ESPs, waits until all have sent a Movement Score.
4. Operator gets into position, presses Enter.
5. Every 0.5s, append one CSV row until Ctrl+C.

Each recording is one **session** (`session_id = YYYYMMDD_HHMMSS_<6 hex chars>`). A session is supposed to contain **exactly one label**.

CSV: `training_data/apartment_training_data.csv`

```
session_id, timestamp, esp32_1, esp32_2, esp32_3, label, bedroom_a_fan, bedroom_b_fan
```

Fan columns are **not used as model features**. They are environment metadata only.

### 3.2 Collect transition (walk-through) data

`training/transition_collector.py`

Same sensor loop, but the operator walks and **changes the label live**:

- `n` = No_Movement
- `h` = Hallway
- `b` = Bedroom_A
- `r` = Bathroom_A
- `q` = stop

Ground truth is therefore **manual and delayed** by however long it takes the operator to press the key after crossing a doorway.

CSV: `training_data/transition_training_data.csv` (adds `elapsed_seconds`).

### 3.3 Train / evaluate offline models

Several scripts train RandomForests on the static CSV. They do **not** share one training module; feature code is copy-pasted.

Two feature styles exist:

**Instantaneous (3 features):** raw `esp32_1, esp32_2, esp32_3` at a single 0.5s sample.
Used by `training/train_model.py`. Saved as `models/room_random_forest.pkl`.

**Windowed (15 features):** for each of 3 sensors, compute `mean, std, min, max, range` over a sliding window. Windows never cross session boundaries. Stride = 1 sample.
Used by `training/train_windowed_model.py`, `models/cross_validate_model.py`, `evaluations/*`, and live `room_tracker.py`.

All RandomForests: `n_estimators=300`, `class_weight="balanced"`, `random_state=42`, `n_jobs=-1`.

Splits are **session-grouped** so one recording cannot leak into both train and test (`GroupShuffleSplit` or `StratifiedGroupKFold`).

### 3.4 Live tracker

`room_tracker.py` is the current product:

1. **Retrains from CSV every launch** via a model adapter. It does **not** load the stale `.pkl` files under `models/`.
2. Builds 2.5-second windows (`WINDOW_SIZE = 5` samples at 0.5s).
3. Default model is Random Forest (`--model random_forest`). Logistic regression is `--model logistic_regression`.
4. Live tests start in `No_Movement`. Connects to ESPs, fills a history deque, extracts 15 features, infers.
5. Feeds the raw label / class scores into `RoomStateTracker` (separate from the model).
6. Operator marks ground truth live (`n/h/b/r` in the terminal **or** the dashboard). Labels are display/evaluation only.
7. Writes `evaluations/live_tracker_evaluation.csv` and prints accuracy vs the raw model.
8. Optional `--ui` serves a local floor-plan dashboard from this same process.
9. Optional `--compare-models` runs RF and LR side by side (terminal + comparison CSV).
10. Optional `--log-bathroom-crossing` scores a frozen doorway detector into a separate CSV. It does **not** change tracker state.
11. Optional `--replay CSV` drives the dashboard from a recorded eval file with no ESP32s.

### 3.5 Live state machine (`RoomStateTracker`)

Hysteresis + topology. Thresholds in `room_tracker.py`:

| Constant | Value | Role |
|---|---:|---|
| `ROOM_SWITCH_THRESHOLD` | 0.45 | Min RF probability to consider a room change |
| `ROOM_SWITCH_CONFIRMATIONS` | 2 | Consecutive agreeing windows required |
| `NO_MOVEMENT_THRESHOLD` | 0.65 | Higher bar to declare empty |
| `NO_MOVEMENT_CONFIRMATIONS` | 4 | More consecutive windows required for empty |

Logic sketch:

- First window: take argmax class, no hysteresis.
- If argmax equals current state: stay, reset candidate.
- If proposing `No_Movement`: require prob ≥ 0.65 and 4 consecutive windows.
- If current is `No_Movement` and proposing a room: require prob ≥ 0.45 and 2 consecutive windows. **Only `Hallway` is a legal neighbor of empty.**
- If proposing a physical room from another physical room:
  - Reject if not in `ADJACENT_ROOMS[current]`.
  - Reject if prob < 0.45.
  - Else require 2 consecutive windows.

This is **more conservative** than the earlier offline state logic in `evaluate_transition_tracker.py` (that one uses 3 consecutive predictions, no probability thresholds, and allows `No_Movement` from any room without extra hysteresis).

### 3.6 Dashboard UI specification

Served by `--ui` from the tracker process at `http://127.0.0.1:8765/` (port configurable). No CDN. Starlette + uvicorn already in the venv.

**Floor plan (one schematic)**

```
[ Outside / No Movement ]     ← off the apartment; clickable
        ↕ doorway
[ Hallway ] — [ Bedroom A ] — [ Bathroom A ]
```

**Markers**

| Marker | Meaning | Appearance |
|---|---|---|
| Actual | Your manual label (`n/h/b/r` or click) | Cyan circle, “A” |
| Tracker | `RoomStateTracker` state | Amber square, “T” |

Both markers stay visible when they agree (offset in the same room). Outside is not a floor-plan room; the Actual/Tracker chips sit in that strip when the label is `No_Movement`.

**Side panel (diagnostics, secondary)**

- Raw model class, separate from Tracker, so you can see when the tracker is **holding**
- Active model name (`Random Forest`, `Logistic Regression`, …)
- Class-score bars when the adapter provides them; otherwise “No class scores (label-only model)”
- Sensor connection: Waiting (never seen), Stale (went quiet), ok / replay
- Dashboard chip: Waiting / Live / Stale (Stale if the browser WebSocket drops)
- “Updated … ago” from the last state payload
- Refresh restores the latest snapshot; it does not spawn a second tracker

**Labeling**

Clicks and `n/h/b/r` in the browser call `POST /api/label`, which uses the same `apply_manual_label()` as the terminal. Ground truth only.

**Payload (same JSON for every model)**

`actual_label`, `raw_prediction`, `tracker_prediction`, `scores` (or `null`), `model {id, name, has_scores}`, `sensors`, `waiting`, `history_ready`, `updated_at`, `mode` (`live` or `replay`).

---

## 4. Repository layout

Run **all Python scripts from the repo root**. Paths are relative to CWD, not to `__file__`.

```
espectre-project/
  room_tracker.py                 # LIVE tracker + eval + --ui / --replay / --model (canonical runtime)
  PROJECT_SUMMARY.md              # this file
  dashboard/
    hub.py / server.py / replay.py
    static/                       # index.html, styles.css, app.js (no CDN)
    README.md
  models/
    adapters.py                   # live model interface + registry
    README.md                     # how to add / update a model
    apartment_tracker.py          # static-session collector (not a model)
    cross_validate_model.py
    bathroom_crossing_detector.pkl
    room_*.pkl                    # STALE vs current live 2.5s window
  training_data/
    apartment_training_data.csv
    transition_training_data.csv
  training/
    train_model.py / train_windowed_model.py / transition_collector.py
  evaluations/
    live_tracker_evaluation.csv   # several live RF walks
    live_model_comparison.csv     # RF vs LR walks
    bathroom_crossing_detector.py
    bathroom_crossing_live_log.csv
    evaluate_transition_tracker.py
    transition_analysis.py
  ESP_YAML/  Diagnostics/  Invidual_ESP_test/  venv/  .esphome/
```

Unrelated / leftover: `UGA_GeoGuessr_Logo.png`.

There is still **no root `requirements.txt` and no automated test suite**. Feature extraction is still duplicated across older train/eval scripts (see §8). Live runtime now shares adapters + `RoomStateTracker` + the dashboard hub. `dashboard/README.md` and `models/README.md` cover UI and model adapters. matplotlib is installed in `venv`.

---

## 5. Data inventory

### Static: `training_data/apartment_training_data.csv`

- 4173 samples, 38 sessions
- ~0.5s sampling; session lengths mean ~110 samples (~55s), min 15 samples, max 158
- Labels (samples / sessions):
  - `No_Movement`: 1215 / 10
  - `Bedroom_A`: 1129 / 10
  - `Bathroom_A`: 993 / 9
  - `Hallway`: 836 / 9
- `bedroom_b_fan` is **always 0**. Bedroom A fan is mixed (17 sessions off, 21 on).
- One session is too short for a 10s window: `20261005_160924_abaa5e` (Bedroom_A, 15 samples). Fine for 2.5s windows.

### Transitions: `training_data/transition_training_data.csv`

Only **4 sessions**, all 2026-10-05 evening:

| Session | Duration | Path |
|---|---:|---|
| `20261005_165938_05f456` | 110.4s | No_Movement → Hallway → Bedroom_A → Bathroom_A |
| `20261005_170327_250122` | 82.8s | No_Movement → Hallway → Bedroom_A → Bathroom_A |
| `20261005_170530_79fc5c` | 115.0s | Bedroom_A → Hallway → No_Movement → Bathroom_A |
| `20261005_170752_dea605` | 105.9s | Bathroom_A → Bedroom_A → Hallway → No_Movement |

Session 3 includes `Hallway → No_Movement → Bathroom_A`, which is a physically odd path (empty, then appear in bathroom). Treat as noisy ground truth or an operator walking out of tracked space then into bathroom.

Bedroom A fan mixed across sessions; Bedroom B fan always off.

---

## 6. What has been done

1. Three ESP32-S3 boards flashed with ESPectre, on LAN, reachable by mDNS.
2. Diagnostic and per-device test scripts to confirm Movement Score / Motion / CSI stats.
3. Static labeled dataset for 4 classes (3 rooms + empty), with fan metadata.
4. Transition walk-through dataset (small).
5. Instantaneous RF baseline (~66% session-holdout test accuracy on an **older subset** of the data; see pkl info).
6. Windowed RF (15 features). On the older 24-session subset, 10s windows got **86.1%** session-holdout test accuracy. That number is **not** the live number.
7. Cross-validation script (`StratifiedGroupKFold`, 4 folds, 10s windows). Results were printed, not saved to a file.
8. Offline transition replay + topology smoothing.
9. Window-length sweep on transition data: **2.5s won**.
10. Live tracker with 2.5s windows, probability hysteresis, adjacency constraints, live ground-truth keys, CSV logging, and end-of-run classification reports.
11. Repo files sorted into `evaluations/`, `models/`, `training/`, `training_data/`. Path constants updated to match (as of 2026-10-15).
12. Timeline plots of transition sessions under each window size in `transition_plots/`.
13. Live topology updated so `No_Movement` only borders `Hallway`; live tests start empty; bathroom-exit confirmations are configurable (`--bathroom-exit-confirmations`).
14. `--compare-models` trains RF and logistic regression on the same windows and logs `evaluations/live_model_comparison.csv`.
15. Offline bathroom-crossing detector (`evaluations/bathroom_crossing_detector.py`) with a frozen pickle. Live `--log-bathroom-crossing` is **log-only**.
16. Local 2D dashboard (`--ui`): one floor plan, Actual vs Tracker markers, raw model + scores, sensor status. Browser and terminal labels share `apply_manual_label()`.
17. Model adapter registry (`models/adapters.py`) with `--model random_forest` (default) and `--model logistic_regression`.
18. `--replay` drives the dashboard from an evaluation CSV without ESP32s and does not write the source file.

---

## 7. Measured results (what actually works)

Interpret these carefully. Offline static holdout ≠ transition replay ≠ one live walk.

### 7.1 Saved pickle models (trained before the CSV grew to 38 sessions)

From `models/room_model_info.pkl`:

- 3-feature RF
- 18 train / 6 test sessions (24 sessions total; current CSV has 38)
- Test accuracy **65.7%**
- `split_random_state = 4`

From `models/room_windowed_model_info.pkl`:

- 15-feature RF, **window_size=20 (10.0 seconds)**
- 18 / 6 sessions
- Test accuracy **86.1%**
- Same split seed 4

**These pickles are stale** relative to the current 4173-row CSV. Live `room_tracker.py` ignores them and retrains.

### 7.2 Window-size comparison on transition replay (most important offline finding)

`evaluations/transition_window_comparison.csv` — RF only, **no** live state machine. Trained on all static data, tested as a chronological replay of the 4 transition sessions. Ground truth = label of the **last sample** in the window (“where is the person NOW?”).

| Window (sec) | Sample accuracy | Transition detection rate | Avg delay | Median delay |
|---:|---:|---:|---:|---:|
| **2.5** | **65.68%** | **87.88%** | **2.06s** | 1.50s |
| 5.0 | 62.80% | 84.85% | 3.17s | 2.76s |
| 7.5 | 54.08% | 81.82% | 3.57s | 1.01s |
| 10.0 | 53.39% | 71.88% | 2.75s | 1.00s |

Shorter windows are better for **walking**. Longer windows smear doorway crossings into the previous room. This is why `room_tracker.py` uses 2.5s.

### 7.3 Offline transition tracker with 10s windows + simple state logic

`evaluations/transition_evaluation_results.csv` (WINDOW_SIZE=20, REQUIRED_CONSECUTIVE=3, no probability thresholds):

- Raw RF: **53.39%**
- State logic: **50.33%** (hurts overall accuracy)
- Per-session raw: 64%, **25%**, 58%, 58%. Session `20261005_170327_250122` is an outlier failure.

State logic trades some accuracy for fewer impossible jumps; on this set it did not help sample accuracy.

### 7.4 One live evaluation session

`evaluations/live_tracker_evaluation.csv` now holds several live sessions. The first fully reported walk was session `20261005_172820_86c517`, 233 predictions, 126s, path `No_Movement → Hallway → Bedroom_A → Bathroom_A`.

This run used the **current** `room_tracker.py` design (2.5s + hysteresis + topology).

| | Accuracy |
|---|---:|
| Raw RF | **64.81%** |
| Tracker (state logic) | **61.37%** |

State logic again **lowered** sample accuracy. It almost never committed to `No_Movement` (recall 10% vs raw 26%) because of the 0.65 threshold and 4 confirmations. Hallway recall improved (86% → 91%). Bathroom often stuck as Bedroom_A (22 of 42 bathroom samples predicted bedroom after smoothing).

Live raw confusion (rows = actual):

|  | Pred No_Movement | Hallway | Bedroom_A | Bathroom_A |
|---|---:|---:|---:|---:|
| No_Movement | 13 | 26 | 11 | 0 |
| Hallway | 4 | 49 | 4 | 0 |
| Bedroom_A | 5 | 8 | 67 | 4 |
| Bathroom_A | 8 | 0 | 12 | 22 |

Main failure modes:

1. Empty vs Hallway (esp32_3 residual movement).
2. Bathroom vs Bedroom (adjacent, similar CSI?).
3. Tracker hysteresis makes empty and bathroom **stickier** than the raw RF.

**Bottom line:** room classification is well above chance (25%) and hallway/bedroom are usable. Empty detection and bathroom detection are weak. Topology smoothing has not yet been shown to improve live accuracy; it mainly prevents illegal jumps and delays empty/bathroom transitions.

---

## 8. Inconsistencies and bugs you must know

These will confuse anyone who assumes all scripts implement the same model.

| Item | Live `room_tracker.py` | `train_windowed_model.py` / `cross_validate_model.py` / `evaluate_transition_tracker.py` |
|---|---|---|
| Window | **2.5s (5 samples)** | **10s (20 samples)** |
| Uses saved `.pkl`? | No, retrains | train_* writes pkl; others retrain |
| State logic | Prob thresholds + 2/4 confirmations + adjacency | evaluate_*: 3 consecutive, no probs; analysis: none |

Other issues:

1. `training/train_windowed_model.py` comments still say “5-second windows” and “10 samples = 5 seconds”, but `WINDOW_SIZE = 20` and the saved info pickle says 10.0s. Comments are wrong.
2. `models/apartment_tracker.py` lives under `models/` but is a collector.
3. Saved `.pkl` models were fit on ~24 sessions; CSV now has 38. Retrain before trusting pickles.
4. `transition_analysis.py` needs matplotlib; it is now installed in `venv`.
5. No root `requirements.txt`. Known venv packages include Python 3.13, `aioesphomeapi`, `pandas`, `numpy`, `scikit-learn`, `joblib`, `matplotlib`, `starlette`, `uvicorn` (dashboard). No new packages were added for the UI.
6. `Diagnostics/set_espectre_2_external.py`: print says “external” but `select_command(..., "internal")`.
7. Folder name `Invidual_ESP_test` is misspelled.
8. Older per-device tests hardcode entity keys; main collectors look up by name (preferred).
9. Ground-truth keyboard lag systematically delays labels at doorways, which inflates measured transition delay and can punish a tracker that actually switched on time.
10. `evaluate_transition_tracker.py` session 3 path in the results CSV starts at Hallway even though the raw transition file starts at Bedroom_A — because the first `WINDOW_SIZE-1` samples are dropped before the first prediction.

---

## 9. What still needs to be done (inferred; no formal roadmap in-repo)

There is no issue tracker. `PROJECT_SUMMARY.md`, `dashboard/README.md`, and `models/README.md` are the in-repo docs. The following is inferred from the code, data, and results.

### High impact

1. **Unify window size and state logic** into one shared module. Live uses 2.5s + hysteresis; most offline scripts still evaluate 10s + a different smoother. Offline numbers currently do not describe the live system.
2. **Collect more transition and live sessions.** n=4 transitions and n=1 live walk is too small. Session `170327` already shows a 25% collapse.
3. **Fix empty vs hallway.** `esp32_3` is hot during `No_Movement`. Options: move/re-aim ESP3, collect more empty data in different conditions, add an explicit “energy too low on all ESPs → empty” rule, or lower/raise `NO_MOVEMENT_*` after a proper sweep.
4. **Fix bathroom vs bedroom.** Adjacent rooms; tracker often stays in Bedroom_A. May need placement, more bathroom data, or features that capture the bathroom-specific ESP1-high / ESP2-low pattern.
5. **Decide whether state logic is worth it.** On both the 10s offline replay and the 2.5s live session it **reduced** sample accuracy. Keep it only if illegal-jump suppression or stability matters more than per-sample accuracy. Then retune thresholds on more live data.
6. **Retrain or stop using the `.pkl` files.** Either load a 2.5s windowed model in `room_tracker.py` (faster startup, reproducible) or delete/ignore the pickles so they stop lying.

### Data / coverage

7. Bedroom B / Bathroom B: either collect data and extend topology, or remove those labels from `apartment_tracker.py`.
8. `bedroom_b_fan` never on; Bedroom A fan is the only environmental factor varied. If fans matter, collect a balanced on/off set and consider fan as a feature or as a grouping factor in CV.
9. Standing-still-in-room vs walking-in-room is not separately labeled. Live instructions ask the operator to stand still in bedroom/bathroom, but static training is “be in this room” without that distinction. Empty-room false positives may be still-person-in-room.

### Engineering

10. Add `requirements.txt` (matplotlib, starlette, and uvicorn are already in the venv).
11. Extract `extract_features`, topology, and `RoomStateTracker` to one module imported by train / eval / live.
12. Resolve paths from `__file__` so scripts work if launched from a subdirectory.
13. Move WiFi credentials to `secrets.yaml`.
14. More live evals with the recommended loop in `room_tracker.py` (empty → hall → bed → bath → bed → hall → empty, ~10s per room).
15. Consider loading the trained model instead of fitting on every live launch (fit is fine at this data size, but pickles should match the live window).

### Not started

- No Home Assistant / ESPHome sensor output of the predicted room.
- No multi-person tracking.
- No online learning.
- No automated tests.
- No calibration routine when furniture / AP channel changes.

---

## 10. How to run (from repo root, venv active)

```bash
cd /Users/peterfink/espectre-project
source venv/bin/activate
```

### 10.1 Dashboard UI (usual live test)

The dashboard is opt-in. Inference, ESP connections, and CSV logging stay in this Python process. Opening or refreshing the browser does **not** start another tracker.

```bash
# Live Random Forest (default) + dashboard
python room_tracker.py --ui

# Live logistic regression + dashboard
python room_tracker.py --ui --model logistic_regression

# Replay a recorded walk (no ESP32s; source CSV is not modified)
python room_tracker.py --ui --replay evaluations/live_tracker_evaluation.csv --replay-session 20261005_172820_86c517
```

The process prints:

```
Dashboard: http://127.0.0.1:8765/
```

Open that URL. Change the port with `--ui-port 8766`. Bind is always `127.0.0.1`.

**Live walk with UI**

1. Start the command above. Wait until it prints the URL (training the model takes a short time).
2. Open the dashboard, then wait until all three sensors show **ok** (not Waiting).
3. Stay outside the tracked area and press ENTER in the terminal when prompted.
4. Walk the loop: Outside → Hallway → Bedroom A → Bathroom A → Bedroom A → Hallway → Outside. Stay ~10s in each place.
5. Mark your real location as you cross: click the room **or** press `n` / `h` / `b` / `r` in the browser or terminal. Same keys in both.
6. `q` + ENTER in the terminal stops the test.

**Keys**

| Key | Label |
|---|---|
| `n` | Outside / `No_Movement` |
| `h` | `Hallway` |
| `b` | `Bedroom_A` |
| `r` | `Bathroom_A` |
| `q` | Stop (terminal only) |

Manual labels are for the Actual marker and the evaluation CSV. They do not change the raw model or the tracker.

**Other live flags (can combine with `--ui`)**

| Flag | What it does |
|---|---|
| `--model random_forest` | Default live model |
| `--model logistic_regression` | Live logistic regression |
| `--compare-models` | RF and LR on the same walk; comparison CSV. Dashboard shows `--model` (default RF) |
| `--bathroom-exit-confirmations N` | Extra confirmations to leave Bathroom_A (default 2; 10 was used in bathroom-exit tests) |
| `--log-bathroom-crossing` | Log frozen doorway-detector scores; does **not** move the tracker |
| `--replay CSV` | Dashboard playback; no ESP32s |
| `--replay-session ID` | One session from that CSV |
| `--replay-speed N` | `1.0` realtime, `0` as fast as possible |

Terminal-only (no browser) is still:

```bash
python room_tracker.py
```

### 10.2 Test a model

**Without ESP32s (dashboard replay)** — best first check that the UI and a recorded walk look right:

```bash
python room_tracker.py --ui --replay evaluations/live_tracker_evaluation.csv
python room_tracker.py --ui --model logistic_regression --replay evaluations/live_model_comparison.csv
```

Refresh the page: Actual / Tracker / scores should come back. Click a room: Actual moves, Tracker and Raw stay put.

**With ESP32s (live)**

```bash
python room_tracker.py --ui --model random_forest
python room_tracker.py --ui --model logistic_regression
```

Watch whether Tracker lags Raw (holding a state), whether Actual and Tracker disagree, and the class-score bars.

**Offline bathroom-crossing experiment** (not a room model; does not drive the dashboard):

```bash
python evaluations/bathroom_crossing_detector.py
```

**Older offline scripts** (10s windows; they do **not** match the live 2.5s tracker):

```bash
python evaluations/evaluate_transition_tracker.py
python models/cross_validate_model.py
```

### 10.3 Update or add a model

Live models are adapters in `models/adapters.py`, registered in `build_default_registry()`. The tracker and browser only consume `ModelResult`: a canonical `raw_label` plus optional per-class `scores`.

**Change the live RF / LR training data:** append sessions to `training_data/apartment_training_data.csv`, then relaunch. Both shipping adapters **retrain from that CSV every launch**. They ignore `models/room_random_forest.pkl` and `models/room_windowed_random_forest.pkl`.

**Point an adapter at a pickle instead of retraining:** set `artifact_path` and `load_artifact_fn=joblib.load` on `SklearnWindowAdapter` inside `build_default_registry()`. Keep all load/train logic in `adapter.load()`, not `predict()`.

**Add a third model:** subclass `ModelAdapter`, implement `load()` and `predict(window_df)`, `registry.register(...)` in `build_default_registry()`, then:

```bash
python room_tracker.py --ui --model your_id
```

If the model has no probabilities, return `scores=None`. The dashboard shows “No class scores (label-only model).” The tracker still uses topology + confirmations and does not invent confidence bars.

Full examples: `models/README.md`.

### 10.4 Other commands

| Task | Command |
|---|---|
| Live tracker, terminal only | `python room_tracker.py` |
| Collect static session | `python models/apartment_tracker.py` |
| Collect walk-through | `python training/transition_collector.py` |
| Train 3-feature RF pickle | `python training/train_model.py` |
| Train 10s windowed RF pickle | `python training/train_windowed_model.py` |
| 4-fold CV (10s) | `python models/cross_validate_model.py` |
| Replay transitions (10s + old state logic) | `python evaluations/evaluate_transition_tracker.py` |
| Window sweep + plots | `python evaluations/transition_analysis.py` |
| Bathroom-crossing LOSO eval | `python evaluations/bathroom_crossing_detector.py` |
| Sanity-check all ESPs | `python Invidual_ESP_test/alltest_espectre.py` |

ESP32s must be on the same LAN for live commands; those scripts wait until all three Movement Scores arrive. Replay does not.

---

## 11. File-by-file notes for an implementer

### `room_tracker.py` — canonical live system

- Config at top: paths, devices, 2.5s window, state thresholds, topology.
- `extract_features(window)` → 15 floats; `train_model()` / `train_logistic_model()` fit on all static windows.
- `RoomStateTracker` as in §3.5. Label-only models use `update_from_label()` (confirmations + adjacency, no invented scores).
- `apply_manual_label()` is the single ground-truth path for terminal and browser.
- `--ui` starts `dashboard/server.py` (Starlette/uvicorn) on `127.0.0.1`. `--replay` uses `dashboard/replay.py`.
- `--model` selects an adapter from `models/adapters.py`.
- `run_tracker` samples at 0.5s, logs CSV, publishes dashboard state, prints TRUE / RAW / TRACKER each tick.
- Bathroom-crossing scores are optional and log-only.

If you change window size or topology, change it here **and** in the eval scripts or they will diverge further.

### `dashboard/`

Local occupancy UI. `hub.py` holds the latest snapshot and WebSocket clients. `static/` is HTML/CSS/JS with no CDN. Refresh calls `/api/state` and `/ws` on the existing process.

### `models/adapters.py`

Live model interface (`ModelAdapter`, `ModelResult`, `ModelRegistry`). Shipping adapters: `random_forest`, `logistic_regression`. See `models/README.md`.

### `models/apartment_tracker.py`

Static collector. Labels include unused B rooms. Writes/appends `training_data/apartment_training_data.csv`.

### `training/transition_collector.py`

Walk-through collector. Same devices and 0.5s rate.

### `training/train_model.py`

3 raw features, GroupShuffleSplit 25% sessions, requires every class in both splits, dumps `models/room_random_forest.pkl` and `models/room_model_info.pkl`.

### `training/train_windowed_model.py`

15 features, WINDOW_SIZE=20 (10s), same split style, dumps windowed pkl + info. Stale comments about 5 seconds.

### `models/cross_validate_model.py`

Same 10s windows, `StratifiedGroupKFold(n_splits=4)`. Prints fold accuracies and a summed confusion matrix. Does not write a results CSV.

### `evaluations/evaluate_transition_tracker.py`

Trains 10s RF on all static data, replays transitions, applies simple consecutive-vote topology filter, writes `evaluations/transition_evaluation_results.csv`. Also reports per-transition delay.

### `evaluations/transition_analysis.py`

Sweeps 2.5/5/7.5/10s. Writes `evaluations/transition_window_comparison.csv` and `transition_plots/*.png`. Needs matplotlib.

### Diagnostics / tests

- `Diagnostics/list_entities.py` — dump entity names/keys for ESP32 #2.
- `Diagnostics/diagnostics_espectre.py` / `_2.py` — subscribe to CSI rate/RSSI/movement diagnostic keys (keys hardcoded).
- `Invidual_ESP_test/test_espectre.py` (+ `_2`, `_3`) — hardcoded keys for one board.
- `Invidual_ESP_test/alltest_espectre.py` — all three boards, lookup by name (better).

---

## 12. Suggested next experiment (if continuing the ML work)

Do this before adding rooms or rewriting the model:

1. Extract shared feature + `RoomStateTracker` code.
2. Point `evaluate_transition_tracker.py` and `transition_analysis.py` at **2.5s windows and the live state machine**, so offline metrics match production.
3. Sweep `ROOM_SWITCH_THRESHOLD`, `NO_MOVEMENT_THRESHOLD`, and confirmation counts on the existing 4 transition sessions **plus** new live walks.
4. Collect ≥10 more live loops of empty → hall → bed → bath → bed → hall → empty, standing still 10s in each room.
5. Only then consider extra features (deltas, EWMA, per-ESP idle baseline subtraction) or a sequence model.

---

## 13. Security / sharing notes

- `ESP_YAML/*.yaml` contain WiFi passwords in plaintext. Rotate if this file or the repo is given to another party.
- ESPHome API currently has no encryption password in YAML (`api:` with no `encryption` / `password`). Anyone on the LAN can connect as the Python scripts do.
- `.gitignore` only ignores `/.esphome/` and `/secrets.yaml`. The venv, CSVs, pickles, and YAML secrets are not ignored.

---

## 14. One-paragraph status

A 3-ESP32 CSI room classifier for Hallway / Bedroom_A / Bathroom_A / Outside (`No_Movement`) exists, with static training data, a small transition set, several live walks, and `room_tracker.py` as the runtime. Live inference uses 2.5s windows, topology `Outside ↔ Hallway ↔ Bedroom_A ↔ Bathroom_A`, and a state machine that starts empty. Random Forest is the default adapter; logistic regression is `--model logistic_regression`. `--ui` serves a local floor plan with Actual vs Tracker markers from the same process; `--replay` plays evaluation CSVs without ESP32s. A bathroom-crossing detector can be logged live but does not override the tracker. Empty vs hallway and bathroom vs bedroom remain the hard cases. Offline 10s scripts and stale pickles still do not match the live 2.5s pipeline. Next work: more labeled live loops with the dashboard, then retune empty/bathroom hysteresis rather than adding rooms.
