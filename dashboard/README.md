# ESPectre local dashboard

A 2D occupancy view served from the same Python process as `room_tracker.py`. Opening or refreshing the page does not start another tracker.

Topology:

```
Outside / No_Movement  ↔  Hallway  ↔  Bedroom A  ↔  Bathroom A
```

Outside sits off the floor plan. Actual (cyan circle) is your manual label. Tracker (amber square) is the state machine. Both markers stay visible when they agree. The raw model class is shown in the side panel so you can see when the tracker is holding.

## Dependencies

Already in this project’s venv: `starlette`, `uvicorn`, `numpy`, `pandas`, `scikit-learn`, `aioesphomeapi`. No CDN assets. No new packages.

## Commands

Live Random Forest (default):

```bash
python room_tracker.py --ui
```

Live logistic regression:

```bash
python room_tracker.py --ui --model logistic_regression
```

Replay a recorded walk (no ESP32s; source CSV is not modified):

```bash
python room_tracker.py --ui --replay evaluations/live_tracker_evaluation.csv --replay-session 20261005_172820_86c517
```

The process prints `Dashboard: http://127.0.0.1:8765/`. Change the port with `--ui-port`.

Terminal keys `n/h/b/r/q` still work. Browser clicks and `n/h/b/r` go through the same `apply_manual_label()` path. Labels are display/evaluation only.

`--log-bathroom-crossing` remains log-only and does not move the tracker marker.
