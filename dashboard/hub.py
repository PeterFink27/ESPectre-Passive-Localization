"""In-process dashboard state. One hub per tracker process."""

from __future__ import annotations

import time
from copy import deepcopy

CANONICAL_LABELS = (
    "No_Movement",
    "Hallway",
    "Bedroom_A",
    "Bathroom_A",
)

SENSOR_KEYS = ("ESP32_1", "ESP32_2", "ESP32_3")


def empty_sensor_status(status="waiting"):
    return {
        name: {
            "value": None,
            "status": status,
            "label": name.replace("_", " "),
        }
        for name in SENSOR_KEYS
    }


def initial_state(mode="idle", model=None):
    now = time.time()
    return {
        "type": "state",
        "mode": mode,
        "session_id": None,
        "elapsed_seconds": None,
        "waiting": True,
        "stale": False,
        "message": "Waiting for tracker",
        "actual_label": "No_Movement",
        "raw_prediction": None,
        "tracker_prediction": None,
        "candidate_state": None,
        "candidate_count": 0,
        "scores": None,
        "has_scores": bool(model and model.get("has_scores")),
        "model": model or {"id": "", "name": "", "has_scores": False},
        "sensors": empty_sensor_status("waiting"),
        "agree": None,
        "updated_at": now,
        "history_ready": False,
        "experiment": None,
        "boost_factor": None,
        "baseline_tracker_prediction": None,
        "boosted_tracker_prediction": None,
        "scores_caption": None,
    }


class DashboardHub:
    """Latest snapshot plus WebSocket subscribers.

    Opening or refreshing a browser does not start a tracker. It only
    attaches to this hub and receives the current snapshot.
    """

    def __init__(self, model=None, mode="idle"):
        self.latest = initial_state(mode=mode, model=model)
        self.clients = set()
        self.manual_override = False
        self.label_handler = None
        self.mode = mode

    def set_model(self, model):
        self.latest["model"] = dict(model)
        self.latest["has_scores"] = bool(model.get("has_scores"))

    def patch(self, **fields):
        self.latest.update(fields)
        self.latest["type"] = "state"
        self.latest["updated_at"] = time.time()
        self.latest["stale"] = False
        actual = self.latest.get("actual_label")
        tracked = self.latest.get("tracker_prediction")
        if actual and tracked:
            self.latest["agree"] = actual == tracked
        else:
            self.latest["agree"] = None
        scores = self.latest.get("scores")
        self.latest["has_scores"] = scores is not None
        return deepcopy(self.latest)

    def snapshot(self):
        return deepcopy(self.latest)

    async def register(self, websocket):
        self.clients.add(websocket)
        await websocket.send_json(self.snapshot())

    def unregister(self, websocket):
        self.clients.discard(websocket)

    async def publish(self, **fields):
        payload = self.patch(**fields)
        stale = []
        for websocket in list(self.clients):
            try:
                await websocket.send_json(payload)
            except Exception:
                stale.append(websocket)
        for websocket in stale:
            self.clients.discard(websocket)
        return payload

    async def apply_browser_label(self, command):
        if self.label_handler is None:
            return {"ok": False, "error": "labels are not available"}

        result = self.label_handler(command)
        action = result[0]
        label = result[1] if len(result) > 1 else None
        if action == "label" and label:
            self.manual_override = True
            await self.publish(
                actual_label=label,
                message="Manual label updated",
            )
        elif action == "stop":
            await self.publish(message="Stop requested from dashboard")
        return {
            "ok": action != "unknown",
            "action": action,
            "label": label,
        }
