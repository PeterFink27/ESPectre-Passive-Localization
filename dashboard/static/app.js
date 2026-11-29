const ROOMS = ["No_Movement", "Hallway", "Bedroom_A", "Bathroom_A"];
const ROOM_LABELS = {
  No_Movement: "Outside",
  Hallway: "Hallway",
  Bedroom_A: "Bedroom A",
  Bathroom_A: "Bathroom A",
};
const KEYS = { n: "n", h: "h", b: "b", r: "r" };
const STALE_AFTER_MS = 2500;

const ui = {
  dashStatus: document.getElementById("dash-status"),
  dashDot: document.getElementById("dash-dot"),
  modelName: document.getElementById("model-name"),
  updatedAt: document.getElementById("updated-at"),
  modeLabel: document.getElementById("mode-label"),
  actualLabel: document.getElementById("actual-label"),
  trackerCaption: document.getElementById("tracker-caption"),
  trackerLabel: document.getElementById("tracker-label"),
  boostedLabel: document.getElementById("boosted-label"),
  rawCaption: document.getElementById("raw-caption"),
  rawLabel: document.getElementById("raw-label"),
  holdHint: document.getElementById("hold-hint"),
  agreeLine: document.getElementById("agree-line"),
  scoresHeading: document.getElementById("scores-heading"),
  scores: document.getElementById("scores"),
  scoresHint: document.getElementById("scores-hint"),
  sensors: document.getElementById("sensors"),
};

let latest = null;
let socket = null;
let dashboardConnected = false;
let everConnected = false;

function prettyRoom(label) {
  if (!label) return "—";
  return ROOM_LABELS[label] || label.replaceAll("_", " ");
}

function setChip(kind) {
  ui.dashDot.className = "dot " + kind;
  const text = {
    ok: "Live",
    waiting: "Waiting",
    stale: "Stale",
  }[kind] || kind;
  ui.dashStatus.textContent = text;
}

function isBoostCompare(state) {
  return state && state.experiment === "bathroom_entry_boost";
}

function placeMarker(roomName, className, text, title, activeClass, glyph) {
  if (!roomName) return;
  const slot = document.querySelector(`[data-slot="${roomName}"]`);
  const room = document.querySelector(`[data-room="${roomName}"]`);
  if (slot) {
    const marker = document.createElement("span");
    marker.className = "marker " + className;
    marker.title = title;
    if (glyph) {
      const inner = document.createElement("span");
      inner.className = "glyph";
      inner.textContent = text;
      marker.appendChild(inner);
    } else {
      marker.textContent = text;
    }
    slot.appendChild(marker);
  }
  if (room) room.classList.add(activeClass);
}

function renderMarkers(state) {
  document.querySelectorAll(".marker-slot").forEach((slot) => {
    slot.innerHTML = "";
  });
  document.querySelectorAll(".room").forEach((room) => {
    room.classList.remove(
      "active-actual",
      "active-tracker",
      "active-baseline",
      "active-boosted"
    );
  });

  placeMarker(state.actual_label, "actual", "A", "Actual", "active-actual");

  if (isBoostCompare(state)) {
    const baseline =
      state.baseline_tracker_prediction || state.tracker_prediction;
    const boosted = state.boosted_tracker_prediction;
    placeMarker(baseline, "baseline", "B", "Baseline RF", "active-baseline");
    placeMarker(
      boosted,
      "boosted",
      "+",
      "Boosted RF",
      "active-boosted",
      true
    );
    return;
  }

  placeMarker(
    state.tracker_prediction,
    "tracker",
    "T",
    "Tracker",
    "active-tracker"
  );
}

function renderScores(state) {
  ui.scores.innerHTML = "";
  if (ui.scoresHeading) {
    ui.scoresHeading.textContent = isBoostCompare(state)
      ? "Raw RF scores"
      : "Class scores";
  }
  if (!state.has_scores || !state.scores) {
    ui.scoresHint.textContent = "No class scores (label-only model).";
    return;
  }
  ui.scoresHint.textContent = isBoostCompare(state)
    ? "Displayed scores are the unmodified Random Forest output."
    : "";
  for (const label of ROOMS) {
    const value = Number(state.scores[label] || 0);
    const row = document.createElement("div");
    row.className = "score-row";
    row.innerHTML =
      `<span>${prettyRoom(label)}</span>` +
      `<div class="bar"><span style="width:${Math.max(0, Math.min(1, value)) * 100}%"></span></div>` +
      `<span>${value.toFixed(2)}</span>`;
    ui.scores.appendChild(row);
  }
}

function renderSensors(state) {
  ui.sensors.innerHTML = "";
  const sensors = state.sensors || {};
  for (const name of ["ESP32_1", "ESP32_2", "ESP32_3"]) {
    const sensor = sensors[name] || { status: "waiting", value: null };
    const row = document.createElement("div");
    row.className = "sensor";
    const value =
      sensor.value == null || Number.isNaN(Number(sensor.value))
        ? "—"
        : Number(sensor.value).toFixed(3);
    const status = sensor.status || "waiting";
    row.innerHTML =
      `<span>${sensor.label || name}</span>` +
      `<span><span class="value">${value}</span> <span class="badge ${status}">${status}</span></span>`;
    ui.sensors.appendChild(row);
  }
}

function renderAgree(state) {
  ui.agreeLine.className = "agree";
  if (isBoostCompare(state)) {
    const actual = state.actual_label;
    const baseline =
      state.baseline_tracker_prediction || state.tracker_prediction;
    const boosted = state.boosted_tracker_prediction;
    if (!actual || !baseline || !boosted) {
      ui.agreeLine.textContent = "";
      return;
    }
    if (actual === baseline && actual === boosted) {
      ui.agreeLine.textContent =
        "Actual, Baseline RF, and Boosted RF agree.";
      ui.agreeLine.classList.add("yes");
      return;
    }
    const parts = [];
    if (actual !== baseline) parts.push("Baseline RF");
    if (actual !== boosted) parts.push("Boosted RF");
    if (baseline === boosted) {
      ui.agreeLine.textContent =
        "Baseline RF and Boosted RF agree; actual differs.";
    } else if (parts.length === 2) {
      ui.agreeLine.textContent =
        "Baseline RF and Boosted RF both differ from actual.";
    } else {
      ui.agreeLine.textContent = parts[0] + " differs from actual.";
    }
    ui.agreeLine.classList.add("no");
    return;
  }

  if (state.agree === true) {
    ui.agreeLine.textContent = "Actual and tracker agree.";
    ui.agreeLine.classList.add("yes");
  } else if (state.agree === false) {
    ui.agreeLine.textContent = "Actual and tracker disagree.";
    ui.agreeLine.classList.add("no");
  } else {
    ui.agreeLine.textContent = "";
  }
}

function render(state) {
  latest = state;
  const boost = isBoostCompare(state);
  document.body.classList.toggle("boost-compare", boost);

  ui.modelName.textContent = (state.model && state.model.name) || "—";
  ui.modeLabel.textContent = state.mode || "idle";
  ui.actualLabel.textContent = prettyRoom(state.actual_label);
  if (ui.trackerCaption) {
    ui.trackerCaption.textContent = boost ? "Baseline RF" : "Tracker";
  }
  ui.trackerLabel.textContent = prettyRoom(
    boost
      ? state.baseline_tracker_prediction || state.tracker_prediction
      : state.tracker_prediction
  );
  if (ui.boostedLabel) {
    ui.boostedLabel.textContent = prettyRoom(state.boosted_tracker_prediction);
  }
  if (ui.rawCaption) {
    ui.rawCaption.textContent = boost ? "Raw RF" : "Raw model";
  }
  ui.rawLabel.textContent = prettyRoom(state.raw_prediction);

  const baseline =
    (boost && state.baseline_tracker_prediction) || state.tracker_prediction;
  const boosted = state.boosted_tracker_prediction;
  if (
    state.raw_prediction &&
    (
      (baseline && state.raw_prediction !== baseline) ||
      (boost && boosted && state.raw_prediction !== boosted)
    )
  ) {
    ui.holdHint.textContent = boost
      ? "A tracker is holding a previous state."
      : "Tracker is holding a previous state.";
  } else if (state.waiting || !state.history_ready) {
    ui.holdHint.textContent = state.message || "Waiting for a full sensor window.";
  } else {
    ui.holdHint.textContent = "";
  }

  renderAgree(state);
  renderMarkers(state);
  renderScores(state);
  renderSensors(state);
  refreshConnectionChip();
}

function ageMs() {
  if (!latest || !latest.updated_at) return Infinity;
  return Date.now() - Number(latest.updated_at) * 1000;
}

function refreshConnectionChip() {
  const age = ageMs();
  if (!everConnected) {
    setChip("waiting");
    ui.updatedAt.textContent = "—";
    return;
  }
  if (!dashboardConnected) {
    setChip(everConnected ? "stale" : "waiting");
  } else if (latest && latest.waiting && !latest.history_ready) {
    setChip("waiting");
  } else {
    setChip("ok");
  }

  if (!latest || !latest.updated_at) {
    ui.updatedAt.textContent = "—";
    return;
  }
  const seconds = Math.max(0, age / 1000);
  ui.updatedAt.textContent =
    seconds < 1 ? "just now" : seconds.toFixed(1) + "s ago";
}

function sendLabel(command) {
  fetch("/api/label", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ command }),
  }).catch(() => {});
}

function connectSocket() {
  const protocol = location.protocol === "https:" ? "wss" : "ws";
  socket = new WebSocket(`${protocol}://${location.host}/ws`);
  socket.onopen = () => {
    dashboardConnected = true;
    everConnected = true;
    refreshConnectionChip();
  };
  socket.onmessage = (event) => {
    try {
      const data = JSON.parse(event.data);
      if (data.type === "state") render(data);
    } catch (error) {
      console.warn("Bad dashboard message", error);
    }
  };
  socket.onclose = () => {
    dashboardConnected = false;
    refreshConnectionChip();
    setTimeout(connectSocket, 1000);
  };
  socket.onerror = () => {
    socket.close();
  };
}

async function loadSnapshot() {
  try {
    const response = await fetch("/api/state");
    if (!response.ok) return;
    const data = await response.json();
    render(data);
    everConnected = true;
  } catch (error) {
    setChip("waiting");
  }
}

document.querySelectorAll("[data-room]").forEach((button) => {
  button.addEventListener("click", () => sendLabel(button.dataset.room));
});

window.addEventListener("keydown", (event) => {
  if (event.metaKey || event.ctrlKey || event.altKey) return;
  const key = event.key.toLowerCase();
  if (KEYS[key]) {
    event.preventDefault();
    sendLabel(KEYS[key]);
  }
});

loadSnapshot();
connectSocket();
setInterval(refreshConnectionChip, 250);
