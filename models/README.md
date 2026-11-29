# Live model adapters

The dashboard and `room_tracker.py` talk to models through a small registry in `models/adapters.py`. Every adapter returns the same `ModelResult`:

- `raw_label`: one of `No_Movement`, `Hallway`, `Bedroom_A`, `Bathroom_A`
- `scores`: optional dict of those four labels, or `None` for a label-only model

The tracker stays separate. Random Forest and logistic regression keep the current topology, `No_Movement` startup, and confirmation thresholds. If a model supplies only a label, the tracker still applies adjacency and confirmation counts, but it does **not** invent confidence scores. The dashboard then shows “No class scores (label-only model).”

The bathroom-crossing detector is not a room model. It remains log-only (`--log-bathroom-crossing`).

## Shipping models

| `--model` | Name | Input | Scores | Artifact |
|---|---|---|---|---|
| `random_forest` (default) | Random Forest | 2.5s window, 15 features (`mean/std/min/max/range` × 3 sensors) | yes | Retrains from `training_data/apartment_training_data.csv` on launch |
| `logistic_regression` | Logistic Regression | Same window and features, with `StandardScaler` fit on training windows only | yes | Same CSV, retrained on launch |

Those adapters intentionally ignore the older pickles under `models/` (`room_random_forest.pkl`, `room_windowed_random_forest.pkl`). Those files were trained with different feature sets / window lengths.

## Update a saved artifact

Put loading behind `adapter.load()` only. Example: point `artifact_path` at a pickle and pass `load_artifact_fn=joblib.load`. If the file is missing, `load()` should train or raise. Do not read pickles from `predict()`.

```python
SklearnWindowAdapter(
    "random_forest",
    "Random Forest",
    train_fn=train_model,
    extract_features=extract_features,
    history_samples=5,
    artifact_path="models/live_random_forest.pkl",
    load_artifact_fn=joblib.load,
)
```

## Add a third model

Register it in `build_default_registry()` in `models/adapters.py`:

```python
from models.adapters import ModelAdapter, ModelResult

class HeuristicAdapter(ModelAdapter):
    model_id = "esp32_1_argmax"
    display_name = "Nearest board heuristic"
    history_samples = 1
    feature_names = ("esp32_1", "esp32_2", "esp32_3")
    provides_scores = False

    def load(self):
        return

    def predict(self, window_df):
        last = window_df.iloc[-1]
        if last["esp32_1"] >= last["esp32_2"] and last["esp32_1"] >= last["esp32_3"]:
            label = "Bathroom_A" if last["esp32_1"] > 0.3 else "Bedroom_A"
        elif last["esp32_2"] >= last["esp32_3"]:
            label = "Bedroom_A"
        else:
            label = "Hallway"
        return ModelResult(
            raw_label=label,
            scores=None,
            model_id=self.model_id,
            display_name=self.display_name,
            provides_scores=False,
        )

# inside build_default_registry():
# registry.register(HeuristicAdapter())
```

Then launch:

```bash
python room_tracker.py --ui --model esp32_1_argmax
```

The browser payload does not change. New models only need to fill `ModelResult`.
