"""Live model adapters for the room tracker and dashboard.

Each adapter hides training, preprocessing, and artifact loading, then
returns the same ModelResult shape: a canonical room label plus optional
per-class scores. The tracker and browser never read model-specific
fields.

To add a model
--------------
1. Subclass ``ModelAdapter`` (see the example at the bottom of
   ``models/README.md``).
2. Declare ``model_id``, ``display_name``, ``history_samples``,
   ``feature_names``, and ``provides_scores``.
3. Implement ``load()`` and ``predict(window_df)``.
4. Register it in ``build_default_registry()``.
5. Launch with ``python room_tracker.py --model your_id``.

To update a saved artifact, change ``artifact_path`` on the adapter (or
the file it loads) and keep ``load()`` as the only place that reads it.
The current Random Forest and logistic regression adapters retrain from
``training_data/apartment_training_data.csv`` on every launch, matching
the existing ``room_tracker.py`` behavior. They do **not** load the
stale pickles under ``models/``.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

CANONICAL_LABELS = (
    "No_Movement",
    "Hallway",
    "Bedroom_A",
    "Bathroom_A",
)

WINDOW_FEATURE_NAMES = [
    f"{sensor}_{stat}"
    for sensor in ("esp32_1", "esp32_2", "esp32_3")
    for stat in ("mean", "std", "min", "max", "range")
]


@dataclass
class ModelResult:
    """Normalized inference result shared by every live model."""

    raw_label: str
    scores: dict[str, float] | None
    model_id: str
    display_name: str
    provides_scores: bool

    def __post_init__(self):
        if self.raw_label not in CANONICAL_LABELS:
            raise ValueError(
                f"Model {self.model_id} returned non-canonical label "
                f"{self.raw_label!r}. Use one of {CANONICAL_LABELS}."
            )
        if self.scores is None:
            self.provides_scores = False
            return

        self.scores = {
            label: float(self.scores.get(label, 0.0))
            for label in CANONICAL_LABELS
        }
        self.provides_scores = True


class ModelAdapter(ABC):
    """One live occupancy model."""

    model_id: str
    display_name: str
    history_samples: int
    feature_names: tuple[str, ...] | list[str]
    provides_scores: bool
    artifact_path: str | Path | None = None

    @abstractmethod
    def load(self) -> None:
        """Train or load artifacts. Called once before live inference."""

    @abstractmethod
    def predict(self, window_df: pd.DataFrame) -> ModelResult:
        """Run inference on a causal sensor window.

        ``window_df`` has one row per sample and columns esp32_1/2/3.
        Use only this window; do not read future samples.
        """

    def describe(self) -> dict:
        return {
            "id": self.model_id,
            "name": self.display_name,
            "has_scores": bool(self.provides_scores),
            "history_samples": int(self.history_samples),
            "feature_names": list(self.feature_names),
            "artifact_path": (
                None if self.artifact_path is None else str(self.artifact_path)
            ),
        }


class ModelRegistry:
    def __init__(self):
        self._adapters: dict[str, ModelAdapter] = {}

    def register(self, adapter: ModelAdapter) -> ModelAdapter:
        if adapter.model_id in self._adapters:
            raise ValueError(
                f"Duplicate model id {adapter.model_id!r}"
            )
        self._adapters[adapter.model_id] = adapter
        return adapter

    def get(self, model_id: str) -> ModelAdapter:
        try:
            return self._adapters[model_id]
        except KeyError as exc:
            known = ", ".join(self.available()) or "(none)"
            raise KeyError(
                f"Unknown model {model_id!r}. Registered: {known}"
            ) from exc

    def available(self) -> list[str]:
        return list(self._adapters)

    def names(self) -> dict[str, str]:
        return {
            model_id: adapter.display_name
            for model_id, adapter in self._adapters.items()
        }


class SklearnWindowAdapter(ModelAdapter):
    """Windowed scikit-learn classifier trained at launch.

    Training, scaling, and estimator construction stay inside this
    adapter. If ``artifact_path`` is set and the file exists, ``load()``
    reads that pickle instead of retraining.
    """

    def __init__(
        self,
        model_id,
        display_name,
        *,
        train_fn,
        extract_features,
        history_samples,
        feature_names=None,
        provides_scores=True,
        artifact_path=None,
        load_artifact_fn=None,
    ):
        self.model_id = model_id
        self.display_name = display_name
        self.history_samples = int(history_samples)
        self.feature_names = list(
            feature_names if feature_names is not None else WINDOW_FEATURE_NAMES
        )
        self.provides_scores = provides_scores
        self.artifact_path = artifact_path
        self._train_fn = train_fn
        self._extract_features = extract_features
        self._load_artifact_fn = load_artifact_fn
        self._model = None

    def load(self) -> None:
        path = (
            Path(self.artifact_path)
            if self.artifact_path is not None
            else None
        )
        if path is not None and path.exists() and self._load_artifact_fn:
            self._model = self._load_artifact_fn(path)
            return
        self._model = self._train_fn()

    def predict(self, window_df: pd.DataFrame) -> ModelResult:
        if self._model is None:
            raise RuntimeError(
                f"Model {self.model_id} was not loaded"
            )
        if len(window_df) < self.history_samples:
            raise ValueError(
                f"{self.display_name} needs "
                f"{self.history_samples} samples, got {len(window_df)}"
            )

        features = self._extract_features(window_df)
        x = np.asarray([features], dtype=float)

        scores = None
        if self.provides_scores and hasattr(self._model, "predict_proba"):
            probability_array = self._model.predict_proba(x)[0]
            scores = {
                str(class_name): float(probability)
                for class_name, probability in zip(
                    self._model.classes_,
                    probability_array,
                )
            }
            raw_label = max(scores, key=scores.get)
        else:
            raw_label = str(self._model.predict(x)[0])
            scores = None

        return ModelResult(
            raw_label=raw_label,
            scores=scores,
            model_id=self.model_id,
            display_name=self.display_name,
            provides_scores=scores is not None,
        )


def build_default_registry(
    *,
    extract_features,
    train_random_forest,
    train_logistic_regression,
    history_samples,
    feature_names=None,
):
    """Register the shipping live models.

    Both current adapters reuse the 2.5s / 15-feature window and retrain
    from the static apartment CSV. They do not consume the bathroom
    crossing detector.
    """

    names = list(
        feature_names if feature_names is not None else WINDOW_FEATURE_NAMES
    )
    registry = ModelRegistry()
    registry.register(
        SklearnWindowAdapter(
            "random_forest",
            "Random Forest",
            train_fn=train_random_forest,
            extract_features=extract_features,
            history_samples=history_samples,
            feature_names=names,
            provides_scores=True,
        )
    )
    registry.register(
        SklearnWindowAdapter(
            "logistic_regression",
            "Logistic Regression",
            train_fn=train_logistic_regression,
            extract_features=extract_features,
            history_samples=history_samples,
            feature_names=names,
            provides_scores=True,
        )
    )
    return registry
