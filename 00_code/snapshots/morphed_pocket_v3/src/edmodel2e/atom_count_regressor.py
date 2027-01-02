from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import joblib
import numpy as np


REL_THRESHOLDS = (0.02, 0.05, 0.10, 0.15, 0.20, 0.30, 0.50)
ABS_THRESHOLDS = (0.25, 0.50, 0.75, 1.00, 1.25, 1.50, 2.00, 3.00, 5.00)
COUNT_FEATURE_NAMES = (
    "rel_count_0.02",
    "rel_count_0.05",
    "rel_count_0.1",
    "rel_count_0.15",
    "rel_count_0.2",
    "rel_count_0.3",
    "rel_count_0.5",
    "abs_count_0.25",
    "abs_count_0.5",
    "abs_count_0.75",
    "abs_count_1",
    "abs_count_1.25",
    "abs_count_1.5",
    "abs_count_2",
    "abs_count_3",
    "abs_count_5",
    "vmax",
    "sum_pos",
    "sum_abs_gt1",
    "sum_rel_gt_0.1",
    "mean_pos",
    "p95_pos",
    "p99_pos",
)

REFERENCE_INTERCEPT = 10.2304499716058
REFERENCE_COEFS = np.asarray(
    (
        -0.007114204344536043,
        0.0021565198021838527,
        0.004557195766669706,
        0.0013045563502453977,
        -0.00424959271772332,
        0.005624044961248895,
        0.001404950727041712,
        0.02295517644483288,
        0.029237772103816274,
        0.014820707515230331,
        0.007056651122599841,
        0.017952872916327325,
        0.016339625445683598,
        -0.007293342348766273,
        0.08208912831135301,
        -0.035502816187942286,
        1.117773719499091,
        -0.030662817156582572,
        -0.0027037519119761594,
        -0.009768576918398476,
        -70.76726990554849,
        10.294018450898452,
        0.3705371144289873,
    ),
    dtype=np.float64,
)


def compute_ed_count_features(ed: np.ndarray) -> dict[str, float]:
    ed = np.asarray(ed, dtype=np.float32)
    vmax = float(np.max(ed)) if ed.size else 0.0
    pos = ed[ed > 0.0]

    features: dict[str, float] = {}
    for threshold in REL_THRESHOLDS:
        features[f"rel_count_{threshold:g}"] = (
            float(np.count_nonzero(ed > (threshold * vmax)))
            if math.isfinite(vmax) and vmax > 0.0
            else 0.0
        )
    for threshold in ABS_THRESHOLDS:
        features[f"abs_count_{threshold:g}"] = float(np.count_nonzero(ed > threshold))

    features["vmax"] = vmax if math.isfinite(vmax) else 0.0
    if pos.size:
        features["sum_pos"] = float(np.sum(pos, dtype=np.float64))
        features["sum_abs_gt1"] = float(np.sum(ed[ed > 1.0], dtype=np.float64))
        features["sum_rel_gt_0.1"] = (
            float(np.sum(ed[ed > (0.1 * vmax)], dtype=np.float64))
            if math.isfinite(vmax) and vmax > 0.0
            else 0.0
        )
        features["mean_pos"] = float(np.mean(pos))
        features["p95_pos"] = float(np.percentile(pos, 95))
        features["p99_pos"] = float(np.percentile(pos, 99))
    else:
        features["sum_pos"] = 0.0
        features["sum_abs_gt1"] = 0.0
        features["sum_rel_gt_0.1"] = 0.0
        features["mean_pos"] = 0.0
        features["p95_pos"] = 0.0
        features["p99_pos"] = 0.0
    return features


def ed_count_feature_vector(ed: np.ndarray) -> np.ndarray:
    features = compute_ed_count_features(ed)
    return np.asarray([features[name] for name in COUNT_FEATURE_NAMES], dtype=np.float64)


def reference_raw_prediction(features: np.ndarray) -> np.ndarray:
    values = np.asarray(features, dtype=np.float64)
    return REFERENCE_INTERCEPT + values @ REFERENCE_COEFS


class EDAtomCountRegressor:
    def __init__(self, artifact: dict[str, Any]):
        feature_names = tuple(artifact.get("feature_names", ()))
        if feature_names != COUNT_FEATURE_NAMES:
            raise ValueError("Atom-count regressor feature schema does not match this code version.")
        self.estimator = artifact.get("estimator")
        self.learned_weight = float(artifact.get("learned_weight", 1.0))
        self.count_min = int(artifact.get("count_min", 4))
        self.count_max = int(artifact.get("count_max", 64))
        self.model_name = str(artifact.get("model_name", "unknown"))

    @classmethod
    def load(cls, path: str | Path) -> "EDAtomCountRegressor":
        return cls(joblib.load(path))

    def predict_features(self, features: np.ndarray) -> dict[str, float | int | str]:
        values = np.asarray(features, dtype=np.float64).reshape(1, -1)
        reference_raw = float(reference_raw_prediction(values)[0])
        if self.estimator is None:
            learned_raw = reference_raw
        else:
            learned_raw = float(self.estimator.predict(values)[0])
        raw = self.learned_weight * learned_raw + (1.0 - self.learned_weight) * reference_raw
        rounded = int(round(raw))
        selected = min(max(rounded, self.count_min), self.count_max)
        return {
            "selected_n": int(selected),
            "raw_prediction": float(raw),
            "rounded_prediction": int(rounded),
            "reference_prediction": float(reference_raw),
            "learned_prediction": float(learned_raw),
            "model_name": self.model_name,
        }

    def predict_ed(self, ed: np.ndarray) -> dict[str, float | int | str]:
        return self.predict_features(ed_count_feature_vector(ed))

    def predict_path(self, path: str | Path) -> dict[str, float | int | str]:
        return self.predict_ed(np.load(path))
