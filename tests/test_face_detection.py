"""Unit tests for face emotion detection helpers and predictor."""

from __future__ import annotations

import importlib
import sys
import types
from unittest.mock import MagicMock, patch

import pytest


def _load_face_module():
    """Import face predict_emotion, stubbing heavy optional deps if unavailable."""
    fake_cv2 = MagicMock()
    fake_cv2.FONT_HERSHEY_SIMPLEX = 0
    fake_deepface_mod = types.ModuleType("deepface")
    fake_deepface_mod.DeepFace = MagicMock()

    stubs: dict[str, types.ModuleType] = {
        "cv2": fake_cv2,
        "deepface": fake_deepface_mod,
    }
    if "numpy" not in sys.modules:
        try:
            import numpy  # noqa: F401
        except ImportError:
            fake_np = types.ModuleType("numpy")
            fake_np.ndarray = object
            stubs["numpy"] = fake_np

    with patch.dict(sys.modules, stubs):
        sys.modules.pop("multimodal_emotion.face_detection.predict_emotion", None)
        return importlib.import_module("multimodal_emotion.face_detection.predict_emotion")


face_mod = _load_face_module()


@pytest.mark.parametrize(
    ("raw_label", "expected"),
    [
        ("happy", "happy"),
        ("FEAR", "fearful"),
        ("surprised", "surprise"),
        ("unknown_label", "neutral"),
    ],
)
def test_normalize_label(raw_label: str, expected: str) -> None:
    assert face_mod._normalize_label(raw_label) == expected


def test_smoothing_and_reset() -> None:
    face_mod.reset_smoothing()
    assert face_mod._get_smoothed_emotion({"happy": 90.0, "sad": 10.0}) == "happy"
    assert face_mod._get_smoothed_emotion({"happy": 80.0, "sad": 20.0}) == "happy"

    face_mod.reset_smoothing()
    assert face_mod._get_smoothed_emotion({"sad": 95.0, "happy": 5.0}) == "sad"


def test_detect_face_emotion_normalizes_deepface_output() -> None:
    face_mod.reset_smoothing()
    mock_result = [
        {
            "emotion": {"fear": 80.0, "happy": 10.0, "neutral": 10.0},
            "dominant_emotion": "fear",
            "region": {"x": 10, "y": 20, "w": 50, "h": 50},
        }
    ]
    with patch.object(face_mod.DeepFace, "analyze", return_value=mock_result):
        _, emotion, scores = face_mod.detect_face_emotion(frame=object(), use_smoothing=False)

    assert emotion == "fearful"
    assert scores["fearful"] == pytest.approx(80.0)
    assert set(scores.keys()) == face_mod.CANONICAL_EMOTIONS


def test_detect_face_emotion_falls_back_to_neutral_on_error() -> None:
    face_mod.reset_smoothing()
    with patch.object(face_mod.DeepFace, "analyze", side_effect=RuntimeError("boom")):
        _, emotion, scores = face_mod.detect_face_emotion(frame=object(), use_smoothing=False)

    assert emotion == "neutral"
    assert scores["neutral"] == pytest.approx(100.0)
