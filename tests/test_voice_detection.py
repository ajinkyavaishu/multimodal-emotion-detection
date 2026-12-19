"""Unit tests for voice emotion detection helpers and predictor."""

from __future__ import annotations

import importlib
import sys
import types
from unittest.mock import MagicMock, patch

import pytest


def _load_voice_module():
    """Import voice predict_emotion, stubbing heavy optional librosa if absent."""
    stubs: dict[str, types.ModuleType] = {}
    if "librosa" not in sys.modules:
        try:
            import librosa  # noqa: F401
        except ImportError:
            stubs["librosa"] = MagicMock()
    if "numpy" not in sys.modules:
        try:
            import numpy  # noqa: F401
        except ImportError:
            fake_np = types.ModuleType("numpy")
            fake_np.clip = lambda val, lo, hi: max(lo, min(hi, val))
            fake_np.mean = lambda seq: sum(seq) / len(seq)
            stubs["numpy"] = fake_np

    with patch.dict(sys.modules, stubs):
        sys.modules.pop("multimodal_emotion.voice_detection.predict_emotion", None)
        return importlib.import_module("multimodal_emotion.voice_detection.predict_emotion")


voice_mod = _load_voice_module()


def test_normalize_features_clips_to_unit_interval() -> None:
    raw = {
        "rms": 1.0,
        "pitch": -100.0,
        "zcr": 0.15,
        "centroid": 4000.0,
        "mfcc_var": 5000.0,
        "onset": 5.0,
    }
    norm = voice_mod._normalize_features(raw)
    assert norm["rms"] == 1.0
    assert norm["pitch"] == 0.0
    assert norm["zcr"] == pytest.approx(0.5)
    assert norm["centroid"] == pytest.approx(0.5)
    assert norm["mfcc_var"] == 1.0
    assert norm["onset"] == pytest.approx(0.5)


def test_score_profile_perfect_match_returns_one() -> None:
    sad_features = {
        "rms": 0.2,
        "pitch": 0.2,
        "zcr": 0.2,
        "centroid": 0.2,
        "mfcc_var": 0.2,
        "onset": 0.2,
    }
    score = voice_mod._score_profile(sad_features, voice_mod.EMOTION_PROFILES["sad"])
    assert score == pytest.approx(1.0)


def test_predict_voice_emotion_missing_file() -> None:
    result = voice_mod.predict_voice_emotion("does_not_exist_12345.wav")
    assert result.startswith("Error:")


def test_predict_voice_emotion_with_scores_missing_file() -> None:
    emotion, scores = voice_mod.predict_voice_emotion_with_scores("does_not_exist_12345.wav")
    assert emotion.startswith("Error:")
    assert scores == {}


def test_predict_voice_emotion_with_scores_returns_normalized_breakdown() -> None:
    fake_raw = {
        "rms": 0.03,
        "pitch": 200.0,
        "zcr": 0.04,
        "centroid": 1000.0,
        "mfcc_var": 200.0,
        "onset": 1.0,
    }
    with (
        patch.object(voice_mod.os.path, "exists", return_value=True),
        patch.object(voice_mod, "_extract_features", return_value=fake_raw),
    ):
        emotion, scores = voice_mod.predict_voice_emotion_with_scores("fake.wav")

    assert emotion == "sad"
    assert set(scores.keys()) == set(voice_mod.EMOTION_PROFILES.keys())
    assert sum(scores.values()) == pytest.approx(100.0, abs=0.5)
