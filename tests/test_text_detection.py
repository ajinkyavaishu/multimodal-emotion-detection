"""Unit tests for text emotion detection helpers and predictor."""

from __future__ import annotations

import importlib
import sys
import types
from unittest.mock import MagicMock, patch

import pytest


def _load_text_module():
    """Import text predict_emotion without triggering network lexicon downloads."""
    fake_nltk = types.ModuleType("nltk")
    fake_data = types.SimpleNamespace(find=lambda _path: True)
    fake_download = MagicMock()
    fake_nltk.data = fake_data
    fake_nltk.download = fake_download

    fake_sentiment = types.ModuleType("nltk.sentiment")
    fake_sia_cls = MagicMock()
    fake_sentiment.SentimentIntensityAnalyzer = fake_sia_cls

    with patch.dict(
        sys.modules,
        {"nltk": fake_nltk, "nltk.sentiment": fake_sentiment},
    ):
        sys.modules.pop("multimodal_emotion.text_detection.predict_emotion", None)
        return importlib.import_module("multimodal_emotion.text_detection.predict_emotion")


text_mod = _load_text_module()


def test_tokenize_lowercases_and_preserves_contractions() -> None:
    assert text_mod._tokenize("I'm SO happy, aren't you?!") == ["i'm", "so", "happy", "aren't", "you"]


def test_detect_intensity_boosters_increases_for_caps_and_punctuation() -> None:
    base = text_mod._detect_intensity_boosters("hello world")
    boosted = text_mod._detect_intensity_boosters("HELLO WORLD!!!")
    assert base == 1.0
    assert boosted > base


def test_score_emotions_flips_happy_on_negation() -> None:
    tokens = text_mod._tokenize("I am not happy")
    scores = text_mod._score_emotions(tokens, booster=1.0)
    assert scores["sad"] > scores["happy"]


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("", "neutral"),
        ("   ", "neutral"),
    ],
)
def test_predict_text_emotion_empty_returns_neutral(text: str, expected: str) -> None:
    assert text_mod.predict_text_emotion(text) == expected


def test_predict_text_emotion_happy_with_mocked_vader() -> None:
    fake_sia = MagicMock()
    fake_sia.polarity_scores.return_value = {"compound": 0.85, "neg": 0.0, "neu": 0.2, "pos": 0.8}
    with patch.object(text_mod, "SentimentIntensityAnalyzer", return_value=fake_sia):
        assert text_mod.predict_text_emotion("I am so happy today!") == "happy"


def test_predict_text_emotion_angry_with_mocked_vader() -> None:
    fake_sia = MagicMock()
    fake_sia.polarity_scores.return_value = {"compound": -0.7, "neg": 0.6, "neu": 0.4, "pos": 0.0}
    with patch.object(text_mod, "SentimentIntensityAnalyzer", return_value=fake_sia):
        assert text_mod.predict_text_emotion("I am furious and angry!") == "angry"


def test_predict_text_emotion_fallback_to_vader_when_no_keywords() -> None:
    fake_sia = MagicMock()
    fake_sia.polarity_scores.return_value = {"compound": 0.75, "neg": 0.0, "neu": 0.3, "pos": 0.7}
    with patch.object(text_mod, "SentimentIntensityAnalyzer", return_value=fake_sia):
        assert text_mod.predict_text_emotion("xyz abc qqq") == "happy"
