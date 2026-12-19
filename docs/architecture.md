# Architecture

## Overview

`multimodal-emotion-detection` follows a modular `src/` package layout where each modality exposes an independent predictor returning predictions normalized to a shared 7-emotion vocabulary:

```text
happy | sad | angry | neutral | fearful | surprise | disgust
```

The Streamlit entry point (`src/multimodal_emotion/app.py`) lazily imports heavy modality dependencies only when needed and combines available modality outputs using normalized weighted score fusion.

## Module Breakdown

### 1. `multimodal_emotion.app`
- **Role:** Web interface, lazy dependency loading, WebRTC frame processor (`EmotionVideoProcessor`), and weighted fusion dashboard.
- **Fusion formula:**
  ```text
  fused[e] = sum(weight[m] * prob[m][e] for m in active_modalities) / sum(weight[m] for m in active_modalities)
  ```
- **Default weights:** Face `0.45`, Voice `0.35`, Text `0.20` (normalized dynamically from sidebar sliders and re-normalized over whichever modalities are actually provided).

### 2. `multimodal_emotion.face_detection`
- **`predict_emotion.py`**
  - Wraps `DeepFace.analyze(frame, actions=['emotion'], enforce_detection=False, silent=True)`.
  - Maps DeepFace labels (`fear` → `fearful`, `surprised` → `surprise`, etc.) to the canonical vocabulary via `DEEPFACE_TO_STANDARD`.
  - Maintains a 5-frame rolling buffer (`deque(maxlen=5)`) to reduce prediction flicker during live video.
  - Draws a bounding box and emotion label directly on the returned frame when a face region (`w > 0`, `h > 0`) is returned.
  - On exception, logs the error and falls back to `neutral` with score `100.0`.
- **`train_cnn.py`**
  - Optional standalone Keras CNN trainer targeting 48×48 grayscale FER2013 directories (`train/` and `val/`).
  - Three Conv2D/MaxPool/Dropout blocks → Flatten → Dense(256) → Dropout(0.5) → Softmax.

### 3. `multimodal_emotion.voice_detection`
- **`predict_emotion.py`**
  - Extracts 6 acoustic features via `librosa`: RMS energy, mean voiced pitch (`piptrack`), zero-crossing rate, spectral centroid, mean MFCC variance (13 coefficients), and mean onset strength.
  - Clips and scales each feature linearly to `[0, 1]` against fixed speech ranges so inputs stay comparable across microphones.
  - Scores each of 6 emotion profiles (`angry`, `happy`, `sad`, `fearful`, `surprise`, `neutral`) using a linear range-fit metric: `1.0` inside `[lo, hi]`, decaying linearly outside by distance over half-width.
  - `predict_voice_emotion_with_scores()` normalizes raw profile scores into percentage-style confidence values for display and fusion.
- **`train_voice_model.py`**
  - Optional Random Forest trainer reading RAVDESS `.wav` filenames (3rd hyphenated token encodes emotion) and extracting 180 features (40 MFCC + 12 chroma + 128 mel spectrogram means).
  - Falls back to synthetic random data if `datasets/ravdess/` is not present.

### 4. `multimodal_emotion.text_detection`
- **`predict_emotion.py`**
  - Ensures NLTK's `vader_lexicon` is available (downloaded quietly on first run if absent).
  - Tokenizes lowercase words/contractions (`re.findall(r"[a-z']+", ...)`).
  - Detects intensity multipliers from exclamation marks, ALL CAPS tokens, and repeated punctuation (`!?`).
  - Scores keyword matches across 7 emotions with a 3-token negation window (`NEGATION_FLIP`).
  - Applies VADER compound/negative polarity as a secondary tiebreaker, plus repeated-letter excitement (`"yesss"`) and short blunt text heuristics.
- **`train_text_model.py`**
  - Optional scikit-learn pipeline (`CountVectorizer` → `TfidfTransformer` → `MultinomialNB`) trained on an 18-example inline sample dataset.

### 5. `scripts/`
- **`download_weights.py`:** Pre-fetches DeepFace's `Emotion` weights during Docker image builds so the first live request does not time out.
- **`smoke_test.py`:** Minimal manual check calling `predict_text_emotion` and `predict_voice_emotion`.

## Key Design Decisions

| Decision | Rationale |
| --- | --- |
| **`src/` package layout** | Prevents accidental imports from the repo root and aligns with `pyproject.toml` editable installs and pytest discovery. |
| **Lazy imports in `app.py`** | Avoids loading TensorFlow/DeepFace/OpenCV when the user only uses the Text or Voice module, reducing startup latency and allowing graceful fallback when webcam/OpenCV libs are unavailable. |
| **Canonical emotion vocabulary** | Standardizes label differences across DeepFace (`fear`), RAVDESS (`surprised`), and heuristic profiles (`fearful`, `surprise`). |
| **Heuristic default inference** | Lets the app run immediately without committing large datasets or trained model binaries to git. |
| **Graceful CI mocking** | Tests mock heavyweight external services (`DeepFace`, `SentimentIntensityAnalyzer`, `librosa.load`) so CI completes fast across Python 3.11–3.13 without GPU or network downloads. |
