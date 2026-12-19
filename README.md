# Multimodal Emotion Detection (Python)

Real-time emotion detection system that fuses **Face**, **Voice**, and **Text** inputs into a single weighted prediction via an interactive Streamlit web app.

[![CI](https://github.com/ajinkyavaishu/multimodal-emotion-detection/actions/workflows/ci.yml/badge.svg)](https://github.com/ajinkyavaishu/multimodal-emotion-detection/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://github.com/ajinkyavaishu/multimodal-emotion-detection/blob/main/LICENSE)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://www.python.org/downloads/)
[![Last Commit](https://img.shields.io/github/last-commit/ajinkyavaishu/multimodal-emotion-detection)](https://github.com/ajinkyavaishu/multimodal-emotion-detection/commits/main)

## Demo

<!-- TODO: Replace with a real screenshot or GIF after running the app -->
> **Demo Placeholder:** Capture a screenshot or short GIF of the Streamlit dashboard and save it to `assets/demo.gif` (or `docs/images/dashboard.png`), then replace this block with:
>
> ```markdown
> ![Multimodal Emotion Detection Demo](assets/demo.gif)
> ```

## Problem Statement

Single-modality emotion recognition often struggles with ambiguous inputs—for example, sarcastic text, poor webcam lighting, or monotone speech. This project combines facial expressions, acoustic speech features, and text sentiment/keywords through configurable weighted fusion to produce a more robust emotion prediction in a single interface.

## Key Features

- **Face Emotion Detection (Live & Photo):** Uses `streamlit-webrtc` + DeepFace (`enforce_detection=False`) analyzing every 8th frame with a 5-frame temporal smoothing buffer, plus a single-photo fallback mode.
- **Voice Emotion Detection:** Extracts 6 Librosa acoustic features (RMS energy, pitch F0, zero-crossing rate, spectral centroid, MFCC variance, and onset strength), normalizes them to `[0, 1]`, and scores them against emotion profiles.
- **Text Emotion Detection:** Combines a 7-emotion keyword lexicon with negation flipping (3-token window), intensity boosters (ALL CAPS, `!`, repeated punctuation), repeated-letter excitement detection, and NLTK VADER sentiment.
- **Weighted Multimodal Fusion Dashboard:** Combines normalized scores across available modalities (default weights: Face 45%, Voice 35%, Text 20%), adjustable live from the sidebar.
- **Optional Training Scripts:** Includes standalone trainers for a Keras CNN on FER2013, a Naive Bayes text classifier, and a Random Forest voice classifier on RAVDESS.
- **Container-Ready:** Ships with a `Dockerfile` and `packages.txt` for Streamlit Cloud or Docker deployment.

## Tech Stack

| Layer | Libraries / Models Used |
| --- | --- |
| **Web UI & Streaming** | `streamlit`, `streamlit-webrtc`, `av`, `tornado` |
| **Face Analysis** | `deepface` (pre-trained `Emotion` model), `opencv-python-headless`, `Pillow`, `tensorflow-cpu`, `tf-keras` |
| **Voice Analysis** | `librosa`, `soundfile`, `numpy` |
| **Text Analysis** | `nltk` (`vader_lexicon`), Python `re` |
| **Optional ML Training** | `scikit-learn` (`RandomForestClassifier`, `MultinomialNB`), `pandas`, TensorFlow/Keras CNN |
| **Tooling & CI** | `pytest`, `ruff`, `pre-commit`, GitHub Actions, Docker |

## Architecture Overview

```mermaid
flowchart LR
    subgraph Inputs["User Inputs"]
        F["Webcam / Photo Frame"]
        V["Audio Upload (.wav)"]
        T["Text Input"]
    end

    subgraph Modules["Modality Predictors (src/multimodal_emotion)"]
        FD["face_detection.predict_emotion<br/>DeepFace + 5-Frame Smoothing"]
        VD["voice_detection.predict_emotion<br/>6 Acoustic Features + Profile Fit"]
        TD["text_detection.predict_emotion<br/>Keyword Lexicon + Negation + VADER"]
    end

    subgraph Fusion["Streamlit App (app.py)"]
        W["Weighted Score Fusion<br/>Default: Face 45% · Voice 35% · Text 20%"]
        UI["Confidence Bars & Final Emotion"]
    end

    F --> FD --> W
    V --> VD --> W
    T --> TD --> W
    W --> UI
```

See [docs/architecture.md](docs/architecture.md) for module responsibilities, data flow, and design decisions.

## Installation

### Prerequisites
- Python **3.11+**
- System packages for audio/video (Linux/Docker): `ffmpeg`, `libsndfile1`, `libgl1`

### Local Setup

```bash
git clone https://github.com/ajinkyavaishu/multimodal-emotion-detection.git
cd multimodal-emotion-detection

python -m venv venv
# Windows (PowerShell)
.\venv\Scripts\Activate.ps1
# macOS / Linux
source venv/bin/activate

pip install --upgrade pip
pip install -r requirements.txt
pip install --no-deps -e .
```

> **Windows note:** On desktop Windows, `opencv-python` can be used in place of `opencv-python-headless` if you want to run the standalone OpenCV webcam script (`predict_emotion.py`).

### Optional: Pre-download DeepFace Weights

```bash
python scripts/download_weights.py
```

## Usage

### Run the Streamlit Web App

```bash
streamlit run src/multimodal_emotion/app.py
```

Open **http://localhost:8501** in your browser. See [docs/usage.md](docs/usage.md) for module walkthroughs, Docker commands, and optional model training instructions.

### Run with Docker

```bash
docker build -t multimodal-emotion-detection .
docker run -p 8501:8501 multimodal-emotion-detection
```

### Quick Smoke Script

```bash
python scripts/smoke_test.py
```

## Dataset and Model Notes

### Default Inference Engines (No Dataset Required)
- **Face:** Pre-trained DeepFace `Emotion` model (downloaded automatically on first run or via `scripts/download_weights.py`).
- **Voice:** Heuristic acoustic profile matching over 6 normalized Librosa features (no trained model required at inference time). Note: `models/voice_model.pkl` is an optional Random Forest artifact generated by `train_voice_model.py` and is **not** currently wired into `predict_emotion.py`.
- **Text:** Rule-based keyword lexicon with negation flipping + NLTK VADER sentiment (`vader_lexicon`).

### Optional Training Datasets
- **FER2013** (for `face_detection/train_cnn.py`): Grayscale 48×48 facial expression images (7 classes). Not included in this repo.
- **RAVDESS** (for `voice_detection/train_voice_model.py`): [Ryerson Audio-Visual Database of Emotional Speech and Song](https://zenodo.org/record/1188976). Not included in this repo. If absent, the trainer falls back to synthetic random data for demonstration only.
- **Text sample data** (for `text_detection/train_text_model.py`): 18 inline demo sentences (not intended for production accuracy).

### Evaluation Metrics
- **Face (DeepFace):** `TODO: add evaluated accuracy/F1 and benchmark dataset details`
- **Voice (Acoustic Profile Heuristic):** `TODO: add evaluated accuracy/F1 on held-out RAVDESS split`
- **Text (Lexicon + VADER):** `TODO: add evaluated accuracy/F1 on labeled emotion test set`
- **Multimodal Fusion:** `TODO: add comparative metrics (single-modality vs. fused)`

### Limitations
- Heuristic voice and text scorers are sensitive to microphone gain, background noise, sarcasm, slang, and non-English input.
- The text predictor outputs a hard top-1 vote in the fusion dashboard (100% weight on the predicted class) rather than soft class probabilities.
- Temporal smoothing in live webcam mode uses module-level shared state (`_emotion_history`), which is best suited for single-session demos.
- `enforce_detection=False` in DeepFace prevents crashes when no face is visible, but can produce noisy `neutral`/arbitrary predictions on empty frames.

### Ethical & Privacy Notes
- **Facial & Voice Biometric Data:** Webcam frames and voice recordings are sensitive personal data. Process locally or obtain explicit informed consent before capturing or storing audio/video.
- **Temporary Files:** Uploaded `.wav` files are written temporarily to disk (`temp_uploaded.wav`, `temp_multi.wav`) and ignored by git. Clean them up or isolate per session in multi-user deployments.
- **Bias & Fairness:** Emotion recognition models trained on public datasets (such as FER2013 and acted speech corpora like RAVDESS) can exhibit accuracy disparities across skin tones, ages, genders, accents, neurotypes, and cultural expressions. Do **not** use this system for high-stakes decisions (hiring, surveillance, law enforcement, or clinical diagnosis).

## Project Structure

```text
multimodal-emotion-detection/
├── .github/
│   ├── ISSUE_TEMPLATE/
│   │   ├── bug_report.md
│   │   └── feature_request.md
│   ├── pull_request_template.md
│   └── workflows/
│       └── ci.yml                # Lint + pytest matrix workflow
├── assets/                       # Small demo images / GIFs
├── docs/
│   ├── architecture.md           # System design and data flow
│   ├── usage.md                  # Detailed usage, Docker, and training guide
│   └── images/                   # Documentation screenshots
├── models/
│   └── voice_model.pkl           # Optional pre-saved Random Forest artifact (554 KB)
├── scripts/
│   ├── download_weights.py       # Pre-downloads DeepFace Emotion weights
│   └── smoke_test.py             # Manual smoke check for text & voice
├── src/
│   └── multimodal_emotion/
│       ├── __init__.py
│       ├── app.py                # Streamlit UI and weighted fusion engine
│       ├── face_detection/
│       │   ├── __init__.py
│       │   ├── predict_emotion.py
│       │   └── train_cnn.py
│       ├── text_detection/
│       │   ├── __init__.py
│       │   ├── predict_emotion.py
│       │   └── train_text_model.py
│       └── voice_detection/
│           ├── __init__.py
│           ├── predict_emotion.py
│           └── train_voice_model.py
├── tests/
│   ├── __init__.py
│   ├── test_face_detection.py
│   ├── test_text_detection.py
│   └── test_voice_detection.py
├── .dockerignore
├── .gitattributes
├── .gitignore
├── .pre-commit-config.yaml
├── CHANGELOG.md
├── CODE_OF_CONDUCT.md
├── CONTRIBUTING.md
├── Dockerfile
├── LICENSE
├── packages.txt
├── pyproject.toml
├── requirements.txt
└── SECURITY.md
```

## Testing

Install development dependencies and run the test suite and linter:

```bash
pip install -e ".[dev]" --no-deps
pytest
ruff check src tests scripts
```

## Roadmap

- [ ] Add demo GIF/screenshots to `assets/`
- [ ] Benchmark each modality and fused pipeline on labeled validation splits
- [ ] Return full soft probability distributions from `text_detection.predict_emotion` for smoother fusion
- [ ] Wire optional trained ML models (`voice_model.pkl`, `text_model.pkl`, `face_model.h5`) behind a model-selection toggle
- [ ] Isolate temporal smoothing state per WebRTC session and clean up temporary `.wav` files automatically

## Contributing

Contributions are welcome! Please review [CONTRIBUTING.md](CONTRIBUTING.md) and our [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md).

## License

Licensed under the MIT License. See [LICENSE](LICENSE) for details.

## Contact

- **Author:** ajinkyavaishu
- **Email:** ajinkyaingole328@gmail.com
- **GitHub:** [https://github.com/ajinkyavaishu](https://github.com/ajinkyavaishu)
- **Repository:** [https://github.com/ajinkyavaishu/multimodal-emotion-detection](https://github.com/ajinkyavaishu/multimodal-emotion-detection)
