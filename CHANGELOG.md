# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.1.0] - 2026-12-19

### Added
- Reorganized codebase into `src/multimodal_emotion/` package layout with `scripts/`, `tests/`, `docs/`, and `assets/`.
- Added `pyproject.toml`, pinned `requirements.txt`, MIT `LICENSE`, `CONTRIBUTING.md`, `CODE_OF_CONDUCT.md`, `SECURITY.md`, and `CHANGELOG.md`.
- Added architecture and usage documentation (`docs/architecture.md`, `docs/usage.md`) and updated `README.md` with Mermaid architecture diagram, badges, and ethical/privacy notes.
- Added GitHub issue templates and pull request template.
- Added pytest unit test suite for face, text, and voice detection core helpers.
- Added Ruff linting/formatting config, `.pre-commit-config.yaml`, `.gitattributes`, and GitHub Actions CI matrix workflow.

### Changed
- Updated `Dockerfile` to target Python 3.11 and run `scripts/download_weights.py` and `src/multimodal_emotion/app.py`.
- Added type hints and docstrings to public functions across modules without changing behavior.

### Baseline (Prior to v0.1.0)
- Initial Streamlit multimodal emotion detection app combining Face (DeepFace + WebRTC), Voice (Librosa 6-feature acoustic profiling), and Text (keyword lexicon + negation + NLTK VADER) via configurable weighted fusion.
- Optional training scripts for FER2013 CNN, RAVDESS Random Forest, and demo Naive Bayes text classifier.
