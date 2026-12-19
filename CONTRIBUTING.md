# Contributing to Multimodal Emotion Detection

Thank you for contributing! These guidelines help keep the codebase clean, tested, and easy to review.

## Development Workflow

1. **Fork the repository** on GitHub and clone your fork:
   ```bash
   git clone https://github.com/<your-username>/multimodal-emotion-detection.git
   cd multimodal-emotion-detection
   ```

2. **Set up your environment:**
   ```bash
   python -m venv venv
   source venv/bin/activate  # Windows: .\venv\Scripts\Activate.ps1
   pip install --upgrade pip
   pip install -r requirements.txt
   pip install -e ".[dev]" --no-deps
   pre-commit install
   ```

3. **Create a branch** off `main`:
   ```bash
   git checkout -b feat/short-description
   ```
   Use clear prefixes: `feat/`, `fix/`, `docs/`, `refactor/`, `test/`, `chore/`, `ci/`.

4. **Make your changes:**
   - Application modules live under `src/multimodal_emotion/`.
   - Helper scripts live under `scripts/`.
   - Tests live under `tests/`.
   - Documentation lives under `docs/` and `README.md`.
   - Never commit secrets, `.env` files, API keys, datasets, or large unapproved model weights (use Git LFS if approved).

5. **Run checks locally:**
   ```bash
   ruff check src tests scripts
   ruff format --check src tests scripts
   pytest
   ```

6. **Commit using [Conventional Commits](https://www.conventionalcommits.org/):**
   ```text
   <type>(optional scope): <short imperative summary>
   ```
   Examples: `feat: add soft probability output to text predictor`, `fix: clean up temp wav files after prediction`, `test: cover negation edge cases`.

7. **Open a Pull Request** against `main` using the PR template. Explain what changed, why, and how you tested it.

## Reporting Bugs & Requesting Features

Use the issue templates under `.github/ISSUE_TEMPLATE/`. Please also read our [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md) before participating.
