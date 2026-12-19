FROM python:3.11-slim

WORKDIR /app

# Install system dependencies needed for audio processing and OpenCV
RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg \
    libsndfile1 \
    libgl1 \
    && rm -rf /var/lib/apt/lists/*

# Install Python dependencies
COPY requirements.txt pyproject.toml ./
RUN pip install --no-cache-dir -r requirements.txt

# Copy application source and helper scripts
COPY src/ ./src/
COPY scripts/ ./scripts/
COPY models/ ./models/
RUN pip install --no-cache-dir --no-deps -e .

# Pre-download DeepFace models so the first request does not time out
RUN python scripts/download_weights.py

# Start Streamlit, binding to the PORT environment variable provided by the host
CMD ["sh", "-c", "streamlit run src/multimodal_emotion/app.py --server.port ${PORT:-8501} --server.address 0.0.0.0"]
