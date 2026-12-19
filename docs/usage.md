# Usage Guide

## Running the Web App

Start Streamlit from the repository root (after installing with `pip install -r requirements.txt` and `pip install --no-deps -e .`):

```bash
streamlit run src/multimodal_emotion/app.py
```

### App Modules

1. **Dashboard (Fused)**
   - Adjust **Face**, **Voice**, and **Text** weight sliders in the sidebar.
   - Supply any combination of text, webcam snapshot, and `.wav` audio upload.
   - Click **Predict Combined Emotion** to view individual modality results and the normalized fused prediction.

2. **Face Detection**
   - **Live Camera:** Streams webcam video through WebRTC (`streamlit-webrtc`). DeepFace runs every 8th frame and averages scores over the last 5 frames.
   - **Single Photo:** Uses `st.camera_input` without temporal smoothing. Automatically used as a fallback if WebRTC/OpenCV is unavailable.

3. **Text Detection**
   - Enter any sentence and click **Analyze Text** to see the predicted emotion, plus an expander with quick sample sentences.

4. **Voice Detection**
   - Upload a `.wav` file and click **Analyze Audio** to inspect the predicted emotion and per-emotion confidence breakdown.

## Running Standalone Modules

### Face (local OpenCV webcam window)
Requires desktop `opencv-python` (not headless):
```bash
python -m multimodal_emotion.face_detection.predict_emotion
```
Press `q` to quit.

### Text (built-in test cases)
```bash
python -m multimodal_emotion.text_detection.predict_emotion
```

### Voice (single `.wav` file)
```bash
python -m multimodal_emotion.voice_detection.predict_emotion path/to/sample.wav
```

## Optional Model Training

The app uses pre-trained DeepFace weights plus heuristic voice/text engines by default. To experiment with custom ML models:

- **Voice (RAVDESS):** Place extracted `Actor_*` folders under `datasets/ravdess/`, then run:
  ```bash
  python -m multimodal_emotion.voice_detection.train_voice_model
  ```
  Outputs `models/voice_model.pkl`. (Without the dataset, it generates a demo artifact from random data.)

- **Text (demo Naive Bayes):**
  ```bash
  python -m multimodal_emotion.text_detection.train_text_model
  ```
  Outputs `models/text_model.pkl`.

- **Face (FER2013 CNN):** Download FER2013 into `datasets/fer2013/{train,test}`, uncomment the paths in `src/multimodal_emotion/face_detection/train_cnn.py`, and run:
  ```bash
  python -m multimodal_emotion.face_detection.train_cnn
  ```
  Outputs `models/face_model.h5`.

## Docker Deployment

```bash
docker build -t multimodal-emotion-detection .
docker run -p 8501:8501 multimodal-emotion-detection
```

Pass `-e PORT=8080 -p 8080:8080` to bind a custom port (e.g., on Render or Cloud Run).
