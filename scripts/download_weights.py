"""Pre-download DeepFace Emotion model weights before serving the app."""

from deepface import DeepFace


def download_emotion_model() -> None:
    """Download and cache the DeepFace Emotion model weights."""
    print("Downloading DeepFace Emotion model weights...")
    try:
        DeepFace.build_model("Emotion")
        print("Successfully downloaded Emotion model.")
    except Exception as exc:
        print(f"Error downloading model: {exc}")


if __name__ == "__main__":
    download_emotion_model()
