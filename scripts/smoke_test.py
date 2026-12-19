"""Quick manual smoke script for text and voice emotion predictors."""

import sys
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parent.parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from multimodal_emotion.text_detection.predict_emotion import predict_text_emotion  # noqa: E402
from multimodal_emotion.voice_detection.predict_emotion import predict_voice_emotion  # noqa: E402


def main() -> None:
    """Run manual smoke checks for text and voice modules."""
    print("Testing Text:")
    print(predict_text_emotion("I am so angry right now"))

    print("Testing Voice with non-existent file:")
    print(predict_voice_emotion("non_existent.wav"))


if __name__ == "__main__":
    main()
