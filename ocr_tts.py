"""OCR -> Text -> Speech using EasyOCR and pyttsx3.

Usage:
  python ocr_tts.py --image path/to/image.jpg --speak
  python ocr_tts.py --camera 0 --speak   # capture one frame from webcam and read
"""

import argparse
from typing import Optional

import cv2
import easyocr

from morsecomm.tts import TTS


def read_text_from_image(image_bgr) -> str:
    reader = easyocr.Reader(["en"], gpu=False)
    result = reader.readtext(image_bgr)
    lines = []
    for (_, _text, conf) in result:
        if conf >= 0.3:
            lines.append(_text)
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", help="Path to an image file")
    parser.add_argument("--camera", type=int, help="Webcam index to capture a single frame")
    parser.add_argument("--speak", action="store_true", help="Speak the recognized text")
    args = parser.parse_args()

    if not args.image and args.camera is None:
        parser.error("Provide --image or --camera")

    if args.image:
        image_bgr = cv2.imread(args.image)
        if image_bgr is None:
            raise SystemExit(f"Could not read image: {args.image}")
    else:
        cap = cv2.VideoCapture(args.camera)
        try:
            ok, frame = cap.read()
            if not ok:
                raise SystemExit("Could not capture frame from camera")
            image_bgr = frame
        finally:
            cap.release()

    # Optional: Display the image
    cv2.imshow("Image", image_bgr)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

    text = read_text_from_image(image_bgr)
    print(text)

    if args.speak and text.strip():
        try:
            TTS().say(text)
        except Exception as e:
            print(f"Error in TTS: {e}")


if __name__ == "__main__":
    main()


