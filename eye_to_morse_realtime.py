"""
Webcam eye-blink → Morse → text demo (baseline heuristic):

- Uses MediaPipe Face Mesh to detect eye aspect ratio (EAR) for both eyes
- Short blink → dot, long blink → dash
- Inter-symbol pause → separates symbols within a letter
- Longer pause → ends the letter, decodes to text

This is a heuristic baseline; replace with an ML classifier (LSTM/CNN) later.
"""

import time
import argparse
from collections import deque
from typing import Deque, Tuple

import cv2
try:
    import mediapipe as mp  # type: ignore
    MEDIAPIPE_AVAILABLE = True
except Exception:  # pragma: no cover
    mp = None  # type: ignore
    MEDIAPIPE_AVAILABLE = False
import numpy as np

from morsecomm.utils import decode_morse_sequence, INVERSE_MORSE_CODE
from morsecomm.tts import TTS


# Tunables (tweak per user/camera)
EAR_BLINK_THRESHOLD = 0.21  # lower means stricter blink detection
DOT_MAX_DURATION_S = 0.20
DASH_MIN_DURATION_S = 0.35
LETTER_GAP_S = 0.60
WORD_GAP_S = 1.20
SMOOTHING_WINDOW = 3


mp_face_mesh = mp.solutions.face_mesh if MEDIAPIPE_AVAILABLE else None


def eye_aspect_ratio(landmarks: np.ndarray, eye_indices: Tuple[int, ...]) -> float:
    # EAR = (|p2-p6| + |p3-p5|) / (2 * |p1-p4|)
    p = landmarks[list(eye_indices)]
    def dist(a, b):
        return np.linalg.norm(p[a] - p[b])

    # Using MediaPipe eye indices set (approximate)
    vertical = dist(1, 5) + dist(2, 4)
    horizontal = 2.0 * dist(0, 3)
    if horizontal <= 1e-6:
        return 0.0
    return float(vertical / horizontal)


# Approx eye landmark indices for left and right eye regions within a subset (see docs)
LEFT_EYE = (33, 160, 158, 133, 153, 144)
RIGHT_EYE = (362, 385, 387, 263, 373, 380)


def _open_camera(preferred_index: int | None) -> cv2.VideoCapture | None:
    if preferred_index is not None:
        cap = cv2.VideoCapture(preferred_index)
        if cap.isOpened():
            return cap
        cap.release()
        return None
    # try a few indices
    for idx in (0, 1, 2, 3):
        cap = cv2.VideoCapture(idx)
        if cap.isOpened():
            return cap
        cap.release()
    return None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--camera", type=int, help="Webcam index (optional)")
    args = parser.parse_args()

    cap = _open_camera(args.camera if hasattr(args, "camera") else None)

    tts = TTS()

    morse_symbols: Deque[str] = deque()
    current_symbol = ""
    decoded_text = ""

    blink_active = False
    blink_start_t = 0.0
    last_activity_t = time.time()

    ear_deque: Deque[float] = deque(maxlen=SMOOTHING_WINDOW)

    if MEDIAPIPE_AVAILABLE and mp_face_mesh is not None and cap is not None:
        with mp_face_mesh.FaceMesh(
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        ) as face_mesh:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break

                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                result = face_mesh.process(frame_rgb)

                h, w = frame.shape[:2]

                ear = None
                if result.multi_face_landmarks:
                    face_lm = result.multi_face_landmarks[0]
                    pts = np.array([[lm.x * w, lm.y * h] for lm in face_lm.landmark], dtype=np.float32)
                    left_ear = eye_aspect_ratio(pts, LEFT_EYE)
                    right_ear = eye_aspect_ratio(pts, RIGHT_EYE)
                    ear = (left_ear + right_ear) / 2.0
                    ear_deque.append(ear)

                smoothed_ear = float(np.mean(ear_deque)) if ear_deque else 0.4

                now = time.time()
                if ear is not None:
                    if smoothed_ear < EAR_BLINK_THRESHOLD:
                        if not blink_active:
                            blink_active = True
                            blink_start_t = now
                        last_activity_t = now
                    else:
                        if blink_active:
                            duration = now - blink_start_t
                            if duration <= DOT_MAX_DURATION_S:
                                morse_symbols.append(".")
                                current_symbol = ""
                            elif duration >= DASH_MIN_DURATION_S:
                                morse_symbols.append("-")
                                current_symbol = ""
                            blink_active = False
                            last_activity_t = now

                # Handle gaps to delimit letters/words
                gap = now - last_activity_t
                if not blink_active and morse_symbols and gap > LETTER_GAP_S:
                    # finalize a letter
                    symbol_str = "".join(morse_symbols)
                    letter = INVERSE_MORSE_CODE.get(symbol_str, "?")
                    decoded_text += letter
                    morse_symbols.clear()
                    current_symbol = ""
                    last_activity_t = now

                if not blink_active and gap > WORD_GAP_S and decoded_text and not decoded_text.endswith(" "):
                    decoded_text += " "

                # Draw UI
                cv2.putText(frame, f"EAR: {smoothed_ear:.2f}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,0), 2)
                cv2.putText(frame, f"Morse: {''.join(morse_symbols)}", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255,255,0), 2)
                cv2.putText(frame, f"Text: {decoded_text[-40:]}", (10, 95), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,255), 2)
                cv2.imshow("MorseComm Eye→Morse", frame)

                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):
                    break
                elif key == ord('c'):
                    morse_symbols.clear()
                    current_symbol = ""
                elif key == ord(' '):
                    # speak last word
                    last_word = decoded_text.strip().split(" ")[-1] if decoded_text.strip() else ""
                    if last_word:
                        tts.say(last_word)
    else:
        # Fallback: use keyboard to simulate dots/dashes for demo if MediaPipe not available or no camera
        while True:
            if cap is not None:
                ok, frame = cap.read()
                if not ok:
                    frame = np.zeros((480, 800, 3), dtype=np.uint8)
            else:
                frame = np.zeros((480, 800, 3), dtype=np.uint8)

            cv2.putText(frame, "Keyboard Mode: . (dot), - (dash), / (space), ENTER(letter), SPACE(speak), q(quit)", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,0,255), 2)
            cv2.putText(frame, f"Morse: {''.join(morse_symbols)}", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255,255,0), 2)
            cv2.putText(frame, f"Text: {decoded_text[-40:]}", (10, 95), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,255), 2)
            cv2.imshow("MorseComm Eye→Morse (Keyboard Fallback)", frame)

            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('.'):
                morse_symbols.append('.')
            elif key == ord('-'):
                morse_symbols.append('-')
            elif key == ord('/'):
                decoded_text += ' '
            elif key in (13, 10):  # Enter
                if morse_symbols:
                    symbol_str = ''.join(morse_symbols)
                    decoded_text += INVERSE_MORSE_CODE.get(symbol_str, '?')
                    morse_symbols.clear()
            elif key == ord(' '):
                last_word = decoded_text.strip().split(" ")[-1] if decoded_text.strip() else ""
                if last_word:
                    tts.say(last_word)

    if cap is not None:
        cap.release()
    cv2.destroyAllWindows()



if __name__ == "__main__":
    main()


