"""Show an eye-closure score for the largest face in a webcam frame."""
import argparse
from pathlib import Path
import sys

import cv2
import numpy as np

from model import MODEL_PATH, ROOT

THRESHOLD = 15
CASCADES = ROOT / "haar cascade files"


def load_detectors():
    detectors = []
    for name in ("frontalface_alt", "lefteye_2splits", "righteye_2splits"):
        path = CASCADES / f"haarcascade_{name}.xml"
        detector = cv2.CascadeClassifier(str(path))
        if detector.empty():
            raise OSError(f"Could not load {path}")
        detectors.append(detector)
    return detectors


def eye_pair(gray, face, detectors):
    """Require a distinct crop from each side of the same face in this frame."""
    x, y, w, h = face
    upper = gray[y:y + 2 * h // 3, x:x + w]
    candidates = [[], []]
    for detector in detectors:
        for a, b, width, height in detector.detectMultiScale(upper):
            side = int(a + width / 2 >= w / 2)
            candidates[side].append((a, b, width, height))
    if not all(candidates):
        return None

    eyes = []
    for options in candidates:
        a, b, width, height = max(options, key=lambda box: box[2] * box[3])
        crop = upper[b:b + height, a:a + width]
        eyes.append(cv2.resize(crop, (24, 24)))
    return np.asarray(eyes, dtype=np.float32)[..., None] / 255.0


def update_score(score, predictions):
    if predictions is None:
        return 0, "Unknown"
    if np.all(np.argmax(predictions, axis=1) == 0):
        return score + 1, "Closed"
    return max(0, score - 1), "Open"


def same_face_region(previous, current):
    x1, y1, w1, h1 = previous
    x2, y2, w2, h2 = current
    width = max(0, min(x1 + w1, x2 + w2) - max(x1, x2))
    height = max(0, min(y1 + h1, y2 + h2) - max(y1, y2))
    overlap = width * height
    union = w1 * h1 + w2 * h2 - overlap
    return union > 0 and overlap / union >= 0.5


def run(model, camera, alarm=None, snapshot=None):
    faces, left, right = load_detectors()
    score = 0
    previous_face = None
    cap = cv2.VideoCapture(camera)
    try:
        if not cap.isOpened():
            raise OSError(f"Could not open camera {camera}")
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                raise OSError("Camera stopped returning frames.")
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            boxes = faces.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(25, 25))
            predictions = None
            face = None
            if len(boxes):
                face = max(boxes, key=lambda box: box[2] * box[3])
                crops = eye_pair(gray, face, (left, right))
                if crops is not None:
                    predictions = model(crops, training=False)
                x, y, w, h = face
                cv2.rectangle(frame, (x, y), (x + w, y + h), (100, 100, 100), 1)

            previous = score
            if (face is not None and previous_face is not None
                    and not same_face_region(previous_face, face)):
                score = 0
            score, state = update_score(score, predictions)
            previous_face = face
            alert = score > THRESHOLD
            if alert:
                h, w = gray.shape
                cv2.rectangle(frame, (0, 0), (w - 1, h - 1), (0, 0, 255), 8)
            cv2.putText(frame, f"{state}   Score {score}", (12, gray.shape[0] - 18),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
            if previous <= THRESHOLD < score:
                if alarm is not None:
                    alarm.play()
                if snapshot is not None and not cv2.imwrite(str(snapshot), frame):
                    raise OSError(f"Could not save snapshot to {snapshot}")
            elif previous > THRESHOLD >= score and alarm is not None:
                alarm.stop()

            cv2.imshow("Eye state", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--mute", action="store_true", help="Disable alarm audio.")
    parser.add_argument("--snapshot", type=Path, help="Write the latest alert frame here.")
    args = parser.parse_args()
    candidates = [MODEL_PATH, ROOT / "models/cnnCat2.h5", ROOT / "models/cnncat2.h5"]
    path = args.model or next((p for p in candidates if p.is_file()), MODEL_PATH)
    if not path.is_file():
        parser.error(f"Missing {path}. Run python model.py first or pass --model.")
    mixer = None
    try:
        from tensorflow.keras.models import load_model
        model = load_model(str(path), compile=False)
        if model.input_shape[1:] != (24, 24, 1) or model.output_shape[1:] != (2,):
            parser.error("Expected grayscale 24x24 input and two outputs (closed, open).")
        sound = None
        if not args.mute:
            try:
                from pygame import mixer
                mixer.init()
                sound = mixer.Sound(str(ROOT / "alarm.wav"))
            except (ImportError, OSError, RuntimeError) as exc:
                print(f"Audio unavailable, using visual alerts only. {exc}", file=sys.stderr)
        run(model, args.camera, alarm=sound, snapshot=args.snapshot)
    except (ImportError, OSError, ValueError, cv2.error) as exc:
        parser.error(str(exc))
    finally:
        if mixer is not None:
            mixer.quit()


if __name__ == "__main__":
    main()
