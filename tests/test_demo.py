from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch
import unittest
import wave

import cv2
import numpy as np

import drowsinessdetection as demo
from model import class_order

CLOSED = np.array([[0.85, 0.15], [0.99, 0.01]])
OPEN = np.array([[0.1, 0.9], [0.99, 0.01]])


class DemoTests(unittest.TestCase):
    def test_class_order(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            for label in ("Open", "Closed"):
                (root / label).mkdir()
                cv2.imwrite(str(root / label / "eye.png"), np.zeros((24, 24), np.uint8))
            self.assertEqual(class_order(root), ["Closed", "Open"])
            (root / "other").mkdir()
            with self.assertRaises(ValueError):
                class_order(root)

    def test_assets(self):
        self.assertEqual(len(demo.load_detectors()), 3)
        with wave.open(str(demo.ROOT / "alarm.wav"), "rb") as alarm:
            self.assertGreater(alarm.getnframes(), 0)

    def test_unknown_does_not_reuse_predictions(self):
        self.assertEqual(demo.update_score(15, CLOSED), (16, "Closed"))
        self.assertEqual(demo.update_score(16, None), (0, "Unknown"))
        self.assertEqual(demo.update_score(0, OPEN), (0, "Open"))
        self.assertEqual(demo.update_score(7, OPEN), (6, "Open"))

    def test_two_crops_must_be_on_opposite_sides(self):
        detector = Mock()
        detector.detectMultiScale.return_value = [(2, 2, 5, 5), (3, 3, 6, 6)]
        gray = np.full((40, 40), 255, np.uint8)
        face = (0, 0, 40, 40)
        self.assertIsNone(demo.eye_pair(gray, face, [detector]))
        detector.detectMultiScale.return_value.append((30, 3, 5, 5))
        batch = demo.eye_pair(gray, face, [detector])
        self.assertEqual(batch.shape, (2, 24, 24, 1))
        self.assertTrue(np.all(batch == 1.0))

    def test_one_alert_per_crossing_and_no_implicit_recording(self):
        face, eyes, alarm = Mock(), Mock(), Mock()
        face.detectMultiScale.return_value = [(5, 5, 60, 60)]
        eyes.detectMultiScale.return_value = [(10, 5, 8, 8), (40, 5, 8, 8)]
        with patch.object(demo, "load_detectors", return_value=(face, eyes, eyes)), \
             patch("cv2.VideoCapture") as capture, patch("cv2.imshow"), \
             patch("cv2.imwrite") as save, patch("cv2.destroyAllWindows"), \
             patch("cv2.waitKey", side_effect=[-1] * 18 + [ord("q")]):
            capture.return_value.read.return_value = (True, np.zeros((100, 100, 3), np.uint8))
            demo.run(Mock(return_value=CLOSED), camera=0, alarm=alarm)
            capture.return_value.release.assert_called_once()
            alarm.play.assert_called_once()
            save.assert_not_called()

    def test_failed_camera_read_releases_device(self):
        with patch("cv2.VideoCapture") as capture, patch("cv2.destroyAllWindows"):
            capture.return_value.read.return_value = (False, None)
            with self.assertRaises(OSError):
                demo.run(Mock(), camera=0)
            capture.return_value.release.assert_called_once()

    def test_largest_face_switch_clears_alert_and_score(self):
        first_face = (5, 5, 60, 60)
        next_face = (100, 10, 80, 80)
        faces, eyes, alarm = Mock(), Mock(), Mock()
        faces.detectMultiScale.side_effect = [[first_face]] * 16 + [[first_face, next_face]]
        crops = np.zeros((2, 24, 24, 1), np.float32)
        with patch.object(demo, "load_detectors", return_value=(faces, eyes, eyes)), \
             patch.object(demo, "eye_pair", return_value=crops), \
             patch("cv2.VideoCapture") as capture, patch("cv2.imshow"), \
             patch("cv2.putText", wraps=cv2.putText) as label, patch("cv2.destroyAllWindows"), \
             patch("cv2.waitKey", side_effect=[-1] * 16 + [ord("q")]):
            capture.return_value.read.side_effect = lambda: (True, np.zeros((120, 220, 3), np.uint8))
            demo.run(Mock(return_value=CLOSED), camera=0, alarm=alarm)
        self.assertEqual(label.call_args.args[1], "Closed   Score 1")
        alarm.play.assert_called_once()
        alarm.stop.assert_called_once()

    def test_alert_snapshot_includes_border_and_score(self):
        faces, eyes = Mock(), Mock()
        faces.detectMultiScale.return_value = [(5, 5, 60, 60)]
        crops = np.zeros((2, 24, 24, 1), np.float32)
        with TemporaryDirectory() as folder, \
             patch.object(demo, "load_detectors", return_value=(faces, eyes, eyes)), \
             patch.object(demo, "eye_pair", return_value=crops), \
             patch("cv2.VideoCapture") as capture, patch("cv2.imshow") as display, \
             patch("cv2.destroyAllWindows"), patch("cv2.waitKey", side_effect=[-1] * 15 + [ord("q")]):
            capture.return_value.read.side_effect = lambda: (True, np.zeros((120, 220, 3), np.uint8))
            snapshot = Path(folder) / "alert.png"
            demo.run(Mock(return_value=CLOSED), camera=0, snapshot=snapshot)
            saved = cv2.imread(str(snapshot))
            self.assertTrue(np.array_equal(saved, display.call_args.args[1]))
            self.assertTrue(np.array_equal(saved[0, 0], [0, 0, 255]))
            self.assertTrue(saved[-40:-10, 12:200].any())
