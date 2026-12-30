"""Exercise real optical flow, miss coasting, and detection hysteresis."""
import os
import queue
import threading
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import cv2
import numpy as np

import modules.face_analyser as face_analyser
import modules.globals as settings
import modules.ui as ui
from modules.live_face_tracker import LiveFaceTracker
from modules.typing import Face


POINTS = np.float32([[91, 90], [151, 90], [120, 120], [96, 150], [144, 150]])
BOX = np.float32([60, 50, 180, 190])


def detected(dx=0, score=None):
    return Face(
        kps=POINTS + np.float32([dx, 0]),
        bbox=BOX + np.float32([dx, 0, dx, 0]),
        det_score=score,
    )


class LiveFaceTrackerTest(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(100)
        noise = rng.integers(0, 256, (240, 240, 3), dtype=np.uint8)
        self.frame = cv2.GaussianBlur(noise, (5, 5), 1)
        self.tracker = LiveFaceTracker()

    def test_tracks_motion_and_masks_on_skipped_frames_before_swap(self):
        original = detected()
        original.landmark_2d_106 = np.tile(POINTS[0], (106, 1))
        detect = Mock(return_value=original)
        first = self.frame.copy()
        self.tracker.update(first, detect, True)
        first[:] = 0  # the swapper overwrites its input

        for i in range(1, 5):
            matrix = cv2.getRotationMatrix2D((120, 120), i * 1.5, 1 + 0.01 * i)
            matrix[:, 2] += [i * 3, -i]
            frame = cv2.warpAffine(self.frame, matrix, (240, 240))
            face = self.tracker.update(frame, detect, False)
            expected = cv2.transform(POINTS[None], matrix)[0]
            np.testing.assert_allclose(face.kps, expected, atol=0.5)
            np.testing.assert_allclose(face.landmark_2d_106[0], expected[0], atol=0.5)
            np.testing.assert_allclose(face.bbox.reshape(2, 2).mean(0), expected[2], atol=0.5)
        detect.assert_called_once()
        np.testing.assert_array_equal(original.kps, POINTS)

    def test_small_detector_jitter_is_damped_but_new_target_is_not(self):
        self.tracker.update(self.frame, lambda _: detected(), True)
        for jitter in (1, -1, 1, -1):
            face = self.tracker.update(self.frame, lambda _: detected(jitter), True)
            np.testing.assert_allclose(face.kps, POINTS, atol=0.25)
            np.testing.assert_allclose(face.bbox, BOX, atol=0.25)
        other = detected(45)
        result = self.tracker.update(self.frame, lambda _: other, True)
        np.testing.assert_array_equal(result.kps, detected(45).kps)

    def test_unreliable_motion_redetects_and_lost_face_is_dropped(self):
        self.tracker.update(self.frame, lambda _: detected(), True)
        detect = Mock(return_value=None)
        self.assertIsNone(self.tracker.update(np.zeros_like(self.frame), detect, False))
        self.assertIsNone(self.tracker.update(self.frame, detect, False))
        detect.assert_called_once()
        result = self.tracker.update(self.frame, lambda _: detected(1), True)
        np.testing.assert_array_equal(result.kps, detected(1).kps)

    def test_reset_and_resolution_change_discard_history(self):
        self.tracker.update(self.frame, lambda _: detected(), True)
        resized = self.tracker.update(self.frame[:220], lambda _: detected(1), False)
        np.testing.assert_array_equal(resized.kps, detected(1).kps)
        self.tracker.reset()
        self.assertIsNone(self.tracker.update(self.frame, Mock(), False))

    def test_brief_detector_miss_coasts_on_optical_flow_and_recovers(self):
        """A momentary detector miss during a head turn must coast instead of
        flashing the unswapped face, retry detection every frame, and drop once
        the coast budget expires."""
        tracker = LiveFaceTracker(max_miss_frames=3)
        tracker.update(self.frame, lambda _: detected(), True)

        # Simulate 3 frames of motion where RetinaFace dips below threshold.
        miss_detect = Mock(return_value=None)
        for i in range(1, 4):
            matrix = np.float32([[1, 0, i * 3], [0, 1, 0]])
            moved = cv2.warpAffine(self.frame, matrix, (240, 240))
            # Even with refresh=False on frames 2 & 3, coasting retries detect().
            face = tracker.update(moved, miss_detect, i == 1)
            self.assertIsNotNone(face, f"Face dropped early on miss {i}")
            expected = POINTS + np.float32([i * 3, 0])
            np.testing.assert_allclose(face.kps, expected, atol=0.75)
        self.assertEqual(miss_detect.call_count, 3)

        # Detector recovers on the next frame -> resets miss counter.
        matrix = np.float32([[1, 0, 12], [0, 1, 0]])
        moved = cv2.warpAffine(self.frame, matrix, (240, 240))
        recovered = tracker.update(moved, lambda _: detected(12, score=0.8), False)
        self.assertIsNotNone(recovered)
        self.assertEqual(tracker._missed, 0)

        # Sustained misses past max_miss_frames drop cleanly.
        for _ in range(3):
            self.assertIsNotNone(tracker.update(moved, lambda _: None, True))
        self.assertIsNone(tracker.update(moved, lambda _: None, True))

    def test_scaled_lk_tracks_large_1080p_motion(self):
        rng = np.random.default_rng(7)
        large = cv2.GaussianBlur(rng.integers(0, 256, (720, 1280, 3), dtype=np.uint8), (5, 5), 1)
        big_kps = np.float32([[500, 280], [680, 280], [590, 370], [520, 450], [660, 450]])
        big_box = np.float32([420, 180, 760, 540])
        tracker = LiveFaceTracker()
        tracker.update(large, lambda _: Face(kps=big_kps.copy(), bbox=big_box.copy()), True)

        # 36px horizontal shift in a single frame (fast head turn at HD/FHD).
        matrix = np.float32([[1, 0, 36], [0, 1, -12]])
        shifted = cv2.warpAffine(large, matrix, (1280, 720))
        face = tracker.update(shifted, lambda _: None, True)
        self.assertIsNotNone(face)
        np.testing.assert_allclose(face.kps, big_kps + np.float32([36, -12]), atol=1.5)


class DetectionHysteresisTest(unittest.TestCase):
    def _make_fake_analyser(self, raw_bboxes, raw_kpss):
        seen_thresholds = []

        class _FakeDetModel:
            def __init__(self):
                self.det_thresh = 0.5

            def detect(self, frame, max_num=0, metric="default"):
                seen_thresholds.append(self.det_thresh)
                keep = raw_bboxes[:, 4] >= self.det_thresh
                return raw_bboxes[keep], raw_kpss[keep]

        det_model = _FakeDetModel()
        return SimpleNamespace(det_model=det_model), det_model, seen_thresholds

    def test_hysteresis_retains_low_score_near_tracked_face_and_restores_thresh(self):
        # A turned face at score 0.30 near BOX, plus a low-score background
        # false positive far away at score 0.38.
        bboxes = np.float32([
            [500, 50, 620, 190, 0.38],  # far background false positive
            [68, 52, 188, 192, 0.30],   # turned tracked face
        ])
        kpss = np.stack([POINTS + np.float32([440, 0]), POINTS + np.float32([8, 2])])
        fa, det_model, seen = self._make_fake_analyser(bboxes, kpss)
        frame = np.zeros((240, 700, 3), dtype=np.uint8)

        with patch.object(face_analyser, "get_face_analyser", return_value=fa):
            # Without reference: neither passes 0.50 acquire threshold.
            self.assertIsNone(face_analyser.detect_one_face_fast(frame))
            self.assertEqual(det_model.det_thresh, 0.5)

            # With reference at BOX: rescues the nearby 0.30 face, ignores far 0.38.
            found = face_analyser.detect_one_face_fast(frame, reference_face=detected())
            self.assertIsNotNone(found)
            np.testing.assert_allclose(found.bbox, [68, 52, 188, 192])
            self.assertAlmostEqual(float(found.det_score), 0.30, places=5)
            # Threshold must always be restored after the call.
            self.assertEqual(det_model.det_thresh, 0.5)
            self.assertEqual(seen[-1], face_analyser.LIVE_DET_TRACK_THRESH)

    def test_far_low_score_false_positive_is_rejected_even_with_reference(self):
        bboxes = np.float32([[500, 50, 620, 190, 0.35]])
        kpss = np.stack([POINTS + np.float32([440, 0])])
        fa, _det_model, _seen = self._make_fake_analyser(bboxes, kpss)
        frame = np.zeros((240, 700, 3), dtype=np.uint8)

        with patch.object(face_analyser, "get_face_analyser", return_value=fa):
            self.assertIsNone(
                face_analyser.detect_one_face_fast(frame, reference_face=detected())
            )

    def test_stays_locked_on_tracked_face_when_another_face_enters_on_left(self):
        bboxes = np.float32([
            [10, 50, 130, 190, 0.92],   # new person on the left
            [305, 52, 425, 192, 0.85],  # currently tracked person on the right
        ])
        kpss = np.stack([POINTS + np.float32([-50, 0]), POINTS + np.float32([245, 2])])
        fa, _det_model, _seen = self._make_fake_analyser(bboxes, kpss)
        frame = np.zeros((240, 700, 3), dtype=np.uint8)
        ref = detected(dx=240)

        with patch.object(face_analyser, "get_face_analyser", return_value=fa):
            found = face_analyser.detect_one_face_fast(frame, reference_face=ref)
            self.assertIsNotNone(found)
            np.testing.assert_allclose(found.bbox, [305, 52, 425, 192])


class LiveDetectionSchedulingTest(unittest.TestCase):
    def test_gpu_providers_detect_every_frame_and_cpu_skips(self):
        for ep in (
            ["ROCMExecutionProvider", "CPUExecutionProvider"],
            ["MIGraphXExecutionProvider", "CPUExecutionProvider"],
            ["CUDAExecutionProvider", "CPUExecutionProvider"],
            ["CoreMLExecutionProvider", "CPUExecutionProvider"],
        ):
            with patch.object(settings, "execution_providers", ep):
                self.assertEqual(ui._live_det_interval(30.0), 1)
                self.assertEqual(ui._live_det_interval(60.0), 1)

        with patch.object(settings, "execution_providers", ["CPUExecutionProvider"]):
            self.assertEqual(ui._live_det_interval(30.0), 2)
            self.assertEqual(ui._live_det_interval(60.0), 5)

    def test_process_live_frames_passes_prediction_as_reference(self):
        refs = []
        rng = np.random.default_rng(42)
        frame = cv2.GaussianBlur(rng.integers(0, 256, (240, 240, 3), dtype=np.uint8), (5, 5), 1)

        def fake_detect(_frame, ref=None):
            refs.append(ref)
            return detected(score=0.9)

        cq = queue.Queue(maxsize=2)
        pq = queue.Queue(maxsize=2)
        stop = threading.Event()
        with patch.multiple(
            settings,
            map_faces=False,
            many_faces=False,
            mouth_mask=False,
            source_path=None,
            execution_providers=["ROCMExecutionProvider"],
        ), patch.object(ui, "get_frame_processors_modules", lambda *_: []), \
             patch.object(ui, "detect_one_face_fast", fake_detect):
            t = threading.Thread(target=ui._process_live_frames, args=(cq, pq, stop, 30.0))
            t.start()
            try:
                for _ in range(3):
                    cq.put(frame.copy(), timeout=5)
                    pq.get(timeout=5)
            finally:
                stop.set()
                t.join(timeout=5)

        self.assertEqual(len(refs), 3)
        self.assertIsNone(refs[0])
        self.assertIsNotNone(refs[1])
        self.assertIsNotNone(refs[2])


if __name__ == "__main__":
    unittest.main()
