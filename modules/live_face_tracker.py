"""Keep the single-face Live crop aligned between detector runs."""

from collections.abc import Callable

import cv2
import numpy as np

from modules.typing import Face, Frame


def _predict(previous: Frame, current: Frame, face: Face) -> Face | None:
    """Estimate one translation, rotation and scale from motion on the raw face."""
    if previous.shape != current.shape:
        return None
    points = np.asarray(face.kps, dtype=np.float32)
    if points.shape != (5, 2) or not np.isfinite(points).all():
        return None
    eyes = points[1] - points[0]
    span = float(np.linalg.norm(eyes))
    if span < 5:
        return None

    # Include the cheeks and eye corners so a blink or a moving mouth can't
    # steer the whole crop. Fit a rigid motion with uniform scale, no shear.
    anchors = np.vstack((points, points[:2] - eyes * 0.2, points[:2] + eyes * 0.2,
                         (points[:2] + points[3:]) * 0.5))
    # Scale the Lucas-Kanade window and pyramid depth with face size so fast
    # head turns at 720p/1080p don't outrun a fixed 21px window.
    win = min(41, max(21, int(round(span * 0.25)) | 1))
    max_level = 4 if span > 100 else 3
    moved, status, error = cv2.calcOpticalFlowPyrLK(
        previous, current, anchors, None, winSize=(win, win), maxLevel=max_level
    )
    valid = (status.ravel() != 0) & (error.ravel() < 35)
    if valid.sum() < 5:
        return None
    matrix, inliers = cv2.estimateAffinePartial2D(
        anchors[valid], moved[valid], ransacReprojThreshold=max(1.5, span * 0.035)
    )
    if matrix is None or inliers.sum() < 5:
        return None
    scale = float(np.linalg.norm(matrix[0, :2]))
    if not 0.8 <= scale <= 1.25:
        return None

    def transform(coords):
        return cv2.transform(coords[None], matrix)[0]

    # Rotate the landmarks, but keep the box axis-aligned without expanding
    # it on every small rotation.
    box = face.bbox.reshape(2, 2)
    center = box.mean(axis=0, keepdims=True)
    bbox = (transform(center) + (box - center) * scale).reshape(4)
    predicted = Face(kps=transform(points), bbox=bbox, det_score=getattr(face, "det_score", None))
    if getattr(face, "landmark_2d_106", None) is not None:
        predicted.landmark_2d_106 = transform(face.landmark_2d_106)
    return predicted


class LiveFaceTracker:
    def __init__(self, max_miss_frames: int = 5):
        self.max_miss_frames = max(0, int(max_miss_frames))
        self.reset()

    def reset(self):
        self.face = None
        self.gray = None
        self.prediction = None
        self._missed = 0

    def update(self, frame: Frame, detect: Callable[[Frame], Face | None], refresh: bool) -> Face | None:
        if self.gray is None and not refresh:
            return self.face

        # The swapper writes into the camera frame. Save grayscale before
        # processing so neither generated pixels nor the FPS overlay feed back.
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        predicted = None
        if self.gray is not None:
            try:
                predicted = _predict(self.gray, gray, self.face)
            except cv2.error:
                pass  # Fall back to a fresh detection on this frame.

        # Expose the best current-frame spatial prior so hysteresis detectors
        # can match against where the head moved rather than last frame's box.
        self.prediction = predicted if predicted is not None else self.face

        # Always re-try detection while coasting through a brief miss so lock
        # recovers on the very first frame the detector sees the face again.
        need_detect = refresh or predicted is None or self._missed > 0
        if need_detect:
            face = detect(frame)
            if face is not None:
                self._missed = 0
                if predicted is not None:
                    # Smooth only the detector's residual error after motion.
                    # Large pose changes and new targets take effect immediately.
                    span = float(np.linalg.norm(predicted.kps[0] - predicted.kps[1]))
                    if span > 0:
                        error = float(np.linalg.norm(face.kps - predicted.kps, axis=1).mean()) / span
                        weight = float(np.clip(0.15 + 8 * (error - 0.02), 0.15, 1))
                        # Low-confidence side-profile detections have noisier
                        # keypoints; damp moderate corrections gently without
                        # delaying full snaps on large jumps.
                        det_score = getattr(face, "det_score", None)
                        if det_score is not None and det_score < 0.45 and weight < 1:
                            conf_scale = float(np.clip(det_score / 0.45, 0.5, 1.0))
                            weight = max(0.15, weight * conf_scale)
                        if weight < 1:
                            face.kps = predicted.kps + weight * (face.kps - predicted.kps)
                            face.bbox = predicted.bbox + weight * (face.bbox - predicted.bbox)
            elif predicted is not None and self._missed < self.max_miss_frames:
                # Coast smoothly on valid optical flow across momentary misses
                # (steep yaw or brief motion blur) instead of flashing the real face.
                self._missed += 1
                face = predicted
            else:
                self._missed = 0
                face = None
        else:
            face = predicted

        self.face = face
        self.gray = gray if getattr(face, "kps", None) is not None else None
        if self.gray is None:
            self._missed = 0
        return face
