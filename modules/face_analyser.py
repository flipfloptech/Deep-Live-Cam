import os
import shutil
from typing import Any
import insightface
import threading

import modules.globals
from modules import imread_unicode, imwrite_unicode
from tqdm import tqdm
from modules.typing import Frame
from modules.cluster_analysis import find_cluster_centroids, find_closest_centroid
from modules.utilities import get_temp_directory_path, create_temp, extract_frames, clean_temp, get_temp_frame_paths
from pathlib import Path

FACE_ANALYSER = None
FACE_ANALYSER_LOCK = threading.Lock()


def _current_det_size() -> tuple:
    s = int(getattr(modules.globals, 'det_size', modules.globals.DEFAULT_DET_SIZE))
    return (s, s)


def reset_face_analyser() -> None:
    """Force re-init on next get_face_analyser() call.

    Called when det_size changes — insightface FaceAnalysis fixes its
    detection input shape at prepare() time, so a new size requires a
    fresh prepare() call.
    """
    global FACE_ANALYSER
    with FACE_ANALYSER_LOCK:
        FACE_ANALYSER = None


def get_face_analyser() -> Any:
    """Get face analyser with thread-safe initialization."""
    global FACE_ANALYSER

    # Snapshot the global so a concurrent reset_face_analyser() (e.g. a
    # det_size change from the UI thread mid-Live) can't null it between our
    # check and the return.
    analyser = FACE_ANALYSER
    if analyser is None:
        with FACE_ANALYSER_LOCK:
            # Double-check after acquiring lock
            if FACE_ANALYSER is None:
                from modules.processors.frame._onnx_enhancer import (
                    build_provider_config,
                )
                from modules.model_downloader import ensure_insightface_pack

                ensure_insightface_pack('buffalo_l')
                providers = build_provider_config()
                analyser = insightface.app.FaceAnalysis(
                    name='buffalo_l',
                    providers=providers,
                    allowed_modules=['detection', 'recognition', 'landmark_2d_106']
                )
                det_size = _current_det_size()
                analyser.prepare(ctx_id=0, det_size=det_size)
                _optimize_det_model(analyser, providers, det_size)
                # Publish only after prepare()/optimize() complete, so a
                # lock-free reader can never observe a half-built analyser
                # (insightface fixes det shape at prepare() time).
                FACE_ANALYSER = analyser
            else:
                analyser = FACE_ANALYSER
    return analyser


def _optimize_det_model(fa: Any, providers, det_size: tuple) -> None:
    """Replace the detection model's ONNX session with a CoreML-optimized one.

    Folds dynamic Shape→Gather chains into constants (the input size is
    fixed at det_size), eliminating CPU↔ANE partition boundaries in the
    RetinaFace FPN upsampling path.  21ms → 4ms on M3 Max.
    """
    from modules.onnx_optimize import optimize_for_coreml, IS_APPLE_SILICON
    if not IS_APPLE_SILICON:
        return

    det_model = fa.det_model
    model_path = getattr(det_model, 'model_file', None)
    if model_path is None or not os.path.exists(model_path):
        return

    ds = det_size
    input_shape = (1, 3, ds[1], ds[0])
    optimized_path = optimize_for_coreml(model_path, input_shape=input_shape)
    if optimized_path == model_path:
        return

    import onnxruntime
    session_options = onnxruntime.SessionOptions()
    session_options.graph_optimization_level = (
        onnxruntime.GraphOptimizationLevel.ORT_ENABLE_ALL
    )

    # Route detection to GPU shader cores (CPUAndGPU) instead of ANE.
    # This lets detection run concurrently with the swap model on the
    # ANE, overlapping the two inference calls.  Detection is fast
    # enough on GPU (~4ms) and this frees ANE for the heavier swap.
    det_providers = []
    for p in providers:
        name = p[0] if isinstance(p, tuple) else p
        if name == "CoreMLExecutionProvider":
            det_providers.append((
                "CoreMLExecutionProvider",
                {"ModelFormat": "MLProgram", "MLComputeUnits": "CPUAndGPU"},
            ))
        else:
            det_providers.append(p)

    det_model.session = onnxruntime.InferenceSession(
        optimized_path, sess_options=session_options, providers=det_providers,
    )


def masking_needs_landmarks() -> bool:
    return modules.globals.mouth_mask or modules.globals.forehead_height < 1.0


def _needs_landmark() -> bool:
    """Check whether any active feature requires 106-point landmarks.

    Landmarks are needed by face enhancers and face masking, but not
    by the face swapper alone.
    """
    if masking_needs_landmarks():
        return True
    processors = getattr(modules.globals, "frame_processors", [])
    return any(p in processors for p in
               ("face_enhancer", "face_enhancer_gpen256", "face_enhancer_gpen512"))


def _is_dml() -> bool:
    return any("DmlExecutionProvider" in p for p in modules.globals.execution_providers)


_DET_FALLBACK_LOCK = threading.Lock()


def _detect_with_fallback(fa: Any, frame: Frame):
    """Detect faces, retrying with border padding and lower thresholds on misses.

    RetinaFace (det_10g) often returns 0 faces on tightly cropped portraits /
    headshots (where the face fills the image with no margin) or on angled,
    bearded, stylized, or lower-contrast source photos at the default 0.5
    threshold. Retrying with edge padding and a 640x640 input rescues those
    source images without adding overhead when the initial pass succeeds.
    """
    det_model = fa.det_model
    bboxes, kpss = det_model.detect(frame, max_num=0, metric="default")
    if bboxes.shape[0] > 0:
        return bboxes, kpss

    if not hasattr(frame, "shape") or len(frame.shape) < 2:
        return bboxes, kpss

    import cv2
    import numpy as np

    h, w = frame.shape[:2]
    if h <= 0 or w <= 0:
        return bboxes, kpss

    # Retry sequence:
    # 1. Padded 35% at the normal threshold (rescues tight headshots with high confidence)
    # 2. Unpadded at 640x640 with 0.25 threshold (rescues small det_size / angled / bearded faces)
    # 3. Padded 35% at 640x640 with 0.25 threshold
    # 4. Padded 60% at 640x640 with 0.15 threshold (extreme close-ups)
    orig_thresh = getattr(det_model, "det_thresh", 0.5)
    attempts = (
        (0.35, orig_thresh),
        (0.0, min(orig_thresh, 0.25)),
        (0.35, min(orig_thresh, 0.25)),
        (0.60, min(orig_thresh, 0.15)),
    )

    with _DET_FALLBACK_LOCK:
        try:
            for pad_frac, thresh in attempts:
                det_model.det_thresh = thresh
                if pad_frac > 0.0:
                    pad_y = max(16, int(round(h * pad_frac)))
                    pad_x = max(16, int(round(w * pad_frac)))
                    probe = cv2.copyMakeBorder(
                        frame, pad_y, pad_y, pad_x, pad_x, cv2.BORDER_REPLICATE
                    )
                else:
                    pad_x = pad_y = 0
                    probe = frame

                bb, kp = det_model.detect(
                    probe, input_size=(640, 640), max_num=0, metric="default"
                )
                if bb.shape[0] == 0:
                    continue

                if pad_x or pad_y:
                    bb = bb.copy()
                    bb[:, 0] = np.clip(bb[:, 0] - pad_x, 0, w)
                    bb[:, 1] = np.clip(bb[:, 1] - pad_y, 0, h)
                    bb[:, 2] = np.clip(bb[:, 2] - pad_x, 0, w)
                    bb[:, 3] = np.clip(bb[:, 3] - pad_y, 0, h)
                    if kp is not None:
                        kp = kp.copy()
                        kp[:, :, 0] -= pad_x
                        kp[:, :, 1] -= pad_y
                    valid = (bb[:, 2] - bb[:, 0] > 4) & (bb[:, 3] - bb[:, 1] > 4)
                    bb = bb[valid]
                    if kp is not None:
                        kp = kp[valid]
                    if bb.shape[0] == 0:
                        continue

                # Prefer highest-confidence detections on fallback passes so a
                # low-score artifact cannot outrank a real face.
                order = np.argsort(bb[:, 4])[::-1]
                bb = bb[order]
                if kp is not None:
                    kp = kp[order]
                return bb, kp
        finally:
            det_model.det_thresh = orig_thresh

    return bboxes, kpss


def _analyse_faces(frame: Frame) -> list:
    """Run face detection, then recognition (and optionally landmark).

    Replaces InsightFace's ``FaceAnalysis.get()`` to skip the
    landmark_2d_106 model when only face_swapper is active (saves ~1ms
    per face and avoids an unnecessary ONNX session call).
    """
    fa = get_face_analyser()

    bboxes, kpss = _detect_with_fallback(fa, frame)
    if bboxes.shape[0] == 0:
        return []

    need_landmark = _needs_landmark()
    rec_model = fa.models.get("recognition")
    lmk_model = fa.models.get("landmark_2d_106") if need_landmark else None

    from insightface.app.common import Face

    faces = []
    for i in range(bboxes.shape[0]):
        face = Face(bbox=bboxes[i, 0:4],
                    kps=kpss[i] if kpss is not None else None,
                    det_score=bboxes[i, 4])
        if rec_model is not None:
            rec_model.get(frame, face)
        if lmk_model is not None:
            lmk_model.get(frame, face)
        faces.append(face)

    return faces


def get_one_face(frame: Frame, faces: Any = None) -> Any:
    if faces is None:
        if _is_dml():
            with modules.globals.dml_lock:
                faces = _analyse_faces(frame)
        else:
            faces = _analyse_faces(frame)
    try:
        return min(faces, key=lambda x: x.bbox[0])
    except ValueError:
        return None


def get_many_faces(frame: Frame) -> Any:
    try:
        if _is_dml():
            with modules.globals.dml_lock:
                return _analyse_faces(frame)
        else:
            return _analyse_faces(frame)
    except IndexError:
        return None

LIVE_DET_ACQUIRE_THRESH = 0.5
LIVE_DET_TRACK_THRESH = 0.22


def _select_tracked_face_index(
    bboxes: Any,
    reference_face: Any,
    acquire_thresh: float = LIVE_DET_ACQUIRE_THRESH,
    track_thresh: float = LIVE_DET_TRACK_THRESH,
) -> int | None:
    """Pick the best detection index using hysteresis + spatial consistency.

    Without ``reference_face``, requires ``acquire_thresh`` and picks the
    leftmost face (matching legacy behavior). With ``reference_face``, prefers
    a spatially consistent detection — accepting down to ``track_thresh`` so
    head turns and brief motion blur don't drop lock and flash the real face,
    while preventing low-confidence background false positives from triggering
    a swap.
    """
    import numpy as np

    if bboxes.shape[0] == 0:
        return None

    scores = bboxes[:, 4] if bboxes.shape[1] >= 5 else np.ones(bboxes.shape[0], dtype=np.float32)

    if reference_face is None or getattr(reference_face, "bbox", None) is None:
        strong = np.flatnonzero(scores >= acquire_thresh)
        if strong.size == 0:
            return None
        return int(strong[int(bboxes[strong, 0].argmin())])

    ref_bbox = np.asarray(reference_face.bbox, dtype=np.float32)
    if ref_bbox.shape[0] < 4 or not np.isfinite(ref_bbox[:4]).all():
        strong = np.flatnonzero(scores >= acquire_thresh)
        if strong.size == 0:
            return None
        return int(strong[int(bboxes[strong, 0].argmin())])

    rc_x = 0.5 * (ref_bbox[0] + ref_bbox[2])
    rc_y = 0.5 * (ref_bbox[1] + ref_bbox[3])
    r_size = float(max(ref_bbox[2] - ref_bbox[0], ref_bbox[3] - ref_bbox[1], 1.0))

    cx = 0.5 * (bboxes[:, 0] + bboxes[:, 2])
    cy = 0.5 * (bboxes[:, 1] + bboxes[:, 3])
    c_size = np.maximum(np.maximum(bboxes[:, 2] - bboxes[:, 0], bboxes[:, 3] - bboxes[:, 1]), 1.0)
    dist = np.hypot(cx - rc_x, cy - rc_y) / r_size
    scale = c_size / r_size
    is_near = (dist <= 1.25) & (scale >= 0.45) & (scale <= 2.2)

    # 1. High-confidence detection near the tracked face.
    strong_near = np.flatnonzero((scores >= acquire_thresh) & is_near)
    if strong_near.size > 0:
        rank = scores[strong_near] - 0.35 * dist[strong_near]
        return int(strong_near[int(rank.argmax())])

    # 2. Hysteresis rescue: lower-confidence detection near the tracked face
    #    (steep head turn, side profile, or brief motion blur).
    tracked_near = np.flatnonzero((scores >= track_thresh) & is_near)
    if tracked_near.size > 0:
        rank = scores[tracked_near] - 0.25 * dist[tracked_near]
        return int(tracked_near[int(rank.argmax())])

    # 3. No nearby match: fall back to any high-confidence face in frame.
    strong = np.flatnonzero(scores >= acquire_thresh)
    if strong.size > 0:
        return int(strong[int(bboxes[strong, 0].argmin())])

    return None


def detect_one_face_fast(
    frame: Frame,
    reference_face: Any = None,
    acquire_thresh: float = LIVE_DET_ACQUIRE_THRESH,
    track_thresh: float = LIVE_DET_TRACK_THRESH,
) -> Any:
    """Detection-only — skips landmark and recognition models.

    Returns a Face with bbox, kps, det_score (enough for face swap).
    When ``reference_face`` is provided, performs a single pass with hysteresis
    (acquiring at ``acquire_thresh`` and holding down to ``track_thresh`` near
    the tracked face) to avoid face flicker during head turns and motion blur.
    """
    from insightface.app.common import Face

    fa = get_face_analyser()
    det_model = fa.det_model
    has_ref = (
        reference_face is not None
        and getattr(reference_face, "bbox", None) is not None
    )
    if has_ref and track_thresh < acquire_thresh:
        orig_thresh = getattr(det_model, "det_thresh", acquire_thresh)
        with _DET_FALLBACK_LOCK:
            try:
                det_model.det_thresh = min(orig_thresh, track_thresh)
                bboxes, kpss = det_model.detect(frame, max_num=0, metric='default')
            finally:
                det_model.det_thresh = orig_thresh
    else:
        bboxes, kpss = det_model.detect(frame, max_num=0, metric='default')

    if bboxes.shape[0] == 0:
        return None
    idx = _select_tracked_face_index(
        bboxes, reference_face if has_ref else None, acquire_thresh, track_thresh
    )
    if idx is None:
        return None
    return Face(
        bbox=bboxes[idx, :4],
        kps=kpss[idx] if kpss is not None else None,
        det_score=bboxes[idx, 4],
    )


def detect_many_faces_fast(frame: Frame) -> Any:
    """Detection-only multi-face — skips landmark and recognition."""
    from insightface.app.common import Face
    fa = get_face_analyser()
    bboxes, kpss = fa.det_model.detect(frame, max_num=0, metric='default')
    if bboxes.shape[0] == 0:
        return None
    return [Face(bbox=bboxes[i, :4], kps=kpss[i], det_score=bboxes[i, 4])
            for i in range(bboxes.shape[0])]


def ensure_landmarks(frame: Frame, faces: Any) -> None:
    """Run the 2d106 landmark model in-place on faces that lack it.

    The fast webcam path (detect_one_face_fast / detect_many_faces_fast)
    produces detection-only Face objects with no ``landmark_2d_106``.
    Face masking needs those landmarks, so add them on demand only when
    the feature is active — keeping the fast path fast otherwise.
    """
    if faces is None:
        return
    if not isinstance(faces, (list, tuple)):
        faces = [faces]

    fa = get_face_analyser()
    lmk_model = fa.models.get("landmark_2d_106")
    if lmk_model is None:
        return

    for face in faces:
        if face is None:
            continue
        # insightface Face is a dict; missing keys raise AttributeError,
        # so getattr(..., None) is the safe presence check.
        if getattr(face, "landmark_2d_106", None) is None:
            try:
                lmk_model.get(frame, face)
            except Exception as e:  # pragma: no cover - never break the swap
                print(f"Error computing 2d106 landmarks: {e}")


def has_valid_map() -> bool:
    for map in modules.globals.source_target_map:
        if "source" in map and "target" in map:
            return True
    return False

def default_source_face() -> Any:
    for map in modules.globals.source_target_map:
        if "source" in map:
            return map['source']['face']
    return None

def simplify_maps() -> Any:
    centroids = []
    faces = []
    for map in modules.globals.source_target_map:
        if "source" in map and "target" in map:
            centroids.append(map['target']['face'].normed_embedding)
            faces.append(map['source']['face'])

    modules.globals.simple_map = {'source_faces': faces, 'target_embeddings': centroids}
    return None

def add_blank_map() -> Any:
    try:
        max_id = -1
        if len(modules.globals.source_target_map) > 0:
            max_id = max(modules.globals.source_target_map, key=lambda x: x['id'])['id']

        modules.globals.source_target_map.append({
                'id' : max_id + 1
                })
    except ValueError:
        return None
    
def get_unique_faces_from_target_image() -> Any:
    try:
        modules.globals.source_target_map = []
        target_frame = imread_unicode(modules.globals.target_path)
        many_faces = get_many_faces(target_frame)
        if many_faces is None:
            return None
        i = 0

        for face in many_faces:
            x_min, y_min, x_max, y_max = face['bbox']
            modules.globals.source_target_map.append({
                'id' : i, 
                'target' : {
                            'cv2' : target_frame[int(y_min):int(y_max), int(x_min):int(x_max)],
                            'face' : face
                            }
                })
            i = i + 1
    except ValueError:
        return None
    
    
def get_unique_faces_from_target_video() -> Any:
    try:
        modules.globals.source_target_map = []
        frame_face_embeddings = []
        face_embeddings = []
    
        print('Creating temp resources...')
        clean_temp(modules.globals.target_path)
        create_temp(modules.globals.target_path)
        print('Extracting frames...')
        extract_frames(modules.globals.target_path)

        temp_frame_paths = get_temp_frame_paths(modules.globals.target_path)

        i = 0
        for temp_frame_path in tqdm(temp_frame_paths, desc="Extracting face embeddings from frames"):
            temp_frame = imread_unicode(temp_frame_path)
            many_faces = get_many_faces(temp_frame)
            if many_faces is None:
                continue

            for face in many_faces:
                face_embeddings.append(face.normed_embedding)
            
            frame_face_embeddings.append({'frame': i, 'faces': many_faces, 'location': temp_frame_path})
            i += 1

        centroids = find_cluster_centroids(face_embeddings)

        for frame in frame_face_embeddings:
            for face in frame['faces']:
                closest_centroid_index, _ = find_closest_centroid(centroids, face.normed_embedding)
                face['target_centroid'] = closest_centroid_index

        for i in range(len(centroids)):
            modules.globals.source_target_map.append({
                'id' : i
            })

            temp = []
            for frame in tqdm(frame_face_embeddings, desc=f"Mapping frame embeddings to centroids-{i}"):
                temp.append({'frame': frame['frame'], 'faces': [face for face in frame['faces'] if face['target_centroid'] == i], 'location': frame['location']})

            modules.globals.source_target_map[i]['target_faces_in_frame'] = temp

        # dump_faces(centroids, frame_face_embeddings)
        default_target_face()
    except ValueError:
        return None
    

def default_target_face():
    for map in modules.globals.source_target_map:
        best_face = None
        best_frame = None
        for frame in map['target_faces_in_frame']:
            if len(frame['faces']) > 0:
                best_face = frame['faces'][0]
                best_frame = frame
                break

        if best_face is None:
            continue  # No faces detected in this cluster — skip

        for frame in map['target_faces_in_frame']:
            for face in frame['faces']:
                if face['det_score'] > best_face['det_score']:
                    best_face = face
                    best_frame = frame

        x_min, y_min, x_max, y_max = best_face['bbox']

        target_frame = imread_unicode(best_frame['location'])
        map['target'] = {
                        'cv2' : target_frame[int(y_min):int(y_max), int(x_min):int(x_max)],
                        'face' : best_face
                        }


def dump_faces(centroids: Any, frame_face_embeddings: list):
    temp_directory_path = get_temp_directory_path(modules.globals.target_path)

    for i in range(len(centroids)):
        if os.path.exists(temp_directory_path + f"/{i}") and os.path.isdir(temp_directory_path + f"/{i}"):
            shutil.rmtree(temp_directory_path + f"/{i}")
        Path(temp_directory_path + f"/{i}").mkdir(parents=True, exist_ok=True)

        for frame in tqdm(frame_face_embeddings, desc=f"Copying faces to temp/./{i}"):
            temp_frame = imread_unicode(frame['location'])

            j = 0
            for face in frame['faces']:
                if face['target_centroid'] == i:
                    x_min, y_min, x_max, y_max = face['bbox']

                    if temp_frame[int(y_min):int(y_max), int(x_min):int(x_max)].size > 0:
                        imwrite_unicode(temp_directory_path + f"/{i}/{frame['frame']}_{j}.png", temp_frame[int(y_min):int(y_max), int(x_min):int(x_max)])
                j += 1
