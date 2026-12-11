"""Lightweight ONNX face detection, active-speaker tracking, and FFmpeg sendcmd generation."""

from dataclasses import dataclass, field
import logging
import math
from pathlib import Path
import threading
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

from src.analyzers.face_embedder import (
    FaceEmbedder,
    _resize_rgb_bilinear,
    best_reference_similarity,
    cosine_similarity,
    l2_normalize,
)
from src.analyzers.panel_framer import _downsample_rgb_grid, detect_outer_active_content
from src.analyzers.scene_detector import (
    detect_scene_cuts_from_luma,
    iter_sampled_video_frames,
    refine_scene_cuts_frame_exact,
)
from src.analyzers.webcam_detector import _downsample_gray, annotate_faces_with_webcam_and_identity
from src.core.config import get_paths
from src.core.models import clamp_even_crop

logger = logging.getLogger(__name__)

_MODEL_FILENAME = "version-RFB-320.onnx"
_DETECTOR_WIDTH = 320
_DETECTOR_HEIGHT = 240

_YUNET_MODEL_FILENAME = "face_detection_yunet_2023mar.onnx"
_YUNET_TARGET_WIDTH = 640
_YUNET_TARGET_HEIGHT = 360


@dataclass
class FaceBox:
    """Normalized [0.0, 1.0] face detection bounding box with motion, Re-ID, and webcam attrs."""

    x1: float
    y1: float
    x2: float
    y2: float
    score: float
    mouth_motion: float = 0.0
    embedding: Optional[Tuple[float, ...]] = None
    identity_score: float = 0.0
    is_webcam_box: bool = False
    webcam_box: Optional[Tuple[float, float, float, float]] = None
    landmarks: Optional[Tuple[Tuple[float, float], ...]] = None
    track_id: Optional[int] = None
    av_speaker_score: Optional[float] = None

    @property
    def width(self) -> float:
        return max(0.0, self.x2 - self.x1)

    @property
    def height(self) -> float:
        return max(0.0, self.y2 - self.y1)

    @property
    def cx(self) -> float:
        return 0.5 * (self.x1 + self.x2)

    @property
    def cy(self) -> float:
        return 0.5 * (self.y1 + self.y2)

    @property
    def area(self) -> float:
        return self.width * self.height


@dataclass(frozen=True)
class CropKeyframe:
    """Timestamped crop coordinate emitted by the active-speaker tracker."""

    timestamp: float
    x: int
    y: int
    width: int
    height: int
    is_cut: bool = False


@dataclass
class VisionAnalysis:
    """Combined single-pass scene cut + face tracking + webcam analysis output."""

    scene_cuts: List[float]
    keyframes: List[CropKeyframe]
    faces_detected_count: int = 0
    sampled_faces: List[Tuple[float, List[FaceBox]]] = field(default_factory=list)
    webcam_boxes: List[Any] = field(default_factory=list)
    primary_embedding: Optional[List[float]] = None
    sampled_motion_centers: List[Tuple[float, Optional[Tuple[float, float]]]] = field(default_factory=list)
    audio_energy_curve: List[Tuple[float, float]] = field(default_factory=list)
    sampled_frames_rgb: List[Tuple[float, np.ndarray]] = field(default_factory=list)
    sampled_active_boxes: List[Tuple[float, Tuple[float, float, float, float]]] = field(default_factory=list)


def _nms_boxes(boxes: np.ndarray, scores: np.ndarray, iou_threshold: float) -> List[int]:
    """Pure-NumPy Non-Maximum Suppression over [N, 4] (x1, y1, x2, y2) boxes."""
    if len(boxes) == 0:
        return []
    x1 = boxes[:, 0]
    y1 = boxes[:, 1]
    x2 = boxes[:, 2]
    y2 = boxes[:, 3]
    areas = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    order = scores.argsort()[::-1]

    keep: List[int] = []
    while order.size > 0:
        i = int(order[0])
        keep.append(i)
        if order.size == 1:
            break
        rest = order[1:]
        xx1 = np.maximum(x1[i], x1[rest])
        yy1 = np.maximum(y1[i], y1[rest])
        xx2 = np.minimum(x2[i], x2[rest])
        yy2 = np.minimum(y2[i], y2[rest])
        inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
        union = areas[i] + areas[rest] - inter
        safe_union = np.where(union > 0.0, union, 1.0)
        iou = np.where(union > 0.0, inter / safe_union, 0.0)
        order = rest[iou <= iou_threshold]
    return keep


class UltraFaceDetector:
    """Thread-safe wrapper around UltraFace RFB-320 ONNX face detector."""

    _instance_lock = threading.Lock()
    _default_instance: Optional["UltraFaceDetector"] = None

    def __init__(self, model_path: Optional[Path] = None) -> None:
        self.model_path = Path(model_path) if model_path is not None else (get_paths().models_dir / _MODEL_FILENAME)
        self._session = None
        self._input_name: Optional[str] = None
        self._init_attempted = False
        self._load_lock = threading.Lock()

    @classmethod
    def get_default(cls) -> "UltraFaceDetector":
        with cls._instance_lock:
            if cls._default_instance is None:
                cls._default_instance = cls()
            return cls._default_instance

    def _ensure_session(self) -> bool:
        with self._load_lock:
            if self._session is not None:
                return True
            if self._init_attempted:
                return False
            self._init_attempted = True
            if not self.model_path.is_file():
                logger.warning("Modelo facial ONNX não encontrado em %s; usando crop estático.", self.model_path)
                return False
            try:
                import onnxruntime as ort

                opts = ort.SessionOptions()
                opts.log_severity_level = 3
                opts.intra_op_num_threads = 2
                self._session = ort.InferenceSession(
                    str(self.model_path),
                    sess_options=opts,
                    providers=["CPUExecutionProvider"],
                )
                self._input_name = self._session.get_inputs()[0].name
                return True
            except Exception as exc:
                logger.warning("Falha ao inicializar UltraFaceDetector: %s", exc)
                self._session = None
                return False

    @property
    def available(self) -> bool:
        return self._ensure_session()

    def detect_rgb(
        self,
        rgb_image: np.ndarray,
        score_threshold: float = 0.62,
        iou_threshold: float = 0.35,
    ) -> List[FaceBox]:
        """Detect faces in an RGB HxWx3 uint8 array resized or sized 240x320."""
        if not self._ensure_session() or self._session is None or self._input_name is None:
            return []

        if (
            rgb_image is None
            or getattr(rgb_image, "ndim", 0) != 3
            or rgb_image.shape[0] <= 0
            or rgb_image.shape[1] <= 0
            or rgb_image.shape[2] != 3
        ):
            return []

        if rgb_image.shape[0] != _DETECTOR_HEIGHT or rgb_image.shape[1] != _DETECTOR_WIDTH:
            # Fast nearest-neighbor downsample fallback if caller passed raw dimensions
            ys = np.linspace(0, rgb_image.shape[0] - 1, _DETECTOR_HEIGHT).astype(np.int32)
            xs = np.linspace(0, rgb_image.shape[1] - 1, _DETECTOR_WIDTH).astype(np.int32)
            rgb_image = rgb_image[ys][:, xs]

        blob = (rgb_image.astype(np.float32) - 127.0) / 128.0
        blob = np.transpose(blob, (2, 0, 1))[np.newaxis, ...]

        try:
            scores_out, boxes_out = self._session.run(None, {self._input_name: blob})
        except Exception as exc:
            logger.warning("UltraFaceDetector inference failed: %s", exc)
            return []
        face_scores = scores_out[0, :, 1]
        raw_boxes = boxes_out[0]

        mask = face_scores >= score_threshold
        if not np.any(mask):
            return []

        filtered_scores = face_scores[mask]
        filtered_boxes = np.clip(raw_boxes[mask], 0.0, 1.0)
        valid = (filtered_boxes[:, 2] > filtered_boxes[:, 0]) & (filtered_boxes[:, 3] > filtered_boxes[:, 1])
        if not np.any(valid):
            return []

        filtered_scores = filtered_scores[valid]
        filtered_boxes = filtered_boxes[valid]
        kept = _nms_boxes(filtered_boxes, filtered_scores, iou_threshold=iou_threshold)

        results = [
            FaceBox(
                x1=float(filtered_boxes[idx, 0]),
                y1=float(filtered_boxes[idx, 1]),
                x2=float(filtered_boxes[idx, 2]),
                y2=float(filtered_boxes[idx, 3]),
                score=float(filtered_scores[idx]),
            )
            for idx in kept
        ]
        results.sort(key=lambda b: b.area * b.score, reverse=True)
        return results


def compute_aspect_fit_size(
    src_w: int,
    src_h: int,
    max_w: int = _YUNET_TARGET_WIDTH,
    max_h: int = _YUNET_TARGET_HEIGHT,
) -> Tuple[int, int]:
    """Compute even (width, height) fitting inside (max_w, max_h) preserving aspect ratio."""
    sw = max(2, int(src_w))
    sh = max(2, int(src_h))
    mw = max(2, int(max_w))
    mh = max(2, int(max_h))
    scale = min(float(mw) / float(sw), float(mh) / float(sh))
    out_w = max(2, min(mw, int(round(sw * scale))))
    out_h = max(2, min(mh, int(round(sh * scale))))
    out_w = max(2, out_w - (out_w % 2))
    out_h = max(2, out_h - (out_h % 2))
    return out_w, out_h


def _letterbox_rgb_for_yunet(
    rgb_image: np.ndarray,
    target_w: int = _YUNET_TARGET_WIDTH,
    target_h: int = _YUNET_TARGET_HEIGHT,
    fixed_hw: Optional[Tuple[int, int]] = None,
    pad_divisor: int = 32,
) -> Tuple[np.ndarray, int, int, int, int]:
    """Resize RGB image preserving aspect ratio onto a BGR NCHW float32 letterbox canvas."""
    src_h, src_w = rgb_image.shape[:2]
    if fixed_hw is not None:
        canvas_h, canvas_w = int(fixed_hw[0]), int(fixed_hw[1])
        eff_w, eff_h = canvas_w, canvas_h
    else:
        eff_w, eff_h = int(target_w), int(target_h)
        canvas_w = ((eff_w + pad_divisor - 1) // pad_divisor) * pad_divisor
        canvas_h = ((eff_h + pad_divisor - 1) // pad_divisor) * pad_divisor

    scale = min(float(eff_w) / float(max(1, src_w)), float(eff_h) / float(max(1, src_h)))
    new_w = max(1, min(eff_w, int(round(src_w * scale))))
    new_h = max(1, min(eff_h, int(round(src_h * scale))))

    if src_h != new_h or src_w != new_w:
        resized = _resize_rgb_bilinear(rgb_image, new_h, new_w)
    else:
        resized = np.asarray(rgb_image, dtype=np.uint8)

    canvas_rgb = np.zeros((canvas_h, canvas_w, 3), dtype=np.uint8)
    canvas_rgb[:new_h, :new_w] = resized
    canvas_bgr = canvas_rgb[:, :, ::-1].astype(np.float32)
    blob = np.ascontiguousarray(np.transpose(canvas_bgr, (2, 0, 1))[np.newaxis, ...])
    return blob, new_w, new_h, canvas_w, canvas_h


def _decode_yunet_outputs(
    outputs_by_name: Dict[str, np.ndarray],
    new_w: int,
    new_h: int,
    canvas_w: int,
    canvas_h: int,
    score_threshold: float = 0.60,
    iou_threshold: float = 0.35,
) -> List[FaceBox]:
    """Decode YuNet multi-stride (8, 16, 32) outputs and un-pad to [0, 1] frame coordinates."""
    all_boxes: List[np.ndarray] = []
    all_scores: List[np.ndarray] = []
    all_kps: List[np.ndarray] = []

    inv_w = 1.0 / float(max(1, new_w))
    inv_h = 1.0 / float(max(1, new_h))

    for stride in (8, 16, 32):
        cls_key = f"cls_{stride}"
        obj_key = f"obj_{stride}"
        bbox_key = f"bbox_{stride}"
        kps_key = f"kps_{stride}"
        if not all(k in outputs_by_name for k in (cls_key, obj_key, bbox_key, kps_key)):
            continue

        cls_arr = np.asarray(outputs_by_name[cls_key]).reshape(-1)
        obj_arr = np.asarray(outputs_by_name[obj_key]).reshape(-1)
        bbox_arr = np.asarray(outputs_by_name[bbox_key]).reshape(-1, 4)
        kps_arr = np.asarray(outputs_by_name[kps_key]).reshape(-1, 10)

        cols = max(1, canvas_w // stride)
        rows = max(1, canvas_h // stride)
        n_anchors = cols * rows
        if cls_arr.size < n_anchors or obj_arr.size < n_anchors or bbox_arr.shape[0] < n_anchors:
            continue

        cls_arr = np.clip(cls_arr[:n_anchors], 0.0, 1.0)
        obj_arr = np.clip(obj_arr[:n_anchors], 0.0, 1.0)
        scores = np.sqrt(cls_arr * obj_arr)

        mask = scores >= float(score_threshold)
        if not np.any(mask):
            continue

        sel_idx = np.nonzero(mask)[0]
        sel_scores = scores[sel_idx]
        sel_bbox = bbox_arr[sel_idx]
        sel_kps = kps_arr[sel_idx]

        r = (sel_idx // cols).astype(np.float32)
        c = (sel_idx % cols).astype(np.float32)

        cx = (c + sel_bbox[:, 0]) * float(stride)
        cy = (r + sel_bbox[:, 1]) * float(stride)
        bw = np.exp(np.clip(sel_bbox[:, 2], -10.0, 10.0)) * float(stride)
        bh = np.exp(np.clip(sel_bbox[:, 3], -10.0, 10.0)) * float(stride)

        x1 = np.clip((cx - 0.5 * bw) * inv_w, 0.0, 1.0)
        y1 = np.clip((cy - 0.5 * bh) * inv_h, 0.0, 1.0)
        x2 = np.clip((cx + 0.5 * bw) * inv_w, 0.0, 1.0)
        y2 = np.clip((cy + 0.5 * bh) * inv_h, 0.0, 1.0)

        boxes = np.stack([x1, y1, x2, y2], axis=1)
        valid = (boxes[:, 2] > boxes[:, 0]) & (boxes[:, 3] > boxes[:, 1])
        if not np.any(valid):
            continue

        boxes = boxes[valid]
        sel_scores = sel_scores[valid]
        sel_kps = sel_kps[valid]
        r_v = r[valid][:, None]
        c_v = c[valid][:, None]

        kx = np.clip(((c_v + sel_kps[:, 0::2]) * float(stride)) * inv_w, 0.0, 1.0)
        ky = np.clip(((r_v + sel_kps[:, 1::2]) * float(stride)) * inv_h, 0.0, 1.0)
        kps_norm = np.stack([kx, ky], axis=2)  # (N, 5, 2)

        all_boxes.append(boxes)
        all_scores.append(sel_scores)
        all_kps.append(kps_norm)

    if not all_boxes:
        return []

    cat_boxes = np.concatenate(all_boxes, axis=0)
    cat_scores = np.concatenate(all_scores, axis=0)
    cat_kps = np.concatenate(all_kps, axis=0)

    kept = _nms_boxes(cat_boxes, cat_scores, iou_threshold=iou_threshold)
    results: List[FaceBox] = []
    for idx in kept:
        pts = tuple((round(float(cat_kps[idx, j, 0]), 5), round(float(cat_kps[idx, j, 1]), 5)) for j in range(5))
        results.append(
            FaceBox(
                x1=float(cat_boxes[idx, 0]),
                y1=float(cat_boxes[idx, 1]),
                x2=float(cat_boxes[idx, 2]),
                y2=float(cat_boxes[idx, 3]),
                score=float(cat_scores[idx]),
                landmarks=pts,
            )
        )
    results.sort(key=lambda b: b.area * b.score, reverse=True)
    return results


class YuNetFaceDetector:
    """Thread-safe pure-ONNXRuntime wrapper for OpenCV Zoo YuNet (5-point landmarks, 16:9 letterbox)."""

    _instance_lock = threading.Lock()
    _default_instance: Optional["YuNetFaceDetector"] = None

    def __init__(
        self,
        model_path: Optional[Path] = None,
        fallback_to_ultraface: bool = True,
    ) -> None:
        self.model_path = (
            Path(model_path) if model_path is not None else (get_paths().models_dir / _YUNET_MODEL_FILENAME)
        )
        self.input_size: Tuple[int, int] = (_YUNET_TARGET_WIDTH, _YUNET_TARGET_HEIGHT)
        self._fallback_to_ultraface = bool(fallback_to_ultraface)
        self._session = None
        self._input_name: Optional[str] = None
        self._output_names: List[str] = []
        self._fixed_hw: Optional[Tuple[int, int]] = None
        self._init_attempted = False
        self._load_lock = threading.Lock()

    @classmethod
    def get_default(cls) -> "YuNetFaceDetector":
        with cls._instance_lock:
            if cls._default_instance is None:
                cls._default_instance = cls()
            return cls._default_instance

    def _ensure_session(self) -> bool:
        with self._load_lock:
            if self._session is not None:
                return True
            if self._init_attempted:
                return False
            self._init_attempted = True
            if not self.model_path.is_file():
                logger.warning("Modelo YuNet ONNX não encontrado em %s; fallback para UltraFace.", self.model_path)
                return False
            try:
                import onnxruntime as ort

                opts = ort.SessionOptions()
                opts.log_severity_level = 3
                opts.intra_op_num_threads = 2
                sess = ort.InferenceSession(
                    str(self.model_path),
                    sess_options=opts,
                    providers=["CPUExecutionProvider"],
                )
                inp = sess.get_inputs()[0]
                self._input_name = inp.name
                shape = list(inp.shape)
                if (
                    len(shape) == 4
                    and isinstance(shape[2], int)
                    and isinstance(shape[3], int)
                    and shape[2] > 0
                    and shape[3] > 0
                ):
                    self._fixed_hw = (int(shape[2]), int(shape[3]))
                else:
                    self._fixed_hw = None
                self._output_names = [o.name for o in sess.get_outputs()]
                self._session = sess
                return True
            except Exception as exc:
                logger.warning("Falha ao inicializar YuNetFaceDetector (%s); fallback para UltraFace.", exc)
                self._session = None
                return False

    @property
    def available(self) -> bool:
        if self._ensure_session():
            return True
        if self._fallback_to_ultraface:
            return UltraFaceDetector.get_default().available
        return False

    @property
    def yunet_available(self) -> bool:
        return self._ensure_session()

    def detect_rgb(
        self,
        rgb_image: np.ndarray,
        score_threshold: float = 0.60,
        iou_threshold: float = 0.35,
    ) -> List[FaceBox]:
        """Detect faces + 5 landmarks in an RGB HxWx3 uint8 array preserving aspect ratio."""
        if (
            rgb_image is None
            or getattr(rgb_image, "ndim", 0) != 3
            or rgb_image.shape[0] <= 0
            or rgb_image.shape[1] <= 0
            or rgb_image.shape[2] != 3
        ):
            return []

        if not self._ensure_session() or self._session is None or self._input_name is None:
            if self._fallback_to_ultraface:
                return UltraFaceDetector.get_default().detect_rgb(
                    rgb_image,
                    score_threshold=score_threshold,
                    iou_threshold=iou_threshold,
                )
            return []

        blob, new_w, new_h, canvas_w, canvas_h = _letterbox_rgb_for_yunet(
            rgb_image,
            target_w=self.input_size[0],
            target_h=self.input_size[1],
            fixed_hw=self._fixed_hw,
        )
        try:
            outputs = self._session.run(None, {self._input_name: blob})
        except Exception as exc:
            logger.warning("YuNetFaceDetector inference failed (%s); fallback para UltraFace.", exc)
            if self._fallback_to_ultraface:
                return UltraFaceDetector.get_default().detect_rgb(
                    rgb_image,
                    score_threshold=score_threshold,
                    iou_threshold=iou_threshold,
                )
            return []

        outputs_by_name = dict(zip(self._output_names, outputs))
        return _decode_yunet_outputs(
            outputs_by_name,
            new_w=new_w,
            new_h=new_h,
            canvas_w=canvas_w,
            canvas_h=canvas_h,
            score_threshold=score_threshold,
            iou_threshold=iou_threshold,
        )


def get_default_face_detector() -> Union[YuNetFaceDetector, UltraFaceDetector]:
    """Return the default YuNet detector when ONNX model is ready, else UltraFace fallback."""
    yunet = YuNetFaceDetector.get_default()
    if yunet.yunet_available:
        return yunet
    return UltraFaceDetector.get_default()


def _resize_gray_bilinear(gray_2d: np.ndarray, out_h: int = 16, out_w: int = 24) -> np.ndarray:
    """Pure-NumPy bilinear resize for 2D grayscale patch."""
    src_h, src_w = gray_2d.shape[:2]
    if src_h == out_h and src_w == out_w:
        return gray_2d.astype(np.float32, copy=False)
    if src_h <= 1 or src_w <= 1:
        val = float(gray_2d[0, 0]) if (src_h > 0 and src_w > 0) else 0.0
        return np.full((out_h, out_w), val, dtype=np.float32)

    ys = np.linspace(0.0, float(src_h - 1), out_h, dtype=np.float32)
    xs = np.linspace(0.0, float(src_w - 1), out_w, dtype=np.float32)
    y0 = np.floor(ys).astype(np.int32)
    x0 = np.floor(xs).astype(np.int32)
    y1 = np.minimum(y0 + 1, src_h - 1)
    x1 = np.minimum(x0 + 1, src_w - 1)
    wy = (ys - y0)[:, None]
    wx = (xs - x0)[None, :]

    g = gray_2d.astype(np.float32, copy=False)
    top = g[y0[:, None], x0[None, :]] * (1.0 - wx) + g[y0[:, None], x1[None, :]] * wx
    bot = g[y1[:, None], x0[None, :]] * (1.0 - wx) + g[y1[:, None], x1[None, :]] * wx
    return top * (1.0 - wy) + bot * wy


def _crop_gray_patch(
    rgb: np.ndarray,
    x1_n: float,
    y1_n: float,
    x2_n: float,
    y2_n: float,
    out_h: int = 16,
    out_w: int = 24,
) -> Optional[np.ndarray]:
    """Crop normalized ROI from RGB frame, convert only ROI to luminance, and resize."""
    if rgb is None or getattr(rgb, "ndim", 0) < 2:
        return None
    h, w = rgb.shape[:2]
    if h <= 0 or w <= 0:
        return None
    px1 = max(0, min(w - 1, int(round(max(0.0, min(1.0, float(x1_n))) * w))))
    px2 = max(px1 + 1, min(w, int(round(max(0.0, min(1.0, float(x2_n))) * w))))
    py1 = max(0, min(h - 1, int(round(max(0.0, min(1.0, float(y1_n))) * h))))
    py2 = max(py1 + 1, min(h, int(round(max(0.0, min(1.0, float(y2_n))) * h))))
    if (px2 - px1) < 4 or (py2 - py1) < 4:
        return None

    roi = rgb[py1:py2, px1:px2]
    if roi.ndim == 3 and roi.shape[2] >= 3:
        roi_f = roi.astype(np.float32)
        gray = 0.299 * roi_f[:, :, 0] + 0.587 * roi_f[:, :, 1] + 0.114 * roi_f[:, :, 2]
    elif roi.ndim == 3:
        gray = roi[:, :, 0].astype(np.float32)
    else:
        gray = roi.astype(np.float32)
    return _resize_gray_bilinear(gray, out_h=out_h, out_w=out_w)


def _valid_landmarks_5(box: FaceBox) -> bool:
    lms = getattr(box, "landmarks", None)
    if lms is None or len(lms) < 5:
        return False
    for pt in lms[:5]:
        if len(pt) < 2:
            return False
        if not (math.isfinite(float(pt[0])) and math.isfinite(float(pt[1]))):
            return False
    return True


def _extract_face_asd_patches(
    rgb: np.ndarray,
    box: FaceBox,
    out_h: int = 16,
    out_w: int = 24,
) -> Optional[Tuple[np.ndarray, Optional[np.ndarray], Optional[float]]]:
    """Extract canonical uint8 (mouth_patch, rigid_ref_patch, jaw_ratio) from high-res RGB."""
    if rgb is None or getattr(rgb, "ndim", 0) < 2:
        return None
    if box.width <= 1e-4 or box.height <= 1e-4:
        return None

    jaw_ratio: Optional[float] = None
    if _valid_landmarks_5(box):
        lms = box.landmarks  # type: ignore[assignment]
        le_x, le_y = float(lms[0][0]), float(lms[0][1])
        re_x, re_y = float(lms[1][0]), float(lms[1][1])
        nx, ny = float(lms[2][0]), float(lms[2][1])
        ml_x, ml_y = float(lms[3][0]), float(lms[3][1])
        mr_x, mr_y = float(lms[4][0]), float(lms[4][1])

        mcx = 0.5 * (ml_x + mr_x)
        mcy = 0.5 * (ml_y + mr_y)
        mouth_span = float(math.hypot(mr_x - ml_x, mr_y - ml_y))
        half_w = 0.65 * max(mouth_span, 0.30 * box.width)
        half_h = 0.55 * max(mcy - ny, 0.08 * box.height)

        mouth_f = _crop_gray_patch(
            rgb, mcx - half_w, mcy - half_h, mcx + half_w, mcy + half_h, out_h=out_h, out_w=out_w
        )

        eye_cx = 0.5 * (le_x + re_x)
        eye_cy = 0.5 * (le_y + re_y)
        ref_cy = 0.5 * (eye_cy + ny)
        ref_f = _crop_gray_patch(
            rgb, eye_cx - half_w, ref_cy - half_h, eye_cx + half_w, ref_cy + half_h, out_h=out_h, out_w=out_w
        )

        inter_eye = max(1e-4, float(math.hypot(re_x - le_x, re_y - le_y)))
        jaw_ratio = (mcy - ny) / inter_eye
    else:
        mouth_f = _crop_gray_patch(
            rgb,
            box.x1 + 0.24 * box.width,
            box.y1 + 0.60 * box.height,
            box.x1 + 0.76 * box.width,
            box.y1 + 0.90 * box.height,
            out_h=out_h,
            out_w=out_w,
        )
        ref_f = _crop_gray_patch(
            rgb,
            box.x1 + 0.24 * box.width,
            box.y1 + 0.22 * box.height,
            box.x1 + 0.76 * box.width,
            box.y1 + 0.50 * box.height,
            out_h=out_h,
            out_w=out_w,
        )

    if mouth_f is None:
        return None
    mouth_u8 = np.clip(np.rint(mouth_f), 0.0, 255.0).astype(np.uint8)
    ref_u8 = np.clip(np.rint(ref_f), 0.0, 255.0).astype(np.uint8) if ref_f is not None else None
    return (mouth_u8, ref_u8, jaw_ratio)


def _box_smooth_3x3(arr: np.ndarray) -> np.ndarray:
    """Fast pure-NumPy 3x3 box filter suppressing 1px subpixel quantization jitter."""
    p = np.pad(arr, ((1, 1), (1, 1)), mode="edge")
    return (
        p[:-2, :-2] + p[:-2, 1:-1] + p[:-2, 2:]
        + p[1:-1, :-2] + p[1:-1, 1:-1] + p[1:-1, 2:]
        + p[2:, :-2] + p[2:, 1:-1] + p[2:, 2:]
    ) * (1.0 / 9.0)


def _compute_patch_mouth_activity(
    prev_patches: Optional[Tuple[np.ndarray, Optional[np.ndarray], Optional[float]]],
    cur_patches: Optional[Tuple[np.ndarray, Optional[np.ndarray], Optional[float]]],
) -> float:
    """Compute rigid-head, subpixel-shift & illumination-compensated [0.0, 1.0] lip activity."""
    if prev_patches is None or cur_patches is None:
        return 0.0
    m_prev_u8, r_prev_u8, jaw_prev = prev_patches
    m_cur_u8, r_cur_u8, jaw_cur = cur_patches

    m_prev = _box_smooth_3x3(m_prev_u8.astype(np.float32))
    m_cur = _box_smooth_3x3(m_cur_u8.astype(np.float32))
    m_prev = m_prev - float(np.mean(m_prev))
    m_cur = m_cur - float(np.mean(m_cur))

    # Shift-invariant +-1px patch distance suppresses subpixel landmark quantization jitter
    h_p, w_p = m_cur.shape[:2]
    if h_p >= 6 and w_p >= 6:
        m_core = m_cur[1 : h_p - 1, 1 : w_p - 1]
        mouth_diff = min(
            float(np.mean(np.abs(m_core - m_prev[1 + dy : h_p - 1 + dy, 1 + dx : w_p - 1 + dx])))
            for dy in (-1, 0, 1)
            for dx in (-1, 0, 1)
        )
    else:
        mouth_diff = float(np.mean(np.abs(m_cur - m_prev)))

    ref_diff = 0.0
    if r_prev_u8 is not None and r_cur_u8 is not None:
        r_prev = _box_smooth_3x3(r_prev_u8.astype(np.float32))
        r_cur = _box_smooth_3x3(r_cur_u8.astype(np.float32))
        r_prev = r_prev - float(np.mean(r_prev))
        r_cur = r_cur - float(np.mean(r_cur))
        if h_p >= 6 and w_p >= 6 and r_cur.shape == r_prev.shape == (h_p, w_p):
            r_core = r_cur[1 : h_p - 1, 1 : w_p - 1]
            ref_diff = min(
                float(np.mean(np.abs(r_core - r_prev[1 + dy : h_p - 1 + dy, 1 + dx : w_p - 1 + dx])))
                for dy in (-1, 0, 1)
                for dx in (-1, 0, 1)
            )
        else:
            ref_diff = float(np.mean(np.abs(r_cur - r_prev)))

    net_px = max(0.0, mouth_diff - (0.75 * ref_diff)) / 22.0

    jaw_bonus = 0.0
    if jaw_prev is not None and jaw_cur is not None and ref_diff < 18.0:
        jaw_delta = min(1.0, abs(float(jaw_cur) - float(jaw_prev)) / 0.14)
        if net_px > 0.02 or jaw_delta > 0.15:
            jaw_bonus = 0.35 * jaw_delta

    return max(0.0, min(1.0, net_px + jaw_bonus))


def compute_mouth_motion(
    prev_rgb: Optional[np.ndarray],
    cur_rgb: np.ndarray,
    box: FaceBox,
    prev_box: Optional[FaceBox] = None,
) -> float:
    """Estimate head-motion-compensated [0.0, 1.0] mouth activity using landmark-anchored patches."""
    if prev_rgb is None or cur_rgb is None or prev_rgb.shape != cur_rgb.shape:
        return 0.0
    cur_patches = _extract_face_asd_patches(cur_rgb, box)
    prev_patches = _extract_face_asd_patches(prev_rgb, prev_box if prev_box is not None else box)
    return _compute_patch_mouth_activity(prev_patches, cur_patches)


def compute_motion_saliency_center(
    prev_gray: Optional[np.ndarray],
    cur_gray: np.ndarray,
    min_delta: float = 12.0,
    min_active_ratio: float = 0.015,
) -> Optional[Tuple[float, float]]:
    """Estimate normalized (cx, cy) centroid of salient localized motion using pure NumPy."""
    if prev_gray is None or cur_gray is None:
        return None
    if prev_gray.shape != cur_gray.shape or cur_gray.ndim < 2:
        return None
    h, w = cur_gray.shape[:2]
    if h <= 0 or w <= 0:
        return None

    prev_f = prev_gray if prev_gray.ndim == 2 else prev_gray[:, :, 0]
    cur_f = cur_gray if cur_gray.ndim == 2 else cur_gray[:, :, 0]

    signed_diff = cur_f.astype(np.float32) - prev_f.astype(np.float32)
    comp_diff = np.abs(signed_diff - float(np.median(signed_diff)))
    active = comp_diff >= float(min_delta)
    active_ratio = float(np.mean(active))

    if active_ratio < float(min_active_ratio) or active_ratio > 0.65:
        return None

    ys, xs = np.nonzero(active)
    if xs.size == 0:
        return None
    weights = comp_diff[ys, xs]
    total_w = float(weights.sum())
    if total_w <= 0.0:
        return None

    cx = float(np.sum(((xs + 0.5) / float(w)) * weights) / total_w)
    cy = float(np.sum(((ys + 0.5) / float(h)) * weights) / total_w)
    return (
        round(max(0.05, min(0.95, cx)), 4),
        round(max(0.05, min(0.95, cy)), 4),
    )


def _lookup_motion_center(
    frame_idx: int,
    ts: float,
    sampled_faces_len: int,
    motion_centers: Optional[Sequence[Tuple[float, Optional[Tuple[float, float]]]]],
) -> Optional[Tuple[float, float]]:
    """Look up motion saliency centroid for a sampled frame by index or closest timestamp."""
    if not motion_centers:
        return None
    if len(motion_centers) == sampled_faces_len and 0 <= frame_idx < len(motion_centers):
        mt, mc = motion_centers[frame_idx]
        if abs(float(mt) - ts) <= 0.15:
            return mc
    best_t, best_mc = min(motion_centers, key=lambda item: abs(float(item[0]) - ts))
    if abs(float(best_t) - ts) <= 0.35:
        return best_mc
    return None


_STABILITY_PROFILES: Dict[str, Tuple[float, float, float, float]] = {
    # (ema_alpha, deadzone_ratio, speaker_dwell_s, score_switch_ratio)
    "tripod": (0.18, 0.085, 1.50, 1.35),
    "smooth": (0.24, 0.045, 1.15, 1.30),
    "dynamic": (0.30, 0.025, 0.80, 1.25),
}

_CINEMATOGRAPHER_PROFILES: Dict[str, Tuple[float, float, float, float]] = {
    # (smooth_sigma_s, max_pan_ratio_per_sec, ease_sigma_s, drift_tau_s)
    "tripod": (0.55, 0.22, 0.16, 2.2),
    "smooth": (0.38, 0.34, 0.12, 1.8),
    "dynamic": (0.22, 0.55, 0.08, 1.2),
}


def _stability_params(
    camera_stability: str,
    ema_alpha: Optional[float],
    deadzone_ratio: Optional[float],
    speaker_dwell_s: Optional[float],
) -> Tuple[float, float, float, float]:
    """Resolve tracking damping, deadzone, dwell, and switch hysteresis from stability preset."""
    key = str(getattr(camera_stability, "value", camera_stability) or "smooth").lower()
    base_ema, base_dz, base_dwell, switch_ratio = _STABILITY_PROFILES.get(
        key, _STABILITY_PROFILES["smooth"]
    )
    return (
        float(ema_alpha) if ema_alpha is not None else base_ema,
        float(deadzone_ratio) if deadzone_ratio is not None else base_dz,
        float(speaker_dwell_s) if speaker_dwell_s is not None else base_dwell,
        switch_ratio,
    )


def _cinematographer_params(camera_stability: str) -> Tuple[float, float, float, float]:
    """Resolve offline zero-phase smoothing, pan speed cap, ease, and drift time constant."""
    key = str(getattr(camera_stability, "value", camera_stability) or "smooth").lower()
    return _CINEMATOGRAPHER_PROFILES.get(key, _CINEMATOGRAPHER_PROFILES["smooth"])


def _zero_phase_gaussian_smooth_1d(
    ts: np.ndarray,
    vals: np.ndarray,
    sigma_s: float,
    reflect_odd: bool = True,
) -> np.ndarray:
    """Pure-NumPy zero-phase time-domain Gaussian smoother with odd-reflection edge extension."""
    n = int(len(vals))
    if n <= 1 or sigma_s <= 1e-6:
        return np.asarray(vals, dtype=np.float64).copy()

    t_arr = np.asarray(ts, dtype=np.float64)
    v_arr = np.asarray(vals, dtype=np.float64)
    diffs = np.diff(t_arr)
    pos_diffs = diffs[diffs > 1e-5]
    med_dt = float(np.median(pos_diffs)) if pos_diffs.size > 0 else (1.0 / 6.0)
    pad = min(n - 1, max(2, int(math.ceil(3.5 * float(sigma_s) / max(1e-4, med_dt)))))

    t_left = 2.0 * t_arr[0] - t_arr[1 : pad + 1][::-1]
    t_right = 2.0 * t_arr[-1] - t_arr[-(pad + 1) : -1][::-1]
    if reflect_odd:
        v_left = 2.0 * v_arr[0] - v_arr[1 : pad + 1][::-1]
        v_right = 2.0 * v_arr[-1] - v_arr[-(pad + 1) : -1][::-1]
    else:
        v_left = np.full(pad, v_arr[0], dtype=np.float64)
        v_right = np.full(pad, v_arr[-1], dtype=np.float64)

    t_ext = np.concatenate([t_left, t_arr, t_right])
    v_ext = np.concatenate([v_left, v_arr, v_right])
    inv_two_var = -0.5 / (float(sigma_s) * float(sigma_s))

    if n <= 800:
        dt_mat = t_arr[:, None] - t_ext[None, :]
        w_mat = np.exp((dt_mat * dt_mat) * inv_two_var)
        w_sum = np.sum(w_mat, axis=1)
        safe_sum = np.where(w_sum > 1e-12, w_sum, 1.0)
        out = (w_mat @ v_ext) / safe_sum
    else:
        cutoff = 4.0 * float(sigma_s)
        out = np.empty(n, dtype=np.float64)
        for i in range(n):
            ti = t_arr[i]
            lo = int(np.searchsorted(t_ext, ti - cutoff, side="left"))
            hi = int(np.searchsorted(t_ext, ti + cutoff, side="right"))
            if hi <= lo:
                out[i] = v_arr[i]
                continue
            dt_win = ti - t_ext[lo:hi]
            w = np.exp((dt_win * dt_win) * inv_two_var)
            ws = float(np.sum(w))
            out[i] = float(np.dot(w, v_ext[lo:hi]) / ws) if ws > 1e-12 else v_arr[i]

    v_min = float(np.min(v_arr))
    v_max = float(np.max(v_arr))
    return np.clip(out, v_min, v_max)


def _symmetric_velocity_limit_1d(
    ts: np.ndarray,
    vals: np.ndarray,
    max_vel: float,
    ease_sigma_s: float = 0.0,
) -> np.ndarray:
    """Apply zero-phase forward-backward velocity cap and optional ease-in-out pass."""
    n = int(len(vals))
    v_arr = np.asarray(vals, dtype=np.float64)
    if n <= 1 or max_vel <= 0.0:
        return v_arr.copy()

    t_arr = np.asarray(ts, dtype=np.float64)
    fwd = np.empty(n, dtype=np.float64)
    fwd[0] = v_arr[0]
    for i in range(1, n):
        step = max_vel * max(1e-3, float(t_arr[i] - t_arr[i - 1]))
        fwd[i] = min(fwd[i - 1] + step, max(fwd[i - 1] - step, v_arr[i]))

    bwd = np.empty(n, dtype=np.float64)
    bwd[-1] = v_arr[-1]
    for i in range(n - 2, -1, -1):
        step = max_vel * max(1e-3, float(t_arr[i + 1] - t_arr[i]))
        bwd[i] = min(bwd[i + 1] + step, max(bwd[i + 1] - step, v_arr[i]))

    mid = 0.5 * (fwd + bwd)
    if ease_sigma_s > 0.0 and n >= 3:
        mid = _zero_phase_gaussian_smooth_1d(t_arr, mid, ease_sigma_s, reflect_odd=False)

    return np.clip(mid, float(np.min(v_arr)), float(np.max(v_arr)))


def _plan_camera_axis_offline(
    ts: np.ndarray,
    targets: np.ndarray,
    comfort_px: float,
    sigma_s: float,
    max_vel: float,
    ease_sigma_s: float,
) -> np.ndarray:
    """2-pass offline camera axis planner: automatic tripod lock or zero-lag smooth pan."""
    v_arr = np.asarray(targets, dtype=np.float64)
    if len(v_arr) <= 1:
        return v_arr.copy()
    med = float(np.median(v_arr))
    if float(np.max(np.abs(v_arr - med))) <= max(0.0, float(comfort_px)):
        return np.full_like(v_arr, med, dtype=np.float64)
    smoothed = _zero_phase_gaussian_smooth_1d(ts, v_arr, sigma_s, reflect_odd=True)
    return _symmetric_velocity_limit_1d(ts, smoothed, max_vel, ease_sigma_s)


def _plan_causal_transition_axis(
    ts: np.ndarray,
    targets: np.ndarray,
    start_val: float,
    start_t: float,
    max_vel: float,
    tau_s: float,
) -> np.ndarray:
    """Smooth velocity-capped causal ease-out transition anchored at previous sub-segment."""
    t_arr = np.asarray(ts, dtype=np.float64)
    v_arr = np.asarray(targets, dtype=np.float64)
    out = np.empty(len(v_arr), dtype=np.float64)
    cur = float(start_val)
    prev_t = float(start_t)
    safe_tau = max(1e-3, float(tau_s))
    for i in range(len(v_arr)):
        dt = max(1e-3, float(t_arr[i]) - prev_t)
        alpha = 1.0 - math.exp(-dt / safe_tau)
        delta = alpha * (float(v_arr[i]) - cur)
        if max_vel > 0.0:
            cap = float(max_vel) * dt
            delta = max(-cap, min(cap, delta))
        cur += delta
        out[i] = cur
        prev_t = float(t_arr[i])
    return out


def _ceil_even(val: float) -> int:
    return max(2, int(math.ceil(float(val) / 2.0)) * 2)


def _compute_segment_adaptive_crop(
    faces: Sequence[Optional[FaceBox]],
    source_width: int,
    source_height: int,
    base_crop_width: int,
    base_crop_height: int,
    max_upscale: float = 2.2,
    target_width: int = 1080,
    target_height: int = 1920,
) -> Tuple[int, int]:
    """Compute safe even 9:16 crop dimensions for wide shots without exceeding max_upscale."""
    heights = [float(f.height) for f in faces if f is not None and f.height > 0.0]
    if not heights:
        return base_crop_width, base_crop_height

    med_face_h = float(np.median(heights))
    if med_face_h >= 0.14:
        return base_crop_width, base_crop_height

    safe_cap = max(1.0, float(max_upscale))
    min_safe_h = _ceil_even(max(float(target_height) / safe_cap, float(base_crop_height) / safe_cap))
    min_safe_w = _ceil_even(max(float(target_width) / safe_cap, float(base_crop_width) / safe_cap))
    if min_safe_h >= base_crop_height or min_safe_w >= base_crop_width:
        return base_crop_width, base_crop_height

    target_face_h_ratio = 0.16
    desired_h = (med_face_h * float(source_height)) / target_face_h_ratio
    ar = float(target_width) / float(max(1, target_height))

    seg_h = max(min_safe_h, min(base_crop_height, _ceil_even(desired_h)))
    seg_w = max(min_safe_w, min(base_crop_width, max(2, int(round((seg_h * ar) / 2.0)) * 2)))
    if seg_w < min_safe_w:
        seg_w = min(base_crop_width, min_safe_w)
        seg_h = max(min_safe_h, min(base_crop_height, _ceil_even(seg_w / ar)))

    seg_w = min(source_width - (source_width % 2), seg_w - (seg_w % 2))
    seg_h = min(source_height - (source_height % 2), seg_h - (seg_h % 2))
    if (float(target_width) / float(max(2, seg_w))) > (safe_cap + 1e-3) or (
        float(target_height) / float(max(2, seg_h))
    ) > (safe_cap + 1e-3):
        return base_crop_width, base_crop_height
    return max(2, seg_w), max(2, seg_h)


def _compute_smoothed_mouth_motions(
    sampled_faces: Sequence[Tuple[float, Sequence[FaceBox]]],
    scene_cuts: Sequence[float] = (),
    radius: float = 0.12,
    max_gap_s: float = 0.50,
) -> Dict[Tuple[int, int], float]:
    """Compute a 3-frame spatial moving average of mouth_motion without crossing scene cuts."""
    n = len(sampled_faces)
    if n < 3:
        return {}
    rad_sq = radius * radius
    cuts = [float(c) for c in scene_cuts]
    smoothed: Dict[Tuple[int, int], float] = {}
    for idx, (ts_cur, faces) in enumerate(sampled_faces):
        t_cur = max(0.0, float(ts_cur))
        lo = max(0, idx - 1)
        hi = min(n, idx + 2)
        for pos, face in enumerate(faces):
            vals: List[float] = []
            for nb_idx in range(lo, hi):
                t_nb = max(0.0, float(sampled_faces[nb_idx][0]))
                if nb_idx != idx:
                    if abs(t_nb - t_cur) > max_gap_s:
                        continue
                    t_lo, t_hi = min(t_cur, t_nb), max(t_cur, t_nb)
                    if any((t_lo + 1e-4) < c <= (t_hi + 1e-4) for c in cuts):
                        continue
                for nb in sampled_faces[nb_idx][1]:
                    dx = face.cx - nb.cx
                    dy = face.cy - nb.cy
                    if (dx * dx + dy * dy) <= rad_sq:
                        vals.append(float(nb.mouth_motion))
            if vals:
                smoothed[(idx, pos)] = sum(vals) / float(len(vals))
    return smoothed


def extract_vocal_energy_envelope(
    video_path: Union[str, Path],
    start_time: float = 0.0,
    end_time: Optional[float] = None,
    hop_s: float = 0.05,
    vad_intervals: Optional[Sequence[Tuple[float, float]]] = None,
) -> List[Tuple[float, float]]:
    """Extract normalized [0.0, 1.0] vocal-band RMS energy curve via PyAV at hop_s resolution."""
    path = Path(video_path)
    if not path.is_file():
        return []

    hop = max(0.02, float(hop_s))
    s_t = max(0.0, float(start_time))
    e_t = float(end_time) if end_time is not None else None

    try:
        import av
    except Exception:
        return []

    bin_sum_sq: Dict[int, float] = {}
    bin_counts: Dict[int, int] = {}
    prev_sample = 0.0
    try:
        with av.open(str(path)) as container:
            audio_streams = [s for s in container.streams if s.type == "audio"]
            if not audio_streams:
                return []
            stream = audio_streams[0]
            time_base = getattr(stream, "time_base", None)

            c_start = getattr(container, "start_time", None)
            base_pts_s: Optional[float] = (
                float(c_start) / float(av.time_base)
                if isinstance(c_start, (int, float)) and abs(c_start) < 10**15
                else None
            )
            if base_pts_s is None:
                s_start = getattr(stream, "start_time", None)
                if isinstance(s_start, (int, float)) and time_base is not None and abs(s_start) < 10**15:
                    base_pts_s = float(s_start * time_base)

            if s_t > 0.5:
                try:
                    seek_s = (base_pts_s + s_t) if base_pts_s is not None else s_t
                    container.seek(int(seek_s * av.time_base), any_frame=False, backward=True)
                except Exception:
                    pass

            for packet in container.demux(stream):
                try:
                    frames = packet.decode()
                except Exception:
                    continue
                stop_now = False
                for aframe in frames:
                    if aframe.time is not None:
                        raw_t = float(aframe.time)
                    elif aframe.pts is not None and time_base is not None:
                        raw_t = float(aframe.pts * time_base)
                    else:
                        continue
                    if base_pts_s is None:
                        base_pts_s = raw_t if s_t <= 0.5 else 0.0
                    ft = raw_t - base_pts_s
                    sr = int(getattr(aframe, "sample_rate", 0) or getattr(stream, "sample_rate", 0) or 16000)
                    arr = aframe.to_ndarray()
                    if arr.ndim == 2:
                        if arr.shape[0] <= 8 and arr.shape[1] > arr.shape[0]:
                            mono = np.mean(arr.astype(np.float32), axis=0)
                        else:
                            mono = np.mean(arr.astype(np.float32), axis=1)
                    else:
                        mono = arr.astype(np.float32).reshape(-1)
                    if mono.size == 0:
                        continue
                    if np.issubdtype(arr.dtype, np.integer):
                        max_int = float(max(1, abs(np.iinfo(arr.dtype).min)))
                        mono = mono / max_int
                    else:
                        mono = np.clip(mono, -1.0, 1.0)

                    frame_dur = float(mono.size) / float(max(1, sr))
                    if (ft + frame_dur) < s_t - 0.05:
                        continue
                    if e_t is not None and ft > e_t + 0.05:
                        stop_now = True
                        break

                    # Simple 1st-order vocal pre-emphasis (emphasizes speech formants over rumble)
                    hp = np.empty_like(mono)
                    hp[0] = mono[0] - 0.95 * prev_sample
                    if mono.size > 1:
                        hp[1:] = mono[1:] - 0.95 * mono[:-1]
                    prev_sample = float(mono[-1])

                    sample_ts = (ft - s_t) + np.arange(mono.size, dtype=np.float64) / float(max(1, sr))
                    valid_mask = sample_ts >= -1e-6
                    if e_t is not None:
                        valid_mask &= sample_ts <= (e_t - s_t + 1e-6)
                    if not np.any(valid_mask):
                        continue
                    ts_v = np.maximum(0.0, sample_ts[valid_mask])
                    sq_v = (hp[valid_mask] * hp[valid_mask]).astype(np.float64)
                    bins = np.floor(ts_v / hop).astype(np.int64)
                    uniq_bins, inv = np.unique(bins, return_inverse=True)
                    sums = np.bincount(inv, weights=sq_v)
                    cnts = np.bincount(inv)
                    for b_id, s_val, c_val in zip(uniq_bins.tolist(), sums.tolist(), cnts.tolist()):
                        bin_sum_sq[b_id] = bin_sum_sq.get(b_id, 0.0) + s_val
                        bin_counts[b_id] = bin_counts.get(b_id, 0) + c_val
                if stop_now:
                    break
    except Exception as exc:
        logger.debug("PyAV vocal energy extraction skipped: %s", exc)
        return []

    if not bin_sum_sq:
        return []

    max_bin = max(bin_sum_sq.keys())
    dbs: List[float] = []
    times: List[float] = []
    for b in range(max_bin + 1):
        cnt = bin_counts.get(b, 0)
        ssq = bin_sum_sq.get(b, 0.0)
        if cnt > 0 and ssq > 1e-12:
            rms = math.sqrt(ssq / float(cnt))
            db = max(-90.0, min(0.0, 20.0 * math.log10(max(1e-9, rms))))
        else:
            db = -90.0
        dbs.append(db)
        times.append(round((b + 0.5) * hop, 3))

    db_arr = np.asarray(dbs, dtype=np.float64)
    active_dbs = db_arr[db_arr > -85.0]
    if active_dbs.size == 0:
        return [(t, 0.0) for t in times]

    p20 = float(np.percentile(active_dbs, 20))
    p95 = float(np.percentile(active_dbs, 95))
    noise_floor = min(-42.0, max(-75.0, p20))
    peak_ceil = max(noise_floor + 18.0, p95)
    norm_arr = np.clip((db_arr - noise_floor) / max(1e-3, peak_ceil - noise_floor), 0.0, 1.0)
    norm_arr = np.where(db_arr < -55.0, 0.0, norm_arr)

    if vad_intervals:
        gated: List[Tuple[float, float]] = []
        for t_val, e_val in zip(times, norm_arr.tolist()):
            in_vad = any((float(vs) - 0.12) <= t_val <= (float(ve) + 0.12) for vs, ve in vad_intervals)
            gated.append((t_val, round(e_val if in_vad else (e_val * 0.20), 4)))
        return gated

    return [(t_val, round(float(e_val), 4)) for t_val, e_val in zip(times, norm_arr.tolist())]


def _sample_audio_energy_at(
    t: float,
    audio_ts: np.ndarray,
    audio_vals: np.ndarray,
    vad_intervals: Optional[Sequence[Tuple[float, float]]] = None,
) -> float:
    if audio_ts.size == 0:
        return 0.0
    val = float(np.interp(t, audio_ts, audio_vals, left=audio_vals[0], right=audio_vals[-1]))
    if vad_intervals and not _is_vad_active(t, vad_intervals):
        val *= 0.20
    return max(0.0, min(1.0, val))


def compute_av_speaker_scores(
    sampled_faces: Sequence[Tuple[float, Sequence[FaceBox]]],
    audio_energy_curve: Sequence[Tuple[float, float]],
    scene_cuts: Sequence[float] = (),
    window_s: float = 0.80,
    vad_intervals: Optional[Sequence[Tuple[float, float]]] = None,
) -> Dict[Tuple[int, int], float]:
    """Compute temporal audio-visual correlation scores [0.0, 1.0] per (frame_idx, face_pos)."""
    if not sampled_faces or not audio_energy_curve:
        return {}

    sorted_curve = sorted((float(t), max(0.0, min(1.0, float(v)))) for t, v in audio_energy_curve)
    audio_ts = np.asarray([p[0] for p in sorted_curve], dtype=np.float64)
    audio_vals = np.asarray([p[1] for p in sorted_curve], dtype=np.float64)

    cuts = sorted(float(c) for c in scene_cuts)
    frame_times = [max(0.0, float(ts)) for ts, _ in sampled_faces]
    frame_audio = [
        _sample_audio_energy_at(t, audio_ts, audio_vals, vad_intervals=vad_intervals)
        for t in frame_times
    ]

    # Partition frames by scene_id so correlation never crosses a scene cut
    frame_scenes: List[int] = []
    sc_id = 0
    cut_idx = 0
    prev_t = -1.0
    for t in frame_times:
        while cut_idx < len(cuts) and cuts[cut_idx] <= t + 1e-4:
            if cuts[cut_idx] > prev_t + 1e-4:
                sc_id += 1
            cut_idx += 1
        frame_scenes.append(sc_id)
        prev_t = t

    half_win = max(0.20, 0.5 * float(window_s))
    n_frames = len(sampled_faces)
    scores: Dict[Tuple[int, int], float] = {}

    for idx, (ts_cur, faces) in enumerate(sampled_faces):
        if not faces:
            continue
        t_cur = frame_times[idx]
        cur_sc = frame_scenes[idx]

        # Find frame index window [lo, hi) within same scene and [t_cur - half_win, t_cur + half_win]
        lo = idx
        while lo > 0 and frame_scenes[lo - 1] == cur_sc and (t_cur - frame_times[lo - 1]) <= half_win + 1e-6:
            lo -= 1
        hi = idx + 1
        while hi < n_frames and frame_scenes[hi] == cur_sc and (frame_times[hi] - t_cur) <= half_win + 1e-6:
            hi += 1

        for pos, face in enumerate(faces):
            tid = face.track_id
            m_list: List[float] = []
            a_list: List[float] = []
            for k in range(lo, hi):
                k_faces = sampled_faces[k][1]
                matched_m: Optional[float] = None
                if tid is not None:
                    for kf in k_faces:
                        if kf.track_id == tid:
                            matched_m = float(kf.mouth_motion)
                            break
                else:
                    best_d2 = 0.12 * 0.12
                    for kf in k_faces:
                        d2 = (kf.cx - face.cx) ** 2 + (kf.cy - face.cy) ** 2
                        if d2 <= best_d2:
                            best_d2 = d2
                            matched_m = float(kf.mouth_motion)
                if matched_m is not None:
                    m_list.append(matched_m)
                    a_list.append(frame_audio[k])

            if not m_list:
                scores[(idx, pos)] = 0.0
                continue

            m_arr = np.asarray(m_list, dtype=np.float64)
            a_arr = np.asarray(a_list, dtype=np.float64)
            m_mean = float(np.mean(m_arr))
            a_mean = float(np.mean(a_arr))

            # Silence gate: strongly penalize mouth motion (silent laugh/nod) when audio is quiet
            if a_mean < 0.12:
                scores[(idx, pos)] = round(max(0.0, min(1.0, 0.10 * m_mean)), 4)
                continue

            co_act = min(1.0, float(np.mean(m_arr * a_arr)) / max(0.12, a_mean))
            silent_leak = float(np.mean(m_arr * (1.0 - a_arr)))

            m_std = float(np.std(m_arr))
            a_std = float(np.std(a_arr))
            if m_std >= 0.03 and a_std >= 0.04 and len(m_list) >= 3:
                corr = float(np.mean((m_arr - m_mean) * (a_arr - a_mean)) / (m_std * a_std))
                corr = max(-1.0, min(1.0, corr))
                pos_corr = max(0.0, corr)
                neg_pen = 0.35 * max(0.0, -corr)
                raw = (0.55 * pos_corr) + (0.45 * co_act) - neg_pen
            else:
                # Constant sustained speech over full window: rely on co-activation vs silent leakage
                raw = co_act

            raw -= 0.45 * max(0.0, silent_leak - 0.10)
            speech_strength = min(1.0, a_mean / 0.35)
            asd_score = max(0.0, min(1.0, raw * (0.55 + 0.45 * speech_strength)))
            scores[(idx, pos)] = round(asd_score, 4)

    return scores


def segment_speech_turns(
    words: Sequence[Any],
    pause_threshold_s: float = 0.25,
    scene_cuts: Sequence[float] = (),
    min_timestamp: float = 0.0,
    max_timestamp: Optional[float] = None,
) -> List[Tuple[float, float]]:
    """Group Whisper words into contiguous speech turns split at pauses (>=0.25s), punctuation, or scene cuts."""
    if not words:
        return []

    valid_words: List[Tuple[float, float, str]] = []
    for w in words:
        ws = float(getattr(w, "start", 0.0))
        we = float(getattr(w, "end", ws))
        txt = str(getattr(w, "word", "") or "").strip()
        if not txt:
            continue
        if max_timestamp is not None and ws > float(max_timestamp) + 1e-4:
            continue
        if we < float(min_timestamp) - 1e-4:
            continue
        ws_c = max(float(min_timestamp), ws)
        we_c = max(ws_c, min(we, ws + 1.0))
        if max_timestamp is not None:
            we_c = min(float(max_timestamp), we_c)
        valid_words.append((ws_c, we_c, txt))

    if not valid_words:
        return []

    valid_words.sort(key=lambda item: (item[0], item[1]))
    sorted_cuts = sorted(float(c) for c in scene_cuts)
    pause_thresh = max(0.05, float(pause_threshold_s))
    turns: List[Tuple[float, float]] = []

    turn_start = max(float(min_timestamp), valid_words[0][0] - 0.08)
    for idx in range(len(valid_words) - 1):
        ws_cur, we_cur, txt_cur = valid_words[idx]
        ws_next, _we_next, _txt_next = valid_words[idx + 1]
        gap = ws_next - we_cur

        has_terminal_punct = bool(
            txt_cur and txt_cur[-1] in (".", "?", "!", "…", '"', "'", "”", "’", ")", "]")
            and any(ch in txt_cur[-3:] for ch in (".", "?", "!", "…"))
        )
        crosses_cut = next((c for c in sorted_cuts if (we_cur - 1e-4) < c <= (ws_next + 1e-4)), None)

        if crosses_cut is not None:
            split_t = float(crosses_cut)
            turns.append((round(turn_start, 3), round(max(turn_start + 0.02, split_t), 3)))
            turn_start = split_t
        elif gap >= pause_thresh or (has_terminal_punct and gap >= 0.04):
            split_t = we_cur + 0.5 * max(0.0, gap)
            turns.append((round(turn_start, 3), round(max(turn_start + 0.02, split_t), 3)))
            turn_start = split_t

    last_end = valid_words[-1][1] + 0.12
    if max_timestamp is not None:
        last_end = min(float(max_timestamp), last_end)
    turns.append((round(turn_start, 3), round(max(turn_start + 0.02, last_end), 3)))
    return turns


def _score_face_speaker(
    face: FaceBox,
    tracking_mode: str = "follow_speaker",
    vad_active: bool = True,
    has_identity_refs: bool = False,
    mouth_motion_override: Optional[float] = None,
    av_speaker_score: Optional[float] = None,
) -> float:
    area_score = min(1.0, face.area / 0.08)
    webcam_val = 1.0 if face.is_webcam_box else 0.0
    mouth_val = float(face.mouth_motion) if mouth_motion_override is None else float(mouth_motion_override)
    eff_av = av_speaker_score if av_speaker_score is not None else face.av_speaker_score

    if tracking_mode == "lock_primary":
        if has_identity_refs or face.identity_score > 0.0:
            if face.identity_score < 0.35:
                return 0.08 * ((0.30 * webcam_val) + (0.70 * area_score))
            return (0.62 * face.identity_score) + (0.23 * webcam_val) + (0.15 * area_score)
        return (0.45 * webcam_val) + (0.35 * area_score) + (0.20 * mouth_val)

    center_bias = max(0.0, 1.0 - abs(face.cx - 0.5) * 1.4)
    webcam_bonus = 0.08 if face.is_webcam_box else 0.0
    if eff_av is not None:
        return (0.65 * float(eff_av)) + (0.22 * area_score) + (0.13 * center_bias) + webcam_bonus
    gated_mouth = mouth_val if vad_active else (mouth_val * 0.25)
    return (0.50 * gated_mouth) + (0.35 * area_score) + (0.15 * center_bias) + webcam_bonus


def _is_vad_active(t: float, vad_intervals: Optional[Sequence[Tuple[float, float]]]) -> bool:
    if not vad_intervals:
        return True
    return any((float(s) - 0.15) <= t <= (float(e) + 0.15) for s, e in vad_intervals)


def _to_pixel_bounds(
    box: Any,
    source_width: int,
    source_height: int,
) -> Optional[Tuple[int, int, int, int]]:
    """Convert a WebcamOverlayBox, CropBox, or 4-tuple to clamped even pixel (x, y, w, h)."""
    if box is None:
        return None
    if hasattr(box, "to_crop_box"):
        cb = box.to_crop_box(source_width, source_height)
        return (cb.x, cb.y, cb.width, cb.height)
    if hasattr(box, "x") and hasattr(box, "y") and hasattr(box, "width") and hasattr(box, "height"):
        return clamp_even_crop((int(box.x), int(box.y), int(box.width), int(box.height)), source_width, source_height)
    if isinstance(box, (tuple, list)) and len(box) == 4:
        x1, y1, x2, y2 = box
        # Normalized [0, 1] rect vs pixel (x, y, w, h)
        if max(float(x1), float(y1), float(x2), float(y2)) <= 1.0 + 1e-4 and float(x2) > float(x1) and float(y2) > float(y1):
            rx = int(round(float(x1) * source_width))
            ry = int(round(float(y1) * source_height))
            rw = max(64, int(round((float(x2) - float(x1)) * source_width)))
            rh = max(64, int(round((float(y2) - float(y1)) * source_height)))
            return clamp_even_crop((rx, ry, rw, rh), source_width, source_height)
        return clamp_even_crop((int(x1), int(y1), int(x2), int(y2)), source_width, source_height)
    return None


def _intersect_bounds(
    a: Tuple[int, int, int, int],
    b: Tuple[int, int, int, int],
    source_width: int,
    source_height: int,
) -> Tuple[int, int, int, int]:
    ix1 = max(a[0], b[0])
    iy1 = max(a[1], b[1])
    ix2 = min(a[0] + a[2], b[0] + b[2])
    iy2 = min(a[1] + a[3], b[1] + b[3])
    if (ix2 - ix1) >= 64 and (iy2 - iy1) >= 64:
        return clamp_even_crop((ix1, iy1, ix2 - ix1, iy2 - iy1), source_width, source_height)
    return b


def _resolve_active_bounds(
    face: Optional[FaceBox],
    webcam_boxes: Optional[Sequence[Any]],
    max_crop_box: Optional[Any],
    source_width: int,
    source_height: int,
) -> Optional[Tuple[int, int, int, int]]:
    """Resolve active pixel bounds from matching WebcamOverlayBox, face.webcam_box, or max_crop_box."""
    max_bounds = _to_pixel_bounds(max_crop_box, source_width, source_height)
    matched_wb = None
    if face is not None and webcam_boxes:
        for wb in webcam_boxes:
            if hasattr(wb, "contains_point"):
                if wb.contains_point(face.cx, face.cy, margin=0.05):
                    matched_wb = wb
                    break
            elif hasattr(wb, "x1") and hasattr(wb, "x2") and hasattr(wb, "y1") and hasattr(wb, "y2"):
                if (wb.x1 - 0.05) <= face.cx <= (wb.x2 + 0.05) and (wb.y1 - 0.05) <= face.cy <= (wb.y2 + 0.05):
                    matched_wb = wb
                    break

    wb_bounds = _to_pixel_bounds(matched_wb, source_width, source_height)
    if wb_bounds is None and face is not None and getattr(face, "webcam_box", None) is not None:
        wb_bounds = _to_pixel_bounds(face.webcam_box, source_width, source_height)

    if wb_bounds is not None and max_bounds is not None:
        if float(getattr(matched_wb, "confidence", 1.0)) < 0.45:
            return _intersect_bounds(wb_bounds, max_bounds, source_width, source_height)
        return wb_bounds
    return wb_bounds if wb_bounds is not None else max_bounds


def _fit_crop_in_bounds(
    crop_width: int,
    crop_height: int,
    bw: int,
    bh: int,
) -> Tuple[int, int]:
    """Fit (crop_width, crop_height) inside (bw, bh) preserving aspect ratio, even-aligned >= 64."""
    if crop_width <= bw and crop_height <= bh:
        return max(2, crop_width - (crop_width % 2)), max(2, crop_height - (crop_height % 2))
    ar = crop_width / float(max(1, crop_height))
    scale = min(bw / float(max(1, crop_width)), bh / float(max(1, crop_height)))
    eff_cw = int(round(crop_width * scale))
    eff_ch = int(round(crop_height * scale))
    if eff_cw > bw:
        eff_cw = bw
        eff_ch = int(round(eff_cw / ar))
    if eff_ch > bh:
        eff_ch = bh
        eff_cw = int(round(eff_ch * ar))
    eff_cw = max(min(64, bw), min(bw, eff_cw))
    eff_ch = max(min(64, bh), min(bh, eff_ch))
    eff_cw -= eff_cw % 2
    eff_ch -= eff_ch % 2
    return max(2, eff_cw), max(2, eff_ch)


def _target_crop_for_face(
    face: Optional[FaceBox],
    source_width: int,
    source_height: int,
    crop_width: int,
    crop_height: int,
    webcam_boxes: Optional[Sequence[Any]] = None,
    max_crop_box: Optional[Any] = None,
    subtitle_safe_bottom_ratio: Optional[float] = None,
) -> Tuple[float, float]:
    is_subframe_track = crop_height < int(source_height * 0.85)
    max_b_check = _to_pixel_bounds(max_crop_box, source_width, source_height) if max_crop_box is not None else None
    has_strict_max_bounds = bool(
        max_b_check is not None and (max_b_check[2] < source_width or max_b_check[3] < source_height)
    )
    bounds: Optional[Tuple[int, int, int, int]] = None
    eff_cw, eff_ch = crop_width, crop_height
    if (is_subframe_track and (bool(webcam_boxes) or max_crop_box is not None)) or has_strict_max_bounds:
        bounds = (
            _resolve_active_bounds(face, webcam_boxes, max_crop_box, source_width, source_height)
            if is_subframe_track
            else max_b_check
        )
        if bounds is not None:
            eff_cw, eff_ch = _fit_crop_in_bounds(crop_width, crop_height, bounds[2], bounds[3])

    if face is None:
        if bounds is not None:
            bx, by, bw, bh = bounds
            return (
                float(bx) + 0.5 * max(0, bw - eff_cw),
                float(by) + 0.5 * max(0, bh - eff_ch),
            )
        return (
            0.5 * (source_width - crop_width),
            0.5 * (source_height - crop_height),
        )

    raw_x = (face.cx * source_width) - (0.5 * eff_cw)

    face_top_px = float(face.y1) * float(source_height)
    face_bot_px = float(face.y2) * float(source_height)
    face_h_px = max(1.0, float(face.height) * float(source_height))

    eye_y_px = (float(face.y1) + 0.38 * float(face.height)) * float(source_height)
    if face.landmarks is not None and len(face.landmarks) >= 2:
        lm0_y = float(face.landmarks[0][1])
        lm1_y = float(face.landmarks[1][1])
        eye_y_norm = 0.5 * (lm0_y + lm1_y)
        if float(face.y1) <= eye_y_norm <= float(face.y2):
            eye_y_px = eye_y_norm * float(source_height)

    head_top_px = face_top_px - 0.32 * face_h_px
    chin_px = face_bot_px + 0.06 * face_h_px

    base_eye_ratio = 0.37 if is_subframe_track else 0.35
    if (face_h_px / max(1.0, float(eff_ch))) > 0.35:
        base_eye_ratio = min(0.38, base_eye_ratio + 0.03)

    sub_r = (
        max(0.0, min(0.50, float(subtitle_safe_bottom_ratio)))
        if subtitle_safe_bottom_ratio is not None
        else 0.0
    )
    usable_h = (1.0 - sub_r) * float(eff_ch) if sub_r > 0.0 else float(eff_ch)
    target_eye_y = (
        min(base_eye_ratio * float(eff_ch), 0.42 * usable_h)
        if sub_r > 0.0
        else (base_eye_ratio * float(eff_ch))
    )
    raw_y = eye_y_px - target_eye_y

    min_headroom = max(0.06 * float(eff_ch), 0.12 * face_h_px)
    max_y_headroom = head_top_px - min_headroom
    bottom_limit_h = usable_h if sub_r > 0.0 else (0.94 * float(eff_ch))
    min_y_chin = chin_px - bottom_limit_h
    if min_y_chin <= max_y_headroom:
        raw_y = max(min_y_chin, min(max_y_headroom, raw_y))
    else:
        raw_y = min(head_top_px, max(raw_y, min_y_chin))

    if bounds is not None:
        bx, by, bw, bh = bounds
        raw_x = max(float(bx), min(float(bx + max(0, bw - eff_cw)), raw_x))
        raw_y = max(float(by), min(float(by + max(0, bh - eff_ch)), raw_y))
    else:
        raw_x = max(0.0, min(float(max(0, source_width - eff_cw)), raw_x))
        raw_y = max(0.0, min(float(max(0, source_height - eff_ch)), raw_y))
    return raw_x, raw_y


def _bbox_iou(a: FaceBox, b: FaceBox) -> float:
    """Compute Intersection-over-Union between two normalized FaceBox instances."""
    ix1 = max(float(a.x1), float(b.x1))
    iy1 = max(float(a.y1), float(b.y1))
    ix2 = min(float(a.x2), float(b.x2))
    iy2 = min(float(a.y2), float(b.y2))
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0.0:
        return 0.0
    union = float(a.area) + float(b.area) - inter
    return (inter / union) if union > 1e-8 else 0.0


def _linear_sum_assignment_max(score_matrix: np.ndarray) -> List[Tuple[int, int]]:
    """Pure-NumPy Hungarian algorithm maximizing total score on an M x N matrix."""
    mat = np.asarray(score_matrix, dtype=np.float64)
    if mat.ndim != 2 or mat.shape[0] == 0 or mat.shape[1] == 0:
        return []
    n_rows, n_cols = mat.shape
    k = max(n_rows, n_cols)
    max_val = float(np.max(mat))
    cost = np.full((k + 1, k + 1), max_val, dtype=np.float64)
    cost[1 : n_rows + 1, 1 : n_cols + 1] = max_val - mat

    u = np.zeros(k + 1, dtype=np.float64)
    v = np.zeros(k + 1, dtype=np.float64)
    p = np.zeros(k + 1, dtype=np.int32)
    way = np.zeros(k + 1, dtype=np.int32)

    for i in range(1, k + 1):
        p[0] = i
        j0 = 0
        minv = np.full(k + 1, np.inf, dtype=np.float64)
        used = np.zeros(k + 1, dtype=bool)
        while True:
            used[j0] = True
            i0 = int(p[j0])
            delta = np.inf
            j1 = 0
            for j in range(1, k + 1):
                if not used[j]:
                    cur = cost[i0, j] - u[i0] - v[j]
                    if cur < minv[j]:
                        minv[j] = cur
                        way[j] = j0
                    if minv[j] < delta:
                        delta = minv[j]
                        j1 = j
            for j in range(k + 1):
                if used[j]:
                    u[int(p[j])] += delta
                    v[j] -= delta
                else:
                    minv[j] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while True:
            j1 = int(way[j0])
            p[j0] = p[j1]
            j0 = j1
            if j0 == 0:
                break

    pairs: List[Tuple[int, int]] = []
    for j in range(1, n_cols + 1):
        r_idx = int(p[j]) - 1
        c_idx = j - 1
        if 0 <= r_idx < n_rows and 0 <= c_idx < n_cols:
            pairs.append((r_idx, c_idx))
    return pairs


def _clone_facebox(f: FaceBox, **updates: Any) -> FaceBox:
    """Create a shallow copy of a FaceBox with optional field overrides."""
    return FaceBox(
        x1=float(updates.get("x1", f.x1)),
        y1=float(updates.get("y1", f.y1)),
        x2=float(updates.get("x2", f.x2)),
        y2=float(updates.get("y2", f.y2)),
        score=float(updates.get("score", f.score)),
        mouth_motion=float(updates.get("mouth_motion", f.mouth_motion)),
        embedding=updates.get("embedding", f.embedding),
        identity_score=float(updates.get("identity_score", f.identity_score)),
        is_webcam_box=bool(updates.get("is_webcam_box", f.is_webcam_box)),
        webcam_box=updates.get("webcam_box", f.webcam_box),
        landmarks=updates.get("landmarks", f.landmarks),
        track_id=updates.get("track_id", f.track_id),
        av_speaker_score=updates.get("av_speaker_score", f.av_speaker_score),
    )


def track_and_interpolate_faces(
    sampled_faces: Sequence[Tuple[float, Sequence[FaceBox]]],
    scene_cuts: Sequence[float] = (),
    max_occlusion_s: float = 0.80,
) -> List[Tuple[float, List[FaceBox]]]:
    """Assign persistent track_ids (dist + IoU + embedding) and interpolate <=0.8s occlusions."""
    if not sampled_faces:
        return []

    sorted_cuts = sorted(float(c) for c in scene_cuts)
    max_occ = max(0.0, float(max_occlusion_s))

    result_frames: List[Tuple[float, List[FaceBox]]] = [
        (float(ts), [_clone_facebox(f) for f in faces]) for ts, faces in sampled_faces
    ]

    # Active track state: track_id -> dict
    active_tracks: Dict[int, Dict[str, Any]] = {}
    next_track_id = 1
    prev_t = -1.0
    cut_idx = 0
    scene_idx = 0
    frame_scene_ids: List[int] = []

    for ts, faces in result_frames:
        t = max(0.0, float(ts))
        cut_crossed = False
        while cut_idx < len(sorted_cuts) and sorted_cuts[cut_idx] <= t + 1e-4:
            if sorted_cuts[cut_idx] > prev_t + 1e-4:
                cut_crossed = True
            cut_idx += 1

        if cut_crossed:
            active_tracks.clear()
            scene_idx += 1
        frame_scene_ids.append(scene_idx)

        # Prune expired tracks
        expired = [tid for tid, tr in active_tracks.items() if (t - tr["last_t"]) > (max_occ + 1e-4)]
        for tid in expired:
            del active_tracks[tid]

        if faces and active_tracks:
            track_ids = list(active_tracks.keys())
            score_mat = np.zeros((len(track_ids), len(faces)), dtype=np.float64)
            valid_pairs: Dict[Tuple[int, int], float] = {}

            for ti, tid in enumerate(track_ids):
                tr = active_tracks[tid]
                dt = max(0.0, t - tr["last_t"])
                pred_cx = max(0.0, min(1.0, tr["cx"] + tr["vx"] * dt))
                pred_cy = max(0.0, min(1.0, tr["cy"] + tr["vy"] * dt))
                last_box: FaceBox = tr["last_box"]
                diag = max(0.08, float(np.hypot(last_box.width, last_box.height)))
                max_dist = max(0.25, 2.2 * diag)

                for fi, det in enumerate(faces):
                    dist = float(np.hypot(det.cx - pred_cx, det.cy - pred_cy))
                    iou = _bbox_iou(last_box, det)
                    emb_sim: Optional[float] = None
                    if tr["ema_emb"] is not None and det.embedding is not None:
                        emb_sim = max(0.0, cosine_similarity(tr["ema_emb"], det.embedding))

                    if dist > max_dist and not (emb_sim is not None and emb_sim >= 0.70 and dist <= 0.40):
                        continue
                    if emb_sim is not None and emb_sim < 0.30 and iou < 0.25:
                        continue

                    spatial_sim = max(0.0, 1.0 - dist / max(0.22, 1.8 * diag))
                    if emb_sim is not None:
                        affinity = (0.40 * spatial_sim) + (0.25 * iou) + (0.35 * emb_sim)
                    else:
                        affinity = (0.60 * spatial_sim) + (0.40 * iou)

                    if affinity >= 0.28:
                        score_mat[ti, fi] = affinity
                        valid_pairs[(ti, fi)] = affinity

            matched_faces: set[int] = set()
            for ti, fi in _linear_sum_assignment_max(score_mat):
                if (ti, fi) not in valid_pairs:
                    continue
                tid = track_ids[ti]
                det = faces[fi]
                det.track_id = tid
                matched_faces.add(fi)

                tr = active_tracks[tid]
                dt = max(1e-3, t - tr["last_t"])
                inst_vx = max(-0.6, min(0.6, (det.cx - tr["cx"]) / dt))
                inst_vy = max(-0.6, min(0.6, (det.cy - tr["cy"]) / dt))
                tr["vx"] = 0.5 * inst_vx + 0.5 * tr["vx"]
                tr["vy"] = 0.5 * inst_vy + 0.5 * tr["vy"]
                tr["cx"] = det.cx
                tr["cy"] = det.cy
                tr["last_t"] = t
                tr["last_box"] = det
                if det.embedding is not None:
                    det_vec = l2_normalize(np.asarray(det.embedding, dtype=np.float32))
                    if tr["ema_emb"] is None:
                        tr["ema_emb"] = det_vec
                    else:
                        tr["ema_emb"] = l2_normalize(0.75 * tr["ema_emb"] + 0.25 * det_vec)

            for fi, det in enumerate(faces):
                if fi in matched_faces:
                    continue
                tid = next_track_id
                next_track_id += 1
                det.track_id = tid
                active_tracks[tid] = {
                    "cx": det.cx,
                    "cy": det.cy,
                    "vx": 0.0,
                    "vy": 0.0,
                    "last_t": t,
                    "last_box": det,
                    "ema_emb": (
                        l2_normalize(np.asarray(det.embedding, dtype=np.float32))
                        if det.embedding is not None
                        else None
                    ),
                }
        else:
            for det in faces:
                tid = next_track_id
                next_track_id += 1
                det.track_id = tid
                active_tracks[tid] = {
                    "cx": det.cx,
                    "cy": det.cy,
                    "vx": 0.0,
                    "vy": 0.0,
                    "last_t": t,
                    "last_box": det,
                    "ema_emb": (
                        l2_normalize(np.asarray(det.embedding, dtype=np.float32))
                        if det.embedding is not None
                        else None
                    ),
                }

        prev_t = t

    # Phase 2: Short occlusion linear interpolation within the same scene segment
    if max_occ > 0.0 and len(result_frames) >= 3:
        obs_by_scene_track: Dict[Tuple[int, int], List[Tuple[int, float, FaceBox]]] = {}
        for f_idx, (ts, faces) in enumerate(result_frames):
            sc_id = frame_scene_ids[f_idx]
            for f in faces:
                if f.track_id is not None:
                    obs_by_scene_track.setdefault((sc_id, f.track_id), []).append((f_idx, float(ts), f))

        for (_sc_id, tid), obs in obs_by_scene_track.items():
            for j in range(len(obs) - 1):
                idx_a, t_a, fa = obs[j]
                idx_b, t_b, fb = obs[j + 1]
                if idx_b <= idx_a + 1:
                    continue
                gap = t_b - t_a
                if gap <= 1e-6 or gap > max_occ + 1e-4:
                    continue
                if any((t_a + 1e-4) < c <= (t_b + 1e-4) for c in sorted_cuts):
                    continue

                for k in range(idx_a + 1, idx_b):
                    t_k, frame_faces = result_frames[k]
                    if any(existing.track_id == tid for existing in frame_faces):
                        continue
                    alpha = max(0.0, min(1.0, (float(t_k) - t_a) / gap))
                    lerp_lm: Optional[Tuple[Tuple[float, float], ...]] = None
                    if (
                        fa.landmarks is not None
                        and fb.landmarks is not None
                        and len(fa.landmarks) == 5
                        and len(fb.landmarks) == 5
                    ):
                        lerp_lm = tuple(
                            (
                                round((1.0 - alpha) * float(pa[0]) + alpha * float(pb[0]), 5),
                                round((1.0 - alpha) * float(pa[1]) + alpha * float(pb[1]), 5),
                            )
                            for pa, pb in zip(fa.landmarks, fb.landmarks)
                        )
                    both_wc = bool(fa.is_webcam_box and fb.is_webcam_box)
                    frame_faces.append(
                        FaceBox(
                            x1=(1.0 - alpha) * fa.x1 + alpha * fb.x1,
                            y1=(1.0 - alpha) * fa.y1 + alpha * fb.y1,
                            x2=(1.0 - alpha) * fa.x2 + alpha * fb.x2,
                            y2=(1.0 - alpha) * fa.y2 + alpha * fb.y2,
                            score=0.85 * ((1.0 - alpha) * fa.score + alpha * fb.score),
                            mouth_motion=0.0,
                            embedding=fa.embedding if fa.embedding is not None else fb.embedding,
                            identity_score=(1.0 - alpha) * fa.identity_score + alpha * fb.identity_score,
                            is_webcam_box=both_wc,
                            webcam_box=fa.webcam_box if both_wc else None,
                            landmarks=lerp_lm,
                            track_id=tid,
                            av_speaker_score=None,
                        )
                    )

    return result_frames


def build_crop_track(
    sampled_faces: Sequence[Tuple[float, Sequence[FaceBox]]],
    scene_cuts: Sequence[float],
    source_width: int,
    source_height: int,
    crop_width: int,
    crop_height: int,
    ema_alpha: Optional[float] = None,
    deadzone_ratio: Optional[float] = None,
    speaker_dwell_s: Optional[float] = None,
    tracking_mode: str = "follow_speaker",
    vad_intervals: Optional[Sequence[Tuple[float, float]]] = None,
    reset_on_scene_cut: Optional[bool] = None,
    min_face_persistence: int = 1,
    reference_embeddings: Optional[Sequence[Sequence[float]]] = None,
    webcam_boxes: Optional[Sequence[Any]] = None,
    max_crop_box: Optional[Any] = None,
    no_face_behavior: str = "hold_last",
    irl_focus_mode: str = "auto",
    sampled_motion_centers: Optional[Sequence[Tuple[float, Optional[Tuple[float, float]]]]] = None,
    camera_stability: str = "smooth",
    hard_cut_jump_ratio: float = 0.18,
    subtitle_safe_bottom_ratio: Optional[float] = None,
    adaptive_zoom: bool = False,
    max_upscale: float = 2.2,
    target_width: int = 1080,
    target_height: int = 1920,
    max_pan_px_per_sec: Optional[float] = None,
    audio_energy_curve: Optional[Sequence[Tuple[float, float]]] = None,
    words: Optional[Sequence[Any]] = None,
    turn_pause_s: float = 0.25,
    even_step: bool = True,
) -> List[CropKeyframe]:
    """Build offline zero-lag, identity-, speaker-, and subtitle-aware crop keyframes across scene cuts."""
    if not sampled_faces or tracking_mode == "static":
        cx, cy, cw, ch = clamp_even_crop(
            (
                int(round((source_width - crop_width) / 2.0)),
                int(round((source_height - crop_height) / 2.0)),
                crop_width,
                crop_height,
            ),
            source_width,
            source_height,
        )
        return [CropKeyframe(timestamp=0.0, x=cx, y=cy, width=cw, height=ch, is_cut=False)]

    _, eff_deadzone, eff_dwell, score_switch_ratio = _stability_params(
        camera_stability=camera_stability,
        ema_alpha=ema_alpha,
        deadzone_ratio=deadzone_ratio,
        speaker_dwell_s=speaker_dwell_s,
    )
    smooth_sigma_s, max_pan_ratio, ease_sigma_s, drift_tau_s = _cinematographer_params(
        camera_stability=camera_stability
    )
    if max_pan_px_per_sec is not None and float(max_pan_px_per_sec) > 0.0:
        eff_max_pan_x = float(max_pan_px_per_sec)
        eff_max_pan_y = float(max_pan_px_per_sec)
    else:
        eff_max_pan_x = max(120.0, float(max_pan_ratio) * float(source_width))
        eff_max_pan_y = max(80.0, float(max_pan_ratio) * float(source_height))

    no_face_val = str(getattr(no_face_behavior, "value", no_face_behavior) or "hold_last").lower()
    irl_focus_val = str(getattr(irl_focus_mode, "value", irl_focus_mode) or "auto").lower()
    deadzone_x = max(2.0, eff_deadzone * source_width)
    deadzone_y = max(2.0, eff_deadzone * source_height)
    do_cut_reset = (tracking_mode != "lock_primary") if reset_on_scene_cut is None else bool(reset_on_scene_cut)

    if min_face_persistence > 1:
        all_pts = [(idx, f.cx, f.cy) for idx, (_, fl) in enumerate(sampled_faces) for f in fl]
        filtered_sampled: List[Tuple[float, Sequence[FaceBox]]] = []
        for idx, (ts, fl) in enumerate(sampled_faces):
            kept_faces = [
                f
                for f in fl
                if len({
                    j
                    for j, px, py in all_pts
                    if ((f.cx - px) ** 2 + (f.cy - py) ** 2) <= (0.16 ** 2)
                }) >= min_face_persistence
            ]
            filtered_sampled.append((ts, kept_faces))
        sampled_faces = filtered_sampled

    has_identity_refs = bool(reference_embeddings) or any(
        f.identity_score > 0.0 for _, fl in sampled_faces for f in fl
    )
    if reference_embeddings:
        for _, fl in sampled_faces:
            for f in fl:
                if f.identity_score <= 0.0 and f.embedding is not None:
                    f.identity_score = best_reference_similarity(f.embedding, reference_embeddings)

    sorted_cuts = sorted(float(c) for c in scene_cuts)
    cut_idx = 0

    active_center: Optional[Tuple[float, float]] = None
    active_track_id: Optional[int] = None
    prev_chosen_center: Optional[Tuple[float, float]] = None
    prev_chosen_track_id: Optional[int] = None
    challenger_start_t: Optional[float] = None
    prev_t = -1.0
    effective_dwell = max(eff_dwell, 1.50) if tracking_mode == "lock_primary" else eff_dwell
    smoothed_mouth = _compute_smoothed_mouth_motions(sampled_faces, scene_cuts=sorted_cuts)
    av_scores: Dict[Tuple[int, int], float] = (
        compute_av_speaker_scores(
            sampled_faces,
            audio_energy_curve=audio_energy_curve,
            scene_cuts=sorted_cuts,
            vad_intervals=vad_intervals,
        )
        if audio_energy_curve
        else {}
    )

    # Whisper speech-turn speaker election (follow_speaker only)
    turn_frame_targets: Dict[int, Any] = {}
    turn_hold_between = False
    if tracking_mode == "follow_speaker" and words:
        max_ts = max(float(ts) for ts, _ in sampled_faces)
        speech_turns = segment_speech_turns(
            words,
            pause_threshold_s=turn_pause_s,
            scene_cuts=sorted_cuts,
            min_timestamp=0.0,
            max_timestamp=max_ts + 0.5,
        )
        if speech_turns:
            turn_hold_between = True
            # Map each frame to its scene_id for turn isolation across scene cuts
            f_scenes: List[int] = []
            _sc = 0
            _ci = 0
            _pt = -1.0
            for ts_v, _ in sampled_faces:
                tv = max(0.0, float(ts_v))
                while _ci < len(sorted_cuts) and sorted_cuts[_ci] <= tv + 1e-4:
                    if sorted_cuts[_ci] > _pt + 1e-4 and do_cut_reset:
                        _sc += 1
                    _ci += 1
                f_scenes.append(_sc)
                _pt = tv

            def _speaker_key(face: FaceBox) -> Any:
                if face.track_id is not None:
                    return ("tid", int(face.track_id))
                return ("pos", int(round(face.cx / 0.16)), int(round(face.cy / 0.16)))

            # Build per-turn candidate speaker scores
            turn_records: List[Dict[str, Any]] = []
            for turn_s, turn_e in speech_turns:
                idxs_in_turn = [
                    i
                    for i, (ts_v, fl) in enumerate(sampled_faces)
                    if fl and (turn_s - 1e-4) <= max(0.0, float(ts_v)) <= (turn_e + 1e-4)
                ]
                if not idxs_in_turn:
                    continue
                # Split by scene_id if a turn ever spans a cut
                by_sc: Dict[int, List[int]] = {}
                for i in idxs_in_turn:
                    by_sc.setdefault(f_scenes[i], []).append(i)
                for sc_val, sc_idxs in by_sc.items():
                    key_totals: Dict[Any, float] = {}
                    key_counts: Dict[Any, int] = {}
                    for i in sc_idxs:
                        t_i = max(0.0, float(sampled_faces[i][0]))
                        vad_i = _is_vad_active(t_i, vad_intervals)
                        for pos_i, f_i in enumerate(sampled_faces[i][1]):
                            sk = _speaker_key(f_i)
                            sc_i = _score_face_speaker(
                                f_i,
                                tracking_mode=tracking_mode,
                                vad_active=vad_i,
                                has_identity_refs=has_identity_refs,
                                mouth_motion_override=smoothed_mouth.get((i, pos_i)),
                                av_speaker_score=av_scores.get((i, pos_i)),
                            )
                            key_totals[sk] = key_totals.get(sk, 0.0) + sc_i
                            key_counts[sk] = key_counts.get(sk, 0) + 1
                    if not key_totals:
                        continue
                    key_avgs = {k: key_totals[k] / float(key_counts[k]) for k in key_totals}
                    best_k = max(key_avgs, key=lambda k: key_avgs[k])
                    turn_records.append({
                        "sc": sc_val,
                        "s": turn_s,
                        "e": turn_e,
                        "dur": max(0.0, turn_e - turn_s),
                        "idxs": sc_idxs,
                        "avgs": key_avgs,
                        "best_k": best_k,
                    })

            # Anti-ping-pong hysteresis across turns within each scene
            cur_sc_id: Optional[int] = None
            cur_k: Any = None
            elected_keys: List[Any] = []
            for r_idx, rec in enumerate(turn_records):
                if rec["sc"] != cur_sc_id:
                    cur_sc_id = rec["sc"]
                    cur_k = rec["best_k"]
                    elected_keys.append(cur_k)
                    continue
                cand_k = rec["best_k"]
                if cand_k == cur_k or cur_k not in rec["avgs"]:
                    cur_k = cand_k
                    elected_keys.append(cur_k)
                    continue
                cur_avg = rec["avgs"][cur_k]
                cand_avg = rec["avgs"][cand_k]
                is_short = rec["dur"] < effective_dwell
                req_ratio = (score_switch_ratio * 1.15) if is_short else score_switch_ratio
                # Absorb A -> short B -> A backchannel
                next_returns_to_cur = (
                    is_short
                    and (r_idx + 1) < len(turn_records)
                    and turn_records[r_idx + 1]["sc"] == cur_sc_id
                    and turn_records[r_idx + 1]["best_k"] == cur_k
                )
                if (not next_returns_to_cur) and cand_avg > max(0.05, cur_avg * req_ratio):
                    cur_k = cand_k
                elected_keys.append(cur_k)

            for rec, ek in zip(turn_records, elected_keys):
                for i in rec["idxs"]:
                    turn_frame_targets[i] = ek
    is_subframe_track = crop_height < int(source_height * 0.85)
    max_b_strict = _to_pixel_bounds(max_crop_box, source_width, source_height) if max_crop_box is not None else None
    has_strict_max_bounds = bool(
        max_b_strict is not None and (max_b_strict[2] < source_width or max_b_strict[3] < source_height)
    )
    clamping_active = (is_subframe_track and (bool(webcam_boxes) or max_crop_box is not None)) or has_strict_max_bounds
    fixed_cw, fixed_ch = crop_width, crop_height
    if clamping_active:
        candidate_bounds: List[Tuple[int, int, int, int]] = []
        max_b = max_b_strict
        if max_b is not None:
            candidate_bounds.append(max_b)
        if is_subframe_track:
            for wb in webcam_boxes or []:
                wb_b = _to_pixel_bounds(wb, source_width, source_height)
                if wb_b is not None:
                    candidate_bounds.append(wb_b)
            for _, fl in sampled_faces:
                for f in fl:
                    fb = _resolve_active_bounds(f, webcam_boxes, max_crop_box, source_width, source_height)
                    if fb is not None:
                        candidate_bounds.append(fb)
        if candidate_bounds:
            min_bw = min(b[2] for b in candidate_bounds)
            min_bh = min(b[3] for b in candidate_bounds)
            fixed_cw, fixed_ch = _fit_crop_in_bounds(crop_width, crop_height, min_bw, min_bh)

    last_bounds: Optional[Tuple[int, int, int, int]] = (
        (
            _resolve_active_bounds(None, webcam_boxes, max_crop_box, source_width, source_height)
            if is_subframe_track
            else max_b_strict
        )
        if clamping_active
        else None
    )
    if clamping_active and last_bounds is None:
        for _, fl in sampled_faces:
            for f in fl:
                cand_b = _resolve_active_bounds(f, webcam_boxes, max_crop_box, source_width, source_height)
                if cand_b is not None:
                    last_bounds = cand_b
                    break
            if last_bounds is not None:
                break
        if last_bounds is None and webcam_boxes:
            last_bounds = _to_pixel_bounds(webcam_boxes[0], source_width, source_height)

    # Pass 1: Target & speaker election + scene/cut partitioning
    plan_entries: List[Dict[str, Any]] = []
    scene_id = 0
    has_prior_pos = False
    prev_mode: Optional[str] = None

    for frame_idx, (ts, faces) in enumerate(sampled_faces):
        t = max(0.0, float(ts))
        cut_happened = False
        while cut_idx < len(sorted_cuts) and sorted_cuts[cut_idx] <= t + 1e-4:
            if sorted_cuts[cut_idx] > prev_t + 1e-4:
                cut_happened = True
            cut_idx += 1

        cut_reset_now = bool(cut_happened and do_cut_reset)
        if cut_reset_now:
            active_center = None
            active_track_id = None
            prev_chosen_center = None
            prev_chosen_track_id = None
            challenger_start_t = None
            scene_id += 1

        motion_center = _lookup_motion_center(frame_idx, t, len(sampled_faces), sampled_motion_centers)
        prefer_object_motion = (
            irl_focus_val == "object_motion"
            and motion_center is not None
            and (not faces or max(f.area for f in faces) < 0.035)
        )

        vad_on = _is_vad_active(t, vad_intervals)
        face_pos_map = {id(f): pos for pos, f in enumerate(faces)}
        score_fn = lambda f: _score_face_speaker(
            f,
            tracking_mode=tracking_mode,
            vad_active=vad_on,
            has_identity_refs=has_identity_refs,
            mouth_motion_override=smoothed_mouth.get((frame_idx, face_pos_map.get(id(f), -1))),
            av_speaker_score=av_scores.get((frame_idx, face_pos_map.get(id(f), -1))),
        )

        chosen_face: Optional[FaceBox] = None
        snap_on_identity_jump = False
        snap_on_speaker_jump = False
        speaker_switched_soft = False
        if faces and not prefer_object_motion:
            best_face = max(faces, key=score_fn)
            best_score = score_fn(best_face)

            matched_current: Optional[FaceBox] = None
            if active_track_id is not None:
                id_matches = [f for f in faces if f.track_id is not None and f.track_id == active_track_id]
                if id_matches:
                    matched_current = max(id_matches, key=score_fn)
            if matched_current is None and active_center is not None:
                near = [
                    f
                    for f in faces
                    if ((f.cx - active_center[0]) ** 2 + (f.cy - active_center[1]) ** 2) ** 0.5 <= 0.16
                ]
                if near:
                    matched_current = max(near, key=score_fn)

            turn_key = turn_frame_targets.get(frame_idx)
            if tracking_mode == "follow_speaker" and turn_hold_between:
                turn_match: Optional[FaceBox] = None
                if turn_key is not None:
                    if turn_key[0] == "tid":
                        tid_m = [f for f in faces if f.track_id == turn_key[1]]
                        if tid_m:
                            turn_match = max(tid_m, key=score_fn)
                    else:
                        tx = (turn_key[1] * 0.16)
                        ty = (turn_key[2] * 0.16)
                        near_t = [f for f in faces if ((f.cx - tx) ** 2 + (f.cy - ty) ** 2) ** 0.5 <= 0.22]
                        if near_t:
                            turn_match = max(near_t, key=score_fn)
                if turn_match is not None:
                    chosen_face = turn_match
                    active_center = (chosen_face.cx, chosen_face.cy)
                    if matched_current is not None and turn_match is not matched_current:
                        speaker_switched_soft = True
                elif matched_current is not None:
                    # Pause between turns: hold current speaker instead of switching mid-silence
                    chosen_face = matched_current
                    active_center = (chosen_face.cx, chosen_face.cy)
                else:
                    chosen_face = best_face
                    active_center = (chosen_face.cx, chosen_face.cy)
                challenger_start_t = None
            elif tracking_mode == "lock_primary" and has_identity_refs and best_face.identity_score < 0.35:
                if matched_current is not None and matched_current.identity_score >= 0.30:
                    chosen_face = matched_current
                    active_center = (chosen_face.cx, chosen_face.cy)
                else:
                    chosen_face = None
            elif matched_current is None:
                if (
                    tracking_mode == "lock_primary"
                    and has_identity_refs
                    and best_face.identity_score < 0.42
                    and has_prior_pos
                ):
                    chosen_face = None
                else:
                    chosen_face = best_face
                    active_center = (chosen_face.cx, chosen_face.cy)
                    challenger_start_t = None
                    if cut_happened and tracking_mode == "lock_primary" and best_face.identity_score >= 0.45:
                        snap_on_identity_jump = True
            else:
                cur_score = score_fn(matched_current)
                if (
                    tracking_mode == "lock_primary"
                    and has_identity_refs
                    and matched_current.identity_score < 0.35
                    and best_face.identity_score >= 0.45
                ):
                    chosen_face = best_face
                    active_center = (chosen_face.cx, chosen_face.cy)
                    challenger_start_t = None
                    snap_on_identity_jump = True
                elif best_face is not matched_current and best_score > max(0.05, cur_score * score_switch_ratio):
                    allow_switch = (
                        not (tracking_mode == "lock_primary" and has_identity_refs)
                        or best_face.identity_score >= max(0.45, matched_current.identity_score + 0.10)
                    )
                    if allow_switch:
                        if challenger_start_t is None:
                            challenger_start_t = t
                        if (t - challenger_start_t) >= effective_dwell:
                            chosen_face = best_face
                            active_center = (chosen_face.cx, chosen_face.cy)
                            challenger_start_t = None
                            speaker_switched_soft = True
                        else:
                            chosen_face = matched_current
                            active_center = (chosen_face.cx, chosen_face.cy)
                    else:
                        chosen_face = matched_current
                        active_center = (chosen_face.cx, chosen_face.cy)
                        challenger_start_t = None
                else:
                    chosen_face = matched_current
                    active_center = (chosen_face.cx, chosen_face.cy)
                    challenger_start_t = None

        active_bounds: Optional[Tuple[int, int, int, int]] = None
        if clamping_active:
            resolved = (
                _resolve_active_bounds(chosen_face, webcam_boxes, max_crop_box, source_width, source_height)
                if is_subframe_track
                else max_b_strict
            )
            active_bounds = resolved if resolved is not None else last_bounds
            if active_bounds is not None:
                last_bounds = active_bounds

        mode = "hold_last"
        if chosen_face is not None:
            mode = "face"
            active_track_id = chosen_face.track_id
            if hard_cut_jump_ratio > 0.0 and has_prior_pos:
                if (
                    chosen_face.track_id is not None
                    and prev_chosen_track_id is not None
                    and chosen_face.track_id != prev_chosen_track_id
                ):
                    snap_on_speaker_jump = True
                elif prev_chosen_center is not None:
                    jump_dx = abs(chosen_face.cx - prev_chosen_center[0])
                    jump_dy = abs(chosen_face.cy - prev_chosen_center[1])
                    jump_dist = (jump_dx * jump_dx + jump_dy * jump_dy) ** 0.5
                    if jump_dx >= hard_cut_jump_ratio or jump_dist >= (hard_cut_jump_ratio * 1.25):
                        snap_on_speaker_jump = True
            prev_chosen_center = (chosen_face.cx, chosen_face.cy)
            prev_chosen_track_id = chosen_face.track_id
        else:
            use_motion = no_face_val == "motion_saliency" or irl_focus_val == "object_motion"
            if use_motion and motion_center is not None:
                mode = "motion"
            elif no_face_val == "center_wide":
                mode = "center_wide"
            elif (not has_prior_pos) or (cut_reset_now and not has_identity_refs):
                mode = "center_init"
            else:
                mode = "hold_last"

        is_cut = bool(cut_happened or snap_on_identity_jump or snap_on_speaker_jump)
        trajectory_reset = bool(cut_reset_now or snap_on_identity_jump or snap_on_speaker_jump)
        is_soft_transition = False
        if not trajectory_reset and frame_idx > 0:
            if mode != prev_mode:
                if mode == "face" and prev_mode == "center_init" and hard_cut_jump_ratio > 0.0:
                    trajectory_reset = True
                else:
                    is_soft_transition = True
            elif speaker_switched_soft:
                is_soft_transition = True

        if trajectory_reset and not cut_reset_now and frame_idx > 0:
            scene_id += 1

        plan_entries.append(
            {
                "t": t,
                "mode": mode,
                "chosen_face": chosen_face,
                "motion_center": motion_center,
                "active_bounds": active_bounds,
                "scene_id": scene_id,
                "is_cut": is_cut,
                "trajectory_reset": trajectory_reset,
                "is_soft_transition": is_soft_transition,
            }
        )
        has_prior_pos = True
        prev_mode = mode
        prev_t = t

    # Pass 2: Per-scene safe adaptive zoom + offline zero-phase camera optimization
    scene_dims: Dict[int, Tuple[int, int]] = {}
    if adaptive_zoom and not clamping_active:
        by_scene: Dict[int, List[Optional[FaceBox]]] = {}
        for entry in plan_entries:
            by_scene.setdefault(entry["scene_id"], []).append(entry["chosen_face"])
        for sid, sfaces in by_scene.items():
            scene_dims[sid] = _compute_segment_adaptive_crop(
                faces=sfaces,
                source_width=source_width,
                source_height=source_height,
                base_crop_width=fixed_cw,
                base_crop_height=fixed_ch,
                max_upscale=max_upscale,
                target_width=target_width,
                target_height=target_height,
            )

    # Partition into contiguous optimization chunks
    chunks: List[List[int]] = []
    for idx, entry in enumerate(plan_entries):
        if (
            not chunks
            or entry["trajectory_reset"]
            or entry["is_soft_transition"]
            or entry["mode"] != plan_entries[chunks[-1][0]]["mode"]
            or entry["scene_id"] != plan_entries[chunks[-1][0]]["scene_id"]
        ):
            chunks.append([idx])
        else:
            chunks[-1].append(idx)

    planned_xy: List[Optional[Tuple[float, float]]] = [None] * len(plan_entries)
    planned_wh: List[Tuple[int, int]] = [(fixed_cw, fixed_ch)] * len(plan_entries)
    last_xy: Optional[Tuple[float, float]] = None
    last_t: float = 0.0

    for chunk in chunks:
        first_entry = plan_entries[chunk[0]]
        mode = first_entry["mode"]
        sid = first_entry["scene_id"]
        seg_cw, seg_ch = scene_dims.get(sid, (fixed_cw, fixed_ch))
        for idx in chunk:
            planned_wh[idx] = (seg_cw, seg_ch)

        if mode == "hold_last":
            if last_xy is None:
                fb_x, fb_y = _target_crop_for_face(
                    None,
                    source_width,
                    source_height,
                    seg_cw,
                    seg_ch,
                    webcam_boxes=webcam_boxes if clamping_active else None,
                    max_crop_box=(max_crop_box if max_crop_box is not None else first_entry["active_bounds"])
                    if clamping_active
                    else None,
                    subtitle_safe_bottom_ratio=subtitle_safe_bottom_ratio,
                )
                last_xy = (fb_x, fb_y)
            for idx in chunk:
                planned_xy[idx] = last_xy
                last_t = plan_entries[idx]["t"]
            continue

        if mode == "center_init":
            for idx in chunk:
                ent = plan_entries[idx]
                ab = ent["active_bounds"]
                cx_f, cy_f = _target_crop_for_face(
                    None,
                    source_width,
                    source_height,
                    seg_cw,
                    seg_ch,
                    webcam_boxes=webcam_boxes if clamping_active else None,
                    max_crop_box=(max_crop_box if max_crop_box is not None else ab) if clamping_active else None,
                    subtitle_safe_bottom_ratio=subtitle_safe_bottom_ratio,
                )
                planned_xy[idx] = (cx_f, cy_f)
                last_xy = (cx_f, cy_f)
                last_t = ent["t"]
            continue

        ts_chunk = np.array([plan_entries[i]["t"] for i in chunk], dtype=np.float64)
        raw_xs = np.empty(len(chunk), dtype=np.float64)
        raw_ys = np.empty(len(chunk), dtype=np.float64)
        for pos, idx in enumerate(chunk):
            ent = plan_entries[idx]
            ab = ent["active_bounds"]
            if mode == "face":
                rx, ry = _target_crop_for_face(
                    ent["chosen_face"],
                    source_width,
                    source_height,
                    seg_cw,
                    seg_ch,
                    webcam_boxes=webcam_boxes if clamping_active else None,
                    max_crop_box=max_crop_box if clamping_active else None,
                    subtitle_safe_bottom_ratio=subtitle_safe_bottom_ratio,
                )
            elif mode == "motion":
                mc = ent["motion_center"]
                mx, my = float(mc[0]), float(mc[1])
                rx = (mx * source_width) - (0.5 * seg_cw)
                ry = (my * source_height) - (0.5 * seg_ch)
                if ab is not None:
                    bx, by, bw, bh = ab
                    rx = max(float(bx), min(float(bx + max(0, bw - seg_cw)), rx))
                    ry = max(float(by), min(float(by + max(0, bh - seg_ch)), ry))
                else:
                    rx = max(0.0, min(float(max(0, source_width - seg_cw)), rx))
                    ry = max(0.0, min(float(max(0, source_height - seg_ch)), ry))
            else:  # center_wide
                rx, ry = _target_crop_for_face(
                    None,
                    source_width,
                    source_height,
                    seg_cw,
                    seg_ch,
                    webcam_boxes=webcam_boxes if clamping_active else None,
                    max_crop_box=(max_crop_box if max_crop_box is not None else ab) if clamping_active else None,
                    subtitle_safe_bottom_ratio=subtitle_safe_bottom_ratio,
                )
            raw_xs[pos] = rx
            raw_ys[pos] = ry

        if first_entry["is_soft_transition"] and last_xy is not None:
            if mode == "center_wide":
                xs_out = _plan_causal_transition_axis(
                    ts_chunk, raw_xs, last_xy[0], last_t, 0.5 * eff_max_pan_x, drift_tau_s
                )
                ys_out = _plan_causal_transition_axis(
                    ts_chunk, raw_ys, last_xy[1], last_t, 0.5 * eff_max_pan_y, drift_tau_s
                )
            else:
                xs_out = _plan_causal_transition_axis(
                    ts_chunk, raw_xs, last_xy[0], last_t, eff_max_pan_x, 0.85
                )
                ys_out = _plan_causal_transition_axis(
                    ts_chunk, raw_ys, last_xy[1], last_t, eff_max_pan_y, 0.85
                )
        else:
            xs_out = _plan_camera_axis_offline(
                ts_chunk, raw_xs, deadzone_x, smooth_sigma_s, eff_max_pan_x, ease_sigma_s
            )
            ys_out = _plan_camera_axis_offline(
                ts_chunk, raw_ys, deadzone_y, smooth_sigma_s, eff_max_pan_y, ease_sigma_s
            )

        for pos, idx in enumerate(chunk):
            planned_xy[idx] = (float(xs_out[pos]), float(ys_out[pos]))
            last_xy = planned_xy[idx]
            last_t = plan_entries[idx]["t"]

    keyframes: List[CropKeyframe] = []
    for idx, ent in enumerate(plan_entries):
        px, py = planned_xy[idx] or (0.0, 0.0)
        seg_cw, seg_ch = planned_wh[idx]
        ab = ent["active_bounds"]
        if even_step:
            if ab is not None:
                bx, by, bw, bh = ab
                px = max(float(bx), min(float(bx + max(0, bw - seg_cw)), float(px)))
                py = max(float(by), min(float(by + max(0, bh - seg_ch)), float(py)))
                cx, cy, cw, ch = clamp_even_crop(
                    (int(round(px)), int(round(py)), seg_cw, seg_ch),
                    source_width,
                    source_height,
                )
                cx = max(bx, min(bx + max(0, bw - cw), cx))
                cy = max(by, min(by + max(0, bh - ch), cy))
                cx -= cx % 2
                cy -= cy % 2
            else:
                cx, cy, cw, ch = clamp_even_crop(
                    (int(round(px)), int(round(py)), seg_cw, seg_ch),
                    source_width,
                    source_height,
                )
        else:
            _, _, cw, ch = clamp_even_crop((0, 0, seg_cw, seg_ch), source_width, source_height)
            if ab is not None:
                bx, by, bw, bh = ab
                px = max(float(bx), min(float(bx + max(0, bw - cw)), float(px)))
                py = max(float(by), min(float(by + max(0, bh - ch)), float(py)))
                cx, cy = _clamp_xy(
                    px,
                    py,
                    min(max(0, source_width - cw), bx + max(0, bw - cw)),
                    min(max(0, source_height - ch), by + max(0, bh - ch)),
                    even_step=False,
                )
                cx = max(bx, cx)
                cy = max(by, cy)
            else:
                cx, cy = _clamp_xy(
                    px,
                    py,
                    max(0, source_width - cw),
                    max(0, source_height - ch),
                    even_step=False,
                )
        keyframes.append(
            CropKeyframe(
                timestamp=round(ent["t"], 3),
                x=cx,
                y=cy,
                width=cw,
                height=ch,
                is_cut=bool(ent["is_cut"]),
            )
        )

    return keyframes


def _clamp_xy(
    x_val: float,
    y_val: float,
    max_x: Optional[int],
    max_y: Optional[int],
    even_step: bool = False,
) -> Tuple[int, int]:
    """Clamp (x, y) to integer bounds, optionally aligning to even coordinates."""
    kx = max(0, int(round(x_val)))
    ky = max(0, int(round(y_val)))
    if max_x is not None:
        kx = min(max(0, max_x), kx)
    if max_y is not None:
        ky = min(max(0, max_y), ky)
    if even_step:
        kx -= kx % 2
        ky -= ky % 2
    return (kx, ky)


def _clamp_even_xy(
    x_val: float,
    y_val: float,
    max_x: Optional[int],
    max_y: Optional[int],
) -> Tuple[int, int]:
    return _clamp_xy(x_val, y_val, max_x, max_y, even_step=True)


def write_sendcmd_script(
    keyframes: Sequence[CropKeyframe],
    output_cmd_path: Path,
    filter_target: str = "crop@track",
    time_offset: float = 0.0,
    source_width: Optional[int] = None,
    source_height: Optional[int] = None,
    interpolate_fps: float = 30.0,
    even_step: bool = False,
) -> Optional[Path]:
    """Write an FFmpeg sendcmd script updating crop@track x/y (and safe per-scene w/h) with smoothstep pan."""
    if not keyframes:
        return None

    def _even_dim(val: int, src_limit: Optional[int]) -> int:
        d = max(2, int(val))
        if src_limit is not None and src_limit > 0:
            d = min(int(src_limit), d)
        d -= d % 2
        return max(2, d)

    init_w = _even_dim(keyframes[0].width, source_width)
    init_h = _even_dim(keyframes[0].height, source_height)
    prev_wh: Tuple[int, int] = (init_w, init_h)

    lines: List[str] = []
    last_xy: Optional[Tuple[int, int]] = None
    last_t = -1.0
    step = (1.0 / float(interpolate_fps)) if interpolate_fps > 0.0 else 0.0
    interp_trigger = 4 if even_step else 2
    min_step = 2 if even_step else 1

    for idx, kf in enumerate(keyframes):
        raw_t = round(float(kf.timestamp) + float(time_offset), 3)
        t = max(0.0, raw_t)
        if t <= last_t and idx > 0 and raw_t > 0.0:
            continue

        cur_w = _even_dim(kf.width, source_width)
        cur_h = _even_dim(kf.height, source_height)
        max_x = (int(source_width) - cur_w) if source_width is not None and source_width > 0 else None
        max_y = (int(source_height) - cur_h) if source_height is not None and source_height > 0 else None
        cur_xy = _clamp_xy(float(kf.x), float(kf.y), max_x, max_y, even_step=even_step)

        dim_changed = (idx > 0) and ((cur_w, cur_h) != prev_wh)
        if dim_changed:
            parts: List[str] = []
            if cur_w > prev_wh[0]:
                parts.append(f"[enter] {filter_target} x {cur_xy[0]}")
                parts.append(f"[enter] {filter_target} w {cur_w}")
            elif cur_w < prev_wh[0]:
                parts.append(f"[enter] {filter_target} w {cur_w}")
                parts.append(f"[enter] {filter_target} x {cur_xy[0]}")
            else:
                parts.append(f"[enter] {filter_target} x {cur_xy[0]}")

            if cur_h > prev_wh[1]:
                parts.append(f"[enter] {filter_target} y {cur_xy[1]}")
                parts.append(f"[enter] {filter_target} h {cur_h}")
            elif cur_h < prev_wh[1]:
                parts.append(f"[enter] {filter_target} h {cur_h}")
                parts.append(f"[enter] {filter_target} y {cur_xy[1]}")
            else:
                parts.append(f"[enter] {filter_target} y {cur_xy[1]}")
            line_str = f"{t:.3f} {', '.join(parts)};"
        else:
            line_str = f"{t:.3f} [enter] {filter_target} x {cur_xy[0]}, [enter] {filter_target} y {cur_xy[1]};"

        if raw_t <= 0.0 and lines and last_t == 0.0:
            lines[-1] = line_str
            last_xy = cur_xy
            prev_wh = (cur_w, cur_h)
            last_t = 0.0
            continue

        if idx == 0 or last_xy is None:
            lines.append(line_str)
            last_xy = cur_xy
            prev_wh = (cur_w, cur_h)
            last_t = t
            continue

        dt = t - last_t
        delta_px = max(abs(cur_xy[0] - last_xy[0]), abs(cur_xy[1] - last_xy[1]))
        if (
            not kf.is_cut
            and not dim_changed
            and step > 0.0
            and step < dt <= 2.0
            and delta_px >= interp_trigger
        ):
            prev_xy = last_xy
            prev_t = last_t
            sub_t = prev_t + step
            while sub_t < (t - 0.5 * step):
                u = (sub_t - prev_t) / dt
                s = u * u * (3.0 - 2.0 * u)
                ix, iy = _clamp_xy(
                    prev_xy[0] + s * (cur_xy[0] - prev_xy[0]),
                    prev_xy[1] + s * (cur_xy[1] - prev_xy[1]),
                    max_x,
                    max_y,
                    even_step=even_step,
                )
                if (ix, iy) != last_xy and (ix, iy) != cur_xy:
                    lines.append(f"{sub_t:.3f} [enter] {filter_target} x {ix}, [enter] {filter_target} y {iy};")
                    last_xy = (ix, iy)
                sub_t += step

        if kf.is_cut or dim_changed or abs(cur_xy[0] - last_xy[0]) >= min_step or abs(cur_xy[1] - last_xy[1]) >= min_step:
            lines.append(line_str)
            last_xy = cur_xy
            prev_wh = (cur_w, cur_h)
        last_t = t

    if not lines:
        return None

    output_cmd_path.parent.mkdir(parents=True, exist_ok=True)
    output_cmd_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return output_cmd_path


def _decode_highres_rgb(
    frame: Any,
    source_width: int,
    source_height: int,
) -> Optional[np.ndarray]:
    """Decode a PyAV VideoFrame to an aspect-correct high-res RGB array (up to 1280px wide)."""
    try:
        fw = int(getattr(frame, "width", 0) or source_width or 0)
        fh = int(getattr(frame, "height", 0) or source_height or 0)
        if fw > 1280 and fh > 0:
            tw = 1280
            th = max(2, int(round(1280.0 * fh / float(fw))) & ~1)
        else:
            tw = fw - (fw % 2) if fw >= 2 else fw
            th = fh - (fh % 2) if fh >= 2 else fh
        if tw <= _DETECTOR_WIDTH or th <= _DETECTOR_HEIGHT:
            return None
        return frame.reformat(width=tw, height=th, format="rgb24").to_ndarray()
    except Exception:
        return None


def _try_populate_highres_embeddings(
    frame: Any,
    frame_idx: int,
    scored_faces: Sequence[FaceBox],
    source_width: int,
    source_height: int,
    prev_cache: List[Tuple[float, float, Tuple[float, ...]]],
    embedder: Optional[FaceEmbedder],
    hi_rgb: Optional[np.ndarray] = None,
) -> Tuple[List[Tuple[float, float, Tuple[float, ...]]], Optional[FaceEmbedder]]:
    """Populate face embeddings from an aspect-correct higher-res frame when multiple faces exist."""
    if frame_idx % 2 != 0 and prev_cache:
        cached_cur: List[Tuple[float, float, Tuple[float, ...]]] = []
        for sf in scored_faces:
            best_emb: Optional[Tuple[float, ...]] = None
            best_d = 0.06
            for px, py, pemb in prev_cache:
                d = float(np.hypot(sf.cx - px, sf.cy - py))
                if d < best_d:
                    best_d = d
                    best_emb = pemb
            if best_emb is None:
                for face in scored_faces:
                    face.embedding = None
                break
            sf.embedding = best_emb
            cached_cur.append((sf.cx, sf.cy, best_emb))
        else:
            return cached_cur, embedder

    try:
        eff_hi_rgb = hi_rgb if hi_rgb is not None else _decode_highres_rgb(frame, source_width, source_height)
        if eff_hi_rgb is None:
            return prev_cache, embedder

        hi_emb = embedder or FaceEmbedder.get_default()
        fresh_cache: List[Tuple[float, float, Tuple[float, ...]]] = []
        for sf in scored_faces:
            sf.embedding = hi_emb.embed_face(eff_hi_rgb, sf)
            fresh_cache.append((sf.cx, sf.cy, sf.embedding))
        return fresh_cache, hi_emb
    except Exception as exc:
        logger.debug("High-res Re-ID crop fallback skipped: %s", exc)
        return prev_cache, embedder


def analyze_video_segment_vision(
    video_path: Union[str, Path],
    start_time: float,
    end_time: float,
    source_width: int,
    source_height: int,
    crop_width: int,
    crop_height: int,
    sample_fps: float = 6.0,
    detector: Optional[Union[YuNetFaceDetector, UltraFaceDetector]] = None,
    tracking_mode: str = "follow_speaker",
    reference_embeddings: Optional[Sequence[Sequence[float]]] = None,
    vad_intervals: Optional[Sequence[Tuple[float, float]]] = None,
    embedder: Optional[FaceEmbedder] = None,
    no_face_behavior: str = "hold_last",
    irl_focus_mode: str = "auto",
    cancel_event: Optional[threading.Event] = None,
    camera_stability: str = "smooth",
    subtitle_safe_bottom_ratio: Optional[float] = None,
    adaptive_zoom: bool = False,
    audio_energy_curve: Optional[Sequence[Tuple[float, float]]] = None,
    words: Optional[Sequence[Any]] = None,
    turn_pause_s: float = 0.25,
    even_step: bool = True,
) -> VisionAnalysis:
    """Single-pass PyAV analysis extracting scene cuts, webcam boxes, Re-ID scores, and crops.

    ``vad_intervals`` are expected in source-video absolute seconds (matching ``start_time``/``end_time``)
    and are shifted to segment-relative [0, end_time - start_time] timestamps internally.
    """
    det = detector or get_default_face_detector()
    has_ref_embeddings = bool(reference_embeddings)
    is_static_mode = str(tracking_mode).lower() == "static"
    hi_emb: Optional[FaceEmbedder] = embedder
    frames_gray: List[Tuple[float, np.ndarray]] = []
    webcam_grays: List[np.ndarray] = []
    sampled_frames_rgb: List[Tuple[float, np.ndarray]] = []
    sampled_active_boxes: List[Tuple[float, Tuple[float, float, float, float]]] = []
    gray_step = 1
    rgb_step = 3
    sampled_faces: List[Tuple[float, List[FaceBox]]] = []
    sampled_motion_centers: List[Tuple[float, Optional[Tuple[float, float]]]] = []
    asd_patch_cache: Dict[Tuple[int, float, float], Tuple[np.ndarray, Optional[np.ndarray], Optional[float]]] = {}
    prev_gray: Optional[np.ndarray] = None
    prev_rgb: Optional[np.ndarray] = None
    prev_hi_embeddings: List[Tuple[float, float, Tuple[float, ...]]] = []
    prev_lo_embeddings: List[Tuple[float, float, Tuple[float, ...]]] = []
    faces_total = 0

    eff_fps = min(float(sample_fps), 2.0) if is_static_mode else float(sample_fps)

    for frame_idx, (frame_t, frame) in enumerate(iter_sampled_video_frames(
        video_path,
        start_time=start_time,
        end_time=end_time,
        sample_fps=eff_fps,
    )):
        if cancel_event is not None and cancel_event.is_set():
            break
        rel_t = max(0.0, round(frame_t - float(start_time), 3))
        det_input_size = getattr(det, "input_size", None)
        if isinstance(det_input_size, tuple) and len(det_input_size) == 2:
            fw = int(getattr(frame, "width", 0) or source_width or det_input_size[0])
            fh = int(getattr(frame, "height", 0) or source_height or det_input_size[1])
            det_w, det_h = compute_aspect_fit_size(fw, fh, int(det_input_size[0]), int(det_input_size[1]))
        else:
            det_w, det_h = _DETECTOR_WIDTH, _DETECTOR_HEIGHT
        try:
            gray = frame.reformat(width=160, height=90, format="gray").to_ndarray()
            rgb = frame.reformat(width=det_w, height=det_h, format="rgb24").to_ndarray()
        except Exception as exc:
            logger.debug("Skipping unreadable frame during vision analysis: %s", exc)
            continue
        frames_gray.append((rel_t, gray))
        sampled_motion_centers.append((rel_t, compute_motion_saliency_center(prev_gray, gray)))
        prev_gray = gray

        sampled_active_boxes.append((rel_t, detect_outer_active_content(rgb)))
        if frame_idx % rgb_step == 0:
            sampled_frames_rgb.append((rel_t, _downsample_rgb_grid(rgb, out_w=320, out_h=180)))
            if len(sampled_frames_rgb) >= 60:
                sampled_frames_rgb = sampled_frames_rgb[::2]
                rgb_step *= 2

        if frame_idx % gray_step == 0:
            webcam_grays.append(_downsample_gray(rgb, out_w=320, out_h=180).astype(np.uint8))
            if len(webcam_grays) >= 60:
                webcam_grays = webcam_grays[::2]
                gray_step *= 2

        raw_faces = det.detect_rgb(rgb) if det.available else []
        hi_rgb: Optional[np.ndarray] = None
        if raw_faces and not is_static_mode and (frame_idx % 2 == 0):
            hi_rgb = _decode_highres_rgb(frame, source_width, source_height)
        asd_src_rgb = hi_rgb if hi_rgb is not None else rgb

        scored_faces: List[FaceBox] = []
        cur_sample_idx = len(sampled_faces)
        for f in raw_faces:
            motion = compute_mouth_motion(prev_rgb, rgb, f) if hi_rgb is None else 0.0
            sf = FaceBox(
                x1=f.x1,
                y1=f.y1,
                x2=f.x2,
                y2=f.y2,
                score=f.score,
                mouth_motion=motion,
                landmarks=f.landmarks,
            )
            scored_faces.append(sf)
            if not is_static_mode:
                patches = _extract_face_asd_patches(asd_src_rgb, sf)
                if patches is not None:
                    asd_patch_cache[(cur_sample_idx, round(sf.cx, 5), round(sf.cy, 5))] = patches

        skip_static_single = is_static_mode and (not has_ref_embeddings) and len(scored_faces) <= 1
        if scored_faces and not skip_static_single:
            prev_hi_embeddings, hi_emb = _try_populate_highres_embeddings(
                frame=frame,
                frame_idx=frame_idx,
                scored_faces=scored_faces,
                source_width=source_width,
                source_height=source_height,
                prev_cache=prev_hi_embeddings,
                embedder=hi_emb,
                hi_rgb=hi_rgb,
            )
            if any(sf.embedding is None for sf in scored_faces):
                compute_fresh_lo = (frame_idx % 2 == 0) or not prev_lo_embeddings
                cur_lo_cache: List[Tuple[float, float, Tuple[float, ...]]] = []
                for sf in scored_faces:
                    if sf.embedding is not None:
                        cur_lo_cache.append((sf.cx, sf.cy, sf.embedding))
                        continue
                    if not compute_fresh_lo:
                        reused = None
                        best_d = 0.06
                        for px, py, pemb in prev_lo_embeddings:
                            d = float(np.hypot(sf.cx - px, sf.cy - py))
                            if d < best_d:
                                best_d = d
                                reused = pemb
                        if reused is not None:
                            sf.embedding = reused
                            cur_lo_cache.append((sf.cx, sf.cy, reused))
                            continue
                    hi_emb = hi_emb or FaceEmbedder.get_default()
                    sf.embedding = hi_emb.embed_face(rgb, sf)
                    cur_lo_cache.append((sf.cx, sf.cy, sf.embedding))
                if cur_lo_cache:
                    prev_lo_embeddings = cur_lo_cache
        faces_total += len(scored_faces)
        sampled_faces.append((rel_t, scored_faces))
        prev_rgb = rgb

    raw_cuts = detect_scene_cuts_from_luma(frames_gray)
    if raw_cuts and not (cancel_event is not None and cancel_event.is_set()):
        abs_candidates = [float(start_time) + float(c) for c in raw_cuts]
        refined_abs = refine_scene_cuts_frame_exact(
            video_path,
            abs_candidates,
            start_time=float(start_time),
            end_time=float(end_time),
        )
        scene_cuts = [max(0.0, round(float(c) - float(start_time), 3)) for c in refined_abs]
    else:
        scene_cuts = raw_cuts
    if len(webcam_grays) > 30:
        step = max(1, len(webcam_grays) // 30)
        webcam_grays = webcam_grays[::step][:30]
    webcam_boxes, eff_refs = annotate_faces_with_webcam_and_identity(
        frames_rgb=webcam_grays,
        faces_per_frame=[faces for _, faces in sampled_faces],
        reference_embeddings=reference_embeddings,
        embedder=embedder,
    )
    webcam_grays.clear()
    sampled_faces = track_and_interpolate_faces(
        sampled_faces,
        scene_cuts=scene_cuts,
        max_occlusion_s=0.80,
    )

    # Compute exact per-track_id high-res mouth_motion from cached canonical patches
    if asd_patch_cache and sampled_faces:
        sorted_sc = sorted(float(c) for c in scene_cuts)
        prev_patch_by_tid: Dict[int, Tuple[float, Tuple[np.ndarray, Optional[np.ndarray], Optional[float]]]] = {}
        cut_i = 0
        prev_frame_t = -1.0
        for f_idx, (ts_v, f_list) in enumerate(sampled_faces):
            t_v = max(0.0, float(ts_v))
            while cut_i < len(sorted_sc) and sorted_sc[cut_i] <= t_v + 1e-4:
                if sorted_sc[cut_i] > prev_frame_t + 1e-4:
                    prev_patch_by_tid.clear()
                cut_i += 1
            for sf in f_list:
                pkey = (f_idx, round(sf.cx, 5), round(sf.cy, 5))
                cur_p = asd_patch_cache.get(pkey)
                if cur_p is None:
                    continue
                if sf.track_id is not None:
                    prev_rec = prev_patch_by_tid.get(int(sf.track_id))
                    if prev_rec is not None and 0.0 < (t_v - prev_rec[0]) <= 0.50:
                        sf.mouth_motion = _compute_patch_mouth_activity(prev_rec[1], cur_p)
                    prev_patch_by_tid[int(sf.track_id)] = (t_v, cur_p)
            prev_frame_t = t_v
    asd_patch_cache.clear()

    shifted_vad: Optional[List[Tuple[float, float]]] = None
    if vad_intervals is not None:
        t0 = float(start_time)
        seg_dur = max(0.0, float(end_time) - t0)
        shifted_vad = []
        for vs, ve in vad_intervals:
            rs = max(0.0, float(vs) - t0)
            re = min(seg_dur, float(ve) - t0)
            if re > rs:
                shifted_vad.append((rs, re))

    eff_audio_curve: List[Tuple[float, float]] = []
    if audio_energy_curve is not None:
        t0 = float(start_time)
        seg_dur = max(0.0, float(end_time) - t0)
        for at, av_val in audio_energy_curve:
            rt = float(at) - t0
            if -0.1 <= rt <= seg_dur + 0.1:
                eff_audio_curve.append((max(0.0, round(rt, 3)), max(0.0, min(1.0, float(av_val)))))
    elif not is_static_mode and not (cancel_event is not None and cancel_event.is_set()):
        eff_audio_curve = extract_vocal_energy_envelope(
            video_path=video_path,
            start_time=float(start_time),
            end_time=float(end_time),
            hop_s=0.05,
            vad_intervals=shifted_vad,
        )

    if eff_audio_curve and sampled_faces:
        av_map = compute_av_speaker_scores(
            sampled_faces=sampled_faces,
            audio_energy_curve=eff_audio_curve,
            scene_cuts=scene_cuts,
            vad_intervals=shifted_vad,
        )
        for f_idx, (_, f_list) in enumerate(sampled_faces):
            for pos, sf in enumerate(f_list):
                sf.av_speaker_score = av_map.get((f_idx, pos))

    keyframes = build_crop_track(
        sampled_faces=sampled_faces,
        scene_cuts=scene_cuts,
        source_width=source_width,
        source_height=source_height,
        crop_width=crop_width,
        crop_height=crop_height,
        tracking_mode=tracking_mode,
        vad_intervals=shifted_vad,
        reference_embeddings=eff_refs,
        webcam_boxes=webcam_boxes,
        no_face_behavior=no_face_behavior,
        irl_focus_mode=irl_focus_mode,
        sampled_motion_centers=sampled_motion_centers,
        camera_stability=camera_stability,
        subtitle_safe_bottom_ratio=subtitle_safe_bottom_ratio,
        adaptive_zoom=adaptive_zoom,
        audio_energy_curve=eff_audio_curve or None,
        words=words,
        turn_pause_s=turn_pause_s,
        even_step=even_step,
    )
    return VisionAnalysis(
        scene_cuts=scene_cuts,
        keyframes=keyframes,
        faces_detected_count=faces_total,
        sampled_faces=sampled_faces,
        webcam_boxes=webcam_boxes,
        primary_embedding=(eff_refs[0] if eff_refs else None),
        sampled_motion_centers=sampled_motion_centers,
        audio_energy_curve=eff_audio_curve,
        sampled_frames_rgb=sampled_frames_rgb,
        sampled_active_boxes=sampled_active_boxes,
    )
