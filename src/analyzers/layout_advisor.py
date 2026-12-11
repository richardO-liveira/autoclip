"""Automatic layout advisor for suggesting Split Screen vs. 9:16 Face Tracking from a frame."""

import io
import logging
from typing import Any, Dict, List, Optional, Sequence

import av

logger = logging.getLogger(__name__)

from src.analyzers.face_embedder import FaceEmbedder, extract_face_thumbnail_b64
from src.analyzers.face_tracker import (
    _DETECTOR_HEIGHT,
    _DETECTOR_WIDTH,
    FaceBox,
    UltraFaceDetector,
    YuNetFaceDetector,
    compute_aspect_fit_size,
    get_default_face_detector,
)
from src.analyzers.webcam_detector import _relocate_gameplay_away_from_cam
from src.core.models import CropBox, LayoutMode, clamp_even_crop

REF_WIDTH = 1920
REF_HEIGHT = 1080


def suggest_layout_from_faces(
    faces: Sequence[FaceBox],
    source_width: int = REF_WIDTH,
    source_height: int = REF_HEIGHT,
    prefer_irl: bool = False,
) -> Dict[str, Any]:
    """Classify a 16:9 frame into Split Screen (webcam + gameplay) or Vertical 9:16 / IRL."""
    src_w = max(2, int(source_width))
    src_h = max(2, int(source_height))
    crop_9_16_w = max(2, int(round(src_h * 9.0 / 16.0)))
    non_webcam_mode = LayoutMode.IRL_ADAPTIVE.value if prefer_irl else LayoutMode.FACE_TRACKING_9_16.value

    if not faces:
        cx, cy, cw, ch = clamp_even_crop(
            ((src_w - crop_9_16_w) // 2, 0, crop_9_16_w, src_h),
            src_w,
            src_h,
        )
        return {
            "layout_mode": non_webcam_mode,
            "suggested_irl_mode": LayoutMode.IRL_ADAPTIVE.value,
            "auto_face_tracking": True,
            "camera_crop": {"x": cx, "y": cy, "width": cw, "height": ch},
            "gameplay_crop": None,
            "faces_detected": 0,
            "confidence": 0.5,
            "reason": (
                "Nenhum rosto detectado no quadro; modo Studio IRL Adaptativo sugerido."
                if prefer_irl
                else "Nenhum rosto detectado no quadro; modo Vertical 9:16 com rastreamento ativo sugerido."
            ),
        }

    primary = max(faces, key=lambda f: f.area * f.score)
    is_small_webcam = primary.width <= 0.18 or primary.area <= 0.032
    is_corner_or_edge = (
        primary.cx < 0.35
        or primary.cx > 0.65
        or primary.cy < 0.38
        or primary.cy > 0.62
    )

    if len(faces) == 1 and is_small_webcam and is_corner_or_edge:
        min_cam_h = max(64, int(round(src_h * 240.0 / REF_HEIGHT)))
        max_cam_h = max(min_cam_h, src_h // 2)
        cam_h = max(min_cam_h, min(max_cam_h, int(round(primary.height * src_h * 2.6))))
        cam_w = int(round(cam_h * 1.5))
        cam_x = int(round(primary.cx * src_w - (cam_w / 2.0)))
        cam_y = int(round(primary.cy * src_h - (cam_h * 0.45)))
        cx, cy, cw, ch = clamp_even_crop((cam_x, cam_y, cam_w, cam_h), src_w, src_h)

        # Position gameplay box avoiding overlap with detected camera_crop
        gp_crop = _relocate_gameplay_away_from_cam(
            CropBox(x=cx, y=cy, width=cw, height=ch),
            None,
            src_w,
            src_h,
        )

        return {
            "layout_mode": LayoutMode.SPLIT_SCREEN_PRESET.value,
            "auto_face_tracking": False,
            "camera_crop": {"x": cx, "y": cy, "width": cw, "height": ch},
            "gameplay_crop": {"x": gp_crop.x, "y": gp_crop.y, "width": gp_crop.width, "height": gp_crop.height},
            "faces_detected": len(faces),
            "confidence": round(float(primary.score), 3),
            "reason": "Webcam de canto/lateral detectada — modo Split Screen (Câmera + Gameplay) sugerido.",
        }

    # Talking head / podcast / fullscreen subject -> 9:16 vertical crop (or IRL adaptive)
    crop_w, crop_h = crop_9_16_w, src_h
    cam_x = int(round(primary.cx * src_w - (crop_w / 2.0)))
    cx, cy, cw, ch = clamp_even_crop((cam_x, 0, crop_w, crop_h), src_w, src_h)
    return {
        "layout_mode": non_webcam_mode,
        "suggested_irl_mode": LayoutMode.IRL_ADAPTIVE.value,
        "auto_face_tracking": True,
        "camera_crop": {"x": cx, "y": cy, "width": cw, "height": ch},
        "gameplay_crop": None,
        "faces_detected": len(faces),
        "confidence": round(float(primary.score), 3),
        "reason": (
            f"{len(faces)} rosto(s) em destaque — modo Studio IRL Adaptativo sugerido."
            if prefer_irl
            else f"{len(faces)} rosto(s) em destaque — modo Vertical 9:16 com rastreamento ativo sugerido."
        ),
    }


def _is_av_decode_error() -> tuple:
    errs: List[type] = [OSError, ValueError, RuntimeError, IndexError]
    ffmpeg_err = getattr(av, "FFmpegError", None)
    if isinstance(ffmpeg_err, type):
        errs.append(ffmpeg_err)
    av_err_mod = getattr(av, "error", None)
    if av_err_mod is not None:
        for name in ("FFmpegError", "InvalidDataError"):
            cls = getattr(av_err_mod, name, None)
            if isinstance(cls, type) and cls not in errs:
                errs.append(cls)
    return tuple(errs)


_DECODE_ERRORS = _is_av_decode_error()


def suggest_layout_from_jpeg(
    jpeg_bytes: bytes,
    detector: Optional[Any] = None,
    prefer_irl: bool = False,
) -> Dict[str, Any]:
    """Decode JPEG bytes via PyAV, detect faces, and return recommended preset layout."""
    det = detector or get_default_face_detector()
    faces: Sequence[FaceBox] = []
    source_w, source_h = REF_WIDTH, REF_HEIGHT

    if jpeg_bytes:
        try:
            with av.open(io.BytesIO(jpeg_bytes)) as container:
                streams = getattr(container, "streams", None)
                if streams is None or getattr(streams, "video", None):
                    for frame in container.decode(video=0):
                        source_w = int(frame.width or REF_WIDTH)
                        source_h = int(frame.height or REF_HEIGHT)
                        det_input_size = getattr(det, "input_size", None)
                        if isinstance(det_input_size, tuple) and len(det_input_size) == 2:
                            det_w, det_h = compute_aspect_fit_size(
                                source_w, source_h, int(det_input_size[0]), int(det_input_size[1])
                            )
                        else:
                            det_w, det_h = _DETECTOR_WIDTH, _DETECTOR_HEIGHT
                        rgb = frame.reformat(
                            width=det_w,
                            height=det_h,
                            format="rgb24",
                        ).to_ndarray()
                        if det.available:
                            faces = det.detect_rgb(rgb)
                        break
        except _DECODE_ERRORS as exc:
            logger.warning("Falha ao decodificar JPEG em suggest_layout_from_jpeg: %s", exc)
            faces = []
            source_w, source_h = REF_WIDTH, REF_HEIGHT

    return suggest_layout_from_faces(faces, source_width=REF_WIDTH, source_height=REF_HEIGHT, prefer_irl=prefer_irl)


def detect_faces_from_jpeg(
    jpeg_bytes: bytes,
    detector: Optional[Any] = None,
    embedder: Optional[FaceEmbedder] = None,
    prefer_irl: bool = False,
) -> Dict[str, Any]:
    """Decode JPEG bytes via PyAV and return detected faces, embeddings, thumbnails, and suggestion."""
    det = detector or get_default_face_detector()
    emb = embedder or FaceEmbedder.get_default()
    detected: List[FaceBox] = []
    face_items: List[Dict[str, Any]] = []
    source_w, source_h = REF_WIDTH, REF_HEIGHT

    if jpeg_bytes:
        try:
            with av.open(io.BytesIO(jpeg_bytes)) as container:
                streams = getattr(container, "streams", None)
                if streams is None or getattr(streams, "video", None):
                    for frame in container.decode(video=0):
                        source_w = int(frame.width or REF_WIDTH)
                        source_h = int(frame.height or REF_HEIGHT)
                        rgb_full = frame.reformat(format="rgb24").to_ndarray()
                        det_input_size = getattr(det, "input_size", None)
                        if isinstance(det_input_size, tuple) and len(det_input_size) == 2:
                            det_w, det_h = compute_aspect_fit_size(
                                source_w, source_h, int(det_input_size[0]), int(det_input_size[1])
                            )
                        else:
                            det_w, det_h = _DETECTOR_WIDTH, _DETECTOR_HEIGHT
                        rgb_det = frame.reformat(
                            width=det_w,
                            height=det_h,
                            format="rgb24",
                        ).to_ndarray()
                        if det.available:
                            detected = det.detect_rgb(rgb_det)
                            for idx, face in enumerate(detected):
                                vec = emb.embed_face(rgb_full, face)
                                thumb_b64 = extract_face_thumbnail_b64(rgb_full, face, size=96)
                                item: Dict[str, Any] = {
                                    "index": idx,
                                    "x1": round(float(face.x1), 4),
                                    "y1": round(float(face.y1), 4),
                                    "x2": round(float(face.x2), 4),
                                    "y2": round(float(face.y2), 4),
                                    "score": round(float(face.score), 3),
                                    "embedding": list(vec),
                                    "thumbnail_b64": thumb_b64,
                                }
                                if face.landmarks is not None:
                                    item["landmarks"] = [
                                        [round(float(lx), 4), round(float(ly), 4)]
                                        for lx, ly in face.landmarks
                                    ]
                                face_items.append(item)
                        break
        except _DECODE_ERRORS as exc:
            logger.warning("Falha ao decodificar JPEG em detect_faces_from_jpeg: %s", exc)
            detected = []
            face_items = []
            source_w, source_h = REF_WIDTH, REF_HEIGHT

    suggestion = suggest_layout_from_faces(detected, source_width=REF_WIDTH, source_height=REF_HEIGHT, prefer_irl=prefer_irl)
    return {
        "faces": face_items,
        "suggestion": suggestion,
        "width": source_w,
        "height": source_h,
    }
