"""Face identity embedding extraction and streamer Re-ID helpers.

Uses the Apache-2.0 OpenCV Zoo MobileFaceNet/SFace ONNX model when bundled
in ``assets/models/mobilefacenet.onnx``, with a deterministic pure-NumPy
spatial + gradient appearance descriptor fallback for offline/minimal envs.
"""

from __future__ import annotations

import base64
import logging
import struct
import threading
import zlib
from pathlib import Path
from typing import Any, List, Optional, Sequence, Tuple

import numpy as np

from src.core.config import get_paths

logger = logging.getLogger(__name__)


def l2_normalize(vec: np.ndarray) -> np.ndarray:
    """Return unit L2-normalized 1-D float32 array."""
    arr = np.asarray(vec, dtype=np.float32).reshape(-1)
    norm = float(np.linalg.norm(arr))
    if norm <= 1e-8 or not np.isfinite(norm):
        return np.zeros_like(arr, dtype=np.float32)
    return arr / norm


def cosine_similarity(a: Sequence[float], b: Sequence[float]) -> float:
    """Compute cosine similarity between two embedding vectors in [-1, 1]."""
    va = np.asarray(a, dtype=np.float32).reshape(-1)
    vb = np.asarray(b, dtype=np.float32).reshape(-1)
    if va.size == 0 or vb.size == 0 or va.size != vb.size:
        return 0.0
    na = float(np.linalg.norm(va))
    nb = float(np.linalg.norm(vb))
    if na <= 1e-8 or nb <= 1e-8:
        return 0.0
    score = float(np.dot(va, vb) / (na * nb))
    if not np.isfinite(score):
        return 0.0
    return max(-1.0, min(1.0, score))


def best_reference_similarity(
    embedding: Optional[Sequence[float]],
    reference_embeddings: Optional[Sequence[Sequence[float]]],
) -> float:
    """Return maximum cosine similarity between ``embedding`` and any reference."""
    if embedding is None or not reference_embeddings:
        return 0.0
    best = -1.0
    for ref in reference_embeddings:
        sim = cosine_similarity(embedding, ref)
        if sim > best:
            best = sim
    return max(0.0, best) if best > -1.0 else 0.0


def _resize_rgb_bilinear(img_rgb: np.ndarray, out_h: int, out_w: int) -> np.ndarray:
    """Resize an HxWx3 uint8/float RGB image using pure-NumPy bilinear interpolation."""
    arr = np.asarray(img_rgb)
    if arr.ndim == 2:
        arr = np.repeat(arr[:, :, None], 3, axis=2)
    elif arr.ndim == 3:
        if arr.shape[2] == 1:
            arr = np.repeat(arr, 3, axis=2)
        elif arr.shape[2] > 3:
            arr = arr[:, :, :3]
        elif arr.shape[2] < 3:
            return np.zeros((out_h, out_w, 3), dtype=np.uint8)
    else:
        return np.zeros((out_h, out_w, 3), dtype=np.uint8)

    src_h, src_w = arr.shape[:2]
    if src_h == out_h and src_w == out_w:
        return np.asarray(arr, dtype=np.uint8)
    if src_h <= 1 or src_w <= 1:
        val = arr[0, 0] if (src_h > 0 and src_w > 0) else np.zeros(3, dtype=np.uint8)
        return np.broadcast_to(val, (out_h, out_w, 3)).astype(np.uint8).copy()

    y_coords = np.linspace(0.0, src_h - 1.0, out_h, dtype=np.float32)
    x_coords = np.linspace(0.0, src_w - 1.0, out_w, dtype=np.float32)

    y0 = np.floor(y_coords).astype(np.int32)
    x0 = np.floor(x_coords).astype(np.int32)
    y1 = np.minimum(y0 + 1, src_h - 1)
    x1 = np.minimum(x0 + 1, src_w - 1)

    wy = (y_coords - y0)[:, None, None]
    wx = (x_coords - x0)[None, :, None]

    src = arr.astype(np.float32)
    top_left = src[y0[:, None], x0[None, :]]
    top_right = src[y0[:, None], x1[None, :]]
    bot_left = src[y1[:, None], x0[None, :]]
    bot_right = src[y1[:, None], x1[None, :]]

    top = top_left * (1.0 - wx) + top_right * wx
    bot = bot_left * (1.0 - wx) + bot_right * wx
    out = top * (1.0 - wy) + bot * wy
    return np.clip(out, 0.0, 255.0).astype(np.uint8)


ARCFACE_REF_LANDMARKS_112 = np.array(
    [
        [38.2946, 51.6963],  # left eye (viewer) / right eye (subject)
        [73.5318, 51.5014],  # right eye (viewer) / left eye (subject)
        [56.0252, 71.7366],  # nose tip
        [41.5493, 92.3655],  # left mouth corner (viewer)
        [70.7299, 92.2041],  # right mouth corner (viewer)
    ],
    dtype=np.float64,
)


def _normalize_rgb_array(img_rgb: np.ndarray) -> Optional[np.ndarray]:
    """Normalize an image array to HxWx3 uint8 or return None if invalid/empty."""
    if img_rgb is None:
        return None
    arr = np.asarray(img_rgb)
    if arr.ndim == 2:
        arr = np.repeat(arr[:, :, None], 3, axis=2)
    elif arr.ndim == 3:
        if arr.shape[2] == 1:
            arr = np.repeat(arr, 3, axis=2)
        elif arr.shape[2] > 3:
            arr = arr[:, :, :3]
        elif arr.shape[2] < 3:
            return None
    else:
        return None
    if arr.shape[0] <= 0 or arr.shape[1] <= 0:
        return None
    return arr


def estimate_similarity_transform_umeyama(
    src_pts: np.ndarray,
    dst_pts: np.ndarray,
) -> Optional[np.ndarray]:
    """Estimate 2D similarity transform (2x3) mapping src_pts -> dst_pts via Umeyama SVD."""
    src = np.asarray(src_pts, dtype=np.float64)
    dst = np.asarray(dst_pts, dtype=np.float64)
    if src.ndim != 2 or dst.ndim != 2 or src.shape != dst.shape or src.shape[1] != 2 or src.shape[0] < 3:
        return None
    if not (np.all(np.isfinite(src)) and np.all(np.isfinite(dst))):
        return None

    n = float(src.shape[0])
    src_mean = np.mean(src, axis=0)
    dst_mean = np.mean(dst, axis=0)
    src_demean = src - src_mean
    dst_demean = dst - dst_mean

    src_var = float(np.sum(src_demean ** 2) / n)
    if not np.isfinite(src_var) or src_var <= 1e-8:
        return None

    cov = (dst_demean.T @ src_demean) / n
    d = np.ones(2, dtype=np.float64)
    if float(np.linalg.det(cov)) < 0.0:
        d[1] = -1.0

    U, S, Vt = np.linalg.svd(cov)
    rank = int(np.linalg.matrix_rank(cov))
    if rank == 0:
        return None
    if rank == 1:
        if float(np.linalg.det(U) * np.linalg.det(Vt)) > 0.0:
            R = U @ Vt
        else:
            s_tmp = d[1]
            d[1] = -1.0
            R = U @ np.diag(d) @ Vt
            d[1] = s_tmp
    else:
        R = U @ np.diag(d) @ Vt

    scale = float(np.dot(S, d) / src_var)
    if not np.isfinite(scale) or scale <= 1e-4 or scale > 1e4:
        return None

    t = dst_mean - scale * (R @ src_mean)
    mat = np.hstack([scale * R, t[:, None]])
    if not np.all(np.isfinite(mat)):
        return None
    return mat


def warp_affine_bilinear(
    img_rgb: np.ndarray,
    matrix_2x3: np.ndarray,
    out_w: int = 112,
    out_h: int = 112,
) -> np.ndarray:
    """Warp an HxWx3 RGB image using a 2x3 affine matrix and pure-NumPy bilinear sampling."""
    if out_w <= 0 or out_h <= 0:
        return np.zeros((max(0, out_h), max(0, out_w), 3), dtype=np.uint8)
    arr = _normalize_rgb_array(img_rgb)
    if arr is None:
        return np.zeros((out_h, out_w, 3), dtype=np.uint8)

    mat = np.asarray(matrix_2x3, dtype=np.float64)
    if mat.shape != (2, 3) or not np.all(np.isfinite(mat)):
        return np.zeros((out_h, out_w, 3), dtype=np.uint8)

    A = mat[:, :2]
    det = float(np.linalg.det(A))
    if abs(det) <= 1e-10:
        return np.zeros((out_h, out_w, 3), dtype=np.uint8)

    A_inv = np.linalg.inv(A)
    b_inv = -A_inv @ mat[:, 2]

    src_h, src_w = arr.shape[:2]
    gy, gx = np.meshgrid(
        np.arange(out_h, dtype=np.float64),
        np.arange(out_w, dtype=np.float64),
        indexing="ij",
    )
    sx = A_inv[0, 0] * gx + A_inv[0, 1] * gy + b_inv[0]
    sy = A_inv[1, 0] * gx + A_inv[1, 1] * gy + b_inv[1]

    valid = (sx >= 0.0) & (sx <= float(src_w - 1)) & (sy >= 0.0) & (sy <= float(src_h - 1))
    sx_c = np.clip(sx, 0.0, float(src_w - 1))
    sy_c = np.clip(sy, 0.0, float(src_h - 1))

    x0 = np.floor(sx_c).astype(np.int32)
    y0 = np.floor(sy_c).astype(np.int32)
    x1 = np.minimum(x0 + 1, src_w - 1)
    y1 = np.minimum(y0 + 1, src_h - 1)

    wx = (sx_c - x0).astype(np.float32)[..., None]
    wy = (sy_c - y0).astype(np.float32)[..., None]

    src_f = arr.astype(np.float32)
    top_left = src_f[y0, x0]
    top_right = src_f[y0, x1]
    bot_left = src_f[y1, x0]
    bot_right = src_f[y1, x1]

    top = top_left * (1.0 - wx) + top_right * wx
    bot = bot_left * (1.0 - wx) + bot_right * wx
    out = top * (1.0 - wy) + bot * wy
    out[~valid] = 0.0
    return np.clip(out, 0.0, 255.0).astype(np.uint8)


def align_face_5pt(
    frame_rgb: np.ndarray,
    landmarks: Sequence[Sequence[float]],
    out_size: int = 112,
) -> Optional[np.ndarray]:
    """Align a face crop to ArcFace/SFace 112x112 canonical pose from 5 normalized landmarks."""
    arr = _normalize_rgb_array(frame_rgb)
    if arr is None or arr.shape[0] <= 1 or arr.shape[1] <= 1:
        return None
    if landmarks is None or len(landmarks) != 5:
        return None

    h, w = arr.shape[:2]
    pts: List[List[float]] = []
    for pt in landmarks:
        if pt is None or len(pt) < 2:
            return None
        lx, ly = float(pt[0]), float(pt[1])
        if not (np.isfinite(lx) and np.isfinite(ly)):
            return None
        if lx < -0.2 or lx > 1.2 or ly < -0.2 or ly > 1.2:
            return None
        pts.append([lx * float(w), ly * float(h)])

    src_pts = np.asarray(pts, dtype=np.float64)
    eye_dist = float(np.linalg.norm(src_pts[1] - src_pts[0]))
    if eye_dist < 1.0:
        return None
    if float(np.max(np.ptp(src_pts, axis=0))) <= 1.0:
        return None

    dst_pts = ARCFACE_REF_LANDMARKS_112 * (float(out_size) / 112.0)
    mat = estimate_similarity_transform_umeyama(src_pts, dst_pts)
    if mat is None:
        return None
    return warp_affine_bilinear(arr, mat, out_w=out_size, out_h=out_size)


def _crop_face_region(
    frame_rgb: np.ndarray,
    box: Any,
    margin_ratio: float = 0.18,
    out_size: int = 112,
) -> np.ndarray:
    """Crop a face bounding box (normalized [0,1]) with context padding."""
    if frame_rgb is None or getattr(frame_rgb, "ndim", 0) < 2:
        return np.zeros((out_size, out_size, 3), dtype=np.uint8)
    h, w = frame_rgb.shape[:2]
    if isinstance(box, (tuple, list)):
        x1, y1, x2, y2 = float(box[0]), float(box[1]), float(box[2]), float(box[3])
    else:
        x1, y1, x2, y2 = float(box.x1), float(box.y1), float(box.x2), float(box.y2)

    bw = max(0.01, x2 - x1)
    bh = max(0.01, y2 - y1)
    px1 = max(0, int(round((x1 - bw * margin_ratio) * w)))
    py1 = max(0, int(round((y1 - bh * margin_ratio) * h)))
    px2 = min(w, int(round((x2 + bw * margin_ratio) * w)))
    py2 = min(h, int(round((y2 + bh * margin_ratio) * h)))

    if px2 <= px1 + 2 or py2 <= py1 + 2:
        return np.zeros((out_size, out_size, 3), dtype=np.uint8)

    crop = frame_rgb[py1:py2, px1:px2]
    return _resize_rgb_bilinear(crop, out_size, out_size)


def _encode_png_b64(img_rgb: np.ndarray) -> str:
    """Encode an HxWx3 uint8 RGB array into a base64 PNG string without external libs."""
    arr = np.ascontiguousarray(img_rgb, dtype=np.uint8)
    h, w, _ = arr.shape
    raw_rows = b"".join(b"\x00" + arr[y].tobytes() for y in range(h))
    compressed = zlib.compress(raw_rows, level=6)

    def _chunk(tag: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(tag + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)
    png_bytes = (
        b"\x89PNG\r\n\x1a\n"
        + _chunk(b"IHDR", ihdr)
        + _chunk(b"IDAT", compressed)
        + _chunk(b"IEND", b"")
    )
    return "data:image/png;base64," + base64.b64encode(png_bytes).decode("ascii")


def extract_face_thumbnail_b64(
    frame_rgb: np.ndarray,
    box: Any,
    size: int = 96,
) -> str:
    """Return a compact ``data:image/png;base64,...`` thumbnail for a detected face."""
    crop = _crop_face_region(frame_rgb, box, margin_ratio=0.22, out_size=size)
    return _encode_png_b64(crop)


def _compute_numpy_appearance_embedding(crop_112: np.ndarray) -> np.ndarray:
    """Pure-NumPy 128-d spatial RGB + luma/Sobel descriptor fallback."""
    if crop_112.shape[0] != 112 or crop_112.shape[1] != 112:
        crop_112 = _resize_rgb_bilinear(crop_112, 112, 112)
    f = crop_112.astype(np.float32) / 255.0
    luma = 0.299 * f[:, :, 0] + 0.587 * f[:, :, 1] + 0.114 * f[:, :, 2]

    # Photometric normalization reduces global brightness shifts across scenes
    mean_l = float(np.mean(luma))
    std_l = max(0.05, float(np.std(luma)))
    luma_norm = np.clip((luma - mean_l) / std_l, -3.0, 3.0)

    gx = np.abs(np.diff(luma_norm, axis=1, prepend=luma_norm[:, :1]))
    gy = np.abs(np.diff(luma_norm, axis=0, prepend=luma_norm[:1, :]))

    # Opponent color channels (illumination-invariant ratios)
    chroma_rg = f[:, :, 0] - f[:, :, 1]
    chroma_yb = 0.5 * (f[:, :, 0] + f[:, :, 1]) - f[:, :, 2]

    cell = 112 // 4
    feats: List[float] = []
    for r in range(4):
        for c in range(4):
            y0, y1 = r * cell, (r + 1) * cell
            x0, x1 = c * cell, (c + 1) * cell
            l_patch = luma_norm[y0:y1, x0:x1]
            rg_patch = chroma_rg[y0:y1, x0:x1]
            yb_patch = chroma_yb[y0:y1, x0:x1]
            gx_patch = gx[y0:y1, x0:x1]
            gy_patch = gy[y0:y1, x0:x1]

            feats.extend([
                float(np.mean(l_patch)),
                float(np.std(l_patch)),
                float(np.mean(rg_patch)),
                float(np.std(rg_patch)),
                float(np.mean(yb_patch)),
                float(np.std(yb_patch)),
                float(np.mean(gx_patch)),
                float(np.mean(gy_patch)),
            ])
    vec = np.asarray(feats, dtype=np.float32)
    vec = vec - float(np.mean(vec))
    return l2_normalize(vec)


class FaceEmbedder:
    """Thread-safe MobileFaceNet/SFace ONNX embedding extractor with NumPy fallback."""

    _default_lock = threading.Lock()
    _default_instance: Optional["FaceEmbedder"] = None

    def __init__(self, model_path: Optional[Path] = None, use_onnx: bool = True) -> None:
        self._init_lock = threading.Lock()
        self._model_path = self._resolve_model_path(model_path) if use_onnx else None
        self._session: Any = None
        self._input_name: str = "data"
        self._input_size: Tuple[int, int] = (112, 112)
        self._nhwc: bool = False
        self._load_attempted: bool = not use_onnx
        self._onnx_error_count: int = 0

    @classmethod
    def get_default(cls) -> "FaceEmbedder":
        """Return process-wide shared FaceEmbedder instance."""
        with cls._default_lock:
            if cls._default_instance is None:
                cls._default_instance = cls()
            return cls._default_instance

    @staticmethod
    def _resolve_model_path(explicit_path: Optional[Path]) -> Optional[Path]:
        if explicit_path is not None:
            p = Path(explicit_path)
            return p if p.exists() else None
        paths = get_paths()
        for candidate in (
            paths.models_dir / "mobilefacenet.onnx",
            paths.data_dir / "models" / "mobilefacenet.onnx",
        ):
            if candidate.exists():
                return candidate
        return None

    def _ensure_session(self) -> None:
        if self._session is not None or self._load_attempted:
            return
        with self._init_lock:
            if self._session is not None or self._load_attempted:
                return
            try:
                if self._model_path is None or not self._model_path.exists():
                    return
                import onnxruntime as ort

                sess_opts = ort.SessionOptions()
                sess_opts.log_severity_level = 3
                sess_opts.intra_op_num_threads = 2
                sess = ort.InferenceSession(
                    str(self._model_path),
                    sess_options=sess_opts,
                    providers=["CPUExecutionProvider"],
                )
                inp = sess.get_inputs()[0]
                self._input_name = inp.name
                shape = list(inp.shape)
                if len(shape) == 4:
                    # Handle either [N, 3, H, W] or [N, H, W, 3]
                    if shape[3] == 3 and shape[1] != 3:
                        self._nhwc = True
                        h = int(shape[1]) if isinstance(shape[1], int) and shape[1] > 0 else 112
                        w = int(shape[2]) if isinstance(shape[2], int) and shape[2] > 0 else 112
                        self._input_size = (h, w)
                    else:
                        self._nhwc = False
                        h = int(shape[2]) if isinstance(shape[2], int) and shape[2] > 0 else 112
                        w = int(shape[3]) if isinstance(shape[3], int) and shape[3] > 0 else 112
                        self._input_size = (h, w)
                self._session = sess
                logger.info("FaceEmbedder ONNX carregado: %s", self._model_path)
            except Exception as exc:
                logger.warning("FaceEmbedder ONNX indisponível (%s); usando fallback NumPy.", exc)
                self._session = None
            finally:
                self._load_attempted = True

    @property
    def onnx_available(self) -> bool:
        """Return whether the ONNX face embedding session loaded successfully."""
        self._ensure_session()
        return self._session is not None

    def embed_crop(self, crop_rgb: np.ndarray) -> np.ndarray:
        """Compute L2-normalized embedding for an already-cropped face RGB image."""
        self._ensure_session()
        target_h, target_w = self._input_size
        resized = _resize_rgb_bilinear(crop_rgb, target_h, target_w)
        sess = self._session
        if sess is None:
            return _compute_numpy_appearance_embedding(resized)

        # OpenCV Zoo SFace MobileFaceNet expects RGB in [0, 255] float32 NCHW
        arr = resized.astype(np.float32)
        if self._nhwc:
            blob = np.ascontiguousarray(arr[None, :, :, :])
        else:
            blob = np.ascontiguousarray(np.transpose(arr, (2, 0, 1))[None, :, :, :])

        try:
            outputs = sess.run(None, {self._input_name: blob})
            emb = l2_normalize(outputs[0])
            if float(np.linalg.norm(emb)) <= 1e-6:
                return _compute_numpy_appearance_embedding(resized)
            self._onnx_error_count = 0
            return emb
        except Exception as exc:
            err_n = getattr(self, "_onnx_error_count", 0) + 1
            self._onnx_error_count = err_n
            if err_n >= 3:
                with self._init_lock:
                    if self._session is sess:
                        self._session = None
                logger.warning("FaceEmbedder ONNX desabilitado após %d erros consecutivos (%s); usando fallback NumPy.", err_n, exc)
            else:
                logger.warning("FaceEmbedder ONNX falhou (%s); usando fallback NumPy.", exc)
            return _compute_numpy_appearance_embedding(resized)

    def embed_face(self, frame_rgb: np.ndarray, box: Any) -> Tuple[float, ...]:
        """Extract an L2-normalized embedding tuple for a normalized face box (5-pt aligned when available)."""
        self._ensure_session()
        target_size = self._input_size[0]
        crop: Optional[np.ndarray] = None
        landmarks = getattr(box, "landmarks", None)
        if landmarks is not None and len(landmarks) == 5:
            crop = align_face_5pt(frame_rgb, landmarks, out_size=target_size)
        if crop is None:
            crop = _crop_face_region(
                frame_rgb,
                box,
                margin_ratio=0.18,
                out_size=target_size,
            )
        vec = self.embed_crop(crop)
        return tuple(round(float(v), 5) for v in vec.tolist())


def auto_enroll_primary_streamer(
    sampled_faces: Sequence[Sequence[Any]],
    similarity_threshold: float = 0.55,
) -> Optional[List[float]]:
    """Cluster face embeddings across a segment and elect the dominant streamer identity.

    Clusters are scored by temporal presence, static webcam-overlay affiliation,
    and median face area so transient friend/NPC cams lose to the consistent streamer.
    """
    total_frames = max(1, len(sampled_faces))
    clusters: List[dict] = []

    for frame_idx, faces in enumerate(sampled_faces):
        for face in faces:
            emb = getattr(face, "embedding", None)
            if not emb:
                continue
            vec = l2_normalize(np.asarray(emb, dtype=np.float32))
            if float(np.linalg.norm(vec)) <= 1e-6:
                continue

            best_idx = -1
            best_sim = -1.0
            for idx, cl in enumerate(clusters):
                if vec.shape != cl["centroid"].shape:
                    continue
                sim = float(np.dot(vec, cl["centroid"]))
                if sim > best_sim:
                    best_sim = sim
                    best_idx = idx

            is_wc = bool(getattr(face, "is_webcam_box", False))
            area = float(getattr(face, "area", 0.0))

            if best_idx >= 0 and best_sim >= similarity_threshold:
                cl = clusters[best_idx]
                cl["vec_sum"] += vec
                cl["frames"].add(frame_idx)
                cl["webcam_hits"] += 1 if is_wc else 0
                cl["total"] += 1
                cl["areas"].append(area)
                cl["centroid"] = l2_normalize(cl["vec_sum"] / float(cl["total"]))
            else:
                clusters.append({
                    "centroid": vec,
                    "vec_sum": vec.astype(np.float64, copy=True),
                    "frames": {frame_idx},
                    "webcam_hits": 1 if is_wc else 0,
                    "total": 1,
                    "areas": [area],
                })

    if not clusters:
        return None

    best_cluster = None
    best_score = -1.0
    for cl in clusters:
        presence_ratio = len(cl["frames"]) / total_frames
        webcam_ratio = cl["webcam_hits"] / max(1, cl["total"])
        med_area = float(np.median(cl["areas"])) if cl["areas"] else 0.0
        area_score = min(1.0, med_area / 0.04)
        score = (0.50 * presence_ratio) + (0.30 * webcam_ratio) + (0.20 * area_score)
        if score > best_score:
            best_score = score
            best_cluster = cl

    if best_cluster is None:
        return None
    centroid = l2_normalize(best_cluster["centroid"])
    return [round(float(v), 5) for v in centroid.tolist()]
