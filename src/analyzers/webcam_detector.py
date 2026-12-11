"""Static OBS webcam overlay detection and scene-aware crop relocation.

Identifies stationary webcam regions over scrolling gameplay using temporal
Sobel edge persistence and interior-vs-exterior motion ratios, then resolves
the safest layout and non-overlapping crops for each scene interval.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, List, Optional, Sequence, Tuple

import numpy as np

from src.analyzers.face_embedder import (
    FaceEmbedder,
    auto_enroll_primary_streamer,
    best_reference_similarity,
    cosine_similarity,
)
from src.analyzers.panel_framer import (
    compute_dual_cam_viewports,
    detect_clean_panel_viewport,
    viewport_to_crop_box,
)
from src.core.models import (
    ClipRenderOverride,
    CreatorPreset,
    CropBox,
    IrlFocusMode,
    LayoutMode,
    MultiCamBehavior,
    NoFaceBehavior,
    clamp_even_crop,
)


@dataclass
class WebcamOverlayBox:
    """Detected static OBS webcam overlay rectangle in normalized [0, 1] coordinates."""

    x1: float
    y1: float
    x2: float
    y2: float
    confidence: float
    face_inside: bool = True
    corner: str = ""

    @property
    def cx(self) -> float:
        return (self.x1 + self.x2) * 0.5

    @property
    def cy(self) -> float:
        return (self.y1 + self.y2) * 0.5

    @property
    def width(self) -> float:
        return max(0.0, self.x2 - self.x1)

    @property
    def height(self) -> float:
        return max(0.0, self.y2 - self.y1)

    @property
    def area(self) -> float:
        return self.width * self.height

    def contains_point(self, px: float, py: float, margin: float = 0.04) -> bool:
        """Return whether normalized point (px, py) sits inside this webcam box."""
        return (
            (self.x1 - margin) <= px <= (self.x2 + margin)
            and (self.y1 - margin) <= py <= (self.y2 + margin)
        )

    def to_crop_box(self, source_width: int, source_height: int) -> CropBox:
        """Convert normalized webcam box to an even-aligned pixel CropBox."""
        rx = int(round(self.x1 * source_width))
        ry = int(round(self.y1 * source_height))
        rw = max(64, int(round(self.width * source_width)))
        rh = max(64, int(round(self.height * source_height)))
        x, y, w, h = clamp_even_crop((rx, ry, rw, rh), source_width, source_height)
        return CropBox(x=x, y=y, width=w, height=h)


@dataclass
class SceneCropDecision:
    """Resolved layout mode and crop geometry for a single scene interval."""

    layout_mode: LayoutMode
    camera_crop: Optional[CropBox] = None
    camera_2_crop: Optional[CropBox] = None
    gameplay_crop: Optional[CropBox] = None
    pip_position: str = "top_right"
    webcam_relocated: bool = False
    primary_lock_ratio: float = 0.0
    matched_zone_id: Optional[str] = None
    cam1_track_ids: Tuple[int, ...] = ()
    cam2_track_ids: Tuple[int, ...] = ()
    focus_track_ids: Tuple[int, ...] = ()


def _downsample_gray(frame_rgb: np.ndarray, out_w: int = 320, out_h: int = 180) -> np.ndarray:
    """Fast pure-NumPy luminance downsample for temporal gradient analysis."""
    if frame_rgb.ndim == 2:
        h, w = frame_rgb.shape
        if h <= 0 or w <= 0:
            return np.zeros((out_h, out_w), dtype=np.float32)
        if h == out_h and w == out_w:
            return frame_rgb.astype(np.float32, copy=False)
        yi = np.linspace(0, max(0, h - 1), out_h).astype(np.int32)
        xi = np.linspace(0, max(0, w - 1), out_w).astype(np.int32)
        return frame_rgb[yi[:, None], xi[None, :]].astype(np.float32)
    if frame_rgb.ndim < 3:
        return np.zeros((out_h, out_w), dtype=np.float32)
    h, w = frame_rgb.shape[:2]
    if h <= 0 or w <= 0:
        return np.zeros((out_h, out_w), dtype=np.float32)
    yi = np.linspace(0, max(0, h - 1), out_h).astype(np.int32)
    xi = np.linspace(0, max(0, w - 1), out_w).astype(np.int32)
    sampled = frame_rgb[yi[:, None], xi[None, :]].astype(np.float32)
    return 0.299 * sampled[:, :, 0] + 0.587 * sampled[:, :, 1] + 0.114 * sampled[:, :, 2]


def _classify_corner(cx: float, cy: float) -> str:
    if cx < 0.40 and cy < 0.45:
        return "top_left"
    if cx > 0.60 and cy < 0.45:
        return "top_right"
    if cx < 0.40 and cy > 0.55:
        return "bottom_left"
    if cx > 0.60 and cy > 0.55:
        return "bottom_right"
    return "center"


def _crop_contains_point(crop: CropBox, px: float, py: float, src_w: int, src_h: int, margin: float = 0.15) -> bool:
    if src_w <= 0 or src_h <= 0:
        return False
    x1 = crop.x / src_w
    y1 = crop.y / src_h
    x2 = (crop.x + crop.width) / src_w
    y2 = (crop.y + crop.height) / src_h
    pad_x = (x2 - x1) * margin
    pad_y = (y2 - y1) * margin
    return (x1 - pad_x) <= px <= (x2 + pad_x) and (y1 - pad_y) <= py <= (y2 + pad_y)


def _crop_intersection_ratio(a: CropBox, b: CropBox) -> float:
    ix1 = max(a.x, b.x)
    iy1 = max(a.y, b.y)
    ix2 = min(a.x + a.width, b.x + b.width)
    iy2 = min(a.y + a.height, b.y + b.height)
    if ix2 <= ix1 or iy2 <= iy1:
        return 0.0
    inter = (ix2 - ix1) * (iy2 - iy1)
    min_area = max(1, min(a.width * a.height, b.width * b.height))
    return inter / float(min_area)


def _inscribe_aspect_rect(
    rx1: int,
    ry1: int,
    rx2: int,
    ry2: int,
    ar: float,
    max_w: int,
    max_h: int,
    source_width: int,
    source_height: int,
) -> Optional[CropBox]:
    """Inscribe the largest even-aligned CropBox of aspect ``ar`` inside [rx1..rx2, ry1..ry2]."""
    avail_w = min(max_w, rx2 - rx1)
    avail_h = min(max_h, ry2 - ry1)
    if avail_w < 64 or avail_h < 64 or ar <= 0.0:
        return None
    if (avail_w / float(avail_h)) >= ar:
        h = avail_h
        w = int(round(h * ar))
    else:
        w = avail_w
        h = int(round(w / ar))
    if w < 64 or h < 64:
        return None
    cx = rx1 + max(0, (rx2 - rx1 - w) // 2)
    cy = ry1 + max(0, (ry2 - ry1 - h) // 2)
    x, y, cw, ch = clamp_even_crop((cx, cy, w, h), source_width, source_height)
    if cw < 64 or ch < 64:
        return None
    return CropBox(x=x, y=y, width=cw, height=ch)


def _best_2d_non_overlapping_gameplay_crop(
    cams: Sequence[CropBox],
    base_gp: Optional[CropBox],
    source_width: int,
    source_height: int,
) -> CropBox:
    """Find the largest 2D gameplay crop matching target aspect ratio with zero cam overlap."""
    default_w = base_gp.width if base_gp is not None else min(source_width, max(360, int(round(source_width * 0.50625))))
    default_h = base_gp.height if base_gp is not None else source_height
    gp_y = base_gp.y if base_gp is not None else 0
    ar = (base_gp.width / max(1, base_gp.height)) if base_gp is not None else (972.0 / 1080.0)

    if not cams:
        x, y, w, h = clamp_even_crop(
            (base_gp.x if base_gp is not None else max(0, (source_width - default_w) // 2), gp_y, default_w, default_h),
            source_width,
            source_height,
        )
        return CropBox(x=x, y=y, width=w, height=h)

    if base_gp is not None and max(_crop_intersection_ratio(cam, base_gp) for cam in cams) <= 0.0:
        x, y, w, h = clamp_even_crop((base_gp.x, base_gp.y, default_w, default_h), source_width, source_height)
        return CropBox(x=x, y=y, width=w, height=h)

    max_x = max(0, source_width - default_w)
    ideal_x = max(0, min(max_x, (source_width - default_w) // 2))
    horiz_xs = [ideal_x, 0, max_x]
    for cam in cams:
        horiz_xs.append(max(0, min(max_x, cam.x - default_w)))
        horiz_xs.append(max(0, min(max_x, cam.x + cam.width)))

    candidates: List[CropBox] = []
    for cand_x in horiz_xs:
        x, y, w, h = clamp_even_crop((cand_x, gp_y, default_w, default_h), source_width, source_height)
        candidates.append(CropBox(x=x, y=y, width=w, height=h))

    # 2D free-region inscribed rectangles around each camera and combined cam union
    regions: List[Tuple[int, int, int, int]] = []
    for cam in cams:
        regions.extend([
            (cam.x + cam.width, 0, source_width, source_height),
            (0, 0, cam.x, source_height),
            (0, cam.y + cam.height, source_width, source_height),
            (0, 0, source_width, cam.y),
        ])
    if len(cams) > 1:
        ux1 = min(c.x for c in cams)
        uy1 = min(c.y for c in cams)
        ux2 = max(c.x + c.width for c in cams)
        uy2 = max(c.y + c.height for c in cams)
        regions.extend([
            (ux2, 0, source_width, source_height),
            (0, 0, ux1, source_height),
            (0, uy2, source_width, source_height),
            (0, 0, source_width, uy1),
        ])

    for rx1, ry1, rx2, ry2 in regions:
        rect = _inscribe_aspect_rect(rx1, ry1, rx2, ry2, ar, default_w, default_h, source_width, source_height)
        if rect is not None:
            candidates.append(rect)

    sized_candidates = [c for c in candidates if c.width >= 240 and c.height >= 240]
    pool = sized_candidates if sized_candidates else candidates

    center_x = source_width * 0.5
    center_y = source_height * 0.5
    scored: List[Tuple[float, int, float, CropBox]] = []
    for cand in pool:
        overlap = max(_crop_intersection_ratio(cam, cand) for cam in cams)
        area = cand.width * cand.height
        dist = ((cand.x + cand.width * 0.5) - center_x) ** 2 + ((cand.y + cand.height * 0.5) - center_y) ** 2
        scored.append((overlap, area, dist, cand))

    zero_overlap = [item for item in scored if item[0] <= 0.0]
    if zero_overlap:
        zero_overlap.sort(key=lambda item: (-item[1], item[2]))
        return zero_overlap[0][3]

    scored.sort(key=lambda item: (item[0], -item[1], item[2]))
    return scored[0][3]


def _relocate_gameplay_away_from_cams(
    cams: Sequence[CropBox],
    base_gp: Optional[CropBox],
    source_width: int,
    source_height: int,
) -> CropBox:
    """Place gameplay crop minimizing overlap with all active camera boxes."""
    return _best_2d_non_overlapping_gameplay_crop(cams, base_gp, source_width, source_height)


def _relocate_gameplay_away_from_cam(
    cam: CropBox,
    base_gp: Optional[CropBox],
    source_width: int,
    source_height: int,
) -> CropBox:
    """Place gameplay crop without colliding with the relocated webcam."""
    return _best_2d_non_overlapping_gameplay_crop([cam], base_gp, source_width, source_height)


def _norm_intersection_ratio(a: WebcamOverlayBox, b: WebcamOverlayBox) -> float:
    ix1 = max(a.x1, b.x1)
    iy1 = max(a.y1, b.y1)
    ix2 = min(a.x2, b.x2)
    iy2 = min(a.y2, b.y2)
    if ix2 <= ix1 or iy2 <= iy1:
        return 0.0
    inter = (ix2 - ix1) * (iy2 - iy1)
    min_area = max(1e-6, min(a.area, b.area))
    return inter / min_area


def detect_static_webcam_boxes(
    frames_rgb: Sequence[np.ndarray],
    faces_per_frame: Sequence[Sequence[Any]],
    edge_persistence_thresh: float = 0.65,
) -> List[WebcamOverlayBox]:
    """Detect persistent OBS webcam overlay boxes and annotate matching FaceBox items."""
    if not faces_per_frame or not any(faces_per_frame):
        return []

    num_frames = len(faces_per_frame)
    # Cluster faces spatially across frames in this window
    clusters: List[dict] = []
    for f_idx, faces in enumerate(faces_per_frame):
        for face in faces:
            if getattr(face, "area", 0.0) <= 0.0005:
                continue
            # Fullscreen talking head in center is not a corner overlay
            if getattr(face, "area", 0.0) >= 0.055 and abs(face.cx - 0.5) < 0.20 and abs(face.cy - 0.5) < 0.20:
                continue
            matched = None
            best_d = 0.09
            for cl in clusters:
                d = float(np.hypot(face.cx - cl["cx"], face.cy - cl["cy"]))
                if d < best_d:
                    best_d = d
                    matched = cl
            if matched is None:
                clusters.append({
                    "cx": float(face.cx),
                    "cy": float(face.cy),
                    "faces": [(f_idx, face)],
                    "frames": {f_idx},
                })
            else:
                matched["faces"].append((f_idx, face))
                matched["frames"].add(f_idx)
                matched["cx"] = float(np.mean([it[1].cx for it in matched["faces"]]))
                matched["cy"] = float(np.mean([it[1].cy for it in matched["faces"]]))

    if not clusters:
        return []

    min_presence = 1 if num_frames == 1 else max(2, int(np.ceil(num_frames * 0.40)))
    persistent_clusters = [cl for cl in clusters if len(cl["frames"]) >= min_presence]
    if not persistent_clusters:
        return []

    # Merge co-located persistent clusters in the same corner region (e.g. 2-person corner webcam)
    merged_clusters: List[dict] = []
    for cl in persistent_clusters:
        cl_corner = _classify_corner(cl["cx"], cl["cy"])
        target = None
        for m in merged_clusters:
            if (
                _classify_corner(m["cx"], m["cy"]) == cl_corner
                and abs(m["cx"] - cl["cx"]) <= 0.24
                and abs(m["cy"] - cl["cy"]) <= 0.16
            ):
                target = m
                break
        if target is None:
            merged_clusters.append({
                "cx": cl["cx"],
                "cy": cl["cy"],
                "faces": list(cl["faces"]),
                "frames": set(cl["frames"]),
            })
        else:
            target["faces"].extend(cl["faces"])
            target["frames"].update(cl["frames"])
            target["cx"] = float(np.mean([it[1].cx for it in target["faces"]]))
            target["cy"] = float(np.mean([it[1].cy for it in target["faces"]]))

    has_video = len(frames_rgb) >= 2
    vert_score_map: Optional[np.ndarray] = None
    horiz_score_map: Optional[np.ndarray] = None
    grid_w, grid_h = 320, 180
    if has_video:
        if len(frames_rgb) > 30:
            step = max(1, len(frames_rgb) // 30)
            sampled_rgb = frames_rgb[::step][:30]
        else:
            sampled_rgb = frames_rgb
        grays = np.stack([_downsample_gray(fr, out_w=grid_w, out_h=grid_h) for fr in sampled_rgb], axis=0)
        gx = np.abs(np.diff(grays, axis=2))  # [T, H, W-1]
        gy = np.abs(np.diff(grays, axis=1))  # [T, H-1, W]
        thresh_x = max(10.0, float(np.percentile(gx, 82)))
        thresh_y = max(10.0, float(np.percentile(gy, 82)))
        vert_persist = (gx >= thresh_x).mean(axis=0)
        horiz_persist = (gy >= thresh_y).mean(axis=0)

        mean_gray = grays.mean(axis=0)
        mean_gx = np.abs(np.diff(mean_gray, axis=1))
        mean_gy = np.abs(np.diff(mean_gray, axis=0))
        mean_gx_norm = np.clip(mean_gx / max(10.0, float(np.percentile(mean_gx, 90))), 0.0, 1.0)
        mean_gy_norm = np.clip(mean_gy / max(10.0, float(np.percentile(mean_gy, 90))), 0.0, 1.0)

        motion = np.abs(np.diff(grays, axis=0)).mean(axis=0)  # [H, W]
        motion_norm = np.clip(motion / max(8.0, float(np.percentile(motion, 85))), 0.0, 1.0)
        static_mask = 1.0 - motion_norm
        static_x = np.minimum(static_mask[:, :-1], static_mask[:, 1:])
        static_y = np.minimum(static_mask[:-1, :], static_mask[1:, :])
        motion_step_x = np.clip(np.abs(np.diff(motion, axis=1)) / max(4.0, float(np.percentile(motion, 85))), 0.0, 1.0)
        motion_step_y = np.clip(np.abs(np.diff(motion, axis=0)) / max(4.0, float(np.percentile(motion, 85))), 0.0, 1.0)

        vert_score_map = np.clip(
            0.55 * vert_persist + 0.30 * mean_gx_norm * (0.4 + 0.6 * static_x) + 0.15 * motion_step_x,
            0.0,
            1.0,
        )
        horiz_score_map = np.clip(
            0.55 * horiz_persist + 0.30 * mean_gy_norm * (0.4 + 0.6 * static_y) + 0.15 * motion_step_y,
            0.0,
            1.0,
        )

    raw_candidates: List[Tuple[WebcamOverlayBox, List[Any]]] = []

    for cl in merged_clusters:
        by_frame: dict[int, List[Any]] = {}
        for f_idx, face in cl["faces"]:
            by_frame.setdefault(f_idx, []).append(face)
        xs1 = [min(f.x1 for f in fl) for fl in by_frame.values()]
        ys1 = [min(f.y1 for f in fl) for fl in by_frame.values()]
        xs2 = [max(f.x2 for f in fl) for fl in by_frame.values()]
        ys2 = [max(f.y2 for f in fl) for fl in by_frame.values()]
        fx1 = max(0.0, min(1.0, float(np.median(xs1))))
        fy1 = max(0.0, min(1.0, float(np.median(ys1))))
        fx2 = max(0.0, min(1.0, float(np.median(xs2))))
        fy2 = max(0.0, min(1.0, float(np.median(ys2))))
        if fx2 < fx1:
            fx1, fx2 = fx2, fx1
        if fy2 < fy1:
            fy1, fy2 = fy2, fy1
        fw = max(0.03, fx2 - fx1)
        fh = max(0.04, fy2 - fy1)
        if fw > 0.52 or fh > 0.48:
            continue

        # Tight conservative fallback around face cluster for borderless/low-confidence edges
        wx1 = max(0.0, fx1 - fw * 0.45)
        wx2 = min(1.0, fx2 + fw * 0.45)
        wy1 = max(0.0, fy1 - fh * 0.35)
        wy2 = min(1.0, fy2 + fh * 0.45)
        border_conf = 0.0

        if has_video and vert_score_map is not None and horiz_score_map is not None:
            fy_lo = min(grid_h - 3, max(0, int(round(max(0.0, fy1 - fh * 0.3) * (grid_h - 1)))))
            fy_hi = min(grid_h - 1, max(fy_lo + 2, int(round(min(1.0, fy2 + fh * 0.3) * (grid_h - 1)))))

            # Left border column
            c_left_min = min(grid_w - 3, max(0, int(round(max(0.0, fx1 - fw * 2.2) * (grid_w - 2)))))
            c_left_max = max(c_left_min + 1, min(grid_w - 2, int(round(max(0.01, fx1 - fw * 0.05) * (grid_w - 2)))))
            left_col_scores = vert_score_map[fy_lo:fy_hi, c_left_min:c_left_max].mean(axis=0)
            best_l_rel = int(np.argmax(left_col_scores))
            best_l_score = float(left_col_scores[best_l_rel])
            if best_l_score >= edge_persistence_thresh:
                wx1 = (c_left_min + best_l_rel) / float(grid_w - 1)
            elif fx1 < 0.14:
                wx1 = 0.0
                best_l_score = 0.80

            # Right border column
            c_right_min = min(grid_w - 3, max(0, int(round(min(0.99, fx2 + fw * 0.05) * (grid_w - 2)))))
            c_right_max = max(c_right_min + 1, min(grid_w - 2, int(round(min(1.0, fx2 + fw * 2.2) * (grid_w - 2)))))
            right_col_scores = vert_score_map[fy_lo:fy_hi, c_right_min:c_right_max].mean(axis=0)
            best_r_rel = int(np.argmax(right_col_scores))
            best_r_score = float(right_col_scores[best_r_rel])
            if best_r_score >= edge_persistence_thresh:
                wx2 = (c_right_min + best_r_rel + 1) / float(grid_w - 1)
            elif fx2 > 0.86:
                wx2 = 1.0
                best_r_score = 0.80

            # Evaluate top/bottom rows across full detected [wx1, wx2] horizontal span
            wx_lo = min(grid_w - 3, max(0, int(round(wx1 * (grid_w - 1)))))
            wx_hi = min(grid_w - 1, max(wx_lo + 2, int(round(wx2 * (grid_w - 1)))))

            # Top border row
            r_top_min = min(grid_h - 3, max(0, int(round(max(0.0, fy1 - fh * 1.8) * (grid_h - 2)))))
            r_top_max = max(r_top_min + 1, min(grid_h - 2, int(round(max(0.01, fy1 - fh * 0.05) * (grid_h - 2)))))
            top_row_scores = horiz_score_map[r_top_min:r_top_max, wx_lo:wx_hi].mean(axis=1)
            best_t_rel = int(np.argmax(top_row_scores))
            best_t_score = float(top_row_scores[best_t_rel])
            if best_t_score >= edge_persistence_thresh:
                wy1 = (r_top_min + best_t_rel) / float(grid_h - 1)
            elif fy1 < 0.14:
                wy1 = 0.0
                best_t_score = 0.80

            # Bottom border row
            r_bot_min = min(grid_h - 3, max(0, int(round(min(0.99, fy2 + fh * 0.05) * (grid_h - 2)))))
            r_bot_max = max(r_bot_min + 1, min(grid_h - 2, int(round(min(1.0, fy2 + fh * 2.0) * (grid_h - 2)))))
            bot_row_scores = horiz_score_map[r_bot_min:r_bot_max, wx_lo:wx_hi].mean(axis=1)
            best_b_rel = int(np.argmax(bot_row_scores))
            best_b_score = float(bot_row_scores[best_b_rel])
            if best_b_score >= edge_persistence_thresh:
                wy2 = (r_bot_min + best_b_rel + 1) / float(grid_h - 1)
            elif fy2 > 0.86:
                wy2 = 1.0
                best_b_score = 0.80

            border_conf = float(np.mean([best_l_score, best_r_score, best_t_score, best_b_score]))

        # Enforce sane OBS webcam bounds
        if (wx2 - wx1) > 0.62 or (wy2 - wy1) > 0.55:
            continue

        presence = len(cl["frames"]) / max(1, num_frames)
        corner = _classify_corner((wx1 + wx2) * 0.5, (wy1 + wy2) * 0.5)
        is_corner_persistent = corner != "center" and presence >= 0.55 and fw <= 0.35

        if border_conf < 0.42 and not is_corner_persistent:
            continue

        conf = min(1.0, max(border_conf, 0.55 * presence + 0.30 * border_conf))
        wbox = WebcamOverlayBox(
            x1=round(wx1, 4),
            y1=round(wy1, 4),
            x2=round(wx2, 4),
            y2=round(wy2, 4),
            confidence=round(conf, 3),
            face_inside=True,
            corner=corner,
        )
        raw_candidates.append((wbox, [face for _, face in cl["faces"]]))

    # Merge overlapping detected_boxes (intersection ratio > 0.10)
    merged_candidates: List[Tuple[WebcamOverlayBox, List[Any]]] = []
    for wbox, cluster_faces in raw_candidates:
        merged_idx: Optional[int] = None
        for idx, (existing, _) in enumerate(merged_candidates):
            if _norm_intersection_ratio(existing, wbox) > 0.10:
                merged_idx = idx
                break
        if merged_idx is None:
            merged_candidates.append((wbox, list(cluster_faces)))
        else:
            existing, ex_faces = merged_candidates[merged_idx]
            ux1 = round(min(existing.x1, wbox.x1), 4)
            uy1 = round(min(existing.y1, wbox.y1), 4)
            ux2 = round(max(existing.x2, wbox.x2), 4)
            uy2 = round(max(existing.y2, wbox.y2), 4)
            ex_faces.extend(cluster_faces)
            merged_candidates[merged_idx] = (
                WebcamOverlayBox(
                    x1=ux1,
                    y1=uy1,
                    x2=ux2,
                    y2=uy2,
                    confidence=round(max(existing.confidence, wbox.confidence), 3),
                    face_inside=True,
                    corner=_classify_corner((ux1 + ux2) * 0.5, (uy1 + uy2) * 0.5),
                ),
                ex_faces,
            )

    detected_boxes: List[WebcamOverlayBox] = []
    for wbox, cluster_faces in merged_candidates:
        detected_boxes.append(wbox)
        rect_tuple = (wbox.x1, wbox.y1, wbox.x2, wbox.y2)
        for face in cluster_faces:
            if hasattr(face, "is_webcam_box"):
                face.is_webcam_box = True
            if hasattr(face, "webcam_box"):
                face.webcam_box = rect_tuple

    return detected_boxes


def _has_spatially_distinct_faces(
    faces_per_frame: Sequence[Sequence[Any]],
    dist_thresh: float = 0.20,
) -> bool:
    """Return True if detected faces occupy spatially distant positions across frames."""
    first_center: Optional[Tuple[float, float]] = None
    thresh_sq = dist_thresh * dist_thresh
    for frame_faces in faces_per_frame:
        for face in frame_faces:
            cx = getattr(face, "cx", None)
            cy = getattr(face, "cy", None)
            if cx is None or cy is None:
                x1 = float(getattr(face, "x1", 0.0))
                y1 = float(getattr(face, "y1", 0.0))
                x2 = float(getattr(face, "x2", 0.0))
                y2 = float(getattr(face, "y2", 0.0))
                cx = 0.5 * (x1 + x2)
                cy = 0.5 * (y1 + y2)
            else:
                cx = float(cx)
                cy = float(cy)
            if first_center is None:
                first_center = (cx, cy)
            else:
                dx = cx - first_center[0]
                dy = cy - first_center[1]
                if (dx * dx + dy * dy) >= thresh_sq:
                    return True
    return False


def annotate_faces_with_webcam_and_identity(
    frames_rgb: Sequence[np.ndarray],
    faces_per_frame: Sequence[Sequence[Any]],
    reference_embeddings: Optional[Sequence[Sequence[float]]] = None,
    embedder: Optional[FaceEmbedder] = None,
    embed_stride: int = 2,
) -> Tuple[List[WebcamOverlayBox], List[List[float]]]:
    """Compute embeddings (with cache reuse), detect webcam overlays, and score identity.

    Returns ``(webcam_boxes, effective_reference_embeddings)``.
    """
    webcam_boxes = detect_static_webcam_boxes(frames_rgb, faces_per_frame)

    max_faces_in_any_frame = max((len(fl) for fl in faces_per_frame), default=0)
    has_rgb_frames = bool(frames_rgb) and any(
        isinstance(fr, np.ndarray) and fr.ndim == 3 and fr.shape[2] >= 3 for fr in frames_rgb
    )
    needs_auto_enroll_embed = (
        not bool(reference_embeddings)
        and any(faces_per_frame)
        and not any(getattr(f, "embedding", None) is not None for fl in faces_per_frame for f in fl)
        and (len(webcam_boxes) >= 2 or _has_spatially_distinct_faces(faces_per_frame))
    )
    if has_rgb_frames and any(faces_per_frame) and (
        bool(reference_embeddings) or max_faces_in_any_frame > 1 or needs_auto_enroll_embed
    ):
        emb = embedder or FaceEmbedder.get_default()
        stride = max(1, int(embed_stride))
        prev_embeddings: List[Tuple[float, float, Tuple[float, ...]]] = []
        n_frames = len(frames_rgb)
        n_face_frames = len(faces_per_frame)

        for idx, faces in enumerate(faces_per_frame):
            if not faces:
                continue
            f_idx = (
                idx
                if n_frames == n_face_frames
                else (
                    0
                    if n_face_frames <= 1
                    else min(n_frames - 1, int(round(idx * (n_frames - 1) / float(n_face_frames - 1))))
                )
            )
            frame_rgb = frames_rgb[f_idx] if 0 <= f_idx < n_frames else None
            if not (isinstance(frame_rgb, np.ndarray) and frame_rgb.ndim == 3 and frame_rgb.shape[2] >= 3):
                continue
            compute_fresh = (idx % stride == 0) or not prev_embeddings
            cur_cache: List[Tuple[float, float, Tuple[float, ...]]] = []
            for face in faces:
                if getattr(face, "embedding", None) is not None:
                    cur_cache.append((face.cx, face.cy, face.embedding))
                    continue
                if not compute_fresh:
                    reused = None
                    best_d = 0.06
                    for px, py, pemb in prev_embeddings:
                        d = float(np.hypot(face.cx - px, face.cy - py))
                        if d < best_d:
                            best_d = d
                            reused = pemb
                    if reused is not None:
                        face.embedding = reused
                        cur_cache.append((face.cx, face.cy, reused))
                        continue
                face.embedding = emb.embed_face(frame_rgb, face)
                cur_cache.append((face.cx, face.cy, face.embedding))
            if cur_cache:
                prev_embeddings = cur_cache

    eff_refs: List[List[float]] = [list(r) for r in (reference_embeddings or []) if r]
    if not eff_refs:
        elected = auto_enroll_primary_streamer(faces_per_frame)
        if elected:
            eff_refs = [elected]

    if eff_refs:
        for faces in faces_per_frame:
            for face in faces:
                emb_vec = getattr(face, "embedding", None)
                if emb_vec is not None and hasattr(face, "identity_score"):
                    face.identity_score = best_reference_similarity(emb_vec, eff_refs)

    return webcam_boxes, eff_refs


def _pick_primary_faces_in_scene(
    faces_per_frame: Sequence[Sequence[Any]],
    reference_embeddings: Optional[Sequence[Sequence[float]]] = None,
) -> Tuple[List[Any], float]:
    """Return list of best primary streamer faces across scene frames + lock ratio."""
    total_face_frames = sum(1 for faces in faces_per_frame if faces)
    if total_face_frames == 0:
        return [], 0.0

    primary_faces: List[Any] = []
    matched_frames = 0
    has_refs = bool(reference_embeddings)

    for faces in faces_per_frame:
        if not faces:
            continue
        best = None
        best_score = -1.0
        for f in faces:
            id_s = float(getattr(f, "identity_score", 0.0))
            if has_refs and id_s <= 0.0 and getattr(f, "embedding", None) is not None:
                id_s = best_reference_similarity(f.embedding, reference_embeddings)
                f.identity_score = id_s
            wc_bonus = 1.0 if getattr(f, "is_webcam_box", False) else 0.0
            area_s = min(1.0, float(getattr(f, "area", 0.0)) / 0.04)
            s = (0.65 * id_s + 0.25 * wc_bonus + 0.10 * area_s) if has_refs else (0.55 * wc_bonus + 0.30 * area_s + 0.15 * f.score)
            if s > best_score:
                best_score = s
                best = f
        if best is not None:
            primary_faces.append(best)
            if not has_refs or float(getattr(best, "identity_score", 0.0)) >= 0.38:
                matched_frames += 1

    return primary_faces, round(matched_frames / max(1, total_face_frames), 3)


def _face_activity_score(face: Any) -> float:
    """Return best available speaking activity score [0.0, 1.0] for a FaceBox."""
    av_s = getattr(face, "av_speaker_score", None)
    if av_s is not None:
        return max(0.0, min(1.0, float(av_s)))
    return max(0.0, min(1.0, float(getattr(face, "mouth_motion", 0.0))))


def _compute_mean_embedding(faces: Sequence[Any]) -> Optional[np.ndarray]:
    vecs = [
        np.asarray(getattr(f, "embedding"), dtype=np.float32)
        for f in faces
        if getattr(f, "embedding", None) is not None
    ]
    if not vecs:
        return None
    mean_v = np.mean(np.stack(vecs, axis=0), axis=0)
    norm = float(np.linalg.norm(mean_v))
    if norm <= 1e-8:
        return None
    return mean_v / norm


def cluster_scene_participants(
    faces_per_frame: Sequence[Sequence[Any]],
    min_presence_ratio: float = 0.30,
    emb_sim_threshold: float = 0.55,
    spatial_dist_threshold: float = 0.16,
) -> List[dict]:
    """Group detected faces into persistent participants using track_id, embeddings, and spatial fallback."""
    total_frames = max(1, len(faces_per_frame))
    if not any(faces_per_frame):
        return []

    # Stage 1: Group faces with persistent track_id
    groups: List[dict] = []
    by_tid: dict[int, dict] = {}
    untracked: List[Tuple[int, Any]] = []

    for f_idx, faces in enumerate(faces_per_frame):
        for face in faces:
            tid = getattr(face, "track_id", None)
            if tid is not None:
                tid_int = int(tid)
                grp = by_tid.get(tid_int)
                if grp is None:
                    grp = {
                        "faces": [],
                        "frames": set(),
                        "track_ids": {tid_int},
                        "id_scores": [],
                        "wc_hits": 0,
                    }
                    by_tid[tid_int] = grp
                    groups.append(grp)
                grp["faces"].append(face)
                grp["frames"].add(f_idx)
                grp["id_scores"].append(float(getattr(face, "identity_score", 0.0)))
                if getattr(face, "is_webcam_box", False):
                    grp["wc_hits"] += 1
            else:
                untracked.append((f_idx, face))

    def _refresh_group(g: dict) -> None:
        g["cx"] = float(np.mean([f.cx for f in g["faces"]]))
        g["cy"] = float(np.mean([f.cy for f in g["faces"]]))
        g["mean_embedding"] = _compute_mean_embedding(g["faces"])

    for g in groups:
        _refresh_group(g)

    # Stage 2: Merge non-co-occurring track_id groups with matching face embeddings
    merged = True
    while merged and len(groups) > 1:
        merged = False
        for i in range(len(groups)):
            gi = groups[i]
            if gi["mean_embedding"] is None:
                continue
            for j in range(i + 1, len(groups)):
                gj = groups[j]
                if gj["mean_embedding"] is None:
                    continue
                if gi["frames"] & gj["frames"]:
                    continue
                sim = cosine_similarity(gi["mean_embedding"], gj["mean_embedding"])
                if sim >= emb_sim_threshold:
                    gi["faces"].extend(gj["faces"])
                    gi["frames"].update(gj["frames"])
                    gi["track_ids"].update(gj["track_ids"])
                    gi["id_scores"].extend(gj["id_scores"])
                    gi["wc_hits"] += gj["wc_hits"]
                    _refresh_group(gi)
                    groups.pop(j)
                    merged = True
                    break
            if merged:
                break

    # Stage 3: Assign untracked faces by embedding similarity first, then spatial proximity
    for f_idx, face in untracked:
        f_emb = getattr(face, "embedding", None)
        best_grp = None
        if f_emb is not None:
            best_sim = emb_sim_threshold
            for g in groups:
                if f_idx in g["frames"] or g["mean_embedding"] is None:
                    continue
                sim = cosine_similarity(f_emb, g["mean_embedding"])
                if sim >= best_sim:
                    best_sim = sim
                    best_grp = g

        if best_grp is None:
            best_d = spatial_dist_threshold
            for g in groups:
                if f_idx in g["frames"]:
                    continue
                d = float(np.hypot(face.cx - g["cx"], face.cy - g["cy"]))
                if d < best_d:
                    best_d = d
                    best_grp = g

        if best_grp is None:
            new_g = {
                "faces": [face],
                "frames": {f_idx},
                "track_ids": set(),
                "id_scores": [float(getattr(face, "identity_score", 0.0))],
                "wc_hits": 1 if getattr(face, "is_webcam_box", False) else 0,
            }
            _refresh_group(new_g)
            groups.append(new_g)
        else:
            best_grp["faces"].append(face)
            best_grp["frames"].add(f_idx)
            best_grp["id_scores"].append(float(getattr(face, "identity_score", 0.0)))
            if getattr(face, "is_webcam_box", False):
                best_grp["wc_hits"] += 1
            _refresh_group(best_grp)

    min_frames = min(
        total_frames,
        max(1 if total_frames <= 2 else 2, int(np.ceil(total_frames * float(min_presence_ratio)))),
    )
    participants: List[dict] = []
    for g in groups:
        if len(g["frames"]) < min_frames:
            continue
        acts = [_face_activity_score(f) for f in g["faces"]]
        g["track_ids"] = tuple(sorted(g["track_ids"]))
        g["mean_activity"] = float(np.mean(acts)) if acts else 0.0
        g["presence_ratio"] = len(g["frames"]) / float(total_frames)
        participants.append(g)

    participants.sort(
        key=lambda c: (
            max(c["id_scores"]) if c["id_scores"] else 0.0,
            c["wc_hits"],
            len(c["frames"]),
            c["mean_activity"],
        ),
        reverse=True,
    )
    return participants


def _filter_real_faces(faces: Sequence[Any]) -> List[Any]:
    """Filter out tiny background poster/action-figure false-positive face detections."""
    flist = list(faces or ())
    if len(flist) <= 1:
        return flist
    max_h = max(float(getattr(f, "height", 0.0)) for f in flist)
    max_s = max(float(getattr(f, "score", 0.0)) for f in flist)
    kept: List[Any] = []
    for f in flist:
        fh = float(getattr(f, "height", 0.0))
        fa = float(getattr(f, "area", 0.0))
        fs = float(getattr(f, "score", 0.0))
        if fh < 0.38 * max_h:
            continue
        if fa < 0.003:
            continue
        if max_s >= 0.80 and fs < 0.62:
            continue
        kept.append(f)
    return kept if kept else [max(flist, key=lambda f: float(getattr(f, "area", 0.0)) * float(getattr(f, "score", 0.0)))]


def _are_distinct_cooccurring_participants(
    p1: dict,
    p2: dict,
    total_face_frames: int,
    min_co_ratio: float = 0.50,
    max_emb_sim: float = 0.60,
    require_cooccurrence: bool = True,
) -> bool:
    """Verify two participant clusters co-occur simultaneously and are not the same person."""
    dx = abs(float(p1["cx"]) - float(p2["cx"]))
    dy = abs(float(p1["cy"]) - float(p2["cy"]))
    if dx < 0.18 and (dx * dx + dy * dy) ** 0.5 < 0.22:
        return False

    if require_cooccurrence:
        co_count = len(p1["frames"] & p2["frames"])
        if total_face_frames <= 2:
            if co_count < 1:
                return False
        else:
            req_co = max(2, int(np.ceil(float(total_face_frames) * float(min_co_ratio))))
            if co_count < req_co:
                return False

    emb1 = p1.get("mean_embedding")
    emb2 = p2.get("mean_embedding")
    if emb1 is not None and emb2 is not None:
        sim = cosine_similarity(emb1, emb2)
        if sim >= float(max_emb_sim):
            return False
    return True


def _find_two_persistent_clusters(faces_per_frame: Sequence[Sequence[Any]]) -> List[dict]:
    """Identify distinct co-occurring persistent speaker/webcam clusters for dual-cam mode."""
    filtered = [_filter_real_faces(fs) for fs in faces_per_frame]
    return cluster_scene_participants(filtered, min_presence_ratio=0.40)


def _box_from_face_or_webcam(
    face: Any,
    webcam_boxes: Sequence[WebcamOverlayBox],
    source_width: int,
    source_height: int,
    template_crop: Optional[CropBox] = None,
) -> CropBox:
    """Build an even-aligned CropBox for a face, snapping to its OBS webcam rect if available."""
    for wb in webcam_boxes:
        if wb.contains_point(face.cx, face.cy, margin=0.05):
            return wb.to_crop_box(source_width, source_height)
    rect = getattr(face, "webcam_box", None)
    if rect is not None and len(rect) == 4:
        rx1, ry1, rx2, ry2 = rect
        return WebcamOverlayBox(rx1, ry1, rx2, ry2, 0.8).to_crop_box(source_width, source_height)

    if template_crop is not None:
        w, h = template_crop.width, template_crop.height
    else:
        w = min(source_width, max(240, int(round(max(face.width * 2.6, 0.24) * source_width))))
        h = min(source_height, max(240, int(round(max(face.height * 2.8, 0.36) * source_height))))
    cx_px = int(round(face.cx * source_width))
    cy_px = int(round(face.cy * source_height))
    rx, ry, rw, rh = clamp_even_crop((cx_px - w // 2, cy_px - h // 2, w, h), source_width, source_height)
    return CropBox(x=rx, y=ry, width=rw, height=rh)


def _find_separated_participants(
    faces_per_frame: Sequence[Sequence[Any]],
    min_dx: float = 0.18,
    min_dist: float = 0.22,
    min_presence_ratio: float = 0.30,
    require_cooccurrence: bool = True,
    min_co_ratio: float = 0.45,
) -> List[dict]:
    """Return all persistent, spatially separated, distinct participants (2, 3, 4+) in the scene."""
    filtered = [_filter_real_faces(fs) for fs in faces_per_frame]
    total_face_frames = sum(1 for fs in filtered if fs)
    clusters = cluster_scene_participants(filtered, min_presence_ratio=min_presence_ratio)
    if len(clusters) < 2:
        return clusters
    selected: List[dict] = [clusters[0]]
    for cand in clusters[1:]:
        is_sep = all(
            (
                abs(sel["cx"] - cand["cx"]) >= min_dx
                or float(np.hypot(sel["cx"] - cand["cx"], sel["cy"] - cand["cy"])) >= min_dist
            )
            and _are_distinct_cooccurring_participants(
                sel,
                cand,
                total_face_frames=total_face_frames,
                min_co_ratio=min_co_ratio,
                require_cooccurrence=require_cooccurrence,
            )
            for sel in selected
        )
        if is_sep:
            selected.append(cand)
    return selected


def _find_two_separated_clusters(
    faces_per_frame: Sequence[Sequence[Any]],
    min_dx: float = 0.22,
    min_dist: float = 0.26,
) -> List[dict]:
    """Return a pair of persistent, spatially well-separated face clusters if present."""
    sep = _find_separated_participants(
        faces_per_frame, min_dx=min_dx, min_dist=min_dist, min_presence_ratio=0.40
    )
    return sep[:2] if len(sep) >= 2 else []


def _median_cluster_face(cluster: dict) -> Any:
    """Return the face instance closest to the cluster's median (cx, cy)."""
    faces = cluster["faces"]
    med_x = float(np.median([f.cx for f in faces]))
    med_y = float(np.median([f.cy for f in faces]))
    return min(faces, key=lambda f: (f.cx - med_x) ** 2 + (f.cy - med_y) ** 2)


def resolve_scene_crops(
    faces_per_frame: Sequence[Sequence[Any]],
    webcam_boxes: Sequence[WebcamOverlayBox],
    source_width: int,
    source_height: int,
    preset: CreatorPreset,
    override: Optional[ClipRenderOverride] = None,
    reference_embeddings: Optional[Sequence[Sequence[float]]] = None,
    frames_rgb: Optional[Sequence[np.ndarray]] = None,
    active_content_box: Optional[Tuple[float, float, float, float]] = None,
) -> SceneCropDecision:
    """Choose optimal layout mode and non-overlapping crops for one scene segment."""
    ov = override
    base_layout = (ov.layout_mode if ov and ov.layout_mode is not None else preset.layout_mode)
    base_cam = (ov.camera_crop if ov and ov.camera_crop is not None else preset.camera_crop)
    base_cam2 = (ov.camera_2_crop if ov and ov.camera_2_crop is not None else preset.camera_2_crop)
    base_gp = (ov.gameplay_crop if ov and ov.gameplay_crop is not None else preset.gameplay_crop)
    pip_pos = (ov.pip_position if ov and ov.pip_position else preset.pip_position)
    auto_relocate = (
        ov.auto_relocate_webcam
        if ov and ov.auto_relocate_webcam is not None
        else preset.auto_relocate_webcam
    )
    scene_adaptive = (
        ov.scene_adaptive_layout
        if ov and ov.scene_adaptive_layout is not None
        else preset.scene_adaptive_layout
    )
    refs = (
        ov.reference_embeddings
        if ov and ov.reference_embeddings
        else (list(reference_embeddings) if reference_embeddings else preset.get_reference_embeddings())
    )
    raw_irl_focus = (
        ov.irl_focus_mode
        if ov and getattr(ov, "irl_focus_mode", None) is not None
        else getattr(preset, "irl_focus_mode", IrlFocusMode.AUTO)
    )
    raw_no_face_beh = (
        ov.no_face_behavior
        if ov and getattr(ov, "no_face_behavior", None) is not None
        else getattr(preset, "no_face_behavior", NoFaceBehavior.HOLD_LAST)
    )
    raw_multi_cam = (
        ov.multi_cam_behavior
        if ov and getattr(ov, "multi_cam_behavior", None) is not None
        else getattr(preset, "multi_cam_behavior", MultiCamBehavior.HARD_CUT_SPEAKER)
    )
    irl_focus = raw_irl_focus if isinstance(raw_irl_focus, IrlFocusMode) else IrlFocusMode(str(raw_irl_focus))
    no_face_beh = raw_no_face_beh if isinstance(raw_no_face_beh, NoFaceBehavior) else NoFaceBehavior(str(raw_no_face_beh))
    multi_cam = (
        raw_multi_cam
        if isinstance(raw_multi_cam, MultiCamBehavior)
        else MultiCamBehavior(str(raw_multi_cam))
    )

    filtered_faces_per_frame = [_filter_real_faces(fs) for fs in faces_per_frame]
    total_face_frames = sum(1 for fs in filtered_faces_per_frame if fs)
    primary_faces, lock_ratio = _pick_primary_faces_in_scene(filtered_faces_per_frame, refs)
    sep_participants = (
        _find_separated_participants(
            filtered_faces_per_frame,
            min_dx=0.18,
            min_dist=0.22,
            min_presence_ratio=0.35,
            require_cooccurrence=True,
            min_co_ratio=0.50,
        )
        if scene_adaptive
        else []
    )
    sep_clusters = sorted(sep_participants[:2], key=lambda p: p["cx"]) if len(sep_participants) >= 2 else []

    active_crop_box: Optional[CropBox] = None
    active_w = 1.0
    active_h = 1.0
    if active_content_box is not None and len(active_content_box) == 4:
        ax1, ay1, ax2, ay2 = [float(v) for v in active_content_box]
        active_w = max(0.05, ax2 - ax1)
        active_h = max(0.05, ay2 - ay1)
        if active_w < 0.88 or active_h < 0.88:
            active_crop_box = viewport_to_crop_box((ax1, ay1, ax2, ay2), source_width, source_height)

    if base_layout in (LayoutMode.IRL_ADAPTIVE, LayoutMode.IRL_LETTERBOX_BLUR):
        if base_layout == LayoutMode.IRL_LETTERBOX_BLUR or irl_focus == IrlFocusMode.ENVIRONMENT_WIDE:
            return SceneCropDecision(
                layout_mode=LayoutMode.IRL_LETTERBOX_BLUR,
                camera_crop=base_cam,
                gameplay_crop=None,
                pip_position=pip_pos,
                webcam_relocated=False,
                primary_lock_ratio=lock_ratio,
            )
        if scene_adaptive and len(sep_participants) >= 2:
            if multi_cam == MultiCamBehavior.AUTO_SPLIT:
                if len(sep_participants) >= 3:
                    by_act = sorted(sep_participants, key=lambda p: p.get("mean_activity", 0.0), reverse=True)
                    top_act = float(by_act[0].get("mean_activity", 0.0))
                    sec_act = float(by_act[1].get("mean_activity", 0.0))
                    if top_act >= 0.25 and sec_act < 0.35 * top_act:
                        return SceneCropDecision(
                            layout_mode=LayoutMode.FACE_TRACKING_9_16,
                            camera_crop=base_cam,
                            gameplay_crop=None,
                            pip_position=pip_pos,
                            webcam_relocated=False,
                            primary_lock_ratio=lock_ratio,
                            focus_track_ids=tuple(by_act[0].get("track_ids", ())),
                        )
                    return SceneCropDecision(
                        layout_mode=LayoutMode.IRL_LETTERBOX_BLUR,
                        camera_crop=None,
                        gameplay_crop=None,
                        pip_position=pip_pos,
                        webcam_relocated=False,
                        primary_lock_ratio=lock_ratio,
                    )
                if frames_rgb:
                    c1, c2, _, _ = compute_dual_cam_viewports(
                        frames_rgb,
                        _median_cluster_face(sep_clusters[0]),
                        _median_cluster_face(sep_clusters[1]),
                        source_width,
                        source_height,
                    )
                else:
                    c1 = _box_from_face_or_webcam(
                        _median_cluster_face(sep_clusters[0]), webcam_boxes, source_width, source_height
                    )
                    c2 = _box_from_face_or_webcam(
                        _median_cluster_face(sep_clusters[1]), webcam_boxes, source_width, source_height
                    )
                if _crop_intersection_ratio(c1, c2) <= 0.35:
                    return SceneCropDecision(
                        layout_mode=LayoutMode.DUAL_CAM_SPLIT,
                        camera_crop=c1,
                        camera_2_crop=c2,
                        gameplay_crop=None,
                        pip_position=pip_pos,
                        webcam_relocated=True,
                        primary_lock_ratio=lock_ratio,
                        cam1_track_ids=tuple(sep_clusters[0].get("track_ids", ())),
                        cam2_track_ids=tuple(sep_clusters[1].get("track_ids", ())),
                    )
            elif multi_cam == MultiCamBehavior.WIDE_LETTERBOX:
                return SceneCropDecision(
                    layout_mode=LayoutMode.IRL_LETTERBOX_BLUR,
                    camera_crop=None,
                    gameplay_crop=None,
                    pip_position=pip_pos,
                    webcam_relocated=False,
                    primary_lock_ratio=lock_ratio,
                )
        face_frame_ratio = sum(1 for fs in faces_per_frame if fs) / float(max(1, len(faces_per_frame)))
        if not primary_faces or (face_frame_ratio < 0.25 and irl_focus != IrlFocusMode.FACE_FIRST):
            if no_face_beh == NoFaceBehavior.LETTERBOX_BLUR and irl_focus != IrlFocusMode.OBJECT_MOTION:
                return SceneCropDecision(
                    layout_mode=LayoutMode.IRL_LETTERBOX_BLUR,
                    camera_crop=None,
                    gameplay_crop=None,
                    pip_position=pip_pos,
                    webcam_relocated=False,
                    primary_lock_ratio=lock_ratio,
                )
        return SceneCropDecision(
            layout_mode=LayoutMode.FACE_TRACKING_9_16,
            camera_crop=base_cam,
            gameplay_crop=None,
            pip_position=pip_pos,
            webcam_relocated=False,
            primary_lock_ratio=lock_ratio,
        )

    if not primary_faces:
        if base_layout == LayoutMode.AUTO_ADAPTIVE and base_cam is None:
            if active_crop_box is not None:
                active_ar = active_crop_box.width / float(max(1, active_crop_box.height))
                if active_ar <= 0.85:
                    return SceneCropDecision(
                        layout_mode=LayoutMode.FACE_TRACKING_9_16,
                        camera_crop=active_crop_box,
                        camera_2_crop=None,
                        gameplay_crop=None,
                        pip_position=pip_pos,
                        webcam_relocated=False,
                        primary_lock_ratio=lock_ratio,
                    )
            if no_face_beh == NoFaceBehavior.LETTERBOX_BLUR:
                return SceneCropDecision(
                    layout_mode=LayoutMode.IRL_LETTERBOX_BLUR,
                    camera_crop=active_crop_box,
                    camera_2_crop=None,
                    gameplay_crop=None,
                    pip_position=pip_pos,
                    webcam_relocated=False,
                    primary_lock_ratio=lock_ratio,
                )
        resolved_layout = LayoutMode.SPLIT_SCREEN_PRESET if base_layout == LayoutMode.AUTO_ADAPTIVE else base_layout
        if resolved_layout in (LayoutMode.SPLIT_SCREEN_PRESET, LayoutMode.PIP_OVERLAY) and base_cam is None:
            resolved_layout = LayoutMode.FACE_TRACKING_9_16 if base_layout == LayoutMode.AUTO_ADAPTIVE else resolved_layout
        return SceneCropDecision(
            layout_mode=resolved_layout,
            camera_crop=base_cam,
            camera_2_crop=base_cam2,
            gameplay_crop=base_gp,
            pip_position=pip_pos,
            webcam_relocated=False,
            primary_lock_ratio=lock_ratio,
        )

    med_cx = float(np.median([f.cx for f in primary_faces]))
    med_cy = float(np.median([f.cy for f in primary_faces]))
    med_area = float(np.median([f.area for f in primary_faces]))
    med_face = min(primary_faces, key=lambda f: (f.cx - med_cx) ** 2 + (f.cy - med_cy) ** 2)
    in_webcam_overlay = any(getattr(f, "is_webcam_box", False) for f in primary_faces) or any(
        wb.contains_point(med_cx, med_cy, margin=0.05) for wb in webcam_boxes
    )

    # Case D: Dual-cam collab detection
    if base_layout in (LayoutMode.DUAL_CAM_SPLIT, LayoutMode.AUTO_ADAPTIVE) and (
        base_layout == LayoutMode.DUAL_CAM_SPLIT or scene_adaptive
    ):
        clusters = _find_two_persistent_clusters(filtered_faces_per_frame)
        if base_layout == LayoutMode.DUAL_CAM_SPLIT and len(clusters) >= 2:
            if base_cam is not None and base_cam2 is not None:
                c1, c2 = base_cam, base_cam2
            else:
                distinct_pair = None
                for i_c in range(len(clusters)):
                    for j_c in range(i_c + 1, len(clusters)):
                        if _are_distinct_cooccurring_participants(
                            clusters[i_c], clusters[j_c], total_face_frames=total_face_frames, min_co_ratio=0.45
                        ):
                            pair_sorted = sorted((clusters[i_c], clusters[j_c]), key=lambda p: p["cx"])
                            distinct_pair = pair_sorted
                            break
                    if distinct_pair is not None:
                        break
                if distinct_pair is not None:
                    if base_cam is None and base_cam2 is None:
                        env1 = (
                            min(f.x1 for f in distinct_pair[0]["faces"]),
                            min(f.y1 for f in distinct_pair[0]["faces"]),
                            max(f.x2 for f in distinct_pair[0]["faces"]),
                            max(f.y2 for f in distinct_pair[0]["faces"]),
                        )
                        env2 = (
                            min(f.x1 for f in distinct_pair[1]["faces"]),
                            min(f.y1 for f in distinct_pair[1]["faces"]),
                            max(f.x2 for f in distinct_pair[1]["faces"]),
                            max(f.y2 for f in distinct_pair[1]["faces"]),
                        )
                        c1, c2, _, _ = compute_dual_cam_viewports(
                            frames_rgb or (),
                            _median_cluster_face(distinct_pair[0]),
                            _median_cluster_face(distinct_pair[1]),
                            source_width,
                            source_height,
                            face1_envelope=env1,
                            face2_envelope=env2,
                        )
                    else:
                        c1 = base_cam or _box_from_face_or_webcam(
                            _median_cluster_face(distinct_pair[0]), webcam_boxes, source_width, source_height
                        )
                        c2 = base_cam2 or _box_from_face_or_webcam(
                            _median_cluster_face(distinct_pair[1]), webcam_boxes, source_width, source_height
                        )
                    if _crop_intersection_ratio(c1, c2) <= 0.35:
                        resolved_gp = base_gp
                        if auto_relocate and base_gp is not None:
                            cams_to_avoid = [c1, c2] + [wb.to_crop_box(source_width, source_height) for wb in webcam_boxes]
                            resolved_gp = _relocate_gameplay_away_from_cams(
                                cams_to_avoid, base_gp, source_width, source_height
                            )
                        return SceneCropDecision(
                            layout_mode=LayoutMode.DUAL_CAM_SPLIT,
                            camera_crop=c1,
                            camera_2_crop=c2,
                            gameplay_crop=resolved_gp,
                            pip_position=pip_pos,
                            webcam_relocated=False,
                            primary_lock_ratio=lock_ratio,
                            cam1_track_ids=tuple(distinct_pair[0].get("track_ids", ())),
                            cam2_track_ids=tuple(distinct_pair[1].get("track_ids", ())),
                        )
        if base_layout == LayoutMode.AUTO_ADAPTIVE and len(clusters) >= 2:
            if multi_cam == MultiCamBehavior.WIDE_LETTERBOX and len(sep_clusters) >= 2:
                return SceneCropDecision(
                    layout_mode=LayoutMode.IRL_LETTERBOX_BLUR,
                    camera_crop=None,
                    gameplay_crop=None,
                    pip_position=pip_pos,
                    webcam_relocated=False,
                    primary_lock_ratio=lock_ratio,
                )
            # Auto-switch when 2 separate persistent corner webcams exist (or any 2 separated faces under AUTO_SPLIT)
            wc_clusters = sorted([c for c in clusters if c["wc_hits"] >= 1], key=lambda p: p["cx"])
            if (
                multi_cam != MultiCamBehavior.LOCK_PRIMARY
                and len(wc_clusters) >= 2
                and len(webcam_boxes) >= 2
                and _are_distinct_cooccurring_participants(
                    wc_clusters[0], wc_clusters[1], total_face_frames=total_face_frames, min_co_ratio=0.45
                )
            ):
                env1 = (
                    min(f.x1 for f in wc_clusters[0]["faces"]),
                    min(f.y1 for f in wc_clusters[0]["faces"]),
                    max(f.x2 for f in wc_clusters[0]["faces"]),
                    max(f.y2 for f in wc_clusters[0]["faces"]),
                )
                env2 = (
                    min(f.x1 for f in wc_clusters[1]["faces"]),
                    min(f.y1 for f in wc_clusters[1]["faces"]),
                    max(f.x2 for f in wc_clusters[1]["faces"]),
                    max(f.y2 for f in wc_clusters[1]["faces"]),
                )
                c1, c2_auto, _, _ = compute_dual_cam_viewports(
                    frames_rgb or (),
                    _median_cluster_face(wc_clusters[0]),
                    _median_cluster_face(wc_clusters[1]),
                    source_width,
                    source_height,
                    face1_envelope=env1,
                    face2_envelope=env2,
                )
                if c2_auto is not None and _crop_intersection_ratio(c1, c2_auto) <= 0.35:
                    gp = _relocate_gameplay_away_from_cams([c1, c2_auto], base_gp, source_width, source_height)
                    return SceneCropDecision(
                        layout_mode=LayoutMode.DUAL_CAM_SPLIT,
                        camera_crop=c1,
                        camera_2_crop=c2_auto,
                        gameplay_crop=gp,
                        pip_position=pip_pos,
                        webcam_relocated=True,
                        primary_lock_ratio=lock_ratio,
                        cam1_track_ids=tuple(wc_clusters[0].get("track_ids", ())),
                        cam2_track_ids=tuple(wc_clusters[1].get("track_ids", ())),
                    )
            if multi_cam == MultiCamBehavior.AUTO_SPLIT and len(sep_participants) >= 2:
                if len(sep_participants) >= 3 and len(webcam_boxes) < 2 and base_gp is None:
                    by_act = sorted(sep_participants, key=lambda p: p.get("mean_activity", 0.0), reverse=True)
                    top_act = float(by_act[0].get("mean_activity", 0.0))
                    sec_act = float(by_act[1].get("mean_activity", 0.0))
                    if top_act >= 0.25 and sec_act < 0.35 * top_act:
                        return SceneCropDecision(
                            layout_mode=LayoutMode.FACE_TRACKING_9_16,
                            camera_crop=active_crop_box,
                            gameplay_crop=None,
                            pip_position=pip_pos,
                            webcam_relocated=False,
                            primary_lock_ratio=lock_ratio,
                            focus_track_ids=tuple(by_act[0].get("track_ids", ())),
                        )
                    return SceneCropDecision(
                        layout_mode=LayoutMode.IRL_LETTERBOX_BLUR,
                        camera_crop=None,
                        gameplay_crop=None,
                        pip_position=pip_pos,
                        webcam_relocated=False,
                        primary_lock_ratio=lock_ratio,
                    )
                env1 = (
                    min(f.x1 for f in sep_clusters[0]["faces"]),
                    min(f.y1 for f in sep_clusters[0]["faces"]),
                    max(f.x2 for f in sep_clusters[0]["faces"]),
                    max(f.y2 for f in sep_clusters[0]["faces"]),
                )
                env2 = (
                    min(f.x1 for f in sep_clusters[1]["faces"]),
                    min(f.y1 for f in sep_clusters[1]["faces"]),
                    max(f.x2 for f in sep_clusters[1]["faces"]),
                    max(f.y2 for f in sep_clusters[1]["faces"]),
                )
                c1, c2_split, _, _ = compute_dual_cam_viewports(
                    frames_rgb or (),
                    _median_cluster_face(sep_clusters[0]),
                    _median_cluster_face(sep_clusters[1]),
                    source_width,
                    source_height,
                    face1_envelope=env1,
                    face2_envelope=env2,
                )
                if _crop_intersection_ratio(c1, c2_split) <= 0.35:
                    gp_split = (
                        _relocate_gameplay_away_from_cams([c1, c2_split], base_gp, source_width, source_height)
                        if (len(webcam_boxes) >= 2 or base_gp is not None)
                        else None
                    )
                    return SceneCropDecision(
                        layout_mode=LayoutMode.DUAL_CAM_SPLIT,
                        camera_crop=c1,
                        camera_2_crop=c2_split,
                        gameplay_crop=gp_split,
                        pip_position=pip_pos,
                        webcam_relocated=True,
                        primary_lock_ratio=lock_ratio,
                        cam1_track_ids=tuple(sep_clusters[0].get("track_ids", ())),
                        cam2_track_ids=tuple(sep_clusters[1].get("track_ids", ())),
                    )

    # Case C: Full-cam / Just Chatting / Corner-Webcam switch
    if scene_adaptive and base_layout in (
        LayoutMode.SPLIT_SCREEN_PRESET,
        LayoutMode.AUTO_ADAPTIVE,
        LayoutMode.PIP_OVERLAY,
    ):
        is_corner_or_edge = (
            med_cx < 0.35 or med_cx > 0.65 or med_cy < 0.38 or med_cy > 0.62
        )
        has_multi_distinct = len(sep_participants) >= 2
        is_small_corner_cam = (
            not has_multi_distinct
            and active_w >= 0.72
            and is_corner_or_edge
            and (
                in_webcam_overlay
                or (
                    base_layout == LayoutMode.AUTO_ADAPTIVE
                    and auto_relocate
                    and med_face.width <= 0.12
                    and med_area <= 0.018
                )
            )
        )
        if base_layout == LayoutMode.AUTO_ADAPTIVE and is_small_corner_cam and base_cam is None:
            if frames_rgb:
                vp = detect_clean_panel_viewport(frames_rgb, med_face, (0.0, 0.0, 1.0, 1.0))
                relocated_cam = viewport_to_crop_box(vp, source_width, source_height)
                if relocated_cam.width > int(source_width * 0.55) or relocated_cam.height > int(source_height * 0.55):
                    relocated_cam = _box_from_face_or_webcam(med_face, webcam_boxes, source_width, source_height)
            else:
                relocated_cam = _box_from_face_or_webcam(med_face, webcam_boxes, source_width, source_height)
            relocated_gp = _relocate_gameplay_away_from_cams([relocated_cam], base_gp, source_width, source_height)
            return SceneCropDecision(
                layout_mode=LayoutMode.SPLIT_SCREEN_PRESET,
                camera_crop=relocated_cam,
                gameplay_crop=relocated_gp,
                pip_position=pip_pos,
                webcam_relocated=True,
                primary_lock_ratio=lock_ratio,
            )

        is_fullcam_pose = (not in_webcam_overlay) and (
            med_area >= 0.042 or (base_layout == LayoutMode.AUTO_ADAPTIVE and not webcam_boxes)
        )
        if is_fullcam_pose:
            return SceneCropDecision(
                layout_mode=LayoutMode.FACE_TRACKING_9_16,
                camera_crop=active_crop_box if base_layout == LayoutMode.AUTO_ADAPTIVE else None,
                gameplay_crop=None,
                pip_position=pip_pos,
                webcam_relocated=False,
                primary_lock_ratio=lock_ratio,
            )

    resolved_layout = LayoutMode.SPLIT_SCREEN_PRESET if base_layout == LayoutMode.AUTO_ADAPTIVE else base_layout

    if resolved_layout == LayoutMode.FACE_TRACKING_9_16:
        return SceneCropDecision(
            layout_mode=LayoutMode.FACE_TRACKING_9_16,
            camera_crop=None,
            gameplay_crop=None,
            pip_position=pip_pos,
            webcam_relocated=False,
            primary_lock_ratio=lock_ratio,
        )

    all_scene_cams = [wb.to_crop_box(source_width, source_height) for wb in webcam_boxes]

    # Case A: Check saved camera_crop on primary preset/override (or camera_2_crop in DUAL_CAM_SPLIT)
    if base_cam is not None and _crop_contains_point(base_cam, med_cx, med_cy, source_width, source_height, margin=0.15):
        resolved_gp = base_gp
        if resolved_layout == LayoutMode.SPLIT_SCREEN_PRESET and auto_relocate:
            cams_to_avoid = [base_cam] + all_scene_cams
            if resolved_gp is None or any(_crop_intersection_ratio(c, resolved_gp) > 0.0 for c in cams_to_avoid):
                resolved_gp = _relocate_gameplay_away_from_cams(
                    cams_to_avoid, base_gp, source_width, source_height
                )
        elif resolved_layout == LayoutMode.DUAL_CAM_SPLIT and auto_relocate and resolved_gp is not None:
            cams_to_avoid = [c for c in (base_cam, base_cam2) if c is not None] + all_scene_cams
            if any(_crop_intersection_ratio(c, resolved_gp) > 0.0 for c in cams_to_avoid):
                resolved_gp = _relocate_gameplay_away_from_cams(
                    cams_to_avoid, base_gp, source_width, source_height
                )
        return SceneCropDecision(
            layout_mode=resolved_layout,
            camera_crop=base_cam,
            camera_2_crop=base_cam2,
            gameplay_crop=resolved_gp,
            pip_position=pip_pos,
            webcam_relocated=False,
            primary_lock_ratio=lock_ratio,
        )

    if (
        resolved_layout == LayoutMode.DUAL_CAM_SPLIT
        and base_cam2 is not None
        and _crop_contains_point(base_cam2, med_cx, med_cy, source_width, source_height, margin=0.15)
    ):
        resolved_gp = base_gp
        if auto_relocate and resolved_gp is not None:
            cams_to_avoid = [c for c in (base_cam, base_cam2) if c is not None] + all_scene_cams
            if any(_crop_intersection_ratio(c, resolved_gp) > 0.0 for c in cams_to_avoid):
                resolved_gp = _relocate_gameplay_away_from_cams(
                    cams_to_avoid, base_gp, source_width, source_height
                )
        return SceneCropDecision(
            layout_mode=resolved_layout,
            camera_crop=base_cam,
            camera_2_crop=base_cam2,
            gameplay_crop=resolved_gp,
            pip_position=pip_pos,
            webcam_relocated=False,
            primary_lock_ratio=lock_ratio,
        )

    # Check configured preset CameraZones for known alternate OBS scenes
    for zone in preset.camera_zones:
        if zone.camera_crop is not None and _crop_contains_point(
            zone.camera_crop, med_cx, med_cy, source_width, source_height, margin=0.15
        ):
            zone_layout = (
                LayoutMode.SPLIT_SCREEN_PRESET
                if zone.layout_mode == LayoutMode.AUTO_ADAPTIVE
                else zone.layout_mode
            )
            zone_gp = zone.gameplay_crop or base_gp
            if zone_layout == LayoutMode.SPLIT_SCREEN_PRESET and zone.gameplay_crop is None:
                zone_gp = _relocate_gameplay_away_from_cams(
                    [zone.camera_crop] + all_scene_cams, base_gp, source_width, source_height
                )
            return SceneCropDecision(
                layout_mode=zone_layout,
                camera_crop=zone.camera_crop,
                camera_2_crop=zone.camera_2_crop or base_cam2,
                gameplay_crop=zone_gp,
                pip_position=pip_pos,
                webcam_relocated=True,
                primary_lock_ratio=lock_ratio,
                matched_zone_id=zone.zone_id,
            )

    # Case B: Auto-relocate webcam box if moved mid-stream (or if preset has no fixed camera_crop)
    if auto_relocate and (base_cam is not None or resolved_layout in (LayoutMode.PIP_OVERLAY, LayoutMode.SPLIT_SCREEN_PRESET)):
        relocated_cam = _box_from_face_or_webcam(
            med_face,
            webcam_boxes,
            source_width,
            source_height,
            template_crop=base_cam,
        )
        if (
            resolved_layout == LayoutMode.DUAL_CAM_SPLIT
            and base_cam2 is not None
            and _crop_intersection_ratio(relocated_cam, base_cam2) > 0.35
        ):
            return SceneCropDecision(
                layout_mode=resolved_layout,
                camera_crop=base_cam,
                camera_2_crop=base_cam2,
                gameplay_crop=base_gp,
                pip_position=pip_pos,
                webcam_relocated=False,
                primary_lock_ratio=lock_ratio,
            )
        relocated_gp = base_gp
        if resolved_layout == LayoutMode.SPLIT_SCREEN_PRESET:
            relocated_gp = _relocate_gameplay_away_from_cams(
                [relocated_cam] + all_scene_cams, base_gp, source_width, source_height
            )
        elif resolved_layout == LayoutMode.DUAL_CAM_SPLIT and relocated_gp is not None:
            cams_to_avoid = [c for c in (relocated_cam, base_cam2) if c is not None] + all_scene_cams
            relocated_gp = _relocate_gameplay_away_from_cams(
                cams_to_avoid, base_gp, source_width, source_height
            )
        auto_pip = pip_pos
        if resolved_layout == LayoutMode.PIP_OVERLAY:
            auto_pip = "top_left" if med_cx < 0.42 else ("top_right" if med_cx > 0.58 else pip_pos)
        return SceneCropDecision(
            layout_mode=resolved_layout,
            camera_crop=relocated_cam,
            camera_2_crop=base_cam2,
            gameplay_crop=relocated_gp,
            pip_position=auto_pip,
            webcam_relocated=(base_cam is not None),
            primary_lock_ratio=lock_ratio,
        )

    return SceneCropDecision(
        layout_mode=resolved_layout,
        camera_crop=base_cam,
        camera_2_crop=base_cam2,
        gameplay_crop=base_gp,
        pip_position=pip_pos,
        webcam_relocated=False,
        primary_lock_ratio=lock_ratio,
    )


def plan_hybrid_multicam_segments(
    sampled_faces: Sequence[Tuple[float, Sequence[Any]]],
    seg_duration: float,
    webcam_boxes: Sequence[WebcamOverlayBox],
    source_width: int,
    source_height: int,
    preset: CreatorPreset,
    words: Optional[Sequence[Any]] = None,
    vad_intervals: Optional[Sequence[Tuple[float, float]]] = None,
    monologue_min_s: float = 4.0,
    min_segment_s: float = 2.0,
    frames_rgb: Optional[Sequence[np.ndarray]] = None,
) -> List[Tuple[float, float, SceneCropDecision]]:
    """Hybrid Multi-Camera Director for podcasts/collabs under AUTO_SPLIT + scene_adaptive_layout.

    Dynamically alternates between:
      - ``FACE_TRACKING_9_16`` during prolonged monologues (>= ``monologue_min_s``),
      - ``DUAL_CAM_SPLIT`` (50/50) during 2-person dialogue / simultaneous reactions,
      - ``IRL_LETTERBOX_BLUR`` during 3+ person simultaneous reactions without an isolated speaker,
    enforcing a minimum segment duration of ``min_segment_s`` (>= 2.0s) and Whisper turn-aligned cuts.
    """
    dur = float(seg_duration)
    if dur < float(min_segment_s) or not sampled_faces:
        return []
    if not preset.scene_adaptive_layout:
        return []
    if getattr(preset, "multi_cam_behavior", MultiCamBehavior.HARD_CUT_SPEAKER) != MultiCamBehavior.AUTO_SPLIT:
        return []
    if preset.layout_mode not in (LayoutMode.AUTO_ADAPTIVE, LayoutMode.IRL_ADAPTIVE):
        return []
    if len(webcam_boxes) >= 2 or preset.gameplay_crop is not None:
        return []

    faces_only = [_filter_real_faces(fs) for _, fs in sampled_faces]
    sep_parts = _find_separated_participants(
        faces_only,
        min_dx=0.18,
        min_dist=0.22,
        min_presence_ratio=0.25,
        require_cooccurrence=True,
        min_co_ratio=0.25,
    )
    if len(sep_parts) < 2:
        return []

    # Map every FaceBox (by id) -> participant index
    face_to_pid: dict[int, int] = {}
    for pid, part in enumerate(sep_parts):
        for f in part["faces"]:
            face_to_pid[id(f)] = pid

    # Build evaluation windows (Whisper speech turns when available, else 0.5s grid)
    turn_boundaries: List[float] = []
    raw_windows: List[Tuple[float, float]] = []
    if words:
        from src.analyzers.face_tracker import segment_speech_turns

        turns = segment_speech_turns(
            words, pause_threshold_s=0.25, min_timestamp=0.0, max_timestamp=dur
        )
        if turns:
            cursor = 0.0
            for ts_s, ts_e in turns:
                if ts_s > cursor + 0.35:
                    raw_windows.append((cursor, ts_s))
                raw_windows.append((max(cursor, ts_s), min(dur, ts_e)))
                cursor = min(dur, ts_e)
                turn_boundaries.append(cursor)
            if cursor < dur - 0.35:
                raw_windows.append((cursor, dur))
            elif raw_windows:
                raw_windows[-1] = (raw_windows[-1][0], dur)

    if not raw_windows:
        step = 0.5
        t_cur = 0.0
        while t_cur < dur - 1e-4:
            t_nxt = min(dur, round(t_cur + step, 3))
            if (dur - t_nxt) < 0.25:
                t_nxt = dur
            raw_windows.append((round(t_cur, 3), t_nxt))
            t_cur = t_nxt

    if not raw_windows:
        return []

    def _vad_on(t: float) -> bool:
        if not vad_intervals:
            return True
        return any((float(vs) - 0.15) <= t <= (float(ve) + 0.15) for vs, ve in vad_intervals)

    # Classify each window into ("mono", (pid,)) | ("solo_shot", (pid,)) | ("dual", (p1, p2)) | ("wide", ())
    win_states: List[Tuple[float, float, Tuple[str, Tuple[int, ...]]]] = []
    for ws, we in raw_windows:
        if (we - ws) <= 0.02:
            continue
        win_frames = [
            (float(t), _filter_real_faces(fs))
            for t, fs in sampled_faces
            if (ws - 0.05) <= float(t) <= (we + 0.05)
        ]
        if not win_frames:
            closest = min(sampled_faces, key=lambda item: abs(float(item[0]) - 0.5 * (ws + we)))
            win_frames = [(float(closest[0]), _filter_real_faces(closest[1]))]

        pid_acts: dict[int, List[float]] = {}
        dual_frames = 0
        zero_frames = 0
        solo_other_frames = 0
        for t_f, fs in win_frames:
            voiced = _vad_on(t_f)
            present_pids = {face_to_pid[id(f)] for f in fs if id(f) in face_to_pid}
            if not fs:
                zero_frames += 1
            elif not present_pids:
                solo_other_frames += 1
            elif len(present_pids) >= 2:
                dual_frames += 1
            for f in fs:
                pid = face_to_pid.get(id(f))
                if pid is None:
                    continue
                act = _face_activity_score(f)
                if not voiced:
                    act *= 0.25
                pid_acts.setdefault(pid, []).append(act)

        n_win = max(1, len(win_frames))
        if solo_other_frames >= 0.5 * n_win:
            win_states.append((ws, we, ("solo_shot", ())))
            continue
        if zero_frames > 0.5 * n_win or not pid_acts:
            win_states.append((ws, we, ("wide", ())))
            continue

        pid_means = {pid: float(np.mean(vals)) for pid, vals in pid_acts.items()}
        ranked = sorted(pid_means.items(), key=lambda kv: kv[1], reverse=True)
        n_vis = len(pid_means)
        leader_pid, leader_act = ranked[0]
        runner_act = ranked[1][1] if len(ranked) > 1 else 0.0
        active_3plus = sum(1 for _, act_v in ranked if act_v >= max(0.18, 0.35 * leader_act))

        if dual_frames < 0.50 * n_win:
            win_states.append((ws, we, ("solo_shot", (leader_pid,))))
        elif n_vis >= 3 and (leader_act < 0.18 or active_3plus >= 3):
            win_states.append((ws, we, ("wide", ())))
        elif leader_act >= 0.18 and (runner_act < 0.25 * leader_act or runner_act < 0.10):
            win_states.append((ws, we, ("mono", (leader_pid,))))
        else:
            if len(ranked) >= 2:
                pair = (ranked[0][0], ranked[1][0])
            else:
                other = next((i for i in range(len(sep_parts)) if i != leader_pid), 0)
                pair = (leader_pid, other)
            # Keep left-to-right consistent ordering in Dual-Cam
            pair_sorted = tuple(sorted(pair, key=lambda p: sep_parts[p]["cx"]))
            win_states.append((ws, we, ("dual", pair_sorted)))

    if not win_states:
        return []

    def _merge_adjacent(
        items: List[Tuple[float, float, Tuple[str, Tuple[int, ...]]]],
    ) -> List[Tuple[float, float, Tuple[str, Tuple[int, ...]]]]:
        out: List[Tuple[float, float, Tuple[str, Tuple[int, ...]]]] = []
        for s, e, st in items:
            if out and out[-1][2] == st:
                out[-1] = (out[-1][0], e, st)
            else:
                out.append((s, e, st))
        return out

    merged = _merge_adjacent(win_states)

    # Demote monologues (2+ visible faces) shorter than monologue_min_s into Dual-Cam; NEVER demote solo_shot!
    demoted: List[Tuple[float, float, Tuple[str, Tuple[int, ...]]]] = []
    default_pair = tuple(sorted((0, 1), key=lambda p: sep_parts[p]["cx"]))
    for s, e, (kind, pids) in merged:
        if kind == "mono" and (e - s) < float(monologue_min_s):
            if len(sep_parts) >= 3:
                span_pids = {
                    face_to_pid[id(f)]
                    for t_f, fs in sampled_faces
                    if (s - 0.05) <= float(t_f) <= (e + 0.05)
                    for f in fs
                    if id(f) in face_to_pid
                }
                if len(span_pids) >= 3:
                    demoted.append((s, e, ("wide", ())))
                    continue
            demoted.append((s, e, ("dual", default_pair)))
        else:
            demoted.append((s, e, (kind, pids)))
    merged = _merge_adjacent(demoted)

    # Enforce minimum segment duration (>= min_segment_s for dual/mono/wide, >= 0.80s for solo_shot)
    min_seg = float(min_segment_s)
    solo_min_seg = min(min_seg, 0.80)
    changed = True
    while changed and len(merged) > 1:
        changed = False
        for i, (s, e, st) in enumerate(merged):
            req_dur = solo_min_seg if st[0] == "solo_shot" else min_seg
            if (e - s) < req_dur:
                if 0 < i < len(merged) - 1 and merged[i - 1][2] == merged[i + 1][2]:
                    # Absorb brief island A -> short B -> A
                    merged[i - 1 : i + 2] = [(merged[i - 1][0], merged[i + 1][1], merged[i - 1][2])]
                elif i == 0:
                    merged[0:2] = [(s, merged[1][1], merged[1][2])]
                elif i == len(merged) - 1:
                    merged[-2:] = [(merged[-2][0], e, merged[-2][2])]
                else:
                    prev_dur = merged[i - 1][1] - merged[i - 1][0]
                    next_dur = merged[i + 1][1] - merged[i + 1][0]
                    if prev_dur >= next_dur:
                        merged[i - 1 : i + 1] = [(merged[i - 1][0], e, merged[i - 1][2])]
                    else:
                        merged[i : i + 2] = [(s, merged[i + 1][1], merged[i + 1][2])]
                merged = _merge_adjacent(merged)
                changed = True
                break

    # Snap interior boundaries to nearby Whisper turn boundaries while keeping >= min_segment_s
    if turn_boundaries and len(merged) > 1:
        for i in range(len(merged) - 1):
            cur_s, cur_e, cur_st = merged[i]
            nxt_s, nxt_e, nxt_st = merged[i + 1]
            cands = [tb for tb in turn_boundaries if abs(tb - cur_e) <= 0.45]
            if cands:
                best_tb = min(cands, key=lambda tb: abs(tb - cur_e))
                if (best_tb - cur_s) >= min_seg and (nxt_e - best_tb) >= min_seg:
                    merged[i] = (cur_s, round(best_tb, 3), cur_st)
                    merged[i + 1] = (round(best_tb, 3), nxt_e, nxt_st)

    # Materialize SceneCropDecision per segment
    pip_pos = preset.pip_position
    decisions: List[Tuple[float, float, SceneCropDecision]] = []
    for s, e, (kind, pids) in merged:
        if kind in ("mono", "solo_shot"):
            focus_ids = tuple(sep_parts[pids[0]].get("track_ids", ())) if pids else ()
            decisions.append((
                round(s, 3),
                round(e, 3),
                SceneCropDecision(
                    layout_mode=LayoutMode.FACE_TRACKING_9_16,
                    camera_crop=None,
                    gameplay_crop=None,
                    pip_position=pip_pos,
                    webcam_relocated=False,
                    primary_lock_ratio=0.0,
                    focus_track_ids=focus_ids,
                ),
            ))
        elif kind == "wide":
            decisions.append((
                round(s, 3),
                round(e, 3),
                SceneCropDecision(
                    layout_mode=LayoutMode.IRL_LETTERBOX_BLUR,
                    camera_crop=None,
                    gameplay_crop=None,
                    pip_position=pip_pos,
                    webcam_relocated=False,
                    primary_lock_ratio=0.0,
                ),
            ))
        else:
            p1, p2 = pids if len(pids) >= 2 else (0, 1)
            part1 = sep_parts[p1]
            part2 = sep_parts[p2]
            env1 = (
                min(f.x1 for f in part1["faces"]),
                min(f.y1 for f in part1["faces"]),
                max(f.x2 for f in part1["faces"]),
                max(f.y2 for f in part1["faces"]),
            )
            env2 = (
                min(f.x1 for f in part2["faces"]),
                min(f.y1 for f in part2["faces"]),
                max(f.x2 for f in part2["faces"]),
                max(f.y2 for f in part2["faces"]),
            )
            c1, c2, _, _ = compute_dual_cam_viewports(
                frames_rgb or (),
                _median_cluster_face(part1),
                _median_cluster_face(part2),
                source_width,
                source_height,
                face1_envelope=env1,
                face2_envelope=env2,
            )
            if _crop_intersection_ratio(c1, c2) > 0.35:
                decisions.append((
                    round(s, 3),
                    round(e, 3),
                    SceneCropDecision(
                        layout_mode=LayoutMode.IRL_LETTERBOX_BLUR,
                        camera_crop=None,
                        gameplay_crop=None,
                        pip_position=pip_pos,
                        webcam_relocated=False,
                        primary_lock_ratio=0.0,
                    ),
                ))
            else:
                decisions.append((
                    round(s, 3),
                    round(e, 3),
                    SceneCropDecision(
                        layout_mode=LayoutMode.DUAL_CAM_SPLIT,
                        camera_crop=c1,
                        camera_2_crop=c2,
                        gameplay_crop=None,
                        pip_position=pip_pos,
                        webcam_relocated=True,
                        primary_lock_ratio=0.0,
                        cam1_track_ids=tuple(part1.get("track_ids", ())),
                        cam2_track_ids=tuple(part2.get("track_ids", ())),
                    ),
                ))

    return decisions
