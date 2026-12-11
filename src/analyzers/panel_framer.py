"""Pure-NumPy clean-viewport & cinematic portrait framing for Auto Director v2.

Detects outer/internal black pillarboxes & letterboxes, strips static colored
overlay borders (e.g. StreamYard/OBS frames), computes strictly disjoint
dual-cam sandboxes, and inscribes aspect-exact portrait crops around faces.
"""

from __future__ import annotations

import math
from typing import Any, List, Optional, Sequence, Tuple

import numpy as np

from src.core.models import CropBox, clamp_even_crop

NormalizedRect = Tuple[float, float, float, float]


def _ceil_even(val: float) -> int:
    return max(2, int(math.ceil(float(val) / 2.0)) * 2)


def _clamp_even_in_range(val: int, lo: int, hi: int) -> int:
    if hi < lo:
        return max(2, lo - (lo % 2))
    v = max(lo, min(hi, int(val)))
    v -= v % 2
    if v < lo:
        v = lo + (lo % 2)
    return max(2, min(hi, v))


def _downsample_rgb_grid(frame_rgb: np.ndarray, out_w: int = 320, out_h: int = 180) -> np.ndarray:
    """Fast pure-NumPy RGB downsample to <= (out_w, out_h) uint8."""
    arr = np.asarray(frame_rgb)
    if arr.ndim == 2:
        arr = np.repeat(arr[:, :, None], 3, axis=2)
    elif arr.ndim == 3 and arr.shape[2] > 3:
        arr = arr[:, :, :3]
    elif arr.ndim != 3 or arr.shape[2] < 3:
        return np.zeros((out_h, out_w, 3), dtype=np.uint8)

    h, w = arr.shape[:2]
    if h <= 0 or w <= 0:
        return np.zeros((out_h, out_w, 3), dtype=np.uint8)
    if h <= out_h and w <= out_w:
        return arr.astype(np.uint8, copy=False)

    yi = np.linspace(0, max(0, h - 1), out_h).astype(np.int32)
    xi = np.linspace(0, max(0, w - 1), out_w).astype(np.int32)
    return arr[yi[:, None], xi[None, :]].astype(np.uint8, copy=False)


def _face_coords(face_box: Any) -> Tuple[float, float, float, float, float, float]:
    """Extract (x1, y1, x2, y2, cx, cy) in [0, 1] from FaceBox or dict/tuple."""
    if isinstance(face_box, (tuple, list)) and len(face_box) >= 4:
        x1, y1, x2, y2 = float(face_box[0]), float(face_box[1]), float(face_box[2]), float(face_box[3])
    elif isinstance(face_box, dict):
        x1 = float(face_box.get("x1", 0.35))
        y1 = float(face_box.get("y1", 0.20))
        x2 = float(face_box.get("x2", 0.65))
        y2 = float(face_box.get("y2", 0.70))
    else:
        x1 = float(getattr(face_box, "x1", 0.35))
        y1 = float(getattr(face_box, "y1", 0.20))
        x2 = float(getattr(face_box, "x2", 0.65))
        y2 = float(getattr(face_box, "y2", 0.70))
    x1 = max(0.0, min(1.0, x1))
    y1 = max(0.0, min(1.0, y1))
    x2 = max(x1 + 1e-4, min(1.0, x2))
    y2 = max(y1 + 1e-4, min(1.0, y2))
    return x1, y1, x2, y2, 0.5 * (x1 + x2), 0.5 * (y1 + y2)


def _face_landmarks_eye_y_px(face_box: Any, source_h: int) -> float:
    x1, y1, x2, y2, _, _ = _face_coords(face_box)
    eye_y_px = (y1 + 0.38 * (y2 - y1)) * float(source_h)
    lms = getattr(face_box, "landmarks", None) if not isinstance(face_box, dict) else face_box.get("landmarks")
    if lms is not None and len(lms) >= 2:
        try:
            lm0_y = float(lms[0][1])
            lm1_y = float(lms[1][1])
            eye_y_norm = 0.5 * (lm0_y + lm1_y)
            if y1 <= eye_y_norm <= y2:
                eye_y_px = eye_y_norm * float(source_h)
        except (TypeError, ValueError, IndexError):
            pass
    return eye_y_px


def detect_outer_active_content(frame_rgb: np.ndarray) -> NormalizedRect:
    """Detect outer non-black/non-flat active content rectangle in [0, 1] coordinates."""
    if frame_rgb is None or getattr(frame_rgb, "ndim", 0) < 2:
        return (0.0, 0.0, 1.0, 1.0)
    arr = _downsample_rgb_grid(frame_rgb, out_w=320, out_h=180)
    h, w = arr.shape[:2]
    if h < 16 or w < 16:
        return (0.0, 0.0, 1.0, 1.0)

    arr_f = arr.astype(np.float32)
    y_luma = 0.299 * arr_f[:, :, 0] + 0.587 * arr_f[:, :, 1] + 0.114 * arr_f[:, :, 2]
    max_ch = arr.max(axis=2)

    def _is_dead_col(x: int) -> bool:
        if float(np.percentile(max_ch[:, x], 92)) < 22.0:
            return True
        if (
            float(np.median(y_luma[:, x])) < 30.0
            and float(np.std(y_luma[:, x])) < 4.0
            and float(np.ptp(arr[:, x], axis=0).max()) < 14
        ):
            return True
        return False

    left = 0
    while left < w - 1 and _is_dead_col(left):
        left += 1
    right = w
    while right > left + 1 and _is_dead_col(right - 1):
        right -= 1

    if left > 0:
        left = min(w - 2, left + 1)
    if right < w:
        right = max(left + 2, right - 1)

    if (right - left) < int(round(0.22 * w)):
        left, right = 0, w

    def _is_dead_row(y: int) -> bool:
        sl_max = max_ch[y, left:right]
        sl_y = y_luma[y, left:right]
        sl_rgb = arr[y, left:right]
        if float(np.percentile(sl_max, 92)) < 22.0:
            return True
        if (
            float(np.median(sl_y)) < 30.0
            and float(np.std(sl_y)) < 4.0
            and float(np.ptp(sl_rgb, axis=0).max()) < 14
        ):
            return True
        return False

    top = 0
    while top < h - 1 and _is_dead_row(top):
        top += 1
    bot = h
    while bot > top + 1 and _is_dead_row(bot - 1):
        bot -= 1

    if top > 0:
        top = min(h - 2, top + 1)
    if bot < h:
        bot = max(top + 2, bot - 1)

    if (bot - top) < int(round(0.35 * h)):
        top, bot = 0, h

    return (
        round(left / float(w), 4),
        round(top / float(h), 4),
        round(right / float(w), 4),
        round(bot / float(h), 4),
    )


def compute_dual_sandboxes(
    face1: Any,
    face2: Any,
    frames_rgb: Sequence[np.ndarray] = (),
) -> Tuple[NormalizedRect, NormalizedRect]:
    """Partition the 16:9 frame into two strictly disjoint sandboxes separating face1 and face2."""
    f1_x1, f1_y1, f1_x2, f1_y2, f1_cx, f1_cy = _face_coords(face1)
    f2_x1, f2_y1, f2_x2, f2_y2, f2_cx, f2_cy = _face_coords(face2)

    horizontal = abs(f1_cx - f2_cx) >= abs(f1_cy - f2_cy)

    med_rgb: Optional[np.ndarray] = None
    motion_map: Optional[np.ndarray] = None
    if frames_rgb:
        grids = [_downsample_rgb_grid(fr, out_w=320, out_h=180) for fr in frames_rgb[:16]]
        if grids:
            stack = np.stack(grids, axis=0).astype(np.float32)
            med_rgb = np.median(stack, axis=0)
            if stack.shape[0] >= 2:
                motion_map = np.mean(np.abs(np.diff(stack, axis=0)), axis=(0, 3))

    if horizontal:
        f1_is_left = f1_cx <= f2_cx
        if f1_is_left:
            lx1, ly1, lx2, ly2, lcx, _ = f1_x1, f1_y1, f1_x2, f1_y2, f1_cx, f1_cy
            rx1, ry1, rx2, ry2, rcx, _ = f2_x1, f2_y1, f2_x2, f2_y2, f2_cx, f2_cy
        else:
            lx1, ly1, lx2, ly2, lcx, _ = f2_x1, f2_y1, f2_x2, f2_y2, f2_cx, f2_cy
            rx1, ry1, rx2, ry2, rcx, _ = f1_x1, f1_y1, f1_x2, f1_y2, f1_cx, f1_cy

        x_lo = max(lx2 + 0.015, lcx + 0.05)
        x_hi = min(rx1 - 0.015, rcx - 0.05)
        mid_cx = 0.5 * (lcx + rcx)
        mid_edge = 0.5 * (lx2 + rx1)

        if x_lo >= x_hi:
            seam_x = max(0.05, min(0.95, mid_cx))
        else:
            seam_x = max(x_lo, min(x_hi, mid_edge))
            if med_rgb is not None and (x_hi - x_lo) > 0.02:
                gh, gw = med_rgb.shape[:2]
                c_lo = max(1, min(gw - 2, int(round(x_lo * gw))))
                c_hi = max(c_lo + 1, min(gw - 1, int(round(x_hi * gw))))
                med_y = 0.299 * med_rgb[:, :, 0] + 0.587 * med_rgb[:, :, 1] + 0.114 * med_rgb[:, :, 2]
                best_col = c_lo
                best_score = -1e9
                for col in range(c_lo, c_hi):
                    col_x = (col + 0.5) / float(gw)
                    luma_val = float(np.mean(med_y[:, col]))
                    dark_score = 1.0 - min(1.0, luma_val / 120.0)
                    unif_score = 1.0 - min(1.0, float(np.std(med_y[:, col])) / 35.0)
                    stat_score = (
                        1.0 - min(1.0, float(np.mean(motion_map[:, col])) / 8.0)
                        if motion_map is not None
                        else 0.5
                    )
                    prox_score = 1.0 - min(1.0, abs(col_x - mid_edge) / max(0.05, x_hi - x_lo))
                    sc = 0.35 * dark_score + 0.25 * unif_score + 0.25 * stat_score + 0.15 * prox_score
                    if sc > best_score:
                        best_score = sc
                        best_col = col
                seam_x = (best_col + 0.5) / float(gw)

        seam_x = round(max(0.05, min(0.95, seam_x)), 4)
        left_sb: NormalizedRect = (0.0, 0.0, seam_x, 1.0)
        right_sb: NormalizedRect = (seam_x, 0.0, 1.0, 1.0)
        return (left_sb, right_sb) if f1_is_left else (right_sb, left_sb)

    # Vertical stacked layout
    f1_is_top = f1_cy <= f2_cy
    if f1_is_top:
        _, ty1, _, ty2, _, tcy = f1_x1, f1_y1, f1_x2, f1_y2, f1_cx, f1_cy
        _, by1, _, by2, _, bcy = f2_x1, f2_y1, f2_x2, f2_y2, f2_cx, f2_cy
    else:
        _, ty1, _, ty2, _, tcy = f2_x1, f2_y1, f2_x2, f2_y2, f2_cx, f2_cy
        _, by1, _, by2, _, bcy = f1_x1, f1_y1, f1_x2, f1_y2, f1_cx, f1_cy

    y_lo = max(ty2 + 0.015, tcy + 0.05)
    y_hi = min(by1 - 0.015, bcy - 0.05)
    mid_cy = 0.5 * (tcy + bcy)
    mid_edge_y = 0.5 * (ty2 + by1)
    if y_lo >= y_hi:
        seam_y = max(0.05, min(0.95, mid_cy))
    else:
        seam_y = max(y_lo, min(y_hi, mid_edge_y))
        if med_rgb is not None and (y_hi - y_lo) > 0.02:
            gh, gw = med_rgb.shape[:2]
            r_lo = max(1, min(gh - 2, int(round(y_lo * gh))))
            r_hi = max(r_lo + 1, min(gh - 1, int(round(y_hi * gh))))
            med_y = 0.299 * med_rgb[:, :, 0] + 0.587 * med_rgb[:, :, 1] + 0.114 * med_rgb[:, :, 2]
            best_row = r_lo
            best_score = -1e9
            for row in range(r_lo, r_hi):
                row_y = (row + 0.5) / float(gh)
                luma_val = float(np.mean(med_y[row, :]))
                dark_score = 1.0 - min(1.0, luma_val / 120.0)
                unif_score = 1.0 - min(1.0, float(np.std(med_y[row, :])) / 35.0)
                stat_score = (
                    1.0 - min(1.0, float(np.mean(motion_map[row, :])) / 8.0)
                    if motion_map is not None
                    else 0.5
                )
                prox_score = 1.0 - min(1.0, abs(row_y - mid_edge_y) / max(0.05, y_hi - y_lo))
                sc = 0.35 * dark_score + 0.25 * unif_score + 0.25 * stat_score + 0.15 * prox_score
                if sc > best_score:
                    best_score = sc
                    best_row = row
            seam_y = (best_row + 0.5) / float(gh)

    seam_y = round(max(0.05, min(0.95, seam_y)), 4)
    top_sb: NormalizedRect = (0.0, 0.0, 1.0, seam_y)
    bot_sb: NormalizedRect = (0.0, seam_y, 1.0, 1.0)
    return (top_sb, bot_sb) if f1_is_top else (bot_sb, top_sb)


def detect_clean_panel_viewport(
    frames_rgb: Sequence[np.ndarray],
    face_box: Any,
    sandbox_norm: NormalizedRect = (0.0, 0.0, 1.0, 1.0),
    face_envelope_box: Optional[Any] = None,
) -> NormalizedRect:
    """Strip internal black pillarboxes/letterboxes and static overlay borders around a face."""
    sx1, sy1, sx2, sy2 = [max(0.0, min(1.0, float(v))) for v in sandbox_norm]
    if sx2 <= sx1 + 0.02 or sy2 <= sy1 + 0.02:
        return (sx1, sy1, sx2, sy2)
    if not frames_rgb:
        return (sx1, sy1, sx2, sy2)

    if len(frames_rgb) > 16:
        idxs = np.linspace(0, len(frames_rgb) - 1, 16).astype(int).tolist()
        chosen = [frames_rgb[i] for i in idxs]
    else:
        chosen = list(frames_rgb)

    grids = [_downsample_rgb_grid(fr, out_w=320, out_h=180) for fr in chosen]
    if not grids:
        return (sx1, sy1, sx2, sy2)

    stack = np.stack(grids, axis=0).astype(np.float32)  # (T, H, W, 3)
    t_cnt, h, w, _ = stack.shape
    med_rgb = np.median(stack, axis=0)
    med_y = 0.299 * med_rgb[:, :, 0] + 0.587 * med_rgb[:, :, 1] + 0.114 * med_rgb[:, :, 2]
    med_max = np.max(med_rgb, axis=2)
    med_sat = med_max - np.min(med_rgb, axis=2)

    edge_x = np.max(np.abs(np.diff(med_rgb, axis=1)), axis=2)  # (H, W-1)
    edge_y = np.max(np.abs(np.diff(med_rgb, axis=0)), axis=2)  # (H-1, W)
    motion = np.mean(np.abs(np.diff(stack, axis=0)), axis=(0, 3)) if t_cnt >= 2 else None

    sx1_i = max(0, min(w - 2, int(round(sx1 * w))))
    sy1_i = max(0, min(h - 2, int(round(sy1 * h))))
    sx2_i = max(sx1_i + 2, min(w, int(round(sx2 * w))))
    sy2_i = max(sy1_i + 2, min(h, int(round(sy2 * h))))

    fx1, fy1, fx2, fy2, _, _ = _face_coords(face_envelope_box if face_envelope_box is not None else face_box)
    fx1_i = max(sx1_i, min(sx2_i - 2, int(round(fx1 * w))))
    fx2_i = max(fx1_i + 2, min(sx2_i, int(round(fx2 * w))))
    fy1_i = max(sy1_i, min(sy2_i - 2, int(round(fy1 * h))))
    fy2_i = max(fy1_i + 2, min(sy2_i, int(round(fy2 * h))))

    fw_i = max(4, fx2_i - fx1_i)
    fh_i = max(4, fy2_i - fy1_i)

    by1 = max(sy1_i + 2, int(round(fy1_i - 0.30 * fh_i)))
    by2 = min(sy2_i - 2, int(round(fy2_i + 0.35 * fh_i)))
    if by2 <= by1 + 4:
        by1 = max(sy1_i, fy1_i)
        by2 = min(sy2_i, fy2_i)
    if by2 <= by1 + 2:
        return (sx1, sy1, sx2, sy2)

    def _is_black_bar_col(col: int) -> bool:
        return float(np.percentile(med_max[by1:by2, col], 88)) < 24.0

    def _is_frame_border_col(col: int, direction: int) -> bool:
        if col < sx1_i or col >= sx2_i - 1:
            return False
        if float(np.mean(edge_x[by1:by2, col] >= 26.0)) >= 0.70:
            # Guard against painted walls: require static outer region when motion is available
            if motion is not None:
                in_c = max(sx1_i, min(sx2_i - 1, col - direction * 3))
                out_c = max(sx1_i, min(sx2_i - 1, col + direction * 3))
                m_in = float(np.mean(motion[by1:by2, in_c]))
                m_out = float(np.mean(motion[by1:by2, out_c]))
                return m_out < 1.8 or m_out < 0.45 * max(0.5, m_in)
            return True

        # Thin solid saturated or bright white decorative border stripe
        col_rgb = med_rgb[by1:by2, col, :]
        col_std = float(np.max(np.std(col_rgb, axis=0)))
        if col_std < 14.0:
            sat_med = float(np.median(med_sat[by1:by2, col]))
            y_med = float(np.median(med_y[by1:by2, col]))
            if sat_med > 55.0 or y_med > 205.0:
                out_c = max(sx1_i, min(sx2_i - 1, col + direction * 4))
                in_c = max(sx1_i, min(sx2_i - 1, col - direction * 4))
                diff_out = float(np.mean(np.abs(med_rgb[by1:by2, out_c, :] - col_rgb)))
                diff_in = float(np.mean(np.abs(med_rgb[by1:by2, in_c, :] - col_rgb)))
                if diff_out >= 18.0 and diff_in >= 14.0:
                    if motion is not None and float(np.mean(motion[by1:by2, out_c])) >= 2.5:
                        return False
                    return True
        return False

    inset_x = max(3, int(round(0.014 * w)))
    min_dist_x = max(4, int(round(0.20 * fw_i)))
    start_l = max(sx1_i, int(round(fx1_i - max(3, 0.14 * fw_i))))
    start_r = min(sx2_i - 1, int(round(fx2_i + max(3, 0.14 * fw_i))))

    # Scan left outward from face
    vx1_i = sx1_i
    black_run = 0
    for c in range(start_l, sx1_i - 1, -1):
        if _is_black_bar_col(c):
            black_run += 1
            if black_run >= 3:
                vx1_i = max(vx1_i, min(fx1_i, c + black_run - 1 + 2))
                break
        else:
            black_run = 0
        if (fx1_i - c) >= min_dist_x and _is_frame_border_col(c, direction=-1):
            vx1_i = max(vx1_i, min(fx1_i, c + inset_x))
            break

    # Scan right outward from face
    vx2_i = sx2_i
    black_run = 0
    for c in range(start_r, sx2_i):
        if _is_black_bar_col(c):
            black_run += 1
            if black_run >= 3:
                vx2_i = min(vx2_i, max(fx2_i, c - black_run + 1 - 1))
                break
        else:
            black_run = 0
        if (c - fx2_i) >= min_dist_x and _is_frame_border_col(c, direction=1):
            vx2_i = min(vx2_i, max(fx2_i, c - inset_x + 1))
            break

    min_vw_i = max(int(round(fw_i * 1.15)), int(round(0.14 * w)))
    if (vx2_i - vx1_i) < min_vw_i or vx1_i > fx1_i or vx2_i < fx2_i:
        vx1_i, vx2_i = sx1_i, sx2_i

    # Top/Bottom outward scans across [vx1_i + 2 : vx2_i - 2]
    bx1 = min(vx2_i - 2, max(vx1_i, vx1_i + 2))
    bx2 = max(bx1 + 2, min(vx2_i, vx2_i - 2))

    def _is_black_bar_row(row: int) -> bool:
        return float(np.percentile(med_max[row, bx1:bx2], 88)) < 24.0

    def _is_frame_border_row(row: int, direction: int) -> bool:
        if row < sy1_i or row >= sy2_i - 1:
            return False
        if float(np.mean(edge_y[row, bx1:bx2] >= 26.0)) >= 0.70:
            if motion is not None:
                in_r = max(sy1_i, min(sy2_i - 1, row - direction * 3))
                out_r = max(sy1_i, min(sy2_i - 1, row + direction * 3))
                m_in = float(np.mean(motion[in_r, bx1:bx2]))
                m_out = float(np.mean(motion[out_r, bx1:bx2]))
                return m_out < 1.8 or m_out < 0.45 * max(0.5, m_in)
            return True

        row_rgb = med_rgb[row, bx1:bx2, :]
        row_std = float(np.max(np.std(row_rgb, axis=0)))
        if row_std < 14.0:
            sat_med = float(np.median(med_sat[row, bx1:bx2]))
            y_med = float(np.median(med_y[row, bx1:bx2]))
            if sat_med > 55.0 or y_med > 205.0:
                out_r = max(sy1_i, min(sy2_i - 1, row + direction * 4))
                in_r = max(sy1_i, min(sy2_i - 1, row - direction * 4))
                diff_out = float(np.mean(np.abs(med_rgb[out_r, bx1:bx2, :] - row_rgb)))
                diff_in = float(np.mean(np.abs(med_rgb[in_r, bx1:bx2, :] - row_rgb)))
                if diff_out >= 18.0 and diff_in >= 14.0:
                    if motion is not None and float(np.mean(motion[out_r, bx1:bx2])) >= 2.5:
                        return False
                    return True
        return False

    inset_y = max(2, int(round(0.015 * h)))
    min_dist_top = max(4, int(round(0.28 * fh_i)))
    min_dist_bot = max(4, int(round(0.16 * fh_i)))
    start_t = max(sy1_i, int(round(fy1_i - max(3, 0.25 * fh_i))))
    start_b = min(sy2_i - 1, int(round(fy2_i + max(3, 0.12 * fh_i))))
    head_safe_top = max(sy1_i, int(round(fy1_i - 0.20 * fh_i)))

    vy1_i = sy1_i
    black_run = 0
    for r in range(start_t, sy1_i - 1, -1):
        if _is_black_bar_row(r):
            black_run += 1
            if black_run >= 3:
                vy1_i = max(vy1_i, min(head_safe_top, r + black_run - 1 + 2))
                break
        else:
            black_run = 0
        if (fy1_i - r) >= min_dist_top and _is_frame_border_row(r, direction=-1):
            vy1_i = max(vy1_i, min(head_safe_top, r + inset_y))
            break

    vy2_i = sy2_i
    black_run = 0
    for r in range(start_b, sy2_i):
        if _is_black_bar_row(r):
            black_run += 1
            if black_run >= 3:
                vy2_i = min(vy2_i, max(fy2_i, r - black_run + 1 - 1))
                break
        else:
            black_run = 0
        if (r - fy2_i) >= min_dist_bot and _is_frame_border_row(r, direction=1):
            vy2_i = min(vy2_i, max(fy2_i, r - inset_y + 1))
            break

    min_vh_i = max(int(round(fh_i * 1.25)), int(round(0.18 * h)))
    if (vy2_i - vy1_i) < min_vh_i or vy1_i > fy1_i or vy2_i < fy2_i:
        vy1_i, vy2_i = sy1_i, sy2_i

    vx1 = max(sx1, min(sx2 - 0.02, vx1_i / float(w)))
    vy1 = max(sy1, min(sy2 - 0.02, vy1_i / float(h)))
    vx2 = min(sx2, max(vx1 + 0.02, vx2_i / float(w)))
    vy2 = min(sy2, max(vy1 + 0.02, vy2_i / float(h)))
    return (round(vx1, 4), round(vy1, 4), round(vx2, 4), round(vy2, 4))


def viewport_to_crop_box(
    viewport_norm: NormalizedRect,
    source_w: int,
    source_h: int,
) -> CropBox:
    """Convert normalized viewport [0, 1] into an even-aligned pixel CropBox."""
    vx1, vy1, vx2, vy2 = viewport_norm
    px1 = int(round(max(0.0, min(1.0, vx1)) * source_w))
    py1 = int(round(max(0.0, min(1.0, vy1)) * source_h))
    px2 = int(round(max(0.0, min(1.0, vx2)) * source_w))
    py2 = int(round(max(0.0, min(1.0, vy2)) * source_h))
    pw = max(64, px2 - px1)
    ph = max(64, py2 - py1)
    x, y, w, h = clamp_even_crop((px1, py1, pw, ph), source_w, source_h)
    return CropBox(x=x, y=y, width=w, height=h)


def compute_cinematic_portrait_crop(
    face_box: Any,
    viewport_norm: NormalizedRect,
    source_w: int,
    source_h: int,
    target_w: int,
    target_h: int,
    target_face_h_ratio: float = 0.40,
    max_upscale: float = 2.6,
    subtitle_safe_bottom_ratio: float = 0.0,
) -> Tuple[int, int, int, int]:
    """Compute an aspect-exact, quality-safe, even-aligned crop strictly inside viewport_norm."""
    vp_cb = viewport_to_crop_box(viewport_norm, source_w, source_h)
    vx, vy, vw, vh = vp_cb.x, vp_cb.y, vp_cb.width, vp_cb.height

    target_ar = float(target_w) / float(max(1, target_h))
    if (vw / float(max(1, vh))) >= target_ar:
        max_ch = vh - (vh % 2)
        max_cw = int(round(max_ch * target_ar))
        max_cw = min(vw - (vw % 2), max(2, max_cw - (max_cw % 2)))
    else:
        max_cw = vw - (vw % 2)
        max_ch = int(round(max_cw / target_ar))
        max_ch = min(vh - (vh % 2), max(2, max_ch - (max_ch % 2)))

    max_cw = max(2, max_cw)
    max_ch = max(2, max_ch)

    safe_upscale = max(1.0, float(max_upscale))
    min_cw = min(max_cw, _ceil_even(float(target_w) / safe_upscale))
    min_ch = min(max_ch, _ceil_even(float(target_h) / safe_upscale))

    fx1, fy1, fx2, fy2, fcx, _ = _face_coords(face_box)
    fh_norm = max(1e-4, fy2 - fy1)
    fh_px = max(1.0, fh_norm * float(source_h))

    if target_ar < 0.70:
        # Single 9:16: keep full viewport height unless distant wide shot
        if fh_norm < 0.14:
            desired_h = fh_px / 0.17
            ch = _clamp_even_in_range(int(round(desired_h)), min_ch, max_ch)
        else:
            ch = max_ch
    else:
        desired_h = fh_px / max(0.10, float(target_face_h_ratio))
        min_head_safe_h = min(max_ch, int(round(fh_px * 1.48)))
        eff_min_ch = min(max_ch, max(min_ch, min_head_safe_h))
        ch = _clamp_even_in_range(int(round(desired_h)), eff_min_ch, max_ch)

    cw = _clamp_even_in_range(int(round(float(ch) * target_ar)), min_cw, max_cw)
    ch = _clamp_even_in_range(int(round(float(cw) / target_ar)), min_ch, max_ch)
    cw = min(vw - (vw % 2), cw)
    ch = min(vh - (vh % 2), ch)
    cw = max(2, cw - (cw % 2))
    ch = max(2, ch - (ch % 2))

    raw_x = (fcx * float(source_w)) - (0.5 * float(cw))
    eye_y_px = _face_landmarks_eye_y_px(face_box, source_h)
    base_eye_ratio = 0.38 if target_ar >= 0.70 else 0.35
    sub_r = max(0.0, min(0.50, float(subtitle_safe_bottom_ratio)))
    usable_h = (1.0 - sub_r) * float(ch) if sub_r > 0.0 else float(ch)
    target_eye_y = (
        min(base_eye_ratio * float(ch), 0.42 * usable_h)
        if sub_r > 0.0
        else (base_eye_ratio * float(ch))
    )
    raw_y = eye_y_px - target_eye_y

    face_top_px = fy1 * float(source_h)
    face_bot_px = fy2 * float(source_h)
    head_top_px = face_top_px - 0.30 * fh_px
    chin_px = face_bot_px + 0.08 * fh_px
    min_headroom = max(0.05 * float(ch), 0.10 * fh_px)
    max_y_headroom = head_top_px - min_headroom
    bottom_limit_h = usable_h if sub_r > 0.0 else (0.94 * float(ch))
    min_y_chin = chin_px - bottom_limit_h
    if min_y_chin <= max_y_headroom:
        raw_y = max(min_y_chin, min(max_y_headroom, raw_y))
    else:
        raw_y = min(head_top_px, max(raw_y, min_y_chin))

    cx = max(vx, min(vx + max(0, vw - cw), int(round(raw_x))))
    cy = max(vy, min(vy + max(0, vh - ch), int(round(raw_y))))
    cx -= cx % 2
    cy -= cy % 2
    cx = max(vx, min(vx + max(0, vw - cw), cx))
    cy = max(vy, min(vy + max(0, vh - ch), cy))
    return (cx, cy, cw, ch)


def compute_dual_cam_viewports(
    frames_rgb: Sequence[np.ndarray],
    face1: Any,
    face2: Any,
    source_w: int,
    source_h: int,
    pane_w: int = 1080,
    pane_h: int = 960,
    face1_envelope: Optional[Any] = None,
    face2_envelope: Optional[Any] = None,
) -> Tuple[CropBox, CropBox, Tuple[int, int, int, int], Tuple[int, int, int, int]]:
    """Compute strictly disjoint clean bounds and initial portrait crops for 2 speakers."""
    sb1, sb2 = compute_dual_sandboxes(face1, face2, frames_rgb)
    vp1 = detect_clean_panel_viewport(frames_rgb, face1, sb1, face_envelope_box=face1_envelope)
    vp2 = detect_clean_panel_viewport(frames_rgb, face2, sb2, face_envelope_box=face2_envelope)

    bound1 = viewport_to_crop_box(vp1, source_w, source_h)
    bound2 = viewport_to_crop_box(vp2, source_w, source_h)

    init1 = compute_cinematic_portrait_crop(
        face1, vp1, source_w, source_h, target_w=pane_w, target_h=pane_h
    )
    init2 = compute_cinematic_portrait_crop(
        face2, vp2, source_w, source_h, target_w=pane_w, target_h=pane_h
    )
    return bound1, bound2, init1, init2
