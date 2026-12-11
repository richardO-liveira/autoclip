/**
 * Canvas 16:9 interactive Crop Studio + live 9:16 Preview with ASS Karaoke
 * simulation, 3x3 Rule-of-Thirds grid, magnetic snap and TikTok/Reels/Shorts Safe Zones.
 */

const SRC_W = 1920;
const SRC_H = 1080;
const OUT_W = 1080;
const OUT_H = 1920;
const SPLIT_CAM_H = 720;
const SPLIT_GP_H = 1200;
const MIN_BOX = 120;
const HANDLE_SIZE = 10;
const SNAP_THRESHOLD_SRC = 14;

const SAMPLE_KARAOKE_WORDS = [
  'ISSO',
  'MUDOU',
  'TUDO',
  'NA',
  'HORA',
  'EXATA',
  'DO',
  'CLIPE',
];

const SAFE_ZONES = {
  tiktok: {
    label: 'TikTok Safe Zone',
    topPx: 52,
    bottomPx: 108,
    rightPx: 54,
    rightTopPx: 168,
    rightBottomPx: 392,
    minSafeMarginV: 360,
  },
  reels: {
    label: 'Instagram Reels Safe Zone',
    topPx: 48,
    bottomPx: 112,
    rightPx: 50,
    rightTopPx: 204,
    rightBottomPx: 404,
    minSafeMarginV: 380,
  },
  shorts: {
    label: 'YouTube Shorts Safe Zone',
    topPx: 44,
    bottomPx: 98,
    rightPx: 52,
    rightTopPx: 192,
    rightBottomPx: 396,
    minSafeMarginV: 320,
  },
};

function clamp(v, min, max) {
  return Math.max(min, Math.min(max, v));
}

function evenInt(v, min, max) {
  const rounded = Math.round(v / 2) * 2;
  return clamp(rounded, min, max);
}

function parseAssOrCssColor(colorStr, fallback = 'rgba(0, 0, 0, 0.50)') {
  if (!colorStr || typeof colorStr !== 'string') return fallback;
  const trimmed = colorStr.trim();
  if (!trimmed) return fallback;
  if (/^(#|rgb\(|rgba\()/i.test(trimmed)) return trimmed;
  const clean = trimmed.replace(/^&[Hh]/, '');
  if (/^[0-9a-fA-F]{8}$/.test(clean)) {
    const aa = parseInt(clean.slice(0, 2), 16);
    const bb = parseInt(clean.slice(2, 4), 16);
    const gg = parseInt(clean.slice(4, 6), 16);
    const rr = parseInt(clean.slice(6, 8), 16);
    const alpha = Math.max(0, Math.min(1, 1 - aa / 255));
    return `rgba(${rr}, ${gg}, ${bb}, ${alpha.toFixed(3)})`;
  }
  if (/^[0-9a-fA-F]{6}$/.test(clean)) {
    const bb = parseInt(clean.slice(0, 2), 16);
    const gg = parseInt(clean.slice(2, 4), 16);
    const rr = parseInt(clean.slice(4, 6), 16);
    return `rgba(${rr}, ${gg}, ${bb}, 1)`;
  }
  return fallback;
}

function defaultBoxForTarget(target, layoutMode) {
  if (target === 'camera') {
    if (
      layoutMode === 'split_screen_preset' ||
      layoutMode === 'pip_overlay' ||
      layoutMode === 'dual_cam_split' ||
      layoutMode === 'auto_adaptive'
    ) {
      return { x: 1380, y: 600, width: 480, height: 320 };
    }
    if (layoutMode === 'irl_letterbox_blur') {
      return { x: 0, y: 0, width: SRC_W, height: SRC_H };
    }
    return { x: 656, y: 0, width: 608, height: 1080 };
  }
  if (target === 'camera2') {
    return { x: 60, y: 600, width: 480, height: 320 };
  }
  return { x: 474, y: 0, width: 972, height: 1080 };
}

function normalizeBox(raw, target, layoutMode) {
  if (!raw || typeof raw !== 'object') {
    return defaultBoxForTarget(target, layoutMode);
  }
  const w = evenInt(Number(raw.width) || 480, MIN_BOX, SRC_W);
  const h = evenInt(Number(raw.height) || 320, MIN_BOX, SRC_H);
  const x = evenInt(Number(raw.x) || 0, 0, Math.max(0, SRC_W - w));
  const y = evenInt(Number(raw.y) || 0, 0, Math.max(0, SRC_H - h));
  return { x, y, width: w, height: h };
}

function drawRoundedRect(ctx, x, y, w, h, r) {
  const rad = Math.min(r, w / 2, h / 2);
  ctx.beginPath();
  ctx.moveTo(x + rad, y);
  ctx.lineTo(x + w - rad, y);
  ctx.quadraticCurveTo(x + w, y, x + w, y + rad);
  ctx.lineTo(x + w, y + h - rad);
  ctx.quadraticCurveTo(x + w, y + h, x + w - rad, y + h);
  ctx.lineTo(x + rad, y + h);
  ctx.quadraticCurveTo(x, y + h, x, y + h - rad);
  ctx.lineTo(x, y + rad);
  ctx.quadraticCurveTo(x, y, x + rad, y);
  ctx.closePath();
}

export function createCropEditor({
  stageCanvas = null,
  previewCanvas,
  getPreset,
  onCropChanged,
}) {
  const stageCtx = stageCanvas ? stageCanvas.getContext('2d') : null;
  const prevCtx = previewCanvas.getContext('2d');

  let bgImage = null;
  let bgLoadSeq = 0;
  let lockRatio = true;
  let gridVisible = true;
  let snapEnabled = true;
  let overlayGuide = 'none'; // 'none' | 'tiktok' | 'reels' | 'shorts'
  let previewLayoutOverride = null; // null | 'face_tracking_9_16' | 'dual_cam_split'
  let karaokePlaying = false;
  let karaokeWordIndex = 1;
  let karaokeFillProgress = 0.65;
  let karaokeStepStartMs = 0;
  let karaokeTimer = null;
  let karaokeRafId = null;

  let activeDrag = null;
  let activeHandleHover = null;
  let activeSnapLines = []; // [{ axis: 'x'|'y', pos: number }]
  let detectedFaces = []; // [{ x1, y1, x2, y2, score, embedding, thumbnail_b64, matched }]
  let onFaceSelect = null;
  let rafRenderId = null;
  let blurCacheCanvas = null;
  let blurCacheImg = null;
  let blurCacheW = 0;
  let blurCacheH = 0;

  function ensureCanvasSize(canvas, ctx, targetW, targetH) {
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const pxW = Math.round(targetW * dpr);
    const pxH = Math.round(targetH * dpr);
    if (canvas.width !== pxW || canvas.height !== pxH) {
      canvas.width = pxW;
      canvas.height = pxH;
    }
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    return { w: targetW, h: targetH };
  }

  function stageGeom() {
    if (!stageCanvas) return { w: 720, h: 405, scaleX: 720 / SRC_W, scaleY: 405 / SRC_H };
    const rect = stageCanvas.getBoundingClientRect();
    const w = rect.width > 0 ? Math.round(rect.width) : 720;
    const h = Math.round((w * SRC_H) / SRC_W);
    return { w, h, scaleX: w / SRC_W, scaleY: h / SRC_H };
  }

  function toStageRect(box, scaleX, scaleY) {
    return {
      x: box.x * scaleX,
      y: box.y * scaleY,
      w: box.width * scaleX,
      h: box.height * scaleY,
    };
  }

  function getHandlePositions(r) {
    const mx = r.x + r.w / 2;
    const my = r.y + r.h / 2;
    return {
      nw: [r.x, r.y],
      n: [mx, r.y],
      ne: [r.x + r.w, r.y],
      e: [r.x + r.w, my],
      se: [r.x + r.w, r.y + r.h],
      s: [mx, r.y + r.h],
      sw: [r.x, r.y + r.h],
      w: [r.x, my],
    };
  }

  function targetsForPreset(preset) {
    const layoutMode = previewLayoutOverride || preset?.layout_mode || 'split_screen_preset';
    if (layoutMode === 'split_screen_preset' || layoutMode === 'auto_adaptive') {
      return [
        { target: 'camera', box: normalizeBox(preset.camera_crop, 'camera', layoutMode) },
        { target: 'gameplay', box: normalizeBox(preset.gameplay_crop, 'gameplay', layoutMode) },
      ];
    }
    if (layoutMode === 'dual_cam_split') {
      const items = [
        { target: 'camera', box: normalizeBox(preset.camera_crop, 'camera', layoutMode) },
        { target: 'camera2', box: normalizeBox(preset.camera_2_crop, 'camera2', layoutMode) },
      ];
      if (preset.gameplay_crop) {
        items.push({ target: 'gameplay', box: normalizeBox(preset.gameplay_crop, 'gameplay', layoutMode) });
      }
      return items;
    }
    return [{ target: 'camera', box: normalizeBox(preset.camera_crop, 'camera', layoutMode) }];
  }

  function hitTestFaces(px, py) {
    if (!detectedFaces.length) return null;
    const { w, h } = stageGeom();
    for (const face of detectedFaces) {
      const fx1 = face.x1 * w;
      const fy1 = face.y1 * h;
      const fx2 = face.x2 * w;
      const fy2 = face.y2 * h;
      if (px >= fx1 - 6 && px <= fx2 + 6 && py >= fy1 - 22 && py <= fy2 + 6) {
        return face;
      }
    }
    return null;
  }

  function hitTest(px, py) {
    const preset = getPreset();
    if (!preset) return null;
    const { scaleX, scaleY } = stageGeom();
    const targets = targetsForPreset(preset);

    for (const item of targets) {
      const r = toStageRect(item.box, scaleX, scaleY);
      const handles = getHandlePositions(r);
      for (const [key, [hx, hy]] of Object.entries(handles)) {
        if (Math.abs(px - hx) <= HANDLE_SIZE + 3 && Math.abs(py - hy) <= HANDLE_SIZE + 3) {
          return { target: item.target, mode: key, box: item.box };
        }
      }
    }

    for (const item of targets) {
      const r = toStageRect(item.box, scaleX, scaleY);
      if (px >= r.x && px <= r.x + r.w && py >= r.y && py <= r.y + r.h) {
        return { target: item.target, mode: 'move', box: item.box };
      }
    }
    return null;
  }

  function cursorForMode(mode) {
    if (!mode) return 'default';
    if (mode === 'move') return 'grab';
    if (mode === 'nw' || mode === 'se') return 'nwse-resize';
    if (mode === 'ne' || mode === 'sw') return 'nesw-resize';
    if (mode === 'n' || mode === 's') return 'ns-resize';
    return 'ew-resize';
  }

  function targetAspectFor(layoutMode, target) {
    if (layoutMode === 'face_tracking_9_16' || layoutMode === 'irl_adaptive') {
      return OUT_W / OUT_H; // 9:16 = 0.5625
    }
    if (layoutMode === 'irl_letterbox_blur') {
      return SRC_W / SRC_H; // 16:9 = 1.777...
    }
    if (layoutMode === 'pip_overlay') {
      return 4 / 3;
    }
    if (layoutMode === 'dual_cam_split') {
      if (target === 'gameplay') return OUT_W / SPLIT_GP_H;
      const preset = getPreset();
      return preset?.gameplay_crop ? 540 / SPLIT_CAM_H : OUT_W / (OUT_H / 2);
    }
    return target === 'camera'
      ? OUT_W / SPLIT_CAM_H // 1080 / 720 = 1.5
      : OUT_W / SPLIT_GP_H; // 1080 / 1200 = 0.9
  }

  function drawRuleOfThirdsStage(ctx, w, h) {
    ctx.save();
    ctx.strokeStyle = 'rgba(255, 255, 255, 0.14)';
    ctx.lineWidth = 1;
    ctx.setLineDash([4, 4]);
    [1 / 3, 2 / 3].forEach((f) => {
      const x = Math.round(w * f) + 0.5;
      const y = Math.round(h * f) + 0.5;
      ctx.beginPath();
      ctx.moveTo(x, 0);
      ctx.lineTo(x, h);
      ctx.stroke();

      ctx.beginPath();
      ctx.moveTo(0, y);
      ctx.lineTo(w, y);
      ctx.stroke();
    });

    // Center axis hairline
    ctx.strokeStyle = 'rgba(56, 217, 245, 0.14)';
    ctx.setLineDash([2, 6]);
    const cx = Math.round(w / 2) + 0.5;
    const cy = Math.round(h / 2) + 0.5;
    ctx.beginPath();
    ctx.moveTo(cx, 0);
    ctx.lineTo(cx, h);
    ctx.moveTo(0, cy);
    ctx.lineTo(w, cy);
    ctx.stroke();
    ctx.restore();
  }

  function drawStageCropBox(ctx, box, scaleX, scaleY, { color, fill, label, isSelected, stageW }) {
    const r = toStageRect(box, scaleX, scaleY);
    ctx.save();
    ctx.fillStyle = fill;
    ctx.fillRect(r.x, r.y, r.w, r.h);

    // Subtle 3x3 internal thirds inside the box itself
    ctx.strokeStyle = `${color}44`;
    ctx.lineWidth = 1;
    [1 / 3, 2 / 3].forEach((f) => {
      ctx.beginPath();
      ctx.moveTo(r.x + r.w * f, r.y);
      ctx.lineTo(r.x + r.w * f, r.y + r.h);
      ctx.moveTo(r.x, r.y + r.h * f);
      ctx.lineTo(r.x + r.w, r.y + r.h * f);
      ctx.stroke();
    });

    ctx.strokeStyle = color;
    ctx.lineWidth = isSelected ? 2.5 : 2;
    ctx.strokeRect(r.x, r.y, r.w, r.h);

    // Pill label with dimensions
    const badgeText = `${label} · ${box.width}×${box.height}`;
    ctx.font = '700 11px "JetBrains Mono", ui-monospace, monospace';
    const textW = ctx.measureText(badgeText).width;
    const badgeW = textW + 14;
    const maxBadgeX = Math.max(4, (stageW || SRC_W * scaleX) - badgeW - 4);
    const badgeX = clamp(r.x + 4, 4, maxBadgeX);
    const badgeY = Math.max(4, r.y > 24 ? r.y - 22 : r.y + 6);
    drawRoundedRect(ctx, badgeX, badgeY, badgeW, 18, 5);
    ctx.fillStyle = 'rgba(11, 13, 18, 0.88)';
    ctx.fill();
    ctx.strokeStyle = color;
    ctx.lineWidth = 1;
    ctx.stroke();
    ctx.fillStyle = '#f5f7fc';
    ctx.textBaseline = 'middle';
    ctx.fillText(badgeText, badgeX + 7, badgeY + 9);

    // Corner + edge handles
    const handles = getHandlePositions(r);
    for (const [hx, hy] of Object.values(handles)) {
      ctx.fillStyle = '#0d1017';
      ctx.strokeStyle = color;
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.rect(hx - 4.5, hy - 4.5, 9, 9);
      ctx.fill();
      ctx.stroke();
    }
    ctx.restore();
  }

  function renderStage(preset) {
    if (!stageCanvas || !stageCtx) return;
    const { w, h, scaleX, scaleY } = stageGeom();
    ensureCanvasSize(stageCanvas, stageCtx, w, h);

    stageCtx.fillStyle = '#0b0d12';
    stageCtx.fillRect(0, 0, w, h);

    if (bgImage && bgImage.complete && bgImage.naturalWidth > 0) {
      stageCtx.drawImage(bgImage, 0, 0, w, h);
      stageCtx.fillStyle = 'rgba(8, 10, 15, 0.36)';
      stageCtx.fillRect(0, 0, w, h);
    } else {
      // NLE Monitor Technical Grid
      stageCtx.strokeStyle = 'rgba(255, 255, 255, 0.04)';
      stageCtx.lineWidth = 1;
      for (let gx = 40; gx < w; gx += 40) {
        stageCtx.beginPath();
        stageCtx.moveTo(gx, 0);
        stageCtx.lineTo(gx, h);
        stageCtx.stroke();
      }
      for (let gy = 40; gy < h; gy += 40) {
        stageCtx.beginPath();
        stageCtx.moveTo(0, gy);
        stageCtx.lineTo(w, gy);
        stageCtx.stroke();
      }
      stageCtx.fillStyle = 'rgba(220, 228, 244, 0.52)';
      stageCtx.font = '600 13px "Plus Jakarta Sans", system-ui, sans-serif';
      stageCtx.textAlign = 'center';
      stageCtx.fillText(
        'Monitor 16:9 · Carregue um frame do vídeo para calibrar sobre a imagem real',
        w / 2,
        h / 2
      );
      stageCtx.textAlign = 'start';
    }

    if (gridVisible) {
      drawRuleOfThirdsStage(stageCtx, w, h);
    }

    const layoutMode = previewLayoutOverride || preset?.layout_mode || 'split_screen_preset';
    const cam = normalizeBox(preset?.camera_crop, 'camera', layoutMode);
    if (layoutMode === 'split_screen_preset' || layoutMode === 'auto_adaptive') {
      const gp = normalizeBox(preset?.gameplay_crop, 'gameplay', layoutMode);
      drawStageCropBox(stageCtx, gp, scaleX, scaleY, {
        color: '#38d9f5',
        fill: 'rgba(56, 217, 245, 0.14)',
        label: 'GAMEPLAY',
        isSelected: activeDrag?.target === 'gameplay',
        stageW: w,
      });
    } else if (layoutMode === 'dual_cam_split') {
      if (preset?.gameplay_crop) {
        const gp = normalizeBox(preset.gameplay_crop, 'gameplay', layoutMode);
        drawStageCropBox(stageCtx, gp, scaleX, scaleY, {
          color: '#38d9f5',
          fill: 'rgba(56, 217, 245, 0.14)',
          label: 'GAMEPLAY',
          isSelected: activeDrag?.target === 'gameplay',
          stageW: w,
        });
      }
      const cam2 = normalizeBox(preset?.camera_2_crop, 'camera2', layoutMode);
      drawStageCropBox(stageCtx, cam2, scaleX, scaleY, {
        color: '#a78bfa',
        fill: 'rgba(167, 139, 250, 0.16)',
        label: 'CÂMERA 2',
        isSelected: activeDrag?.target === 'camera2',
        stageW: w,
      });
    }

    let camLabel = 'CÂMERA';
    if (layoutMode === 'face_tracking_9_16') camLabel = 'VERTICAL 9:16';
    else if (layoutMode === 'irl_adaptive') camLabel = 'FOCO IRL 9:16';
    else if (layoutMode === 'irl_letterbox_blur') camLabel = 'PANORÂMICO IRL 16:9';
    else if (layoutMode === 'pip_overlay') camLabel = 'CÂMERA PIP';
    else if (layoutMode === 'dual_cam_split') camLabel = 'CÂMERA 1';
    else if (layoutMode === 'auto_adaptive') camLabel = 'CÂMERA BASE';

    drawStageCropBox(stageCtx, cam, scaleX, scaleY, {
      color: '#ff9e43',
      fill: 'rgba(255, 158, 67, 0.16)',
      label: camLabel,
      isSelected: activeDrag?.target === 'camera',
      stageW: w,
    });

    // Clickable detected face detection rings for Main Streamer enrollment
    if (detectedFaces.length > 0) {
      stageCtx.save();
      detectedFaces.forEach((face, idx) => {
        const fx = face.x1 * w;
        const fy = face.y1 * h;
        const fw = Math.max(18, (face.x2 - face.x1) * w);
        const fh = Math.max(18, (face.y2 - face.y1) * h);
        const ringColor = face.matched ? '#4ade80' : '#fbbf24';

        stageCtx.strokeStyle = ringColor;
        stageCtx.lineWidth = face.matched ? 2.5 : 2;
        stageCtx.setLineDash(face.matched ? [] : [5, 3]);
        drawRoundedRect(stageCtx, fx, fy, fw, fh, 6);
        stageCtx.stroke();

        stageCtx.setLineDash([]);
        const tag = face.matched ? 'STREAMER TRAVADO' : `ROSTO #${idx + 1} · TRAVAR`;
        stageCtx.font = '700 10px "JetBrains Mono", ui-monospace, monospace';
        const tw = stageCtx.measureText(tag).width + 12;
        const tx = clamp(fx, 4, Math.max(4, w - tw - 4));
        const ty = Math.max(4, fy > 22 ? fy - 20 : fy + 4);
        drawRoundedRect(stageCtx, tx, ty, tw, 17, 4);
        stageCtx.fillStyle = face.matched ? 'rgba(20, 83, 45, 0.92)' : 'rgba(17, 20, 29, 0.9)';
        stageCtx.fill();
        stageCtx.strokeStyle = ringColor;
        stageCtx.lineWidth = 1;
        stageCtx.stroke();
        stageCtx.fillStyle = face.matched ? '#bbf7d0' : '#fde68a';
        stageCtx.textBaseline = 'middle';
        stageCtx.fillText(tag, tx + 6, ty + 8.5);
      });
      stageCtx.restore();
    }

    // Active snap alignment laser lines while dragging
    if (activeDrag && activeSnapLines.length > 0) {
      stageCtx.save();
      stageCtx.strokeStyle = '#ff5c8a';
      stageCtx.lineWidth = 1.5;
      stageCtx.setLineDash([4, 3]);
      activeSnapLines.forEach((line) => {
        stageCtx.beginPath();
        if (line.axis === 'x') {
          const sx = clamp(line.pos * scaleX, 1, w - 1);
          stageCtx.moveTo(sx, 0);
          stageCtx.lineTo(sx, h);
        } else {
          const sy = clamp(line.pos * scaleY, 1, h - 1);
          stageCtx.moveTo(0, sy);
          stageCtx.lineTo(w, sy);
        }
        stageCtx.stroke();
      });
      stageCtx.restore();
    }
  }

  function drawImageCover(ctx, box, dx, dy, dw, dh) {
    if (!bgImage || !bgImage.complete || bgImage.naturalWidth <= 0) {
      ctx.fillStyle = '#151923';
      ctx.fillRect(dx, dy, dw, dh);
      ctx.strokeStyle = 'rgba(255, 255, 255, 0.08)';
      ctx.strokeRect(dx + 1, dy + 1, dw - 2, dh - 2);
      return;
    }
    const iw = bgImage.naturalWidth;
    const ih = bgImage.naturalHeight;
    const sx = (box.x / SRC_W) * iw;
    const sy = (box.y / SRC_H) * ih;
    const sw = (box.width / SRC_W) * iw;
    const sh = (box.height / SRC_H) * ih;

    // Mirror FFmpeg force_original_aspect_ratio=increase + center crop
    const srcRatio = sw / sh;
    const dstRatio = dw / dh;
    let adjSx = sx;
    let adjSy = sy;
    let adjSw = sw;
    let adjSh = sh;
    if (srcRatio > dstRatio) {
      adjSw = sh * dstRatio;
      adjSx = sx + (sw - adjSw) / 2;
    } else if (srcRatio < dstRatio) {
      adjSh = sw / dstRatio;
      adjSy = sy + (sh - adjSh) / 2;
    }
    ctx.drawImage(bgImage, adjSx, adjSy, adjSw, adjSh, dx, dy, dw, dh);
  }

  function drawSafeZoneOverlay(ctx, w, h, sub) {
    const zone = SAFE_ZONES[overlayGuide];
    if (!zone) return null;

    ctx.save();
    ctx.fillStyle = 'rgba(244, 63, 94, 0.16)';
    ctx.strokeStyle = 'rgba(251, 113, 133, 0.72)';
    ctx.lineWidth = 1;
    ctx.setLineDash([4, 3]);

    // Top bar
    ctx.fillRect(0, 0, w, zone.topPx);
    ctx.strokeRect(0.5, 0.5, w - 1, zone.topPx);

    // Bottom chrome zone
    const bottomY = h - zone.bottomPx;
    ctx.fillRect(0, bottomY, w, zone.bottomPx);
    ctx.strokeRect(0.5, bottomY, w - 1, zone.bottomPx - 0.5);

    // Right action stack
    const rightX = w - zone.rightPx;
    const rightH = zone.rightBottomPx - zone.rightTopPx;
    ctx.fillRect(rightX, zone.rightTopPx, zone.rightPx, rightH);
    ctx.strokeRect(rightX, zone.rightTopPx, zone.rightPx - 0.5, rightH);

    // Safe action icon placeholders (right column visual cue)
    ctx.setLineDash([]);
    ctx.fillStyle = 'rgba(255, 255, 255, 0.28)';
    for (let cy = zone.rightTopPx + 24; cy < zone.rightBottomPx - 14; cy += 44) {
      ctx.beginPath();
      ctx.arc(w - zone.rightPx / 2, cy, 10, 0, Math.PI * 2);
      ctx.fill();
    }

    // Platform caption placeholders (bottom left)
    ctx.fillStyle = 'rgba(255, 255, 255, 0.24)';
    drawRoundedRect(ctx, 12, bottomY + 14, 96, 8, 4);
    ctx.fill();
    drawRoundedRect(ctx, 12, bottomY + 28, 152, 7, 3.5);
    ctx.fill();
    drawRoundedRect(ctx, 12, bottomY + 41, 120, 7, 3.5);
    ctx.fill();

    // Label top-left
    ctx.font = '700 9.5px "JetBrains Mono", ui-monospace, monospace';
    ctx.fillStyle = 'rgba(255, 224, 230, 0.92)';
    ctx.fillText(zone.label.toUpperCase(), 10, 20);

    // Check collision if bottom alignment & margin_v < zone threshold
    const align = Number(sub.alignment ?? 2);
    const marginV = Number(sub.margin_v ?? 280);
    const isBottomOverlap = align <= 3 && marginV < zone.minSafeMarginV;
    if (isBottomOverlap) {
      drawRoundedRect(ctx, 10, bottomY - 24, w - zone.rightPx - 16, 18, 4);
      ctx.fillStyle = 'rgba(245, 158, 11, 0.92)';
      ctx.fill();
      ctx.fillStyle = '#0c0e13';
      ctx.font = '700 9.5px "Plus Jakarta Sans", sans-serif';
      ctx.fillText('Legenda próxima da UI inferior', 16, bottomY - 11.5);
    }

    ctx.restore();
    return { isBottomOverlap };
  }

  function getBlurredLetterboxBg(w, h) {
    if (!bgImage || !bgImage.complete || bgImage.naturalWidth <= 0) return null;
    if (
      blurCacheCanvas &&
      blurCacheImg === bgImage &&
      blurCacheW === w &&
      blurCacheH === h
    ) {
      return blurCacheCanvas;
    }
    if (!blurCacheCanvas) {
      blurCacheCanvas = document.createElement('canvas');
    }
    blurCacheCanvas.width = w;
    blurCacheCanvas.height = h;
    const bctx = blurCacheCanvas.getContext('2d');
    if (!bctx) return null;
    bctx.clearRect(0, 0, w, h);
    bctx.save();
    if ('filter' in bctx) {
      bctx.filter = 'blur(8px) brightness(0.62)';
    }
    const fullFrame = { x: 0, y: 0, width: SRC_W, height: SRC_H };
    drawImageCover(bctx, fullFrame, -10, -10, w + 20, h + 20);
    bctx.restore();
    blurCacheImg = bgImage;
    blurCacheW = w;
    blurCacheH = h;
    return blurCacheCanvas;
  }

  function renderPreview9x16(preset) {
    const w = 270;
    const h = 480;
    ensureCanvasSize(previewCanvas, prevCtx, w, h);

    prevCtx.fillStyle = '#090b10';
    prevCtx.fillRect(0, 0, w, h);

    const layoutMode = previewLayoutOverride || preset?.layout_mode || 'split_screen_preset';
    const cam = normalizeBox(preset?.camera_crop, 'camera', layoutMode);

    if (layoutMode === 'split_screen_preset' || layoutMode === 'auto_adaptive') {
      const gp = normalizeBox(preset?.gameplay_crop, 'gameplay', layoutMode);
      const topH = Math.round((SPLIT_CAM_H / OUT_H) * h); // 180px
      const botH = h - topH; // 300px
      drawImageCover(prevCtx, cam, 0, 0, w, topH);
      drawImageCover(prevCtx, gp, 0, topH, w, botH);

      prevCtx.fillStyle = 'rgba(0, 0, 0, 0.5)';
      prevCtx.fillRect(0, topH - 1, w, 2);

      if (!bgImage) {
        prevCtx.fillStyle = 'rgba(255, 158, 67, 0.85)';
        prevCtx.font = '700 10px "JetBrains Mono", monospace';
        prevCtx.fillText(layoutMode === 'auto_adaptive' ? 'AUTO · CÂMERA' : 'CÂMERA · 37.5%', 10, 18);
        prevCtx.fillStyle = 'rgba(56, 217, 245, 0.85)';
        prevCtx.fillText('GAMEPLAY · 62.5%', 10, topH + 18);
      }
      if (layoutMode === 'auto_adaptive') {
        prevCtx.fillStyle = 'rgba(16, 185, 129, 0.9)';
        drawRoundedRect(prevCtx, w - 122, 8, 114, 18, 5);
        prevCtx.fill();
        prevCtx.fillStyle = '#06281e';
        prevCtx.font = '800 9px "JetBrains Mono", monospace';
        prevCtx.fillText('AUTO ADAPTATIVO', w - 114, 20);
      }
    } else if (layoutMode === 'pip_overlay') {
      const fullFrame = { x: 0, y: 0, width: SRC_W, height: SRC_H };
      drawImageCover(prevCtx, fullFrame, 0, 0, w, h);
      prevCtx.fillStyle = 'rgba(6, 8, 14, 0.62)';
      prevCtx.fillRect(0, 0, w, h);

      const fgH = Math.round((w * 9) / 16);
      const fgY = Math.round((h - fgH) / 2);
      drawImageCover(prevCtx, fullFrame, 0, fgY, w, fgH);

      const pipW = 100;
      const pipH = Math.round((pipW * cam.height) / Math.max(1, cam.width));
      const pos = preset?.pip_position || 'top_right';
      const pipX = pos === 'top_left' ? 11 : pos === 'top_center' ? Math.round((w - pipW) / 2) : w - pipW - 11;
      const pipY = 26;
      prevCtx.strokeStyle = '#ff9e43';
      prevCtx.lineWidth = 2;
      drawImageCover(prevCtx, cam, pipX, pipY, pipW, Math.min(110, pipH));
      prevCtx.strokeRect(pipX, pipY, pipW, Math.min(110, pipH));
    } else if (layoutMode === 'dual_cam_split') {
      const cam2 = normalizeBox(preset?.camera_2_crop, 'camera2', layoutMode);
      if (preset?.gameplay_crop) {
        const gp = normalizeBox(preset.gameplay_crop, 'gameplay', layoutMode);
        const topH = Math.round((SPLIT_CAM_H / OUT_H) * h);
        const halfW = Math.round(w / 2);
        drawImageCover(prevCtx, cam, 0, 0, halfW, topH);
        drawImageCover(prevCtx, cam2, halfW, 0, w - halfW, topH);
        drawImageCover(prevCtx, gp, 0, topH, w, h - topH);
        prevCtx.fillStyle = 'rgba(0,0,0,0.5)';
        prevCtx.fillRect(halfW - 1, 0, 2, topH);
        prevCtx.fillRect(0, topH - 1, w, 2);
      } else {
        const halfH = Math.round(h / 2);
        drawImageCover(prevCtx, cam, 0, 0, w, halfH);
        drawImageCover(prevCtx, cam2, 0, halfH, w, h - halfH);
        prevCtx.fillStyle = 'rgba(0,0,0,0.5)';
        prevCtx.fillRect(0, halfH - 1, w, 2);
        if (!bgImage) {
          prevCtx.fillStyle = 'rgba(255, 158, 67, 0.85)';
          prevCtx.font = '700 10px "JetBrains Mono", monospace';
          prevCtx.fillText('CÂMERA 1 · TOPO 50%', 10, 18);
          prevCtx.fillStyle = 'rgba(167, 139, 250, 0.9)';
          prevCtx.fillText('CÂMERA 2 · BASE 50%', 10, halfH + 18);
        }
      }
    } else if (layoutMode === 'irl_letterbox_blur') {
      const blurredBg = getBlurredLetterboxBg(w, h);
      if (blurredBg) {
        prevCtx.drawImage(blurredBg, 0, 0, w, h);
      } else {
        const fullFrame = { x: 0, y: 0, width: SRC_W, height: SRC_H };
        drawImageCover(prevCtx, fullFrame, -10, -10, w + 20, h + 20);
      }
      prevCtx.fillStyle = 'rgba(6, 8, 14, 0.44)';
      prevCtx.fillRect(0, 0, w, h);

      const fgH = clamp(Math.round((w * cam.height) / Math.max(1, cam.width)), 60, h);
      const fgY = Math.round((h - fgH) / 2);
      drawImageCover(prevCtx, cam, 0, fgY, w, fgH);

      prevCtx.strokeStyle = 'rgba(255, 255, 255, 0.16)';
      prevCtx.lineWidth = 1;
      prevCtx.strokeRect(0.5, fgY + 0.5, w - 1, fgH - 1);

      if (!bgImage) {
        prevCtx.fillStyle = 'rgba(56, 217, 245, 0.85)';
        prevCtx.font = '700 10px "JetBrains Mono", monospace';
        prevCtx.fillText('PANORÂMICO IRL 16:9', 10, fgY + 18);
      }

      prevCtx.save();
      prevCtx.font = '800 9px "JetBrains Mono", monospace';
      const badgeTxt = 'STUDIO IRL · 16:9 BLUR';
      const badgeW = Math.ceil(prevCtx.measureText(badgeTxt).width) + 14;
      prevCtx.fillStyle = 'rgba(56, 217, 245, 0.9)';
      drawRoundedRect(prevCtx, w - badgeW - 8, 8, badgeW, 18, 5);
      prevCtx.fill();
      prevCtx.fillStyle = '#06131a';
      prevCtx.textBaseline = 'middle';
      prevCtx.fillText(badgeTxt, w - badgeW - 1, 17);
      prevCtx.restore();
    } else if (layoutMode === 'irl_adaptive') {
      drawImageCover(prevCtx, cam, 0, 0, w, h);
      if (!bgImage) {
        prevCtx.fillStyle = 'rgba(255, 158, 67, 0.85)';
        prevCtx.font = '700 10px "JetBrains Mono", monospace';
        prevCtx.fillText('FOCO IRL 9:16', 10, 18);
      }
      prevCtx.save();
      prevCtx.font = '800 9px "JetBrains Mono", monospace';
      const badgeTxt = 'IRL ADAPTATIVO';
      const badgeW = Math.ceil(prevCtx.measureText(badgeTxt).width) + 14;
      prevCtx.fillStyle = 'rgba(16, 185, 129, 0.9)';
      drawRoundedRect(prevCtx, w - badgeW - 8, 8, badgeW, 18, 5);
      prevCtx.fill();
      prevCtx.fillStyle = '#06281e';
      prevCtx.textBaseline = 'middle';
      prevCtx.fillText(badgeTxt, w - badgeW - 1, 17);
      prevCtx.restore();
    } else {
      drawImageCover(prevCtx, cam, 0, 0, w, h);
      if (!bgImage) {
        prevCtx.fillStyle = 'rgba(255, 158, 67, 0.85)';
        prevCtx.font = '700 10px "JetBrains Mono", monospace';
        prevCtx.fillText('VERTICAL 9:16 FULL', 10, 18);
      }
    }

    if (gridVisible) {
      prevCtx.save();
      prevCtx.strokeStyle = 'rgba(255, 255, 255, 0.1)';
      prevCtx.lineWidth = 1;
      prevCtx.setLineDash([3, 4]);
      [1 / 3, 2 / 3].forEach((f) => {
        prevCtx.beginPath();
        prevCtx.moveTo(w * f, 0);
        prevCtx.lineTo(w * f, h);
        prevCtx.moveTo(0, h * f);
        prevCtx.lineTo(w, h * f);
        prevCtx.stroke();
      });
      prevCtx.restore();
    }

    const sub = preset?.subtitle_preset || {};
    if (overlayGuide !== 'none') {
      drawSafeZoneOverlay(prevCtx, w, h, sub);
    }

    // Render Karaoke subtitle simulation (scaled from 1080x1920 -> 270x480 = 0.25x)
    const previewScale = w / OUT_W;
    const rawWords = SAMPLE_KARAOKE_WORDS.map((word) =>
      sub.uppercase === false ? word.charAt(0) + word.slice(1).toLowerCase() : word
    );
    const maxWords = Math.max(1, Math.min(6, Number(sub.words_per_line) || 3));
    const maxChars = Math.max(0, Number(sub.max_chars_per_line ?? 22));
    const chunks = (() => {
      const n = rawWords.length;
      let k = Math.max(1, Math.ceil(n / maxWords));
      while (true) {
        const out = [];
        let pos = 0;
        for (let i = 0; i < k; i++) {
          const sz = Math.floor(n / k) + (i < n % k ? 1 : 0);
          out.push(rawWords.slice(pos, pos + sz));
          pos += sz;
        }
        const fits =
          maxChars <= 0 ||
          out.every((c) => c.length === 1 || c.join(' ').length <= maxChars);
        if (fits || k >= n) return out;
        k += 1;
      }
    })();
    const activeGlobalIdx = karaokeWordIndex % rawWords.length;
    let remaining = activeGlobalIdx;
    let words = chunks[0];
    let activeInChunk = 0;
    for (const chunk of chunks) {
      if (remaining < chunk.length) {
        words = chunk;
        activeInChunk = remaining;
        break;
      }
      remaining -= chunk.length;
    }

    const revealMode = sub.reveal_mode || 'progressive';
    const activePop = Boolean(sub.active_word_pop);
    const displayWords =
      revealMode === 'progressive_center' ? words.slice(0, activeInChunk + 1) : words;

    const scaledSize = clamp(Math.round((Number(sub.font_size) || 54) * previewScale), 11, 34);
    const marginScaled = clamp(Math.round((Number(sub.margin_v) ?? 280) * previewScale), 12, h - 36);
    const align = Number(sub.alignment ?? 2);
    let yCenter;
    if (align >= 7) yCenter = marginScaled + scaledSize / 2;
    else if (align >= 4) yCenter = h / 2;
    else yCenter = h - marginScaled;

    prevCtx.save();
    const fontFamily = `"${sub.font_name || 'Montserrat ExtraBold'}", "Plus Jakarta Sans", sans-serif`;
    prevCtx.font = `800 ${scaledSize}px ${fontFamily}`;
    prevCtx.textBaseline = 'middle';

    const gap = Math.max(5, Math.round(scaledSize * 0.34));
    const widths = displayWords.map((wd) => prevCtx.measureText(wd).width);
    const totalW = widths.reduce((a, b) => a + b, 0) + gap * Math.max(0, displayWords.length - 1);
    let cursorX = (w - totalW) / 2;

    const outlinePx = clamp((Number(sub.outline_width) ?? 4) * previewScale * 1.4, 0, 8);
    const shadowPx = clamp((Number(sub.shadow_depth) ?? 2) * previewScale * 1.4, 0, 8);

    const isProgressiveHidden = revealMode === 'progressive' || revealMode === 'karaoke_fill';
    const visibleCount = isProgressiveHidden
      ? Math.min(displayWords.length, activeInChunk + 1)
      : displayWords.length;
    const visibleTotalW =
      widths.slice(0, visibleCount).reduce((a, b) => a + b, 0) +
      gap * Math.max(0, visibleCount - 1);

    if (Number(sub.border_style) === 3 && visibleTotalW > 0) {
      const padX = Math.max(8, Math.round(scaledSize * 0.45));
      const padY = Math.max(4, Math.round(scaledSize * 0.28));
      const boxX = clamp(cursorX - padX, 4, w - 8);
      const boxW = Math.min(w - boxX - 4, visibleTotalW + padX * 2);
      const boxH = scaledSize + padY * 2;
      const boxY = yCenter - boxH / 2;
      prevCtx.save();
      drawRoundedRect(prevCtx, boxX, boxY, boxW, boxH, Math.min(8, boxH / 2));
      prevCtx.fillStyle = parseAssOrCssColor(sub.back_color, 'rgba(0, 0, 0, 0.50)');
      prevCtx.fill();
      prevCtx.restore();
    }

    displayWords.forEach((word, idx) => {
      if ((revealMode === 'progressive' || revealMode === 'karaoke_fill') && idx > activeInChunk) {
        cursorX += widths[idx] + gap;
        return;
      }
      const isActive = idx === activeInChunk;
      const wordColor = isActive
        ? parseAssOrCssColor(sub.highlight_color, '#FFD800')
        : parseAssOrCssColor(sub.primary_color, '#FFFFFF');

      prevCtx.save();
      let drawX = cursorX;
      let activeWordW = widths[idx];
      if (activePop && isActive) {
        const popSize = Math.round(scaledSize * 1.12);
        prevCtx.font = `800 ${popSize}px ${fontFamily}`;
        const popW = prevCtx.measureText(word).width;
        drawX -= (popW - widths[idx]) / 2;
        activeWordW = popW;
      }
      if (revealMode === 'karaoke_fill' && isActive) {
        const fillProgress = karaokePlaying ? karaokeFillProgress : 0.65;
        if (fillProgress < 0.995) {
          const padClip = Math.max(4, outlinePx + shadowPx);
          prevCtx.beginPath();
          prevCtx.rect(
            drawX - padClip,
            yCenter - scaledSize,
            Math.max(1, activeWordW * fillProgress + padClip),
            scaledSize * 2
          );
          prevCtx.clip();
        }
      }
      if (shadowPx > 0) {
        prevCtx.shadowColor = 'rgba(0, 0, 0, 0.85)';
        prevCtx.shadowOffsetX = shadowPx;
        prevCtx.shadowOffsetY = shadowPx;
        prevCtx.shadowBlur = shadowPx;
      }
      if (outlinePx > 0) {
        prevCtx.lineWidth = outlinePx;
        prevCtx.lineJoin = 'round';
        prevCtx.strokeStyle = parseAssOrCssColor(sub.outline_color, '#000000');
        prevCtx.strokeText(word, drawX, yCenter);
      }
      prevCtx.shadowColor = 'transparent';
      prevCtx.fillStyle = wordColor;
      prevCtx.fillText(word, drawX, yCenter);
      prevCtx.restore();

      cursorX += widths[idx] + gap;
    });
    prevCtx.restore();
  }

  function applySnapOnMove(candidateX, candidateY, origW, origH, otherBox) {
    const snapXTargets = [
      { val: 0, linePos: 0 },
      { val: (SRC_W - origW) / 2, linePos: SRC_W / 2 },
      { val: SRC_W / 3, linePos: SRC_W / 3 },
      { val: (SRC_W * 2) / 3, linePos: (SRC_W * 2) / 3 },
      { val: SRC_W - origW, linePos: SRC_W },
    ];
    const snapYTargets = [
      { val: 0, linePos: 0 },
      { val: (SRC_H - origH) / 2, linePos: SRC_H / 2 },
      { val: SRC_H / 3, linePos: SRC_H / 3 },
      { val: (SRC_H * 2) / 3, linePos: (SRC_H * 2) / 3 },
      { val: SRC_H - origH, linePos: SRC_H },
    ];
    if (otherBox) {
      // Align center or outer edges with sibling box
      snapXTargets.push(
        { val: otherBox.x + otherBox.width / 2 - origW / 2, linePos: otherBox.x + otherBox.width / 2 },
        { val: otherBox.x, linePos: otherBox.x },
        { val: otherBox.x + otherBox.width - origW, linePos: otherBox.x + otherBox.width }
      );
      snapYTargets.push(
        { val: otherBox.y + otherBox.height / 2 - origH / 2, linePos: otherBox.y + otherBox.height / 2 },
        { val: otherBox.y, linePos: otherBox.y },
        { val: otherBox.y + otherBox.height - origH, linePos: otherBox.y + otherBox.height }
      );
    }

    let snappedX = candidateX;
    let snappedY = candidateY;
    const lines = [];

    for (const tx of snapXTargets) {
      if (Math.abs(candidateX - tx.val) <= SNAP_THRESHOLD_SRC) {
        snappedX = tx.val;
        lines.push({ axis: 'x', pos: tx.linePos });
        break;
      }
    }
    for (const ty of snapYTargets) {
      if (Math.abs(candidateY - ty.val) <= SNAP_THRESHOLD_SRC) {
        snappedY = ty.val;
        lines.push({ axis: 'y', pos: ty.linePos });
        break;
      }
    }
    activeSnapLines = lines;
    return {
      x: evenInt(snappedX, 0, Math.max(0, SRC_W - origW)),
      y: evenInt(snappedY, 0, Math.max(0, SRC_H - origH)),
      width: origW,
      height: origH,
    };
  }

  function applyResizeDrag(drag, dx, dy, layoutMode) {
    const o = drag.originBox;
    let left = o.x;
    let top = o.y;
    let right = o.x + o.width;
    let bottom = o.y + o.height;

    if (drag.mode.includes('w')) left = clamp(o.x + dx, 0, right - MIN_BOX);
    if (drag.mode.includes('e')) right = clamp(o.x + o.width + dx, left + MIN_BOX, SRC_W);
    if (drag.mode.includes('n')) top = clamp(o.y + dy, 0, bottom - MIN_BOX);
    if (drag.mode.includes('s')) bottom = clamp(o.y + o.height + dy, top + MIN_BOX, SRC_H);

    let width = right - left;
    let height = bottom - top;

    if (lockRatio) {
      const ratio = targetAspectFor(layoutMode, drag.target);
      const minW = Math.max(MIN_BOX, Math.ceil((MIN_BOX * ratio) / 2) * 2);
      const minH = Math.max(MIN_BOX, Math.ceil((MIN_BOX / ratio) / 2) * 2);
      const isVertOnly = drag.mode === 'n' || drag.mode === 's';
      const isCorner = drag.mode.length === 2;
      const useHeightDriver = isVertOnly || (isCorner && Math.abs(dy * ratio) > Math.abs(dx));

      if (useHeightDriver) {
        height = clamp(height, minH, SRC_H);
        width = height * ratio;
        if (width > SRC_W) {
          width = SRC_W;
          height = width / ratio;
        }
        if (isVertOnly) {
          const cx = (left + right) / 2;
          left = cx - width / 2;
        } else if (drag.mode.includes('w')) {
          left = right - width;
        }
        if (drag.mode.includes('n')) {
          top = bottom - height;
        }
      } else {
        width = clamp(width, minW, SRC_W);
        height = width / ratio;
        if (height > SRC_H) {
          height = SRC_H;
          width = height * ratio;
        }
        if (drag.mode.includes('w')) {
          left = right - width;
        }
        if (drag.mode.includes('n')) {
          top = bottom - height;
        }
      }
      left = clamp(left, 0, Math.max(0, SRC_W - width));
      top = clamp(top, 0, Math.max(0, SRC_H - height));
    }

    const finalW = evenInt(width, MIN_BOX, SRC_W);
    const finalH = evenInt(height, MIN_BOX, SRC_H);
    const finalX = evenInt(left, 0, Math.max(0, SRC_W - finalW));
    const finalY = evenInt(top, 0, Math.max(0, SRC_H - finalH));
    return { x: finalX, y: finalY, width: finalW, height: finalH };
  }

  function onPointerDown(e) {
    const rect = stageCanvas.getBoundingClientRect();
    const px = e.clientX - rect.left;
    const py = e.clientY - rect.top;
    const hit = hitTest(px, py);
    const pendingFace = onFaceSelect && (!hit || hit.mode === 'move') ? hitTestFaces(px, py) : null;

    if (!hit) {
      if (pendingFace) onFaceSelect(pendingFace);
      return;
    }

    stageCanvas.setPointerCapture(e.pointerId);
    activeDrag = {
      target: hit.target,
      mode: hit.mode,
      startPx: { x: px, y: py },
      originBox: { ...hit.box },
      pendingFace,
      moved: false,
    };
    activeSnapLines = [];
    stageCanvas.style.cursor = hit.mode === 'move' ? 'grabbing' : cursorForMode(hit.mode);
    render();
  }

  function onPointerMove(e) {
    const rect = stageCanvas.getBoundingClientRect();
    const px = e.clientX - rect.left;
    const py = e.clientY - rect.top;

    if (!activeDrag) {
      const hit = hitTest(px, py);
      if (onFaceSelect && (!hit || hit.mode === 'move') && hitTestFaces(px, py)) {
        stageCanvas.style.cursor = 'pointer';
        return;
      }
      activeHandleHover = hit ? hit.mode : null;
      stageCanvas.style.cursor = cursorForMode(activeHandleHover);
      return;
    }

    if (!activeDrag.moved) {
      if (Math.hypot(px - activeDrag.startPx.x, py - activeDrag.startPx.y) < 4) {
        return;
      }
      activeDrag.moved = true;
    }
    const { scaleX, scaleY } = stageGeom();
    const dx = (px - activeDrag.startPx.x) / scaleX;
    const dy = (py - activeDrag.startPx.y) / scaleY;
    const orig = activeDrag.originBox;
    const preset = getPreset();
    const layoutMode = previewLayoutOverride || preset?.layout_mode || 'split_screen_preset';

    let nextBox;
    if (activeDrag.mode === 'move') {
      const candX = clamp(orig.x + dx, 0, Math.max(0, SRC_W - orig.width));
      const candY = clamp(orig.y + dy, 0, Math.max(0, SRC_H - orig.height));
      if (snapEnabled) {
        const otherTarget = activeDrag.target === 'camera'
          ? (layoutMode === 'dual_cam_split' ? 'camera2' : 'gameplay')
          : 'camera';
        const hasOther = layoutMode === 'split_screen_preset' || layoutMode === 'auto_adaptive' || layoutMode === 'dual_cam_split';
        const otherBox = hasOther
          ? normalizeBox(
              otherTarget === 'camera' ? preset?.camera_crop : (otherTarget === 'camera2' ? preset?.camera_2_crop : preset?.gameplay_crop),
              otherTarget,
              layoutMode
            )
          : null;
        nextBox = applySnapOnMove(candX, candY, orig.width, orig.height, otherBox);
      } else {
        activeSnapLines = [];
        nextBox = {
          x: evenInt(candX, 0, Math.max(0, SRC_W - orig.width)),
          y: evenInt(candY, 0, Math.max(0, SRC_H - orig.height)),
          width: orig.width,
          height: orig.height,
        };
      }
    } else {
      activeSnapLines = [];
      nextBox = applyResizeDrag(activeDrag, dx, dy, layoutMode);
    }
    onCropChanged?.(activeDrag.target, nextBox);
    scheduleRender();
  }

  function onPointerUp(e) {
    if (!activeDrag) return;
    if (rafRenderId !== null) {
      cancelAnimationFrame(rafRenderId);
      rafRenderId = null;
    }
    const faceToSelect = !activeDrag.moved ? activeDrag.pendingFace : null;
    try {
      stageCanvas?.releasePointerCapture(e.pointerId);
    } catch {
      /* ignore */
    }
    activeDrag = null;
    activeSnapLines = [];
    if (stageCanvas) stageCanvas.style.cursor = 'default';
    render();
    if (faceToSelect && onFaceSelect) {
      onFaceSelect(faceToSelect);
    }
  }

  let ro = null;
  if (stageCanvas) {
    stageCanvas.addEventListener('pointerdown', onPointerDown);
    stageCanvas.addEventListener('pointermove', onPointerMove);
    stageCanvas.addEventListener('pointerup', onPointerUp);
    stageCanvas.addEventListener('pointercancel', onPointerUp);

    ro = new ResizeObserver(() => render());
    ro.observe(stageCanvas);
  }

  function render() {
    const preset = getPreset();
    renderStage(preset);
    renderPreview9x16(preset);
  }

  function scheduleRender() {
    if (rafRenderId !== null) return;
    rafRenderId = requestAnimationFrame(() => {
      rafRenderId = null;
      render();
    });
  }

  function setBackgroundImageUrl(url) {
    const seq = ++bgLoadSeq;
    blurCacheImg = null;
    if (!url) {
      bgImage = null;
      render();
      return;
    }
    const img = new Image();
    img.onload = () => {
      if (seq !== bgLoadSeq) return;
      blurCacheImg = null;
      bgImage = img;
      render();
    };
    img.onerror = () => {
      if (seq !== bgLoadSeq) return;
      blurCacheImg = null;
      bgImage = null;
      render();
    };
    img.src = url;
  }

  function setLockRatio(locked) {
    lockRatio = Boolean(locked);
  }

  function setGridVisible(visible) {
    gridVisible = Boolean(visible);
    render();
  }

  function setSnapEnabled(enabled) {
    snapEnabled = Boolean(enabled);
  }

  function setOverlayGuide(mode) {
    overlayGuide = mode || 'none';
    render();
  }

  function setPreviewLayoutOverride(mode) {
    previewLayoutOverride = mode || null;
    render();
  }

  function setKaraokePlaying(playing) {
    karaokePlaying = Boolean(playing);
    if (karaokeTimer) {
      clearInterval(karaokeTimer);
      karaokeTimer = null;
    }
    if (karaokeRafId !== null) {
      cancelAnimationFrame(karaokeRafId);
      karaokeRafId = null;
    }
    if (karaokePlaying) {
      karaokeStepStartMs = performance.now();
      karaokeFillProgress = 0.08;
      let needsInitialRender = true;
      const tickKaraoke = (now) => {
        if (!karaokePlaying) return;
        const elapsed = now - karaokeStepStartMs;
        let wordChanged = false;
        if (elapsed >= 480) {
          const steps = Math.floor(elapsed / 480);
          karaokeWordIndex = (karaokeWordIndex + steps) % SAMPLE_KARAOKE_WORDS.length;
          karaokeStepStartMs += steps * 480;
          wordChanged = true;
        }
        const slotElapsed = now - karaokeStepStartMs;
        karaokeFillProgress = clamp(0.08 + (slotElapsed / 480) * 0.92, 0.08, 1.0);
        const preset = getPreset();
        const revealMode = preset?.subtitle_preset?.reveal_mode || 'progressive';
        if (preset && (needsInitialRender || wordChanged || revealMode === 'karaoke_fill')) {
          needsInitialRender = false;
          renderPreview9x16(preset);
        }
        karaokeRafId = requestAnimationFrame(tickKaraoke);
      };
      karaokeRafId = requestAnimationFrame(tickKaraoke);
    } else {
      karaokeWordIndex = 1;
      karaokeFillProgress = 0.65;
      const preset = getPreset();
      if (preset) renderPreview9x16(preset);
    }
  }

  function setDetectedFaces(faces, selectCb) {
    detectedFaces = Array.isArray(faces) ? faces : [];
    onFaceSelect = typeof selectCb === 'function' ? selectCb : null;
    render();
  }

  return {
    render,
    setBackgroundImageUrl,
    setLockRatio,
    setGridVisible,
    setSnapEnabled,
    setOverlayGuide,
    setPreviewLayoutOverride,
    setKaraokePlaying,
    setDetectedFaces,
    destroy() {
      if (rafRenderId !== null) {
        cancelAnimationFrame(rafRenderId);
        rafRenderId = null;
      }
      if (karaokeRafId !== null) {
        cancelAnimationFrame(karaokeRafId);
        karaokeRafId = null;
      }
      if (karaokeTimer) clearInterval(karaokeTimer);
      blurCacheCanvas = null;
      blurCacheImg = null;
      if (stageCanvas) {
        stageCanvas.removeEventListener('pointerdown', onPointerDown);
        stageCanvas.removeEventListener('pointermove', onPointerMove);
        stageCanvas.removeEventListener('pointerup', onPointerUp);
        stageCanvas.removeEventListener('pointercancel', onPointerUp);
      }
      ro?.disconnect();
    },
  };
}
