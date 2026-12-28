"""Auto-detect subtitle and watermark regions using PP-OCRv5 and temporal static-gradient analysis."""

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'CLEAR-web'))
sys.path.insert(0, str(ROOT / 'php/inference'))

from video_capture import open_video_capture


def sample_video_frames(video_path, max_samples=24):
    """Sample evenly spaced frames in display coordinates without decoding the entire video."""
    cap = open_video_capture(video_path)
    if not cap.isOpened():
        raise ValueError('无法打开视频文件')
    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        fps = float(fps) if math.isfinite(fps) and fps > 0 else 25.0
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        max_samples = max(2, min(60, int(max_samples)))

        frames = []
        indices = []
        if total > 0:
            count = min(total, max_samples)
            if count == 1:
                targets = [0]
            else:
                # Cover near-start, middle, and near-end while avoiding single-frame black fade at index 0 if possible.
                start_idx = 1 if total >= 10 else 0
                end_idx = max(start_idx, total - 1)
                targets = sorted({int(round(v)) for v in np.linspace(start_idx, end_idx, count)})
            seek_ok = total > max_samples * 3
            if seek_ok:
                for target in targets:
                    if not cap.set(cv2.CAP_PROP_POS_FRAMES, target):
                        seek_ok = False
                        break
                    ok, frame = cap.read()
                    if not ok or frame is None:
                        seek_ok = False
                        break
                    frames.append(frame)
                    indices.append(target)
            if not seek_ok or not frames:
                frames.clear()
                indices.clear()
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                target_set = set(targets)
                idx = 0
                while True:
                    if idx in target_set:
                        ok, frame = cap.read()
                        if not ok or frame is None:
                            break
                        frames.append(frame)
                        indices.append(idx)
                        if len(frames) >= len(target_set):
                            break
                    else:
                        if not cap.grab():
                            break
                    idx += 1
        else:
            # Unknown frame count: read sequentially and reservoir/stride sample.
            raw = []
            while len(raw) < 3600:
                ok, frame = cap.read()
                if not ok or frame is None:
                    break
                raw.append(frame)
            if raw:
                picks = sorted({int(round(v)) for v in np.linspace(0, len(raw) - 1, min(len(raw), max_samples))})
                frames = [raw[i] for i in picks]
                indices = picks

        if not frames:
            raise ValueError('无法解码视频帧')
        h, w = frames[0].shape[:2]
        return frames, indices, (w, h), fps, max(total, len(frames))
    finally:
        cap.release()


def load_ocr_detector(device=None):
    """Load the already-deployed PP-OCRv5 Mobile detector (GPU ONNX with automatic CPU fallback)."""
    os.environ.setdefault('PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK', 'True')
    from paddleocr import TextDetection

    vsr = ROOT / 'video-subtitle-remover'
    models = Path(os.getenv('VSR_MODEL_DIR', vsr / 'backend/models'))
    ocr_path = models / 'V5/ch_det_fast'
    if not (ocr_path / 'inference.pdiparams').is_file():
        raise ValueError(f'缺少 PP-OCRv5 Mobile 检测模型：{ocr_path}')

    detector = TextDetection(
        model_name='PP-OCRv5_mobile_det',
        model_dir=str(ocr_path),
        device='cpu',
        cpu_threads=3,
        enable_mkldnn=False,
    )
    detector.inference_device = 'cpu'
    target_device = (device or os.getenv('DETECT_DEVICE') or os.getenv('LITE_DEVICE', 'cuda')).strip().lower()
    if target_device != 'cpu' and (ocr_path / 'inference.onnx').is_file():
        try:
            from lite_ocr import cuda_detector
            detector = cuda_detector(detector, ocr_path, split_shapes=False)
        except Exception:
            # Fall back cleanly to CPU Paddle if GPU is unavailable or busy.
            detector.inference_device = 'cpu'
    return detector


def detect_ocr_boxes(frame, detector, max_side=960):
    """Run OCR text detection on a full frame and return filtered pixel boxes [x1, y1, x2, y2]."""
    h, w = frame.shape[:2]
    scale = min(1.0, max_side / max(w, h))
    resized = cv2.resize(frame, (max(1, round(w * scale)), max(1, round(h * scale)))) if scale < 1.0 else frame
    sx, sy = w / resized.shape[1], h / resized.shape[0]

    boxes = []
    for result in detector.predict(resized):
        polys = result.get('dt_polys') if isinstance(result, dict) else result['dt_polys']
        if polys is None or len(polys) == 0:
            continue
        for poly in polys:
            pts = np.asarray(poly, dtype=np.float32)
            if pts.ndim != 2 or pts.shape[0] < 4:
                continue
            x1 = max(0, min(w - 1, int(math.floor(float(pts[:, 0].min()) * sx))))
            y1 = max(0, min(h - 1, int(math.floor(float(pts[:, 1].min()) * sy))))
            x2 = max(x1 + 1, min(w, int(math.ceil(float(pts[:, 0].max()) * sx))))
            y2 = max(y1 + 1, min(h, int(math.ceil(float(pts[:, 1].max()) * sy))))
            bw, bh = x2 - x1, y2 - y1
            if bw < 8 or bh < 6:
                continue
            if bh > h * 0.25 or (bw * bh) > (w * h * 0.35):
                continue
            boxes.append((x1, y1, x2, y2))
    return boxes


def _box_iou(a, b):
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    if inter <= 0:
        return 0.0
    area_a = max(1, (a[2] - a[0]) * (a[3] - a[1]))
    area_b = max(1, (b[2] - b[0]) * (b[3] - b[1]))
    return inter / float(area_a + area_b - inter)


def _same_track(a, b):
    if _box_iou(a, b) >= 0.15:
        return True
    ah, bh = max(1, a[3] - a[1]), max(1, b[3] - b[1])
    aw, bw = max(1, a[2] - a[0]), max(1, b[2] - b[0])
    v_ov = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    h_ov = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    if v_ov >= 0.50 * min(ah, bh) and min(ah, bh) / max(ah, bh) >= 0.45:
        acx, bcx = 0.5 * (a[0] + a[2]), 0.5 * (b[0] + b[2])
        if h_ov > 0 or abs(acx - bcx) <= 0.65 * max(aw, bw):
            return True
    return False


def _robust_union(boxes):
    """Compute union box while trimming extreme single-frame outliers when enough samples exist."""
    xs1 = np.array([b[0] for b in boxes], dtype=np.float32)
    ys1 = np.array([b[1] for b in boxes], dtype=np.float32)
    xs2 = np.array([b[2] for b in boxes], dtype=np.float32)
    ys2 = np.array([b[3] for b in boxes], dtype=np.float32)
    if len(boxes) >= 6:
        return (
            int(round(float(np.percentile(xs1, 5)))),
            int(round(float(np.percentile(ys1, 5)))),
            int(round(float(np.percentile(xs2, 95)))),
            int(round(float(np.percentile(ys2, 95)))),
        )
    return int(xs1.min()), int(ys1.min()), int(xs2.max()), int(ys2.max())


def _median_box(boxes):
    return (
        int(round(float(np.median([b[0] for b in boxes])))),
        int(round(float(np.median([b[1] for b in boxes])))),
        int(round(float(np.median([b[2] for b in boxes])))),
        int(round(float(np.median([b[3] for b in boxes])))),
    )


def _crop_edge_change(frames, hit_indices, box):
    """Estimate how much text content changes inside box across frames where it appears."""
    if len(hit_indices) < 2:
        return 0.0
    x1, y1, x2, y2 = box
    if x2 - x1 < 4 or y2 - y1 < 4:
        return 0.0
    edges = []
    for fi in hit_indices[:12]:
        crop = cv2.cvtColor(frames[fi][y1:y2, x1:x2], cv2.COLOR_BGR2GRAY)
        gx = cv2.Sobel(crop, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(crop, cv2.CV_32F, 0, 1, ksize=3)
        mag = cv2.magnitude(gx, gy)
        norm = float(np.percentile(mag, 95)) + 1e-5
        edges.append(np.clip(mag / norm, 0.0, 1.0))
    diffs = [float(np.mean(np.abs(edges[i] - edges[i - 1]))) for i in range(1, len(edges))]
    return float(np.median(diffs)) if diffs else 0.0


def classify_ocr_tracks(frames, per_frame_boxes, dims, want_types):
    """Cluster OCR detections temporally and separate subtitles from text watermarks."""
    w, h = dims
    n_frames = max(1, len(frames))
    tracks = []  # each: {'rep': box, 'items': [(frame_idx, box), ...]}

    for fi, boxes in enumerate(per_frame_boxes):
        for box in boxes:
            matched = None
            best_score = -1.0
            for tr in tracks:
                if _same_track(tr['rep'], box):
                    score = _box_iou(tr['rep'], box) + 0.01
                    if score > best_score:
                        best_score = score
                        matched = tr
            if matched is None:
                tracks.append({'rep': box, 'items': [(fi, box)]})
            else:
                matched['items'].append((fi, box))
                matched['rep'] = _median_box([b for _, b in matched['items']])

    min_hits = 1 if n_frames <= 3 else 2
    classified = []

    for tr in tracks:
        hit_frames = sorted({fi for fi, _ in tr['items']})
        hits = len(hit_frames)
        if hits < min_hits:
            continue
        boxes = [b for _, b in tr['items']]
        med = _median_box(boxes)
        union = _robust_union(boxes)

        presence = hits / float(n_frames)
        widths = np.array([b[2] - b[0] for b in boxes], dtype=np.float32)
        centers_x = np.array([0.5 * (b[0] + b[2]) for b in boxes], dtype=np.float32)
        width_cv = float(widths.std() / max(1.0, widths.mean()))
        cx_std = float(centers_x.std() / max(1.0, w))

        med_w, med_h = max(1, med[2] - med[0]), max(1, med[3] - med[1])
        norm_x1, norm_y1 = med[0] / w, med[1] / h
        norm_x2, norm_y2 = med[2] / w, med[3] / h
        norm_cx = 0.5 * (norm_x1 + norm_x2)
        norm_cy = 0.5 * (norm_y1 + norm_y2)
        norm_w = med_w / w

        edge_change = _crop_edge_change(frames, hit_frames, med)
        is_static_shape = (width_cv <= 0.14 and cx_std <= 0.035)
        is_static_content = (is_static_shape and edge_change <= 0.16)

        in_top_corner = (norm_cy < 0.24 and (norm_cx < 0.36 or norm_cx > 0.64)) or (norm_y2 < 0.16 and norm_w < 0.55)
        in_bottom_corner = norm_cy > 0.72 and (norm_cx < 0.28 or norm_cx > 0.72) and norm_w < 0.42
        in_side_edge = ((norm_x1 < 0.06 and norm_x2 < 0.35) or (norm_x2 > 0.94 and norm_x1 > 0.65)) and norm_w < 0.36
        in_corner = in_top_corner or in_bottom_corner or in_side_edge

        in_subtitle_band = (
            0.45 <= norm_cy <= 0.96
            and (0.20 <= norm_cx <= 0.80 or norm_w >= 0.42)
            and med_w >= med_h * 1.05
        )

        kind = None
        if in_corner and presence >= 0.30 and (is_static_shape or norm_w < 0.38):
            kind = 'watermark'
        elif not in_subtitle_band and presence >= 0.45 and is_static_content and norm_w < 0.48:
            kind = 'watermark'
        elif in_subtitle_band and presence >= 0.12:
            if in_bottom_corner and is_static_content and presence >= 0.55:
                kind = 'watermark'
            else:
                kind = 'subtitle'
        elif 0.35 <= norm_cy <= 0.96 and med_w >= med_h * 1.2 and presence >= 0.20 and (width_cv >= 0.10 or edge_change >= 0.12):
            kind = 'subtitle'
        elif norm_cy < 0.28 and 0.25 <= norm_cx <= 0.75 and presence >= 0.25 and (width_cv >= 0.14 or edge_change >= 0.16):
            kind = 'subtitle'

        if kind is None or kind not in want_types:
            continue

        conf = min(0.99, round(0.55 + 0.40 * min(1.0, presence) + (0.04 if hits >= 4 else 0.0), 2))
        classified.append({
            'type': kind,
            'roi': list(union),
            'confidence': conf,
            'source': 'ocr',
            'hits': hits,
        })

    return classified


def detect_static_watermarks(frames, dims, existing_items):
    """Detect static opaque or translucent graphic logos in corner/edge zones via temporal median gradients."""
    w, h = dims
    if len(frames) < 4:
        return []

    max_side = 640
    scale = min(1.0, max_side / max(w, h))
    sw, sh = max(16, round(w * scale)), max(16, round(h * scale))
    grays = np.stack([
        cv2.cvtColor(cv2.resize(f, (sw, sh), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY).astype(np.float32)
        for f in frames
    ], axis=0)

    # Guard against still-image / zero-motion videos where static background would look like a watermark.
    frame_diffs = np.mean(np.abs(np.diff(grays, axis=0)), axis=(1, 2))
    if float(np.median(frame_diffs)) < 2.2:
        return []

    # Build corner & top-edge search mask (exclude center content and already-detected subtitles).
    search = np.zeros((sh, sw), dtype=np.uint8)
    cw, ch_top, ch_bot = int(round(sw * 0.33)), int(round(sh * 0.25)), int(round(sh * 0.24))
    search[:ch_top, :cw] = 255
    search[:ch_top, sw - cw:] = 255
    search[sh - ch_bot:, :cw] = 255
    search[sh - ch_bot:, sw - cw:] = 255
    search[:int(round(sh * 0.14)), :] = 255

    for item in existing_items:
        if item['type'] == 'subtitle':
            x1, y1, x2, y2 = item['roi']
            sx1, sy1 = max(0, int(x1 * scale) - 4), max(0, int(y1 * scale) - 4)
            sx2, sy2 = min(sw, int(x2 * scale) + 4), min(sh, int(y2 * scale) + 4)
            search[sy1:sy2, sx1:sx2] = 0

    # Temporal median of signed gradients isolates static opaque & translucent overlays over moving background.
    gxs = np.empty_like(grays)
    gys = np.empty_like(grays)
    mags = np.empty_like(grays)
    for i in range(len(grays)):
        gx = cv2.Sobel(grays[i], cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(grays[i], cv2.CV_32F, 0, 1, ksize=3)
        gxs[i] = gx
        gys[i] = gy
        mags[i] = cv2.magnitude(gx, gy)

    med_gx = np.median(gxs, axis=0)
    med_gy = np.median(gys, axis=0)
    persistent_mag = cv2.magnitude(med_gx, med_gy)
    edge_support = np.mean(mags >= 22.0, axis=0)

    # Also require sign consistency: |median(grad)| / (median(|grad|) + eps) is near 1 for a static overlay.
    med_abs_mag = np.median(mags, axis=0)
    coherence = persistent_mag / (med_abs_mag + 1e-4)

    mask = ((persistent_mag >= 18.0) & (edge_support >= 0.65) & (coherence >= 0.68) & (search > 0)).astype(np.uint8) * 255
    if not np.any(mask):
        return []

    # Remove 1-2px border frame artifacts.
    border = 2
    mask[:border, :] = 0
    mask[-border:, :] = 0
    mask[:, :border] = 0
    mask[:, -border:] = 0

    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (7, 5))
    closed = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    count, _, stats, _ = cv2.connectedComponentsWithStats(closed, connectivity=8)

    sx, sy = w / float(sw), h / float(sh)
    frame_area = float(w * h)
    found = []
    for idx in range(1, count):
        bx, by, bw, bh, area_px = [int(v) for v in stats[idx]]
        if bw < 6 or bh < 6 or area_px < 20:
            continue
        # Reject full-width / full-height letterbox borders.
        if bw >= sw * 0.45 or bh >= sh * 0.28:
            continue
        x1 = max(0, int(math.floor(bx * sx)))
        y1 = max(0, int(math.floor(by * sy)))
        x2 = min(w, int(math.ceil((bx + bw) * sx)))
        y2 = min(h, int(math.ceil((by + bh) * sy)))
        rw, rh = x2 - x1, y2 - y1
        box_area = rw * rh
        if rw < 14 or rh < 12 or box_area < frame_area * 0.0004 or box_area > frame_area * 0.06:
            continue
        aspect = rw / float(max(1, rh))
        if aspect < 0.2 or aspect > 8.0:
            continue
        # Ensure the surrounding ring around this box actually has temporal motion (not a frozen static shot corner).
        rx1, ry1 = max(0, bx - 12), max(0, by - 12)
        rx2, ry2 = min(sw, bx + bw + 12), min(sh, by + bh + 12)
        ring = grays[:, ry1:ry2, rx1:rx2]
        if ring.size:
            ring_motion = float(np.median(np.abs(np.diff(ring, axis=0))))
            if ring_motion < 1.2:
                continue
        mean_coh = float(np.mean(coherence[by:by + bh, bx:bx + bw][mask[by:by + bh, bx:bx + bw] > 0]))
        found.append({
            'type': 'watermark',
            'roi': [x1, y1, x2, y2],
            'confidence': min(0.95, round(0.55 + 0.35 * min(1.0, mean_coh), 2)),
            'source': 'static_gradient',
        })
    return found


def _should_merge(a, b, dims):
    if a['type'] != b['type']:
        return False
    w, h = dims
    ax1, ay1, ax2, ay2 = a['roi']
    bx1, by1, bx2, by2 = b['roi']
    ah, bh = max(1, ay2 - ay1), max(1, by2 - by1)
    v_gap = max(0, max(ay1, by1) - min(ay2, by2))
    h_gap = max(0, max(ax1, bx1) - min(ax2, bx2))

    if a['type'] == 'subtitle':
        acx, bcx = 0.5 * (ax1 + ax2), 0.5 * (bx1 + bx2)
        return v_gap <= max(24, int(1.8 * max(ah, bh))) and (h_gap <= int(0.12 * w) or abs(acx - bcx) <= 0.25 * w)

    # Watermark: merge icon + adjacent handle text in the same corner.
    return v_gap <= max(24, int(1.4 * max(ah, bh))) and h_gap <= max(32, int(0.08 * w))


def merge_and_pad(items, dims):
    """Merge adjacent fragments of the same type and apply safe padding."""
    w, h = dims
    merged = [dict(item, roi=list(item['roi']), sources={item['source']}) for item in items]

    changed = True
    while changed:
        changed = False
        out = []
        used = [False] * len(merged)
        for i in range(len(merged)):
            if used[i]:
                continue
            cur = merged[i]
            used[i] = True
            for j in range(i + 1, len(merged)):
                if used[j]:
                    continue
                if _should_merge(cur, merged[j], dims):
                    ax1, ay1, ax2, ay2 = cur['roi']
                    bx1, by1, bx2, by2 = merged[j]['roi']
                    cur['roi'] = [min(ax1, bx1), min(ay1, by1), max(ax2, bx2), max(ay2, by2)]
                    cur['confidence'] = max(cur['confidence'], merged[j]['confidence'])
                    cur['sources'] |= merged[j]['sources']
                    used[j] = True
                    changed = True
            out.append(cur)
        merged = out

    results = []
    for item in merged:
        x1, y1, x2, y2 = item['roi']
        if item['type'] == 'subtitle':
            px = max(12, int(round(w * 0.03)))
            py = max(8, int(round(h * 0.015)))
        else:
            px = max(8, int(round(min(w, h) * 0.012)))
            py = px
        x1 = max(0, x1 - px)
        y1 = max(0, y1 - py)
        x2 = min(w, x2 + px)
        y2 = min(h, y2 + py)
        if x2 - x1 < 2:
            x2 = min(w, x1 + 2)
            x1 = max(0, x2 - 2)
        if y2 - y1 < 2:
            y2 = min(h, y1 + 2)
            y1 = max(0, y2 - 2)
        source_label = '+'.join(sorted(item['sources']))
        results.append({
            'type': item['type'],
            'roi': [int(x1), int(y1), int(x2), int(y2)],
            'confidence': round(float(item['confidence']), 2),
            'source': source_label,
        })

    # Stable deterministic order: subtitles first (top-to-bottom), then watermarks (top-to-bottom, left-to-right).
    results.sort(key=lambda r: (0 if r['type'] == 'subtitle' else 1, r['roi'][1], r['roi'][0]))
    return results


def format_output(items, dims, sample_count, elapsed_seconds, ocr_device='cpu'):
    w, h = dims
    areas = []
    regions = []
    for item in items:
        x1, y1, x2, y2 = item['roi']
        nx1 = round(x1 / float(w), 4)
        ny1 = round(y1 / float(h), 4)
        nx2 = round(x2 / float(w), 4)
        ny2 = round(y2 / float(h), 4)
        areas.append({
            'x1': nx1,
            'y1': ny1,
            'x2': nx2,
            'y2': ny2,
            'erasureType': item['type'],
            'area': f'{nx1:.2f} {ny1:.2f} {nx2:.2f} {ny2:.2f}',
            'confidence': item['confidence'],
            'source': item['source'],
        })
        regions.append({'type': item['type'], 'roi': [x1, y1, x2, y2]})

    types_found = {r['type'] for r in regions}
    recommended = 'pro' if 'watermark' in types_found else ('lite' if 'subtitle' in types_found else None)
    return {
        'dimensions': [int(w), int(h)],
        'sample_frames': int(sample_count),
        'ocr_device': ocr_device,
        'elapsed_seconds': round(float(elapsed_seconds), 2),
        'areas': areas,
        'regions': regions,
        'recommended_mode': recommended,
    }


def detect_video_regions(video_path, *, types=('subtitle', 'watermark'), max_samples=24, detector=None, device=None):
    """Detect subtitle and watermark regions in a video file."""
    started = time.monotonic()
    want_types = {t for t in types if t in ('subtitle', 'watermark')}
    if not want_types:
        raise ValueError('types 须包含 subtitle 或 watermark')

    frames, _, dims, _, _ = sample_video_frames(video_path, max_samples=max_samples)
    if detector is None:
        detector = load_ocr_detector(device=device)
    ocr_device = getattr(detector, 'inference_device', 'cpu')

    per_frame_boxes = [detect_ocr_boxes(frame, detector) for frame in frames]
    all_ocr_items = classify_ocr_tracks(frames, per_frame_boxes, dims, {'subtitle', 'watermark'})
    items = [item for item in all_ocr_items if item['type'] in want_types]

    if 'watermark' in want_types:
        static_items = detect_static_watermarks(frames, dims, all_ocr_items)
        items.extend(static_items)

    final_items = merge_and_pad(items, dims)
    return format_output(final_items, dims, len(frames), time.monotonic() - started, ocr_device=ocr_device)


def parse_types(raw):
    text = (raw or 'all').strip().lower()
    if text in ('all', 'both', ''):
        return ('subtitle', 'watermark')
    parts = [p.strip() for p in text.split(',') if p.strip()]
    valid = [p for p in parts if p in ('subtitle', 'watermark')]
    if not valid or len(valid) != len(parts):
        raise ValueError('types 仅支持 all、subtitle、watermark')
    return tuple(dict.fromkeys(valid))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('video', type=Path, help='Video file path')
    parser.add_argument('--types', default='all', help='all | subtitle | watermark | subtitle,watermark')
    parser.add_argument('--max-samples', type=int, default=24, help='Number of sampled frames (2-60)')
    parser.add_argument('--device', default=None, help='cuda | cpu (default uses DETECT_DEVICE/LITE_DEVICE)')
    parser.add_argument('--output', type=Path, default=None, help='Optional JSON output file path')
    args = parser.parse_args(argv)
    try:
        result = detect_video_regions(
            args.video,
            types=parse_types(args.types),
            max_samples=args.max_samples,
            device=args.device,
        )
        encoded = json.dumps(result, ensure_ascii=False, separators=(',', ':'))
        if args.output is not None:
            args.output.write_text(encoded, encoding='utf-8')
        else:
            print(encoded)
        return 0
    except Exception as exc:
        print(json.dumps({'error': str(exc)}, ensure_ascii=False), file=sys.stderr)
        return 1


if __name__ == '__main__':
    sys.exit(main())
