"""Local A/B study on archived inputs and frozen Lite outputs. Clean targets are evaluation-only."""

import argparse
import csv
import json
import os
import random
import subprocess
from pathlib import Path

import cv2
import numpy as np

cv2.setNumThreads(1)
cv2.ocl.setUseOpenCL(False)
DIS = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_FAST)
NAMES = {"U02": "游戏解说", "N03": "工程机械", "R01": "采茶片尾", "G01": "森林倒影"}
KERNEL = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))


def gray(x):
    return cv2.cvtColor(x, cv2.COLOR_BGR2GRAY)


def warp(x, coords):
    return cv2.remap(x, coords, None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def thumb(im):
    return cv2.resize(gray(im), (96, 54), interpolation=cv2.INTER_AREA)


def rects(rois, w, h):
    result = []
    for x, y, r, b in rois:
        l, t = max(0, x - 24), max(0, y - 24)
        r0, b0 = min(w, r + 24), min(h, b + 24)
        result.append((np.s_[t:b0, l:r0], np.s_[y - t : b - t, x - l : r - l]))
    return result


class Panel:
    def __init__(self, source, restored, inner):
        self.image = restored
        diff = cv2.absdiff(source, restored).max(2)
        # Grow only locally around strong differences; lossy compression alone often changes a few levels.
        logical = np.zeros_like(diff)
        logical[inner] = (diff[inner] > 23).astype("uint8") * 255
        supported = cv2.morphologyEx(logical, cv2.MORPH_CLOSE, KERNEL)
        supported = cv2.dilate(supported, KERNEL)
        alpha = cv2.GaussianBlur(supported, (7, 7), 1.4).astype("float32") / 255
        self.alpha = np.zeros_like(alpha)
        self.alpha[inner] = alpha[inner]
        self.active = cv2.countNonZero(logical) > 30
        self.small = cv2.resize(
            gray(restored), None, fx=0.40, fy=0.40, interpolation=cv2.INTER_AREA
        )
        self.small_mask = cv2.resize(
            self.alpha, self.small.shape[::-1], interpolation=cv2.INTER_AREA
        )
        self.fixed = restored
        self.forward = None
        self.backward = None


def field(a, b):
    flow = DIS.calc(a.small, b.small, None)
    # In a fill, artificial texture can suggest its own apparent motion. Prefer motion measured on nearby unedited pixels.
    votes = (1 - a.small_mask) ** 2
    support = cv2.GaussianBlur(votes, (0, 0), 4.8)
    trusted = (
        cv2.GaussianBlur(flow * votes[:, :, None], (0, 0), 4.8)
        / np.maximum(support, 0.01)[:, :, None]
    )
    weight = np.minimum(1, support * 3) * a.small_mask
    return flow + (trusted - flow) * weight[:, :, None]


def connection(a, b):
    if not (a.active or b.active):
        return
    ab, ba = field(a, b), field(b, a)
    sh, sw = a.small.shape
    grid = np.stack(np.meshgrid(np.arange(sw), np.arange(sh)), axis=-1).astype(
        "float32"
    )
    for start, end, flow, back in [(a, b, ab, ba), (b, a, ba, ab)]:
        coords = grid + flow
        roundtrip = np.linalg.norm(flow + warp(back, coords), axis=2)
        delta = cv2.absdiff(start.small, warp(end.small, coords)).astype("float32")
        # Local appearance agreement, forward/backward tracking and in-frame coordinates.
        local = cv2.GaussianBlur(delta, (0, 0), 2)
        conf = (
            np.clip(1 - roundtrip / 2.25, 0, 1)
            * np.clip((39 - local) / 30, 0, 1)
            * (
                (coords[:, :, 0] >= 1)
                & (coords[:, :, 0] < sw - 1)
                & (coords[:, :, 1] >= 1)
                & (coords[:, :, 1] < sh - 1)
            )
        )
        h, w = start.image.shape[:2]
        motion = cv2.resize(flow, (w, h)) * np.array([w / sw, h / sh], np.float32)
        fullgrid = np.stack(np.meshgrid(np.arange(w), np.arange(h)), axis=-1).astype(
            "float32"
        )
        if start is a:
            a.forward = (fullgrid + motion, cv2.resize(conf, (w, h)))
        else:
            b.backward = (fullgrid + motion, cv2.resize(conf, (w, h)))


def stabilize(panel, prev, nxt):
    if not panel.active:
        return
    current = panel.image
    accum = np.zeros_like(current, dtype=np.float32)
    weights = np.ones(current.shape[:2], np.float32)
    for other, key, strength in [(prev, "backward", 2.4), (nxt, "forward", 1.15)]:
        link = getattr(panel, key, None)
        if other is None or link is None:
            continue
        coords, conf = link
        donor = warp(other.fixed if key == "backward" else other.image, coords)
        delta = donor.astype("float32") - current
        distance = cv2.GaussianBlur(np.max(np.abs(delta), axis=2), (0, 0), 2.0)
        agreement = np.clip((47 - distance) / 38, 0, 1)
        # Correct low-frequency color/shape flicker without averaging away the current frame's fine texture.
        smooth = cv2.GaussianBlur(delta, (0, 0), 1.65)
        preserved = 1 - warp(other.alpha, coords)
        correction = smooth + (delta - smooth) * (0.14 + 0.66 * preserved[:, :, None])
        weight = strength * conf * agreement
        accum += np.clip(correction, -32, 32) * weight[:, :, None]
        weights += weight
    result = current.astype("float32") + accum * (panel.alpha / weights)[:, :, None]
    panel.fixed = np.clip(np.rint(result), 0, 255).astype("uint8")


def video(path):
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise OSError(path)
    return cap


def compare(clip, data, media, output, side):
    output.mkdir(exist_ok=True, parents=True)
    with (data / "素材清单.csv").open(encoding="utf-8-sig", newline="") as manifest:
        row = next(r for r in csv.DictReader(manifest) if r["编号"] == clip)
    original = video(data / row["片段路径"])
    dst = media / f"trials/{clip}-lama-v6/result.mp4"
    baseline = video(dst)
    w, h = [
        int(baseline.get(key))
        for key in (cv2.CAP_PROP_FRAME_WIDTH, cv2.CAP_PROP_FRAME_HEIGHT)
    ]
    areas = rects(json.loads(row["字幕选框"]), w, h)
    n = int(row["帧数"])
    pre = [0.0, 0.0, 0.0, 0.0]
    reference = video(media / "干净参考/G01.mp4") if clip == "G01" else None
    gstats = np.zeros((2, 4))
    ref_counts = np.zeros(2)
    old_eval = None
    writer = None
    side = side or random.SystemRandom().choice(["left", "right"])
    if clip != "G01":
        out = output / f"{clip}_{NAMES[clip]}_AB.mp4"
        tmp = out.with_name(out.stem + ".part.mp4")
        writer = subprocess.Popen(
            [
                "ffmpeg",
                "-nostdin",
                "-loglevel",
                "error",
                "-y",
                "-f",
                "rawvideo",
                "-pix_fmt",
                "bgr24",
                "-s",
                f"{2 * w}x{h}",
                "-r",
                row["帧率"],
                "-i",
                "pipe:0",
                "-i",
                str(dst),
                "-map",
                "0:v",
                "-map",
                "1:a:0?",
                "-threads",
                "3",
                "-c:v",
                "libx264",
                "-preset",
                "veryfast",
                "-crf",
                "16",
                "-colorspace",
                "bt709",
                "-color_trc",
                "bt709",
                "-color_primaries",
                "bt709",
                "-vf",
                "scale=out_color_matrix=bt709,format=yuv420p",
                "-c:a",
                "copy",
                "-movflags",
                "+faststart",
                str(tmp),
            ],
            stdin=subprocess.PIPE,
        )

    def read():
        ok, base = baseline.read()
        ok2, src = original.read()
        if ok != ok2:
            raise ValueError("mismatched frame count")
        if not ok:
            return None
        if src.shape != base.shape:
            src = cv2.resize(src, (w, h))
        return (
            base,
            src,
            thumb(base),
            [Panel(src[area], base[area], inner) for area, inner in areas],
        )

    prev = None
    cur = read()
    i = 0
    cuts = 0
    while cur is not None:
        nxt = read()
        if nxt:
            # At an edit or sudden large scene change, use no temporal donors across the boundary.
            if np.mean(cv2.absdiff(cur[2], nxt[2])) < 17:
                for a, b in zip(cur[3], nxt[3]):
                    connection(a, b)
            else:
                cuts += 1
        base, src, _, panels = cur
        result = base.copy()
        for j, ((area, inner), p) in enumerate(zip(areas, panels)):
            pp = prev[3][j] if prev else None
            stabilize(p, pp, nxt[3][j] if nxt else None)
            np.copyto(result[area], p.fixed, where=(p.alpha > 0)[:, :, None])
            if pp is not None and getattr(p, "backward", None) is not None:
                coords, conf = p.backward
                valid = (
                    (p.alpha > 0.75) & (warp(pp.alpha, coords) > 0.75) & (conf > 0.5)
                )
                if np.any(valid):
                    # Same motion field and same pixels for both versions; not an independent perceptual score.
                    for k, (c, old) in enumerate(
                        ((p.image, pp.image), (p.fixed, pp.fixed))
                    ):
                        e = cv2.absdiff(gray(c), warp(gray(old), coords))
                        pre[k] += np.sum(e[valid], dtype="float64")
                    pre[2] += np.count_nonzero(valid)
        if reference:
            ok, clean = reference.read()
            assert ok and clean.shape == base.shape
            # Evaluation only. Score the visible subtitle/plate against its known clean counterpart.
            dist = cv2.absdiff(src, clean).max(2)
            mask = np.zeros((h, w), bool)
            for area, inner in areas:
                mask[area][inner] = dist[area][inner] > 25
            ref = gray(clean).astype("float32")
            errors = []
            for k, f in enumerate((base, result)):
                luma = gray(f).astype("float32")
                err = luma - ref
                errors.append(err)
                gstats[k, 0] += np.abs(err[mask]).sum(dtype="float64")
                high = (luma - cv2.GaussianBlur(luma, (0, 0), 1.0)) - (
                    ref - cv2.GaussianBlur(ref, (0, 0), 1.0)
                )
                gstats[k, 1] += np.abs(high[mask]).sum(dtype="float64")
                if old_eval is not None:
                    both = mask & old_eval[0]
                    gstats[k, 2] += np.abs((err - old_eval[1][k])[both]).sum(
                        dtype="float64"
                    )
            ref_counts[0] += mask.sum()
            if old_eval is not None:
                ref_counts[1] += both.sum()
            old_eval = mask, errors
        if writer:
            pair = (result, base) if side == "left" else (base, result)
            writer.stdin.write(np.concatenate(pair, axis=1).tobytes())
        if prev is not None:
            for p in prev[3]:
                p.forward = None
                p.backward = None
        prev, cur = cur, nxt
        i += 1
        if i % 200 == 0:
            print(clip, i, flush=True)
    assert i == n
    if writer:
        writer.stdin.close()
        if writer.wait() != 0:
            raise RuntimeError(f"FFmpeg failed to write {out}")
        os.replace(tmp, out)
    stats = {
        "clip": clip,
        "frames": i,
        "cuts_or_large_changes": cuts,
        "variant_side": side,
        "paired_pixel_samples": int(pre[2]),
        "aligned_luma_change": [v / pre[2] for v in pre[:2]],
    }
    if reference:
        stats["clean_reference_luma_MAE"] = (gstats[:, 0] / ref_counts[0]).tolist()
        stats["clean_reference_high_frequency_MAE"] = (
            gstats[:, 1] / ref_counts[0]
        ).tolist()
        stats["clean_reference_delta_MAE"] = (gstats[:, 2] / ref_counts[1]).tolist()
    (output / f"{clip}.json").write_text(json.dumps(stats, indent=2))
    print(stats, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("clip", choices=sorted(NAMES))
    parser.add_argument(
        "--data",
        type=Path,
        required=True,
        help="Directory with 素材清单.csv and the original clips",
    )
    parser.add_argument(
        "--media",
        type=Path,
        required=True,
        help="Archive directory containing trials/ and 干净参考/",
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Directory for the A/B video and measured results",
    )
    parser.add_argument(
        "--side",
        choices=("left", "right"),
        help="Fix which side displays the candidate",
    )
    args = parser.parse_args()
    compare(args.clip, args.data, args.media, args.output, args.side)
