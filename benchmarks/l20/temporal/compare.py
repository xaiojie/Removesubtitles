"""Local A/B study on archived inputs and frozen Lite outputs. Clean targets are evaluation-only."""

import argparse
import csv
import json
import os
import random
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

cv2.setNumThreads(1)
cv2.ocl.setUseOpenCL(False)
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "php/inference"))
from lite_temporal import Panel, connection, gray, rects, stabilize, thumb, warp

NAMES = {"U02": "游戏解说", "N03": "工程机械", "R01": "采茶片尾", "G01": "森林倒影"}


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
            [Panel(src[area][inner], base[area], inner) for area, inner in areas],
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
