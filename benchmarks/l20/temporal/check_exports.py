"""Check the R01 and N03 A/B exports against the original clips."""

import argparse
import csv, json
from pathlib import Path
import cv2, numpy as np
from compare import gray, video


def check_r01(source, pair):
    origin = video(source)
    ab = video(pair)
    start = 716
    for cap in (origin, ab):
        cap.set(cv2.CAP_PROP_POS_FRAMES, start)
    scores = []

    def yellow(x):
        b, g, r = cv2.split(
            cv2.resize(
                x[629:743, 56:666],
                (560, round(114 * 560 / 610)),
                interpolation=cv2.INTER_AREA,
            ).astype("int16")
        )
        return (r > 210) & (g > 205) & (b < 220) & (r - b > 18) & (g - b > 16)

    for i in range(start, 821):
        ok, s = origin.read()
        yes, q = ab.read()
        assert ok and yes
        truth = yellow(s)
        assert truth.sum() > 1000
        scores.append(
            [(yellow(a) & truth).sum() / truth.sum() for a in np.hsplit(q, 2)]
        )
    return dict(
        frames=len(scores), maximum=np.max(scores, axis=0).tolist(), last=scores[-1]
    )


def check_n03(source, pair):
    origin = video(source)
    ab = video(pair)
    origin.set(cv2.CAP_PROP_POS_FRAMES, 620)
    ok, s = origin.read()
    assert ok
    ref = gray(cv2.resize(s, (968, 544)))
    for cap in (ab, origin):
        cap.set(cv2.CAP_PROP_POS_FRAMES, 559)
    row = np.s_[469:523, 234:725]
    bolt = np.s_[468:519, 519:607]
    ctr = [[], []]
    bolts = [[], []]
    errors = [[], []]
    contour = cv2.Canny(ref[bolt], 23, 55) > 0
    for i in range(559, 619):
        ok, s = origin.read()
        yes, q = ab.read()
        assert ok and yes
        src = gray(cv2.resize(s, (968, 544)))[row]
        ink = (src >= 165) & (src.astype("int16") - ref[row] >= 65)
        for k, a in enumerate(np.hsplit(q, 2)):
            l = gray(a)
            rem = (l[row] >= 145) & (l[row].astype("int16") - ref[row] >= 45)
            for band in (slice(0, 26), slice(28, 54)):
                active = ink[band]
                if active.sum() >= 65:
                    ctr[k].append(rem[band][active].mean())
            edges = (
                cv2.dilate(cv2.Canny(l[bolt], 23, 55), np.ones((5, 5), np.uint8)) > 0
            )
            bolts[k].append(edges[contour].mean())
            errors[k].append(cv2.absdiff(l[bolt], ref[bolt]).mean())
    return dict(
        n_eligible=[len(v) for v in ctr],
        stroke_failures=[int((np.array(v) >= 0.25).sum()) for v in ctr],
        bolt_mae=np.mean(errors, axis=1).tolist(),
        bolt_edge_med=np.median(bolts, axis=1).tolist(),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data",
        type=Path,
        required=True,
        help="Directory with 素材清单.csv and original clips",
    )
    parser.add_argument(
        "--videos", type=Path, required=True, help="Directory with the A/B videos"
    )
    parser.add_argument(
        "--output", type=Path, required=True, help="Path for the export checks JSON"
    )
    args = parser.parse_args()
    with (args.data / "素材清单.csv").open(encoding="utf-8-sig", newline="") as fp:
        sources = {r["编号"]: args.data / r["片段路径"] for r in csv.DictReader(fp)}
    result = {
        "N03_left_right": check_n03(
            sources["N03"], args.videos / "N03_工程机械_AB.mp4"
        ),
        "R01_left_right": check_r01(
            sources["R01"], args.videos / "R01_采茶片尾_AB.mp4"
        ),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2))
    print(result)
