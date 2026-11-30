"""Motion-aligned stabilization of repaired Lite subtitle regions."""

import cv2
import numpy as np

DIS = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_FAST)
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
        diff = cv2.absdiff(source, restored[inner]).max(2)
        # Grow only locally around strong differences; lossy compression alone often changes a few levels.
        logical = np.zeros(restored.shape[:2], np.uint8)
        logical[inner] = (diff > 23).astype("uint8") * 255
        supported = cv2.morphologyEx(logical, cv2.MORPH_CLOSE, KERNEL)
        supported = cv2.dilate(supported, KERNEL)
        alpha = cv2.GaussianBlur(supported, (7, 7), 1.4).astype("float32") / 255
        self.alpha = np.zeros_like(alpha)
        self.alpha[inner] = alpha[inner]
        self.active = cv2.countNonZero(logical) > 30
        self.small = (
            cv2.resize(
                gray(restored), None, fx=0.40, fy=0.40, interpolation=cv2.INTER_AREA
            )
            if min(restored.shape[:2]) >= 2
            else gray(restored)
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
    if min(a.small.shape) < 12 or max(a.small.shape) < 32:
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


class TemporalStabilizer:
    """Stream repairs across OCR batches with a single frame of lookahead."""

    def __init__(self, regions, width, height):
        self.areas = rects(regions, width, height)
        self.previous = None
        self.pending = None

    def snapshot(self, frame):
        return [frame[area][inner].copy() for area, inner in self.areas]

    def push(self, originals, repaired):
        panels = [
            Panel(source, repaired[area], inner)
            for source, (area, inner) in zip(originals, self.areas)
        ]
        thumbnail = thumb(repaired)
        if self.pending is not None:
            _, last_thumbnail, last_panels = self.pending
            if np.mean(cv2.absdiff(last_thumbnail, thumbnail)) < 17:
                for current, following in zip(last_panels, panels):
                    connection(current, following)
        ready = self._finish(panels)
        self.pending = (repaired, thumbnail, panels)
        return ready

    def _finish(self, following):
        if self.pending is None:
            return None
        frame, _, panels = self.pending
        result = frame.copy() if any(panel.active for panel in panels) else frame
        for index, ((area, _), panel) in enumerate(zip(self.areas, panels)):
            previous_panel = self.previous[index] if self.previous is not None else None
            next_panel = following[index] if following is not None else None
            stabilize(panel, previous_panel, next_panel)
            if panel.active:
                np.copyto(
                    result[area], panel.fixed, where=(panel.alpha > 0)[:, :, None]
                )
            panel.forward = panel.backward = None
        self.previous = panels
        return result

    def flush(self):
        last = self._finish(None)
        self.pending = self.previous = None
        return last
