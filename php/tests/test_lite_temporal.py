import json
import sys
import unittest
from pathlib import Path

import numpy as np

PHP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PHP / "inference"))
from lite import LiteOptions
from lite_temporal import TemporalStabilizer


class TemporalTests(unittest.TestCase):
    def test_new_lite_plans_enable_stabilization(self):
        catalog = json.loads((PHP / "product_modes.json").read_text())
        self.assertTrue(
            LiteOptions(**catalog["parameters"]["lite"]).temporal_stabilization
        )
        self.assertFalse(LiteOptions().temporal_stabilization)

    def test_stream_preserves_order_edges_and_stops_at_a_cut(self):
        regions = [(24, 33, 78, 59), (90, 33, 139, 61)]
        stream = TemporalStabilizer(regions, 160, 96)
        frames = []
        output = []
        for level in [65, 86, 65, 86, 65, 220]:
            source = np.full((96, 160, 3), 75 if level < 200 else 220, np.uint8)
            restored = source.copy()
            for x, y, r, b in regions:
                source[y:b, x:r] = 255
                restored[y:b, x:r] = level
            frames.append(restored.copy())
            result = stream.push(stream.snapshot(source), restored)
            if result is not None:
                output.append(result)
        output.append(stream.flush())
        self.assertEqual(len(output), len(frames))
        self.assertIsNone(stream.flush())
        outside = np.ones((96, 160), bool)
        for x, y, r, b in regions:
            outside[y:b, x:r] = False
            self.assertLess(np.mean(output[1][y:b, x:r]), 86)
        for a, b in zip(output, frames):
            np.testing.assert_array_equal(a[outside], b[outside])
        np.testing.assert_array_equal(output[-1], frames[-1])

    def test_one_frame_and_small_region(self):
        for shape in [(1, 9), (16, 16)]:
            h, w = shape
            stream = TemporalStabilizer([(0, 0, w, h)], w, h)
            frame = np.full((h, w, 3), 120, np.uint8)
            src = np.zeros_like(frame)
            self.assertIsNone(stream.push(stream.snapshot(src), frame))
            np.testing.assert_array_equal(stream.flush(), frame)
            stream.push(stream.snapshot(src), frame)
            np.testing.assert_array_equal(
                stream.push(stream.snapshot(src), frame), frame
            )
            np.testing.assert_array_equal(stream.flush(), frame)
