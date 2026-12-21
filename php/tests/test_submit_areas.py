"""End-to-end HTTP tests for normalized production `areas` submission and pixel conversion."""

import json
import os
import shutil
import socket
import subprocess
import tempfile
import time
import unittest
import urllib.request
from pathlib import Path

PHP = Path(__file__).resolve().parents[1]


class SubmitAreasTests(unittest.TestCase):
    def setUp(self):
        if not all(shutil.which(t) for t in ('php', 'curl', 'ffmpeg', 'ffprobe')):
            self.skipTest('php, curl, ffmpeg, ffprobe are required')
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.data = self.root / 'queue'
        self.data.mkdir()
        self.video = self.root / 'sample.mp4'
        subprocess.run([
            'ffmpeg', '-nostdin', '-v', 'error', '-f', 'lavfi',
            '-i', 'color=c=black:s=100x200:r=5:d=0.4', '-c:v', 'libx264', str(self.video),
        ], check=True)
        with socket.socket() as sock:
            sock.bind(('127.0.0.1', 0))
            port = sock.getsockname()[1]
        self.base = f'http://127.0.0.1:{port}'
        self.server = subprocess.Popen(
            ['php', '-S', f'127.0.0.1:{port}', '-t', str(PHP / 'public'), str(PHP / 'public/index.php')],
            env={**os.environ, 'SUBTITLE_DATA_DIR': str(self.data)},
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        self.addCleanup(self._stop)
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        for _ in range(80):
            try:
                with opener.open(self.base + '/api/modes', timeout=2) as r:
                    if r.status == 200:
                        break
            except OSError:
                time.sleep(0.04)

    def _stop(self):
        self.server.terminate()
        try:
            self.server.wait(timeout=5)
        except subprocess.TimeoutExpired:
            self.server.kill()

    def post_job(self, fields):
        cmd = ['curl', '--noproxy', '*', '-sS', '-w', '\n%{http_code}', '-F', f'video=@{self.video}']
        for key, value in fields.items():
            cmd += ['-F', f'{key}={value}']
        body, code = subprocess.check_output([*cmd, self.base + '/api/jobs'], text=True).rsplit('\n', 1)
        return int(code), json.loads(body)

    def test_production_areas_payload_converts_to_pixels(self):
        areas = [{
            'x1': 0.1, 'y1': 0.59, 'x2': 0.9, 'y2': 0.79,
            'erasureType': 'subtitle', 'area': '0.10 0.59 0.90 0.79',
        }]
        code, res = self.post_job({'mode': 'lite', 'areas': json.dumps(areas)})
        self.assertEqual(code, 202, res)
        self.assertEqual(res['dimensions'], [100, 200])
        self.assertEqual(res['regions'], [{'type': 'subtitle', 'roi': [10, 118, 90, 158]}])
        saved = json.loads((self.data / res['id'] / 'request.json').read_text())
        self.assertEqual(saved['regions'], [{'type': 'subtitle', 'roi': [10, 118, 90, 158]}])
        self.assertEqual(saved['areas'], areas)

    def test_area_string_fallback_and_watermark_tier_check(self):
        areas = [{'erasureType': 'watermark', 'area': '0.20 0.10 0.80 0.30'}]
        code_lite, err = self.post_job({'mode': 'lite', 'areas': json.dumps(areas)})
        self.assertEqual(code_lite, 422, err)
        code_pro, res = self.post_job({'mode': 'pro', 'areas': json.dumps(areas)})
        self.assertEqual(code_pro, 202, res)
        self.assertEqual(res['regions'], [{'type': 'watermark', 'roi': [20, 20, 80, 60]}])

    def test_invalid_areas_and_legacy_regions_compatibility(self):
        for bad in (
            [{'x1': 0.1, 'y1': 0.5, 'x2': 1.2, 'y2': 0.8, 'erasureType': 'subtitle'}],
            [{'x1': 0.8, 'y1': 0.5, 'x2': 0.2, 'y2': 0.8, 'erasureType': 'subtitle'}],
            [{'x1': 0.1, 'y1': 0.5, 'x2': 0.9, 'y2': 0.8, 'erasureType': 'other'}],
            [],
        ):
            code, _ = self.post_job({'mode': 'lite', 'areas': json.dumps(bad)})
            self.assertEqual(code, 422)
        code_missing, _ = self.post_job({'mode': 'lite'})
        self.assertEqual(code_missing, 422)
        code_legacy, res = self.post_job({
            'mode': 'lite',
            'regions': json.dumps([{'type': 'subtitle', 'roi': [10, 100, 90, 150]}]),
        })
        self.assertEqual(code_legacy, 202, res)
        self.assertEqual(res['regions'], [{'type': 'subtitle', 'roi': [10, 100, 90, 150]}])


if __name__ == '__main__':
    unittest.main()
