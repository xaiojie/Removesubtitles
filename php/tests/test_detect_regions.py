"""Tests for automatic subtitle & watermark region detection (HTTP API + core algorithm)."""

import http.server
import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request
from pathlib import Path

PHP = Path(__file__).resolve().parents[1]

try:
    import cv2
    import numpy as np
    HAS_CV = True
except ImportError:
    HAS_CV = False


FAKE_DETECTOR_CODE = r"""
import argparse
import json
import os
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('video')
    parser.add_argument('--types', default='all')
    parser.add_argument('--max-samples', type=int, default=24)
    parser.add_argument('--device', default=None)
    parser.add_argument('--output', type=Path, default=None)
    args = parser.parse_args()

    # Emit simulated Paddle/ONNX stdout noise to verify --output isolates JSON cleanly.
    print('Creating model: (PP-OCRv5_mobile_det, None)')
    print('Using ONNX Runtime CUDAExecutionProvider')

    log_path = os.environ.get('FAKE_DETECT_LOG')
    if log_path:
        with open(log_path, 'a', encoding='utf-8') as f:
            f.write(json.dumps({
                'video': args.video,
                'types': args.types,
                'max_samples': args.max_samples,
            }) + '\n')

    mode = os.environ.get('FAKE_DETECT_MODE', 'both')
    items = []
    if mode != 'empty':
        if args.types in ('all', 'subtitle'):
            items.append({
                'area': {
                    'x1': 0.1, 'y1': 0.6, 'x2': 0.9, 'y2': 0.8,
                    'erasureType': 'subtitle', 'area': '0.10 0.60 0.90 0.80',
                    'confidence': 0.92, 'source': 'ocr',
                },
                'region': {'type': 'subtitle', 'roi': [10, 120, 90, 160]},
            })
        if args.types in ('all', 'watermark'):
            items.append({
                'area': {
                    'x1': 0.7, 'y1': 0.05, 'x2': 0.95, 'y2': 0.15,
                    'erasureType': 'watermark', 'area': '0.70 0.05 0.95 0.15',
                    'confidence': 0.86, 'source': 'static_gradient',
                },
                'region': {'type': 'watermark', 'roi': [70, 10, 95, 30]},
            })

    regions = [x['region'] for x in items]
    areas = [x['area'] for x in items]
    types_found = {r['type'] for r in regions}
    recommended = 'pro' if 'watermark' in types_found else ('lite' if 'subtitle' in types_found else None)
    payload = {
        'dimensions': [100, 200],
        'sample_frames': args.max_samples,
        'ocr_device': 'cuda',
        'elapsed_seconds': 0.42,
        'areas': areas,
        'regions': regions,
        'recommended_mode': recommended,
    }
    encoded = json.dumps(payload, ensure_ascii=False)
    if args.output is not None:
        args.output.write_text(encoded, encoding='utf-8')
    else:
        print(encoded)


if __name__ == '__main__':
    main()
"""


class DetectApiTests(unittest.TestCase):
    def setUp(self):
        if not all(shutil.which(t) for t in ('php', 'curl', 'ffmpeg', 'ffprobe')):
            self.skipTest('php, curl, ffmpeg, ffprobe are required')
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.data = self.root / 'queue'
        self.data.mkdir()
        self.allowed_dir = self.root / 'allowed'
        self.allowed_dir.mkdir()
        self.video = self.allowed_dir / 'sample.mp4'
        subprocess.run([
            'ffmpeg', '-nostdin', '-v', 'error', '-f', 'lavfi',
            '-i', 'color=c=black:s=100x200:r=5:d=0.4', '-c:v', 'libx264', str(self.video),
        ], check=True)
        self.fake_script = self.root / 'fake_detect.py'
        self.fake_script.write_text(FAKE_DETECTOR_CODE, encoding='utf-8')
        self.log_file = self.root / 'detect.log'

    def start_php_server(self, extra_env=None):
        with socket.socket() as sock:
            sock.bind(('127.0.0.1', 0))
            port = sock.getsockname()[1]
        base = f'http://127.0.0.1:{port}'
        env = {
            **os.environ,
            'SUBTITLE_DATA_DIR': str(self.data),
            'SUBTITLE_LOCAL_ROOTS': str(self.allowed_dir),
            'SUBTITLE_DETECT_PYTHON': sys.executable,
            'SUBTITLE_DETECT_SCRIPT': str(self.fake_script),
            'FAKE_DETECT_LOG': str(self.log_file),
        }
        if extra_env:
            env.update(extra_env)
        proc = subprocess.Popen(
            ['php', '-S', f'127.0.0.1:{port}', '-t', str(PHP / 'public'), str(PHP / 'public/index.php')],
            env=env,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )

        def cleanup():
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()

        self.addCleanup(cleanup)
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        for _ in range(80):
            try:
                with opener.open(base + '/api/modes', timeout=2) as r:
                    if r.status == 200:
                        return base
            except OSError:
                time.sleep(0.04)
        raise AssertionError('PHP test server failed to start')

    def start_media_server(self):
        video_bytes = self.video.read_bytes()

        class Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, format, *args):
                pass

            def do_GET(self):
                if self.path.startswith('/clip.mp4'):
                    self.send_response(200)
                    self.send_header('Content-Type', 'video/mp4')
                    self.send_header('Content-Length', str(len(video_bytes)))
                    self.end_headers()
                    self.wfile.write(video_bytes)
                else:
                    self.send_response(404)
                    self.end_headers()

        httpd = http.server.ThreadingHTTPServer(('127.0.0.1', 0), Handler)
        thread = threading.Thread(target=httpd.serve_forever, daemon=True)
        thread.start()
        self.addCleanup(httpd.server_close)
        self.addCleanup(httpd.shutdown)
        return f'http://127.0.0.1:{httpd.server_address[1]}'

    def post_form(self, base, endpoint, fields, *, include_video=False):
        cmd = ['curl', '--noproxy', '*', '-sS', '-w', '\n%{http_code}']
        if include_video:
            cmd += ['-F', f'video=@{self.video}']
        for key, value in fields.items():
            cmd += ['-F', f'{key}={value}']
        body, code = subprocess.check_output([*cmd, base + endpoint], text=True).rsplit('\n', 1)
        return int(code), json.loads(body)

    def api_json(self, base, method, path, payload=None):
        headers = {'Accept': 'application/json'}
        body = None
        if payload is not None:
            body = json.dumps(payload).encode('utf-8')
            headers['Content-Type'] = 'application/json'
        req = urllib.request.Request(base + path, data=body, headers=headers, method=method)
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        try:
            with opener.open(req, timeout=15) as resp:
                return resp.status, json.loads(resp.read().decode('utf-8'))
        except urllib.error.HTTPError as err:
            return err.code, json.loads(err.read().decode('utf-8'))

    def read_calls(self):
        if not self.log_file.is_file():
            return []
        return [json.loads(line) for line in self.log_file.read_text(encoding='utf-8').splitlines() if line.strip()]

    def test_detect_endpoint_supports_upload_local_path_and_remote_url_json(self):
        base = self.start_php_server()
        media_base = self.start_media_server()

        # 1) Multipart file upload with custom types and max_samples
        code, res = self.post_form(base, '/api/detect', {'types': 'subtitle', 'max_samples': '12'}, include_video=True)
        self.assertEqual(code, 200, res)
        self.assertEqual(res['dimensions'], [100, 200])
        self.assertEqual(res['sample_frames'], 12)
        self.assertEqual(res['ocr_device'], 'cuda')
        self.assertEqual(res['recommended_mode'], 'lite')
        self.assertEqual(len(res['areas']), 1)
        self.assertEqual(res['areas'][0]['erasureType'], 'subtitle')
        self.assertEqual(res['regions'], [{'type': 'subtitle', 'roi': [10, 120, 90, 160]}])

        # 2) Local video_path via multipart form
        code2, res2 = self.post_form(base, '/api/detect', {'video_path': str(self.video)})
        self.assertEqual(code2, 200, res2)
        self.assertEqual(res2['recommended_mode'], 'pro')
        self.assertEqual([a['erasureType'] for a in res2['areas']], ['subtitle', 'watermark'])

        # 3) Remote video_url via application/json with array types
        status3, res3 = self.api_json(base, 'POST', '/api/detect', {
            'video_url': f'{media_base}/clip.mp4',
            'types': ['subtitle', 'watermark'],
            'max_samples': 10,
        })
        self.assertEqual(status3, 200, res3)
        self.assertEqual(res3['sample_frames'], 10)
        self.assertEqual(len(res3['regions']), 2)

        calls = self.read_calls()
        self.assertEqual(len(calls), 3)
        self.assertEqual(calls[0]['types'], 'subtitle')
        self.assertEqual(calls[0]['max_samples'], 12)
        self.assertEqual(calls[1]['types'], 'all')
        self.assertEqual(calls[2]['types'], 'all')
        self.assertEqual(calls[2]['max_samples'], 10)

        # Ensure temp files (dl_* and det_*) are cleaned up.
        self.assertEqual(list(self.data.glob('dl_*')), [])
        self.assertEqual(list(self.data.glob('det_*')), [])

    def test_detect_endpoint_validation_and_unavailable_env(self):
        base = self.start_php_server()
        for bad_payload in (
            {'video_path': str(self.video), 'types': 'unknown'},
            {'video_path': str(self.video), 'max_samples': 1},
            {'video_path': str(self.video), 'max_samples': 61},
            {'video_path': str(self.video), 'max_samples': 'abc'},
        ):
            with self.subTest(payload=bad_payload):
                status, err = self.api_json(base, 'POST', '/api/detect', bad_payload)
                self.assertEqual(status, 422, (bad_payload, err))
                self.assertIn('error', err)

        status_missing, _ = self.api_json(base, 'POST', '/api/detect', {})
        self.assertEqual(status_missing, 400)

        unavail_base = self.start_php_server({'SUBTITLE_DETECT_PYTHON': '/nonexistent/python-bin'})
        status_unavail, err_unavail = self.api_json(unavail_base, 'POST', '/api/detect', {'video_path': str(self.video)})
        self.assertEqual(status_unavail, 503, err_unavail)
        self.assertIn('error', err_unavail)

    def test_submit_auto_detect_defaults_per_mode_and_persists_areas(self):
        base = self.start_php_server()

        # mode=lite defaults to detect_types=subtitle so it succeeds cleanly
        code_lite, res_lite = self.post_form(base, '/api/jobs', {'mode': 'lite'}, include_video=True)
        self.assertEqual(code_lite, 202, res_lite)
        self.assertTrue(res_lite.get('auto_detected'))
        self.assertEqual(res_lite['regions'], [{'type': 'subtitle', 'roi': [10, 120, 90, 160]}])
        self.assertEqual(len(res_lite['areas']), 1)

        saved_lite = json.loads((self.data / res_lite['id'] / 'request.json').read_text(encoding='utf-8'))
        self.assertTrue(saved_lite.get('auto_detected'))
        self.assertEqual(saved_lite['areas'], res_lite['areas'])

        # GET /api/jobs/{id} also exposes auto_detected and areas
        st_get, job_info = self.api_json(base, 'GET', f"/api/jobs/{res_lite['id']}")
        self.assertEqual(st_get, 200, job_info)
        self.assertTrue(job_info.get('auto_detected'))
        self.assertEqual(job_info['areas'], res_lite['areas'])

        # mode=pro via JSON + video_path defaults to detect_types=all
        st_pro, res_pro = self.api_json(base, 'POST', '/api/jobs', {
            'video_path': str(self.video),
            'mode': 'pro',
            'max_samples': 16,
        })
        self.assertEqual(st_pro, 202, res_pro)
        self.assertTrue(res_pro.get('auto_detected'))
        self.assertEqual([r['type'] for r in res_pro['regions']], ['subtitle', 'watermark'])

        # Explicit detect_types=watermark with mode=lite is rejected by Lite tier rules
        st_bad, err_bad = self.api_json(base, 'POST', '/api/jobs', {
            'video_path': str(self.video),
            'mode': 'lite',
            'auto_detect': True,
            'detect_types': 'watermark',
        })
        self.assertEqual(st_bad, 422, err_bad)

        calls = self.read_calls()
        self.assertEqual([c['types'] for c in calls], ['subtitle', 'all', 'watermark'])
        self.assertEqual(calls[1]['max_samples'], 16)

    def test_submit_auto_detect_empty_disabled_and_unavailable(self):
        # Empty detection result -> 422
        empty_base = self.start_php_server({'FAKE_DETECT_MODE': 'empty'})
        st_empty, err_empty = self.api_json(empty_base, 'POST', '/api/jobs', {
            'video_path': str(self.video),
            'mode': 'pro',
        })
        self.assertEqual(st_empty, 422, err_empty)

        # auto_detect=false with missing areas -> 422 without invoking detector
        self.log_file.unlink(missing_ok=True)
        base = self.start_php_server()
        st_off, _ = self.api_json(base, 'POST', '/api/jobs', {
            'video_path': str(self.video),
            'mode': 'pro',
            'auto_detect': False,
        })
        self.assertEqual(st_off, 422)
        self.assertEqual(self.read_calls(), [])

        # Unavailable detector: omitted areas without auto_detect stays 422; explicit auto_detect=true -> 503
        unavail_base = self.start_php_server({'SUBTITLE_DETECT_PYTHON': '/nonexistent/python-bin'})
        st_compat, _ = self.api_json(unavail_base, 'POST', '/api/jobs', {
            'video_path': str(self.video),
            'mode': 'lite',
        })
        self.assertEqual(st_compat, 422)

        st_explicit, _ = self.api_json(unavail_base, 'POST', '/api/jobs', {
            'video_path': str(self.video),
            'mode': 'lite',
            'auto_detect': True,
        })
        self.assertEqual(st_explicit, 503)


@unittest.skipUnless(HAS_CV, 'cv2 and numpy are required for detector algorithm unit tests')
class DetectAlgorithmTests(unittest.TestCase):
    def setUp(self):
        sys.path.insert(0, str(PHP / 'inference'))
        import detect_regions
        self.mod = detect_regions

    def test_parse_types(self):
        self.assertEqual(self.mod.parse_types('all'), ('subtitle', 'watermark'))
        self.assertEqual(self.mod.parse_types('subtitle'), ('subtitle',))
        self.assertEqual(self.mod.parse_types('watermark,subtitle'), ('watermark', 'subtitle'))
        with self.assertRaises(ValueError):
            self.mod.parse_types('logo')

    def test_classify_ocr_tracks_separates_subtitle_and_corner_watermark(self):
        w, h = 720, 1280
        rng = np.random.default_rng(7)
        frames = []
        per_frame_boxes = []
        for i in range(10):
            frame = rng.integers(30, 160, size=(h, w, 3), dtype=np.uint8)
            # Static top-right watermark text
            cv2.putText(frame, '@BRAND', (530, 90), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (245, 245, 245), 2)
            # Changing bottom-center subtitle text
            sub_text = f'SUB LINE {i * 111}' if i % 2 == 0 else f'LONGER SUBTITLE TEXT {i}'
            sub_x1 = 180 if i % 2 == 0 else 110
            sub_x2 = 540 if i % 2 == 0 else 610
            cv2.putText(frame, sub_text, (sub_x1, 1020), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (255, 255, 255), 3)
            frames.append(frame)
            per_frame_boxes.append([
                (525, 58, 685, 98),
                (sub_x1, 980, sub_x2, 1030),
            ])

        items = self.mod.classify_ocr_tracks(frames, per_frame_boxes, (w, h), {'subtitle', 'watermark'})
        by_type = {it['type']: it for it in items}
        self.assertIn('subtitle', by_type)
        self.assertIn('watermark', by_type)
        self.assertGreater(by_type['subtitle']['roi'][1], 900)
        self.assertLess(by_type['watermark']['roi'][3], 150)

    def test_detect_static_watermarks_finds_logo_and_ignores_still_video(self):
        w, h = 640, 360
        frames = []
        for i in range(12):
            # Moving colorful background stripes
            x = np.arange(w, dtype=np.float32)[None, :]
            y = np.arange(h, dtype=np.float32)[:, None]
            bg = ((np.sin((x + i * 27) / 18.0) + np.cos((y + i * 19) / 21.0)) * 55 + 128).clip(0, 255).astype(np.uint8)
            frame = np.stack([bg, np.roll(bg, i * 15, axis=1), np.roll(bg, i * 11, axis=0)], axis=2)
            # Translucent white corner logo in top-left
            overlay = frame.copy()
            cv2.rectangle(overlay, (24, 20), (110, 62), (250, 250, 250), -1)
            cv2.circle(overlay, (67, 41), 14, (40, 40, 40), 3)
            frame = cv2.addWeighted(overlay, 0.55, frame, 0.45, 0)
            frames.append(frame)

        found = self.mod.detect_static_watermarks(frames, (w, h), [])
        self.assertTrue(found, 'Expected static translucent corner logo to be detected')
        roi = found[0]['roi']
        self.assertLess(roi[0], 50)
        self.assertLess(roi[1], 45)
        self.assertGreater(roi[2], 90)

        # Completely still video must not trigger false positive static watermark
        still_frames = [frames[0].copy() for _ in range(10)]
        self.assertEqual(self.mod.detect_static_watermarks(still_frames, (w, h), []), [])

    def test_merge_and_pad_and_format_output(self):
        raw = [
            {'type': 'subtitle', 'roi': [120, 800, 600, 845], 'confidence': 0.9, 'source': 'ocr'},
            {'type': 'subtitle', 'roi': [160, 855, 560, 900], 'confidence': 0.85, 'source': 'ocr'},
            {'type': 'watermark', 'roi': [560, 30, 680, 70], 'confidence': 0.8, 'source': 'static_gradient'},
        ]
        merged = self.mod.merge_and_pad(raw, (720, 1280))
        self.assertEqual(len(merged), 2)
        self.assertEqual(merged[0]['type'], 'subtitle')
        self.assertEqual(merged[1]['type'], 'watermark')
        out = self.mod.format_output(merged, (720, 1280), 24, 1.23, ocr_device='cuda')
        self.assertEqual(out['recommended_mode'], 'pro')
        self.assertEqual(len(out['areas']), 2)
        self.assertEqual(out['areas'][0]['erasureType'], 'subtitle')
        self.assertIn(' ', out['areas'][0]['area'])


if __name__ == '__main__':
    unittest.main()
