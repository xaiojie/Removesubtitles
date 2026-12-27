"""End-to-end HTTP tests for normalized production `areas` submission, `video_path` / `video_url` ingest, and pixel conversion."""

import http.server
import json
import os
import shutil
import socket
import sqlite3
import subprocess
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.parse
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
        self.allowed_dir = self.root / 'allowed'
        self.allowed_dir.mkdir()
        self.outside_dir = self.root / 'outside'
        self.outside_dir.mkdir()
        self.prefix_spoof_dir = self.root / 'allowed-evil'
        self.prefix_spoof_dir.mkdir()
        self.video = self.allowed_dir / 'sample.mp4'
        subprocess.run([
            'ffmpeg', '-nostdin', '-v', 'error', '-f', 'lavfi',
            '-i', 'color=c=black:s=100x200:r=5:d=0.4', '-c:v', 'libx264', str(self.video),
        ], check=True)
        self.outside_video = self.outside_dir / 'secret.mp4'
        shutil.copy2(self.video, self.outside_video)
        self.spoof_video = self.prefix_spoof_dir / 'spoof.mp4'
        shutil.copy2(self.video, self.spoof_video)
        with socket.socket() as sock:
            sock.bind(('127.0.0.1', 0))
            port = sock.getsockname()[1]
        self.base = f'http://127.0.0.1:{port}'
        missing_root = self.root / 'does-not-exist'
        self.server = subprocess.Popen(
            ['php', '-S', f'127.0.0.1:{port}', '-t', str(PHP / 'public'), str(PHP / 'public/index.php')],
            env={
                **os.environ,
                'SUBTITLE_DATA_DIR': str(self.data),
                'SUBTITLE_LOCAL_ROOTS': f'{missing_root}:{self.allowed_dir}',
            },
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
        else:
            raise AssertionError('PHP test server failed to start')

    def _stop(self):
        self.server.terminate()
        try:
            self.server.wait(timeout=5)
        except subprocess.TimeoutExpired:
            self.server.kill()

    def post_job(self, fields, *, include_video=True):
        cmd = ['curl', '--noproxy', '*', '-sS', '-w', '\n%{http_code}']
        if include_video:
            cmd += ['-F', f'video=@{self.video}']
        for key, value in fields.items():
            cmd += ['-F', f'{key}={value}']
        body, code = subprocess.check_output([*cmd, self.base + '/api/jobs'], text=True).rsplit('\n', 1)
        return int(code), json.loads(body)

    def api_request(self, method, path, payload=None):
        headers = {'Accept': 'application/json'}
        body = None
        if payload is not None:
            body = json.dumps(payload).encode('utf-8')
            headers['Content-Type'] = 'application/json'
        req = urllib.request.Request(self.base + path, data=body, headers=headers, method=method)
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        try:
            with opener.open(req, timeout=10) as resp:
                return resp.status, json.loads(resp.read().decode('utf-8'))
        except urllib.error.HTTPError as err:
            return err.code, json.loads(err.read().decode('utf-8'))

    def mark_job_done(self, job_id):
        with sqlite3.connect(self.data / 'queue.sqlite', timeout=5) as db:
            db.execute("UPDATE jobs SET state='done', percent=100, stage='已完成' WHERE id=?", (job_id,))
            db.commit()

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
        job_dir = self.data / res['id']
        self.assertFalse((job_dir / 'source.video').is_symlink())
        self.assertNotIn('source_path', json.loads((job_dir / 'request.json').read_text()))

    def test_video_path_submission_symlinks_source_and_delete_preserves_original(self):
        areas = [{
            'x1': 0.1, 'y1': 0.59, 'x2': 0.9, 'y2': 0.79,
            'erasureType': 'subtitle', 'area': '0.10 0.59 0.90 0.79',
        }]
        original_bytes = self.video.read_bytes()
        code, res = self.post_job(
            {'video_path': str(self.video), 'mode': 'lite', 'areas': json.dumps(areas)},
            include_video=False,
        )
        self.assertEqual(code, 202, res)
        self.assertEqual(res['dimensions'], [100, 200])
        self.assertEqual(res['regions'], [{'type': 'subtitle', 'roi': [10, 118, 90, 158]}])

        job_id = res['id']
        job_dir = self.data / job_id
        source_link = job_dir / 'source.video'
        self.assertTrue(source_link.is_symlink())
        self.assertEqual(source_link.resolve(), self.video.resolve())

        saved = json.loads((job_dir / 'request.json').read_text())
        self.assertEqual(saved['source_path'], str(self.video.resolve()))
        self.assertEqual(saved['original_filename'], self.video.name)
        self.assertEqual(saved['areas'], areas)
        self.assertEqual(saved['regions'], [{'type': 'subtitle', 'roi': [10, 118, 90, 158]}])

        self.mark_job_done(job_id)
        del_status, del_body = self.api_request('DELETE', f'/api/jobs/{job_id}')
        self.assertEqual(del_status, 200, del_body)
        self.assertTrue(del_body['deleted'])
        self.assertFalse(job_dir.exists())
        self.assertTrue(self.video.is_file())
        self.assertEqual(self.video.read_bytes(), original_bytes)

        # Batch cache cleanup must also never delete the original video file.
        code2, res2 = self.post_job(
            {'video_path': str(self.video), 'mode': 'lite', 'areas': json.dumps(areas)},
            include_video=False,
        )
        self.assertEqual(code2, 202, res2)
        self.mark_job_done(res2['id'])
        clean_status, clean_body = self.api_request('POST', '/api/cache/cleanup', {'scope': 'finished'})
        self.assertEqual(clean_status, 200, clean_body)
        self.assertIn(res2['id'], clean_body['deleted_jobs'])
        self.assertFalse((self.data / res2['id']).exists())
        self.assertTrue(self.video.is_file())
        self.assertEqual(self.video.read_bytes(), original_bytes)

    def test_video_path_rejects_outside_whitelist_traversal_and_missing_files(self):
        areas = json.dumps([{'x1': 0.1, 'y1': 0.59, 'x2': 0.9, 'y2': 0.79, 'erasureType': 'subtitle'}])
        escape_link = self.allowed_dir / 'escape.mp4'
        escape_link.symlink_to(self.outside_video)
        not_a_video = self.allowed_dir / 'notes.txt'
        not_a_video.write_text('not a video')

        invalid_paths = [
            str(self.allowed_dir / 'missing.mp4'),
            str(self.outside_video),
            str(self.spoof_video),
            str(self.allowed_dir / '..' / 'outside' / 'secret.mp4'),
            str(escape_link),
            str(self.allowed_dir),
            str(not_a_video),
        ]
        for bad_path in invalid_paths:
            with self.subTest(video_path=bad_path):
                code, err = self.post_job(
                    {'video_path': bad_path, 'mode': 'lite', 'areas': areas},
                    include_video=False,
                )
                self.assertEqual(code, 422, (bad_path, err))
                self.assertIn('error', err)

        # Empty video_path falls back to normal multipart upload without setting source_path.
        code_upload, res_upload = self.post_job(
            {'video_path': '', 'mode': 'lite', 'areas': areas},
            include_video=True,
        )
        self.assertEqual(code_upload, 202, res_upload)
        self.assertFalse((self.data / res_upload['id'] / 'source.video').is_symlink())
        self.assertNotIn('source_path', json.loads((self.data / res_upload['id'] / 'request.json').read_text()))

    def start_media_server(self):
        video_bytes = self.video.read_bytes()

        class Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, format, *args):
                pass

            def do_GET(self):
                parsed = urllib.parse.urlsplit(self.path)
                if parsed.path in ('/sample.mp4', '/%E7%89%87%E6%AE%B5.mp4'):
                    self.send_response(200)
                    self.send_header('Content-Type', 'video/mp4')
                    self.send_header('Content-Length', str(len(video_bytes)))
                    self.end_headers()
                    self.wfile.write(video_bytes)
                elif parsed.path == '/redirect.mp4':
                    self.send_response(302)
                    self.send_header('Location', '/%E7%89%87%E6%AE%B5.mp4?sig=ok')
                    self.end_headers()
                elif parsed.path == '/bad-redirect':
                    self.send_response(302)
                    self.send_header('Location', 'file:///etc/passwd')
                    self.end_headers()
                elif parsed.path == '/not-video.html':
                    payload = b'<html>not a video</html>'
                    self.send_response(200)
                    self.send_header('Content-Type', 'text/html')
                    self.send_header('Content-Length', str(len(payload)))
                    self.end_headers()
                    self.wfile.write(payload)
                elif parsed.path == '/empty.mp4':
                    self.send_response(200)
                    self.send_header('Content-Length', '0')
                    self.end_headers()
                else:
                    self.send_response(404)
                    self.end_headers()

        httpd = http.server.ThreadingHTTPServer(('127.0.0.1', 0), Handler)
        thread = threading.Thread(target=httpd.serve_forever, daemon=True)
        thread.start()
        self.addCleanup(httpd.server_close)
        self.addCleanup(httpd.shutdown)
        return f'http://127.0.0.1:{httpd.server_address[1]}'

    def start_custom_php_server(self, extra_env=None, remove_env=()):
        with socket.socket() as sock:
            sock.bind(('127.0.0.1', 0))
            port = sock.getsockname()[1]
        base = f'http://127.0.0.1:{port}'
        env = {k: v for k, v in os.environ.items() if k not in remove_env}
        env['SUBTITLE_DATA_DIR'] = str(self.data)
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
        raise AssertionError('Custom PHP test server failed to start')

    def test_video_path_default_root_rejects_tmp_file(self):
        areas = json.dumps([{'x1': 0.1, 'y1': 0.59, 'x2': 0.9, 'y2': 0.79, 'erasureType': 'subtitle'}])
        base = self.start_custom_php_server(remove_env=('SUBTITLE_LOCAL_ROOTS',))
        body, code = subprocess.check_output(
            [
                'curl', '--noproxy', '*', '-sS', '-w', '\n%{http_code}',
                '-F', f'video_path={self.video}',
                '-F', 'mode=lite',
                '-F', f'areas={areas}',
                base + '/api/jobs',
            ],
            text=True,
        ).rsplit('\n', 1)
        self.assertEqual(int(code), 422, body)

    def test_video_path_and_video_url_download_remote_video_and_json_body(self):
        media_base = self.start_media_server()
        areas = [{
            'x1': 0.1, 'y1': 0.59, 'x2': 0.9, 'y2': 0.79,
            'erasureType': 'subtitle', 'area': '0.10 0.59 0.90 0.79',
        }]

        # 1) video_path accepts an http URL (including redirect and query string) via multipart form.
        url_via_path = f'{media_base}/redirect.mp4?token=abc'
        code, res = self.post_job(
            {'video_path': url_via_path, 'mode': 'lite', 'areas': json.dumps(areas)},
            include_video=False,
        )
        self.assertEqual(code, 202, res)
        self.assertEqual(res['dimensions'], [100, 200])
        self.assertEqual(res['regions'], [{'type': 'subtitle', 'roi': [10, 118, 90, 158]}])
        job_dir = self.data / res['id']
        source_file = job_dir / 'source.video'
        self.assertTrue(source_file.is_file())
        self.assertFalse(source_file.is_symlink())
        self.assertEqual(source_file.read_bytes(), self.video.read_bytes())
        saved = json.loads((job_dir / 'request.json').read_text())
        self.assertEqual(saved['source_url'], url_via_path)
        self.assertNotIn('source_path', saved)
        self.assertEqual(saved['original_filename'], 'redirect.mp4')

        # 2) video_url works via application/json with native JSON areas array and URL-encoded filename.
        url_chinese = f'{media_base}/%E7%89%87%E6%AE%B5.mp4?Expires=999'
        status, json_res = self.api_request('POST', '/api/jobs', {
            'video_url': url_chinese,
            'mode': 'lite',
            'areas': areas,
        })
        self.assertEqual(status, 202, json_res)
        self.assertEqual(json_res['dimensions'], [100, 200])
        self.assertEqual(json_res['regions'], [{'type': 'subtitle', 'roi': [10, 118, 90, 158]}])
        saved_json = json.loads((self.data / json_res['id'] / 'request.json').read_text())
        self.assertEqual(saved_json['source_url'], url_chinese)
        self.assertEqual(saved_json['original_filename'], '片段.mp4')

        # 3) Local video_path also works via application/json and stays symlinked.
        status_local, local_res = self.api_request('POST', '/api/jobs', {
            'video_path': str(self.video),
            'mode': 'lite',
            'areas': areas,
        })
        self.assertEqual(status_local, 202, local_res)
        self.assertTrue((self.data / local_res['id'] / 'source.video').is_symlink())
        saved_local = json.loads((self.data / local_res['id'] / 'request.json').read_text())
        self.assertEqual(saved_local['source_path'], str(self.video.resolve()))
        self.assertNotIn('source_url', saved_local)

        # No temporary dl_* files should remain in queue data dir.
        self.assertEqual(list(self.data.glob('dl_*')), [])

    def test_video_url_errors_security_and_temp_cleanup(self):
        media_base = self.start_media_server()
        areas = [{'x1': 0.1, 'y1': 0.59, 'x2': 0.9, 'y2': 0.79, 'erasureType': 'subtitle'}]

        for payload in (
            {'video_path': 'file:///etc/passwd', 'mode': 'lite', 'areas': areas},
            {'video_path': 'ftp://example.com/a.mp4', 'mode': 'lite', 'areas': areas},
            {'video_url': str(self.video), 'mode': 'lite', 'areas': areas},
            {'video_url': 'http://', 'mode': 'lite', 'areas': areas},
            {'video_path': str(self.video), 'video_url': f'{media_base}/sample.mp4', 'mode': 'lite', 'areas': areas},
            {'video_url': f'{media_base}/missing.mp4', 'mode': 'lite', 'areas': areas},
            {'video_url': f'{media_base}/bad-redirect', 'mode': 'lite', 'areas': areas},
            {'video_url': f'{media_base}/not-video.html', 'mode': 'lite', 'areas': areas},
            {'video_url': f'{media_base}/empty.mp4', 'mode': 'lite', 'areas': areas},
            {'video_url': f'{media_base}/sample.mp4', 'mode': 'lite', 'areas': [{'x1': 0.8, 'y1': 0.5, 'x2': 0.2, 'y2': 0.8, 'erasureType': 'subtitle'}]},
            {'video_url': f'{media_base}/sample.mp4', 'mode': 'lite', 'areas': areas, 'dimensions': [999, 999]},
        ):
            with self.subTest(payload=payload):
                status, err = self.api_request('POST', '/api/jobs', payload)
                self.assertEqual(status, 422, (payload, err))
                self.assertIn('error', err)

        # All failed downloads/validations must clean up temporary dl_* files.
        self.assertEqual(list(self.data.glob('dl_*')), [])

        # Oversized remote file returns 413 and cleans up temporary file.
        small_base = self.start_custom_php_server(extra_env={'SUBTITLE_URL_MAX_BYTES': '100'})
        req = urllib.request.Request(
            small_base + '/api/jobs',
            data=json.dumps({'video_url': f'{media_base}/sample.mp4', 'mode': 'lite', 'areas': areas}).encode(),
            headers={'Content-Type': 'application/json', 'Accept': 'application/json'},
            method='POST',
        )
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with self.assertRaises(urllib.error.HTTPError) as ctx:
            opener.open(req, timeout=10)
        self.assertEqual(ctx.exception.code, 413)
        self.assertEqual(list(self.data.glob('dl_*')), [])

        # Host whitelist blocks non-matching hosts with 422.
        host_base = self.start_custom_php_server(extra_env={'SUBTITLE_URL_ALLOWED_HOSTS': 'cdn.example.com,*.aliyuncs.com'})
        req_host = urllib.request.Request(
            host_base + '/api/jobs',
            data=json.dumps({'video_path': f'{media_base}/sample.mp4', 'mode': 'lite', 'areas': areas}).encode(),
            headers={'Content-Type': 'application/json', 'Accept': 'application/json'},
            method='POST',
        )
        with self.assertRaises(urllib.error.HTTPError) as ctx_host:
            opener.open(req_host, timeout=10)
        self.assertEqual(ctx_host.exception.code, 422)
        self.assertEqual(list(self.data.glob('dl_*')), [])


if __name__ == '__main__':
    unittest.main()
