"""End-to-end HTTP tests for normalized production `areas` submission, `video_path` local ingest, and pixel conversion."""

import json
import os
import shutil
import socket
import sqlite3
import subprocess
import tempfile
import time
import unittest
import urllib.error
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

    def test_video_path_default_root_rejects_tmp_file(self):
        areas = json.dumps([{'x1': 0.1, 'y1': 0.59, 'x2': 0.9, 'y2': 0.79, 'erasureType': 'subtitle'}])
        with socket.socket() as sock:
            sock.bind(('127.0.0.1', 0))
            port = sock.getsockname()[1]
        base = f'http://127.0.0.1:{port}'
        env = {k: v for k, v in os.environ.items() if k != 'SUBTITLE_LOCAL_ROOTS'}
        env['SUBTITLE_DATA_DIR'] = str(self.data)
        proc = subprocess.Popen(
            ['php', '-S', f'127.0.0.1:{port}', '-t', str(PHP / 'public'), str(PHP / 'public/index.php')],
            env=env,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        try:
            opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
            for _ in range(80):
                try:
                    with opener.open(base + '/api/modes', timeout=2) as r:
                        if r.status == 200:
                            break
                except OSError:
                    time.sleep(0.04)
            else:
                raise AssertionError('Default-root PHP test server failed to start')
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
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()


if __name__ == '__main__':
    unittest.main()
