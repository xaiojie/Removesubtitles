"""End-to-end HTTP tests for cache summary, single-job delete, and batch cache cleanup."""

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
TOKEN = 'cache-cleanup-test-token'


class CacheCleanupTests(unittest.TestCase):
    def setUp(self):
        if not shutil.which('php'):
            self.skipTest('PHP CLI is required')
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.data = self.root / 'queue'
        self.data.mkdir()
        with socket.socket() as sock:
            sock.bind(('127.0.0.1', 0))
            port = sock.getsockname()[1]
        self.base = f'http://127.0.0.1:{port}'
        env = {**os.environ, 'SUBTITLE_DATA_DIR': str(self.data), 'SUBTITLE_API_TOKEN': TOKEN}
        self.server = subprocess.Popen(
            ['php', '-S', f'127.0.0.1:{port}', '-t', str(PHP / 'public'), str(PHP / 'public/index.php')],
            env=env,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        self.addCleanup(self._stop_server)
        for _ in range(80):
            try:
                status, _ = self.request('GET', '/api/cache')
                if status == 200:
                    break
            except OSError:
                time.sleep(0.04)
        else:
            raise AssertionError('PHP test server failed to start')
        self.db = sqlite3.connect(self.data / 'queue.sqlite', timeout=5)
        self.addCleanup(self.db.close)

    def _stop_server(self):
        self.server.terminate()
        try:
            self.server.wait(timeout=5)
        except subprocess.TimeoutExpired:
            self.server.kill()

    def request(self, method, path, payload=None, auth=True):
        headers = {'Accept': 'application/json'}
        if auth:
            headers['Authorization'] = 'Bearer ' + TOKEN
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

    def seed_job(self, job_id, state, *, age_seconds=0, with_intermediates=False):
        folder = self.data / job_id
        folder.mkdir(parents=True, exist_ok=True)
        (folder / 'source.video').write_bytes(b's' * 4096)
        (folder / 'request.json').write_text('{"mode":"lite"}')
        if state == 'done':
            (folder / 'result.mp4').write_bytes(b'r' * 2048)
        if with_intermediates:
            std = folder / 'standard'
            std.mkdir()
            (std / 'source.video').symlink_to(folder / 'source.video')
            (std / 'temp_stage.bin').write_bytes(b'i' * 8192)
            runs = folder / 'runs' / 'run1'
            runs.mkdir(parents=True)
            (runs / 'metrics.jsonl').write_bytes(b'm' * 1024)
            (folder / 'worker.log').write_bytes(b'l' * 512)
        ts = time.time() - age_seconds
        self.db.execute(
            "INSERT INTO jobs (id, name, mode, state, percent, stage, created, queued_at) VALUES (?, ?, 'lite', ?, 0, ?, ?, ?)",
            (job_id, f'{job_id[:6]}.mp4', state, state, int(ts), ts),
        )
        self.db.commit()
        if age_seconds:
            for p in [folder / 'result.mp4', folder]:
                if p.exists():
                    os.utime(p, (ts, ts))
        return folder

    def test_cache_endpoints_work_without_bearer_token(self):
        self.assertEqual(self.request('GET', '/api/cache', auth=False)[0], 200)
        self.assertEqual(self.request('POST', '/api/cache/cleanup', {'dry_run': True}, auth=False)[0], 200)

    def test_intermediates_cleanup_keeps_outputs_and_source(self):
        done_id = 'a' * 32
        queued_id = 'b' * 32
        done_dir = self.seed_job(done_id, 'done', with_intermediates=True)
        self.seed_job(queued_id, 'queued', with_intermediates=True)

        status, summary = self.request('GET', '/api/cache')
        self.assertEqual(status, 200)
        self.assertEqual(summary['counts']['done'], 1)
        self.assertEqual(summary['counts']['queued'], 1)
        self.assertGreater(summary['intermediates_bytes'], 0)

        # Dry run must not delete anything
        status, dry = self.request('POST', '/api/cache/cleanup', {'scope': 'intermediates', 'dry_run': True})
        self.assertEqual(status, 200)
        self.assertTrue(dry['dry_run'])
        self.assertEqual(dry['cleaned_jobs'], [done_id])
        self.assertEqual(dry['skipped_active'], [queued_id])
        self.assertTrue((done_dir / 'standard/temp_stage.bin').exists())

        # Real intermediates cleanup removes standard/runs/worker.log but keeps source.video & result.mp4
        status, res = self.request('POST', '/api/cache/cleanup', {'scope': 'intermediates'})
        self.assertEqual(status, 200)
        self.assertEqual(res['cleaned_jobs'], [done_id])
        self.assertEqual(res['skipped_active'], [queued_id])
        self.assertGreater(res['freed_bytes'], 8192)
        self.assertFalse((done_dir / 'standard').exists())
        self.assertFalse((done_dir / 'runs').exists())
        self.assertTrue((done_dir / 'source.video').is_file())
        self.assertTrue((done_dir / 'result.mp4').is_file())
        # Queued job intermediates untouched
        self.assertTrue((self.data / queued_id / 'standard/temp_stage.bin').is_file())

    def test_finished_cleanup_respects_age_orphans_and_protects_active(self):
        old_done = '1' * 32
        new_done = '2' * 32
        failed_id = '3' * 32
        running_id = '4' * 32
        orphan_id = '5' * 32

        self.seed_job(old_done, 'done', age_seconds=7200)
        self.seed_job(new_done, 'done', age_seconds=10)
        self.seed_job(failed_id, 'failed', age_seconds=7200)
        self.seed_job(running_id, 'running', age_seconds=7200)
        orphan_dir = self.data / orphan_id
        orphan_dir.mkdir()
        (orphan_dir / 'junk.bin').write_bytes(b'x' * 3000)
        old_ts = time.time() - 7200
        os.utime(orphan_dir, (old_ts, old_ts))

        status, res = self.request('POST', '/api/cache/cleanup', {'scope': 'finished', 'older_than_seconds': 3600})
        self.assertEqual(status, 200)
        self.assertEqual(set(res['deleted_jobs']), {old_done, failed_id})
        self.assertEqual(res['deleted_orphans'], [orphan_id])
        self.assertEqual(res['skipped_active'], [running_id])
        self.assertFalse((self.data / old_done).exists())
        self.assertFalse((self.data / failed_id).exists())
        self.assertFalse(orphan_dir.exists())
        self.assertTrue((self.data / new_done).is_dir())
        self.assertTrue((self.data / running_id).is_dir())

    def test_single_job_delete_and_active_protection(self):
        done_id = 'c' * 32
        running_id = 'd' * 32
        self.seed_job(done_id, 'done')
        self.seed_job(running_id, 'running')

        status, conflict = self.request('DELETE', f'/api/jobs/{running_id}')
        self.assertEqual(status, 409)
        self.assertIn('不能删除', conflict['error'])
        self.assertTrue((self.data / running_id).is_dir())

        status, deleted = self.request('DELETE', f'/api/jobs/{done_id}')
        self.assertEqual(status, 200)
        self.assertTrue(deleted['deleted'])
        self.assertGreater(deleted['freed_bytes'], 4096)
        self.assertFalse((self.data / done_id).exists())

        status, missing = self.request('DELETE', f'/api/jobs/{done_id}')
        self.assertEqual(status, 404)

    def test_invalid_scope_returns_422(self):
        status, err = self.request('POST', '/api/cache/cleanup', {'scope': 'all'})
        self.assertEqual(status, 422)
        self.assertIn('scope', err['error'])

    def test_job_ids_filter_and_active_lease_protection(self):
        import fcntl

        keep_id = 'e' * 32
        target_id = 'f' * 32
        locked_id = '0' * 32
        self.seed_job(keep_id, 'done')
        self.seed_job(target_id, 'done')
        locked_dir = self.seed_job(locked_id, 'done', with_intermediates=True)
        lease = (locked_dir / 'runs/run1/lease.lock').open('a')
        self.addCleanup(lease.close)
        fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)

        status, res = self.request('POST', '/api/cache/cleanup', {
            'scope': 'finished',
            'job_ids': [target_id, locked_id],
        })
        self.assertEqual(status, 200)
        self.assertEqual(res['deleted_jobs'], [target_id])
        self.assertEqual(res['skipped_active'], [locked_id])
        self.assertFalse((self.data / target_id).exists())
        self.assertTrue((self.data / keep_id).is_dir())
        self.assertTrue(locked_dir.is_dir())


if __name__ == '__main__':
    unittest.main()
