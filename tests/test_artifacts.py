import hashlib
import http.server
import json
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / '09_Dashboard'))
import artifacts
from ui import friendly_error

PAYLOAD = b'model bytes ' * 5000
REL = '03_Classification/random_forest_model.joblib'


class Handler(http.server.SimpleHTTPRequestHandler):
    hits = 0

    def do_GET(self):
        if self.path.endswith('/good.bin') or self.path.endswith('/bad.bin'):
            Handler.hits += 1
            body = PAYLOAD if self.path.endswith('good.bin') else PAYLOAD[::-1]
            self.send_response(200)
            self.send_header('Content-Length', str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        else:
            self.send_error(404)

    def log_message(self, *args):
        pass


class ArtifactTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.server = http.server.ThreadingHTTPServer(('127.0.0.1', 0), Handler)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.url = f'http://127.0.0.1:{self.server.server_port}'
        Handler.hits = 0

    def tearDown(self):
        self.server.shutdown()

    def manifest(self, asset, digest=None):
        item = {'sha256': digest or hashlib.sha256(PAYLOAD).hexdigest(), 'size': len(PAYLOAD)}
        if asset:
            item['asset'] = asset
        (self.tmp / 'deployment').mkdir(exist_ok=True)
        (self.tmp / 'deployment/artifacts.json').write_text(json.dumps(
            {'base_url': self.url + '/release', 'artifacts': {REL: item}}))
        return patch.multiple(artifacts, BASE_DIR=self.tmp, MANIFEST=self.tmp / 'deployment/artifacts.json',
                              FALLBACK_DIR=self.tmp / 'fallback')

    def test_download_verifies_and_is_reused(self):
        with self.manifest('good.bin'):
            path = artifacts.ensure(REL)
            self.assertEqual(path.read_bytes(), PAYLOAD)
            self.assertEqual(artifacts.ensure(REL), path)
            self.assertEqual(Handler.hits, 1)
            self.assertFalse(list(path.parent.glob('*.part')))

    def test_checksum_mismatch_is_rejected_and_removed(self):
        with self.manifest('bad.bin'):
            with self.assertRaises(artifacts.ArtifactUnavailable) as caught:
                artifacts.ensure(REL)
            self.assertIn('SHA-256', caught.exception.user_message)
            self.assertFalse((self.tmp / REL).exists())
            self.assertFalse(list((self.tmp / '03_Classification').glob('*.part')))

    def test_missing_release_gives_clear_message(self):
        with self.manifest('absent.bin'):
            with self.assertRaises(artifacts.ArtifactUnavailable) as caught:
                artifacts.ensure(REL)
            self.assertIn('HTTP 404', caught.exception.user_message)
            self.assertEqual(friendly_error(caught.exception), caught.exception.user_message)

    def test_non_hosted_file_is_never_downloaded(self):
        with self.manifest(None):
            with self.assertRaises(artifacts.ArtifactUnavailable):
                artifacts.ensure(REL)
            self.assertEqual(Handler.hits, 0)

    def test_real_manifest_is_consistent(self):
        data = artifacts.manifest()
        hosted = [r for r in data['artifacts'] if artifacts.is_hosted(r)]
        self.assertEqual(hosted, [REL])
        for item in data['artifacts'].values():
            self.assertEqual(len(item['sha256']), 64)


if __name__ == '__main__':
    unittest.main()
