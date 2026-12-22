"""Locate model files, downloading the ones kept outside Git on first use.

Only files that have an ``asset`` entry in ``deployment/artifacts.json`` are ever
downloaded (today: the 224 MB Random Forest, which exceeds GitHub's file limit).
Every download is checked against the SHA-256 digest recorded in the manifest
before it is moved into place; a file that fails the check is deleted.
"""
import hashlib
import json
import os
import tempfile
import threading
import urllib.error
import urllib.request
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]
MANIFEST = BASE_DIR / 'deployment' / 'artifacts.json'
BASE_URL_ENV = 'SKETCH_ARTIFACT_BASE_URL'  # optional override, e.g. for a mirror
FALLBACK_DIR = Path(tempfile.gettempdir()) / 'smart-sketch-artifacts'
_LOCK = threading.Lock()


class ArtifactUnavailable(FileNotFoundError):
    """A required model file is absent and could not be fetched."""

    def __init__(self, relative, reason):
        super().__init__(2, reason, str(BASE_DIR / relative))
        self.relative = relative
        self.user_message = f'{relative} is unavailable: {reason}'


def manifest():
    return json.loads(MANIFEST.read_text())


def entry(relative):
    return manifest()['artifacts'].get(relative)


def is_hosted(relative):
    item = entry(relative)
    return bool(item and item.get('asset'))


def _candidates(relative):
    return [BASE_DIR / relative, FALLBACK_DIR / Path(relative).name]


def local_path(relative):
    """Return an existing local copy of the file, or None."""
    return next((c for c in _candidates(relative) if c.is_file()), None)


def sha256(filename, chunk=1 << 20):
    digest = hashlib.sha256()
    with open(filename, 'rb') as handle:
        while block := handle.read(chunk):
            digest.update(block)
    return digest.hexdigest()


def _download(relative, item):
    base = os.environ.get(BASE_URL_ENV) or manifest()['base_url']
    url = base.rstrip('/') + '/' + item['asset']
    request = urllib.request.Request(url, headers={'User-Agent': 'smart-sketch-dashboard'})
    last = None
    for target_dir in (BASE_DIR / Path(relative).parent, FALLBACK_DIR):
        try:
            target_dir.mkdir(parents=True, exist_ok=True)
            destination = target_dir / Path(relative).name
            partial = destination.with_name(destination.name + f'.{os.getpid()}.part')
            digest, size = hashlib.sha256(), 0
            with urllib.request.urlopen(request, timeout=60) as response, open(partial, 'wb') as out:
                while block := response.read(1 << 20):
                    out.write(block)
                    digest.update(block)
                    size += len(block)
        except urllib.error.HTTPError as exc:
            raise ArtifactUnavailable(relative, f'download failed (HTTP {exc.code}). The model file has not been published at {url}.') from exc
        except urllib.error.URLError as exc:
            raise ArtifactUnavailable(relative, f'download failed ({exc.reason}).') from exc
        except OSError as exc:  # unwritable folder: try the temporary folder next
            last = exc
            continue
        if size != item['size'] or digest.hexdigest() != item['sha256']:
            partial.unlink(missing_ok=True)
            raise ArtifactUnavailable(relative, 'the downloaded file failed its integrity check (SHA-256 mismatch) and was discarded.')
        os.replace(partial, destination)
        return destination
    raise ArtifactUnavailable(relative, f'no writable location for the download ({last}).')


def ensure(relative):
    """Return the path of a model file, fetching it first when it is hosted."""
    found = local_path(relative)
    if found:
        return found
    item = entry(relative)
    if not item or not item.get('asset'):
        raise ArtifactUnavailable(relative, 'the file is missing from this installation.')
    with _LOCK:  # one download at a time; concurrent sessions then reuse the file
        return local_path(relative) or _download(relative, item)
