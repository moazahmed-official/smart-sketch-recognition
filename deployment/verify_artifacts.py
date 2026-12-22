"""Check local model files against deployment/artifacts.json (SHA-256 and size).

    python deployment/verify_artifacts.py          # verify every file that exists
    python deployment/verify_artifacts.py --update # rewrite digests (maintainers only)
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / '09_Dashboard'))
import artifacts


def main(update=False):
    data = artifacts.manifest()
    bad = 0
    for relative, item in data['artifacts'].items():
        path = ROOT / relative
        if not path.is_file():
            print(f'MISSING  {relative}' + ('  (hosted, downloaded on first use)' if item.get('asset') else ''))
            bad += not item.get('asset')
            continue
        digest, size = artifacts.sha256(path), path.stat().st_size
        ok = digest == item['sha256'] and size == item['size']
        if update:
            item.update(sha256=digest, size=size)
        print(('OK       ' if ok else 'CHANGED  ') + relative)
        bad += not ok
    if update:
        artifacts.MANIFEST.write_text(json.dumps(data, indent=2) + '\n')
    return 0 if update or not bad else 1


if __name__ == '__main__':
    sys.exit(main('--update' in sys.argv))
