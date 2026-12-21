"""
Install/check the official, revision-pinned Nemotron source and weights.

Installation is explicit (or performed during the Docker image build), never triggered silently during extraction. No network access is needed with --check.
"""
import argparse
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys

REPOSITORY = 'nvidia/nemotron-page-elements-v3'
REVISION = 'df62dbb631502575ac4d43b44d700b1674ab1d56'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-dir', type=Path, default=Path(os.environ.get(
        'NEMOTRON_SOURCE_PATH', str(Path(__file__).resolve().parents[1] / 'nemotron-page-elements-v3'))))
    parser.add_argument('--install', action='store_true', help='Install the downloaded local Python package and dependencies')
    parser.add_argument('--check', action='store_true', help='Check source, dependencies and local weights without downloading')
    args = parser.parse_args()
    source = args.source_dir.resolve()
    weights = Path(os.environ.get('NEMOTRON_WEIGHTS_PATH', str(source / 'nemotron_page_elements_v3' / 'weights.pth')))
    if args.check:
        available = {name: importlib.util.find_spec(name) is not None
                     for name in ('torch', 'torchvision', 'numpy', 'PIL', 'huggingface_hub')}
        source_available = (source / 'nemotron_page_elements_v3' / 'model.py').is_file()
        # LFS pointer files are not usable model weights.
        weights_available = weights.is_file() and weights.stat().st_size > 1_000_000
        print(json.dumps({'dependencies': available, 'source_available': source_available,
                          'weights_available': weights_available, 'revision': REVISION}, indent=2))
        return 0 if all(available.values()) and source_available and weights_available else 1
    from huggingface_hub import snapshot_download
    snapshot_download(REPOSITORY, revision=REVISION, local_dir=str(source),
                      allow_patterns=['nemotron_page_elements_v3/**', 'pyproject.toml', 'README.md', 'LICENSE*'])
    if args.install:
        subprocess.run([sys.executable, '-m', 'pip', 'install', str(source)], check=True)
    print(json.dumps({'source_dir': str(source), 'weights_path': str(weights),
                      'repository': REPOSITORY, 'revision': REVISION}, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
