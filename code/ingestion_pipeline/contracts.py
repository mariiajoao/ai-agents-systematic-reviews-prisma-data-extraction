"""
Stable input/implementation identities for safe ingestion resume.
"""
import hashlib
import importlib.metadata
import json
import os
from functools import lru_cache
from pathlib import Path


def ingestion_fingerprint(pdf_path: Path) -> str:
    root = Path(__file__).resolve().parent
    digest = hashlib.sha256(Path(pdf_path).read_bytes())
    for path in sorted(root.rglob('*.py')):
        digest.update(str(path.relative_to(root)).encode())
        digest.update(path.read_bytes())
    versions = {}
    for package in ('PyMuPDF', 'pymupdf4llm', 'pytesseract', 'numpy', 'torch', 'Pillow', 'nemotron-page-elements-v3'):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = None
    versions['nemotron_source'] = os.environ.get('NEMOTRON_SOURCE_PATH')
    versions['nemotron_weights'] = os.environ.get('NEMOTRON_WEIGHTS_PATH')
    versions['require_nemotron'] = os.environ.get('INGESTION_REQUIRE_NEMOTRON', '0')
    source = Path(versions['nemotron_source'] or root.parent / 'nemotron-page-elements-v3')
    for path in sorted(source.rglob('*.py')):
        digest.update(str(path.relative_to(source)).encode())
        digest.update(path.read_bytes())
    weights = Path(versions['nemotron_weights'] or source / 'nemotron_page_elements_v3' / 'weights.pth')
    if weights.exists():
        # Cache the content digest only while the file identity/stat is unchanged.
        stat = weights.stat()
        versions['weights_sha256'] = _stable_asset_hash(str(weights.resolve()), stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)
    digest.update(json.dumps(versions, sort_keys=True).encode())
    return digest.hexdigest()


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


@lru_cache(maxsize=128)
def _stable_asset_hash(path: str, size: int, modified: int, changed: int) -> str:
    return file_sha256(Path(path))


def artifact_inventory(paper_dir: Path) -> dict:
    """
    Only evidence artefacts belong to the immutable ingestion contract.
    """
    root = Path(paper_dir)
    paths = [root / name for name in ('metadata.json', 'sections.json', 'text.txt')]
    for name in ('tables', 'figures'):
        paths.extend((root / name).rglob('*'))
    return {str(path.relative_to(root)): file_sha256(path)
            for path in sorted(paths) if path.is_file()}


def verify_artifact_inventory(paper_dir: Path, manifest: dict) -> bool:
    inventory = manifest.get('pipeline', {}).get('artifact_inventory')
    if not isinstance(inventory, dict) or not inventory:
        return False
    root = Path(paper_dir).resolve()
    try:
        for relative, expected in inventory.items():
            path = (root / relative).resolve()
            if root not in path.parents or not path.is_file() or file_sha256(path) != expected:
                return False
        return artifact_inventory(root) == inventory
    except (OSError, ValueError, TypeError):
        return False


def atomic_json(path: Path, payload: dict) -> None:
    """
    Publish complete JSON; readers never observe a partially written file.
    """
    import tempfile
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', dir=target.parent,
                                     prefix='.' + target.name, suffix='.tmp', delete=False) as stream:
        temporary = Path(stream.name)
        try:
            json.dump(payload, stream, indent=2, ensure_ascii=False)
            stream.flush()
            os.fsync(stream.fileno())
        except BaseException:
            temporary.unlink(missing_ok=True)
            raise
    try:
        os.replace(temporary, target)
    finally:
        temporary.unlink(missing_ok=True)


from contextlib import contextmanager


@contextmanager
def artifact_lock(path: Path):
    """
    Linux process lock for a publication; lock files contain no evidence.
    """
    import fcntl
    lock = Path(path)
    lock.parent.mkdir(parents=True, exist_ok=True)
    with lock.open('a+') as stream:
        fcntl.flock(stream, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(stream, fcntl.LOCK_UN)
