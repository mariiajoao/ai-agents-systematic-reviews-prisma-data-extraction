"""
Bounded upload streaming without loading complete requests into memory.
"""
import asyncio
from pathlib import Path


class UploadLimitError(ValueError):
    pass


async def save_upload(upload, destination: Path, max_bytes: int, *, remaining_bytes: int | None = None) -> int:
    size = 0
    destination.parent.mkdir(parents=True, exist_ok=True)
    try:
        with destination.open("wb") as stream:
            while True:
                chunk = await upload.read(1024 * 1024)
                if not chunk:
                    break
                size += len(chunk)
                if size > max_bytes or (remaining_bytes is not None and size > remaining_bytes):
                    raise UploadLimitError("Upload exceeds the configured file or aggregate size limit.")
                await asyncio.to_thread(stream.write, chunk)
        return size
    except BaseException:
        destination.unlink(missing_ok=True)
        raise
