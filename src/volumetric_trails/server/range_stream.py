from __future__ import annotations

import asyncio
import re
from collections.abc import AsyncIterator
from pathlib import Path

RANGE_RE = re.compile(r"^bytes=(\d*)-(\d*)$")


class RangeNotSatisfiableError(ValueError):
    def __init__(self, file_size: int, message: str = "Range Not Satisfiable") -> None:
        super().__init__(message)
        self.file_size = file_size


def parse_byte_range(range_header: str, file_size: int) -> tuple[int, int]:
    """Parse an RFC 9110 single byte-range header (handles Safari 2-byte probes & suffixes)."""
    if file_size <= 0:
        raise RangeNotSatisfiableError(0, "Cannot satisfy range on empty file")

    match = RANGE_RE.match(range_header.strip())
    if not match:
        raise RangeNotSatisfiableError(file_size, "Malformed Range header")

    start_s, end_s = match.groups()
    if start_s == "" and end_s == "":
        raise RangeNotSatisfiableError(file_size, "Empty byte range")

    if start_s == "":
        suffix = int(end_s)
        if suffix <= 0:
            raise RangeNotSatisfiableError(file_size, "Zero suffix range")
        start = max(0, file_size - suffix)
        end = file_size - 1
    else:
        start = int(start_s)
        end = int(end_s) if end_s else file_size - 1
        end = min(end, file_size - 1)

    if start > end or start >= file_size:
        raise RangeNotSatisfiableError(file_size, "Requested range out of bounds")
    return start, end


def _read_slice_chunk(path: Path, offset: int, size: int) -> bytes:
    with path.open("rb") as fh:
        fh.seek(offset)
        return fh.read(size)


async def iter_file_slice(
    path: Path,
    start: int,
    end: int,
    chunk_size: int = 1 << 20,
) -> AsyncIterator[bytes]:
    """Yield bounded chunks from [start, end] inclusive without blocking the event loop."""
    offset = start
    remaining = end - start + 1
    while remaining > 0:
        to_read = min(chunk_size, remaining)
        chunk = await asyncio.to_thread(_read_slice_chunk, path, offset, to_read)
        if not chunk:
            break
        offset += len(chunk)
        remaining -= len(chunk)
        yield chunk
