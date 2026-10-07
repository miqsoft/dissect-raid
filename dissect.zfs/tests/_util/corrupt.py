"""In-memory read-time corruption overlay for real corpus streams.

Used to build "what if these bytes were gone/overwritten" scenarios directly against the
real corpus's vdev streams (see tests/conftest.py's ``open_vdev_stream``) WITHOUT copying or
writing to any multi-GB disk image on disk -- this just overlays a fill byte over a chosen
vdev-relative byte range on every read, and passes everything else straight through to the
real underlying stream. This is what lets tests/test_label.py exercise real, on-disk label
content for the untouched bytes while still deterministically simulating "front of disk
gone" or "single label partially corrupted" scenarios.
"""

from __future__ import annotations

from typing import BinaryIO


class CorruptingStream:
    """Wraps a real, seekable/readable stream and overlays ``fill`` over the byte range
    ``[corrupt_start, corrupt_end)`` (vdev/stream-relative, i.e. whatever coordinate space the
    wrapped stream already uses -- e.g. an already-partition-relative ``RelativeStream``) on
    every read. Only supports the seek(pos)/read(n) usage pattern dissect.zfs.label and
    dissect.zfs.uberblock actually use (absolute seeks, no whence/tell needed).
    """

    def __init__(self, inner: BinaryIO, corrupt_start: int, corrupt_end: int, fill: int = 0x00):
        self._inner = inner
        self._start = corrupt_start
        self._end = corrupt_end
        self._fill = bytes([fill])
        self._pos = 0

    def seek(self, pos: int, whence: int = 0) -> int:
        if whence != 0:
            raise NotImplementedError("CorruptingStream only supports absolute seeks")
        self._pos = pos
        self._inner.seek(pos)
        return pos

    def read(self, n: int) -> bytes:
        start = self._pos
        self._inner.seek(start)
        real = bytearray(self._inner.read(n))

        ov_start = max(start, self._start)
        ov_end = min(start + len(real), self._end)
        for i in range(ov_start, ov_end):
            real[i - start] = self._fill[0]

        self._pos += len(real)
        return bytes(real)
