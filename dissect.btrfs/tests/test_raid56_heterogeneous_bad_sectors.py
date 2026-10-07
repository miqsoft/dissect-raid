"""Bad sectors on MORE devices than RAID5 tolerates, in different places.

Against the real c4_btrfs_raid5 clean_bigfile fixture (skipped where absent): 2 of 3 devices carry
bad sectors in every stripe row, never at the same offset. By device count and at stripe-unit
(64 KiB) granularity that is past RAID5's tolerance of 1, but parity is position-wise, so every
byte is recoverable -- and ``ChunkStream.read_partial`` must return all of it, and flag exactly
the positions where two devices are bad at the same offset (the control).
"""

from __future__ import annotations

import os
import hashlib
from bisect import bisect_right
from pathlib import Path
from typing import BinaryIO

import pytest

from dissect.btrfs.btrfs import Btrfs
from dissect.btrfs.stream import _get_stripe_read_info

CORPUS = Path(os.environ.get("RAID_CORPUS", "corpus"), "c4_btrfs_raid5/clean_bigfile")
KiB = 1024


class _FlakyFile:
    def __init__(self, fh: BinaryIO, bad: list[tuple[int, int]]):
        self._fh = fh
        self._bad = bad

    def seek(self, offset: int, whence: int = 0) -> int:
        return self._fh.seek(offset, whence)

    def tell(self) -> int:
        return self._fh.tell()

    def read(self, size: int = -1) -> bytes:
        start = self._fh.tell()
        end = start + size if size and size > 0 else start
        for a, b in self._bad:
            if start < b and end > a:
                raise OSError(f"simulated bad sector: read [{start}:{end}) overlaps [{a}:{b})")
        return self._fh.read(size)


@pytest.fixture
def ctx():
    if not CORPUS.is_dir():
        pytest.skip(f"real corpus not available (set RAID_CORPUS) at {CORPUS}")
    fhs = [(CORPUS / f"disk{i}.raw").open("rb") for i in range(3)]
    fs = Btrfs(fhs)
    ext = fs.get("fixtures/bigfile.bin").extents()[0]
    lfh = fs._logical_fh
    logical = ext.disk_offset + ext.offset
    chunk = lfh.chunks[bisect_right(lfh._chunk_offsets, logical) - 1]
    row_width = chunk.stripe_length * chunk.data_stripes
    row0, _, _, _ = _get_stripe_read_info(chunk, logical - chunk.offset)
    assert (logical - chunk.offset) % row_width == 0
    with (CORPUS / "bigfile.bin.groundtruth.bin").open("rb") as g:
        gt = g.read(16 * row_width)
    yield fs, chunk, logical, row0, row_width, gt
    for fh in fhs:
        fh.close()


def _inject(chunk, row0, bad):
    """bad: physical stripe index -> [(local_row, pos, length)]."""
    for p, spans in bad.items():
        s = chunk.stripes[p]
        ranges = [(s.offset + (row0 + r) * chunk.stripe_length + pos,
                   s.offset + (row0 + r) * chunk.stripe_length + pos + ln) for r, pos, ln in spans]
        chunk.stripes[p] = s._replace(fh=_FlakyFile(s.fh, ranges))


def test_two_devices_bad_in_every_row_at_disjoint_offsets_recovers_everything(ctx) -> None:
    fs, chunk, logical, row0, row_width, gt = ctx
    n_rows = 16
    _inject(chunk, row0, {
        0: [(r, 0, 16 * KiB) for r in range(n_rows)],
        1: [(r, 32 * KiB, 4 * KiB) for r in range(n_rows)] + [(r, 60 * KiB, 4 * KiB) for r in range(n_rows)],
    })
    res = fs._logical_fh.read_partial(logical, n_rows * row_width)
    assert res.failures == []
    assert hashlib.sha256(res.data).digest() == hashlib.sha256(gt[: n_rows * row_width]).digest()


def test_same_offset_on_two_devices_flags_exactly_the_data_positions(ctx) -> None:
    fs, chunk, logical, row0, row_width, gt = ctx
    n_rows = 8
    _inject(chunk, row0, {0: [(5, 20 * KiB, 8 * KiB), (2, 0, 4 * KiB)], 1: [(5, 20 * KiB, 8 * KiB)]})
    res = fs._logical_fh.read_partial(logical, n_rows * row_width)
    expected = []
    for col in range(chunk.data_stripes):
        coff = logical - chunk.offset + 5 * row_width + col * chunk.stripe_length
        _, stripe_idx, _, _ = _get_stripe_read_info(chunk, coff)
        if stripe_idx % chunk.num_stripes in (0, 1):
            expected.append((logical + 5 * row_width + col * chunk.stripe_length + 20 * KiB, 8 * KiB))
    assert expected
    assert sorted((f.offset, f.length) for f in res.failures) == sorted(expected)
    patched = bytearray(res.data)
    for off, ln in expected:
        rel = off - logical
        patched[rel : rel + ln] = gt[rel : rel + ln]
    assert bytes(patched) == gt[: n_rows * row_width]
