"""Bad sectors on MORE members than the level tolerates, in different places.

``test_heterogeneous_damage.py`` varies the missing-disk COUNT by region, with every failing
region a whole chunk wide. Real media damage is finer than that: several members each carry a few
bad sectors, so by disk count the array is past its tolerance, while at any single byte position
no more than ``max_degraded`` members are unreadable. Parity is position-wise, so every byte is
still recoverable. At chunk granularity it is not: a 512 KiB stripe unit with a 4 KiB bad sector
on member A and another on member B is "2 missing" as a whole.

These tests pin down what ``read_partial`` must do then, against the real c1_mdadm_raid5 and
c1_mdadm_raid6 clean_bigfile fixtures (skipped where absent): recover everything recoverable,
and list in ``.failures`` exactly the positions that are not, at sector granularity.
"""

from __future__ import annotations

import os
import hashlib
from pathlib import Path
from typing import BinaryIO

import pytest

from dissect.volume.md.md import MD
from dissect.volume.raid.stream import RAID456Stream

RAID5_DIR = Path(os.environ.get("RAID_CORPUS", "corpus"), "c1_mdadm_raid5/clean_bigfile")
RAID6_DIR = Path(os.environ.get("RAID_CORPUS", "corpus"), "c1_mdadm_raid6/clean_bigfile")
STRIPE = 512 * 1024
ROW = 2 * STRIPE
BIGFILE_ARRAY_OFFSET = 34816 * 4096  # both fixtures, from bigfile_extents.txt (see sibling test)
START_ROW = BIGFILE_ARRAY_OFFSET // ROW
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


def _open(d: Path, n: int):
    if not d.exists():
        pytest.skip(f"real fixture not present on this machine: {d}")
    fhs = [(d / f"disk{i}.raw").open("rb") for i in range(n)]
    vd = MD(fhs).configurations[0].virtual_disks[0]
    return fhs, vd


def _gt(d: Path, n_rows: int) -> bytes:
    with (d / "bigfile.bin.groundtruth.bin").open("rb") as fh:
        return fh.read(n_rows * ROW)


def _inject(vd, bad: dict[int, list[tuple[int, int, int]]]) -> None:
    """bad: disk_idx -> [(local_row, pos_in_chunk, length)] -> FlakyFile on that disk."""
    for idx, spans in bad.items():
        dev = vd.disk_map[idx][1]
        ranges = [(dev.offset + (START_ROW + r) * STRIPE + p, dev.offset + (START_ROW + r) * STRIPE + p + ln)
                  for r, p, ln in spans]
        dev.fh = _FlakyFile(dev.fh, ranges)


def _data_disk(stream: RAID456Stream, local_row: int, slot: int) -> int:
    return stream._get_stripe_read_info(BIGFILE_ARRAY_OFFSET + local_row * ROW + slot * STRIPE)[2]


def _sha(b: bytes) -> bytes:
    return hashlib.sha256(b).digest()


def test_raid5_two_members_bad_at_disjoint_offsets_in_every_row_recovers_everything() -> None:
    """2 of 3 members bad in EVERY row (past tolerance by count and at chunk granularity), never at
    the same offset -> every byte comes back and nothing is flagged."""
    fhs, vd = _open(RAID5_DIR, 3)
    try:
        n_rows = 8
        _inject(vd, {
            0: [(r, 0, 16 * KiB) for r in range(n_rows)] + [(r, 300 * KiB, 4 * KiB) for r in range(n_rows)],
            1: [(r, 64 * KiB, 64 * KiB) for r in range(n_rows)] + [(r, 508 * KiB, 4 * KiB) for r in range(n_rows)],
        })
        res = RAID456Stream(vd).read_partial(BIGFILE_ARRAY_OFFSET, n_rows * ROW)
        assert res.failures == []
        assert _sha(res.data) == _sha(_gt(RAID5_DIR, n_rows))
        assert res.recovered, "expected reconstructed ranges"
    finally:
        for fh in fhs:
            fh.close()


def test_raid5_same_offset_on_two_members_flags_exactly_those_data_positions() -> None:
    """The control: in row 3, members 0 and 1 are both bad at [100 KiB, 116 KiB) -> beyond
    tolerance there. Exactly the data chunks of that row held by member 0 or 1, at that offset, are
    flagged; everything else (other rows, other offsets of row 3) comes back byte-exact."""
    fhs, vd = _open(RAID5_DIR, 3)
    try:
        n_rows = 6
        _inject(vd, {0: [(3, 100 * KiB, 16 * KiB), (1, 0, 4 * KiB)], 1: [(3, 100 * KiB, 16 * KiB), (4, 8 * KiB, 4 * KiB)]})
        stream = RAID456Stream(vd)
        res = stream.read_partial(BIGFILE_ARRAY_OFFSET, n_rows * ROW)
        expected = []
        for slot in range(2):
            if _data_disk(stream, 3, slot) in (0, 1):
                start = BIGFILE_ARRAY_OFFSET + 3 * ROW + slot * STRIPE + 100 * KiB
                expected.append((start, 16 * KiB))
        assert sorted((f.offset, f.length) for f in res.failures) == sorted(expected)
        gt = _gt(RAID5_DIR, n_rows)
        patched = bytearray(res.data)
        for off, ln in expected:
            rel = off - BIGFILE_ARRAY_OFFSET
            patched[rel : rel + ln] = gt[rel : rel + ln]
            assert res.data[rel : rel + ln] == bytes(ln), "unrecoverable span must be zero placeholder"
        assert _sha(bytes(patched)) == _sha(gt)
    finally:
        for fh in fhs:
            fh.close()


def test_raid6_three_members_bad_at_disjoint_offsets_recovers_everything() -> None:
    """3 of 4 members bad in every row (past RAID6's 2 by count), disjoint offsets -> exact."""
    fhs, vd = _open(RAID6_DIR, 4)
    try:
        n_rows = 4
        _inject(vd, {
            0: [(r, 0, 64 * KiB) for r in range(n_rows)],
            1: [(r, 128 * KiB, 16 * KiB) for r in range(n_rows)],
            2: [(r, 256 * KiB, 4 * KiB) for r in range(n_rows)],
        })
        res = RAID456Stream(vd).read_partial(BIGFILE_ARRAY_OFFSET, n_rows * ROW)
        assert res.failures == []
        assert _sha(res.data) == _sha(_gt(RAID6_DIR, n_rows))
    finally:
        for fh in fhs:
            fh.close()


def test_raid6_absent_member_plus_read_errors_on_two_others_at_disjoint_offsets() -> None:
    """Disk 3 absent from disk_map (1 unavailable everywhere) + disks 0 and 1 bad at disjoint
    offsets: at most 2 unavailable at any position -> exact. Exercises the probe-based strategy
    choice (an absent member PLUS a read-time failure), not only the static dispatch."""
    fhs, vd = _open(RAID6_DIR, 4)
    try:
        n_rows = 4
        _inject(vd, {0: [(r, 32 * KiB, 16 * KiB) for r in range(n_rows)],
                     1: [(r, 400 * KiB, 64 * KiB) for r in range(n_rows)]})
        del vd.disk_map[3]
        res = RAID456Stream(vd).read_partial(BIGFILE_ARRAY_OFFSET, n_rows * ROW)
        assert res.failures == []
        assert _sha(res.data) == _sha(_gt(RAID6_DIR, n_rows))
    finally:
        for fh in fhs:
            fh.close()


def test_raid6_three_members_same_offset_flags_only_that_offset() -> None:
    """Control: 3 of 4 members bad at the SAME [64 KiB, 68 KiB) of row 1 -> beyond tolerance
    exactly there; every data chunk of row 1 held by one of them fails at exactly that 4 KiB."""
    fhs, vd = _open(RAID6_DIR, 4)
    try:
        n_rows = 3
        _inject(vd, {i: [(1, 64 * KiB, 4 * KiB)] for i in (0, 1, 2)})
        stream = RAID456Stream(vd)
        res = stream.read_partial(BIGFILE_ARRAY_OFFSET, n_rows * ROW)
        expected = sorted(
            (BIGFILE_ARRAY_OFFSET + 1 * ROW + slot * STRIPE + 64 * KiB, 4 * KiB)
            for slot in range(2)
            if _data_disk(stream, 1, slot) in (0, 1, 2)
        )
        assert sorted((f.offset, f.length) for f in res.failures) == expected
        assert expected, "row 1 must hold at least one data chunk on members 0-2"
    finally:
        for fh in fhs:
            fh.close()
