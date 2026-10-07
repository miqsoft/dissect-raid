"""Stale parity under a lost data window (the write hole).

A write hole leaves a row whose parity no longer matches its data. While every data member reads,
nothing consults the parity. When a data sector of such a row later goes bad, every rebuild of it
comes from stale parity. These tests pin down what ``read_partial`` must do then, against the real
c1_mdadm_raid5 / c1_mdadm_raid6 clean_bigfile fixtures (skipped where absent). The fixtures are
opened read-only; staleness and bad sectors are simulated in the file-handle wrapper on read.

1. Only the unreadable sub-blocks are rebuilt; every byte that reads on its own member is returned
   as read (before this change the whole 512 KiB chunk around a bad window was rebuilt from P).
2. RAID6: one unreadable data position with P and Q both readable is rebuilt from P and from Q;
   if they disagree the span is a gap (reason ``parity_inconsistent...``), zero-filled, not served.
3. RAID5 has no second parity: the rebuilt window itself is still served silently (as native md
   does). The test documents that rather than hiding it.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import BinaryIO

import pytest

from dissect.volume.md.md import MD
from dissect.volume.raid.stream import PARITY_INCONSISTENT, RAID456Stream

RAID5_DIR = Path(os.environ.get("RAID_CORPUS", "corpus"), "c1_mdadm_raid5/clean_bigfile")
RAID6_DIR = Path(os.environ.get("RAID_CORPUS", "corpus"), "c1_mdadm_raid6/clean_bigfile")
STRIPE = 512 * 1024
ROW = 2 * STRIPE
BIGFILE_ARRAY_OFFSET = 34816 * 4096
START_ROW = BIGFILE_ARRAY_OFFSET // ROW
KiB = 1024


class _DamagedFile:
    """Read-only wrapper: OSError on reads overlapping ``bad``; bytes in ``xor`` ranges XORed with a
    constant on the way out (a stale parity chunk). The wrapped file is never written."""

    def __init__(self, fh: BinaryIO, bad: list[tuple[int, int]], xor: list[tuple[int, int, int]]):
        self._fh = fh
        self._bad = bad
        self._xor = xor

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
        data = bytearray(self._fh.read(size))
        for a, b, pat in self._xor:
            lo, hi = max(a, start), min(b, start + len(data))
            for i in range(lo - start, hi - start):
                data[i] ^= pat
        return bytes(data)


def _open(d: Path, n: int):
    if not d.exists():
        pytest.skip(f"real fixture not present on this machine: {d}")
    fhs = [(d / f"disk{i}.raw").open("rb") for i in range(n)]
    vd = MD(fhs).configurations[0].virtual_disks[0]
    return fhs, vd


def _gt(d: Path, n_rows: int) -> bytes:
    with (d / "bigfile.bin.groundtruth.bin").open("rb") as fh:
        return fh.read(n_rows * ROW)


def _dev_off(vd, idx: int, local_row: int, pos: int) -> int:
    return vd.disk_map[idx][1].offset + (START_ROW + local_row) * STRIPE + pos


def _damage(vd, bad: dict[int, list[tuple[int, int, int]]], stale: dict[int, list[tuple[int, int]]]) -> None:
    """bad: disk -> [(row, pos, len)] unreadable; stale: disk -> [(row, pattern)] whole chunk XORed."""
    for idx in set(bad) | set(stale):
        dev = vd.disk_map[idx][1]
        b = [(_dev_off(vd, idx, r, p), _dev_off(vd, idx, r, p) + ln) for r, p, ln in bad.get(idx, [])]
        x = [(_dev_off(vd, idx, r, 0), _dev_off(vd, idx, r, STRIPE), pat) for r, pat in stale.get(idx, [])]
        dev.fh = _DamagedFile(dev.fh, b, x)


def _row_roles(stream: RAID456Stream, local_row: int) -> tuple[list[int], int, int | None]:
    """([data disk of slot 0, slot 1], P disk, Q disk) of a row."""
    base = BIGFILE_ARRAY_OFFSET + local_row * ROW
    infos = [stream._get_stripe_read_info(base + s * STRIPE) for s in range(2)]
    return [i[2] for i in infos], infos[0][3], infos[0][4]


def _diff_ranges(a: bytes, b: bytes) -> list[tuple[int, int]]:
    out = []
    i = 0
    n = len(a)
    while i < n:
        if a[i] != b[i]:
            j = i
            while j < n and a[j] != b[j]:
                j += 1
            if out and out[-1][0] + out[-1][1] == i:
                out[-1] = (out[-1][0], j - out[-1][0])
            else:
                out.append((i, j - i))
            i = j
        else:
            i += 1
    return out


def _close(fhs) -> None:
    for fh in fhs:
        fh.close()


N_ROWS = 4
TARGET_ROW = 2
WIN_POS = 200 * KiB
WIN_LEN = 16 * KiB


def _window(slot: int) -> tuple[int, int]:
    """(offset relative to the read start, length) of the bad window in TARGET_ROW, data slot."""
    return TARGET_ROW * ROW + slot * STRIPE + WIN_POS, WIN_LEN


def _read(stream: RAID456Stream):
    return stream.read_partial(BIGFILE_ARRAY_OFFSET, N_ROWS * ROW)


@pytest.mark.parametrize("stale", [False, True], ids=["parity_intact", "parity_stale"])
def test_raid5_rebuilds_only_the_unreadable_window(stale: bool) -> None:
    """RAID5, 16 KiB bad window on the data member of slot 1 in one row.

    Intact P: every byte exact. Stale P: exactly the 16 KiB window differs from the ground truth
    (single parity, no way to detect it -- served silently, like native md), and nothing else
    does: the other 496 KiB of that chunk are returned as read from the member."""
    fhs, vd = _open(RAID5_DIR, 3)
    try:
        stream = RAID456Stream(vd)
        data_disks, pd, _ = _row_roles(stream, TARGET_ROW)
        _damage(vd, {data_disks[1]: [(TARGET_ROW, WIN_POS, WIN_LEN)]}, {pd: [(TARGET_ROW, 0xA5)]} if stale else {})
        res = _read(stream)
        gt = _gt(RAID5_DIR, N_ROWS)
        assert res.failures == []
        win = _window(1)
        assert sum(r.length for r in res.recovered) == WIN_LEN
        assert all("unverified: single parity" in r.detail for r in res.recovered)
        rec_lo = min(r.offset for r in res.recovered) - BIGFILE_ARRAY_OFFSET
        rec_hi = max(r.offset + r.length for r in res.recovered) - BIGFILE_ARRAY_OFFSET
        assert (rec_lo, rec_hi - rec_lo) == win
        if stale:
            assert _diff_ranges(res.data, gt) == [win]
            rel = win[0]
            assert all(x ^ y == 0xA5 for x, y in zip(res.data[rel : rel + WIN_LEN], gt[rel : rel + WIN_LEN]))
        else:
            assert res.data == gt
    finally:
        _close(fhs)


def test_raid6_stale_p_and_q_window_is_a_parity_inconsistent_gap() -> None:
    """RAID6, P XOR 0xA5 and Q XOR 0x3C in one row, 16 KiB bad window on a data member there: P and
    Q rebuilds disagree -> exactly that window is a gap (zero-filled), everything else is exact."""
    fhs, vd = _open(RAID6_DIR, 4)
    try:
        stream = RAID456Stream(vd)
        data_disks, pd, qd = _row_roles(stream, TARGET_ROW)
        _damage(vd, {data_disks[0]: [(TARGET_ROW, WIN_POS, WIN_LEN)]},
                {pd: [(TARGET_ROW, 0xA5)], qd: [(TARGET_ROW, 0x3C)]})
        res = _read(stream)
        gt = _gt(RAID6_DIR, N_ROWS)
        win = _window(0)
        assert [(f.offset - BIGFILE_ARRAY_OFFSET, f.length) for f in res.failures] == [win]
        assert res.failures[0].reason.startswith(PARITY_INCONSISTENT)
        assert "P and Q rebuilds disagree" in res.failures[0].reason
        assert res.recovered == []
        assert res.data[win[0] : win[0] + WIN_LEN] == bytes(WIN_LEN)
        patched = bytearray(res.data)
        patched[win[0] : win[0] + WIN_LEN] = gt[win[0] : win[0] + WIN_LEN]
        assert bytes(patched) == gt
    finally:
        _close(fhs)


def test_raid6_only_p_stale_is_also_a_gap() -> None:
    """Only P stale (Q current): the two rebuilds still disagree, and without a checksum the reader
    cannot tell which parity is current -> gap, not a guess."""
    fhs, vd = _open(RAID6_DIR, 4)
    try:
        stream = RAID456Stream(vd)
        data_disks, pd, _ = _row_roles(stream, TARGET_ROW)
        _damage(vd, {data_disks[1]: [(TARGET_ROW, WIN_POS, WIN_LEN)]}, {pd: [(TARGET_ROW, 0xA5)]})
        res = _read(stream)
        assert [(f.offset - BIGFILE_ARRAY_OFFSET, f.length) for f in res.failures] == [_window(1)]
        assert res.failures[0].reason.startswith(PARITY_INCONSISTENT)
    finally:
        _close(fhs)


def test_raid6_intact_parity_window_is_rebuilt_and_cross_checked() -> None:
    """Control: parity intact -> the window is rebuilt exactly, and the rebuild says P and Q agree."""
    fhs, vd = _open(RAID6_DIR, 4)
    try:
        stream = RAID456Stream(vd)
        data_disks, _, _ = _row_roles(stream, TARGET_ROW)
        _damage(vd, {data_disks[0]: [(TARGET_ROW, WIN_POS, WIN_LEN)]}, {})
        res = _read(stream)
        assert res.failures == []
        assert res.data == _gt(RAID6_DIR, N_ROWS)
        assert sum(r.length for r in res.recovered) == WIN_LEN
        assert all(r.detail.endswith("P and Q rebuilds agree") for r in res.recovered)
    finally:
        _close(fhs)


def test_raid6_two_unavailable_at_one_position_still_rebuilds_unverified() -> None:
    """Window on a data member AND the same range unreadable on P: only Q is left for the one
    unknown, so no cross-check exists; the rebuild is served (exact on intact parity) and marked
    unverified."""
    fhs, vd = _open(RAID6_DIR, 4)
    try:
        stream = RAID456Stream(vd)
        data_disks, pd, _ = _row_roles(stream, TARGET_ROW)
        _damage(vd, {data_disks[0]: [(TARGET_ROW, WIN_POS, WIN_LEN)], pd: [(TARGET_ROW, WIN_POS, WIN_LEN)]}, {})
        res = _read(stream)
        assert res.failures == []
        assert res.data == _gt(RAID6_DIR, N_ROWS)
        assert sum(r.length for r in res.recovered) == WIN_LEN
        assert all("unverified" in r.detail for r in res.recovered)
    finally:
        _close(fhs)


def test_raid6_absent_member_with_stale_parity_flags_its_whole_chunk_in_that_row_only() -> None:
    """A data member absent from disk_map + stale P in one row: its chunk in that row has no
    readable bytes and P/Q disagree over all of it -> one gap covering exactly that chunk; the
    member's chunks in the other rows (parity intact) are rebuilt and cross-checked."""
    fhs, vd = _open(RAID6_DIR, 4)
    try:
        stream = RAID456Stream(vd)
        data_disks, pd, _ = _row_roles(stream, TARGET_ROW)
        absent = data_disks[1]
        _damage(vd, {}, {pd: [(TARGET_ROW, 0xA5)]})
        del vd.disk_map[absent]
        res = _read(stream)
        gt = _gt(RAID6_DIR, N_ROWS)
        chunk = (TARGET_ROW * ROW + STRIPE, STRIPE)
        assert [(f.offset - BIGFILE_ARRAY_OFFSET, f.length) for f in res.failures] == [chunk]
        assert res.failures[0].reason.startswith(PARITY_INCONSISTENT)
        patched = bytearray(res.data)
        patched[chunk[0] : chunk[0] + STRIPE] = gt[chunk[0] : chunk[0] + STRIPE]
        assert bytes(patched) == gt
        assert all(r.detail.endswith("P and Q rebuilds agree") for r in res.recovered)
    finally:
        _close(fhs)


class _TruncatedFile:
    """Read-only wrapper: the image ends at ``cut`` (a truncated acquisition); reads past it are short."""

    def __init__(self, fh: BinaryIO, cut: int):
        self._fh = fh
        self._cut = cut

    def seek(self, offset: int, whence: int = 0) -> int:
        return self._fh.seek(offset, whence)

    def tell(self) -> int:
        return self._fh.tell()

    def read(self, size: int = -1) -> bytes:
        start = self._fh.tell()
        data = self._fh.read(size)
        return data[: max(0, self._cut - start)]


@pytest.mark.parametrize("level,d,n", [(5, RAID5_DIR, 3), (6, RAID6_DIR, 4)], ids=["raid5", "raid6"])
def test_truncated_member_keeps_the_result_length_and_rebuilds_the_tail(level, d, n) -> None:
    """Pre-existing defect: a short read of a truncated member was spliced into the buffer,
    shrinking read_partial's result. Now the missing tail is unavailable like a bad sector: the
    result keeps its length and, with intact parity, the tail is rebuilt exactly."""
    fhs, vd = _open(d, n)
    try:
        stream = RAID456Stream(vd)
        data_disks, _, _ = _row_roles(stream, TARGET_ROW)
        dev = vd.disk_map[data_disks[0]][1]
        dev.fh = _TruncatedFile(dev.fh, _dev_off(vd, data_disks[0], TARGET_ROW, WIN_POS))
        res = _read(stream)
        assert len(res.data) == N_ROWS * ROW
        assert res.failures == []
        assert res.data == _gt(d, N_ROWS)
        assert res.recovered
    finally:
        _close(fhs)
