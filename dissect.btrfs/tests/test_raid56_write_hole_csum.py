"""Stale parity under a lost data window on Btrfs RAID5 (the write hole).

Against the real c4_btrfs_raid5 clean_bigfile fixture (skipped where absent), opened read-only;
the stale P chunk and the bad sectors are simulated in a file-handle wrapper on read.

1. Only the unreadable sub-blocks are rebuilt: every byte that reads on its own device is served
   as read (before this change the whole 64 KiB stripe unit around a bad window was rebuilt).
2. Every rebuilt data sector is checked against the csum tree (crc32c): a mismatch is a failure
   ``rebuild_csum_mismatch...`` covering the rebuilt bytes only; a match says "csum verified";
   no checksum (nodatasum) serves the rebuild marked "unverified", with no failure.
"""

from __future__ import annotations

import os
from bisect import bisect_right
from pathlib import Path
from typing import BinaryIO

import pytest

from dissect.btrfs.btrfs import Btrfs
from dissect.btrfs.stream import REBUILD_CSUM_MISMATCH, _get_stripe_read_info

CORPUS = Path(os.environ.get("RAID_CORPUS", "corpus"), "c4_btrfs_raid5/clean_bigfile")
KiB = 1024
N_ROWS = 6
ROW = 3
WIN_POS = 20 * KiB
WIN_LEN = 16 * KiB


class _DamagedFile:
    """Read-only wrapper: OSError on reads overlapping ``bad``; ``xor`` ranges XORed on the way out."""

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
        gt = g.read(N_ROWS * row_width)
    yield fs, chunk, logical, row0, row_width, gt
    for fh in fhs:
        fh.close()


def _phys(chunk, row0: int, r: int, col: int) -> int:
    return (row0 + r + col) % chunk.num_stripes


def _damage(chunk, row0, bad: dict[int, list[tuple[int, int, int]]], stale: dict[int, list[tuple[int, int]]]):
    """bad: phys -> [(local row, pos, len)]; stale: phys -> [(local row, pattern)] (whole stripe unit)."""
    sl = chunk.stripe_length
    for p in set(bad) | set(stale):
        s = chunk.stripes[p]
        b = [(s.offset + (row0 + r) * sl + pos, s.offset + (row0 + r) * sl + pos + ln) for r, pos, ln in bad.get(p, [])]
        x = [(s.offset + (row0 + r) * sl, s.offset + (row0 + r + 1) * sl, pat) for r, pat in stale.get(p, [])]
        chunk.stripes[p] = s._replace(fh=_DamagedFile(s.fh, b, x))


def _win(chunk, row_width: int, col: int, pos: int = WIN_POS) -> int:
    """Offset (relative to the file start) of `pos` in data column `col` of local row ROW."""
    return ROW * row_width + col * chunk.stripe_length + pos


def _setup(ctx, stale: bool, col: int = 0, pos: int = WIN_POS, ln: int = WIN_LEN):
    fs, chunk, logical, row0, row_width, gt = ctx
    p_phys = _phys(chunk, row0, ROW, chunk.data_stripes)
    _damage(chunk, row0, {_phys(chunk, row0, ROW, col): [(ROW, pos, ln)]}, {p_phys: [(ROW, 0xA5)]} if stale else {})
    return fs, chunk, logical, row_width, gt


def test_stale_parity_rebuild_is_caught_by_csum_and_only_the_window_is_a_gap(ctx) -> None:
    fs, chunk, logical, row_width, gt = _setup(ctx, stale=True)
    res = fs._logical_fh.read_partial(logical, N_ROWS * row_width)
    w = _win(chunk, row_width, 0)
    assert [(f.offset - logical, f.length) for f in res.failures] == [(w, WIN_LEN)]
    assert res.failures[0].reason.startswith(REBUILD_CSUM_MISMATCH)
    assert res.recovered == []
    assert res.data[w : w + WIN_LEN] == bytes(WIN_LEN)
    patched = bytearray(res.data)
    patched[w : w + WIN_LEN] = gt[w : w + WIN_LEN]
    assert bytes(patched) == gt


def test_intact_parity_rebuild_is_served_and_csum_verified(ctx) -> None:
    fs, chunk, logical, row_width, gt = _setup(ctx, stale=False)
    res = fs._logical_fh.read_partial(logical, N_ROWS * row_width)
    assert res.failures == []
    assert res.data == gt
    w = _win(chunk, row_width, 0)
    assert sum(r.length for r in res.recovered) == WIN_LEN
    assert min(r.offset for r in res.recovered) - logical == w
    assert max(r.offset + r.length for r in res.recovered) - logical == w + WIN_LEN
    assert all(r.detail.endswith("; csum verified") for r in res.recovered)


def test_verify_csum_false_serves_the_stale_rebuild_but_only_the_window(ctx) -> None:
    """Sub-block-first alone (no checksum): exactly the 16 KiB window is wrong (XOR 0xA5), the other
    48 KiB of the stripe unit are returned as read."""
    fs, chunk, logical, row_width, gt = _setup(ctx, stale=True)
    res = fs._logical_fh.read_partial(logical, N_ROWS * row_width, verify_csum=False)
    assert res.failures == []
    w = _win(chunk, row_width, 0)
    diff = [i for i in range(len(gt)) if res.data[i] != gt[i]]
    assert diff[0] >= w and diff[-1] < w + WIN_LEN
    assert all(res.data[i] ^ gt[i] == 0xA5 for i in range(w, w + WIN_LEN))
    assert sum(r.length for r in res.recovered) == WIN_LEN


def test_nodatasum_rebuild_is_served_marked_unverified(ctx, monkeypatch) -> None:
    """No data checksum for the sectors (as on a nodatasum extent): the rebuild is served, no gap,
    and every recovered range says it is unverified."""
    fs, chunk, logical, row_width, gt = _setup(ctx, stale=True)
    monkeypatch.setattr(fs, "data_csum", lambda _logical: None)
    res = fs._logical_fh.read_partial(logical, N_ROWS * row_width)
    assert res.failures == []
    assert sum(r.length for r in res.recovered) == WIN_LEN
    assert all("unverified: no data checksum" in r.detail for r in res.recovered)


def test_partial_sector_window_gap_covers_only_rebuilt_bytes(ctx) -> None:
    """2 KiB bad inside a 4 KiB sector: on mismatch only the 2 rebuilt KiB are a gap; the other
    2 KiB of the sector, read directly, are served as read (== ground truth)."""
    pos = 20 * KiB + 1024
    fs, chunk, logical, row_width, gt = _setup(ctx, stale=True, pos=pos, ln=2 * KiB)
    res = fs._logical_fh.read_partial(logical, N_ROWS * row_width)
    w = _win(chunk, row_width, 0, pos)
    assert [(f.offset - logical, f.length) for f in res.failures] == [(w, 2 * KiB)]
    patched = bytearray(res.data)
    patched[w : w + 2 * KiB] = gt[w : w + 2 * KiB]
    assert bytes(patched) == gt


def test_request_starting_inside_a_rebuilt_sector_still_verifies(ctx) -> None:
    """The request starts 1 KiB into the first bad sector: the rest of that sector is fetched to
    check it, and the mismatch is still reported for the rebuilt bytes inside the request."""
    fs, chunk, logical, row_width, gt = _setup(ctx, stale=True)
    w = _win(chunk, row_width, 0)
    start = logical + w + 1024
    res = fs._logical_fh.read_partial(start, WIN_LEN + 8 * KiB)
    assert [(f.offset - start, f.length) for f in res.failures] == [(0, WIN_LEN - 1024)]
    assert res.failures[0].reason.startswith(REBUILD_CSUM_MISMATCH)


def test_missing_device_row_with_stale_parity_is_one_gap_other_rows_verified(ctx) -> None:
    """A device absent + stale P in one row: its data unit in that row fails the csum (64 KiB gap);
    its units in the other rows are rebuilt and verified."""
    fs, chunk, logical, row0, row_width, gt = ctx
    p_phys = _phys(chunk, row0, ROW, chunk.data_stripes)
    target = _phys(chunk, row0, ROW, 1)
    _damage(chunk, row0, {}, {p_phys: [(ROW, 0xA5)]})
    chunk.stripes[target] = chunk.stripes[target]._replace(fh=None)
    res = fs._logical_fh.read_partial(logical, N_ROWS * row_width)
    w = ROW * row_width + chunk.stripe_length
    assert [(f.offset - logical, f.length) for f in res.failures] == [(w, chunk.stripe_length)]
    assert res.failures[0].reason.startswith(REBUILD_CSUM_MISMATCH)
    assert res.recovered and all(r.detail.endswith("; csum verified") for r in res.recovered)
    patched = bytearray(res.data)
    patched[w : w + chunk.stripe_length] = gt[w : w + chunk.stripe_length]
    assert bytes(patched) == gt


def _one_sector_two_devices(ctx, stale: bool):
    """Data col 0 bad for one 4 KiB sector at WIN_POS; P bad for the first 512 B of it: 512 B truly
    lost (two of three stripes), 3.5 KiB rebuildable from P."""
    fs, chunk, logical, row0, row_width, gt = ctx
    p_phys = _phys(chunk, row0, ROW, chunk.data_stripes)
    d_phys = _phys(chunk, row0, ROW, 0)
    _damage(chunk, row0, {d_phys: [(ROW, WIN_POS, 4 * KiB)], p_phys: [(ROW, WIN_POS, 512)]},
            {p_phys: [(ROW, 0xA5)]} if stale else {})
    return fs, chunk, logical, row_width, gt


def test_sector_with_rebuilt_and_unrecoverable_bytes_is_not_a_csum_gap(ctx) -> None:
    """The zero fill of the 512 truly lost bytes fails the sector's crc32c
    whatever the rebuilt bytes are, so the check says nothing; the correctly rebuilt 3.5 KiB must be
    served (marked unverified), and only the 512 B is a gap, with a non-csum reason."""
    fs, chunk, logical, row_width, gt = _one_sector_two_devices(ctx, stale=False)
    res = fs._logical_fh.read_partial(logical, N_ROWS * row_width)
    w = _win(chunk, row_width, 0)
    assert [(f.offset - logical - w, f.length) for f in res.failures] == [(0, 512)]
    assert not res.failures[0].reason.startswith(REBUILD_CSUM_MISMATCH)
    assert res.data[w + 512 : w + 4096] == gt[w + 512 : w + 4096]
    assert sum(r.length for r in res.recovered) == 3584
    assert min(r.offset for r in res.recovered) - logical - w == 512
    assert max(r.offset + r.length for r in res.recovered) - logical - w == 4096
    assert all(r.detail.endswith("; unverified: part of the sector is unrecoverable") for r in res.recovered)
    patched = bytearray(res.data)
    patched[w : w + 512] = gt[w : w + 512]
    assert bytes(patched) == gt


def test_sector_with_rebuilt_and_unrecoverable_bytes_stale_parity_is_labelled_unverified(ctx) -> None:
    """Same damage with stale P: the checksum cannot decide, so the 3.5 KiB rebuild is served wrong,
    but labelled unverified in .recovered (not "csum verified"), and no csum-mismatch gap is claimed."""
    fs, chunk, logical, row_width, gt = _one_sector_two_devices(ctx, stale=True)
    res = fs._logical_fh.read_partial(logical, N_ROWS * row_width)
    w = _win(chunk, row_width, 0)
    assert [(f.offset - logical - w, f.length) for f in res.failures] == [(0, 512)]
    assert sum(r.length for r in res.recovered) == 3584
    assert min(r.offset for r in res.recovered) - logical - w == 512
    assert max(r.offset + r.length for r in res.recovered) - logical - w == 4096
    assert all("unverified" in r.detail and "csum verified" not in r.detail for r in res.recovered)
    assert res.data[w + 512 : w + 4096] != gt[w + 512 : w + 4096]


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


def test_truncated_device_keeps_the_result_length_and_rebuilds_the_tail(ctx) -> None:
    """Pre-existing defect: a short read of a truncated device image was spliced into the
    buffer, shrinking read_partial's result. Now the missing tail is unavailable like a bad sector:
    the result keeps its length and, with intact parity, the tail is rebuilt and csum-verified."""
    fs, chunk, logical, row0, row_width, gt = ctx
    d_phys = _phys(chunk, row0, ROW, 0)
    s = chunk.stripes[d_phys]
    cut = s.offset + (row0 + ROW) * chunk.stripe_length + WIN_POS
    chunk.stripes[d_phys] = s._replace(fh=_TruncatedFile(s.fh, cut))
    res = fs._logical_fh.read_partial(logical, N_ROWS * row_width)
    assert len(res.data) == N_ROWS * row_width
    assert res.failures == []
    assert res.data == gt
    assert res.recovered and all("csum verified" in r.detail for r in res.recovered)
