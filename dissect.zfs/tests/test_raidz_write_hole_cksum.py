"""Stale parity under a lost data window on RAID-Z2 (the write hole).

Against the real c4_zfs_raidz2 clean_bigfile fixture (skipped where absent), opened read-only;
stale parity and bad sectors are simulated in a child wrapper on read. Blocks are addressed by
their real DVAs, and their checksums are the ones zdb prints for them (``zdb -e -ddddd tank/ 3``,
run over a read-only loop copy of this fixture; the same zdb listing the evaluation harness's
bad-sector reader takes its block list from).

1. Only the unreadable data sectors are rebuilt; every sector that reads is used as read (before
   this change a whole 64 KiB column was rebuilt around a 16 KiB bad window).
2. With the block checksum: reconstructions are tried P first, then Q; one that verifies is
   served, and if none does the rebuilt sectors are a ``rebuild_cksum_mismatch`` gap.
3. Without a checksum: a sector whose P and Q rebuilds disagree is a ``parity_inconsistent`` gap.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import BinaryIO

import pytest

from dissect.zfs import raidz
from dissect.zfs.raidz import PARITY_INCONSISTENT, REBUILD_CKSUM_MISMATCH

FIXTURE = Path(os.environ.get("RAID_CORPUS", "corpus"), "c4_zfs_raidz2/clean_bigfile")
ASHIFT = 12
SECTOR = 1 << ASHIFT
DCOLS = 4
NPARITY = 2
PSIZE = 0x20000
PART_OFFSET = 1048576  # GPT partition 1 of every member (zdb label / zfs_blocks listing)
VDEV_LABEL_START_SIZE = 4 * 1024 * 1024

# (file offset, DVA offset, cksum words) of the first blocks of /fixtures/bigfile.bin, from zdb.
BLOCKS = [
    (0x00000, 0xC0036000, (0x0000303A6372F324, 0x0B764B1152BAFEF0, 0x8AE5561AFC74F7D4, 0x12B78621ADAAC26A)),
    (0x20000, 0xC0078000, (0x000036B9AC9A273B, 0x0D0E5E33C6D102FF, 0x7D09890B6B28C3E1, 0x99E6623482B970C6)),
    (0x40000, 0xC00BA000, (0x00003BA607AB5024, 0x0E2582C3A68579B0, 0xD716760B943964DC, 0x4AD2A97E3C714597)),
    (0x60000, 0xC00FC000, (0x00003F0DC343D064, 0x0FCBEBA88666C096, 0x7272678F53434D8B, 0xDDA702062396FC7A)),
]
BAD_SECTOR = 5  # window: sectors 5..8 of one data column = 16 KiB
BAD_N = 4


class _Child:
    """Child vdev view: partition + label start, read-only; OSError on ``bad`` child ranges, XOR
    ``pat`` over ``xor`` child ranges (stale parity). Never writes."""

    def __init__(self, fh: BinaryIO, bad: list[tuple[int, int]], xor: list[tuple[int, int, int]]):
        self._fh = fh
        self._base = PART_OFFSET + VDEV_LABEL_START_SIZE
        self._bad = bad
        self._xor = xor
        self._pos = 0

    def seek(self, pos: int, whence: int = 0) -> int:
        self._pos = pos
        return pos

    def tell(self) -> int:
        return self._pos

    def read(self, n: int = -1) -> bytes:
        start, end = self._pos, self._pos + n
        for a, b in self._bad:
            if start < b and end > a:
                raise OSError(f"simulated bad sector: child read [{start}:{end}) overlaps [{a}:{b})")
        self._fh.seek(self._base + start)
        data = bytearray(self._fh.read(n))
        for a, b, pat in self._xor:
            lo, hi = max(a, start), min(b, start + len(data))
            for i in range(lo - start, hi - start):
                data[i] ^= pat
        self._pos += len(data)
        return bytes(data)


@pytest.fixture
def fx():
    if not FIXTURE.is_dir():
        pytest.skip(f"real fixture not present on this machine: {FIXTURE}")
    fhs = [(FIXTURE / f"disk{i}.raw").open("rb") for i in range(DCOLS)]
    with (FIXTURE / "bigfile.bin.groundtruth.bin").open("rb") as g:
        gt = g.read(len(BLOCKS) * PSIZE)
    yield fhs, gt
    for fh in fhs:
        fh.close()


def _rmap(dva: int) -> raidz.RaidzMap:
    return raidz.compute_row_map(dva, PSIZE, ASHIFT, DCOLS, NPARITY)


def _children(fhs, rmap, bad_col=None, stale=()):
    """bad_col: map_index of the data column carrying the 16 KiB window; stale: {map_index: pattern}."""
    bad: dict[int, list] = {i: [] for i in range(DCOLS)}
    xor: dict[int, list] = {i: [] for i in range(DCOLS)}
    for c in rmap.columns:
        if c.map_index == bad_col:
            bad[c.devidx].append((c.offset + BAD_SECTOR * SECTOR, c.offset + (BAD_SECTOR + BAD_N) * SECTOR))
        if c.map_index in dict(stale):
            xor[c.devidx].append((c.offset, c.offset + c.size, dict(stale)[c.map_index]))
    return {i: _Child(fhs[i], bad[i], xor[i]) for i in range(DCOLS)}


def _window(rmap, map_index):
    pos = 0
    for c in rmap.data_columns:
        if c.map_index == map_index:
            return pos + BAD_SECTOR * SECTOR, BAD_N * SECTOR
        pos += c.size
    raise AssertionError


def test_fletcher4_of_real_blocks_matches_zdb_cksum(fx) -> None:
    fhs, gt = fx
    for i, (fo, dva, ck) in enumerate(BLOCKS):
        data, failures, detail = raidz.read_row_tolerant(_rmap(dva), _children(fhs, _rmap(dva)), SECTOR)
        assert (failures, detail) == ([], None)
        assert data == gt[fo : fo + PSIZE]
        assert raidz.fletcher4(data) == ck
        assert raidz.zio_checksum_matches(data, ck) == "fletcher4"
        assert raidz.zio_checksum_matches(data[:-1] + bytes([data[-1] ^ 1]), ck) is None


@pytest.mark.parametrize("col", [2, 3], ids=["first_data_col", "second_data_col"])
def test_intact_parity_only_the_window_is_rebuilt_and_verified_with_p(fx, col) -> None:
    fhs, gt = fx
    fo, dva, ck = BLOCKS[1]
    rmap = _rmap(dva)
    data, failures, detail = raidz.read_row_tolerant(rmap, _children(fhs, rmap, col), SECTOR, raidz.make_blkptr_verifier(ck))
    assert failures == []
    assert data == gt[fo : fo + PSIZE]
    assert f"{BAD_N} of " in detail and "block checksum verified (reconstruction from P)" in detail


def test_stale_p_and_q_with_checksum_is_a_cksum_mismatch_gap_over_the_window_only(fx) -> None:
    fhs, gt = fx
    fo, dva, ck = BLOCKS[2]
    rmap = _rmap(dva)
    children = _children(fhs, rmap, 2, stale=((0, 0xA5), (1, 0x3C)))
    data, failures, detail = raidz.read_row_tolerant(rmap, children, SECTOR, raidz.make_blkptr_verifier(ck))
    w = _window(rmap, 2)
    assert [(o, n) for o, n, _ in failures] == [w]
    assert failures[0][2].startswith(REBUILD_CKSUM_MISMATCH) and "tried P, Q" in failures[0][2]
    assert data[w[0] : w[0] + w[1]] == bytes(w[1])
    patched = bytearray(data)
    patched[w[0] : w[0] + w[1]] = gt[fo + w[0] : fo + w[0] + w[1]]
    assert bytes(patched) == gt[fo : fo + PSIZE]
    assert "withheld" in detail


def test_stale_p_only_with_checksum_falls_back_to_q_and_verifies(fx) -> None:
    fhs, gt = fx
    fo, dva, ck = BLOCKS[3]
    rmap = _rmap(dva)
    children = _children(fhs, rmap, 3, stale=((0, 0xA5),))
    data, failures, detail = raidz.read_row_tolerant(rmap, children, SECTOR, raidz.make_blkptr_verifier(ck))
    assert failures == []
    assert data == gt[fo : fo + PSIZE]
    assert "block checksum verified (reconstruction from Q)" in detail


def test_stale_parity_without_checksum_is_a_parity_inconsistent_gap(fx) -> None:
    fhs, gt = fx
    fo, dva, _ck = BLOCKS[0]
    rmap = _rmap(dva)
    for stale in (((0, 0xA5), (1, 0x3C)), ((0, 0xA5),)):
        data, failures, detail = raidz.read_row_tolerant(rmap, _children(fhs, rmap, 2, stale=stale), SECTOR)
        w = _window(rmap, 2)
        assert [(o, n) for o, n, _ in failures] == [w]
        assert failures[0][2].startswith(PARITY_INCONSISTENT) and "P and Q rebuilds disagree" in failures[0][2]
        patched = bytearray(data)
        patched[w[0] : w[0] + w[1]] = gt[fo + w[0] : fo + w[0] + w[1]]
        assert bytes(patched) == gt[fo : fo + PSIZE]


def test_without_checksum_intact_parity_is_cross_checked_and_served(fx) -> None:
    fhs, gt = fx
    fo, dva, _ck = BLOCKS[0]
    rmap = _rmap(dva)
    data, failures, detail = raidz.read_row_tolerant(rmap, _children(fhs, rmap, 3), SECTOR)
    assert failures == []
    assert data == gt[fo : fo + PSIZE]
    assert "cross-checked between parities, all agree" in detail


def test_absent_child_with_stale_parity_and_checksum_withholds_its_column_only(fx) -> None:
    """A data child absent (whole column unreadable) + P and Q stale: the whole 64 KiB column is a
    cksum-mismatch gap; the other data column is returned as read."""
    fhs, gt = fx
    fo, dva, ck = BLOCKS[1]
    rmap = _rmap(dva)
    children = _children(fhs, rmap, None, stale=((0, 0xA5), (1, 0x3C)))
    target = next(c for c in rmap.columns if c.map_index == 2)
    children[target.devidx] = None
    data, failures, _detail = raidz.read_row_tolerant(rmap, children, SECTOR, raidz.make_blkptr_verifier(ck))
    assert [(o, n) for o, n, _ in failures] == [(0, target.size)]
    assert all(r.startswith(REBUILD_CKSUM_MISMATCH) for *_, r in failures)
    assert data[target.size :] == gt[fo + target.size : fo + PSIZE]


# --- checksum fallback and sub-sector rebuilds ----------------------------------------------------


def _children_custom(fhs, rmap, bad_by_map, stale=()):
    """bad_by_map: {map_index: [(child-relative start in column, end)]}; stale: {map_index: pattern}."""
    bad: dict[int, list] = {i: [] for i in range(DCOLS)}
    xor: dict[int, list] = {i: [] for i in range(DCOLS)}
    for c in rmap.columns:
        for lo, hi in bad_by_map.get(c.map_index, []):
            bad[c.devidx].append((c.offset + lo, c.offset + hi))
        if c.map_index in dict(stale):
            xor[c.devidx].append((c.offset, c.offset + c.size, dict(stale)[c.map_index]))
    return {i: _Child(fhs[i], bad[i], xor[i]) for i in range(DCOLS)}


def _silent_wrong(data, failures, gt, fo) -> int:
    lost = set()
    for o, n, _ in failures:
        lost.update(range(o, o + n))
    return sum(1 for i in range(len(data)) if data[i] != gt[fo + i] and i not in lost)


def _window_plus_unsolvable(fhs, rmap):
    """Stale P and Q, a 16 KiB window on data col 2, and sector 12 unreadable on P, D2 and D3
    (three columns: unsolvable on RAIDZ2, so the block checksum cannot be computed)."""
    w = (BAD_SECTOR * SECTOR, (BAD_SECTOR + BAD_N) * SECTOR)
    s12 = (12 * SECTOR, 13 * SECTOR)
    return _children_custom(fhs, rmap, {2: [w, s12], 3: [s12], 0: [s12]}, stale={0: 0xA5, 1: 0x3C})


def test_checksum_not_computable_falls_back_to_the_parity_cross_check(fx) -> None:
    """With a checksum given but a sector unsolvable, the old code served the P
    rebuild of every other rebuilt sector with no P/Q cross-check (16384 silent wrong bytes here),
    so passing a checksum made the read less careful than passing none."""
    fhs, gt = fx
    fo, dva, ck = BLOCKS[2]
    rmap = _rmap(dva)
    results = {}
    for name, verify in (("none", None), ("blkptr", raidz.make_blkptr_verifier(ck))):
        data, failures, detail = raidz.read_row_tolerant(rmap, _window_plus_unsolvable(fhs, rmap), SECTOR, verify)
        assert _silent_wrong(data, failures, gt, fo) == 0
        wo, wl = _window(rmap, 2)
        assert (wo, wl) in [(o, n) for o, n, _ in failures]
        assert next(r for o, n, r in failures if (o, n) == (wo, wl)).startswith(PARITY_INCONSISTENT)
        results[name] = (data, failures)
        if verify is not None:
            assert "block checksum not computable (1 sector positions unsolvable)" in detail
    assert results["none"] == results["blkptr"]


def test_unknown_checksum_algorithm_does_not_turn_correct_rebuilds_into_gaps(fx) -> None:
    """A dataset whose checksum is not supported (or encrypted): calibration over literal blocks
    finds no algorithm, the verifier returns None, and the parity cross-check decides instead."""
    fhs, gt = fx
    samples = []
    for fo, dva, ck in BLOCKS:
        data, failures, detail = raidz.read_row_tolerant(_rmap(dva), _children(fhs, _rmap(dva)), SECTOR)
        samples.append((data, ck))
    assert raidz.calibrate_checksum_algorithms(samples) == ("fletcher4",)
    garbled = [(d, tuple(w ^ 0x5A5A for w in ck)) for d, ck in samples]  # as under skein/edonr/blake3
    assert raidz.calibrate_checksum_algorithms(garbled) == ()

    fo, dva, ck = BLOCKS[1]
    rmap = _rmap(dva)
    unknown = raidz.make_blkptr_verifier(tuple(w ^ 0x5A5A for w in ck), algorithms=())
    data, failures, detail = raidz.read_row_tolerant(rmap, _children(fhs, rmap, 2), SECTOR, unknown)
    assert failures == [] and data == gt[fo : fo + PSIZE]
    assert "block checksum algorithm unknown" in detail and "all agree" in detail
    data, failures, detail = raidz.read_row_tolerant(
        rmap, _children(fhs, rmap, 2, stale={0: 0xA5, 1: 0x3C}), SECTOR, unknown
    )
    assert _silent_wrong(data, failures, gt, fo) == 0
    assert [(o, n) for o, n, _ in failures] == [_window(rmap, 2)]
    assert failures[0][2].startswith(PARITY_INCONSISTENT)


def _sub_ashift(fhs, rmap, stale=(), q_unreadable=False):
    """512 B unreadable at 1 KiB into sector 5 of data col 2 (and, optionally, sector 5 of Q unreadable)."""
    lo = BAD_SECTOR * SECTOR + 1024
    bad = {2: [(lo, lo + 512)]}
    if q_unreadable:
        bad[1] = [(BAD_SECTOR * SECTOR, (BAD_SECTOR + 1) * SECTOR)]
    rel = _window(rmap, 2)[0] + 1024
    return _children_custom(fhs, rmap, bad, stale), rel


def test_sub_ashift_bad_range_rebuilds_only_the_unreadable_512_bytes(fx) -> None:
    """The old code rebuilt the whole 4 KiB sector around a 512 B bad range. Now the
    3.5 KiB that read are served as read and only 512 B is rebuilt (rebuilt_out says so)."""
    fhs, gt = fx
    fo, dva, ck = BLOCKS[1]
    rmap = _rmap(dva)
    children, rel = _sub_ashift(fhs, rmap)
    served: list = []
    data, failures, detail = raidz.read_row_tolerant(rmap, children, SECTOR, raidz.make_blkptr_verifier(ck), served)
    assert failures == [] and data == gt[fo : fo + PSIZE]
    assert served == [(rel, 512)]
    assert "block checksum verified" in detail

    children, rel = _sub_ashift(fhs, rmap, stale={0: 0xA5, 1: 0x3C})
    served = []
    data, failures, detail = raidz.read_row_tolerant(rmap, children, SECTOR, None, served)
    assert [(o, n) for o, n, _ in failures] == [(rel, 512)]
    assert failures[0][2].startswith(PARITY_INCONSISTENT)
    assert served == []
    assert _silent_wrong(data, failures, gt, fo) == 0


def test_single_parity_rebuild_is_checked_against_the_readable_pieces_of_its_sector(fx) -> None:
    """Q unreadable at that sector, so only P can rebuild it (as on RAIDZ1): a stale P rebuild
    disagrees with the 3.5 KiB read directly from the same sector and is withheld."""
    fhs, gt = fx
    fo, dva, _ck = BLOCKS[1]
    rmap = _rmap(dva)
    children, rel = _sub_ashift(fhs, rmap, stale={0: 0xA5}, q_unreadable=True)
    data, failures, detail = raidz.read_row_tolerant(rmap, children, SECTOR)
    assert [(o, n) for o, n, _ in failures] == [(rel, 512)]
    assert "P rebuild disagrees with the directly read bytes of the same sector" in failures[0][2]
    assert _silent_wrong(data, failures, gt, fo) == 0
    children, rel = _sub_ashift(fhs, rmap, q_unreadable=True)
    data, failures, detail = raidz.read_row_tolerant(rmap, children, SECTOR)
    assert failures == [] and data == gt[fo : fo + PSIZE]


def test_rebuilt_out_lists_only_served_rebuilds(fx) -> None:
    """Stale P/Q: the window's rebuild is withheld (cksum mismatch) and so is not in rebuilt_out;
    with intact parity rebuilt_out is exactly the window."""
    fhs, gt = fx
    fo, dva, ck = BLOCKS[1]
    rmap = _rmap(dva)
    served: list = []
    raidz.read_row_tolerant(rmap, _children(fhs, rmap, 2, stale={0: 0xA5, 1: 0x3C}), SECTOR,
                            raidz.make_blkptr_verifier(ck), served)
    assert served == []
    served = []
    raidz.read_row_tolerant(rmap, _children(fhs, rmap, 2), SECTOR, raidz.make_blkptr_verifier(ck), served)
    assert served == [_window(rmap, 2)]
