"""RAIDZ1 "switch the parity every 1MB" placement.

OpenZFS vdev_raidz_map_alloc() (zfs-2.2.2 module/zfs/vdev_raidz.c:421, unchanged on master) swaps
rc_devidx/rc_offset of map columns 0 (P) and 1 (first data column) when the row has single parity
(``rr_firstdatacol == 1``) and bit 20 of the ZIO's vdev offset is set. ``compute_row_map`` did not
model it, so a reader with every member present lost about half of a RAIDZ1 pool's blocks to
checksum mismatches (c4_zfs_raidz1/clean_bigfile: 252 of 516 blocks unrecovered).

The writer here is an independent transcription of the C loop and the swap (``_openzfs_layout``),
not ``compute_row_map``, so the read tests check the module against the source, not against itself.
"""

from __future__ import annotations

import io
import random

import pytest

from dissect.zfs import raidz

ASHIFT = 12
SECTOR = 1 << ASHIFT
MIB = 1 << 20


def _openzfs_layout(offset: int, size: int, dcols: int, nparity: int) -> list[tuple[int, int, int]]:
    """(devidx, child offset, size) per accessed column, map order, as vdev_raidz_map_alloc builds it."""
    b = offset >> ASHIFT
    s = size >> ASHIFT
    f = b % dcols
    o = (b // dcols) << ASHIFT
    q = s // (dcols - nparity)
    r = s - q * (dcols - nparity)
    bc = 0 if r == 0 else r + nparity
    acols = bc if q == 0 else dcols
    cols = []
    for c in range(acols):
        col = f + c
        coff = o
        if col >= dcols:
            col -= dcols
            coff += 1 << ASHIFT
        cols.append([col, coff, ((q + 1) if c < bc else q) << ASHIFT])
    if nparity == 1 and (offset & (1 << 20)):
        cols[0][0], cols[1][0] = cols[1][0], cols[0][0]
        cols[0][1], cols[1][1] = cols[1][1], cols[0][1]
    return [tuple(c) for c in cols]


def _layout(rmap: raidz.RaidzMap) -> list[tuple[int, int, int]]:
    return [(c.devidx, c.offset, c.size) for c in rmap.columns]


@pytest.mark.parametrize("dcols", [2, 3, 4, 5, 8])
@pytest.mark.parametrize("nparity", [1, 2, 3])
def test_map_matches_openzfs_including_bit20_swap(dcols: int, nparity: int) -> None:
    if dcols <= nparity:
        pytest.skip("dcols must exceed nparity")
    rng = random.Random(dcols * 10 + nparity)
    offsets = [0, MIB, MIB + 3 * SECTOR, 2 * MIB, 3 * MIB - SECTOR, 0x122000, 0x20100000]
    offsets += [rng.randrange(0, 1 << 32) & ~(SECTOR - 1) for _ in range(200)]
    for off in offsets:
        for nsec in (1, 2, 3, dcols - nparity, 7, 32):
            got = _layout(raidz.compute_row_map(off, nsec * SECTOR, ASHIFT, dcols, nparity))
            assert got == _openzfs_layout(off, nsec * SECTOR, dcols, nparity), (off, nsec)


def test_raidz1_swap_vectors_by_hand() -> None:
    # 4-wide RAIDZ1, 3-sector full row at 1 MiB: b = 256, f = 0, o = 64 sectors. Unswapped the row
    # would be P on child 0, D0 on child 1; bit 20 is set, so P and D0 trade places.
    rm = raidz.compute_row_map(MIB, 3 * SECTOR, ASHIFT, 4, 1)
    assert _layout(rm) == [(1, 64 * SECTOR, SECTOR), (0, 64 * SECTOR, SECTOR), (2, 64 * SECTOR, SECTOR),
                           (3, 64 * SECTOR, SECTOR)]
    assert [c.devidx for c in rm.parity_columns] == [1]
    # A wrapping row (f = 3): column 1 wraps to child 0 one sector further; the swap moves the
    # wrapped offset to map column 0 with it.
    rm = raidz.compute_row_map(MIB + 3 * SECTOR, 3 * SECTOR, ASHIFT, 4, 1)
    assert _layout(rm)[:2] == [(0, 65 * SECTOR, SECTOR), (3, 64 * SECTOR, SECTOR)]
    # Short row (q == 0): 1 data sector -> P + D only, still swapped.
    rm = raidz.compute_row_map(MIB, SECTOR, ASHIFT, 4, 1)
    assert _layout(rm) == [(1, 64 * SECTOR, SECTOR), (0, 64 * SECTOR, SECTOR)]
    # Bit 20 clear (2 MiB): no swap.
    rm = raidz.compute_row_map(2 * MIB, 3 * SECTOR, ASHIFT, 4, 1)
    assert [c.devidx for c in rm.columns] == [0, 1, 2, 3]


def test_swap_is_raidz1_only() -> None:
    assert raidz.raidz1_parity_swapped(MIB, 1)
    assert raidz.raidz1_parity_swapped(0x122000, 1)
    assert not raidz.raidz1_parity_swapped(2 * MIB, 1)
    assert not raidz.raidz1_parity_swapped(MIB, 2)
    assert not raidz.raidz1_parity_swapped(MIB, 3)
    for nparity in (2, 3):
        # MIB + 2 sectors: b = 258, f = 0, bit 20 set -- identity placement, no swap
        rm = raidz.compute_row_map(MIB + 2 * SECTOR, 6 * SECTOR, ASHIFT, 6, nparity)
        assert [c.devidx for c in rm.columns] == [0, 1, 2, 3, 4, 5]


class _Pool:
    def __init__(self, dcols: int, nsectors: int = 1024) -> None:
        self.dcols = dcols
        self.bufs = {i: bytearray(nsectors * SECTOR) for i in range(dcols)}

    def write(self, offset: int, block: bytes) -> None:
        """Lay ``block`` out as OpenZFS would (independent of compute_row_map); RAIDZ1 P = XOR."""
        cols = _openzfs_layout(offset, len(block), self.dcols, 1)
        data = []
        pos = 0
        for _dev, _off, size in cols[1:]:
            data.append(block[pos : pos + size])
            pos += size
        assert pos == len(block)
        p = bytearray(cols[0][2])
        for d in data:
            for i, x in enumerate(d):
                p[i] ^= x
        for (dev, off, size), payload in zip(cols, [bytes(p), *data]):
            self.bufs[dev][off : off + size] = payload

    def children(self, missing: set[int] = frozenset()) -> dict[int, io.BytesIO | None]:
        return {i: (None if i in missing else io.BytesIO(bytes(buf))) for i, buf in self.bufs.items()}


@pytest.mark.parametrize("offset", [MIB, MIB + 3 * SECTOR, 3 * MIB + 5 * SECTOR, 2 * MIB, 2 * MIB + SECTOR])
@pytest.mark.parametrize("nsec", [1, 2, 3, 5, 32])
def test_raidz1_read_all_present_and_each_member_missing(offset: int, nsec: int) -> None:
    dcols = 4
    pool = _Pool(dcols, nsectors=1024)
    rng = random.Random(offset ^ nsec)
    block = bytes(rng.randrange(256) for _ in range(nsec * SECTOR))
    # The child buffers are 4 MiB; the row lives at child offset ~offset/dcols.
    pool.write(offset, block)
    rm = raidz.compute_row_map(offset, len(block), ASHIFT, dcols, 1)
    assert raidz.read_row(rm, pool.children()) == block
    for gone in range(dcols):
        assert raidz.read_row(rm, pool.children({gone})) == block
        data, failures, _detail = raidz.read_row_tolerant(rm, pool.children({gone}), SECTOR)
        assert data == block and failures == []


def test_unswapped_map_reads_parity_as_data_at_bit20() -> None:
    """The defect itself: reading a bit-20 RAIDZ1 row with P and D0 NOT swapped returns P's bytes
    in place of D0's."""
    pool = _Pool(4)
    rng = random.Random(7)
    block = bytes(rng.randrange(256) for _ in range(3 * SECTOR))
    pool.write(MIB, block)
    rm = raidz.compute_row_map(MIB, len(block), ASHIFT, 4, 1)
    c0, c1 = rm.columns[0], rm.columns[1]
    unswapped = raidz.RaidzMap(
        dcols=4, nparity=1,
        columns=[raidz.RaidzColumn(0, c1.devidx, c1.offset, c0.size), raidz.RaidzColumn(1, c0.devidx, c0.offset, c1.size),
                 *rm.columns[2:]],
    )
    assert raidz.read_row(unswapped, pool.children()) != block
    assert raidz.read_row(rm, pool.children()) == block


def test_raidz1_ditto_union_across_swapped_and_unswapped_copies() -> None:
    """RAIDZ1 ditto union, now that the swap is modelled: copy A at 1 MiB (swapped, f = 0) and copy
    B at 2 MiB + 2 sectors (not swapped, f = 2). With children 0 and 1 gone each copy alone has two
    of its four symbols missing (> nparity), but together every symbol is held."""
    pool = _Pool(4)
    rng = random.Random(11)
    block = bytes(rng.randrange(256) for _ in range(3 * SECTOR))
    a_off, b_off = MIB, 2 * MIB + 2 * SECTOR
    pool.write(a_off, block)
    pool.write(b_off, block)
    rmaps = [raidz.compute_row_map(o, len(block), ASHIFT, 4, 1) for o in (a_off, b_off)]
    ch = pool.children({0, 1})
    for rm in rmaps:
        with pytest.raises(raidz.RAIDZError):
            raidz.read_row(rm, ch)
    assert raidz.read_row_ditto(rmaps, ch) == block
    assert raidz.read_row_ditto(rmaps, pool.children({0})) == block
