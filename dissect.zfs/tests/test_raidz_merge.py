"""read_row_tolerant regressions: write-hole checks combined with sub-sector refinement.

1. Crash fix: on a wide RAID-Z2 with a member ABSENT, a row's last sector position has columns of
   zero length (``compute_row_map``'s q/q+1 split). An earlier version built that position's children with
   ``None`` for the absent member even where its column holds no byte there; when no other column
   was unavailable it went to ``read_row_literal``, which raised ``RAIDZError`` out of
   ``read_row_tolerant`` -- the whole read failed on an 8-wide RAID-Z2 with one member absent,
   inside the redundancy. A zero-length column is now available (empty) whether or not its child
   is present.
2. Sub-sector refinement under the write-hole checks: a sector position unsolvable as a whole (more than nparity columns
   unreadable somewhere in it) is re-solved in 512-byte pieces, parity included; a rebuilt piece
   goes through the write-hole checks (block checksum when it can decide, else the parity cross-check).
"""

from __future__ import annotations

import random

import pytest

from dissect.zfs import raidz
from tests.test_raidz_subsector_gap_tightness import (
    DCOLS,
    NPARITY,
    SECTOR,
    _assert_sound,
    _children,
    _write_block,
)


def _absent(children: dict, devidx: int) -> dict:
    out = dict(children)
    out[devidx] = None
    return out


def _short_data_columns(rmap):
    longest = max(c.size for c in rmap.columns)
    return [c for c in rmap.data_columns if c.size < longest]


@pytest.mark.parametrize(("sectors", "seed"), [(8, 11), (13, 12), (20, 13), (32, 14)])
def test_member_absent_on_a_short_column_of_8_wide_raidz2_is_read_not_raised(sectors, seed):
    block, rmap, bufs = _write_block(sectors, 0, seed=seed)
    assert rmap.dcols == DCOLS == 8 and rmap.nparity == NPARITY == 2
    shorts = _short_data_columns(rmap)
    assert shorts, "geometry must have a short data column (a zero-length column at the last position)"
    for col in shorts + [c for c in rmap.columns if c.map_index < NPARITY]:
        data, failures, detail = raidz.read_row_tolerant(rmap, _absent(_children(rmap, bufs, {}), col.devidx),
                                                         SECTOR)
        assert failures == []
        assert data == block
        if col.map_index >= NPARITY:
            assert detail is not None and "rebuilt" in detail


def test_member_absent_plus_one_bad_sector_is_exact():
    """One member absent (a short column) and one bad sector on another member: 2 = nparity
    unavailable at that position, still inside the redundancy."""
    block, rmap, bufs = _write_block(13, 2, seed=21)
    short = _short_data_columns(rmap)[0]
    other = next(c for c in rmap.data_columns if c.devidx != short.devidx and c.size >= 2 * SECTOR)
    children = _absent(_children(rmap, bufs, {other.devidx: [(SECTOR, 2 * SECTOR)]}), short.devidx)
    data, failures, _ = raidz.read_row_tolerant(rmap, children, SECTOR)
    assert failures == []
    assert data == block


def _three_bad_two_halves(seed):
    """Data columns A (first half of sector 2), B (second half), C (all of sector 2): 3 > nparity
    unavailable over the sector as a whole, 2 over each 2048-byte half -- solvable piece by piece."""
    block, rmap, bufs = _write_block(32, 0, seed=seed)
    a, b, c = (rmap.data_columns[i].devidx for i in (0, 2, 4))
    bad = {a: [(2 * SECTOR, 2 * SECTOR + 2048)], b: [(2 * SECTOR + 2048, 3 * SECTOR)], c: [(2 * SECTOR, 3 * SECTOR)]}
    return block, rmap, bufs, bad


def test_refined_rebuild_is_checked_by_the_block_checksum():
    block, rmap, bufs, bad = _three_bad_two_halves(31)
    served = []
    data, failures, detail = raidz.read_row_tolerant(rmap, _children(rmap, bufs, bad), SECTOR,
                                                     lambda d: d == block, served)
    assert failures == []
    assert data == block
    assert "512-byte pieces" in detail and "block checksum verified" in detail
    assert sum(ln for _, ln in served) == 2048 + 2048 + SECTOR  # A half, B half, C whole sector


def test_refined_rebuild_failing_the_checksum_is_withheld_readable_bytes_kept():
    block, rmap, bufs, bad = _three_bad_two_halves(32)
    data, failures, detail = raidz.read_row_tolerant(rmap, _children(rmap, bufs, bad), SECTOR, lambda d: False)
    assert sum(ln for _, ln, _ in failures) == 2048 + 2048 + SECTOR
    assert all(r.startswith(raidz.REBUILD_CKSUM_MISMATCH) for _, _, r in failures)
    _assert_sound(block, data, failures)
    assert "512-byte pieces" in detail


def test_refined_rebuild_from_stale_parity_is_withheld_by_the_block_checksum():
    """The same geometry with P stale over sector 2 (a write hole): every piece is solvable, so the
    block checksum decides, and the wrong P+Q rebuild of each piece is withheld, never served."""
    block, rmap, bufs, bad = _three_bad_two_halves(33)
    p = rmap.columns[0]
    bufs[p.devidx][p.offset + 2 * SECTOR : p.offset + 3 * SECTOR] = bytes(SECTOR)
    data, failures, detail = raidz.read_row_tolerant(rmap, _children(rmap, bufs, bad), SECTOR,
                                                     lambda d: d == block)
    _assert_sound(block, data, failures)
    assert sum(ln for _, ln, _ in failures) == 2048 + 2048 + SECTOR
    assert all(r.startswith(raidz.REBUILD_CKSUM_MISMATCH) for _, _, r in failures)
    assert "512-byte pieces" in detail


@pytest.mark.parametrize("seed", range(6))
def test_random_damage_with_a_member_absent_stays_sound(seed):
    rng = random.Random(4000 + seed)
    block, rmap, bufs = _write_block(rng.choice([7, 13, 26, 32]), rng.randrange(0, 8), seed=seed)
    gone = rng.choice([c.devidx for c in rmap.columns])
    maxlen = max(c.size for c in rmap.columns)
    bad = {}
    for d in rng.sample([x for x in range(DCOLS) if x != gone], rng.randint(1, 3)):
        s = rng.randrange(0, maxlen // 512) * 512
        bad[d] = [(s, min(maxlen, s + rng.randint(1, 8) * 512))]
    data, failures, _ = raidz.read_row_tolerant(rmap, _absent(_children(rmap, bufs, bad), gone), SECTOR)
    _assert_sound(block, data, failures)
