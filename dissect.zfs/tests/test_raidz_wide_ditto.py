"""8-wide RAIDZ2 past its tolerance: per-row erasure limits, P-only / Q-only / P+Q, and decoding a
block from the union of its ditto copies (``raidz.read_row_ditto``).

Every vector is synthetic and self-contained: a block's bytes are split into columns by
``compute_row_map`` (dcols=8, nparity=2, ashift=12), P and Q are computed by an INDEPENDENT
closed-form reference (not the module's fold), and each column is written into its child's
buffer at the column's own offset -- so rows that wrap (``f + c >= dcols``), rows with unequal
column sizes (``r != 0``), and short rows (``q == 0``: 1 data + 2 parity, 3 data + 2 parity) are
all laid out exactly as the module expects to find them on a real member.
"""

from __future__ import annotations

import io
import itertools
import random

import pytest

from dissect.zfs import raidz
from dissect.zfs.exceptions import RAIDZError

ASHIFT = 12
SECTOR = 1 << ASHIFT
DCOLS = 8
NPARITY = 2
CHILD_SECTORS = 512  # 2 MiB per synthetic child: room for copies up to ~4000 vdev sectors apart


def _gf_pow2(exp: int) -> int:
    r = 1
    for _ in range(exp):
        r = raidz.gf_mul(r, 2)
    return r


def _ref_pq(data_cols: list[bytes], size: int) -> tuple[bytes, bytes]:
    """Reference P and Q over data columns zero-padded to ``size`` (the parity column size).
    Q = XOR_i 2**(ndata-1-i) * D_i -- closed form, independent of raidz._q_syndrome_present."""
    ndata = len(data_cols)
    p = bytearray(size)
    q = bytearray(size)
    for i, col in enumerate(data_cols):
        w = _gf_pow2(ndata - 1 - i)
        tbl = bytes(raidz.gf_mul(w, b) for b in range(256))
        for j, b in enumerate(col):
            p[j] ^= b
            q[j] ^= tbl[b]
    return bytes(p), bytes(q)


class _Pool:
    """Eight synthetic children; blocks are written as real RAID-Z rows."""

    def __init__(self) -> None:
        self.bufs = {i: bytearray(CHILD_SECTORS * SECTOR) for i in range(DCOLS)}
        self._fh: dict | None = None

    def write_block(self, offset_sectors: int, block: bytes) -> raidz.RaidzMap:
        assert len(block) % SECTOR == 0
        rmap = raidz.compute_row_map(offset_sectors * SECTOR, len(block), ASHIFT, DCOLS, NPARITY)
        pos = 0
        data = []
        for c in rmap.data_columns:
            data.append(block[pos : pos + c.size])
            pos += c.size
        assert pos == len(block)
        psize = rmap.parity_columns[0].size
        p, q = _ref_pq(data, psize)
        payload = {rmap.columns[0].map_index: p, rmap.columns[1].map_index: q}
        for c, d in zip(rmap.data_columns, data):
            payload[c.map_index] = d
        for c in rmap.columns:
            b = payload[c.map_index]
            assert len(b) == c.size
            self.bufs[c.devidx][c.offset : c.offset + c.size] = b
        self._fh = None
        return rmap

    def children(self, missing=()) -> dict:
        if self._fh is None:
            self._fh = {i: io.BytesIO(bytes(self.bufs[i])) for i in range(DCOLS)}
        return {i: (None if i in missing else self._fh[i]) for i in range(DCOLS)}


def _block(sectors: int, seed: int) -> bytes:
    rng = random.Random(seed)
    return bytes(rng.getrandbits(8) for _ in range(sectors * SECTOR))


# ------------------------------------------------------------------ single copy, per-row limits

@pytest.mark.parametrize(
    "sectors,offset_sectors",
    [
        (6, 0),  # q=1, r=0: 8 equal columns
        (8, 3),  # q=1, r=2, bc=4: unequal column sizes, starts at child 3
        (32, 5),  # q=5, r=2: a 128 KiB-class row, starts at child 5 (wraps)
    ],
)
def test_full_width_row_every_missing_pattern(sectors, offset_sectors):
    """A row touching all 8 children: every pattern of <= 2 missing children decodes (P-only,
    Q-only and P+Q all occur among them); every pattern of 3 raises."""
    pool = _Pool()
    block = _block(sectors, seed=sectors)
    rmap = pool.write_block(offset_sectors, block)
    assert len(rmap.columns) == DCOLS
    for n_missing in (0, 1, 2):
        for missing in itertools.combinations(range(DCOLS), n_missing):
            assert raidz.read_row(rmap, pool.children(missing)) == block, missing
    for missing in itertools.combinations(range(DCOLS), 3):
        with pytest.raises(RAIDZError):
            raidz.read_row(rmap, pool.children(missing))


def test_p_only_q_only_and_pq_paths_on_8wide_explicitly():
    pool = _Pool()
    block = _block(6, seed=1)
    rmap = pool.write_block(0, block)
    p_dev, q_dev = rmap.columns[0].devidx, rmap.columns[1].devidx
    d = [c.devidx for c in rmap.data_columns]
    # P-only: one data column and Q missing
    assert raidz.read_row(rmap, pool.children({d[3], q_dev})) == block
    # Q-only: one data column and P missing -- the first and the last data column (extreme Q weights)
    assert raidz.read_row(rmap, pool.children({d[0], p_dev})) == block
    assert raidz.read_row(rmap, pool.children({d[5], p_dev})) == block
    # P+Q: every pair of data columns
    for x, y in itertools.combinations(d, 2):
        assert raidz.read_row(rmap, pool.children({x, y})) == block


@pytest.mark.parametrize("offset_sectors", [0, 5, 6, 7])
def test_short_row_one_data_two_parity(offset_sectors):
    """psize = 1 sector: 3 columns (P, Q, D), a 3-way copy; offsets 6 and 7 wrap onto the next
    sector of children 0/1. Any one of its 3 children suffices; the other 5 are irrelevant."""
    pool = _Pool()
    block = _block(1, seed=offset_sectors)
    rmap = pool.write_block(offset_sectors, block)
    devs = [c.devidx for c in rmap.columns]
    assert len(devs) == 3
    others = [i for i in range(DCOLS) if i not in devs]
    for keep in devs:
        # everything except `keep` missing -- 7 of 8 children gone
        missing = set(range(DCOLS)) - {keep}
        assert raidz.read_row(rmap, pool.children(missing)) == block
    with pytest.raises(RAIDZError):
        raidz.read_row(rmap, pool.children(set(devs)))
    # 3 missing children elsewhere do not matter to this row
    assert raidz.read_row(rmap, pool.children(set(others[:3]))) == block


def test_short_row_three_data_two_parity_past_vdev_tolerance():
    """psize = 3 sectors: 5 columns. With 3 of 8 children gone the row is decodable exactly when
    at most 2 of ITS columns are among them -- the decision is per row, not per vdev."""
    pool = _Pool()
    block = _block(3, seed=3)
    rmap = pool.write_block(2, block)
    devs = {c.devidx for c in rmap.columns}
    assert len(devs) == 5
    n_ok = n_bad = 0
    for missing in itertools.combinations(range(DCOLS), 3):
        hit = len(devs & set(missing))
        if hit <= 2:
            assert raidz.read_row(rmap, pool.children(missing)) == block
            n_ok += 1
        else:
            with pytest.raises(RAIDZError):
                raidz.read_row(rmap, pool.children(missing))
            n_bad += 1
    assert n_ok and n_bad


# ------------------------------------------------------------------ ditto copies

def _two_copies(sectors: int, off_a: int, off_b: int, seed: int):
    pool = _Pool()
    block = _block(sectors, seed=seed)
    ra = pool.write_block(off_a, block)
    rb = pool.write_block(off_b, block)
    return pool, block, [ra, rb]


def _union_unknown(rmaps, missing):
    return [m for m in range(len(rmaps[0].columns)) if all(r.columns[m].devidx in missing for r in rmaps)]


@pytest.mark.parametrize("sectors", [6, 7, 8])
def test_ditto_union_decodes_where_every_copy_alone_fails(sectors):
    """Two copies of a full-width block at different rotations (child 0 and child 3), 3 or 4 of 8
    children missing: each copy alone always fails, the union decodes exactly when <= 2 symbols
    are unknown in both copies. At rotation 3 that holds for EVERY 3-missing pattern (at most 2
    positions m have both child m and child m+3 missing), and for some but not all 4-missing ones."""
    pool, block, rmaps = _two_copies(sectors, 0, 100 * DCOLS + 3, seed=10 + sectors)
    n_union = {3: 0, 4: 0}
    n_none = {3: 0, 4: 0}
    for missing in itertools.chain(itertools.combinations(range(DCOLS), 3),
                                   itertools.combinations(range(DCOLS), 4)):
        ch = pool.children(missing)
        for r in rmaps:
            with pytest.raises(RAIDZError):
                raidz.read_row(r, ch)
        if len(_union_unknown(rmaps, set(missing))) <= NPARITY:
            assert raidz.read_row_ditto(rmaps, ch) == block, missing
            n_union[len(missing)] += 1
        else:
            with pytest.raises(RAIDZError):
                raidz.read_row_ditto(rmaps, ch)
            n_none[len(missing)] += 1
    assert n_union[3] == 56 and n_none[3] == 0
    assert n_union[4] > 0 and n_none[4] > 0


def test_ditto_union_all_data_symbols_spliced_without_parity():
    """A pattern where the union holds every data symbol: a pure splice, no parity math."""
    pool, block, rmaps = _two_copies(6, 0, 800 + 4, seed=5)
    # copy A: positions 0..7 on children 0..7; copy B on 4,5,6,7,0,1,2,3.
    missing = {0, 1, 2}  # A lacks P,Q,D0 ; B has pos 4,5,6 (children 0,1,2) missing -> D2,D3,D4
    assert _union_unknown(rmaps, missing) == []
    assert raidz.read_row_ditto(rmaps, pool.children(missing)) == block


def test_ditto_union_with_three_copies_and_parity():
    pool = _Pool()
    block = _block(7, seed=7)
    rmaps = [pool.write_block(o, block) for o in (0, 2000 + 2, 3000 + 5)]
    n = 0
    for missing in itertools.combinations(range(DCOLS), 4):  # past tolerance by 2
        unk = _union_unknown(rmaps, set(missing))
        if len(unk) <= NPARITY:
            assert raidz.read_row_ditto(rmaps, pool.children(missing)) == block
            n += 1
    assert n > 0


def test_ditto_congruent_copies_give_nothing_extra():
    """Copies whose start offsets differ by a multiple of dcols sectors land on the SAME children
    (what ZFS does when both copies sit at the same place in different metaslabs): the union is
    exactly one copy, so it decodes iff a single copy does."""
    pool, block, rmaps = _two_copies(6, 3, 3 + 40 * DCOLS, seed=9)
    assert [c.devidx for c in rmaps[0].columns] == [c.devidx for c in rmaps[1].columns]
    for missing in itertools.combinations(range(DCOLS), 3):
        with pytest.raises(RAIDZError):
            raidz.read_row_ditto(rmaps, pool.children(missing))
    for missing in itertools.combinations(range(DCOLS), 2):
        assert raidz.read_row_ditto(rmaps, pool.children(missing)) == block


def test_ditto_short_rows_three_way_copies():
    """1-sector block, two copies on disjoint column triples: any one of 6 children suffices."""
    pool, block, rmaps = _two_copies(1, 0, 100 * DCOLS + 4, seed=11)
    held_any = {c.devidx for r in rmaps for c in r.columns}
    assert len(held_any) == 6
    for keep in held_any:
        assert raidz.read_row_ditto(rmaps, pool.children(set(range(DCOLS)) - {keep})) == block


def test_ditto_rejects_mismatched_shapes():
    # RAIDZ1 is no longer refused: compute_row_map models OpenZFS's bit-20 P/D0 swap,
    # so map positions hold the same symbol in every copy (see
    # test_raidz1_parity_swap.py::test_raidz1_ditto_union_across_swapped_and_unswapped_copies).
    a = raidz.compute_row_map(0, 6 * SECTOR, ASHIFT, DCOLS, NPARITY)
    b = raidz.compute_row_map(8 * SECTOR, 7 * SECTOR, ASHIFT, DCOLS, NPARITY)
    with pytest.raises(RAIDZError, match="row shape"):
        raidz.read_row_ditto([a, b], {})
    with pytest.raises(RAIDZError):
        raidz.read_row_ditto([], {})


def test_ditto_symbol_sources_prefers_first_copy_and_reports_gaps():
    a = raidz.compute_row_map(0, 6 * SECTOR, ASHIFT, DCOLS, NPARITY)
    b = raidz.compute_row_map((800 + 4) * SECTOR, 6 * SECTOR, ASHIFT, DCOLS, NPARITY)
    ch = {i: (None if i in (0, 4) else io.BytesIO(b"")) for i in range(DCOLS)}
    src = raidz.ditto_symbol_sources([a, b], ch)
    # position 0: copy A on child 0 (missing), copy B on child 4 (missing) -> unknown
    assert src[0] is None and src[4] is None
    assert src[1][0] == 0  # copy A, child 1
    assert all(s is not None for m, s in enumerate(src) if m not in (0, 4))
