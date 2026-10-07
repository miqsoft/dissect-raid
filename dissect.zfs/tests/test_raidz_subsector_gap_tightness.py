"""Sub-sector gap tightness of ``raidz.read_row_tolerant``.

An 8-wide RAIDZ2 with ashift=12 allocates in 4 KiB sectors, but a member fails reads in its own
logical blocks (512 B on the dm/loop devices an examiner images through, and on 512n/512e disks).
P and Q are byte-wise, so a sector position whose columns are unreadable over DIFFERENT parts of
the sector -- or only over part of it -- is solvable piece by piece. The evaluation's overlap control
put a bad window at column offset 10240 (2.5 sectors) on 5 of 8 members; an earlier read_row_tolerant
flagged the whole 4 KiB sector 2 of each damaged data column, 2048 B more than the
evidence loses when the evidence is 512-byte granular.

Every vector is synthetic and self-contained (the same construction as test_raidz_wide_ditto.py:
columns from compute_row_map, P/Q from an independent closed-form reference). Bad ranges are
512-byte granular. The oracle is the code's exact erasure bound at 512-byte resolution: a data
byte is lost iff its column is unreadable over its 512-byte piece AND more than nparity of the
row's columns are unreadable over that piece.
"""

from __future__ import annotations

import io
import random

import pytest

from dissect.zfs import raidz

ASHIFT = 12
SECTOR = 1 << ASHIFT
PIECE = 512
DCOLS = 8
NPARITY = 2
CHILD_SECTORS = 64


def _gf_pow2(exp: int) -> int:
    r = 1
    for _ in range(exp):
        r = raidz.gf_mul(r, 2)
    return r


def _ref_pq(data_cols: list[bytes], size: int) -> tuple[bytes, bytes]:
    ndata = len(data_cols)
    p = bytearray(size)
    q = bytearray(size)
    for i, col in enumerate(data_cols):
        tbl = bytes(raidz.gf_mul(_gf_pow2(ndata - 1 - i), b) for b in range(256))
        for j, b in enumerate(col):
            p[j] ^= b
            q[j] ^= tbl[b]
    return bytes(p), bytes(q)


class _Flaky:
    """Child whose reads raise OSError when they overlap a bad byte range (like the evaluation harness's
    ddrescue-mapfile adapter, and like a disk: the whole read fails, no partial data)."""

    def __init__(self, data: bytes, bad: list[tuple[int, int]]):
        self._fh = io.BytesIO(data)
        self._bad = bad

    def seek(self, offset: int, whence: int = 0) -> int:
        return self._fh.seek(offset, whence)

    def read(self, size: int = -1) -> bytes:
        start = self._fh.tell()
        end = start + max(size, 0)
        for s, e in self._bad:
            if start < e and end > s:
                raise OSError(f"bad sector: read [{start}:{end}) overlaps [{s}:{e})")
        return self._fh.read(size)


def _write_block(sectors: int, offset_sectors: int, seed: int):
    rng = random.Random(seed)
    block = bytes(rng.getrandbits(8) for _ in range(sectors * SECTOR))
    bufs = {i: bytearray(CHILD_SECTORS * SECTOR) for i in range(DCOLS)}
    rmap = raidz.compute_row_map(offset_sectors * SECTOR, len(block), ASHIFT, DCOLS, NPARITY)
    pos, data = 0, []
    for c in rmap.data_columns:
        data.append(block[pos : pos + c.size])
        pos += c.size
    p, q = _ref_pq(data, rmap.parity_columns[0].size)
    payload = {0: p, 1: q}
    for c, d in zip(rmap.data_columns, data):
        payload[c.map_index] = d
    for c in rmap.columns:
        bufs[c.devidx][c.offset : c.offset + c.size] = payload[c.map_index]
    return block, rmap, bufs


def _children(rmap, bufs, bad_rel: dict[int, list[tuple[int, int]]]):
    """bad_rel: devidx -> [(start, end)] relative to that device's column start in ``rmap``."""
    col_of = {c.devidx: c for c in rmap.columns}
    out = {}
    for d in range(DCOLS):
        rel = bad_rel.get(d, [])
        base = col_of[d].offset if d in col_of else 0
        out[d] = _Flaky(bytes(bufs[d]), [(base + s, base + e) for s, e in rel])
    return out


def _oracle_lost(rmap, bad_rel) -> list[tuple[int, int]]:
    """Exact erasure bound at 512-byte resolution, in row-data offsets, merged."""
    def bad(d, a, b):
        return any(s < b and e > a for s, e in bad_rel.get(d, ()))

    lost = []
    pos = 0
    for c in rmap.data_columns:
        for off in range(0, c.size, PIECE):
            n_bad = sum(1 for cc in rmap.columns if off < cc.size and bad(cc.devidx, off, off + PIECE))
            if n_bad > rmap.nparity and bad(c.devidx, off, off + PIECE):
                if lost and lost[-1][1] == pos + off:
                    lost[-1] = (lost[-1][0], pos + off + PIECE)
                else:
                    lost.append((pos + off, pos + off + PIECE))
        pos += c.size
    return lost


def _merged(failures) -> list[tuple[int, int]]:
    out = []
    for off, ln, _ in sorted(failures):
        if out and out[-1][1] == off:
            out[-1] = (out[-1][0], off + ln)
        else:
            out.append((off, off + ln))
    return out


def _assert_sound(block, data, failures):
    """0 wrong bytes outside the gap list."""
    flagged = bytearray(len(block))
    for off, ln, _ in failures:
        flagged[off : off + ln] = b"\x01" * ln
    wrong = [i for i in range(len(block)) if data[i] != block[i] and not flagged[i]]
    assert wrong == [], f"{len(wrong)} wrong bytes outside the gap list, first at {wrong[:4]}"


def test_overlap_control_window_at_half_sector_flags_only_the_window():
    """The overlap-control geometry: a 128 KiB record on 8-wide RAIDZ2 (columns 24576/20480 B),
    a window [10240, 20480) at the same column offset on the columns of members 0..4."""
    block, rmap, bufs = _write_block(32, 5, seed=1)
    bad = {d: [(10240, 20480)] for d in range(5)}
    data, failures, detail = raidz.read_row_tolerant(rmap, _children(rmap, bufs, bad), SECTOR)
    expected = _oracle_lost(rmap, bad)
    assert expected, "the geometry must lose something (5 > nparity columns bad at the window)"
    assert _merged(failures) == expected
    lost_bytes = sum(e - s for s, e in expected)
    n_damaged_data_cols = sum(1 for c in rmap.data_columns if c.devidx in bad)
    assert lost_bytes == n_damaged_data_cols * 10240  # the earlier reader flagged n * 12288 (whole sectors 2..4)
    _assert_sound(block, data, failures)
    # The readable 512-byte pieces are served as read by the sub-sector probe
    # and no piece of this geometry is rebuildable (5 > nparity columns bad over each bad piece), so
    # nothing is rebuilt and read_row_tolerant returns detail None (the write-hole contract). A refined
    # REBUILD and its detail text are tested in test_raidz_merge.py.
    assert detail is None


def test_partial_parity_badness_makes_half_a_sector_solvable():
    """Data columns A, B bad over all of sector 2; parity P bad only over its second half. The first
    half has 2 unreadable columns (solvable by P+Q), the second half 3 (only A, B lost there)."""
    block, rmap, bufs = _write_block(32, 0, seed=2)
    a, b = rmap.data_columns[0].devidx, rmap.data_columns[3].devidx
    p = rmap.columns[0].devidx
    bad = {a: [(2 * SECTOR, 3 * SECTOR)], b: [(2 * SECTOR, 3 * SECTOR)], p: [(2 * SECTOR + 2048, 3 * SECTOR)]}
    data, failures, _ = raidz.read_row_tolerant(rmap, _children(rmap, bufs, bad), SECTOR)
    pos = {c.devidx: sum(cc.size for cc in rmap.data_columns[: i]) for i, c in enumerate(rmap.data_columns)}
    assert _merged(failures) == sorted([(pos[a] + 2 * SECTOR + 2048, pos[a] + 3 * SECTOR),
                                        (pos[b] + 2 * SECTOR + 2048, pos[b] + 3 * SECTOR)])
    _assert_sound(block, data, failures)
    # the first half of sector 2 of A and B is reconstructed, not zero
    assert data[pos[a] + 2 * SECTOR : pos[a] + 2 * SECTOR + 2048] == block[pos[a] + 2 * SECTOR : pos[a] + 2 * SECTOR + 2048]


def test_readable_part_of_a_partly_bad_data_sector_is_returned_literally():
    """Three data columns each bad over a different 512-byte piece of sector 1, plus one piece
    shared by all three: only the shared piece is past nparity; everything else comes back."""
    block, rmap, bufs = _write_block(32, 3, seed=3)
    ds = [c.devidx for c in rmap.data_columns[:3]]
    bad = {ds[0]: [(SECTOR + 0, SECTOR + 512), (SECTOR + 3072, SECTOR + 3584)],
           ds[1]: [(SECTOR + 1024, SECTOR + 1536), (SECTOR + 3072, SECTOR + 3584)],
           ds[2]: [(SECTOR + 2048, SECTOR + 2560), (SECTOR + 3072, SECTOR + 3584)]}
    data, failures, _ = raidz.read_row_tolerant(rmap, _children(rmap, bufs, bad), SECTOR)
    assert _merged(failures) == _oracle_lost(rmap, bad)
    assert sum(ln for _, ln, _ in failures) == 3 * 512
    _assert_sound(block, data, failures)


@pytest.mark.parametrize("seed", range(12))
def test_random_512_byte_damage_matches_exact_erasure_bound(seed):
    rng = random.Random(1000 + seed)
    sectors = rng.choice([6, 8, 13, 32])
    block, rmap, bufs = _write_block(sectors, rng.randrange(0, 16), seed=seed)
    maxlen = max(c.size for c in rmap.columns)
    bad = {}
    for d in rng.sample(range(DCOLS), rng.randint(3, 6)):
        spans = []
        for _ in range(rng.randint(1, 4)):
            s = rng.randrange(0, maxlen // PIECE) * PIECE
            spans.append((s, min(maxlen, s + rng.randint(1, 12) * PIECE)))
        bad[d] = spans
    data, failures, _ = raidz.read_row_tolerant(rmap, _children(rmap, bufs, bad), SECTOR)
    assert _merged(failures) == _oracle_lost(rmap, bad)
    _assert_sound(block, data, failures)


def test_sector_aligned_damage_keeps_the_whole_sector_result_and_reason():
    """Evidence whose bad ranges are whole 4 KiB sectors (what buffered ddrescue produced in the evaluation):
    the pieces gain nothing, so the whole-sector result is kept verbatim (reason text included)."""
    block, rmap, bufs = _write_block(32, 5, seed=4)
    bad = {d: [(2 * SECTOR, 5 * SECTOR)] for d in range(5)}
    data, failures, detail = raidz.read_row_tolerant(rmap, _children(rmap, bufs, bad), SECTOR)
    assert _merged(failures) == _oracle_lost(rmap, bad)
    assert all(reason.startswith("sector 2+ of data column devidx ") for _, _, reason in failures)
    assert detail is None or "pieces" not in detail  # None when nothing is rebuilt (write-hole contract)
    _assert_sound(block, data, failures)


def test_min_sector_equal_to_sector_disables_refinement():
    block, rmap, bufs = _write_block(32, 5, seed=5)
    bad = {d: [(10240, 20480)] for d in range(5)}
    data, failures, _ = raidz.read_row_tolerant(rmap, _children(rmap, bufs, bad), SECTOR, min_sector=SECTOR)
    n_damaged_data_cols = sum(1 for c in rmap.data_columns if c.devidx in bad)
    assert sum(ln for _, ln, _ in failures) == n_damaged_data_cols * 3 * SECTOR  # whole sectors 2..4
    _assert_sound(block, data, failures)


def test_zero_length_column_past_its_end_is_not_counted_unavailable():
    """8-sector record: columns of map index 0..3 are 2 sectors, 4..7 are 1 sector. At sector 1 the
    short columns hold no byte. A bad range on a short column's member that starts inside its only
    sector and runs past its end must not make that column 'unavailable' at sector 1, where two
    long data columns are bad (2 = nparity: solvable). An earlier version probed the short column with a
    zero-length read at its end, which a bad range covering that offset rejects."""
    block, rmap, bufs = _write_block(8, 0, seed=6)
    long_data = [c for c in rmap.data_columns if c.size == 2 * SECTOR]
    short = [c for c in rmap.data_columns if c.size == SECTOR][0]
    assert len(long_data) == 2
    bad = {long_data[0].devidx: [(SECTOR, 2 * SECTOR)], long_data[1].devidx: [(SECTOR, 2 * SECTOR)],
           short.devidx: [(SECTOR // 2, SECTOR + SECTOR // 2)]}
    data, failures, _ = raidz.read_row_tolerant(rmap, _children(rmap, bufs, bad), SECTOR)
    assert _oracle_lost(rmap, bad) == []
    assert failures == []
    assert data == block
