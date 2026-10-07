"""DraidStream.read_partial over children with UNREADABLE SECTORS (not missing children).

A present child whose read raises OSError over a few sectors used to fail its whole data column
(column-granular partial credit), although parity covers it. These pin the sector-granular path:
one bad range inside nparity is rebuilt exactly; bad ranges on more columns than nparity but at
different positions are rebuilt exactly; and where more than nparity columns are unreadable at the
same 512-byte piece, exactly those pieces of the unreadable data columns are reported -- nothing
more, and no wrong byte outside them.
"""

from __future__ import annotations

import pytest

from dissect.zfs.draid_stream import DraidStream

from tests.test_draid_stream import CFG, SECTOR, _assert_honest, synthetic  # noqa: F401  (fixture)


class _Flaky:
    def __init__(self, inner, bad: list[tuple[int, int]]):
        self.inner, self.bad, self.pos = inner, bad, 0

    def seek(self, pos: int, whence: int = 0) -> int:
        self.pos = pos
        return pos

    def read(self, n: int) -> bytes:
        a, b = self.pos, self.pos + n
        for s, e in self.bad:
            if s < b and e > a:
                raise OSError(f"simulated bad sector [{s}:{e})")
        self.inner.seek(a)
        self.pos = b
        return self.inner.read(n)


def _first_row(blocks):
    return DraidStream(CFG, {}, blocks).block_rows(0)[0].rmap


def test_one_bad_sector_on_one_data_column_is_rebuilt(synthetic):  # noqa: F811
    children, blocks, truth = synthetic
    col = _first_row(blocks).data_columns[1]
    kids = dict(children)
    kids[col.devidx] = _Flaky(children[col.devidx], [(col.offset + SECTOR, col.offset + SECTOR + 512)])
    res = DraidStream(CFG, kids, blocks).read_partial(0, len(truth))
    assert res.failures == []
    assert res.data == truth
    assert res.recovered  # the column on the flaky child is named as rebuilt


def test_bad_sectors_on_two_columns_at_different_positions_are_rebuilt(synthetic):  # noqa: F811
    # draid1: two unreadable columns in one row is past nparity by count, but not at any position
    children, blocks, truth = synthetic
    rmap = _first_row(blocks)
    a, b = rmap.data_columns[0], rmap.data_columns[2]
    kids = dict(children)
    kids[a.devidx] = _Flaky(children[a.devidx], [(a.offset, a.offset + SECTOR)])
    kids[b.devidx] = _Flaky(children[b.devidx], [(b.offset + 3 * SECTOR, b.offset + 4 * SECTOR)])
    res = DraidStream(CFG, kids, blocks).read_partial(0, len(truth))
    assert res.failures == []
    assert res.data == truth


def test_two_columns_bad_at_one_piece_lose_exactly_that_piece(synthetic):  # noqa: F811
    children, blocks, truth = synthetic
    rmap = _first_row(blocks)
    a, b = rmap.data_columns[0], rmap.data_columns[1]
    off = 2 * SECTOR + 1024
    kids = dict(children)
    kids[a.devidx] = _Flaky(children[a.devidx], [(a.offset + off, a.offset + off + 512)])
    kids[b.devidx] = _Flaky(children[b.devidx], [(b.offset + off, b.offset + off + 512)])
    res = DraidStream(CFG, kids, blocks).read_partial(0, len(truth))
    _assert_honest(res, truth)
    # block 0 is the first block (file offset 0); column a's data starts at 0, column b's at a.size
    assert sorted((f.offset, f.length) for f in res.failures) == [(off, 512), (a.size + off, 512)]


@pytest.mark.parametrize("gone", range(CFG.children))
def test_missing_child_plus_bad_sector_elsewhere_in_the_row(synthetic, gone):  # noqa: F811
    # one child gone (all of its columns) and one bad sector on another child: past nparity only at
    # that sector position, in rows where the gone child holds a column
    children, blocks, truth = synthetic
    kids = {i: fh for i, fh in children.items() if i != gone}
    rmap = _first_row(blocks)
    victim = next(c for c in rmap.data_columns if c.devidx != gone)
    kids[victim.devidx] = _Flaky(children[victim.devidx], [(victim.offset, victim.offset + 512)])
    res = DraidStream(CFG, kids, blocks).read_partial(0, len(truth))
    _assert_honest(res, truth)
    if gone in {c.devidx for c in rmap.columns}:
        assert 0 < sum(f.length for f in res.failures) <= 2 * 512
    else:
        assert res.failures == []
