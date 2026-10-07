"""RaidzStream (dissect.zfs.stream) tests -- the multi-row, flat-address-space RAIDZ reader.

These are synthetic, hand-built vectors (not the real corpus), in the same spirit as
tests/test_raidz.py. The interesting part being tested here is NOT compute_row_map's own
column-mapping correctness (already covered by test_raidz.py) -- it's RaidzStream's row-chaining
bookkeeping (the DVA-offset advance between consecutive same-size rows, see stream.py's module
header for why that advance must be each row's *total physical footprint*, not its data size),
its handling of byte ranges that don't start/end on a row boundary, and that a single
unrecoverable row's RAIDZError is specific to that row and doesn't get confused with, or
swallow, a different (fine) row in the same multi-row read.
"""

from __future__ import annotations

import io

import pytest

from dissect.zfs import raidz
from dissect.zfs.exceptions import RAIDZError
from dissect.zfs.stream import RaidzStream
from tests.test_raidz import _reference_p, _reference_q

ASHIFT = 12
SECTOR = 1 << ASHIFT


def _build_children(
    ndisks: int,
    nparity: int,
    row_size: int,
    rows_data: list[list[bytes]],
) -> dict[int, io.BytesIO]:
    """Build synthetic per-child-vdev buffers for a sequence of same-size rows, written back to
    back starting at DVA offset 0 -- i.e. exactly the layout RaidzStream itself assumes (see
    stream.py's module header). Deliberately reimplements the DVA-advance-by-allocator-padded-
    asize arithmetic here (via ``raidz.compute_row_asize``, rather than calling into
    ``dissect.zfs.stream``) so this is an independent check of RaidzStream's own bookkeeping, not
    a tautology. Advancing by anything less (e.g. the row's own naive column-size sum) would not
    match what RaidzStream itself now does, since that was exactly the real gap found and fixed
    against the real "clean_bigfile" corpus -- see raidz.compute_row_asize's docstring.

    Args:
        rows_data: one entry per row, each a list of data-column byte strings in
            ``compute_row_map(...).data_columns`` order for that row.
    """
    buffers: dict[int, bytearray] = {i: bytearray() for i in range(ndisks)}
    dva_offset = 0
    for data_chunks in rows_data:
        rmap = raidz.compute_row_map(offset=dva_offset, size=row_size, ashift=ASHIFT, dcols=ndisks, nparity=nparity)
        data_cols = rmap.data_columns
        assert len(data_chunks) == len(data_cols), "rows_data entry doesn't match this row's real data-column count"

        col_size = data_cols[0].size
        assert all(c.size == col_size for c in data_cols), "helper assumes uniform column sizes within a row"

        p_bytes = _reference_p(data_chunks, col_size)
        q_bytes = _reference_q(data_chunks, col_size) if nparity >= 2 else None

        content_by_devidx = {col.devidx: chunk for col, chunk in zip(data_cols, data_chunks, strict=True)}
        for col in rmap.parity_columns:
            content_by_devidx[col.devidx] = p_bytes if col.map_index == 0 else q_bytes

        for col in rmap.columns:
            buf = buffers[col.devidx]
            end = col.offset + col.size
            if len(buf) < end:
                buf.extend(bytes(end - len(buf)))
            buf[col.offset : end] = content_by_devidx[col.devidx]

        dva_offset += raidz.compute_row_asize(row_size, ASHIFT, ndisks, nparity)

    return {i: io.BytesIO(bytes(b)) for i, b in buffers.items()}


def _pattern(seed: int, size: int) -> bytes:
    """Non-degenerate, non-tiled fill (see this project's own house rule about tiled/uniform
    test content masking real bugs -- a periodic pattern can make byte-order bugs invisible)."""
    return bytes((seed * 31 + i * 17 + (i * i) % 251) % 256 for i in range(size))


# --- Multi-row, nothing missing --------------------------------------------------------------


def test_multi_row_read_matches_concatenated_logical_bytes():
    """dcols=4, nparity=2, row_size = one full stripe (2 data sectors) -- 3 rows, all present.
    A full, aligned multi-row read must equal the plain concatenation of each row's data.
    """
    ndisks, nparity = 4, 2
    row_size = 2 * SECTOR
    rows_data = [[_pattern(10 * r + 1, SECTOR), _pattern(10 * r + 2, SECTOR)] for r in range(3)]
    children = _build_children(ndisks, nparity, row_size, rows_data)

    stream = RaidzStream(ndisks, nparity, ASHIFT, children, row_size, size=3 * row_size)
    expected = b"".join(a + b for a, b in rows_data)

    assert stream.read_at(0, len(expected)) == expected


def test_multi_row_read_handles_unaligned_start_and_end():
    """Same fixture as above, but the requested range starts and ends mid-row -- exercises the
    first/last row trimming logic, not just whole-row concatenation.
    """
    ndisks, nparity = 4, 2
    row_size = 2 * SECTOR
    rows_data = [[_pattern(10 * r + 1, SECTOR), _pattern(10 * r + 2, SECTOR)] for r in range(3)]
    children = _build_children(ndisks, nparity, row_size, rows_data)
    expected = b"".join(a + b for a, b in rows_data)

    stream = RaidzStream(ndisks, nparity, ASHIFT, children, row_size, size=3 * row_size)

    offset = SECTOR + 100  # mid row 0
    length = 3 * SECTOR  # ends mid row 2
    assert stream.read_at(offset, length) == expected[offset : offset + length]

    # A read entirely inside a single row, far from either edge.
    assert stream.read_at(row_size + 7, 5) == expected[row_size + 7 : row_size + 12]


# --- Multi-row, one row within tolerance (recoverable) ----------------------------------------


def test_multi_row_read_recovers_single_missing_data_column_via_p_across_all_rows():
    """Same dcols=4/nparity=2 geometry as above (constant column rotation across rows, since 4
    divides this row_size's physical footprint evenly -- see stream.py header), but one data
    column's physical disk (devidx 2) is permanently missing. Every row in the read must
    independently recover via P-XOR, and the multi-row read must still reassemble the correct
    original bytes.
    """
    ndisks, nparity = 4, 2
    row_size = 2 * SECTOR
    rows_data = [[_pattern(10 * r + 1, SECTOR), _pattern(10 * r + 2, SECTOR)] for r in range(3)]
    children = _build_children(ndisks, nparity, row_size, rows_data)
    children[2] = None  # a data column's backing disk is gone, in every row

    stream = RaidzStream(ndisks, nparity, ASHIFT, children, row_size, size=3 * row_size)
    expected = b"".join(a + b for a, b in rows_data)

    assert stream.read_at(0, len(expected)) == expected


def test_multi_row_read_recovers_two_missing_data_columns_via_pq_across_all_rows():
    """As above, but BOTH data columns' disks (devidx 2 and 3) are missing in every row --
    within nparity=2's tolerance only because P *and* Q both survive, exercising the
    Reed-Solomon path across a multi-row read rather than just P-XOR.
    """
    ndisks, nparity = 4, 2
    row_size = 2 * SECTOR
    rows_data = [[_pattern(10 * r + 1, SECTOR), _pattern(10 * r + 2, SECTOR)] for r in range(3)]
    children = _build_children(ndisks, nparity, row_size, rows_data)
    children[2] = None
    children[3] = None

    stream = RaidzStream(ndisks, nparity, ASHIFT, children, row_size, size=3 * row_size)
    expected = b"".join(a + b for a, b in rows_data)

    assert stream.read_at(0, len(expected)) == expected


# --- Multi-row, one row exceeds nparity: row-specific failure ---------------------------------
#
# dcols=5, nparity=2, row_size = 1 sector (less than a full data round: touches only 1 of the 3
# potential data columns per row, the "dynamic stripe width" case -- see raidz.py). Because 5
# does not evenly divide this row's 3-sector physical footprint, the column rotation *does*
# change row to row (unlike the dcols=4 fixtures above), so a single fixed set of 3 permanently
# missing physical disks ends up fatal for one specific row and merely tolerable for another --
# entirely from the rotation, with no per-row special-casing in the fixture itself. This is
# deliberately exercising the exact "dynamic-stripe-width" subtlety stream.py's module header
# describes, from the read side.


def test_multi_row_read_raises_with_row_specific_context_and_other_rows_still_work():
    ndisks, nparity = 5, 2
    row_size = SECTOR
    # Two rows' worth of single-data-column content.
    rows_data = [[_pattern(1, SECTOR)], [_pattern(2, SECTOR)]]
    children = _build_children(ndisks, nparity, row_size, rows_data)

    # Permanently lose 3 physical disks. Row 0's map happens to land exactly on devidx {0,1,2}
    # (verified by construction below) -- 3-simultaneous-missing on a 2-parity vdev, unrecoverable.
    # Row 1's map lands on a *different* devidx triple that only overlaps this missing set in one
    # column -- tolerable, recoverable via P-XOR.
    row0_map = raidz.compute_row_map(offset=0, size=row_size, ashift=ASHIFT, dcols=ndisks, nparity=nparity)
    row0_devidx = {c.devidx for c in row0_map.columns}
    assert row0_devidx == {0, 1, 2}, "fixture assumption about row 0's column rotation no longer holds"

    row1_dva_offset = sum(c.size for c in row0_map.columns)
    row1_map = raidz.compute_row_map(
        offset=row1_dva_offset, size=row_size, ashift=ASHIFT, dcols=ndisks, nparity=nparity
    )
    row1_devidx = {c.devidx for c in row1_map.columns}
    assert len(row1_devidx & {0, 1, 2}) == 1, "fixture assumption about row 1's column rotation no longer holds"

    for devidx in (0, 1, 2):
        children[devidx] = None

    stream = RaidzStream(ndisks, nparity, ASHIFT, children, row_size, size=2 * row_size)

    # Row 1 in isolation is fine.
    assert stream.read_at(row_size, row_size) == rows_data[1][0]

    # Row 0 in isolation raises, and the error names row 0 specifically.
    with pytest.raises(RAIDZError, match=r"[Rr]ow 0"):
        stream.read_at(0, row_size)

    # A single read spanning BOTH rows still raises (row 0 alone is enough to doom it) -- and the
    # message must still point at row 0, not misattribute the failure to row 1.
    with pytest.raises(RAIDZError) as excinfo:
        stream.read_at(0, 2 * row_size)
    assert "Row 0" in str(excinfo.value) or "row 0" in str(excinfo.value).lower()
    assert "Row 1" not in str(excinfo.value)


def test_read_partial_recovers_good_row_and_flags_bad_row_in_one_call():
    """Same fixture as test_multi_row_read_raises_with_row_specific_context_and_other_rows_still_work
    (row 0 fatal -- 3 disks permanently missing land exactly on its column rotation; row 1 fine --
    only 1 of those 3 overlaps its own rotation), but exercised via read_partial instead of
    read_at/_read: a single call spanning both rows should recover row 1's bytes byte-exact, leave
    row 0's region zero-filled, and report exactly one failure naming row 0.
    """
    ndisks, nparity = 5, 2
    row_size = SECTOR
    rows_data = [[_pattern(1, SECTOR)], [_pattern(2, SECTOR)]]
    children = _build_children(ndisks, nparity, row_size, rows_data)

    row0_map = raidz.compute_row_map(offset=0, size=row_size, ashift=ASHIFT, dcols=ndisks, nparity=nparity)
    row0_devidx = {c.devidx for c in row0_map.columns}
    assert row0_devidx == {0, 1, 2}, "fixture assumption about row 0's column rotation no longer holds"

    row1_dva_offset = sum(c.size for c in row0_map.columns)
    row1_map = raidz.compute_row_map(
        offset=row1_dva_offset, size=row_size, ashift=ASHIFT, dcols=ndisks, nparity=nparity
    )
    row1_devidx = {c.devidx for c in row1_map.columns}
    assert len(row1_devidx & {0, 1, 2}) == 1, "fixture assumption about row 1's column rotation no longer holds"

    for devidx in (0, 1, 2):
        children[devidx] = None

    stream = RaidzStream(ndisks, nparity, ASHIFT, children, row_size, size=2 * row_size)

    result = stream.read_partial(0, 2 * row_size)

    assert result.data[row_size : 2 * row_size] == rows_data[1][0]
    assert result.data[:row_size] == bytes(row_size)

    assert len(result.failures) == 1
    failure = result.failures[0]
    assert failure.offset == 0
    assert failure.length == row_size
    assert "Row 0" in failure.reason or "row 0" in failure.reason.lower()


def test_row_asize_validation_rejects_bad_geometry_eagerly():
    """Constructing a RaidzStream with an invalid nparity/row_size/dcols combination should fail
    immediately (mirrors compute_row_map's own validation), not on first read.
    """
    with pytest.raises(RAIDZError):
        RaidzStream(ndisks=4, nparity=2, ashift=ASHIFT, children={}, row_size=SECTOR + 1)  # unaligned row_size

    with pytest.raises(RAIDZError):
        RaidzStream(ndisks=2, nparity=2, ashift=ASHIFT, children={}, row_size=SECTOR)  # dcols <= nparity


def test_row_asize_applies_real_openzfs_nparity_plus_one_rounding_not_naive_column_sum():
    """Regression pin for the real gap found and fixed (see raidz.compute_row_asize's
    docstring for the full story: real OpenZFS's vdev_raidz_psize_to_asize() rounds a block's
    allocated sector count up to the next multiple of (nparity + 1), which this module's row-to-
    row advance previously did NOT replicate -- it just summed one row's own column sizes).

    dcols=4, nparity=2, row_size=2*SECTOR is a real, minimal case where the two differ: the naive
    column-size sum is 4 sectors, but real ZFS pads that to 6 sectors (the next multiple of
    nparity+1=3) before the next block can start. Before the fix, RaidzStream's own
    ``_compute_row_asize`` returned the WRONG (4-sector) value here; this pins the CORRECT one and
    would have failed against the pre-fix implementation.
    """
    ndisks, nparity, row_size = 4, 2, 2 * SECTOR
    naive_sum = sum(c.size for c in raidz.compute_row_map(0, row_size, ASHIFT, ndisks, nparity).columns)
    assert naive_sum == 4 * SECTOR

    real_asize = raidz.compute_row_asize(row_size, ASHIFT, ndisks, nparity)
    assert real_asize == 6 * SECTOR
    assert real_asize != naive_sum

    stream = RaidzStream(ndisks, nparity, ASHIFT, children={}, row_size=row_size)
    assert stream._row_asize == real_asize
