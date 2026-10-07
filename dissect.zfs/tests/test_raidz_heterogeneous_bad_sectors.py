"""Bad sectors on MORE children than RAIDZ2 tolerates, in different places.

Against the real c4_zfs_raidz2 clean_bigfile fixture (via test_raidz_real_bigfile's fixtures;
skipped where absent). Three of four children carry bad sectors in every row, never at the same
sector position: by child count and at column granularity that is past nparity=2, but RAIDZ parity
is position-wise across a row's columns, so every sector is recoverable. Also: a single PRESENT
child whose reads raise OSError (one bad column, well within tolerance) must be reconstructed
around, not reported as lost (the attribution gap RaidzStream.read_partial documented).
"""

from __future__ import annotations

from dissect.zfs import raidz
from dissect.zfs.stream import RaidzStream
from tests.test_raidz_real_bigfile import (  # noqa: F401 -- fixtures
    ASHIFT,
    DCOLS,
    NPARITY,
    ROW_SIZE,
    SECTOR,
    _FlakyChild,
    bigfile_geometry,
    groundtruth_bytes,
)


def _columns(n_rows):
    asize = raidz.compute_row_asize(ROW_SIZE, ASHIFT, DCOLS, NPARITY)
    return {r: raidz.compute_row_map(r * asize, ROW_SIZE, ASHIFT, DCOLS, NPARITY) for r in range(n_rows)}


def _flaky(bigfile_geometry, bad):  # noqa: F811
    """bad: devidx -> [(row, sector_in_column, n_sectors)] -> children dict with FlakyChild."""
    rmaps = _columns(max(r for spans in bad.values() for r, _, _ in spans) + 1)
    children = dict(bigfile_geometry["children"])
    for devidx, spans in bad.items():
        ranges = []
        for r, sec, n in spans:
            col = next(c for c in rmaps[r].columns if c.devidx == devidx)
            ranges.append((col.offset + sec * SECTOR, col.offset + (sec + n) * SECTOR))
        children[devidx] = _FlakyChild(children[devidx], ranges)
    return children, rmaps


def test_one_present_child_raising_oserror_is_reconstructed_around(bigfile_geometry, groundtruth_bytes):  # noqa: F811
    n_rows = 6
    children, _ = _flaky(bigfile_geometry, {1: [(r, 0, 16) for r in range(n_rows)]})
    res = RaidzStream(DCOLS, NPARITY, ASHIFT, children, ROW_SIZE).read_partial(0, n_rows * ROW_SIZE)
    assert res.failures == []
    assert res.data == groundtruth_bytes[: n_rows * ROW_SIZE]


def test_three_children_bad_every_row_at_disjoint_sectors_recovers_everything(bigfile_geometry, groundtruth_bytes):  # noqa: F811
    n_rows = 8
    children, _ = _flaky(bigfile_geometry, {
        0: [(r, 0, 2) for r in range(n_rows)],
        1: [(r, 5, 1) for r in range(n_rows)],
        2: [(r, 10, 4) for r in range(n_rows)],
    })
    res = RaidzStream(DCOLS, NPARITY, ASHIFT, children, ROW_SIZE).read_partial(0, n_rows * ROW_SIZE)
    assert res.failures == []
    assert res.data == groundtruth_bytes[: n_rows * ROW_SIZE]


def test_three_children_same_sector_flags_exactly_that_sector_of_their_data_columns(
    bigfile_geometry, groundtruth_bytes  # noqa: F811
):
    n_rows = 4
    children, rmaps = _flaky(bigfile_geometry, {d: [(2, 3, 1)] for d in (0, 1, 2)})
    res = RaidzStream(DCOLS, NPARITY, ASHIFT, children, ROW_SIZE).read_partial(0, n_rows * ROW_SIZE)
    expected = []
    pos = 0
    for col in rmaps[2].data_columns:
        if col.devidx in (0, 1, 2):
            expected.append((2 * ROW_SIZE + pos + 3 * SECTOR, SECTOR))
        pos += col.size
    assert expected
    assert sorted((f.offset, f.length) for f in res.failures) == sorted(expected)
    patched = bytearray(res.data)
    for off, ln in expected:
        patched[off : off + ln] = groundtruth_bytes[off : off + ln]
    assert bytes(patched) == groundtruth_bytes[: n_rows * ROW_SIZE]


def test_read_row_tolerant_reports_none_detail_on_a_healthy_row(bigfile_geometry, groundtruth_bytes):  # noqa: F811
    rmap = _columns(1)[0]
    data, failures, detail = raidz.read_row_tolerant(rmap, dict(bigfile_geometry["children"]), SECTOR)
    assert failures == []
    assert detail is None
    assert data == groundtruth_bytes[:ROW_SIZE]


def test_row_with_failures_still_labels_its_served_rebuilds(bigfile_geometry, groundtruth_bytes):  # noqa: F811
    """Write-hole check: a row with an unsolvable sector used to lose the RecoveredRange of every other
    rebuilt-and-served sector in it (appended only when the row had no failures). Now .recovered
    covers the row minus its failures, so the served rebuild is labelled."""
    n_rows = 4
    rmaps = _columns(n_rows)
    d = rmaps[2].data_columns[0].devidx
    bad = {x: [(2, 3, 1)] for x in (0, 1, 2)}
    bad.setdefault(d, []).append((2, 7, 1))
    children, rmaps = _flaky(bigfile_geometry, bad)
    res = RaidzStream(DCOLS, NPARITY, ASHIFT, children, ROW_SIZE).read_partial(0, n_rows * ROW_SIZE)
    assert res.failures
    rebuilt_at = (2 * ROW_SIZE + 7 * SECTOR, SECTOR)  # data column 0 of row 2 starts at row offset 0
    assert any(r.offset <= rebuilt_at[0] and rebuilt_at[0] + SECTOR <= r.offset + r.length for r in res.recovered)
    row2 = [r for r in res.recovered if 2 * ROW_SIZE <= r.offset < 3 * ROW_SIZE]
    lost_row2 = sum(f.length for f in res.failures if 2 * ROW_SIZE <= f.offset < 3 * ROW_SIZE)
    assert sum(r.length for r in row2) == ROW_SIZE - lost_row2
    lost = set()
    for f in res.failures:
        lost.update(range(f.offset, f.offset + f.length))
    for r in res.recovered:
        assert not lost & set(range(r.offset, r.offset + r.length))
    assert res.data[rebuilt_at[0] : rebuilt_at[0] + SECTOR] == groundtruth_bytes[rebuilt_at[0] : rebuilt_at[0] + SECTOR]
