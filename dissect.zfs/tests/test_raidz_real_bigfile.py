"""Multi-row, heterogeneous-missing-column validation of RaidzStream against the evaluation corpus's
real c4_zfs_raidz2/clean_bigfile fixture: a genuine ~64MiB file (concatenated real doc/binary
content, not synthetic/tiled -- see testbed/raidcorpusgen/provision/_bigfile_fill.sh.j2 in the
evaluation repository) spanning 512 real, contiguously-written 128KiB records on a real 4-disk RAIDZ2 pool.

This directly supersedes test_raidz_real_corpus.py's MIN_GENUINE_ROWS_WANTED=3 limitation (that
file's own docstring explains it could only ever validate isolated single rows found by scanning
for P/Q-syndrome-consistent bytes, never a real multi-row *sequence*, because the small 'clean'
fixtures there are nowhere near big enough to reliably contain 3+ contiguous real rows). Here,
one single, genuinely large, real file gives us hundreds of real contiguous rows to validate a
multi-row *read* against, using RaidzStream (dissect.zfs.stream) -- the multi-row reader that
was added for this purpose.

A GENUINELY NEW FINDING, not a mere confirmation (found and fixed as part of building this test,
see raidz.compute_row_asize's docstring and stream.py's module header for the full story): the
first attempt at validating this test against the real corpus found that RaidzStream's row-to-row
DVA advance was silently WRONG -- every row after the first was read from an offset drifted by
exactly `nparity` sectors too far out, for every one of 60+ real rows checked by hand before the
fix. This was not a raised error: read_row happily "succeeded" against whatever real bytes
happened to sit at the drifted offset, i.e. RaidzStream would have silently returned wrong data
for any real multi-row file, without ever indicating a problem. Root-caused against real, current
OpenZFS source (vdev_raidz_psize_to_asize()): real ZFS
pads each block's allocated size up to the next multiple of (nparity + 1) *sectors*, which the
naive "sum of one row's own column sizes" this module previously used for the row-to-row advance
does not replicate. Fixed in raidz.compute_row_asize() / RaidzStream._compute_row_asize(); this
file's tests exercise the corrected class, not a workaround around it.

A separate, real GEOMETRY LIMITATION of this specific fixture (documented rather than worked
around): this pool's ashift=12/dcols=4/nparity=2/recordsize=128KiB geometry means s=32 data
sectors divided across (dcols - nparity)=2 data columns with q=16, r=0 -- i.e. every single row
touches ALL 4 disks (RaidzMap.columns always has length 4 here), never a "narrow"/partial row.
A FIXED set of permanently-dead disks therefore produces the SAME missing-column *count* on every
row of this file (only each row's rotation-driven ROLE assignment -- which disk plays P vs Q vs a
data column -- changes row to row), unlike test_stream.py's synthetic dcols=5/q=0 fixture, which
can and does show a fixed dead-set becoming fatal on one row's rotation while remaining tolerable
on another's. To still exercise BOTH an in-tolerance multi-row read AND a genuinely-fatal row
against this real file in one continuous pass, the tests below use RaidzStream's own documented
"a caller can mutate [children] in place to model a disk going away mid-read" mechanism: one
RaidzStream instance and one children dict, read across three consecutive real segments of the
same file, with the live dead-disk set changed between segments (3 disks dead only for the middle
segment) -- exactly the semantics that docstring promises, not a separate/unrelated scenario.
"""

from __future__ import annotations

from pathlib import Path
from typing import BinaryIO

import pytest
from dissect.util.stream import RelativeStream

from dissect.zfs import raidz
from dissect.zfs.exceptions import RAIDZError
from dissect.zfs.stream import RaidzStream
from tests._util.gpt import find_zfs_partition

ASHIFT = 12
SECTOR = 1 << ASHIFT
DCOLS = 4
NPARITY = 2
ROW_SIZE = 128 * 1024  # default ZFS recordsize; -O compression=off, never overridden -- see
# testbed/raidcorpusgen/provision/zfs_raidz2_bigfile.sh.j2 (evaluation repository). Independently confirmed
# below, not just trusted: _locate_row0_start_bytes finds row 0 by its real content, and
# test_row0_literal_bytes_match_groundtruth then confirms a FULL first-row read against the real
# disks equals the ground truth's first ROW_SIZE bytes byte-for-byte.

# c_zfs.VDEV_LABEL_START_SIZE -- see tests/test_raidz_real_corpus.py's identical constant.
VDEV_LABEL_START_SIZE = 4194304

NEEDLE_SIZE = 4096
# Bounded per-disk scan window: the real file's first row was found 805,363,712 bytes
# into the vdev's DVA address space (~768MiB) -- 1.2GiB gives real headroom against the corpus
# being rebuilt slightly differently, without re-scanning the full ~2GiB image on every run.
MAX_SCAN_BYTES = 1_200 * 1024 * 1024
SCAN_CHUNK = 64 * 1024 * 1024


def _scan_for_needle(path: Path, base_offset: int, needle: bytes, max_bytes: int) -> int | None:
    """Find ``needle``'s first occurrence at or after ``base_offset`` in ``path``, scanned in
    ``SCAN_CHUNK``-sized, overlap-carrying reads (never a whole-file slurp -- multi-GiB corpus
    images are never loaded whole).
    Returns a byte offset relative to ``base_offset``, or ``None`` if not found within
    ``max_bytes``.
    """
    overlap = len(needle) - 1
    size = min(max_bytes, path.stat().st_size - base_offset)
    with path.open("rb") as fh:
        pos = 0
        carry = b""
        while pos < size:
            fh.seek(base_offset + pos)
            chunk = fh.read(min(SCAN_CHUNK, size - pos))
            if not chunk:
                break
            buf = carry + chunk
            idx = buf.find(needle)
            if idx != -1:
                return pos - len(carry) + idx
            carry = buf[-overlap:] if len(buf) >= overlap else buf
            pos += len(chunk)
    return None


def _derive_row0_start_bytes(devidx: int, coff: int) -> int:
    """Invert compute_row_map's column-mapping formula to recover a row's own DVA start offset
    (``b << ashift``), given that ``devidx``/``coff`` is where THIS row's first DATA column
    (map_index == nparity, since every row here touches all 4 columns -- see module docstring)
    was found. This is real algebra (see compute_row_map's ``col = f + c``, wrapping), not a
    guess -- re-derived here independently of raidz.py so this test doesn't just trust that
    module's own forward direction without cross-checking it end to end.
    """
    c = NPARITY  # map_index of the first data column
    f = (devidx - c) % DCOLS
    wrapped = (f + c) >= DCOLS
    o = coff - SECTOR if wrapped else coff
    b = (o >> ASHIFT) * DCOLS + f
    return b << ASHIFT


# A REAL SUBTLETY THIS TEST HAD TO WORK THROUGH (kept here, not smoothed over): the real file's
# row 0 does NOT start at a rotation of f=0 (real b0 % dcols == 2 here, not 0) -- but RaidzStream
# always models ITS OWN row 0 as starting at local offset 0, i.e. local f=0, by construction (see
# stream.py's _dva_offset_for_row(0) == 0). Anchoring all 4 children at a single shared byte
# offset (the naive first attempt) is therefore WRONG: it silently feeds RaidzStream's f=0-rotation
# column layout the wrong physical disk for 2 of the 4 columns (the two whose real row-0 map
# wraps to a devidx one sector further in), producing 0-byte/short reads instead of real data.
# The fix (verified by hand across 40 real rows before trusting it in a test): anchor
# children[c] (c = map_index, 0..dcols-1) at REAL row 0's OWN column c -- i.e. at
# (real_devidx, real_byte_offset) = (rmap0.columns[c].devidx, rmap0.columns[c].offset). Because
# the real per-row DVA advance (raidz.compute_row_asize) is a multiple of the sector size and the
# devidx rotation shift this induces is CONSTANT across every row (verified: real f and
# RaidzStream's own local f advance by the identical step every row, just phase-offset by row 0's
# real f), this one anchor is enough for RaidzStream's entire local address space -- not just row
# 0 -- to correctly alias the real vdev's address space from then on.


@pytest.fixture(scope="module")
def groundtruth_bytes(clean_bigfile_groundtruth_path: Path) -> bytes:
    # The whole ground truth is only 64MiB -- reading it whole (unlike the corpus's raw disk
    # images) is fine; it's a plain reference file, not a multi-GiB raw disk image.
    return clean_bigfile_groundtruth_path.read_bytes()


@pytest.fixture(scope="module")
def bigfile_geometry(clean_bigfile_disk_paths: list[Path], groundtruth_bytes: bytes):
    """Locates the real file's row 0 on the real corpus disks and returns everything a test needs
    to build a RaidzStream over it: the child vdev-relative streams (position 0 == this file's
    own DVA offset 0) and open file handles (kept alive for the module's duration; closed process-
    exit is fine for a short-lived test process).
    """
    entries = [find_zfs_partition(p) for p in clean_bigfile_disk_paths]
    needle = groundtruth_bytes[:NEEDLE_SIZE]

    found = None
    for devidx, path in enumerate(clean_bigfile_disk_paths):
        base = entries[devidx].offset + VDEV_LABEL_START_SIZE
        idx = _scan_for_needle(path, base, needle, MAX_SCAN_BYTES)
        if idx is not None:
            found = (devidx, idx)
            break

    if found is None:
        pytest.skip(
            f"Could not locate clean_bigfile's first {NEEDLE_SIZE} bytes on any disk within the "
            f"first {MAX_SCAN_BYTES} bytes of vdev DVA space -- corpus may have been rebuilt "
            "differently; not failing the suite over this, but this validation didn't run "
            "meaningfully this time."
        )

    devidx, coff = found
    row0_start_bytes = _derive_row0_start_bytes(devidx, coff)

    # Strong verification, not just trusting the 4096-byte needle: recompute row 0's FULL column
    # map and confirm both real data columns concatenate to exactly the ground truth's first
    # ROW_SIZE bytes -- a coincidental 4096-byte match on real, high-entropy content is already
    # astronomically unlikely, but this closes the loop completely before anything else here
    # relies on row0_start_bytes.
    fhs = [p.open("rb") for p in clean_bigfile_disk_paths]

    def read_vdev(dev: int, offset: int, size: int) -> bytes:
        fh = fhs[dev]
        fh.seek(entries[dev].offset + VDEV_LABEL_START_SIZE + offset)
        return fh.read(size)

    rmap0 = raidz.compute_row_map(offset=row0_start_bytes, size=ROW_SIZE, ashift=ASHIFT, dcols=DCOLS, nparity=NPARITY)
    d0, d1 = rmap0.data_columns
    real_row0 = read_vdev(d0.devidx, d0.offset, d0.size) + read_vdev(d1.devidx, d1.offset, d1.size)
    assert real_row0 == groundtruth_bytes[:ROW_SIZE], (
        "row 0 location resolved to a byte offset whose full-row content does NOT match the "
        "ground truth -- the needle scan above found a false positive; treat row0_start_bytes as "
        "untrustworthy rather than proceeding"
    )

    # See the module-level comment above _derive_row0_start_bytes: children[c] must be anchored
    # at real row 0's OWN column c (real devidx + real byte offset), NOT all four at a shared
    # row0_start_bytes offset -- that naive version was tried first and produced 0-byte short
    # reads (wrong physical disk for 2 of 4 columns).
    children = {}
    for c, col in enumerate(rmap0.columns):
        entry = entries[col.devidx]
        base = entry.offset + VDEV_LABEL_START_SIZE + col.offset
        remaining = entry.size - VDEV_LABEL_START_SIZE - col.offset
        children[c] = RelativeStream(fhs[col.devidx], base, remaining)

    return {"children": children, "row0_start_bytes": row0_start_bytes, "rmap0": rmap0}


def test_row0_literal_bytes_match_groundtruth(bigfile_geometry, groundtruth_bytes: bytes):
    """Sanity baseline before any multi-row/degraded logic: a plain RaidzStream read of row 0
    alone, nothing missing, matches the ground truth exactly."""
    stream = RaidzStream(DCOLS, NPARITY, ASHIFT, dict(bigfile_geometry["children"]), ROW_SIZE)
    assert stream.read_at(0, ROW_SIZE) == groundtruth_bytes[:ROW_SIZE]


def test_multirow_read_recovers_alternating_p_and_q_paths_across_many_real_rows(bigfile_geometry, groundtruth_bytes):
    """24 consecutive REAL rows (~3MiB), one single RaidzStream.read_at() call, with children[1]
    and children[2] (RaidzStream's OWN local devidx numbering -- see bigfile_geometry's role-based
    anchoring above) permanently dead. RaidzStream's local column rotation alternates between two
    residues every row (row-to-row DVA advance is 66 sectors; 66 % dcols(4) == 2, so its own local
    f cycles 0, 2, 0, 2, ...) -- which, combined with this fixed dead set, makes EVEN rows recover
    their one missing data column via P-XOR (Q itself is also dead on those rows) and ODD rows
    recover via Q alone (P is dead on those rows) -- confirmed analytically below using the exact
    same local addressing RaidzStream itself uses, not just asserted, then confirmed end-to-end by
    the single multi-row read matching the ground truth exactly.
    """
    dead = {1, 2}
    row_asize = raidz.compute_row_asize(ROW_SIZE, ASHIFT, DCOLS, NPARITY)

    # Confirm the claimed alternation is real, for the first 4 rows, before relying on it. Uses
    # RaidzStream's own local addressing frame (offset 0 == its row 0), NOT the real vdev's DVA
    # frame -- see module docstring for why those two frames differ here.
    expectations = []
    for row_index in range(4):
        rmap = raidz.compute_row_map(
            offset=row_index * row_asize, size=ROW_SIZE, ashift=ASHIFT, dcols=DCOLS, nparity=NPARITY
        )
        p_col, q_col = rmap.columns[0], rmap.columns[1]
        p_alive, q_alive = p_col.devidx not in dead, q_col.devidx not in dead
        expectations.append((p_alive, q_alive))
    assert expectations[0] == (True, False)  # row 0: Q dead -> P-XOR path
    assert expectations[1] == (False, True)  # row 1: P dead -> Q-only path
    assert expectations[2] == (True, False)  # row 2: same rotation as row 0
    assert expectations[3] == (False, True)  # row 3: same rotation as row 1

    children = dict(bigfile_geometry["children"])
    for devidx in dead:
        children[devidx] = None

    stream = RaidzStream(DCOLS, NPARITY, ASHIFT, children, ROW_SIZE)
    n_rows = 24
    result = stream.read_at(0, n_rows * ROW_SIZE)
    assert result == groundtruth_bytes[: n_rows * ROW_SIZE]


def test_disk_dying_and_recovering_mid_read_is_row_specific_and_does_not_poison_later_reads(bigfile_geometry, groundtruth_bytes):
    """One RaidzStream + one children dict, read across three consecutive real segments of the
    SAME file, with the live dead-disk set changed between segments -- RaidzStream's own
    documented "mutate children in place to model a disk going away mid-read" mechanism, used
    exactly as intended (see module docstring for why this fixture's full-width-every-row
    geometry needs this rather than a single unbroken call to get real heterogeneity).

    Segment A (rows 0-23, devidx {1, 2} dead): in-tolerance, byte-exact.
    Segment B (rows 24-27, devidx {0, 1, 2} dead -- a third disk "dies"): 3 missing columns on
      EVERY row in this segment (see module docstring: this geometry can't make only some rows
      in a fixed-dead-set range fatal), so this must raise, and the error must name row 24
      specifically -- both for the 4-row range and for row 24 read in isolation.
    Segment C (rows 28-39, devidx {1, 2} dead again -- disk 0 "recovicered"): in-tolerance again,
      byte-exact -- proving the earlier failure didn't corrupt the stream or lose access to the
      rest of the real file.
    """
    children = dict(bigfile_geometry["children"])
    stream = RaidzStream(DCOLS, NPARITY, ASHIFT, children, ROW_SIZE)

    for devidx in (1, 2):
        children[devidx] = None
    segment_a = stream.read_at(0 * ROW_SIZE, 24 * ROW_SIZE)
    assert segment_a == groundtruth_bytes[0 * ROW_SIZE : 24 * ROW_SIZE]

    children[0] = None  # disk 0 dies too, starting now -- 3 dead columns on every subsequent row
    with pytest.raises(RAIDZError, match=r"[Rr]ow 24\b"):
        stream.read_at(24 * ROW_SIZE, 4 * ROW_SIZE)
    with pytest.raises(RAIDZError, match=r"[Rr]ow 24\b"):
        stream.read_at(24 * ROW_SIZE, ROW_SIZE)

    children[0] = bigfile_geometry["children"][0]  # disk 0 comes back
    segment_c = stream.read_at(28 * ROW_SIZE, 12 * ROW_SIZE)
    assert segment_c == groundtruth_bytes[28 * ROW_SIZE : 40 * ROW_SIZE]


class _FlakyChild:
    """Wrap a real child stream (one of ``bigfile_geometry``'s ``RelativeStream`` columns) so
    reads overlapping ``bad_ranges`` raise ``OSError``, without disturbing any other read.

    ``bad_ranges`` are byte offsets in the wrapped stream's OWN local frame -- exactly what
    ``raidz.read_row`` seeks/reads with (``fh.seek(col.offset); fh.read(col.size)``) -- so ranges
    can be computed directly from ``raidz.compute_row_map`` output for this devidx, same as
    ``dissect.volume``'s ``_FlakyFile`` (see its docstring in that sibling package's
    ``tests/raid/test_heterogeneous_damage.py``) works in its own children's local frame.

    Unlike setting ``children[devidx] = None`` (this fixture's existing tests, which removes a
    column for the WHOLE read), this models a column that's present and correctly rotates through
    P/Q/data roles as usual, but is unreadable only for specific real rows -- letting a single
    fixed ``children`` dict exhibit different effective missing-column counts for different rows
    within ONE ``read_partial`` call, on a fixture whose own geometry (every row touches all 4
    disks, see module docstring) can't produce that heterogeneity from ``children`` membership
    alone.
    """

    def __init__(self, fh: BinaryIO, bad_ranges: list[tuple[int, int]]):
        self._fh = fh
        self._bad_ranges = bad_ranges

    def seek(self, offset: int, whence: int = 0) -> int:
        return self._fh.seek(offset, whence)

    def tell(self) -> int:
        return self._fh.tell()

    def read(self, size: int = -1) -> bytes:
        start = self._fh.tell()
        end = start + size if size and size > 0 else start
        for bad_start, bad_end in self._bad_ranges:
            if start < bad_end and end > bad_start:
                raise OSError(f"simulated bad sector: read [{start}:{end}) overlaps [{bad_start}:{bad_end})")
        return self._fh.read(size)


def test_read_partial_healthy_read_is_verdict_normal(bigfile_geometry, groundtruth_bytes):
    """A `read_partial()` call over rows with every column present reports `verdict == "normal"`
    and an empty `.recovered` -- the plain literal-read path never populates `.recovered`.
    """
    children = dict(bigfile_geometry["children"])
    stream = RaidzStream(DCOLS, NPARITY, ASHIFT, children, ROW_SIZE)
    n_rows = 4
    result = stream.read_partial(0, n_rows * ROW_SIZE)

    assert not result.failures
    assert not result.recovered
    assert result.verdict == "normal"
    assert result.data == groundtruth_bytes[: n_rows * ROW_SIZE]


def test_read_partial_missing_column_read_is_verdict_recovered(bigfile_geometry, groundtruth_bytes):
    """A `read_partial()` call with devidx {1, 2} permanently dead, over rows where every row
    touches all 4 disks (this fixture's own geometry -- see module docstring), each has exactly
    one missing DATA column and is within RAIDZ2's tolerance: `verdict == "recovered"`, every row
    localized in `.recovered`, `.failures` empty.
    """
    dead = {1, 2}
    children = dict(bigfile_geometry["children"])
    for devidx in dead:
        children[devidx] = None

    stream = RaidzStream(DCOLS, NPARITY, ASHIFT, children, ROW_SIZE)
    n_rows = 4
    result = stream.read_partial(0, n_rows * ROW_SIZE)

    assert not result.failures
    assert result.recovered
    assert result.verdict == "recovered"
    assert sum(r.length for r in result.recovered) == n_rows * ROW_SIZE
    assert result.data == groundtruth_bytes[: n_rows * ROW_SIZE]


def test_read_partial_recovers_good_segments_and_flags_beyond_tolerance_segment_in_one_call(
    bigfile_geometry, groundtruth_bytes
):
    """One single ``read_partial`` call spanning good (rows 0-23) -> beyond-tolerance (rows 24-27)
    -> good again (rows 28-39), on a FIXED ``children`` dict (no mid-read mutation, unlike the
    previous test) -- the literal "single-call heterogeneous partial recovery" case this fixture's
    own geometry can't produce from ``children`` membership alone (see module docstring), resolved
    here via ``_FlakyChild`` instead: devidx {1, 2} are permanently dead throughout (as in the
    other tests above), and devidx 0 is ADDITIONALLY flaky, but only for the exact byte range its
    own column occupies on rows 24-27 -- 3 simultaneous missing columns on RAIDZ2 (nparity=2) only
    for those 4 rows, 2 (in-tolerance) everywhere else in this same call.
    """
    dead = {1, 2}
    flaky_devidx = 0
    bad_rows = range(24, 28)

    row_asize = raidz.compute_row_asize(ROW_SIZE, ASHIFT, DCOLS, NPARITY)
    row_maps = {
        r: raidz.compute_row_map(offset=r * row_asize, size=ROW_SIZE, ashift=ASHIFT, dcols=DCOLS, nparity=NPARITY)
        for r in bad_rows
    }
    flaky_cols = [next(c for c in row_maps[r].columns if c.devidx == flaky_devidx) for r in bad_rows]
    # Not assumed contiguous: devidx 0 rotates between the P/Q/data roles row to row (see module
    # docstring), so its own column's row-to-row physical advance isn't necessarily a fixed
    # per-row size -- each row's real column range is listed explicitly instead of collapsing them
    # into one min/max span.
    bad_ranges = [(c.offset, c.offset + c.size) for c in flaky_cols]

    children = dict(bigfile_geometry["children"])
    for devidx in dead:
        children[devidx] = None
    children[flaky_devidx] = _FlakyChild(children[flaky_devidx], bad_ranges)

    stream = RaidzStream(DCOLS, NPARITY, ASHIFT, children, ROW_SIZE)
    n_rows = 40
    result = stream.read_partial(0, n_rows * ROW_SIZE)
    assert len(result.data) == n_rows * ROW_SIZE

    good1 = (0, 24 * ROW_SIZE)
    beyond = (24 * ROW_SIZE, 28 * ROW_SIZE)
    good2 = (28 * ROW_SIZE, 40 * ROW_SIZE)

    for start, end in (good1, good2):
        assert result.data[start:end] == groundtruth_bytes[start:end], (
            f"region [{start}:{end}) did not decode byte-exact"
        )

    # Column-granular partial credit: within the
    # beyond-tolerance window, devidx 3 (the sole survivor: 0/1/2 are all missing on these 4
    # rows) is NOT uniformly a parity column -- its role rotates row to row exactly like every
    # other devidx (see module docstring). On rows where it happens to hold one of this row's two
    # DATA columns (map_index >= NPARITY), that column's bytes are directly, trivially present
    # with no reconstruction needed at all, and RaidzStream.read_partial now returns them instead
    # of discarding the whole row -- this is precisely the real bug that was fixed (see
    # raidz.read_row_partial / RaidzStream.read_partial's own docstrings). Only rows where devidx
    # 3 holds a PARITY role that row are still fully, genuinely unrecoverable (no data column
    # survives at all). Independently recomputed here (not merely trusted) via the same
    # raidz.compute_row_map calls the fixture above already used to build bad_ranges.
    row_size_half = ROW_SIZE // 2  # this fixture's 2 data columns are always equal-sized (q=16, r=0)
    survivor_devidx = next(d for d in range(DCOLS) if d not in dead and d != flaky_devidx)
    survivor_cols = [next(c for c in row_maps[r].columns if c.devidx == survivor_devidx) for r in bad_rows]
    expected_failure_spans = []
    expected_recovered_spans = []
    for i, r in enumerate(bad_rows):
        row_start = beyond[0] + i * ROW_SIZE
        survivor_col = survivor_cols[i]  # the one devidx NOT in {dead, flaky_devidx} -- present every row
        if survivor_col.map_index < NPARITY:
            # devidx 3 held a parity role -- both data columns are among {0, 1, 2}, all missing.
            # read_row_partial reports one UnrecoverableRange per still-missing DATA COLUMN, not
            # one merged whole-row range -- so this contributes two separate half-row spans, even
            # though they're byte-contiguous (this method never coalesces adjacent failures).
            expected_failure_spans.append((row_start, row_size_half))
            expected_failure_spans.append((row_start + row_size_half, row_size_half))
        else:
            # devidx 3 held a data role -- its own half is recoverable; the OTHER data column
            # (necessarily devidx in {0, 1, 2}) is still genuinely missing. data_columns are
            # ordered by map_index (see RaidzMap.data_columns / read_row_literal's concatenation
            # order), so the lower-map_index data column occupies the row's first half.
            other_data_map_index = 2 if survivor_col.map_index == 3 else 3
            if other_data_map_index < survivor_col.map_index:
                expected_failure_spans.append((row_start, row_size_half))
                expected_recovered_spans.append((row_start + row_size_half, row_size_half))
            else:
                expected_recovered_spans.append((row_start, row_size_half))
                expected_failure_spans.append((row_start + row_size_half, row_size_half))

    assert result.failures, "expected at least one localized failure for the beyond-tolerance rows"
    for f in result.failures:
        assert beyond[0] <= f.offset <= beyond[1] - f.length, (
            f"failure {f} leaked outside the intended beyond-tolerance window {beyond}"
        )
    actual_failure_spans = sorted((f.offset, f.length) for f in result.failures)
    assert actual_failure_spans == sorted(expected_failure_spans), (
        f"expected column-granular failures {sorted(expected_failure_spans)}, got {actual_failure_spans}"
    )
    assert sum(f.length for f in result.failures) == sum(length for _, length in expected_failure_spans)
    assert result.verdict == "partial"

    # Every directly-recovered data-column span within the beyond-tolerance window must be
    # real, byte-exact content -- not just "not flagged as a failure".
    for start, length in expected_recovered_spans:
        assert result.data[start : start + length] == groundtruth_bytes[start : start + length], (
            f"directly-present data column at [{start}:{start + length}) did not decode byte-exact"
        )

    # devidx {1, 2} are dead for every row in this call, including the good regions -- so every
    # row in good1/good2 has exactly one missing data column (same alternating P-XOR/Q-only
    # pattern as test_multirow_read_recovers_alternating_p_and_q_paths_across_many_real_rows) and
    # must be fully covered by `.recovered`.
    for start, end in (good1, good2):
        region_recovered = [r for r in result.recovered if start <= r.offset < end]
        assert sum(r.length for r in region_recovered) == end - start, (
            f"region [{start}:{end}) has devidx 1/2 dead on every row -- expected fully reconstructed"
        )


def test_read_partial_1_of_4_disks_recovers_survivors_own_data_columns_not_below_chance(
    bigfile_geometry, groundtruth_bytes
):
    """Regression test for the specific real-corpus finding that motivated this fix: a
    1-of-4-disk read on the evaluation corpus's real
    c4_zfs_raidz2/clean_bigfile fixture (3 of 4 disks permanently missing, exceeding RAIDZ2's
    nparity=2 budget on EVERY row) previously scored `byte_fraction=0.0029` in
    the evaluation repository's dissect_disk_count_sweep.csv -- *below* the ~0.125 a purely
    random guess over 1 of ~8 possible byte values would score by chance, and far below the ~0.25
    a naive "this disk holds 1 of 4 columns" estimate would predict -- because RaidzStream's old
    row-level all-or-nothing granularity discarded every data column of every row, INCLUDING the
    one sole-surviving disk's own data columns, whenever nparity was exceeded row-wide.

    Only one disk (devidx 3) survives here, permanently, across many real rows. Its role rotates
    through P/Q/data-column-0/data-column-1 every 4 rows (dcols=4, see module docstring), so on
    roughly half the rows it holds one of the row's 2 data columns and should now come back as
    real, byte-exact content -- not a below-chance trickle, and never wrong bytes.
    """
    survivor_devidx = 3
    dead = {0, 1, 2}
    children = dict(bigfile_geometry["children"])
    for devidx in dead:
        children[devidx] = None

    stream = RaidzStream(DCOLS, NPARITY, ASHIFT, children, ROW_SIZE)
    n_rows = 40
    result = stream.read_partial(0, n_rows * ROW_SIZE)

    assert result.verdict == "partial"  # every row here exceeds nparity=2 (3 disks down) -- some loss is real

    row_asize = raidz.compute_row_asize(ROW_SIZE, ASHIFT, DCOLS, NPARITY)
    row_size_half = ROW_SIZE // 2
    total_recovered_bytes = 0
    for row_index in range(n_rows):
        rmap = raidz.compute_row_map(
            offset=row_index * row_asize, size=ROW_SIZE, ashift=ASHIFT, dcols=DCOLS, nparity=NPARITY
        )
        survivor_col = next(c for c in rmap.columns if c.devidx == survivor_devidx)
        row_start = row_index * ROW_SIZE
        if survivor_col.map_index < NPARITY:
            continue  # survivor held a parity role this row -- genuinely nothing to recover
        local_offset = 0 if survivor_col.map_index == NPARITY else row_size_half
        start, end = row_start + local_offset, row_start + local_offset + row_size_half
        assert result.data[start:end] == groundtruth_bytes[start:end], (
            f"row {row_index}: survivor disk's own data column did not decode byte-exact"
        )
        total_recovered_bytes += row_size_half

    # This is the core regression check: the OLD bug returned 0 real bytes here (the whole read
    # was one giant below-chance failure); the fix must recover a real, substantial fraction --
    # roughly half of every other row (survivor holds a data role on 2 of every 4 rows, each
    # contributing half a row) -- not merely "more than zero".
    total_bytes = n_rows * ROW_SIZE
    byte_fraction = total_recovered_bytes / total_bytes
    assert byte_fraction > 0.2, (
        f"byte_fraction {byte_fraction:.4f} is not a real fix -- expected roughly 0.25 "
        "(survivor holds a data role ~half the time, contributing half a row each time), "
        "not the old below-chance 0.0029"
    )
