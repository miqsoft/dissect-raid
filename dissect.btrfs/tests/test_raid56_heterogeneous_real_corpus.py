"""Real-corpus test for heterogeneous per-row damage within a *single* ``ChunkStream._read()`` call.

``tests/test_raid56_recovery.py`` already exercises per-row parity ROTATION correctly (the same
physical device lands on a data column in some rows and on P/Q in others), but every one of its
synthetic chunks holds a single, fixed SET of missing physical devices for the whole chunk -- so
the missing-device COUNT is identical for every row of a given test. That's a faithful model of a
"whole disk is gone" fault, but not of a more heterogeneous real-world case: e.g. one disk fails
outright while, independently, a *different* portion of the array's row-space is additionally
unreadable (for however long that overlap lasts), giving some rows 1 missing device (RAID5's
tolerated count) and others 2 (beyond it) -- in the very same contiguous byte range.

This module builds that scenario against the real ``c4_btrfs_raid5``/``clean_bigfile`` corpus
fixture (see testbed/raidcorpusgen/build_clean_bigfile.py in the evaluation repository): a real,
non-tiled ~64MiB file on a real 3-disk mkfs.btrfs RAID5 array, with a byte-exact ground-truth
reference captured before any degradation. Real chunk-tree geometry (also cross-checked against
that fixture's own ``btrfs_chunk_dump.txt``): ``stripe_length=65536``, ``num_stripes=3``
(``data_stripes=2`` + 1 parity), for a RAID5 profile that tolerates exactly 1 missing physical
device per row.

Technique: ``dissect.btrfs.stream._read_stripe`` computes each physical device's real byte offset
as ``stripe.offset + stripe_offset + stripe_num * stripe_length``, where ``stripe_num`` is the row
index *relative to that chunk's own ``.offset``*. That means several independent ``Chunk``
NamedTuples -- each with its own (consecutive, non-overlapping) synthetic ``.offset`` handed to
one ``ChunkStream``, but each with its per-stripe ``.offset`` shifted by its OWN real starting row
-- can be stitched into a single stream that reproduces the exact real on-disk bytes for
*different real rows*, while independently choosing which physical device(s) are "missing" (``fh
= None``) for each such sub-range. This lets one ``_read()`` call span row ranges with genuinely
different missing-device counts, without needing any fixture beyond the real corpus disks
themselves.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import TYPE_CHECKING, BinaryIO, NamedTuple

import pytest

from dissect.btrfs.btrfs import Btrfs
from dissect.btrfs.c_btrfs import BTRFS_BLOCK_GROUP
from dissect.btrfs.exceptions import Error
from dissect.btrfs.stream import Chunk, ChunkStream, Stripe

if TYPE_CHECKING:
    from dissect.btrfs.stream import PartialRead, UnrecoverableRange

CORPUS_ROOT = Path(os.environ.get("RAID_CORPUS", "corpus"), "c4_btrfs_raid5/clean_bigfile")
BIGFILE_PATH_IN_FS = "fixtures/bigfile.bin"

# Rows-per-range for the 4 heterogeneous sub-ranges stitched into one read. Kept well within the
# 338 full rows available in the fixture's first real extent (see module-scoped fixture below),
# and well beyond a handful of rows, to be a genuine "many stripe rows" span, not a corner case.
ROWS_PER_RANGE = 60


def _require_corpus() -> None:
    if not CORPUS_ROOT.is_dir():
        pytest.skip(f"real corpus not available (set RAID_CORPUS) at {CORPUS_ROOT}")


class RealBigfileContext(NamedTuple):
    real_chunk: Chunk
    row_width: int  # bytes per full stripe row (stripe_length * data_stripes)
    row0: int  # first real row (relative to real_chunk.offset) covered by the file's first extent
    groundtruth_path: Path
    fhs: list[BinaryIO]


@pytest.fixture(scope="module")
def real_bigfile() -> RealBigfileContext:
    _require_corpus()

    disk_paths = [CORPUS_ROOT / f"disk{i}.raw" for i in range(3)]
    for p in disk_paths:
        if not p.is_file():
            pytest.skip(f"Missing expected corpus fixture: {p}")

    groundtruth_path = CORPUS_ROOT / "bigfile.bin.groundtruth.bin"
    if not groundtruth_path.is_file():
        pytest.skip(f"Missing expected ground-truth fixture: {groundtruth_path}")

    fhs = [p.open("rb") for p in disk_paths]
    fs = Btrfs(fhs)

    inode = fs.get(BIGFILE_PATH_IN_FS)
    extents = inode.extents()
    if not extents:
        pytest.skip(f"{BIGFILE_PATH_IN_FS} has no on-disk extents in this corpus build")

    # Use the file's first extent: real content starts at file offset 0 there, so file offsets
    # map 1:1 onto ground-truth bytes without needing to stitch extents together.
    first_extent = extents[0]
    assert first_extent.compression == 0, "test assumes an uncompressed extent (matches how the fixture was written)"

    real_chunk = next(
        c
        for c in fs._logical_fh.chunks
        if c.type & BTRFS_BLOCK_GROUP.DATA and c.offset <= first_extent.disk_offset < c.offset + c.length
    )
    row_width = real_chunk.stripe_length * real_chunk.data_stripes

    rel = first_extent.disk_offset - real_chunk.offset
    assert rel % row_width == 0, f"extent start {first_extent.disk_offset:#x} is not stripe-row-aligned"
    row0 = rel // row_width

    rows_available = first_extent.length // row_width
    needed = 4 * ROWS_PER_RANGE
    if rows_available < needed:
        pytest.skip(
            f"first extent only spans {rows_available} full stripe rows, need {needed} -- "
            "corpus fixture may have been rebuilt with different geometry"
        )

    return RealBigfileContext(
        real_chunk=real_chunk, row_width=row_width, row0=row0, groundtruth_path=groundtruth_path, fhs=fhs
    )


def _shifted_stripe(stripe: Stripe, row_shift: int, stripe_length: int, missing: bool) -> Stripe:
    """A copy of a real ``Stripe`` whose per-device base ``.offset`` is shifted by ``row_shift`` real
    rows, so that a *synthetic* sub-chunk starting at local row 0 reads the real bytes of real row
    ``row_shift``. If ``missing``, ``fh`` is set to ``None`` (simulating that physical device being
    unreadable for this sub-range) exactly like ``test_raid56_recovery.py``'s ``_drop_devices``.
    """
    return Stripe(
        fh=None if missing else stripe.fh,
        offset=stripe.offset + row_shift * stripe_length,
        devid=stripe.devid,
        dev_uuid=stripe.dev_uuid,
    )


def _make_range_chunk(
    ctx: RealBigfileContext, synthetic_offset: int, row_shift: int, nrows: int, missing_physical: set[int]
) -> Chunk:
    """Build one synthetic ``Chunk`` covering ``nrows`` real rows starting at real row
    ``ctx.row0 + row_shift``, reusing the real corpus's own file handles/geometry, with the given
    physical stripe indices marked missing for this range only.
    """
    real = ctx.real_chunk
    stripes = [
        _shifted_stripe(s, ctx.row0 + row_shift, real.stripe_length, missing=(i in missing_physical))
        for i, s in enumerate(real.stripes)
    ]
    return Chunk(
        offset=synthetic_offset,
        length=nrows * ctx.row_width,
        stripe_length=real.stripe_length,
        type=real.type,
        num_stripes=real.num_stripes,
        sub_stripes=real.sub_stripes,
        data_stripes=real.data_stripes,
        stripes=stripes,
    )


def _make_stream(chunks: list[Chunk]) -> ChunkStream:
    stream = ChunkStream.__new__(ChunkStream)
    stream.chunks = chunks
    stream._chunk_offsets = [c.offset for c in chunks]
    return stream


def _ground_truth_slice(ctx: RealBigfileContext, file_offset: int, length: int) -> bytes:
    with ctx.groundtruth_path.open("rb") as f:
        f.seek(file_offset)
        return f.read(length)


@pytest.fixture(scope="module")
def heterogeneous_stream(real_bigfile: RealBigfileContext) -> ChunkStream:
    """One ``ChunkStream`` spanning 4 consecutive 60-row ranges of the SAME real chunk, with heterogeneous
    missing-device counts.

      Range A (rows [0, 60)):    0 missing  -- untouched, real baseline.
      Range B (rows [60, 120)):  1 missing (physical stripe 0)  -- in RAID5's tolerance.
      Range C (rows [120, 180)): 2 missing (physical stripes 0 and 1) -- beyond RAID5's tolerance.
      Range D (rows [180, 240)): 1 missing (physical stripe 2, a *different* device than range B)
                                 -- back in tolerance, and exercises that a distinct device can be
                                 the missing one without needing a fresh chunk-level setup.

    Synthetic offsets are 0, 60*row_width, 120*row_width, 180*row_width -- i.e. contiguous, so a
    single ``_read()`` call across all 4 ranges is possible.
    """
    rw = real_bigfile.row_width
    ranges = [
        (0 * ROWS_PER_RANGE * rw, 0 * ROWS_PER_RANGE, set()),
        (1 * ROWS_PER_RANGE * rw, 1 * ROWS_PER_RANGE, {0}),
        (2 * ROWS_PER_RANGE * rw, 2 * ROWS_PER_RANGE, {0, 1}),
        (3 * ROWS_PER_RANGE * rw, 3 * ROWS_PER_RANGE, {2}),
    ]
    chunks = [_make_range_chunk(real_bigfile, off, shift, ROWS_PER_RANGE, missing) for off, shift, missing in ranges]
    return _make_stream(chunks)


# --- (a): in-tolerance ranges read back byte-exact-correct, in isolation --- #


def test_range_a_zero_missing_matches_ground_truth(
    real_bigfile: RealBigfileContext, heterogeneous_stream: ChunkStream
) -> None:
    rw = real_bigfile.row_width
    result = heterogeneous_stream._read(0, ROWS_PER_RANGE * rw)
    assert result == _ground_truth_slice(real_bigfile, 0, ROWS_PER_RANGE * rw)


def test_range_b_one_missing_matches_ground_truth(
    real_bigfile: RealBigfileContext, heterogeneous_stream: ChunkStream
) -> None:
    rw = real_bigfile.row_width
    offset = 1 * ROWS_PER_RANGE * rw
    result = heterogeneous_stream._read(offset, ROWS_PER_RANGE * rw)
    assert result == _ground_truth_slice(real_bigfile, offset, ROWS_PER_RANGE * rw)


def test_range_d_one_missing_different_device_matches_ground_truth(
    real_bigfile: RealBigfileContext, heterogeneous_stream: ChunkStream
) -> None:
    rw = real_bigfile.row_width
    offset = 3 * ROWS_PER_RANGE * rw
    result = heterogeneous_stream._read(offset, ROWS_PER_RANGE * rw)
    assert result == _ground_truth_slice(real_bigfile, offset, ROWS_PER_RANGE * rw)


def test_ranges_a_and_b_together_in_one_read_match_ground_truth(
    real_bigfile: RealBigfileContext, heterogeneous_stream: ChunkStream
) -> None:
    """Two in-tolerance ranges, crossing a synthetic chunk boundary, in ONE _read() call."""
    rw = real_bigfile.row_width
    result = heterogeneous_stream._read(0, 2 * ROWS_PER_RANGE * rw)
    assert result == _ground_truth_slice(real_bigfile, 0, 2 * ROWS_PER_RANGE * rw)


# --- (b): the beyond-tolerance range is flagged, not silently blended --- #


def test_range_c_two_missing_raises_and_does_not_return_wrong_bytes(
    real_bigfile: RealBigfileContext, heterogeneous_stream: ChunkStream
) -> None:
    rw = real_bigfile.row_width
    offset = 2 * ROWS_PER_RANGE * rw
    expected = _ground_truth_slice(real_bigfile, offset, ROWS_PER_RANGE * rw)

    with pytest.raises(Error) as excinfo:
        heterogeneous_stream._read(offset, ROWS_PER_RANGE * rw)

    # Currently a bare `Error` -- there is no dedicated exception subtype (e.g. an
    # "InsufficientRedundancyError") that would let a caller distinguish "unrecoverable data
    # loss" from any other internal Error. Documented here as a real, current limitation rather
    # than assumed: if a future change introduces a dedicated subclass, this assertion is the one
    # that should start failing and be updated.
    assert type(excinfo.value) is Error

    # It is not possible to *also* get `expected` back from this same call (it raised), which is
    # exactly the point of this test: confirm there is no silent wrong-bytes return. Kept as an
    # explicit statement of the property being defended, not just an implicit assumption of what
    # pytest.raises checked.
    assert expected  # (ground truth for the missing range does exist and is non-trivial)


def test_full_heterogeneous_span_raises_and_loses_the_good_ranges_too(
    real_bigfile: RealBigfileContext, heterogeneous_stream: ChunkStream
) -> None:
    """The key finding this module exists to surface: a SINGLE `_read()` call spanning
    range A (0 missing) through range D (1 missing) -- i.e. good, in-tolerance, BAD, in-tolerance
    -- raises `Error` for the whole call, discarding the already-correctly-reconstructed bytes for
    ranges A and B rather than returning them alongside a flagged/partial result for range C. This
    confirms the docstring's "rather than ... failing the whole read" alternative is NOT what
    happens today: the current behavior is exactly "failing the whole read", for the entire
    4-range span, even though 3 of the 4 ranges are individually fully recoverable (as the tests
    above demonstrate in isolation).
    """
    rw = real_bigfile.row_width
    with pytest.raises(Error):
        heterogeneous_stream._read(0, 4 * ROWS_PER_RANGE * rw)

    # Same all-or-nothing behavior even when the bad range is in the middle with a good range
    # only on ONE side, not both -- rules out "it happens to work when the good data is first".
    with pytest.raises(Error):
        heterogeneous_stream._read(1 * ROWS_PER_RANGE * rw, 3 * ROWS_PER_RANGE * rw)


def test_read_partial_healthy_range_is_verdict_normal(
    real_bigfile: RealBigfileContext, heterogeneous_stream: ChunkStream
) -> None:
    """Range A (0 missing devices, no flakiness) via `read_partial` reports `verdict == "normal"`
    and an empty `.recovered` -- the plain direct-read path never populates `.recovered`.
    """
    rw = real_bigfile.row_width
    result = heterogeneous_stream.read_partial(0, ROWS_PER_RANGE * rw)
    assert not result.failures
    assert not result.recovered
    assert result.outcome == "normal"
    assert result.data == _ground_truth_slice(real_bigfile, 0, ROWS_PER_RANGE * rw)


# --- (c): read_partial closes the gap the tests above document --- #


def _assert_no_unflagged_wrong_bytes(
    real_bigfile: RealBigfileContext, result: PartialRead, region_start: int, region_end: int, read_start: int
) -> list[UnrecoverableRange]:
    """Patch ``result``'s flagged failures within ``[region_start, region_end)`` back in with real
    ground-truth bytes, then confirm what's left already matched -- i.e. confirm read_partial never
    silently returned wrong bytes for this region without flagging them in ``.failures`` (the
    invariant read_partial's docstring actually promises for a region it can't fully recover,
    mirroring dissect.volume's own analogous check for its RAID6 "genuine mix" region).
    """
    region_failures = [f for f in result.failures if region_start <= f.offset < region_end]
    patched = bytearray(result.data[region_start - read_start : region_end - read_start])
    for f in region_failures:
        rel = f.offset - region_start
        patched[rel : rel + f.length] = _ground_truth_slice(real_bigfile, f.offset, f.length)
    assert bytes(patched) == _ground_truth_slice(real_bigfile, region_start, region_end - region_start), (
        f"region [{region_start}:{region_end}) returned bytes that were wrong WITHOUT being flagged in "
        ".failures -- that would be the silent-corruption failure mode read_partial exists to prevent"
    )
    return region_failures


def test_read_partial_recovers_good_ranges_and_flags_bad_range_across_full_span(
    real_bigfile: RealBigfileContext, heterogeneous_stream: ChunkStream
) -> None:
    """The direct read_partial counterpart to
    test_full_heterogeneous_span_raises_and_loses_the_good_ranges_too: the SAME single-call,
    4-range span (A: 0 missing, B: 1 missing, C: 2 missing -- beyond RAID5's tolerance, D: 1
    missing again), but via read_partial instead of _read -- ranges A, B and D must come back
    byte-exact against the real ground truth, and .failures must be confined to range C.

    Range C itself turns out to be a genuine MIX, not a uniform total loss (investigated directly
    rather than assumed): RAID5's per-row parity rotation, intersected with which 2 PHYSICAL
    devices are permanently gone here, means some (row, column) reads land on the one physical
    device that's still present (direct read, no reconstruction needed at all), while others need
    reconstruction that itself needs the row's own (also-missing) parity device and genuinely
    fails. This mirrors the same "deeper dispatch gap" dissect.volume's own RAID6
    read_partial test found and documented for its analogous region -- so range C is asserted
    against the weaker, still-meaningful invariant read_partial's docstring actually promises (no
    wrong bytes are ever returned unflagged), not 100% recovery, and is confirmed to contain both
    at least one success and at least one failure.
    """
    rw = real_bigfile.row_width
    a = (0 * ROWS_PER_RANGE * rw, 1 * ROWS_PER_RANGE * rw)
    b = (1 * ROWS_PER_RANGE * rw, 2 * ROWS_PER_RANGE * rw)
    c = (2 * ROWS_PER_RANGE * rw, 3 * ROWS_PER_RANGE * rw)
    d = (3 * ROWS_PER_RANGE * rw, 4 * ROWS_PER_RANGE * rw)

    result = heterogeneous_stream.read_partial(0, 4 * ROWS_PER_RANGE * rw)
    assert len(result.data) == 4 * ROWS_PER_RANGE * rw

    for start, end in (a, b, d):
        assert result.data[start:end] == _ground_truth_slice(real_bigfile, start, end - start), (
            f"region [{start}:{end}) did not decode byte-exact"
        )

    assert len(result.failures) == len([f for f in result.failures if c[0] <= f.offset < c[1]]), (
        "a failure was reported outside range C -- it should have leaked into a region asserted "
        "clean above, which would itself be the more serious bug"
    )

    c_failures = _assert_no_unflagged_wrong_bytes(real_bigfile, result, c[0], c[1], read_start=0)
    assert c_failures, "expected at least one failure within range C"
    assert sum(f.length for f in c_failures) < (c[1] - c[0]), (
        "expected read_partial to still recover part of range C, not lose all of it"
    )
    assert result.outcome == "partial"


def test_read_partial_middle_bad_range_with_good_only_on_one_side(
    real_bigfile: RealBigfileContext, heterogeneous_stream: ChunkStream
) -> None:
    """The read_partial counterpart to test_full_heterogeneous_span_raises_and_loses_the_good_ranges_too's
    second call: B+C+D only (no A) -- confirms the same behavior holds without a large good region
    preceding C, not just when a lot of good data happens to come first.
    """
    rw = real_bigfile.row_width
    read_start = 1 * ROWS_PER_RANGE * rw
    read_len = 3 * ROWS_PER_RANGE * rw
    b = (1 * ROWS_PER_RANGE * rw, 2 * ROWS_PER_RANGE * rw)
    c = (2 * ROWS_PER_RANGE * rw, 3 * ROWS_PER_RANGE * rw)
    d = (3 * ROWS_PER_RANGE * rw, 4 * ROWS_PER_RANGE * rw)

    result = heterogeneous_stream.read_partial(read_start, read_len)
    assert len(result.data) == read_len

    for start, end in (b, d):
        assert result.data[start - read_start : end - read_start] == _ground_truth_slice(
            real_bigfile, start, end - start
        ), f"region [{start}:{end}) did not decode byte-exact"

    assert len(result.failures) == len([f for f in result.failures if c[0] <= f.offset < c[1]]), (
        "a failure was reported outside range C"
    )

    c_failures = _assert_no_unflagged_wrong_bytes(real_bigfile, result, c[0], c[1], read_start=read_start)
    assert c_failures, "expected at least one failure within range C"
    assert sum(f.length for f in c_failures) < (c[1] - c[0]), (
        "expected read_partial to still recover part of range C, not lose all of it"
    )
    assert result.outcome == "partial"


# --- (d): the present-but-OSError fallback, distinct from formally-missing --- #


class _FlakyFile:
    """Wrap a real, seekable binary file so reads overlapping ``bad_ranges`` raise ``OSError``.

    ``bad_ranges`` are absolute byte offsets into the *underlying file* -- exactly what
    ``_read_stripe``/``_reconstruct_raid56`` seek to (``s.offset + stripe_offset + row *
    stripe_length``) before reading -- same convention as ``dissect.volume``'s own ``_FlakyFile``
    in that sibling package's ``tests/raid/test_heterogeneous_damage.py``.

    Models a physical stripe that is present, correctly sized, and otherwise fully healthy --
    except for a localized unreadable region (e.g. a real bad sector) -- as opposed to setting
    ``fh = None`` (this module's other tests), which always removes a physical stripe in its
    entirety. ``_read_stripe`` only reconstructs when ``stripe.fh is None``, so this exercises a
    genuinely different code path: only ``ChunkStream.read_partial``'s dedicated fallback (not
    ``_read``/``_read_stripe`` on their own) retries via ``_reconstruct_raid56`` for this case.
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


# Rows [240, 260) of the real chunk -- past the 240 rows (0-239) heterogeneous_stream's 4 ranges
# already use above, well within the fixture's 338 available real rows.
_FLAKY_CHUNK_ROW_SHIFT = 4 * ROWS_PER_RANGE
_FLAKY_CHUNK_NROWS = 20
_FLAKY_LOCAL_ROWS = (5, 15)  # local rows [5, 15) of this 20-row chunk are flaky, on ONE physical device
_FLAKY_PHYSICAL = 0


def test_read_partial_recovers_present_but_flaky_stripe_via_reconstruction(real_bigfile: RealBigfileContext) -> None:
    """A physical stripe that is formally PRESENT (``fh`` is a real, valid file) but whose reads
    raise ``OSError`` for a specific real row range: unlike this module's other tests (which
    remove a physical stripe entirely via ``fh = None``), ``_read_stripe`` never reconstructs for
    this case on its own -- only ``read_partial``'s dedicated fallback (see its docstring) does,
    retrying via ``_reconstruct_raid56`` as if the stripe were absent for just this one read.

    Also confirms the fix this test surfaced was needed: ``_reconstruct_raid56`` itself derives
    "missing" purely from ``stripe.fh is None``, so without explicitly folding the caller's
    ``missing_idx`` into that set too, it would try to read the very stripe that just failed AGAIN
    (as an ordinary "present" data column) while reconstructing -- repeating the same failure
    instead of recovering. See the fix at ``missing_physical.add(missing_idx)`` in that function.
    """
    real = real_bigfile.real_chunk
    absolute_row = real_bigfile.row0 + _FLAKY_CHUNK_ROW_SHIFT

    stripes = []
    for i, s in enumerate(real.stripes):
        shifted = _shifted_stripe(s, absolute_row, real.stripe_length, missing=False)
        if i == _FLAKY_PHYSICAL:
            bad_start_local, bad_end_local = _FLAKY_LOCAL_ROWS
            bad_start = shifted.offset + bad_start_local * real.stripe_length
            bad_end = shifted.offset + bad_end_local * real.stripe_length
            shifted = shifted._replace(fh=_FlakyFile(shifted.fh, [(bad_start, bad_end)]))
        stripes.append(shifted)

    chunk = Chunk(
        offset=0,
        length=_FLAKY_CHUNK_NROWS * real_bigfile.row_width,
        stripe_length=real.stripe_length,
        type=real.type,
        num_stripes=real.num_stripes,
        sub_stripes=real.sub_stripes,
        data_stripes=real.data_stripes,
        stripes=stripes,
    )

    # File-relative offset (row0 is the file's own start row -- see other tests in this module,
    # which pass row-count*row_width directly as the ground-truth file offset), NOT the chunk's
    # absolute row number.
    file_offset = _FLAKY_CHUNK_ROW_SHIFT * real_bigfile.row_width
    read_len = _FLAKY_CHUNK_NROWS * real_bigfile.row_width

    result = _make_stream([chunk]).read_partial(0, read_len)
    assert len(result.data) == read_len
    assert not result.failures, "expected full recovery via reconstruction -- the flaky stripe is formally present"
    assert result.data == _ground_truth_slice(real_bigfile, file_offset, read_len)

    # `verdict` and `.recovered`: the flaky stripe is only ever actually dispatched (and thus
    # only ever triggers the OSError-fallback-to-reconstruction path) for local rows [5, 15) --
    # outside that window, device 0's simulated bad sector is never touched, so no reconstruction
    # happens there at all. RAID5's rotation means not every column within [5, 15) necessarily
    # dispatches device 0 (it may hold the parity role for some rows in that window), so at least
    # one -- not necessarily every -- recovered range is expected, precisely confined to it.
    rw = real_bigfile.row_width
    flaky_start, flaky_end = _FLAKY_LOCAL_ROWS[0] * rw, _FLAKY_LOCAL_ROWS[1] * rw
    assert result.recovered, "expected at least one reconstructed range from the flaky-stripe fallback"
    assert result.outcome == "recovered"
    for r in result.recovered:
        assert flaky_start <= r.offset <= flaky_end - r.length, (
            f"recovered range {r} leaked outside the flaky local-row window [{flaky_start}:{flaky_end})"
        )

    # Sanity: without read_partial's dedicated fallback, a plain _read() over the same range
    # propagates the simulated bad-sector OSError directly -- _read_stripe only reconstructs when
    # stripe.fh IS None, never merely because a read on it happened to fail.
    with pytest.raises(OSError, match="simulated bad sector"):
        _make_stream([chunk])._read(0, read_len)
