"""Heterogeneous-damage tests for RAID456Stream.read_partial, against real mdadm fixtures.

Every existing test in ``test_stream.py`` applies the *same* missing-disk set uniformly across an
entire read. That leaves an untested (and, it turns out, unsupported-by-default) case: a single
read spanning many stripe rows where *different* byte ranges have *different* effective
missing-disk combinations -- some within RAID5/6's reconstruction tolerance, some beyond it.

These tests use the real ~64/512 MiB "clean_bigfile" fixtures built for c1_mdadm_raid5 and
c1_mdadm_raid6 (see testbed/NOTES.md in the evaluation repository), each with a
byte-exact local ground-truth reference file, to validate this against real on-disk mdadm
metadata and real stripe geometry -- not a synthetic in-memory fixture.

Per-region "damage" is injected by wrapping specific *real, otherwise fully intact* disks' file
handles with `_FlakyFile`, which raises OSError for reads overlapping specific absolute byte
ranges. This models a disk that is present and otherwise healthy but has localized unreadable
sectors over part of its surface (as opposed to `missing=...` in test_stream.py's helpers, which
always removes a disk in its *entirety*) -- and, critically, lets a single RAID456Stream instance
(with a single, fixed `disk_map`) exhibit genuinely different effective-missing-disk counts for
different stripe rows within the very same read, which a fixed `disk_map` alone cannot do (a data
disk is either in `disk_map` for the *whole* array, or it isn't -- there is no way to express
"missing only for these rows" via `disk_map` membership alone).
"""

from __future__ import annotations

import os
import hashlib
from pathlib import Path
from typing import TYPE_CHECKING, BinaryIO

import pytest

from dissect.volume.md.md import MD
from dissect.volume.raid.stream import RAID456Stream

if TYPE_CHECKING:
    from dissect.volume.raid.raid import PhysicalDisk

# Real fixtures of the evaluation corpus; these live
# outside this repo, so skip cleanly wherever they're absent
# (e.g. CI, or any machine other than the one that built them) rather than failing.
RAID5_DIR = Path(os.environ.get("RAID_CORPUS", "corpus"), "c1_mdadm_raid5/clean_bigfile")
RAID6_DIR = Path(os.environ.get("RAID_CORPUS", "corpus"), "c1_mdadm_raid6/clean_bigfile")

# Real, live-captured geometry (see mdadm_detail.txt/bigfile_extents.txt in each fixture
# directory): both arrays use a 512 KiB chunk size, and both have exactly 2 "data disks" per
# stripe row (RAID5: 3 disks - 1 parity; RAID6: 4 disks - 2 parity), so both share the same
# per-disk chunk size and 1 MiB row size.
STRIPE_SIZE = 512 * 1024  # per-disk chunk size, both arrays
ROW_SIZE = 2 * STRIPE_SIZE  # 1,048,576 bytes/row (2 data disks/row), both arrays

# bigfile.bin's real starting byte offset within the array's own address space (i.e. within
# RAID456Stream's logical range), taken directly from the live `filefrag -e` capture in each
# fixture directory: ext4 physical block 34816, block size 4096 -> 34816 * 4096. Identical for
# both fixtures (coincidental, not assumed) and confirmed stripe-row-aligned (142606336 /
# 1048576 == 136.0 exactly) for both fixtures.
BIGFILE_ARRAY_OFFSET = 34816 * 4096
BIGFILE_START_ROW = BIGFILE_ARRAY_OFFSET // ROW_SIZE
assert BIGFILE_START_ROW * ROW_SIZE == BIGFILE_ARRAY_OFFSET  # sanity: confirmed stripe-aligned


def _skip_if_missing(path: Path) -> None:
    if not path.exists():
        pytest.skip(f"real fixture not present on this machine: {path}")


class _FlakyFile:
    """Wrap a real, seekable binary file so reads overlapping `bad_ranges` raise OSError.

    `bad_ranges` are absolute byte offsets into the *underlying file* (i.e. the same coordinate
    space `.seek()`/`.tell()` use directly on `fh`) -- exactly what RAID456Stream's internals seek
    to (`dev.offset + dev_start + offset_in_device`) before reading, so `_disk_bad_range` below
    builds ranges in that same space directly.

    Models a disk that is present, correctly sized, and otherwise fully healthy -- except for
    localized unreadable regions (e.g. bad sectors) -- as opposed to `missing=...` in
    test_stream.py's helpers, which always removes a disk in its entirety.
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


def _disk_bad_range(dev: PhysicalDisk, local_row_start: int, local_row_end: int) -> tuple[int, int]:
    """Absolute byte range on `dev.fh` covering local bigfile rows [local_row_start, local_row_end).

    Every disk in a RAID4/5/6 set advances by exactly one `STRIPE_SIZE` chunk per array stripe
    row, in its own local address space, *regardless* of whether that disk holds a data or parity
    role for that particular row (`RAID456Stream._get_stripe_read_info`'s `offset_in_device` is
    computed identically for every disk index) -- so row range [r0, r1) maps to the same
    `[r0*STRIPE_SIZE, r1*STRIPE_SIZE)` local-disk byte range on every disk in the array, offset by
    the array's absolute starting row for bigfile.bin (`BIGFILE_START_ROW`) and by this disk's own
    `.offset` (past its MD superblock).
    """
    abs_row_start = BIGFILE_START_ROW + local_row_start
    abs_row_end = BIGFILE_START_ROW + local_row_end
    return (dev.offset + abs_row_start * STRIPE_SIZE, dev.offset + abs_row_end * STRIPE_SIZE)


def _row_range_array_offset(local_row_start: int, local_row_end: int) -> tuple[int, int]:
    """[local_row_start, local_row_end) -> absolute array-relative byte range (for read_partial)."""
    start = BIGFILE_START_ROW * ROW_SIZE + local_row_start * ROW_SIZE
    end = BIGFILE_START_ROW * ROW_SIZE + local_row_end * ROW_SIZE
    return start, end


def _open_mdadm_disks(disk_paths: list[Path]) -> tuple[list[BinaryIO], MD]:
    fhs = [p.open("rb") for p in disk_paths]  # kept open for the test's duration, closed by caller
    md = MD(fhs)
    return fhs, md


def test_raid5_heterogeneous_damage_single_read_partial_success() -> None:
    """One `read_partial()` call spanning a healthy region, a within-tolerance (1-missing) region,
    a beyond-tolerance (2-missing) region, and a healthy region again -- on the real 3-disk
    c1_mdadm_raid5 clean_bigfile fixture (64 real, contiguous, stripe-aligned stripe rows).
    """
    _skip_if_missing(RAID5_DIR)
    ground_truth = (RAID5_DIR / "bigfile.bin.groundtruth.bin").read_bytes()
    assert len(ground_truth) == 64 * ROW_SIZE  # sanity: the fixture's 64 stripe rows

    disk_paths = [RAID5_DIR / f"disk{i}.raw" for i in range(3)]
    fhs, md = _open_mdadm_disks(disk_paths)
    try:
        vd = md.configurations[0].virtual_disks[0]
        assert vd.num_disks == 3

        # Region T (local rows 16-31): disk 1 alone is unreadable -> 1 missing, within RAID5's
        # max_degraded=1 tolerance -> must reconstruct byte-exactly via XOR against disks 0 and 2.
        # Region F (local rows 32-47): *every* disk is unreadable for that sub-range ->
        # unconditionally beyond tolerance for any role rotation (no disk survives to read from,
        # or to reconstruct from, for any row in that window).
        dev1 = vd.disk_map[1][1]
        dev1.fh = _FlakyFile(dev1.fh, [_disk_bad_range(dev1, 16, 32), _disk_bad_range(dev1, 32, 48)])
        for idx in (0, 2):
            dev = vd.disk_map[idx][1]
            dev.fh = _FlakyFile(dev.fh, [_disk_bad_range(dev, 32, 48)])

        stream = RAID456Stream(vd)
        read_start, read_end = _row_range_array_offset(0, 64)
        result = stream.read_partial(read_start, read_end - read_start)
        assert len(result.data) == read_end - read_start

        healthy1 = _row_range_array_offset(0, 16)
        tolerant = _row_range_array_offset(16, 32)
        beyond = _row_range_array_offset(32, 48)
        healthy2 = _row_range_array_offset(48, 64)

        # (a) In-tolerance regions decode byte-exact-correct, matching the ground-truth file.
        # (Compared via sha256 rather than `==` on the raw bytes: on failure, pytest's assertion
        # introspection tries to diff the two multi-megabyte `bytes` objects directly, which is
        # extremely slow -- comparing digests keeps a real mismatch fast to detect and report.)
        for start, end in (healthy1, tolerant, healthy2):
            got = result.data[start - read_start : end - read_start]
            want = ground_truth[start - BIGFILE_ARRAY_OFFSET : end - BIGFILE_ARRAY_OFFSET]
            assert hashlib.sha256(got).digest() == hashlib.sha256(want).digest(), (
                f"region [{start}:{end}) did not decode byte-exact"
            )

        # (b) The beyond-tolerance region is specifically, precisely localized as a failure,
        # covering the *entire* beyond-tolerance window and nothing outside it.
        assert result.failures, "expected at least one localized failure for the beyond-tolerance region"
        for f in result.failures:
            in_window = beyond[0] <= f.offset <= beyond[1] - f.length
            assert in_window, f"failure {f} leaked outside the intended beyond-tolerance window {beyond}"
        assert sum(f.length for f in result.failures) == beyond[1] - beyond[0]
        assert result.outcome == "partial"

        # (b') The in-tolerance region has at least some reconstructed bytes localized in
        # `.recovered` (disk 1 is only a *data* role for some rows in RAID5's rotation, so not
        # every column in this region necessarily needed reconstruction -- only the ones where
        # disk 1's flaky read was actually hit), and nothing in the healthy regions is reported
        # as reconstructed.
        recovered_in_tolerant = [r for r in result.recovered if tolerant[0] <= r.offset < tolerant[1]]
        assert recovered_in_tolerant, "expected at least one reconstructed range in the tolerant region"
        for r in result.recovered:
            assert not (healthy1[0] <= r.offset < healthy1[1]), "healthy region wrongly reported as recovered"
            assert not (healthy2[0] <= r.offset < healthy2[1]), "healthy region wrongly reported as recovered"

        # (c) ...while NOT discarding the rest of the SAME read() call: the healthy/in-tolerance
        # regions before *and after* the beyond-tolerance region are still present and correct
        # (already checked byte-exact above) -- this is the actual behavior gap `.read()` has,
        # demonstrated directly by the next test.
    finally:
        for fh in fhs:
            fh.close()


def test_raid5_healthy_read_partial_is_verdict_normal() -> None:
    """A `read_partial()` call over an entirely healthy region (no missing disks, no flaky reads)
    reports `verdict == "normal"` and an empty `.recovered` -- the plain direct-read path never
    populates `.recovered`.
    """
    _skip_if_missing(RAID5_DIR)
    ground_truth = (RAID5_DIR / "bigfile.bin.groundtruth.bin").read_bytes()

    disk_paths = [RAID5_DIR / f"disk{i}.raw" for i in range(3)]
    fhs, md = _open_mdadm_disks(disk_paths)
    try:
        vd = md.configurations[0].virtual_disks[0]
        stream = RAID456Stream(vd)
        read_start, read_end = _row_range_array_offset(0, 16)
        result = stream.read_partial(read_start, read_end - read_start)

        assert not result.failures
        assert not result.recovered
        assert result.outcome == "normal"
        assert hashlib.sha256(result.data).digest() == hashlib.sha256(
            ground_truth[read_start - BIGFILE_ARRAY_OFFSET : read_end - BIGFILE_ARRAY_OFFSET]
        ).digest()
    finally:
        for fh in fhs:
            fh.close()


def test_raid5_missing_disk_read_partial_is_verdict_recovered() -> None:
    """A `read_partial()` call where a data disk is entirely missing from `disk_map`, with every
    stripe row still within RAID5's 1-missing tolerance, reports `verdict == "recovered"` (at
    least one range reconstructed, no failures). RAID5's rotation means disk 1 is only a *data*
    role for some rows -- rows where it's the parity disk for that row need no reconstruction at
    all, since the read never touches disk 1 there -- so only some of `.data` shows up in
    `.recovered`, not necessarily all of it.
    """
    _skip_if_missing(RAID5_DIR)
    ground_truth = (RAID5_DIR / "bigfile.bin.groundtruth.bin").read_bytes()

    disk_paths = [RAID5_DIR / f"disk{i}.raw" for i in range(3)]
    fhs, md = _open_mdadm_disks(disk_paths)
    try:
        vd = md.configurations[0].virtual_disks[0]
        del vd.disk_map[1]  # disk 1: permanent, whole-array loss -- 1-missing, within tolerance

        stream = RAID456Stream(vd)
        read_start, read_end = _row_range_array_offset(0, 16)
        result = stream.read_partial(read_start, read_end - read_start)

        assert not result.failures
        assert result.recovered
        assert result.outcome == "recovered"
        for r in result.recovered:
            assert read_start <= r.offset <= read_end - r.length
        assert hashlib.sha256(result.data).digest() == hashlib.sha256(
            ground_truth[read_start - BIGFILE_ARRAY_OFFSET : read_end - BIGFILE_ARRAY_OFFSET]
        ).digest()
    finally:
        for fh in fhs:
            fh.close()


def test_raid5_plain_read_discards_the_whole_call_on_partial_damage() -> None:
    """Documents the actual gap `read_partial` closes: the existing `.read()`/`_read()` path, when
    it hits the same beyond-tolerance sub-range within a larger, otherwise-healthy read, raises and
    loses the healthy bytes that came before it too -- it cannot express "the first 32 rows were
    fine, only rows 32-47 were not".
    """
    _skip_if_missing(RAID5_DIR)
    disk_paths = [RAID5_DIR / f"disk{i}.raw" for i in range(3)]
    fhs, md = _open_mdadm_disks(disk_paths)
    try:
        vd = md.configurations[0].virtual_disks[0]
        for idx in range(3):
            dev = vd.disk_map[idx][1]
            dev.fh = _FlakyFile(dev.fh, [_disk_bad_range(dev, 32, 48)])

        stream = RAID456Stream(vd)
        read_start, read_end = _row_range_array_offset(0, 64)
        stream.seek(read_start)

        # Rows 0-31 (before the beyond-tolerance window) would decode fine on their own, but
        # `.read()` raises partway through the *same* call and returns nothing at all -- not
        # even the rows already decoded before the failure.
        with pytest.raises(OSError, match="simulated bad sector"):
            stream.read(read_end - read_start)
    finally:
        for fh in fhs:
            fh.close()


def test_raid6_heterogeneous_damage_single_read_partial_success() -> None:
    """One `read_partial()` call spanning a 1-missing region, a "2-effectively-missing" region
    (nominally within RAID6's max_degraded=2 tolerance), a totally-unreadable (beyond-tolerance)
    region, and a 1-missing region again -- on the real 4-disk c1_mdadm_raid6 clean_bigfile
    fixture's first ext4 extent (real, contiguous, stripe-aligned stripe rows).

    Disk 3 is removed from `disk_map` *entirely* (a real, permanent whole-disk loss, exactly like
    `missing={...}` in test_stream.py) -- in tolerance for the *whole* array on its own, and kept
    constant across every region below, so each region's *additional*, row-scoped damage (via
    `_FlakyFile`, simulating a second disk with localized bad sectors) is the only thing that
    varies.

    The "2-effectively-missing" region (disk 3 permanently absent + disk 2 row-scoped-flaky) used
    to NOT be fully recoverable: investigating it surfaced a second, deeper bug in
    `_reconstruct_block` -- its choice of P-vs-Q-vs-dual-data strategy was decided once, from
    static `disk_map` membership, with no fallback if a disk that strategy needed to read turned
    out to *also* be present-but-unreadable rather than formally absent. Concretely here: on some
    rows (whichever the array's real left-symmetric rotation happens to route disk 2 into P's own
    XOR set for reconstructing the already-missing disk 3 on), the chosen strategy tried to read
    disk 2 as an XOR input, that read failed, and no fallback to the equally-valid via-Q (or
    dual-data) strategy was attempted -- even though Q (and, on other rows, P) survived and was
    perfectly readable. `_reconstruct_block` now retries once, in place, via whichever alternate
    RAID6 strategy is still solvable given that specific read failure (see
    `_retry_after_xor_source_failure`), so this region is now asserted to fully recover, exactly
    like T1/T1'.
    """
    _skip_if_missing(RAID6_DIR)
    ground_truth = (RAID6_DIR / "bigfile.bin.groundtruth.bin").read_bytes()

    disk_paths = [RAID6_DIR / f"disk{i}.raw" for i in range(4)]
    fhs, md = _open_mdadm_disks(disk_paths)
    try:
        vd = md.configurations[0].virtual_disks[0]
        assert vd.num_disks == 4

        del vd.disk_map[3]  # disk 3: permanent, whole-array loss (1-missing baseline everywhere)

        # Region T1  (local rows 0-15):  disk 3 (global) only -> 1 missing -> in tolerance.
        # Region T2  (local rows 16-31): disk 3 (global) + disk 2 (row-scoped) -> nominally
        #            2-missing, in RAID6's tolerance -- but see the deeper-bug note above.
        # Region F   (local rows 32-47): disk 3 (global) + disks 0, 1 and 2 *all* row-scoped-flaky
        #            -> zero surviving disks for those rows -> unconditionally, totally
        #            unrecoverable.
        # Region T1' (local rows 48-63): disk 3 (global) only again -> 1 missing -> in tolerance,
        #            proving recovery resumes cleanly right after the totally-unreadable region.
        damage = {
            2: [(16, 32), (32, 48)],  # row-scoped in T2, and again as part of F's total wipe
            0: [(32, 48)],
            1: [(32, 48)],
        }
        for idx, row_ranges in damage.items():
            dev = vd.disk_map[idx][1]
            dev.fh = _FlakyFile(dev.fh, [_disk_bad_range(dev, r0, r1) for r0, r1 in row_ranges])

        stream = RAID456Stream(vd)
        read_start, read_end = _row_range_array_offset(0, 64)
        result = stream.read_partial(read_start, read_end - read_start)
        assert len(result.data) == read_end - read_start

        t1 = _row_range_array_offset(0, 16)
        t2 = _row_range_array_offset(16, 32)
        beyond = _row_range_array_offset(32, 48)
        t1_again = _row_range_array_offset(48, 64)

        def digest(start: int, end: int) -> bytes:
            return hashlib.sha256(result.data[start - read_start : end - read_start]).digest()

        def want_digest(start: int, end: int) -> bytes:
            return hashlib.sha256(ground_truth[start - BIGFILE_ARRAY_OFFSET : end - BIGFILE_ARRAY_OFFSET]).digest()

        # (a) The clean 1-missing regions, AND now T2 as well, decode byte-exact-correct, before
        # *and* after the totally-unrecoverable region in the middle of this same read() call --
        # the dispatch-fallback fix means T2 is no longer a partial-failure region.
        for start, end in (t1, t2, t1_again):
            assert digest(start, end) == want_digest(start, end), f"region [{start}:{end}) did not decode byte-exact"

        t2_failures = [f for f in result.failures if t2[0] <= f.offset < t2[1]]
        beyond_failures = [f for f in result.failures if beyond[0] <= f.offset < beyond[1]]
        assert len(t2_failures) + len(beyond_failures) == len(result.failures), (
            "a failure was reported outside both messy regions -- it should have leaked into a "
            "region asserted clean above, which would itself be the more serious bug"
        )

        # (b) T2 fully recovers now: the dispatch-fallback fix (`_retry_after_xor_source_failure`)
        # means every row in this region -- whether it needed the plain via-Q fallback (disk 2
        # never touched) or the new read-time via-Q/dual-data retry (disk 2's read failed after
        # via-P was picked from static disk_map membership) -- comes back correct, with no failures
        # reported at all.
        assert not t2_failures, f"expected T2 to fully recover after the dispatch fix, got {t2_failures}"

        # (c) T2 also has genuine reconstructed content throughout (disk 3 is permanently missing
        # for the whole region, so every row needs at least the baseline reconstruction), proving
        # this is real recovery, not simply "no damage was ever hit".
        t2_recovered = [r for r in result.recovered if t2[0] <= r.offset < t2[1]]
        assert t2_recovered, "expected T2 to show reconstructed ranges, not just direct reads"

        # (d) The beyond-tolerance region is completely, precisely covered by failures (every disk
        # is unreadable there, for every role rotation -- no ambiguity, unlike T2 above).
        assert sum(f.length for f in beyond_failures) == beyond[1] - beyond[0]

        # (e) Overall verdict reflects the presence of any failure at all (from the beyond-tolerance
        # region only, now that T2 fully recovers).
        assert result.outcome == "partial"

        # (f) T1/T1'/T2 are all 1-or-2-missing-but-in-tolerance throughout (disk 3 permanently
        # absent, disk 2 additionally row-scoped-flaky in T2) -- disk 3 is only a *data* role for
        # some rows in RAID6's rotation (rows where it's a parity disk need no reconstruction,
        # since the read never touches disk 3 there), so each region must have at least one
        # reconstructed range, though not necessarily full coverage.
        for start, end in (t1, t1_again):
            region_recovered = [r for r in result.recovered if start <= r.offset < end]
            assert region_recovered, f"region [{start}:{end}) missing disk 3 -- expected some reconstruction"
    finally:
        for fh in fhs:
            fh.close()
