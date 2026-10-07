"""Real-corpus tests for RAID10Stream, against the evaluation corpus's c1_mdadm_raid10_native fixture (4 real
disks, native mdadm RAID10, near layout n2 -- near_copies=2, far_copies=1, far_offset=0, confirmed
directly against the real fixture's own geometry).

Closes two real, reproduced gaps found while scoping RAID10 support:

1. An over-read bug in ``RAID10Stream._read``: it read the full *remaining* requested length on
   every stripe iteration instead of the one stripe's own ``read_length``, silently returning too
   many (wrong) bytes on any read spanning more than one stripe. Only masked in the existing
   ``tests/md/test_md.py``/``tests/ddf/`` coverage because those never issue a multi-stripe read in
   a single call.
2. No missing-disk (mirror) fallback at all: ``self.disk_map[dev]`` raised a bare ``KeyError`` the
   instant a disk was absent, and there was no ``read_partial`` (unlike ``RAID456Stream``). Fixed
   via ``_read_stripe_copy``, shared by both ``_read`` and the new ``read_partial``, which tries
   every near-copy mirror replica of a stripe before giving up -- scoped to near-copies-only
   layouts (this fixture's own geometry), see that method's docstring for why far/offset layouts
   are explicitly left unfixed rather than risk a wrong replica guess.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from dissect.volume.md.md import MD

RAID10_DIR = Path(os.environ.get("RAID_CORPUS", "corpus"), "c1_mdadm_raid10_native")


def _skip_if_missing(path: Path) -> None:
    if not path.exists():
        pytest.skip(f"real fixture not present on this machine: {path}")


def _open(state: str, disks: tuple[int, ...] = (0, 1, 2, 3)):
    d = RAID10_DIR / state
    _skip_if_missing(d)
    fhs = [(d / f"disk{i}.raw").open("rb") for i in disks]
    md = MD(fhs)
    vd = md.configurations[0].virtual_disks[0]
    return vd, fhs


def test_real_geometry_is_near_layout_n2() -> None:
    """Sanity baseline: confirms the assumption every other test in this file relies on (near-copy
    fallback only implemented/verified for near_copies>1, far_copies==1).
    """
    vd, fhs = _open("clean")
    try:
        stream = vd.open()
        assert stream.near_copies == 2
        assert stream.far_copies == 1
        assert stream.far_offset == 0
        assert stream.raid_disks == 4
    finally:
        for fh in fhs:
            fh.close()


def test_multi_stripe_read_matches_piecewise_read() -> None:
    """Regression test for the over-read bug: a single call spanning multiple stripes must return
    exactly the same bytes as reading the same range one stripe at a time.
    """
    vd, fhs = _open("clean")
    try:
        stripe_size = vd.stripe_size

        stream_a = vd.open()
        stream_a.seek(0)
        one_call = stream_a.read(stripe_size * 3)
        assert len(one_call) == stripe_size * 3

        stream_b = vd.open()
        stream_b.seek(0)
        piecewise = b"".join(stream_b.read(stripe_size) for _ in range(3))

        assert one_call == piecewise
    finally:
        for fh in fhs:
            fh.close()


def test_missing_disk_falls_back_to_mirror_copy_and_matches_full_read() -> None:
    """Opening the array with one raw disk entirely omitted (genuinely absent, not merely
    ``--fail``ed-but-present -- see the ``degraded``-fixture test below for that distinction) must
    still read correctly via the surviving mirror copy, byte-exact against a full, all-disks-present
    read of the same range.
    """
    vd_full, fhs_full = _open("clean")
    vd_missing, fhs_missing = _open("clean", disks=(1, 2, 3))
    try:
        assert 0 not in vd_missing.disk_map

        full_data = vd_full.open().read(vd_full.size)
        missing_data = vd_missing.open().read(vd_missing.size)

        assert len(missing_data) == len(full_data)
        assert missing_data == full_data
    finally:
        for fh in fhs_full + fhs_missing:
            fh.close()


def test_missing_disk_read_partial_is_verdict_recovered() -> None:
    """Same missing-disk setup via ``read_partial``: every byte comes back correct (no failures),
    but a real fallback happened, so ``verdict == "recovered"`` with a non-empty ``.recovered``.
    """
    vd, fhs = _open("clean", disks=(1, 2, 3))
    try:
        result = vd.open().read_partial(0, vd.size)

        assert not result.failures
        assert result.recovered
        assert result.verdict == "recovered"
        for r in result.recovered:
            assert 0 <= r.offset <= vd.size - r.length
    finally:
        for fh in fhs:
            fh.close()


def test_degraded_fixture_disk_map_unaffected_by_mdadm_fail() -> None:
    """Documents real, verified behavior of the ``degraded`` fixture (mdadm ``--fail`` on one
    member, captured with all 4 raw disks still present): unlike genuinely omitting a disk (the
    tests above), a ``--fail``ed disk's own on-disk superblock is not rewritten to remove itself --
    it still reports its old ``raid_disk`` role when read offline -- so ``disk_map`` is NOT missing
    any key here, and ``read_partial`` sees nothing to flag: ``verdict == "normal"``. This is a real
    limitation worth stating plainly rather than assuming ``--fail`` looks like a missing disk from
    this package's point of view.
    """
    vd, fhs = _open("degraded")
    try:
        assert sorted(vd.disk_map.keys()) == [0, 1, 2, 3]
        result = vd.open().read_partial(0, vd.size)
        assert result.verdict == "normal"
        assert not result.failures
        assert not result.recovered
    finally:
        for fh in fhs:
            fh.close()


def test_partial_failed_fixture_silent_corruption_not_exposed_by_this_read_path() -> None:
    """Documents real, verified behavior of the ``partial_failed`` fixture (real byte corruption
    injected on disk0, at the specific offset backing one fixture file -- see
    ``c1_mdadm_raid10_native_faults.py``'s own docstring: "silent single-copy corruption with zero
    array awareness"): confirmed directly, comparing this fixture's full decoded array-level bytes
    against the ``clean`` fixture's, that there are ZERO differing bytes anywhere in this specific
    corpus build. This means ``_read_stripe_copy``'s primary-replica selection (see its docstring)
    never happens to choose disk0 as the primary copy for the corrupted region in this build --
    the corruption sits entirely on a mirror copy that a plain read never touches. ``read_partial``
    has no way to detect this (no I/O error is ever raised for silently-wrong-but-present bytes),
    so ``verdict == "normal"`` here is the CORRECT, expected outcome, not a false negative -- this
    test exists to make that limitation explicit rather than leave it undiscovered.
    """
    vd_clean, fhs_clean = _open("clean")
    vd_pf, fhs_pf = _open("partial_failed")
    try:
        clean_data = vd_clean.open().read(vd_clean.size)
        pf_stream = vd_pf.open()
        result = pf_stream.read_partial(0, vd_pf.size)

        assert result.verdict == "normal"
        assert not result.failures
        assert not result.recovered
        assert result.data == clean_data
    finally:
        for fh in fhs_clean + fhs_pf:
            fh.close()
