"""End-to-end validation of dissect.snapraid against the evaluation corpus's real c5_snapraid variant
(states captured by the corpus's deletion_scenarios.py: clean, deleted_unsynced, deleted_synced).

This is the actual capability this package exists for: detect a file the content file still
names but that is missing from its live data disk (the pre-sync staleness window), and recover
its exact bytes from the parity file plus the other data disks -- entirely offline, without
running SnapRAID itself or booting a VM.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

from dissect.snapraid.array import SnapraidArray
from tests.conftest import FIXTURE_SHA256, build_array, disk_images_for, parse_content


def test_clean_state_has_no_stale_files() -> None:
    with build_array("clean") as arr:
        assert arr.stale_files() == []


def test_recover_file_partial_short_circuits_direct_read_for_a_live_file() -> None:
    """The proof the direct-read short-circuit is real, not just byte-compatible with the XOR
    path: on ``clean``, ``d2:fixture_2.txt`` is genuinely live (never touched by any staleness
    scenario), so ``recover_file_partial`` must recover it WITHOUT ever needing the parity image
    at all. Constructing the array with a bogus, nonexistent ``parity_image`` path and confirming
    recovery still succeeds means that if the short-circuit ever regressed (e.g. ``_parity_file()``
    got hoisted back above the loop), this test would fail loudly with a
    RecoveryError/FileNotFoundError from the bogus path -- not a silent wrong-bytes assertion.
    """
    images = disk_images_for("clean")
    cf = parse_content(images["d0"])
    arr = SnapraidArray(content=cf, disk_images=images, parity_image=Path("/nonexistent/no-such-parity.raw"))
    try:
        target_disk, target_path = "d2", "fixture_2.txt"
        target = arr.content.get_file(target_disk, target_path)
        assert target is not None

        partial = arr.recover_file_partial(target_disk, target_path)

        assert partial.failures == []
        assert partial.outcome == "normal"
        assert partial.recovered
        assert all(r.source == "direct" for r in partial.recovered)

        direct_bytes = arr._source(target_disk).open_file(target_path).read()
        assert partial.data == direct_bytes
    finally:
        arr.close()


def test_recover_file_partial_deleted_unsynced_is_verdict_recovered() -> None:
    """``d0:fixture_0.bin`` is genuinely missing from d0's live disk in ``deleted_unsynced`` (the
    pre-sync staleness window this package targets) -- the direct-read short-circuit must fail for
    it, falling back to XOR reconstruction, with `verdict == "recovered"` and its one block tagged
    ``"reconstructed"``.
    """
    with build_array("deleted_unsynced") as arr:
        target_disk, target_path = "d0", "fixture_0.bin"
        target = arr.content.get_file(target_disk, target_path)
        assert len(target.blocks) == 1

        partial = arr.recover_file_partial(target_disk, target_path)

        assert partial.failures == []
        assert partial.outcome == "recovered"
        assert len(partial.recovered) == 1
        assert partial.recovered[0].source == "reconstructed"
        assert hashlib.sha256(partial.data).hexdigest() == FIXTURE_SHA256["fixture_0.bin"]


def test_deleted_unsynced_detects_staleness() -> None:
    """fixture_0.bin was deleted from disk0 but SnapRAID was never re-synced (the corpus's
    ``snapraid_delete_no_sync``) -- the content file still fully describes it.
    """
    with build_array("deleted_unsynced") as arr:
        stale = arr.stale_files()
        stale_names = {(arr.content.disks[f.disk_index].name, f.path) for f in stale}
        assert stale_names == {("d0", "fixture_0.bin")}


def test_deleted_unsynced_recovers_exact_bytes_from_parity() -> None:
    """The headline capability: reconstruct the missing file's bytes by XORing the parity file
    against the other data disks' live blocks at the same recorded positions, and confirm the
    result is byte-for-byte identical to the file that actually existed (verified against the
    corpus's own provisioning-time ground-truth SHA-256 -- not against SnapRAID's own per-block
    hash, which this package does not implement, see README).
    """
    with build_array("deleted_unsynced") as arr:
        recovered = arr.recover_file("d0", "fixture_0.bin")
        assert hashlib.sha256(recovered).hexdigest() == FIXTURE_SHA256["fixture_0.bin"]


def test_deleted_synced_closes_the_staleness_window() -> None:
    """The deletion experiment's finding, reproduced from the parser's own point of view: once SnapRAID actually
    ran `snapraid --force-empty sync` after the deletion, the content file no longer names
    fixture_1.bin at all (not merely "present but marked deleted") -- there is nothing left for
    this package's staleness detector to find, exactly mirroring `snapraid fix -d d1` itself
    reporting "Nothing to do" in the real deletion experiment. Recovery through this package's
    content-file-driven path is correctly unavailable; only raw byte-carving (out of this
    package's scope -- see the evaluation harness's own faults.find_offset) still works.
    """
    with build_array("deleted_synced") as arr:
        assert arr.content.get_file("d1", "fixture_1.bin") is None
        stale = arr.stale_files()
        assert stale == []


def test_deleted_synced_other_files_are_unaffected() -> None:
    with build_array("deleted_synced") as arr:
        assert arr.content.get_file("d0", "fixture_0.bin") is not None
        assert arr.content.get_file("d2", "fixture_2.txt") is not None


def test_recover_file_partial_matches_recover_file_on_the_working_case() -> None:
    """Additive-path regression check: on the exact case ``recover_file`` already handles
    correctly, ``recover_file_partial`` must return the same bytes with zero failures.
    """
    with build_array("deleted_unsynced") as arr:
        recovered = arr.recover_file("d0", "fixture_0.bin")
        partial = arr.recover_file_partial("d0", "fixture_0.bin")
        assert partial.data == recovered
        assert partial.failures == []


def test_recover_file_partial_zero_fills_and_flags_only_the_broken_block(monkeypatch: pytest.MonkeyPatch) -> None:
    """The literal partial-recovery claim: a target file spanning multiple blocks, where
    reconstructing one specific block fails (one other disk's live read raises), must still
    come back with every other block byte-correct and exactly that one block zero-filled and
    named in ``failures`` -- not the whole call failing and discarding every block already
    recovered. Uses ``clean_dense``'s ``filler_medium_*_1.bin`` triplet (2 blocks each, at
    shared parity-row positions across d0/d1/d2) since ``deleted_unsynced``'s own fixtures are
    each exactly 1 block -- too small to demonstrate "some blocks ok, one block not" at all.
    Contrasts directly against ``recover_file``, which still raises and returns nothing for the
    identical broken setup.

    ``clean_dense``'s target is fully live on its own disk (d0) -- ``recover_file_partial``'s
    direct-read short-circuit would otherwise recover both blocks straight from d0 without ever
    touching parity/d1 at all, making the d1-breaks-one-block setup below dead code. A second
    monkeypatch forces d0's own direct read of the target to fail too (simulating a bad sector on
    an otherwise-present, non-stale disk), pushing both blocks into the XOR-fallback path where
    the original d1-breaks-one-block scenario is meaningful again.
    """
    with build_array("clean_dense") as arr:
        target_disk, target_path = "d0", "filler_medium_d0_1.bin"
        target = arr.content.get_file(target_disk, target_path)
        assert len(target.blocks) == 2
        broken_position = target.blocks[1].position
        healthy_position = target.blocks[0].position

        d0_source = arr._source("d0")

        def failing_direct_read(path: str, block_idx: int, block_size: int, file_size: int) -> bytes:
            raise OSError(f"simulated bad sector reading {path} block {block_idx} on d0 itself")

        monkeypatch.setattr(d0_source, "read_block", failing_direct_read)
        # Per-sector rebuild: recover_file_partial re-reads a block that does not come back
        # whole through read_block_ranges (per sector); the simulated bad sectors must fail that read too
        monkeypatch.setattr(d0_source, "read_block_ranges",
                            lambda path, block_idx, *a, **k: failing_direct_read(path, block_idx, 0, 0))

        d1_source = arr._source("d1")
        original_read_block = d1_source.read_block

        def flaky_read_block(path: str, block_idx: int, block_size: int, file_size: int) -> bytes:
            if path == "filler_medium_d1_1.bin" and block_idx == 1:
                raise OSError(f"simulated bad sector reading {path} block {block_idx}")
            return original_read_block(path, block_idx, block_size, file_size)

        monkeypatch.setattr(d1_source, "read_block", flaky_read_block)
        original_ranges = d1_source.read_block_ranges

        def flaky_read_block_ranges(path: str, block_idx: int, block_size: int, file_size: int, granule: int = 512):
            if path == "filler_medium_d1_1.bin" and block_idx == 1:
                raise OSError(f"simulated bad sector reading {path} block {block_idx}")
            return original_ranges(path, block_idx, block_size, file_size, granule)

        monkeypatch.setattr(d1_source, "read_block_ranges", flaky_read_block_ranges)

        partial = arr.recover_file_partial(target_disk, target_path)
        block_size = arr.content.block_size

        good_region = partial.data[:block_size]
        assert good_region != b"\x00" * block_size

        bad_region = partial.data[block_size:]
        assert bad_region == b"\x00" * (target.size - block_size)

        assert len(partial.failures) == 1
        assert partial.failures[0].position == broken_position

        # d0's own direct read was forced to fail, so the healthy block must have been
        # XOR-reconstructed, NOT read directly -- and the overall verdict reflects the failure.
        healthy_recovered = next(r for r in partial.recovered if r.position == healthy_position)
        assert healthy_recovered.source == "reconstructed"
        assert partial.outcome == "partial"

        with pytest.raises(OSError, match="simulated bad sector"):
            arr.recover_file(target_disk, target_path)


# Past the limit on the real clean state (the evaluation harness's SnapRAID parity-tail check):
# surviving data disks (parity always survives) -> {disk: (lo, end) rebuilt, or None}
_TAIL_CHECK = {
    ("d2",): {"d0": None, "d1": (65536, 131072)},
    ("d1",): {"d0": (4096, 65536), "d2": None},
    ("d0",): {"d1": (4096, 131072), "d2": None},
    (): {"d0": None, "d1": (65536, 131072), "d2": None},
}


def test_clean_past_the_limit_parity_rebuilds_319488_bytes_byte_exact() -> None:
    from dissect.snapraid.array import DiskSource
    from tests.conftest import parity_image_for

    images = disk_images_for("clean")
    cf = parse_content(images["d0"])
    truth = {}
    for disk, path in (("d0", "fixture_0.bin"), ("d1", "fixture_1.bin"), ("d2", "fixture_2.txt")):
        src = DiskSource(images[disk])
        try:
            truth[disk] = (path, src.open_file(path).read())
        finally:
            src.close()
    total = 0
    for survivors, targets in _TAIL_CHECK.items():
        arr = SnapraidArray(content=cf, disk_images={d: images[d] for d in survivors},
                            parity_image=parity_image_for("clean"))
        try:
            for disk, span in targets.items():
                path, t = truth[disk]
                res = arr.recover_file_partial(disk, path)
                if span is None:
                    assert res.recovered == []
                    assert res.data == b"\x00" * len(t)
                    continue
                lo, end = span
                (rec,) = res.recovered
                assert (rec.source, rec.start, rec.end, rec.verified) == ("reconstructed_partial", lo, end, None)
                assert res.data[lo:end] == t[lo:end]
                assert res.data[:lo] == b"\x00" * lo
                total += end - lo
        finally:
            arr.close()
    assert total == 319488
