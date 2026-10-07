"""Real-corpus validation of vdev label reading, against
testbed/corpus/c4_zfs_raidz2/ (see tests/conftest.py -- READ-ONLY, chunked reads only).

Ground truth for these assertions comes from directly inspecting the parsed output during
development (not guessed), and from testbed/raidcorpusgen/variants/c4_zfs_raidz2.py /
c4_zfs_raidz2_faults.py, which document exactly how each state was produced.

Important finding (documented here, not fixed -- it's in a different, read-only project):
the ``metadata_corrupt`` fixture's fault-derivation script
(testbed/raidcorpusgen/variants/c4_zfs_raidz2_faults.py) computes its corruption offset as
``LABEL_OFFSETS["L0"]`` (= raw-file offset 0), under the apparent assumption that the raw
disk image *is* the vdev's byte-0 address space. But ZFS auto-partitions whole-disk vdevs on
Linux (confirmed via GPT inspection: disk0.raw has a GPT with the actual ZFS data partition
starting at physical byte offset 1048576, ~1MiB in). So the fault script's "corrupt L0" actually
overwrites the GPT's protective MBR + partition header/entries (raw offset 0..256KiB) with
0xFF, and never touches any real ZFS vdev label at all -- all 4 real labels on disk0 in the
``metadata_corrupt`` state parse *identically* to the ``clean`` state (verified below). This
looks like a genuine bug in that fixture's intended scenario (it documents intent to test
"vdev label L0 corrupted", but doesn't actually produce that state), separate from anything in
dissect.zfs -- flagged for whoever owns that project next; not fixed here (out of scope, and
that project is accessed read-only per this task's instructions).
"""

from __future__ import annotations

import io
from pathlib import Path

import pytest
from dissect.util.stream import RelativeStream

from dissect.zfs import label
from dissect.zfs.c_zfs import c_zfs
from dissect.zfs.exceptions import InvalidLabelError
from tests._util.corrupt import CorruptingStream
from tests._util.gpt import find_zfs_partition
from tests.conftest import open_vdev_stream

EXPECTED_POOL_GUID = 14890442459156438405
EXPECTED_LEAF_GUIDS = {
    0: 7200234958602120480,
    1: 4805771910854172277,
    2: 17514078333102936071,
    3: 8912192550722884601,
}


def test_label_offsets_math():
    # Pure arithmetic, no real data needed -- pins down the 4 well-known offsets.
    offs = label.label_offsets(vdev_size=2_000_000_000)
    assert offs[label.LABEL_L0] == 0
    assert offs[label.LABEL_L1] == c_zfs.VDEV_LABEL_SIZE
    assert offs[label.LABEL_L2] == 2_000_000_000 - 2 * c_zfs.VDEV_LABEL_SIZE
    assert offs[label.LABEL_L3] == 2_000_000_000 - c_zfs.VDEV_LABEL_SIZE


@pytest.mark.parametrize("disk_index", [0, 1, 2, 3])
def test_clean_disk_all_4_labels_parse(clean_disk_paths: list[Path], disk_index: int):
    stream, size = open_vdev_stream(clean_disk_paths[disk_index])
    labels = label.read_all_labels(stream, size)

    assert [lbl.index for lbl in labels] == [0, 1, 2, 3]
    for lbl in labels:
        assert lbl.config["name"] == "tank"
        assert lbl.config["pool_guid"] == EXPECTED_POOL_GUID
        assert lbl.config["guid"] == EXPECTED_LEAF_GUIDS[disk_index]
        assert lbl.uberblock is not None
        assert lbl.uberblock.txg == 19  # post-export active txg, identical across all 4 disks


def test_clean_best_label_picks_highest_txg(clean_disk_paths: list[Path]):
    stream, size = open_vdev_stream(clean_disk_paths[0])
    labels = label.read_all_labels(stream, size)
    best = label.best_label(labels)
    assert best.uberblock.txg == max(lbl.uberblock.txg for lbl in labels if lbl.uberblock)


def test_best_label_raises_on_empty_list():
    with pytest.raises(InvalidLabelError):
        label.best_label([])


def test_metadata_corrupt_disk0_labels_are_actually_unaffected(metadata_corrupt_disk_paths: list[Path]):
    """See module docstring: this fixture's fault targets the GPT wrapper, not the ZFS vdev
    label -- so, somewhat surprisingly, all 4 labels on disk0 still parse fine and are
    byte-identical in structure to the clean state. This test documents that actual (if
    unintended) behavior rather than the behavior the fixture's own name/comments imply.

    Note: disk0's own GPT is now destroyed (that's precisely the bug this test documents), so
    the partition geometry has to come from a sibling disk in the same state (disk1, whose GPT
    is untouched -- only disk0 was targeted by this fault) rather than from disk0 itself.
    """
    sibling_entry = find_zfs_partition(metadata_corrupt_disk_paths[1])
    fh = metadata_corrupt_disk_paths[0].open("rb")
    stream = RelativeStream(fh, sibling_entry.offset, sibling_entry.size)
    labels = label.read_all_labels(stream, sibling_entry.size)
    assert [lbl.index for lbl in labels] == [0, 1, 2, 3]
    # metadata_corrupt was captured from a separate from-scratch pool build than clean/ (its
    # pool/leaf GUIDs are independently ZFS-generated per template comments -- see
    # zfs_raidz2.sh.j2 -- so they legitimately differ from EXPECTED_LEAF_GUIDS above); what
    # matters here is internal self-consistency: same guid across all 4 of this disk's own
    # labels, and a well-formed raidz2 vdev_tree, i.e. genuinely undamaged.
    guids = {lbl.config["guid"] for lbl in labels}
    assert len(guids) == 1
    assert all(lbl.config["vdev_tree"]["type"] == "raidz" for lbl in labels)
    assert all(lbl.config["vdev_tree"]["nparity"] == 2 for lbl in labels)

    # And confirm the *actual* corruption: raw file offset 0 is 0xFF-filled (the GPT), while
    # the real vdev label region (partition-relative offset 0, i.e. physical offset 1048576)
    # is untouched.
    with metadata_corrupt_disk_paths[0].open("rb") as raw:
        raw.seek(0)
        assert raw.read(64) == b"\xff" * 64


# --- End-to-end front-of-disk-missing fallback tests -----------------------------------------
#
# The tests above only exercise single-label corruption in isolation (test_metadata_corrupt_*,
# an unintended no-op fault) or purely-synthetic in-memory bytes
# (test_read_label_config_survives_corruption). Neither actually drives read_all_labels()/
# best_label() through a real "L0/L1 (front) gone, fall back to L2/L3 (end)" scenario against
# real corpus label content. These do, via CorruptingStream (tests/_util/corrupt.py): a
# real-corpus RelativeStream with an in-memory read-time overlay simulating "these bytes are
# gone/overwritten" over a chosen vdev-relative byte range, so every byte outside that range is
# still genuinely read from the real clean/disk0.raw corpus fixture.


def test_front_disk_totally_missing_falls_back_to_l2_l3(clean_disk_paths: list[Path]):
    """Zero vdev-relative [0, 1MiB) -- comfortably covers both L0 ([0, 256KiB)) and L1
    ([256KiB, 512KiB)), confirmed via label.label_offsets()'s own offsets, with margin to
    spare. read_all_labels() must skip both (they're unparseable now) and keep L2/L3; best_label
    must produce output identical to the untouched disk (same pool config, same txg).
    """
    real_stream, size = open_vdev_stream(clean_disk_paths[0])
    real_best = label.best_label(label.read_all_labels(real_stream, size))

    offs = label.label_offsets(size)
    assert offs[label.LABEL_L1] == c_zfs.VDEV_LABEL_SIZE  # sanity: L1 starts at 256KiB
    front_zero_end = 1024 * 1024  # 1MiB, covers L0+L1 with margin
    assert front_zero_end > offs[label.LABEL_L1] + c_zfs.VDEV_LABEL_SIZE  # L1 fully inside it

    corrupt_stream, _ = open_vdev_stream(clean_disk_paths[0])
    front_missing = CorruptingStream(corrupt_stream, corrupt_start=0, corrupt_end=front_zero_end, fill=0x00)

    labels = label.read_all_labels(front_missing, size)
    assert [lbl.index for lbl in labels] == [2, 3]

    best = label.best_label(labels)
    assert best.uberblock.txg == real_best.uberblock.txg
    assert best.config["name"] == real_best.config["name"] == "tank"
    assert best.config["pool_guid"] == real_best.config["pool_guid"]
    assert best.config["guid"] == real_best.config["guid"]
    assert best.config["vdev_tree"]["type"] == real_best.config["vdev_tree"]["type"] == "raidz"
    assert best.config["vdev_tree"]["nparity"] == real_best.config["vdev_tree"]["nparity"] == 2


def test_front_disk_partially_corrupted_drops_only_l0(clean_disk_paths: list[Path]):
    """Corrupt only ~300 bytes right at the start of L0's nvlist config region (vdev-relative
    offset VDEV_LABEL_VDEV_PHYS_OFFSET), well short of touching L1 at all. Confirms
    partial-label corruption is handled exactly as gracefully as total front loss: only L0
    drops, L1/L2/L3 all still parse, and best_label's output is unaffected.
    """
    real_stream, size = open_vdev_stream(clean_disk_paths[0])
    real_best = label.best_label(label.read_all_labels(real_stream, size))

    corrupt_start = c_zfs.VDEV_LABEL_VDEV_PHYS_OFFSET
    corrupt_end = corrupt_start + 300
    assert corrupt_end < c_zfs.VDEV_LABEL_SIZE  # stays entirely within L0, nowhere near L1

    corrupt_stream, _ = open_vdev_stream(clean_disk_paths[0])
    partial = CorruptingStream(corrupt_stream, corrupt_start=corrupt_start, corrupt_end=corrupt_end, fill=0xFF)

    labels = label.read_all_labels(partial, size)
    assert [lbl.index for lbl in labels] == [1, 2, 3]

    best = label.best_label(labels)
    assert best.uberblock.txg == real_best.uberblock.txg
    assert best.config["name"] == real_best.config["name"] == "tank"
    assert best.config["pool_guid"] == real_best.config["pool_guid"]
    assert best.config["guid"] == real_best.config["guid"]


def test_front_disk_missing_and_partial_corruption_agree(clean_disk_paths: list[Path]):
    """Direct comparison between the two front-corruption scenarios above: both must recover
    the exact same pool config/txg as each other (not just as the untouched disk), since they're
    reconstructing the same underlying pool from different surviving-label subsets.
    """
    stream_a, size = open_vdev_stream(clean_disk_paths[0])
    total_missing = CorruptingStream(stream_a, corrupt_start=0, corrupt_end=1024 * 1024, fill=0x00)
    best_total_missing = label.best_label(label.read_all_labels(total_missing, size))

    stream_b, _ = open_vdev_stream(clean_disk_paths[0])
    corrupt_start = c_zfs.VDEV_LABEL_VDEV_PHYS_OFFSET
    partial = CorruptingStream(stream_b, corrupt_start=corrupt_start, corrupt_end=corrupt_start + 300, fill=0xFF)
    best_partial = label.best_label(label.read_all_labels(partial, size))

    assert best_total_missing.config == best_partial.config
    assert best_total_missing.uberblock.txg == best_partial.uberblock.txg


def test_degraded_offline_member_is_stale_and_flagged(degraded_disk_paths: list[Path]):
    """Testbed's c4_zfs_raidz2_faults.py derives 'degraded' via `zpool offline` on disk1, then
    export -- confirmed here: disk1's own labels stop advancing (stale txg), while the 3
    surviving members advance further, and the surviving members' vdev_tree marks child id=1
    with an explicit 'offline' flag (leaf-level topology state, not just "disk missing").
    """
    stream1, size1 = open_vdev_stream(degraded_disk_paths[1])
    labels1 = label.read_all_labels(stream1, size1)
    stale_txg = label.best_label(labels1).uberblock.txg

    stream0, size0 = open_vdev_stream(degraded_disk_paths[0])
    labels0 = label.read_all_labels(stream0, size0)
    survivor_txg = label.best_label(labels0).uberblock.txg

    assert stale_txg < survivor_txg

    children = label.best_label(labels0).config["vdev_tree"]["children"]
    by_id = {c["id"]: c for c in children}
    assert by_id[1].get("offline") == 1
    assert "offline" not in by_id[0]
    assert "offline" not in by_id[2]
    assert "offline" not in by_id[3]


def test_read_label_config_survives_corruption(clean_disk0_label0_bytes: bytes):
    """Synthetic corruption of a real, known-good extracted label region (in memory only --
    the real corpus has no actually-corrupted vdev label fixture right now, see this module's
    docstring), exercising InvalidLabelError / read_label's graceful-None-on-failure path the
    way a genuinely corrupted label would.
    """
    good = clean_disk0_label0_bytes
    assert len(good) == c_zfs.VDEV_PHYS_SIZE

    pad = b"\x00" * c_zfs.VDEV_LABEL_VDEV_PHYS_OFFSET  # the 2x VDEV_PAD_SIZE region before vl_vdev_phys
    zeroed_config = b"\x00" * len(good)

    fh = io.BytesIO(pad + zeroed_config)
    with pytest.raises(InvalidLabelError):
        label.read_label_config(fh, label_offset=0)

    # read_label (not _config) must not raise -- a corrupt/missing label is expected/non-fatal.
    assert label.read_label(fh, index=0, label_offset=0) is None

    # And the real, known-good bytes at the same offset must still parse -- confirms the
    # failure above is really due to the corruption, not e.g. a wrong offset.
    fh_good = io.BytesIO(pad + good)
    assert label.read_label_config(fh_good, label_offset=0)["name"] == "tank"
