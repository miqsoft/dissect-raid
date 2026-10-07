"""Uberblock parsing: synthetic vectors first, then real-corpus cross-checks."""

from __future__ import annotations

from pathlib import Path

from dissect.zfs import uberblock
from dissect.zfs.c_zfs import c_zfs
from tests.conftest import open_vdev_stream


def _build_uberblock(
    txg: int,
    guid_sum: int = 0,
    timestamp: int = 0,
    version: int = 5000,
    checkpoint_txg: int = 0,
    magic: int = c_zfs.UBERBLOCK_MAGIC,
) -> bytes:
    ub = c_zfs.uberblock(
        ub_magic=magic,
        ub_version=version,
        ub_txg=txg,
        ub_guid_sum=guid_sum,
        ub_timestamp=timestamp,
        ub_rootbp=b"\x00" * 128,
        ub_software_version=0,
        ub_mmp_magic=0,
        ub_mmp_delay=0,
        ub_mmp_config=0,
        ub_checkpoint_txg=checkpoint_txg,
        ub_raidz_reflow_info=0,
    )
    return ub.dumps()


def test_parse_valid_uberblock():
    buf = _build_uberblock(txg=42, guid_sum=123, timestamp=999)
    ub = uberblock.Uberblock.parse(buf, slot=3)
    assert ub is not None
    assert ub.slot == 3
    assert ub.txg == 42
    assert ub.guid_sum == 123
    assert ub.timestamp == 999


def test_parse_rejects_bad_magic():
    buf = _build_uberblock(txg=1, magic=0x12345678)
    assert uberblock.Uberblock.parse(buf) is None


def test_parse_rejects_too_short_buffer():
    assert uberblock.Uberblock.parse(b"\x00" * 4) is None


def test_uberblock_shift_bounds():
    assert uberblock.uberblock_shift(9) == c_zfs.UBERBLOCK_SHIFT  # clamped up to the minimum
    assert uberblock.uberblock_shift(12) == 12
    assert uberblock.uberblock_shift(20) == c_zfs.MAX_UBERBLOCK_SHIFT  # clamped down to the max


def test_iter_uberblocks_sparse_ring():
    """A real uberblock ring is mostly-empty slots (ZFS round-robins, doesn't fill every
    slot) -- build one by hand with 2 valid slots out of many, at ashift=12 (4KiB slots, per
    this project's real corpus).
    """
    ashift = 12
    slot_size = 1 << uberblock.uberblock_shift(ashift)
    ring = bytearray(c_zfs.VDEV_UBERBLOCK_RING)

    slot5 = _build_uberblock(txg=100)
    slot9 = _build_uberblock(txg=250)
    ring[5 * slot_size : 5 * slot_size + len(slot5)] = slot5
    ring[9 * slot_size : 9 * slot_size + len(slot9)] = slot9

    found = uberblock.iter_uberblocks(bytes(ring), ashift)
    assert {(u.slot, u.txg) for u in found} == {(5, 100), (9, 250)}

    active = uberblock.active_uberblock(bytes(ring), ashift)
    assert active.txg == 250
    assert active.slot == 9


def test_active_uberblock_empty_ring_is_none():
    ring = bytes(c_zfs.VDEV_UBERBLOCK_RING)
    assert uberblock.active_uberblock(ring, ashift=12) is None


def test_real_corpus_uberblock_ring(clean_disk_paths: list[Path]):
    """Cross-check against a real label's uberblock ring: ashift=12 (confirmed via
    test_label.py against the same corpus), so the ring must be sliced in 4KiB slots, and the
    active uberblock's txg must be 19, matching the config-nvlist-level 'txg' field asserted
    in test_label.py (both come from the same on-disk label, so they must agree).
    """
    stream, _size = open_vdev_stream(clean_disk_paths[0])
    ring = uberblock.read_uberblock_ring(stream, label_offset=0)
    assert len(ring) == c_zfs.VDEV_UBERBLOCK_RING

    found = uberblock.iter_uberblocks(ring, ashift=12)
    assert len(found) > 0
    assert all(u.version == 5000 for u in found)

    active = uberblock.active_uberblock(ring, ashift=12)
    assert active.txg == 19
