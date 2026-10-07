# References:
# - include/sys/uberblock_impl.h
# - Empirically confirmed against a real RAIDZ2 pool's uberblock ring (32 candidate slots at
#   ashift=12, sparse valid slots with monotonically increasing ub_txg, matching the faketime'd
#   provisioning timestamp) -- see tests/test_uberblock.py.
"""Parsing and selection of ZFS uberblocks.

Each vdev label ends with a ring of uberblocks (``vl_uberblock``). Not every ZFS ever
does a "birth" write to every slot in the ring -- it round-robins and only ever partially
fills it in practice -- so most slots you read back will simply not have the magic set.
The "active" uberblock for a label is the valid slot with the highest transaction group
number (``ub_txg``); the active uberblock for the whole pool is the one with the highest
``ub_txg`` across *all* labels of *all* member vdevs.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import BinaryIO

from dissect.zfs.c_zfs import c_zfs


@dataclass(frozen=True)
class Uberblock:
    """A single decoded uberblock."""

    slot: int
    version: int
    txg: int
    guid_sum: int
    timestamp: int
    checkpoint_txg: int
    raw: bytes

    @classmethod
    def parse(cls, buf: bytes, slot: int = 0) -> Uberblock | None:
        """Parse a single uberblock-sized slot, returning ``None`` if its magic doesn't match.

        Args:
            buf: Exactly (or at least) one uberblock slot's worth of bytes.
            slot: The slot index this buffer came from, kept for diagnostics/debugging.
        """
        if len(buf) < len(c_zfs.uberblock):
            return None

        ub = c_zfs.uberblock(buf)
        if ub.ub_magic != c_zfs.UBERBLOCK_MAGIC:
            return None

        return cls(
            slot=slot,
            version=ub.ub_version,
            txg=ub.ub_txg,
            guid_sum=ub.ub_guid_sum,
            timestamp=ub.ub_timestamp,
            checkpoint_txg=ub.ub_checkpoint_txg,
            raw=bytes(buf[: len(c_zfs.uberblock)]),
        )


def uberblock_shift(ashift: int) -> int:
    """Return the per-slot size (as a bit shift) of the uberblock ring for a given ``ashift``.

    Reference: ``VDEV_UBERBLOCK_SHIFT`` -- ``min(max(ashift, UBERBLOCK_SHIFT), MAX_UBERBLOCK_SHIFT)``.
    """
    return min(max(ashift, c_zfs.UBERBLOCK_SHIFT), c_zfs.MAX_UBERBLOCK_SHIFT)


def iter_uberblocks(ring: bytes, ashift: int) -> list[Uberblock]:
    """Parse every valid uberblock out of a raw ``VDEV_UBERBLOCK_RING``-sized buffer.

    Args:
        ring: The raw 128KiB uberblock ring belonging to a single vdev label.
        ashift: The vdev's ashift, which determines the per-slot size of the ring.
    """
    slot_size = 1 << uberblock_shift(ashift)
    count = len(ring) // slot_size

    uberblocks = []
    for slot in range(count):
        chunk = ring[slot * slot_size : (slot + 1) * slot_size]
        ub = Uberblock.parse(chunk, slot)
        if ub is not None:
            uberblocks.append(ub)
    return uberblocks


def active_uberblock(ring: bytes, ashift: int) -> Uberblock | None:
    """Return the "active" (highest valid ``ub_txg``) uberblock in a label's ring, or ``None``.

    Note: this only picks the highest txg; it does not (yet) verify the embedded uberblock
    checksum, so a torn/partial write to the highest-txg slot could in principle be preferred
    over an older-but-intact one. See the README for this as a known gap.
    """
    candidates = iter_uberblocks(ring, ashift)
    if not candidates:
        return None
    return max(candidates, key=lambda ub: ub.txg)


def read_uberblock_ring(fh: BinaryIO, label_offset: int) -> bytes:
    """Read the raw uberblock ring bytes for the label at ``label_offset`` in ``fh``."""
    fh.seek(label_offset + c_zfs.VDEV_LABEL_UBERBLOCK_OFFSET)
    return fh.read(c_zfs.VDEV_UBERBLOCK_RING)
