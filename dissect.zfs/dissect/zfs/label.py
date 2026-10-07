# References:
# - include/sys/vdev_impl.h (label offsets/geometry)
# - Empirically confirmed against a real RAIDZ2 pool: all 4 labels present, identical
#   config nvlist content, matching the pool built by
#   the evaluation corpus's c4_zfs_raidz2 variant (see tests/test_label.py).
"""Locating and parsing ZFS vdev labels.

A ZFS leaf vdev (in dissect.zfs's current scope: a single partition/member disk handed to
us by the caller, already stripped of any surrounding partition table -- see the README for
why partition parsing is explicitly out of scope here) has 4 label copies: L0 and L1 near the
start, L2 and L3 near the end. Each is a self-contained 256KiB region containing a packed
nvlist describing the pool/vdev configuration, plus a ring of uberblocks.

This module does not (yet) verify the nvlist region's embedded checksum (a
``zio_block_tail_t``/fletcher-4 checksum) -- see the README's "known gaps" section.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import BinaryIO

from dissect.zfs import nvlist
from dissect.zfs.c_zfs import c_zfs
from dissect.zfs.exceptions import InvalidLabelError
from dissect.zfs.uberblock import Uberblock, active_uberblock, read_uberblock_ring

#: Label index -> byte offset, relative to the start of the *vdev* (not the raw disk --
#: if the disk has a partition table, the caller must hand us a stream over the ZFS partition
#: only, e.g. via ``dissect.volume``). ``vdev_size`` is the usable size of that vdev/partition.
LABEL_L0 = 0
LABEL_L1 = 1
LABEL_L2 = 2
LABEL_L3 = 3


def label_offsets(vdev_size: int) -> dict[int, int]:
    """Return the 4 well-known byte offsets of the vdev labels for a vdev of ``vdev_size`` bytes."""
    return {
        LABEL_L0: 0,
        LABEL_L1: c_zfs.VDEV_LABEL_SIZE,
        LABEL_L2: vdev_size - c_zfs.VDEV_LABEL_END_SIZE,
        LABEL_L3: vdev_size - c_zfs.VDEV_LABEL_SIZE,
    }


@dataclass
class Label:
    """A single, successfully parsed vdev label."""

    index: int
    offset: int
    config: dict
    uberblock: Uberblock | None


def read_label_config(fh: BinaryIO, label_offset: int) -> dict:
    """Read and decode just the nvlist config region of the label at ``label_offset``.

    Raises:
        InvalidLabelError: If the region doesn't contain a decodable nvlist (e.g. it was
            zeroed out or overwritten -- this is expected/normal for a corrupted label).
    """
    fh.seek(label_offset + c_zfs.VDEV_LABEL_VDEV_PHYS_OFFSET)
    buf = fh.read(c_zfs.VDEV_PHYS_SIZE)

    try:
        return nvlist.loads(buf)
    except Exception as e:
        raise InvalidLabelError(f"Label at offset {label_offset:#x} has no valid config nvlist: {e}") from e


def read_label(fh: BinaryIO, index: int, label_offset: int) -> Label | None:
    """Read and parse a full label (config + active uberblock) at ``label_offset``.

    Returns ``None`` instead of raising if the label's config nvlist can't be parsed at all,
    since a missing/corrupt label is an expected, non-fatal condition in forensic contexts
    (that's the whole point of RAIDZ redundancy) -- callers should keep going with the other
    3 labels rather than aborting.
    """
    try:
        config = read_label_config(fh, label_offset)
    except InvalidLabelError:
        return None

    vdev_tree = config.get("vdev_tree", {})
    ashift = vdev_tree.get("ashift", 9)  # 9 (512 byte sectors) is ZFS's historical default.

    ring = read_uberblock_ring(fh, label_offset)
    ub = active_uberblock(ring, ashift)

    return Label(index=index, offset=label_offset, config=config, uberblock=ub)


def read_all_labels(fh: BinaryIO, vdev_size: int) -> list[Label]:
    """Read all 4 labels of a vdev, skipping (not raising for) any that fail to parse.

    Args:
        fh: A file-like object over exactly the vdev's data (see module docstring).
        vdev_size: The size of the vdev in bytes.
    """
    labels = []
    for index, offset in label_offsets(vdev_size).items():
        label = read_label(fh, index, offset)
        if label is not None:
            labels.append(label)
    return labels


def best_label(labels: list[Label]) -> Label:
    """Pick the "best" label out of a disk's (up to 4) parsed labels: the one whose active
    uberblock has the highest ``ub_txg``, falling back to the first label with *any* config if
    none of them had a decodable uberblock ring at all.
    """
    if not labels:
        raise InvalidLabelError("No valid vdev labels found")

    with_ub = [label for label in labels if label.uberblock is not None]
    if with_ub:
        return max(with_ub, key=lambda label: label.uberblock.txg)

    return labels[0]
