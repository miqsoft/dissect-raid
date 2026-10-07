"""dissect.zfs.mirror against the evaluation corpus's real 2-way mirror pool (c4_zfs_mirror, ashift=12).

Read-only: the corpus images are opened "rb" and only small regions are read. Skipped when the
corpus is not on this machine.
"""

from __future__ import annotations

import os
import io
from pathlib import Path

import pytest
from dissect.util.stream import RelativeStream

from dissect.zfs import label as zfs_label
from dissect.zfs import mirror
from dissect.zfs.blockptr import BlockPointer
from dissect.zfs.c_zfs import c_zfs
from dissect.zfs.uberblock import active_uberblock, read_uberblock_ring
from dissect.zfs.vdev import parse_vdev_tree
from tests._util.gpt import find_zfs_partition

MIRROR_CORPUS = Path(os.environ.get("RAID_CORPUS", "corpus"), "c4_zfs_mirror")
UB_ROOTBP_OFFSET = 40


def _paths(state: str) -> list[Path]:
    paths = [MIRROR_CORPUS / state / f"disk{i}.raw" for i in range(2)]
    if not all(p.is_file() for p in paths):
        pytest.skip(f"mirror corpus not available: {paths}")
    return paths


def _part(path: Path) -> RelativeStream:
    entry = find_zfs_partition(path)
    return RelativeStream(path.open("rb"), entry.offset, entry.size)


def _data_area(path: Path) -> RelativeStream:
    entry = find_zfs_partition(path)
    return RelativeStream(path.open("rb"), entry.offset + c_zfs.VDEV_LABEL_START_SIZE, entry.size)


class _Overlay(io.RawIOBase):
    """Read-only view of ``inner`` with ``[start, end)`` replaced by 0xA5 bytes."""

    def __init__(self, inner, start: int, end: int):
        self.inner, self.start, self.end, self.pos = inner, start, end, 0

    def seek(self, pos: int, whence: int = 0) -> int:
        self.pos = pos
        return pos

    def read(self, n: int) -> bytes:
        self.inner.seek(self.pos)
        buf = bytearray(self.inner.read(n))
        for i in range(max(self.pos, self.start), min(self.pos + len(buf), self.end)):
            buf[i - self.pos] = 0xA5
        self.pos += len(buf)
        return bytes(buf)


@pytest.fixture(scope="module")
def clean_mirror():
    paths = _paths("clean")
    config = zfs_label.read_label_config(_part(paths[0]), 0)
    top = parse_vdev_tree(config["vdev_tree"])
    ub = active_uberblock(read_uberblock_ring(_part(paths[0]), 0), top.ashift)
    rootbp = BlockPointer.parse(ub.raw[UB_ROOTBP_OFFSET : UB_ROOTBP_OFFSET + 128])
    return paths, top, rootbp


def test_mirror_vdev_tree_has_no_nparity_but_mirror_info(clean_mirror) -> None:
    _paths_, top, _ = clean_mirror
    assert top.vdev_type == "mirror"
    assert "nparity" not in top.raw
    assert top.raidz_info is None
    assert top.mirror_info.nchildren == 2
    assert top.mirror_info.tolerance == 1


@pytest.mark.parametrize("held", [(0, 1), (0,), (1,)], ids=["both", "child0", "child1"])
def test_rootbp_verified_from_any_child(clean_mirror, held) -> None:
    paths, top, rootbp = clean_mirror
    children = {i: _data_area(paths[i]) for i in held}
    res = mirror.read_block(rootbp, children, top.ashift, 2)
    assert res.checksum_ok is True
    assert res.devidx == held[0]
    assert len(res.data) == rootbp.psize
    assert res.rejected == []


def test_damaged_child_is_skipped_not_served(clean_mirror) -> None:
    paths, top, rootbp = clean_mirror
    dva = rootbp.dvas[0]
    bad0 = _Overlay(_data_area(paths[0]), dva.offset, dva.offset + rootbp.psize)
    res = mirror.read_block(rootbp, {0: bad0, 1: _data_area(paths[1])}, top.ashift, 2)
    assert res.checksum_ok is True
    assert (res.dva_index, res.devidx) == (0, 1)
    assert len(res.rejected) == 1 and "child 0" in res.rejected[0]


def test_every_copy_damaged_is_refused(clean_mirror) -> None:
    paths, top, rootbp = clean_mirror
    children = {}
    for i in range(2):
        fh = _data_area(paths[i])
        for dva in rootbp.dvas:
            fh = _Overlay(fh, dva.offset, dva.offset + rootbp.psize)
        children[i] = fh
    res = mirror.read_block(rootbp, children, top.ashift, 2)
    assert res.data is None
    assert res.checksum_ok is False
    assert len(res.rejected) == 2 * len(rootbp.dvas)


def test_no_child_held_names_every_copy_missing(clean_mirror) -> None:
    _paths_, top, rootbp = clean_mirror
    res = mirror.read_block(rootbp, {}, top.ashift, 2)
    assert res.data is None
    assert res.checksum_ok is None
    assert len(res.missing) == 2 * len(rootbp.dvas)
