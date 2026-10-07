"""MD RAID4/5/6 array size = sb.size (per component) x number of DATA members.

sb.size in an md superblock is the used size of each component device. The virtual disk used to
report it as the array size, which truncated every RAID4/5/6 volume to one member's worth. These
tests check the size against references that do not come from the code under test: the member
count arithmetic on the in-repo fixtures, and, where the evaluation corpus is on the machine, the
ext4 superblock of the filesystem that mkfs.ext4 (inside a VM, on the kernel-assembled array)
sized to the whole array device: its block count times block size must equal the array size.
"""

from __future__ import annotations

import os
import gzip
import struct
from io import BytesIO
from pathlib import Path

import pytest

from dissect.volume.md.md import MD

DATA = Path(__file__).resolve().parents[1] / "_data" / "md"
CORPUS = Path(os.environ.get("RAID_CORPUS", "corpus"))


def _open(level: int) -> list[BytesIO]:
    return [BytesIO(gzip.open(p).read()) for p in sorted(DATA.glob(f"md-raid{level}-*.bin.gz"))]


@pytest.mark.parametrize(("level", "n_data"), [(4, 2), (5, 2), (6, 2)])
def test_raid456_size_is_data_members_times_component(level: int, n_data: int) -> None:
    md = MD(_open(level))
    vd = md.configurations[0].virtual_disks[0]
    component = md.configurations[0].physical_disks[0].sb.size * 512
    assert component == 0x200000
    assert vd.size == n_data * component


@pytest.mark.parametrize("level", [4, 5, 6])
def test_raid456_degraded_size_unchanged(level: int) -> None:
    """The size comes from the superblock, not from how many members are present."""
    fhs = _open(level)
    full = MD(fhs).configurations[0].virtual_disks[0].size
    for fh in fhs:
        fh.seek(0)
    one_missing = MD(fhs[1:]).configurations[0].virtual_disks[0].size
    assert one_missing == full


def _ext4_bytes(stream) -> int:
    stream.seek(1024)
    sb = stream.read(1024)
    assert struct.unpack_from("<H", sb, 0x38)[0] == 0xEF53, "no ext4 superblock at offset 1024"
    lo = struct.unpack_from("<I", sb, 0x04)[0]
    hi = struct.unpack_from("<I", sb, 0x150)[0]
    log_bs = struct.unpack_from("<I", sb, 0x18)[0]
    return ((hi << 32) | lo) * (1024 << log_bs)


@pytest.mark.parametrize(
    ("variant", "tier", "n", "survivors"),
    [
        ("c1_mdadm_raid5", "clean", 3, (0, 1, 2)),
        ("c1_mdadm_raid6", "clean", 4, (0, 1, 2, 3)),
        ("c1_mdadm_raid5_6disk", "clean_realistic", 6, (0, 1, 2, 3, 4, 5)),
        ("c1_mdadm_raid6_8disk", "clean_realistic", 8, (0, 1, 2, 3, 4, 5, 6, 7)),
        ("c1_mdadm_raid6_8disk", "clean_realistic", 8, (0, 1, 2)),
    ],
)
def test_corpus_size_equals_ext4_size(variant: str, tier: str, n: int, survivors: tuple) -> None:
    d = CORPUS / variant / tier
    if not all((d / f"disk{i}.raw").exists() for i in range(n)):
        pytest.skip(f"corpus {variant}/{tier} not on this machine")
    fhs = [(d / f"disk{i}.raw").open("rb") for i in range(n)]
    try:
        full = MD(fhs).configurations[0].virtual_disks[0]
        assert _ext4_bytes(full.open()) == full.size
        for fh in fhs:
            fh.seek(0)
        part = MD([fhs[i] for i in survivors]).configurations[0].virtual_disks[0]
        assert part.size == full.size
    finally:
        for fh in fhs:
            fh.close()
