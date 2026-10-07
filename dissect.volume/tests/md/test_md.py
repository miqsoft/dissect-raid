from __future__ import annotations

from io import BytesIO
from typing import BinaryIO

import pytest

from dissect.volume.md.md import MD, find_super_block
from dissect.volume.exceptions import RAIDError
from dissect.volume.raid.stream import RAID0Stream, RAID1Stream


@pytest.mark.parametrize(
    ("fixture", "name", "uuid", "level", "size", "num_test_blocks"),
    [
        pytest.param(
            "md_linear",
            "fedora:linear",
            "3657debc-2cb4-6c49-d01c-76653ae532ac",
            -1,
            0x200000,
            512,
            id="linear",
        ),
        pytest.param(
            "md_raid0",
            "fedora:raid0",
            "e6b48b47-f483-6050-6591-94edd9949c0e",
            0,
            0x500000,
            512,
            id="raid0",
        ),
        pytest.param(
            "md_raid1",
            "fedora:raid1",
            "914306a9-ed9f-19b3-c26b-9d1f5a37ddcf",
            1,
            0x200000,
            512,
            id="raid1",
        ),
        pytest.param(
            "md_raid4",
            "fedora:raid4",
            "0baab6c0-a8b6-6d02-1f24-d25cb6fc685c",
            4,
            0x400000,
            512,
            id="raid4",
        ),
        pytest.param(
            "md_raid5",
            "fedora:raid5",
            "04285eaf-4cf2-4b78-dbf9-550e7430ac94",
            5,
            0x400000,
            512,
            id="raid5",
        ),
        pytest.param(
            "md_raid6",
            "fedora:raid6",
            "bc6b1414-2b5d-0dbc-a9fe-6961381d366c",
            6,
            0x400000,
            512,
            id="raid6",
        ),
        pytest.param(
            "md_raid10",
            "fedora:raid10",
            "624a35d7-72a4-01e5-b00e-ec9905cd32e7",
            10,
            0x200000,
            512,
            id="raid10",
        ),
        pytest.param(
            "md_90_raid1",
            None,
            "810dec20-9deb-9b1b-6ae8-99361087e917",
            1,
            0x2F0000,
            512,
            id="90_raid1",
        ),
    ],
)
def test_md_read(
    fixture: str, name: str, uuid: str, level: int, size: int, num_test_blocks: int, request: pytest.FixtureRequest
) -> None:
    md = MD(request.getfixturevalue(fixture))

    conf = md.configurations
    assert len(conf) == 1
    assert len(conf[0].virtual_disks) == 1

    vd = conf[0].virtual_disks[0]
    assert vd.name == name
    assert vd.uuid == uuid
    assert vd.level == level
    assert vd.size == size

    fh = vd.open()
    for i in range(1, num_test_blocks + 1):
        assert fh.read(4096) == i.to_bytes(2, "little") * 2048, f"Failed at block {i}"


def test_md_raid0_zones(md_raid0: list[BinaryIO]) -> None:
    md = MD(md_raid0)

    conf = md.configurations
    assert len(conf) == 1
    assert len(conf[0].virtual_disks) == 1

    vd = conf[0].virtual_disks[0]

    fh = vd.open()

    assert isinstance(fh, RAID0Stream)
    assert len(fh.zones) == 2

    assert fh.zones[0].zone_end == 3145728
    assert fh.zones[0].dev_start == 0
    assert len(fh.zones[0].devices) == 3

    assert fh.zones[1].zone_end == 5242880
    assert fh.zones[1].dev_start == 1048576
    assert len(fh.zones[1].devices) == 2


def test_md_search_sb_none_size() -> None:
    fh = BytesIO()
    fh.size = None

    assert find_super_block(fh) == (None, None, None)


def test_md_raid1_multiple_disks(md_raid1: list[BinaryIO]) -> None:
    md = MD(md_raid1[-1:])

    conf = md.configurations
    vd = conf[0].virtual_disks[0]

    assert vd.level == 1
    assert vd.size == 0x200000

    fh = vd.open()
    for i in range(1, 512 + 1):
        assert fh.read(4096) == i.to_bytes(2, "little") * 2048, f"Failed at block {i}"


@pytest.mark.parametrize(
    ("fixture", "data_disks"),
    [
        pytest.param("md_raid4", 2, id="raid4"),
        pytest.param("md_raid5", 2, id="raid5"),
        pytest.param("md_raid6", 2, id="raid6"),
        pytest.param("md_raid1", 1, id="raid1"),
    ],
)
def test_md_array_size_is_component_size_times_data_disks(
    fixture: str, data_disks: int, request: pytest.FixtureRequest
) -> None:
    """sb.size is per component; a striped-parity array spans (raid_disks - max_degraded) of them."""
    md = MD(request.getfixturevalue(fixture))
    vd = md.configurations[0].virtual_disks[0]
    ref = next(iter(vd.disk_map.values()))[1]
    assert vd.size == ref.component_sectors * 512 * data_disks

    # The whole logical range must be readable, including past the first component's worth.
    fh = vd.open()
    fh.seek(vd.size - 4096)
    assert len(fh.read(4096)) == 4096


def test_md_90_component_size_is_kib(md_90_raid1: list[BinaryIO]) -> None:
    """0.90 sb.size is in KiB, not sectors: the component spans the whole area before the superblock."""
    md = MD(md_90_raid1)
    vd = md.configurations[0].virtual_disks[0]
    for _, disk in vd.disk_map.values():
        assert disk.component_sectors == disk.sb.size * 2
        assert disk.component_sectors <= disk.data_size
    assert vd.size == 3008 * 1024

    fh = vd.open()
    fh.seek(vd.size - 4096)
    assert len(fh.read(4096)) == 4096


class _Flaky:
    """File wrapper whose reads raise OSError when they overlap any physical range in ``bad``."""

    def __init__(self, fh: BinaryIO):
        self.fh = fh
        self.bad: list[tuple[int, int]] = []

    def seek(self, *args) -> int:
        return self.fh.seek(*args)

    def tell(self) -> int:
        return self.fh.tell()

    def read(self, n: int = -1) -> bytes:
        pos = self.fh.tell()
        end = pos + (n if n is not None and n >= 0 else 1 << 62)
        if any(s < end and pos < e for s, e in self.bad):
            raise OSError(f"bad range at {pos:#x}")
        return self.fh.read(n)


def _expected_raid1(size: int) -> bytes:
    return b"".join(i.to_bytes(2, "little") * 2048 for i in range(1, size // 4096 + 1))


@pytest.mark.parametrize("members", [(0, 1), (0,), (1,)], ids=["both", "first", "second"])
def test_md_raid1_read_partial_survivors(md_raid1: list[BinaryIO], members: tuple[int, ...]) -> None:
    md = MD([md_raid1[i] for i in members])
    vd = md.configurations[0].virtual_disks[0]
    fh = vd.open()
    assert isinstance(fh, RAID1Stream)

    res = fh.read_partial(0, vd.size)
    assert res.data == _expected_raid1(vd.size)
    assert res.failures == []
    assert fh.failure_ranges(0, vd.size) == []
    if 0 in vd.disk_map:
        assert res.recovered == []
        assert res.verdict == "normal"
    else:
        # role 0 (the primary copy) is absent: every byte is mirror-copy service, reported as RAID10 does
        assert sum(r.length for r in res.recovered) == vd.size
        assert all("mirror copy on role 1" in r.detail for r in res.recovered)
        assert res.verdict == "recovered"


def test_md_raid1_read_partial_bad_sectors(md_raid1: list[BinaryIO]) -> None:
    fhs = [_Flaky(fh) for fh in md_raid1]
    md = MD(fhs)
    vd = md.configurations[0].virtual_disks[0]
    fh = vd.open()
    expected = _expected_raid1(vd.size)

    def phys(role: int, pos: int) -> int:
        start, disk = vd.disk_map[role]
        return disk.offset + start + pos

    # role 0 unreadable over [64 KiB, 128 KiB): served from role 1, reported as mirror-copy service
    fh.disk_map[0][1].fh.bad = [(phys(0, 0x10000), phys(0, 0x20000))]
    res = fh.read_partial(0, vd.size)
    assert res.data == expected
    assert res.failures == []
    assert [(r.offset, r.length) for r in res.recovered] == [(0x10000, 0x10000)]

    # both copies unreadable over [64 KiB + 1 KiB, 64 KiB + 2 KiB): exactly those two sectors fail,
    # the rest of that 64 KiB unit is still served (from role 1, or sector-wise from either copy)
    fh.disk_map[1][1].fh.bad = [(phys(1, 0x10400), phys(1, 0x10800))]
    res = fh.read_partial(0, vd.size)
    assert [(f.offset, f.length) for f in res.failures] == [(0x10400, 0x400)]
    assert res.data[:0x10400] == expected[:0x10400]
    assert res.data[0x10400:0x10800] == b"\x00" * 0x400
    assert res.data[0x10800:] == expected[0x10800:]
    # the gap prediction reads no member: both members are present, so nothing is predicted
    assert fh.failure_ranges(0, vd.size) == []

    with pytest.raises(RAIDError):
        fh.seek(0x10000)
        fh.read(0x1000)
    # ...which is also an OSError, so a stream stacked on this leg lists it as a failed range
    with pytest.raises(OSError):
        fh.seek(0x10000)
        fh.read(0x1000)
