"""A member older than its set (lower superblock ``events``) is never served as current data.

The fixtures are real mdadm members. A "stale" member is made from one of them by lowering the
``events`` counter in its v1.x superblock (bytes, not a parsed attribute) and overwriting its data
area with a marker, so every byte it could contribute is recognisable. The reference is the same
set read with every member up to date; it does not come from the code path under test.

mdadm's rule (Assemble.c, assemble path): a member is up to date iff
``events + 1 >= events of the most recent member``; the most recent copy fills each role.
"""

from __future__ import annotations

import gzip
import struct
from io import BytesIO
from pathlib import Path

import pytest

from dissect.volume.exceptions import RAIDError
from dissect.volume.md.md import MD, MDPhysicalDisk, find_super_block

DATA = Path(__file__).resolve().parents[1] / "_data" / "md"
MARK = b"STALE!!!"
EVENTS_OFFSET_V1 = 200  # mdp_superblock_1.events (u64 LE)
LEVELS = {1: 2, 5: 3, 6: 4}


def _raw(level: int) -> list[bytes]:
    paths = sorted(DATA.glob(f"md-raid{level}-*.bin.gz"))
    assert len(paths) == LEVELS[level]
    return [gzip.open(p).read() for p in paths]


def _stale(raw: bytes, events: int) -> bytes:
    """A copy of ``raw`` whose superblock says ``events`` and whose data area holds only MARK."""
    buf = bytearray(raw)
    sb_sector, major, _ = find_super_block(BytesIO(raw))
    assert major == 1
    struct.pack_into("<Q", buf, sb_sector * 512 + EVENTS_OFFSET_V1, events)
    disk = MDPhysicalDisk(BytesIO(raw))
    start, length = disk.data_offset * 512, disk.data_size * 512
    buf[start : start + length] = (MARK * (length // len(MARK) + 1))[:length]
    return bytes(buf)


def _events(raw: bytes) -> int:
    return MDPhysicalDisk(BytesIO(raw)).events


def _volume(fhs: list[bytes], **kwargs):
    md = MD([BytesIO(b) for b in fhs], **kwargs)
    assert len(md.configurations) == 1
    return md.configurations[0].virtual_disks[0]


def _reference(level: int) -> bytes:
    vd = _volume(_raw(level))
    return vd.open().read(vd.size)


def _check_outside(data: bytes, ref: bytes, ranges, base: int = 0) -> None:
    """Every byte of ``data`` outside ``ranges`` equals the reference."""
    inside = bytearray(len(data))
    for r in ranges:
        inside[r.offset - base : r.offset - base + r.length] = b"\x01" * r.length
    for i in range(0, len(data), 4096):
        blk = slice(i, i + 4096)
        if not any(inside[blk]):
            assert data[blk] == ref[blk], f"byte block at {i:#x} differs from the up-to-date reference"


@pytest.mark.parametrize("level", [1, 5, 6])
def test_stale_member_within_tolerance_is_rebuilt_not_served(level: int) -> None:
    raw = _raw(level)
    ref = _reference(level)
    newest = _events(raw[1])
    members = [_stale(raw[0], newest - 4), *raw[1:]]

    vd = _volume(members)
    stream = vd.open()
    data = stream.read(vd.size)

    assert MARK not in data
    assert data == ref
    assert [(m.raid_disk, m.reason, m.served) for m in vd.excluded_members] == [
        (0, f"stale_member(events {newest - 4} < {newest})", False)
    ]
    assert stream.excluded_members == vd.excluded_members


def test_raid6_two_stale_members_within_tolerance() -> None:
    raw = _raw(6)
    ref = _reference(6)
    newest = _events(raw[2])
    members = [_stale(raw[0], newest - 3), _stale(raw[1], newest - 7), raw[2], raw[3]]

    vd = _volume(members)
    data = vd.open().read(vd.size)

    assert MARK not in data
    assert data == ref
    assert sorted((m.raid_disk, m.reason) for m in vd.excluded_members) == [
        (0, f"stale_member(events {newest - 3} < {newest})"),
        (1, f"stale_member(events {newest - 7} < {newest})"),
    ]


@pytest.mark.parametrize("level", [1, 5, 6])
def test_event_margin_of_one_is_up_to_date(level: int) -> None:
    """mdadm (and the kernel) accept a member exactly one event behind: it stays in service."""
    raw = _raw(level)
    newest = _events(raw[1])
    buf = bytearray(raw[0])
    sb_sector, _, _ = find_super_block(BytesIO(raw[0]))
    struct.pack_into("<Q", buf, sb_sector * 512 + EVENTS_OFFSET_V1, newest - 1)

    vd = _volume([bytes(buf), *raw[1:]])

    assert vd.excluded_members == []
    assert 0 in vd.disk_map
    assert vd.open().read(vd.size) == _reference(level)


@pytest.mark.parametrize(
    ("level", "present"),
    [
        pytest.param(5, {0: 4, 1: None}, id="raid5-stale0-fresh1-role2-absent"),
        pytest.param(6, {0: 3, 1: 5, 2: None}, id="raid6-stale0-stale1-fresh2-role3-absent"),
    ],
)
def test_past_tolerance_stale_ranges_only_as_failures(level: int, present: dict) -> None:
    raw = _raw(level)
    ref = _reference(level)
    newest = max(_events(r) for r in raw)
    members = [_stale(raw[i], newest - lag) if lag else raw[i] for i, lag in present.items()]

    vd = _volume(members)
    stream = vd.open()
    res = stream.read_partial(0, vd.size)

    assert MARK not in res.data
    assert res.failures
    assert all("stale_member(events " in f.reason for f in res.failures)
    _check_outside(res.data, ref, res.failures)
    # the failure list names a stale member directly wherever its role holds the data
    assert any(f.reason.startswith(f"stale_member(events {newest - present[0]} < {newest})") for f in res.failures)
    assert all("stale_member(events " in f.reason for f in stream.failure_ranges())
    assert stream.stale_ranges() == []
    with pytest.raises(RAIDError, match=r"stale_member\(events "):
        stream.read(vd.size)


@pytest.mark.parametrize(
    ("level", "present", "readmitted"),
    [
        pytest.param(5, {0: 4, 1: None}, [0], id="raid5"),
        pytest.param(6, {0: 3, 1: 5, 2: None}, [0], id="raid6-newest-stale-first"),
    ],
)
def test_allow_stale_serves_stale_data_marked(level: int, present: dict, readmitted: list) -> None:
    raw = _raw(level)
    ref = _reference(level)
    newest = max(_events(r) for r in raw)
    members = [_stale(raw[i], newest - lag) if lag else raw[i] for i, lag in present.items()]

    vd = _volume(members, allow_stale=True)
    stream = vd.open()
    res = stream.read_partial(0, vd.size)

    assert sorted(m.raid_disk for m in vd.excluded_members if m.served) == readmitted
    for m in vd.excluded_members:
        assert m.reason.startswith("stale_member_served(events " if m.served else "stale_member(events ")
    assert res.failures == []
    assert res.outcome == "stale_served"
    with pytest.warns(DeprecationWarning, match="use .outcome"):  # the deprecated alias follows the override
        assert res.verdict == "stale_served"
    assert res.stale
    assert all("stale_member_served(events " in r.reason for r in res.stale)
    assert MARK in res.data  # the stale bytes really are served ...
    _check_outside(res.data, ref, res.stale)  # ... and only inside the marked ranges
    assert stream.stale_ranges() == res.stale


def test_allow_stale_within_tolerance_serves_nothing_stale() -> None:
    raw = _raw(5)
    newest = _events(raw[1])
    vd = _volume([_stale(raw[0], newest - 4), raw[1], raw[2]], allow_stale=True)
    stream = vd.open()

    assert [m.served for m in vd.excluded_members] == [False]
    assert stream.read(vd.size) == _reference(5)
    assert stream.stale_ranges() == []


@pytest.mark.parametrize("stale_first", [True, False])
def test_duplicate_role_newest_copy_wins_in_either_order(stale_first: bool) -> None:
    raw = _raw(5)
    newest = _events(raw[1])
    stale0 = _stale(raw[0], newest - 4)
    members = [stale0, raw[1], raw[2], raw[0]] if stale_first else [raw[0], raw[1], raw[2], stale0]

    vd = _volume(members)

    assert vd.open().read(vd.size) == _reference(5)
    assert [(m.raid_disk, m.reason) for m in vd.excluded_members] == [
        (0, f"superseded_duplicate(events {newest - 4} <= {newest})")
    ]


def test_lone_mirror_member_cannot_be_judged() -> None:
    """With no up-to-date peer present there is nothing to compare against (as for mdadm)."""
    raw = _raw(1)
    vd = _volume([_stale(raw[0], _events(raw[1]) - 4)])

    assert vd.excluded_members == []
    assert list(vd.disk_map) == [0]
