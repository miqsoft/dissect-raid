"""ChunkStream.add on a 4-device RAID10 chunk item with missing devices.

Earlier versions refused a RAID10 chunk with more than one missing device at add time (whole open fails)
unless allow_missing_beyond_tolerance was set. The reader now admits it: the per-mirror-group check is at read
time, where a group that lost every copy is a listed failure and every other group is served.
"""

from __future__ import annotations

import io
from types import SimpleNamespace

import pytest

from dissect.btrfs.c_btrfs import BTRFS_BLOCK_GROUP
from dissect.btrfs.exceptions import Error
from dissect.btrfs.stream import ChunkStream

STRIPE_LEN = 0x10000


def _item(profile: BTRFS_BLOCK_GROUP, num_stripes: int, sub_stripes: int) -> SimpleNamespace:
    stripes = [SimpleNamespace(devid=i + 1, offset=0, dev_uuid=bytes([i + 1]) * 16) for i in range(num_stripes)]
    return SimpleNamespace(
        length=num_stripes * STRIPE_LEN, stripe_len=STRIPE_LEN, type=profile | BTRFS_BLOCK_GROUP.DATA,
        num_stripes=num_stripes, sub_stripes=sub_stripes, stripe=stripes,
    )


def _stream(present: set[int], allow: bool = False) -> ChunkStream:
    fs = SimpleNamespace(devices={d: io.BytesIO(bytes(STRIPE_LEN)) for d in present},
                         allow_missing_beyond_tolerance=allow)
    return ChunkStream(fs)


@pytest.mark.parametrize("present", [{2, 4}, {1, 3}, {2, 3}, {1, 4}])
def test_raid10_two_missing_in_different_groups_is_admitted(present: set[int]) -> None:
    s = _stream(present)
    s.add(0, _item(BTRFS_BLOCK_GROUP.RAID10, 4, 2))
    assert len(s.chunks) == 1
    assert s.chunks[0].beyond_tolerance is False


def test_raid10_dead_group_is_admitted_and_listed_at_read_time() -> None:
    s = _stream({3, 4})  # devices 1 and 2 = mirror group 0, both gone
    s.add(0, _item(BTRFS_BLOCK_GROUP.RAID10, 4, 2))
    pr = s.read_partial(0, 2 * STRIPE_LEN)
    assert [(f.offset, f.length) for f in pr.failures] == [(0, STRIPE_LEN)]  # group 0 listed, group 1 served


def test_raid1_beyond_tolerance_still_refused_without_opt_in() -> None:
    with pytest.raises(Error):
        _stream({3}).add(0, _item(BTRFS_BLOCK_GROUP.RAID1, 3, 1))


def test_raid1_beyond_tolerance_opt_in_marks_chunk() -> None:
    s = _stream({3}, allow=True)
    s.add(0, _item(BTRFS_BLOCK_GROUP.RAID1, 3, 1))
    assert s.chunks[0].beyond_tolerance is True
