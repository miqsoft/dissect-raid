"""Bytes served from a mirror copy other than the first one are tagged in ``read_partial``.

On RAID1/RAID1C3/RAID1C4/DUP the reader tries stripe 0 first, on RAID10 the first stripe of the
mirror group. Whenever another copy serves a span (the first copy's device is missing, or its read
fails there), ``read_partial`` lists exactly those bytes as a :class:`RecoveredRange` with verdict
``"unverified copy"``: the reader serves the first copy that reads and checks no csum on it. Bytes
from the first copy get no range. The tags change neither the bytes nor the gaps. Hand-built
in-memory chunks from the sector-damage tests.
"""

from __future__ import annotations

from uuid import UUID

import pytest

from dissect.btrfs.c_btrfs import BTRFS_BLOCK_GROUP
from dissect.btrfs.stream import VERDICT_UNVERIFIED_COPY, Chunk, Stripe

from .test_sector_damage_mirrors import (
    MIRRORS,
    ROWS,
    SL,
    _Flaky,
    _mirror_chunk,
    _payload,
    _raid10_chunk,
    _stream,
)


def _tags(res) -> list[tuple[int, int]]:
    assert {r.verdict for r in res.recovered} <= {VERDICT_UNVERIFIED_COPY}
    return [(r.offset, r.length) for r in res.recovered]


def _raid1_first_missing(profile, n: int) -> tuple[Chunk, bytes]:
    data = _payload(ROWS * SL)
    stripes = [Stripe(None if i == 0 else _Flaky(data, []), 0, i + 1, UUID(int=i + 1)) for i in range(n)]
    return Chunk(0, len(data), SL, profile | BTRFS_BLOCK_GROUP.DATA, n, 0, 1, stripes), data


@pytest.mark.parametrize(("profile", "n"), [m for m in MIRRORS if m[0] != BTRFS_BLOCK_GROUP.DUP])
def test_first_stripe_device_missing_tags_every_byte(profile, n) -> None:
    chunk, data = _raid1_first_missing(profile, n)
    res = _stream(chunk).read_partial(0, len(data))
    assert res.data == data and res.failures == []
    assert _tags(res) == [(0, len(data))]
    assert "stripe 0" in res.recovered[0].detail and "stripe 1" in res.recovered[0].detail
    assert res.outcome == "recovered"


@pytest.mark.parametrize(("profile", "n"), MIRRORS)
def test_first_copy_present_has_no_tag(profile, n) -> None:
    chunk, data = _mirror_chunk(profile, n, {})
    res = _stream(chunk).read_partial(0, len(data))
    assert res.data == data and res.failures == [] and res.recovered == []
    assert res.outcome == "normal"


@pytest.mark.parametrize(("profile", "n"), MIRRORS)
def test_unread_range_on_first_copy_tags_the_span_the_other_copy_served(profile, n) -> None:
    # copy 0 fails inside the span; the span is read whole from copy 1, so all of it is copy-served
    chunk, data = _mirror_chunk(profile, n, {0: [(SL + 4096, SL + 8192)]})
    res = _stream(chunk).read_partial(0, len(data))
    assert res.data == data and res.failures == []
    assert _tags(res) == [(0, len(data))]
    # a read that does not touch the bad range is served by copy 0: no tag
    clean = _stream(chunk).read_partial(2 * SL, SL)
    assert clean.data == data[2 * SL : 3 * SL] and clean.recovered == []


@pytest.mark.parametrize(("profile", "n"), MIRRORS)
def test_sub_block_retry_tags_exactly_the_pieces_from_other_copies(profile, n) -> None:
    # every copy is bad somewhere: the span is re-read in 4 KiB sub-blocks, copy 0 serves all but
    # its own bad sub-block, which comes from copy 1
    bad = {i: [(SL + i * 8192, SL + i * 8192 + 4096)] for i in range(n)}
    chunk, data = _mirror_chunk(profile, n, bad)
    res = _stream(chunk).read_partial(0, len(data))
    assert res.data == data and res.failures == []
    assert _tags(res) == [(SL, 4096)]


def test_pieces_next_to_a_gap_are_tagged_and_the_gap_is_unchanged() -> None:
    # both copies bad at [2 SL + 1024, +512); copy 0 also bad over the rest of that 4 KiB sub-block
    bad = {0: [(2 * SL, 2 * SL + 4096)], 1: [(2 * SL + 1024, 2 * SL + 1536)]}
    chunk, data = _mirror_chunk(BTRFS_BLOCK_GROUP.RAID1, 2, bad)
    res = _stream(chunk).read_partial(0, len(data))
    assert [(f.offset, f.length) for f in res.failures] == [(2 * SL + 1024, 512)]
    want = bytearray(data)
    want[2 * SL + 1024 : 2 * SL + 1536] = bytes(512)
    assert res.data == bytes(want)
    # the sectors around the gap came from copy 1, coalesced per side of the gap
    assert _tags(res) == [(2 * SL, 1024), (2 * SL + 1536, 4096 - 1536)]


def test_raid10_first_stripe_missing_tags_its_mirror_group_only() -> None:
    chunk, data = _raid10_chunk({})
    stripes = list(chunk.stripes)
    stripes[0] = stripes[0]._replace(fh=None)
    chunk = chunk._replace(stripes=stripes)
    res = _stream(chunk).read_partial(0, len(data))
    assert res.data == data and res.failures == []
    # group 0 (devices 0, 1) holds logical stripes 0, 2, 4, 6; group 1 is read from its first copy
    assert _tags(res) == [(s * SL, SL) for s in (0, 2, 4, 6)]
    assert all("stripe 0" in r.detail and "stripe 1" in r.detail for r in res.recovered)


def test_raid10_unread_range_tags_exactly_the_sub_block_from_the_mirror() -> None:
    # device 0 bad at [0, 4096), device 1 bad at [16384, 20480): unit 0 reads whole on neither copy,
    # so only its first 4 KiB sub-block comes from device 1
    bad = {0: [(0, 4096)], 1: [(16384, 20480)]}
    chunk, data = _raid10_chunk(bad)
    res = _stream(chunk).read_partial(0, len(data))
    assert res.data == data and res.failures == []
    assert _tags(res) == [(0, 4096)]


def test_raid10_second_group_unread_on_its_first_copy() -> None:
    # device 2 (first copy of group 1) bad in row 1 -> logical stripe 3 served whole from device 3
    chunk, data = _raid10_chunk({2: [(SL + 512, SL + 1024)]})
    res = _stream(chunk).read_partial(0, len(data))
    assert res.data == data and res.failures == []
    assert _tags(res) == [(3 * SL, SL)]


@pytest.mark.parametrize("verify_csum", [True, False])
def test_tags_do_not_depend_on_the_csum_switch(verify_csum) -> None:
    chunk, data = _mirror_chunk(BTRFS_BLOCK_GROUP.RAID1, 2, {0: [(SL, SL + 512)]})
    res = _stream(chunk).read_partial(0, len(data), verify_csum=verify_csum)
    assert res.data == data and res.failures == []
    assert _tags(res) == [(0, len(data))]


def test_plain_read_is_unchanged() -> None:
    chunk, data = _raid1_first_missing(BTRFS_BLOCK_GROUP.RAID1, 2)
    s = _stream(chunk)
    s.seek(0)
    assert s.read(len(data)) == data
