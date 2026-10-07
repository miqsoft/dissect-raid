"""RAID10 chunk mapping against the kernel's __btrfs_map_block, on a synthetic 4-device chunk.

The upstream RAID10 fixture has 2 devices (factor 1), where stripe k of a row and stripe
k * sub_stripes coincide; with 4 devices they do not, and the old mapping served every second
stripe of a row from the mirror copy of the first.
"""

from __future__ import annotations

import io
from uuid import UUID

import pytest

from dissect.btrfs.c_btrfs import BTRFS_BLOCK_GROUP
from dissect.btrfs.exceptions import Error
from dissect.btrfs.stream import Chunk, ChunkStream, Stripe, _get_stripe_read_info

STRIPE_LEN = 0x10000
ROWS = 3


def _logical(n: int) -> bytes:
    # every 64 KiB logical stripe carries its own index, so a wrong stripe is visible
    return b"".join(i.to_bytes(4, "little") * (STRIPE_LEN // 4) for i in range(n))


def _make_chunk(missing: set[int] = frozenset(), bad: dict[int, Exception] | None = None) -> tuple[Chunk, bytes]:
    num_stripes, sub_stripes = 4, 2
    factor = num_stripes // sub_stripes
    data = _logical(ROWS * factor)
    devs = [bytearray(ROWS * STRIPE_LEN) for _ in range(num_stripes)]
    # kernel layout: logical stripe s -> row s // factor, mirror group s % factor, both copies
    for s in range(ROWS * factor):
        row, group = divmod(s, factor)
        for copy in range(sub_stripes):
            dev = group * sub_stripes + copy
            devs[dev][row * STRIPE_LEN : (row + 1) * STRIPE_LEN] = data[s * STRIPE_LEN : (s + 1) * STRIPE_LEN]

    class _Bad(io.BytesIO):
        def read(self, n: int = -1) -> bytes:
            raise OSError("bad sector")

    stripes = []
    for i, buf in enumerate(devs):
        if i in missing:
            fh = None
        elif bad and i in bad:
            fh = _Bad(bytes(buf))
        else:
            fh = io.BytesIO(bytes(buf))
        stripes.append(Stripe(fh, 0, i + 1, UUID(int=i + 1)))
    chunk = Chunk(0, len(data), STRIPE_LEN, BTRFS_BLOCK_GROUP.RAID10 | BTRFS_BLOCK_GROUP.DATA, 4, 2, 2, stripes)
    return chunk, data


def _stream(chunk: Chunk) -> ChunkStream:
    s = ChunkStream(None)
    s.chunks = [chunk]
    s._chunk_offsets = [chunk.offset]
    return s


def test_raid10_stripe_index_is_group_times_sub_stripes() -> None:
    chunk, _ = _make_chunk()
    # logical stripe 1 is row 0 of mirror group 1, i.e. physical stripe 2 (not 1, its group-0 mirror)
    assert _get_stripe_read_info(chunk, STRIPE_LEN)[:3] == (0, 2, 0)
    assert _get_stripe_read_info(chunk, 3 * STRIPE_LEN + 5)[:3] == (1, 2, 5)
    assert _get_stripe_read_info(chunk, 4 * STRIPE_LEN)[:3] == (2, 0, 0)


@pytest.mark.parametrize("missing", [set(), {0}, {1}, {2}, {3}, {0, 2}, {0, 3}, {1, 2}, {1, 3}])
def test_raid10_read_partial_any_copy_serves(missing: set[int]) -> None:
    chunk, data = _make_chunk(missing)
    res = _stream(chunk).read_partial(0, len(data))
    assert res.failures == []
    assert res.data == data


@pytest.mark.parametrize(("missing", "dead_group"), [({0, 1}, 0), ({2, 3}, 1)])
def test_raid10_dead_mirror_group_is_listed_not_served(missing: set[int], dead_group: int) -> None:
    chunk, data = _make_chunk(missing)
    res = _stream(chunk).read_partial(0, len(data))
    dead = [(row * 2 + dead_group) * STRIPE_LEN for row in range(ROWS)]
    assert sorted(f.offset for f in res.failures) == dead
    assert all(f.length == STRIPE_LEN for f in res.failures)
    for s in range(ROWS * 2):
        piece = res.data[s * STRIPE_LEN : (s + 1) * STRIPE_LEN]
        if s * STRIPE_LEN in dead:
            assert piece == b"\x00" * STRIPE_LEN
        else:
            assert piece == data[s * STRIPE_LEN : (s + 1) * STRIPE_LEN]
    with pytest.raises(Error):
        _stream(chunk)._read(0, len(data))


def test_raid10_unreadable_copy_falls_back_to_mirror() -> None:
    chunk, data = _make_chunk(bad={2: OSError()})
    res = _stream(chunk).read_partial(0, len(data))
    assert res.failures == []
    assert res.data == data

    chunk, data = _make_chunk(missing={3}, bad={2: OSError()})
    res = _stream(chunk).read_partial(0, len(data))
    assert [f.offset for f in res.failures] == [(row * 2 + 1) * STRIPE_LEN for row in range(ROWS)]
