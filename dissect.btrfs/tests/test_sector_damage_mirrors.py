"""Sector-level read errors on mirror / striped (non-RAID5/6) chunks: ``read_partial``.

Before the fix, ``ChunkStream.read_partial`` re-raised an ``OSError`` on any non-RAID5/6 chunk (the
whole read failed on one bad sector of copy 0 of a RAID1 chunk, or of a RAID0 stripe), and a RAID10
stripe unit whose two copies failed at DIFFERENT positions was listed as unrecoverable in full,
because a unit was only ever tried whole. Now every profile is re-read in sub-blocks, every copy of
a mirror is tried, and ``.failures`` lists exactly the 512-byte sectors no copy can serve.
"""

from __future__ import annotations

import io
from uuid import UUID

import pytest

from dissect.btrfs.c_btrfs import BTRFS_BLOCK_GROUP
from dissect.btrfs.stream import Chunk, ChunkStream, Stripe

SL = 0x10000
ROWS = 4


class _Flaky(io.BytesIO):
    """BytesIO whose reads overlapping any bad [start, end) raise OSError (badrange.FlakyFile)."""

    def __init__(self, data: bytes, bad: list[tuple[int, int]]):
        super().__init__(data)
        self.bad = bad

    def read(self, n: int = -1) -> bytes:
        start = self.tell()
        end = start + (n if n >= 0 else len(self.getbuffer()) - start)
        for s, e in self.bad:
            if s < end and e > start:
                raise OSError(f"bad sector [{s}:{e})")
        return super().read(n)


def _payload(n: int) -> bytes:
    # every 512-byte sector carries its own index: a wrong or shifted sector is visible
    return b"".join(i.to_bytes(4, "little") * 128 for i in range(n // 512))


def _stream(chunk: Chunk) -> ChunkStream:
    s = ChunkStream(None)
    s.chunks = [chunk]
    s._chunk_offsets = [chunk.offset]
    return s


def _mirror_chunk(profile, ncopies: int, bad: dict[int, list[tuple[int, int]]]) -> tuple[Chunk, bytes]:
    data = _payload(ROWS * SL)
    stripes = [Stripe(_Flaky(data, bad.get(i, [])), 0, i + 1, UUID(int=i + 1)) for i in range(ncopies)]
    return Chunk(0, len(data), SL, profile | BTRFS_BLOCK_GROUP.DATA, ncopies, 0, 1, stripes), data


def _raid10_chunk(bad: dict[int, list[tuple[int, int]]]) -> tuple[Chunk, bytes]:
    num, sub = 4, 2
    factor = num // sub
    data = _payload(ROWS * factor * SL)
    devs = [bytearray(ROWS * SL) for _ in range(num)]
    for s in range(ROWS * factor):
        row, group = divmod(s, factor)
        for c in range(sub):
            devs[group * sub + c][row * SL : (row + 1) * SL] = data[s * SL : (s + 1) * SL]
    stripes = [Stripe(_Flaky(bytes(d), bad.get(i, [])), 0, i + 1, UUID(int=i + 1)) for i, d in enumerate(devs)]
    return Chunk(0, len(data), SL, BTRFS_BLOCK_GROUP.RAID10 | BTRFS_BLOCK_GROUP.DATA, num, sub, 2, stripes), data


def _raid0_chunk(bad: dict[int, list[tuple[int, int]]]) -> tuple[Chunk, bytes]:
    num = 2
    data = _payload(ROWS * num * SL)
    devs = [bytearray(ROWS * SL) for _ in range(num)]
    for s in range(ROWS * num):
        row, dev = divmod(s, num)
        devs[dev][row * SL : (row + 1) * SL] = data[s * SL : (s + 1) * SL]
    stripes = [Stripe(_Flaky(bytes(d), bad.get(i, [])), 0, i + 1, UUID(int=i + 1)) for i, d in enumerate(devs)]
    return Chunk(0, len(data), SL, BTRFS_BLOCK_GROUP.RAID0 | BTRFS_BLOCK_GROUP.DATA, num, 0, num, stripes), data


def _single_chunk(bad: list[tuple[int, int]]) -> tuple[Chunk, bytes]:
    data = _payload(ROWS * SL)
    stripes = [Stripe(_Flaky(data, bad), 0, 1, UUID(int=1))]
    return Chunk(0, len(data), SL, BTRFS_BLOCK_GROUP.DATA, 1, 0, 1, stripes), data


def _check(chunk: Chunk, data: bytes, lost: list[tuple[int, int]]) -> None:
    res = _stream(chunk).read_partial(0, len(data))
    assert [(f.offset, f.length) for f in res.failures] == lost
    want = bytearray(data)
    for off, n in lost:
        want[off : off + n] = bytes(n)
    assert res.data == bytes(want)


MIRRORS = [(BTRFS_BLOCK_GROUP.RAID1, 2), (BTRFS_BLOCK_GROUP.RAID1C3, 3), (BTRFS_BLOCK_GROUP.RAID1C4, 4),
           (BTRFS_BLOCK_GROUP.DUP, 2)]


@pytest.mark.parametrize(("profile", "n"), MIRRORS)
def test_mirror_bad_sector_on_first_copy_served_from_other(profile, n) -> None:
    chunk, data = _mirror_chunk(profile, n, {0: [(SL + 4096, SL + 8192)]})
    _check(chunk, data, [])


@pytest.mark.parametrize(("profile", "n"), MIRRORS)
def test_mirror_staggered_bad_sectors_in_one_unit_all_served(profile, n) -> None:
    # every copy bad somewhere in the same 64 KiB unit, never two at one position
    bad = {i: [(SL + i * 8192, SL + i * 8192 + 4096)] for i in range(n)}
    chunk, data = _mirror_chunk(profile, n, bad)
    _check(chunk, data, [])


@pytest.mark.parametrize(("profile", "n"), MIRRORS)
def test_mirror_every_copy_bad_at_one_sector_is_exactly_that_sector(profile, n) -> None:
    bad = {i: [(2 * SL + 1024, 2 * SL + 1536)] for i in range(n)}
    bad[0].append((3 * SL, 3 * SL + 512))  # only copy 0: served from the others
    chunk, data = _mirror_chunk(profile, n, bad)
    _check(chunk, data, [(2 * SL + 1024, 512)])


def test_raid1c3_two_of_three_copies_bad_at_one_offset_served() -> None:
    bad = {0: [(4096, 8192)], 1: [(4096, 8192)]}
    chunk, data = _mirror_chunk(BTRFS_BLOCK_GROUP.RAID1C3, 3, bad)
    _check(chunk, data, [])


def test_raid1_read_falls_back_to_other_copy() -> None:
    chunk, data = _mirror_chunk(BTRFS_BLOCK_GROUP.RAID1, 2, {0: [(4096, 4608)]})
    s = _stream(chunk)
    s.seek(0)
    assert s.read(len(data)) == data


def test_raid10_copies_bad_at_different_positions_all_served() -> None:
    # logical stripe 0 = row 0 of group 0 (devices 0, 1); stripe 1 = row 0 of group 1 (devices 2, 3)
    bad = {0: [(0, 4096)], 1: [(16384, 20480)], 2: [(8192, 12288)], 3: [(40960, 45056)]}
    chunk, data = _raid10_chunk(bad)
    _check(chunk, data, [])


def test_raid10_both_copies_bad_at_one_sector_is_exactly_that_sector() -> None:
    bad = {2: [(SL + 512, SL + 1024), (0, 4096)], 3: [(SL + 512, SL + 1024)]}
    chunk, data = _raid10_chunk(bad)
    # device 2/3 row 1 = logical stripe 3 (row 1, group 1) -> logical 3 * SL
    _check(chunk, data, [(3 * SL + 512, 512)])


def test_raid0_bad_sector_is_exactly_that_sector() -> None:
    # device 1, row 2 = logical stripe 5
    chunk, data = _raid0_chunk({1: [(2 * SL + 3072, 2 * SL + 4096)], 0: [(0, 512)]})
    _check(chunk, data, [(0, 512), (5 * SL + 3072, 1024)])


def test_single_bad_sector_is_exactly_that_sector() -> None:
    chunk, data = _single_chunk([(SL + 100, SL + 600)])
    # 512-byte resolution: [SL+100, SL+600) touches the sectors [SL, SL+1024)
    _check(chunk, data, [(SL, 1024)])
