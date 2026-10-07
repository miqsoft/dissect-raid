"""Opening and reading a Btrfs filesystem with more missing devices than a chunk's profile tolerates.

Synthetic, in-memory chunks with a known layout. The motivating case is Hilgert et al. 2018 s5.4:
metadata RAID1 + data RAID0 on 3 devices, one device missing. The metadata survives, so the
filesystem can be parsed, but every RAID0 stripe on the missing device has no other copy.

Before this change there were two behaviours, both unwanted for a forensic reader:
  * ChunkStream.add() raised for the RAID0 chunk, so the whole filesystem refused to open;
  * had add() not raised, _read_stripe's generic ``stripe_idx += 1`` fallback would have read the
    NEXT device's bytes at the same offset and returned them as the missing stripe's.
"""

from __future__ import annotations

import io
from types import SimpleNamespace
from uuid import uuid4

import pytest

from dissect.btrfs.c_btrfs import BTRFS_BLOCK_GROUP
from dissect.btrfs.exceptions import Error
from dissect.btrfs.stream import Chunk, ChunkStream, Stripe

SL = 64  # stripe length


def _dev(tag: int, nbytes: int) -> io.BytesIO:
    # every byte identifies (device, position), so a byte read from the wrong device is detectable
    return io.BytesIO(bytes(((tag * 37) + i * 7 + (i // SL)) % 251 + 1 for i in range(nbytes)))


def _raid0(n: int, rows: int, missing: set[int], beyond: bool) -> tuple[Chunk, list[io.BytesIO]]:
    devs = [_dev(i, rows * SL) for i in range(n)]
    stripes = [Stripe(None if i in missing else devs[i], 0, i + 1, uuid4()) for i in range(n)]
    chunk = Chunk(0, rows * SL * n, SL, BTRFS_BLOCK_GROUP.DATA | BTRFS_BLOCK_GROUP.RAID0, n, 1, n, stripes, beyond)
    return chunk, devs


def _stream(*chunks: Chunk) -> ChunkStream:
    s = ChunkStream.__new__(ChunkStream)
    s.chunks = list(chunks)
    s._chunk_offsets = [c.offset for c in chunks]
    return s


def _expected_raid0(devs: list[io.BytesIO], rows: int) -> bytes:
    out = bytearray()
    for r in range(rows):
        for d in devs:
            out += d.getvalue()[r * SL : (r + 1) * SL]
    return bytes(out)


def test_chunk_default_is_within_tolerance() -> None:
    chunk, _ = _raid0(3, 2, set(), False)
    assert chunk.beyond_tolerance is False


def test_add_raises_by_default_and_accepts_when_allowed() -> None:
    """ChunkStream.add() on a RAID0 chunk whose device 2 is absent."""
    chunk_item = SimpleNamespace(
        type=BTRFS_BLOCK_GROUP.DATA | BTRFS_BLOCK_GROUP.RAID0,
        num_stripes=3,
        sub_stripes=1,
        length=3 * SL,
        stripe_len=SL,
        stripe=[SimpleNamespace(devid=d, offset=0, dev_uuid=uuid4().bytes) for d in (1, 2, 3)],
    )
    devices = {1: io.BytesIO(b"a" * SL), 3: io.BytesIO(b"c" * SL)}

    stock = ChunkStream.__new__(ChunkStream)
    stock.btrfs = SimpleNamespace(devices=devices)
    stock.chunks, stock._chunk_offsets = [], []
    with pytest.raises(Error, match="Missing stripe disk"):
        stock.add(0, chunk_item)

    allowed = ChunkStream.__new__(ChunkStream)
    allowed.btrfs = SimpleNamespace(devices=devices, allow_missing_beyond_tolerance=True)
    allowed.chunks, allowed._chunk_offsets = [], []
    allowed.add(0, chunk_item)
    (c,) = allowed.chunks
    assert c.beyond_tolerance is True
    assert [s.fh is None for s in c.stripes] == [False, True, False]


def test_raid1_one_missing_is_not_beyond_tolerance() -> None:
    chunk_item = SimpleNamespace(
        type=BTRFS_BLOCK_GROUP.METADATA | BTRFS_BLOCK_GROUP.RAID1,
        num_stripes=2,
        sub_stripes=1,
        length=SL,
        stripe_len=SL,
        stripe=[SimpleNamespace(devid=d, offset=0, dev_uuid=uuid4().bytes) for d in (2, 3)],
    )
    s = ChunkStream.__new__(ChunkStream)
    s.btrfs = SimpleNamespace(devices={3: io.BytesIO(b"m" * SL)}, allow_missing_beyond_tolerance=True)
    s.chunks, s._chunk_offsets = [], []
    s.add(0, chunk_item)
    assert s.chunks[0].beyond_tolerance is False


@pytest.mark.parametrize("missing", [0, 1, 2])
def test_raid0_read_partial_flags_exactly_the_missing_stripes(missing: int) -> None:
    rows = 4
    chunk, devs = _raid0(3, rows, {missing}, True)
    truth = _expected_raid0(devs, rows)
    pr = _stream(chunk).read_partial(0, len(truth))

    expect_gaps = [(r * 3 * SL + missing * SL, SL) for r in range(rows)]
    assert [(f.offset, f.length) for f in pr.failures] == expect_gaps
    assert all(f"missing device {missing + 1}" in f.reason for f in pr.failures)
    assert pr.recovered == []

    in_gap = bytearray(len(truth))
    for off, n in expect_gaps:
        in_gap[off : off + n] = b"\x01" * n
    for i, (got, want) in enumerate(zip(pr.data, truth, strict=True)):
        if in_gap[i]:
            assert got == 0
        else:
            assert got == want, f"byte {i} outside a failure range differs"


def test_raid0_read_partial_unaligned_range() -> None:
    rows = 3
    chunk, devs = _raid0(3, rows, {1}, True)
    truth = _expected_raid0(devs, rows)
    off = SL // 2
    n = 4 * SL + 5 - off  # starts mid-stripe 0 (row 0), ends 5 bytes into row 1's stripe 1
    pr = _stream(chunk).read_partial(off, n)
    assert [(f.offset, f.length) for f in pr.failures] == [(SL, SL), (4 * SL, 5)]
    assert pr.data[: SL - off] == truth[off:SL]
    assert pr.data[2 * SL - off : 4 * SL - off] == truth[2 * SL : 4 * SL]


def test_raid0_plain_read_raises_instead_of_reading_the_next_device() -> None:
    chunk, _ = _raid0(3, 2, {1}, True)
    s = _stream(chunk)
    assert s._read(0, SL) == chunk.stripes[0].fh.getvalue()[:SL]
    with pytest.raises(Error, match="missing device 2"):
        s._read(SL, SL)


def test_raid1_beyond_tolerance_uses_a_surviving_copy_and_raises_when_none() -> None:
    data = bytes(range(1, SL + 1)) * 2
    ok = Chunk(
        0,
        2 * SL,
        SL,
        BTRFS_BLOCK_GROUP.DATA | BTRFS_BLOCK_GROUP.RAID1C3,
        3,
        1,
        1,
        [Stripe(None, 0, 1, uuid4()), Stripe(None, 0, 2, uuid4()), Stripe(io.BytesIO(data), 0, 3, uuid4())],
        True,
    )
    assert _stream(ok).read_partial(0, 2 * SL).data == data

    gone = ok._replace(stripes=[s._replace(fh=None) for s in ok.stripes])
    pr = _stream(gone).read_partial(0, 2 * SL)
    assert sum(f.length for f in pr.failures) == 2 * SL
    assert all("No surviving copy" in f.reason for f in pr.failures)
    assert pr.data == b"\x00" * (2 * SL)
    with pytest.raises(Error, match="No surviving copy"):
        _stream(gone)._read(0, SL)


def test_within_tolerance_behaviour_unchanged() -> None:
    """A RAID0 chunk with nothing missing reads exactly as before."""
    rows = 2
    chunk, devs = _raid0(3, rows, set(), False)
    s = _stream(chunk)
    truth = _expected_raid0(devs, rows)
    assert s._read(0, len(truth)) == truth
    pr = s.read_partial(0, len(truth))
    assert pr.data == truth
    assert pr.failures == []
