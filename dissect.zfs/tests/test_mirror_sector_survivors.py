"""dissect.zfs.mirror.read_block_tolerant: per-sector survivors across mirror copies.

Synthetic 2- and 3-way mirrors (no corpus needed). Each child is an in-memory image whose reads
raise OSError when they overlap a configured bad range -- what a ddrescue mapfile turns an
unreadable sector into. The block is identical on every child at the same DVA offset.
"""

from __future__ import annotations

import io
import os

import pytest

from dissect.zfs import mirror
from dissect.zfs.blockptr import DVA, ZIO_CHECKSUM_FLETCHER_4, BlockPointer
from dissect.zfs.draid_stream import fletcher4

ASHIFT = 12
SECTOR = 1 << ASHIFT
PSIZE = 8 * SECTOR
DVA_OFF = 0x40000


class _Flaky(io.RawIOBase):
    def __init__(self, data: bytes, bad: list[tuple[int, int]]):
        self.data, self.bad, self.pos = data, bad, 0

    def seek(self, pos: int, whence: int = 0) -> int:
        self.pos = pos
        return pos

    def read(self, n: int = -1) -> bytes:
        a, b = self.pos, self.pos + n
        for s, e in self.bad:
            if s < b and e > a:
                raise OSError(f"simulated bad sector [{s}:{e})")
        self.pos = b
        return self.data[a:b]


def _bp(payload: bytes, verifiable: bool = True) -> BlockPointer:
    return BlockPointer(
        lsize=PSIZE, psize=PSIZE, compress=2, checksum=ZIO_CHECKSUM_FLETCHER_4 if verifiable else None,
        type=19, level=0, birth=1, fill=1, embedded=False, embedded_type=None,
        dvas=(DVA(vdev=0, offset=DVA_OFF, asize=PSIZE, gang=False, index=0),), payload=None,
        cksum=fletcher4(payload), words=(),
    )


@pytest.fixture
def payload() -> bytes:
    return os.urandom(PSIZE)


def _image(payload: bytes, content: bytes | None = None) -> bytes:
    img = bytearray(DVA_OFF + PSIZE + SECTOR)
    img[DVA_OFF : DVA_OFF + PSIZE] = payload if content is None else content
    return bytes(img)


def _abs(rel_start: int, length: int) -> tuple[int, int]:
    return (DVA_OFF + rel_start, DVA_OFF + rel_start + length)


def test_bad_sectors_on_every_copy_at_different_places_are_all_recovered(payload) -> None:
    # read_block refuses the block (each copy has a bad sector); every byte is still readable somewhere
    kids = {0: _Flaky(_image(payload), [_abs(1 * SECTOR, SECTOR)]),
            1: _Flaky(_image(payload), [_abs(5 * SECTOR + 512, 512)])}
    assert mirror.read_block(_bp(payload), kids, ASHIFT, 2).data is None
    res = mirror.read_block_tolerant(_bp(payload), kids, ASHIFT, 2)
    assert res.data == payload
    assert res.failures == []
    assert res.checksum_ok is True and res.pieced


def test_same_sector_bad_on_every_copy_is_reported_at_512_bytes(payload) -> None:
    # copy 0: whole sector 3 bad; copy 1: bytes +1024..+1536 of sector 3 bad -> only that piece is lost
    kids = {0: _Flaky(_image(payload), [_abs(3 * SECTOR, SECTOR)]),
            1: _Flaky(_image(payload), [_abs(3 * SECTOR + 1024, 512)])}
    res = mirror.read_block_tolerant(_bp(payload), kids, ASHIFT, 2)
    assert [(o, n) for o, n, _ in res.failures] == [(3 * SECTOR + 1024, 512)]
    assert res.checksum_ok is None
    lost = range(3 * SECTOR + 1024, 3 * SECTOR + 1536)
    assert res.data[: lost.start] == payload[: lost.start]
    assert res.data[lost.stop :] == payload[lost.stop :]
    assert res.data[lost.start : lost.stop] == b"\x00" * 512


def test_a_wrong_copy_never_contributes(payload) -> None:
    # copy 0 reads whole but is stale (checksum mismatch); copy 1 has a bad sector: the stale copy
    # must not fill it -- the sector is reported, not served from known-wrong bytes
    stale = bytes(b ^ 0xFF for b in payload)
    kids = {0: _Flaky(_image(payload, stale), []), 1: _Flaky(_image(payload), [_abs(2 * SECTOR, SECTOR)])}
    res = mirror.read_block_tolerant(_bp(payload), kids, ASHIFT, 2)
    assert [(o, n) for o, n, _ in res.failures] == [(2 * SECTOR, SECTOR)]
    assert res.data[: 2 * SECTOR] == payload[: 2 * SECTOR]
    assert res.data[3 * SECTOR :] == payload[3 * SECTOR :]
    assert res.data[2 * SECTOR : 3 * SECTOR] == b"\x00" * SECTOR


def test_pieced_block_that_fails_its_checksum_is_refused(payload) -> None:
    # copy 1 is silently wrong in sector 6 (readable); copy 0's sector 6 is unreadable and its
    # sector 0 too: the pieced block takes sector 6 from copy 1 and must fail the checksum
    wrong = bytearray(payload)
    wrong[6 * SECTOR] ^= 1
    kids = {0: _Flaky(_image(payload), [_abs(0, SECTOR), _abs(6 * SECTOR, SECTOR)]),
            1: _Flaky(_image(payload, bytes(wrong)), [_abs(1 * SECTOR, SECTOR)])}
    res = mirror.read_block_tolerant(_bp(payload), kids, ASHIFT, 2)
    assert res.data is None and res.checksum_ok is False
    assert "sector-pieced" in res.rejected[-1]


def test_three_way_mirror_needs_only_one_copy_per_piece(payload) -> None:
    kids = {0: _Flaky(_image(payload), [_abs(0, 4 * SECTOR)]),
            1: _Flaky(_image(payload), [_abs(4 * SECTOR, 4 * SECTOR)]),
            2: _Flaky(_image(payload), [_abs(2 * SECTOR, 4 * SECTOR)])}
    res = mirror.read_block_tolerant(_bp(payload), kids, ASHIFT, 3)
    assert res.data == payload and res.checksum_ok is True and res.failures == []


def test_whole_copy_readable_is_read_block_unchanged(payload) -> None:
    kids = {0: _Flaky(_image(payload), [_abs(0, SECTOR)]), 1: _Flaky(_image(payload), [])}
    a = mirror.read_block(_bp(payload), kids, ASHIFT, 2)
    b = mirror.read_block_tolerant(_bp(payload), kids, ASHIFT, 2)
    assert (a.data, a.devidx, a.checksum_ok, a.rejected) == (b.data, b.devidx, b.checksum_ok, b.rejected)
    assert not b.pieced and b.failures == []


def test_unverifiable_checksum_serves_pieced_block_unverified(payload) -> None:
    kids = {0: _Flaky(_image(payload), [_abs(0, SECTOR)]), 1: _Flaky(_image(payload), [_abs(7 * SECTOR, SECTOR)])}
    res = mirror.read_block_tolerant(_bp(payload, verifiable=False), kids, ASHIFT, 2)
    # read_block itself serves the first READABLE copy unverified; neither is readable whole here
    assert res.data == payload and res.checksum_ok is None and res.failures == []
