"""dissect.zfs.mirror: bytes served from a copy other than the first one are tagged.

The reader tries DVA 0 on child 0 first (:func:`mirror.mirror_copies` order). When another copy
serves bytes -- child 0 missing, its read failing over a range, or its copy failing fletcher-4 --
``MirrorRead.recovered`` lists exactly those block-relative bytes, with verdict ``"block checksum
verified"`` when the blkptr's checksum verified the served block and ``"unverified copy"``
otherwise. Bytes from the first copy get no entry; the bytes and the gaps are unchanged.
Synthetic in-memory mirrors from the sector-survivor tests.
"""

from __future__ import annotations

import dataclasses
import os

import pytest

from dissect.zfs import mirror
from dissect.zfs.blockptr import DVA
from dissect.zfs.raidz import VERDICT_CHECKSUM_VERIFIED, VERDICT_UNVERIFIED_COPY

from .test_mirror_sector_survivors import ASHIFT, DVA_OFF, PSIZE, SECTOR, _abs, _bp, _Flaky, _image


@pytest.fixture
def payload() -> bytes:
    return os.urandom(PSIZE)


def _tags(res) -> list[tuple[int, int, str]]:
    return [(o, n, verdict) for o, n, _detail, verdict in res.recovered]


@pytest.mark.parametrize("read", [mirror.read_block, mirror.read_block_tolerant])
def test_child0_missing_tags_the_whole_block(payload, read) -> None:
    res = read(_bp(payload), {1: _Flaky(_image(payload), [])}, ASHIFT, 2)
    assert res.data == payload and res.devidx == 1 and res.checksum_ok is True
    assert _tags(res) == [(0, PSIZE, VERDICT_CHECKSUM_VERIFIED)]
    assert "child 0" in res.recovered[0][2] and "child 1" in res.recovered[0][2]


def test_child0_missing_unverifiable_checksum_is_unverified_copy(payload) -> None:
    res = mirror.read_block(_bp(payload, verifiable=False), {0: None, 1: _Flaky(_image(payload), [])}, ASHIFT, 2)
    assert res.data == payload and res.checksum_ok is None
    assert _tags(res) == [(0, PSIZE, VERDICT_UNVERIFIED_COPY)]


@pytest.mark.parametrize("read", [mirror.read_block, mirror.read_block_tolerant])
def test_child0_unread_over_a_range_tags_the_block_child1_served(payload, read) -> None:
    kids = {0: _Flaky(_image(payload), [_abs(2 * SECTOR + 512, 1024)]), 1: _Flaky(_image(payload), [])}
    res = read(_bp(payload), kids, ASHIFT, 2)
    assert res.data == payload and res.devidx == 1 and not res.pieced
    assert _tags(res) == [(0, PSIZE, VERDICT_CHECKSUM_VERIFIED)]


@pytest.mark.parametrize("read", [mirror.read_block, mirror.read_block_tolerant])
def test_child0_failing_fletcher4_tags_the_verified_copy(payload, read) -> None:
    stale = bytearray(payload)
    stale[100] ^= 0x01
    kids = {0: _Flaky(_image(payload, bytes(stale)), []), 1: _Flaky(_image(payload), [])}
    res = read(_bp(payload), kids, ASHIFT, 2)
    assert res.data == payload and res.devidx == 1
    assert any("child 0" in r and "fletcher4" in r for r in res.rejected)
    assert _tags(res) == [(0, PSIZE, VERDICT_CHECKSUM_VERIFIED)]


@pytest.mark.parametrize("read", [mirror.read_block, mirror.read_block_tolerant])
@pytest.mark.parametrize("verifiable", [True, False])
def test_first_copy_present_has_no_tag(payload, read, verifiable) -> None:
    kids = {0: _Flaky(_image(payload), []), 1: _Flaky(_image(payload), [])}
    res = read(_bp(payload, verifiable=verifiable), kids, ASHIFT, 2)
    assert res.data == payload and res.devidx == 0
    assert res.recovered == []


def test_second_dva_on_child0_is_still_another_copy(payload) -> None:
    # DVA 0 unreadable on both children: DVA 1 (a ditto copy) on child 0 serves the block
    bp = _bp(payload)
    dva1_off = DVA_OFF + PSIZE + SECTOR
    bp = dataclasses.replace(bp, dvas=(*bp.dvas, DVA(vdev=0, offset=dva1_off, asize=PSIZE, gang=False, index=1)))
    img = bytearray(dva1_off + PSIZE)
    img[DVA_OFF : DVA_OFF + PSIZE] = payload
    img[dva1_off : dva1_off + PSIZE] = payload
    kids = {c: _Flaky(bytes(img), [_abs(0, SECTOR)]) for c in (0, 1)}
    res = mirror.read_block(bp, kids, ASHIFT, 2)
    assert res.data == payload and (res.dva_index, res.devidx) == (1, 0)
    assert _tags(res) == [(0, PSIZE, VERDICT_CHECKSUM_VERIFIED)]


def test_pieced_block_tags_only_the_sectors_from_child1(payload) -> None:
    # child 0 bad in sector 1, child 1 bad in sector 5: sector 1 comes from child 1, the rest from child 0
    kids = {0: _Flaky(_image(payload), [_abs(1 * SECTOR, SECTOR)]),
            1: _Flaky(_image(payload), [_abs(5 * SECTOR + 512, 512)])}
    res = mirror.read_block_tolerant(_bp(payload), kids, ASHIFT, 2)
    assert res.data == payload and res.pieced and res.failures == []
    assert _tags(res) == [(SECTOR, SECTOR, VERDICT_CHECKSUM_VERIFIED)]


def test_pieced_block_with_a_gap_tags_unverified_copy(payload) -> None:
    # same layout as the 512-byte gap test: the readable pieces of sector 3 come from child 1
    kids = {0: _Flaky(_image(payload), [_abs(3 * SECTOR, SECTOR)]),
            1: _Flaky(_image(payload), [_abs(3 * SECTOR + 1024, 512)])}
    res = mirror.read_block_tolerant(_bp(payload), kids, ASHIFT, 2)
    assert [(o, n) for o, n, _ in res.failures] == [(3 * SECTOR + 1024, 512)]
    assert res.checksum_ok is None
    assert _tags(res) == [
        (3 * SECTOR, 1024, VERDICT_UNVERIFIED_COPY),
        (3 * SECTOR + 1536, SECTOR - 1536, VERDICT_UNVERIFIED_COPY),
    ]
    lost = range(3 * SECTOR + 1024, 3 * SECTOR + 1536)
    assert res.data[: lost.start] == payload[: lost.start]
    assert res.data[lost.stop :] == payload[lost.stop :]


def test_pieced_block_without_child0_tags_every_piece(payload) -> None:
    # child 0 missing, children 1 and 2 bad at different places: every byte is from another copy
    kids = {0: None,
            1: _Flaky(_image(payload), [_abs(0, SECTOR)]),
            2: _Flaky(_image(payload), [_abs(4 * SECTOR, SECTOR)])}
    res = mirror.read_block_tolerant(_bp(payload), kids, ASHIFT, 3)
    assert res.data == payload and res.pieced
    assert _tags(res) == [(0, PSIZE, VERDICT_CHECKSUM_VERIFIED)]


def test_refused_pieced_block_has_no_tag(payload) -> None:
    wrong = bytearray(payload)
    wrong[6 * SECTOR] ^= 1
    kids = {0: _Flaky(_image(payload), [_abs(0, SECTOR), _abs(6 * SECTOR, SECTOR)]),
            1: _Flaky(_image(payload, bytes(wrong)), [_abs(1 * SECTOR, SECTOR)])}
    res = mirror.read_block_tolerant(_bp(payload), kids, ASHIFT, 2)
    assert res.data is None and res.recovered == []


def test_nothing_readable_has_no_tag(payload) -> None:
    res = mirror.read_block(_bp(payload), {}, ASHIFT, 2)
    assert res.data is None and res.recovered == []
