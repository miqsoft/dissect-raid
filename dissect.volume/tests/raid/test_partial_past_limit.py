"""read_partial()/failure_ranges() past the failure limit for RAID0, RAID10 (native near=2 and nested
RAID0-over-RAID1), and the RAID456 geometry-only gap list used by DDF/LVM RAID5.

Synthetic members throughout (in-memory, tiny stripes), so every expected byte is known by
construction rather than read back through the code under test. The real-corpus tests at the end
are skipped when the evaluation corpus is not on the machine.
"""

from __future__ import annotations

import os
import itertools
from io import BytesIO
from pathlib import Path

import pytest

from dissect.volume.exceptions import RAIDError
from dissect.volume.raid.raid import PhysicalDisk, VirtualDisk
from dissect.volume.raid.stream import (
    Layout,
    Level,
    RAID0Stream,
    RAID10Stream,
    RAID456Stream,
    UnrecoverableRange,
    _merge_ranges,
)

STRIPE = 16


class _FlakyFile:
    """A seekable in-memory file whose reads overlapping ``bad`` (file offsets) raise OSError."""

    def __init__(self, data: bytes, bad: list[tuple[int, int]]):
        self._fh = BytesIO(data)
        self._bad = bad

    def seek(self, offset: int, whence: int = 0) -> int:
        return self._fh.seek(offset, whence)

    def tell(self) -> int:
        return self._fh.tell()

    def read(self, size: int = -1) -> bytes:
        start = self._fh.tell()
        end = start + size if size and size > 0 else start
        for b0, b1 in self._bad:
            if start < b1 and end > b0:
                raise OSError(f"simulated bad sector [{b0}:{b1})")
        return self._fh.read(size)


def _block(tag: int) -> bytes:
    """A STRIPE-sized block whose every byte names the logical chunk it belongs to."""
    return bytes([(tag * 7 + 3) % 256]) * STRIPE


def _covered(ranges: list[UnrecoverableRange]) -> set[int]:
    out: set[int] = set()
    for r in ranges:
        out.update(range(r.offset, r.offset + r.length))
    return out


# ------------------------------------------------------------------------------------------ RAID0


def _raid0(
    n: int = 3, rows: int = 4, missing: frozenset[int] = frozenset(), flaky: dict | None = None
) -> tuple[RAID0Stream, bytes]:
    """n-member RAID0, `rows` stripes per member; logical chunk c lives on member c % n, row c // n."""
    members = [bytearray() for _ in range(n)]
    logical = []
    for c in range(n * rows):
        members[c % n] += _block(c)
        logical.append(_block(c))
    disk_map = {}
    for i in range(n):
        if i in missing:
            continue
        fh = _FlakyFile(bytes(members[i]), (flaky or {}).get(i, [])) if flaky and i in flaky else BytesIO(members[i])
        disk_map[i] = (0, PhysicalDisk(fh, 0, len(members[i])))
    vd = VirtualDisk("t:raid0", "raid0-test", n * rows * STRIPE, Level.RAID0, 0, STRIPE, n, disk_map)
    return RAID0Stream(vd), b"".join(logical)


def test_raid0_complete_read_partial_equals_read() -> None:
    stream, expected = _raid0()
    stream.seek(0)
    assert stream.read() == expected
    res = stream.read_partial(0, len(expected))
    assert res.data == expected
    assert res.failures == []
    assert res.recovered == []
    assert stream.failure_ranges() == []
    assert stream.missing == []


@pytest.mark.parametrize("missing", [0, 1, 2])
def test_raid0_one_missing_member_read_partial(missing: int) -> None:
    stream, expected = _raid0(missing=frozenset({missing}))
    assert stream.missing == [missing]
    assert stream.degraded_member_size == 4 * STRIPE
    assert stream.size == len(expected)

    res = stream.read_partial(0, len(expected))
    lost = {c for c in range(12) if c % 3 == missing}
    assert [f.offset // STRIPE for f in res.failures] == sorted(lost)
    assert all(f.length == STRIPE for f in res.failures)
    assert res.recovered == []
    for c in range(12):
        chunk = res.data[c * STRIPE : (c + 1) * STRIPE]
        assert chunk == (b"\x00" * STRIPE if c in lost else expected[c * STRIPE : (c + 1) * STRIPE])

    # geometry-only prediction equals what the read found, byte for byte
    assert _covered(stream.failure_ranges()) == _covered(res.failures)


def test_raid0_read_keeps_all_or_nothing_contract() -> None:
    # .read() goes through AlignedStream's buffer, which spans several of these tiny stripes, so any
    # read here touches member 1; the point is that it raises instead of returning zero-fill.
    stream, _expected = _raid0(missing=frozenset({1}))
    stream.seek(0)
    with pytest.raises(RAIDError, match="missing disk 1"):
        stream.read(2 * STRIPE)


def test_raid0_two_missing_members_merge_contiguous_ranges() -> None:
    stream, expected = _raid0(missing=frozenset({1, 2}))
    predicted = stream.failure_ranges()
    # chunks 1,2 | 4,5 | 7,8 | 10,11 -> four merged runs of two stripes each
    assert [(r.offset // STRIPE, r.length // STRIPE) for r in predicted] == [(1, 2), (4, 2), (7, 2), (10, 2)]
    res = stream.read_partial(0, len(expected))
    assert len(res.failures) == 8  # read_partial reports per stripe; the merged cover is identical
    assert _covered(_merge_ranges(res.failures)) == _covered(predicted)


def test_raid0_heterogeneous_damage_missing_member_plus_bad_sector() -> None:
    # member 1 gone entirely; member 2 has a bad sector over its row 2 (logical chunk 3*2+2 = 8)
    stream, expected = _raid0(missing=frozenset({1}), flaky={2: [(2 * STRIPE, 3 * STRIPE)]})
    res = stream.read_partial(0, len(expected))
    failed = [f.offset // STRIPE for f in res.failures]
    assert failed == [1, 4, 7, 8, 10]
    reasons = {f.offset // STRIPE: f.reason for f in res.failures}
    assert "missing from disk_map" in reasons[1]
    assert "read of disk 2 failed" in reasons[8]
    # the geometry-only list knows nothing about the bad sector: strictly a subset
    predicted = _covered(stream.failure_ranges())
    assert predicted < _covered(res.failures)
    # nothing wrong outside the failures
    patched = bytearray(res.data)
    for f in res.failures:
        patched[f.offset : f.offset + f.length] = expected[f.offset : f.offset + f.length]
    assert bytes(patched) == expected


def test_raid0_degraded_refuses_heterogeneous_present_sizes() -> None:
    disk_map = {
        0: (0, PhysicalDisk(BytesIO(b"\x01" * 4 * STRIPE), 0, 4 * STRIPE)),
        1: (0, PhysicalDisk(BytesIO(b"\x02" * 6 * STRIPE), 0, 6 * STRIPE)),
    }
    vd = VirtualDisk("t", "u", 14 * STRIPE, Level.RAID0, 0, STRIPE, 3, disk_map)
    with pytest.raises(RAIDError, match="differ in size"):
        RAID0Stream(vd)


def test_raid0_no_members_present_refuses() -> None:
    vd = VirtualDisk("t", "u", 12 * STRIPE, Level.RAID0, 0, STRIPE, 3, {})
    with pytest.raises(RAIDError, match="No disks present"):
        RAID0Stream(vd)


def test_raid0_read_partial_past_end_is_a_failure_not_a_crash() -> None:
    stream, expected = _raid0(missing=frozenset({0}))
    res = stream.read_partial(len(expected) - STRIPE, 2 * STRIPE)
    assert len(res.data) == 2 * STRIPE
    assert res.failures[-1].reason == "beyond the end of the RAID0 set"


# ----------------------------------------------------------------------------------------- RAID10

NEAR2 = 0x102  # near_copies=2, far_copies=1 (mdadm "n2")


def _raid10(
    missing: frozenset[int] = frozenset(), flaky: dict | None = None, rows: int = 6
) -> tuple[RAID10Stream, bytes]:
    """4-member near=2 RAID10: logical chunk c on members (2c)%4 and (2c+1)%4, member row (2c)//4."""
    n = 4
    members = [bytearray(rows * STRIPE) for _ in range(n)]
    n_logical = rows * n // 2
    logical = []
    for c in range(n_logical):
        row, dev = divmod(2 * c, n)
        for k in range(2):
            members[(dev + k) % n][row * STRIPE : (row + 1) * STRIPE] = _block(c)
        logical.append(_block(c))
    disk_map = {}
    for i in range(n):
        if i in missing:
            continue
        fh = _FlakyFile(bytes(members[i]), flaky[i]) if flaky and i in flaky else BytesIO(bytes(members[i]))
        disk_map[i] = (0, PhysicalDisk(fh, 0, rows * STRIPE))
    vd = VirtualDisk("t:raid10", "raid10-test", n_logical * STRIPE, Level.RAID10, NEAR2, STRIPE, n, disk_map)
    return RAID10Stream(vd), b"".join(logical)


@pytest.mark.parametrize("survivors", list(itertools.combinations(range(4), 2)))
def test_raid10_every_two_member_survivor_set(survivors: tuple[int, int]) -> None:
    missing = frozenset(set(range(4)) - set(survivors))
    stream, expected = _raid10(missing=missing)
    res = stream.read_partial(0, len(expected))
    # a mirror pair is (0,1) or (2,3); losing a whole pair loses every chunk it holds
    pair_lost = {0, 1} <= missing or {2, 3} <= missing
    assert bool(res.failures) == pair_lost
    if pair_lost:
        assert _covered(_merge_ranges(res.failures)) == _covered(stream.failure_ranges())
        assert sum(f.length for f in res.failures) == len(expected) // 2
    else:
        assert stream.failure_ranges() == []
    patched = bytearray(res.data)
    for f in res.failures:
        patched[f.offset : f.offset + f.length] = expected[f.offset : f.offset + f.length]
    assert bytes(patched) == expected


def test_raid10_heterogeneous_damage_one_copy_missing_other_copy_bad() -> None:
    # member 1 gone; member 0 (the other copy of chunks 0,2,4,...) has a bad sector over its row 1,
    # which holds logical chunk 2 -> chunk 2 has no readable copy left; failure_ranges cannot know.
    stream, expected = _raid10(missing=frozenset({1}), flaky={0: [(STRIPE, 2 * STRIPE)]})
    res = stream.read_partial(0, len(expected))
    assert [f.offset // STRIPE for f in res.failures] == [2]
    assert stream.failure_ranges() == []
    # the primary copy of chunk c is member (2c)%4, always 0 or 2 here, so losing member 1 (a
    # mirror-only member) never forces a fallback: nothing is "recovered", chunk 2 simply fails
    assert res.recovered == []


def test_raid10_primary_missing_is_recovered_from_mirror() -> None:
    stream, expected = _raid10(missing=frozenset({0}))
    res = stream.read_partial(0, len(expected))
    assert res.failures == []
    assert res.data == expected
    assert {r.offset // STRIPE for r in res.recovered} == {c for c in range(12) if (2 * c) % 4 == 0}


# ------------------------------------------------------------------------------------ RAID456 gaps


def _raid5_three(missing: frozenset[int], rows: int = 6) -> tuple[RAID456Stream, bytes]:
    """3-member left-symmetric RAID5, encoded from the md left-symmetric rule directly (encoding
    through RAID456Stream's own layout helper would make the test circular).
    """
    n = 3
    members = [bytearray(rows * STRIPE) for _ in range(n)]
    logical = []
    c = 0
    for row in range(rows):
        pd = (n - 1) - (row % n)
        blocks = []
        for i in range(n - 1):
            dd = (pd + 1 + i) % n
            members[dd][row * STRIPE : (row + 1) * STRIPE] = _block(c)
            blocks.append(_block(c))
            logical.append(_block(c))
            c += 1
        members[pd][row * STRIPE : (row + 1) * STRIPE] = bytes(a ^ b for a, b in zip(*blocks, strict=True))
    disk_map = {
        i: (0, PhysicalDisk(BytesIO(bytes(members[i])), 0, rows * STRIPE)) for i in range(n) if i not in missing
    }
    vd = VirtualDisk("t:raid5", "r5", c * STRIPE, Level.RAID5, Layout.LEFT_SYMMETRIC, STRIPE, n, disk_map)
    return RAID456Stream(vd), b"".join(logical)


def test_raid5_left_symmetric_fixture_is_right() -> None:
    stream, expected = _raid5_three(frozenset())
    stream.seek(0)
    assert stream.read() == expected


@pytest.mark.parametrize("survivor", [0, 1, 2])
def test_raid5_one_of_three_failure_ranges_match_read_partial(survivor: int) -> None:
    stream, expected = _raid5_three(frozenset({0, 1, 2} - {survivor}))
    res = stream.read_partial(0, len(expected))
    predicted = stream.failure_ranges()
    assert _covered(_merge_ranges(res.failures)) == _covered(predicted)
    # exactly the data chunks that live on the survivor came back, i.e. one third of 2*rows... 6 of 12
    assert len(expected) - sum(f.length for f in res.failures) == 4 * STRIPE
    patched = bytearray(res.data)
    for f in res.failures:
        patched[f.offset : f.offset + f.length] = expected[f.offset : f.offset + f.length]
    assert bytes(patched) == expected


@pytest.mark.parametrize("lost", [0, 1, 2])
def test_raid5_within_tolerance_predicts_no_gaps(lost: int) -> None:
    stream, expected = _raid5_three(frozenset({lost}))
    assert stream.failure_ranges() == []
    res = stream.read_partial(0, len(expected))
    assert res.failures == []
    assert res.data == expected


def test_merge_ranges_joins_reasons_and_is_order_independent() -> None:
    merged = _merge_ranges(
        [UnrecoverableRange(16, 16, "b"), UnrecoverableRange(0, 16, "a"), UnrecoverableRange(48, 16, "c")]
    )
    assert merged == [UnrecoverableRange(0, 32, "a; b"), UnrecoverableRange(48, 16, "c")]


# ------------------------------------------------------------------------------ real corpus (skip)

CORPUS = Path(os.environ.get("RAID_CORPUS", "corpus"))


def _need(path: Path) -> None:
    if not path.exists():
        pytest.skip(f"real fixture not present on this machine: {path}")


def test_real_mdadm_raid0_two_of_three_size_inferred_and_prefix_agrees() -> None:
    from dissect.volume.md.md import MD

    d = CORPUS / "c1_mdadm_raid0" / "clean_realistic"
    _need(d)
    full_fhs = [(d / f"disk{i}.raw").open("rb") for i in range(3)]
    part_fhs = [(d / f"disk{i}.raw").open("rb") for i in range(2)]
    try:
        full_vd = MD(full_fhs).configurations[0].virtual_disks[0]
        part_vd = MD(part_fhs).configurations[0].virtual_disks[0]
        assert part_vd.size == full_vd.size
        assert part_vd.size_inferred is True
        assert full_vd.size_inferred is False
        full, part = full_vd.open(), part_vd.open()
        n = 64 * full_vd.stripe_size
        full.seek(0)
        ref = full.read(n)
        res = part.read_partial(0, n)
        assert _covered(_merge_ranges(res.failures)) == _covered(part.failure_ranges(0, n))
        on_disk2 = sum(1 for c in range(64) if c % 3 == 2)
        assert sum(f.length for f in res.failures) == on_disk2 * full_vd.stripe_size
        patched = bytearray(res.data)
        for f in res.failures:
            patched[f.offset : f.offset + f.length] = ref[f.offset : f.offset + f.length]
        assert bytes(patched) == ref
    finally:
        for fh in full_fhs + part_fhs:
            fh.close()


def test_real_nested_raid10_one_leg_gone_outer_raid0_degrades() -> None:
    from dissect.volume.md.md import MD, open_nested

    d = CORPUS / "c3_mdadm_nested_raid10" / "clean"
    _need(d)
    fhs = [(d / f"disk{i}.raw").open("rb") for i in range(4)]
    try:
        full = open_nested([[fhs[0], fhs[1]], [fhs[2], fhs[3]]])
        part = open_nested([[fhs[0], fhs[1]]])  # leg 2 (disks 2,3) entirely absent
        assert isinstance(part, RAID0Stream)
        assert part.missing == [1]
        assert part.size == full.size
        n = 32 * part.virtual_disk.stripe_size
        full.seek(0)
        ref = full.read(n)
        res = part.read_partial(0, n)
        assert sum(f.length for f in res.failures) == n // 2
        patched = bytearray(res.data)
        for f in res.failures:
            patched[f.offset : f.offset + f.length] = ref[f.offset : f.offset + f.length]
        assert bytes(patched) == ref
        # MD() on the raw survivors groups them into inner legs by set UUID, no caller hint needed
        assert len(MD([fhs[0], fhs[2]]).configurations) == 2
    finally:
        for fh in fhs:
            fh.close()


def test_real_lvm_raid5_one_pv_missing_legs_become_missing_members() -> None:
    from dissect.volume.lvm.lvm2 import LVM2

    d = CORPUS / "c3_lvm_raid5" / "clean_realistic"
    _need(d)
    fh = (d / "disk0.raw").open("rb")
    try:
        lv = LVM2([fh]).vg.logical_volumes["lv0"]
        seg = lv.segments[0]
        stream = seg.open()
        assert isinstance(stream, RAID456Stream)
        assert [i for i, _ in seg.missing_legs] == [1, 2]
        n = 48 * stream.virtual_disk.stripe_size
        res = stream.read_partial(0, n)
        assert _covered(_merge_ranges(res.failures)) == _covered(stream.failure_ranges(0, n))
        assert sum(f.length for f in res.failures) == 2 * n // 3
    finally:
        fh.close()
