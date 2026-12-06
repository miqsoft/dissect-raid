"""Every parity-rebuilt or copy-served range carries a check verdict from a closed vocabulary.

``RecoveredRange.verdict`` says how far the served bytes could be checked: ``"block checksum
verified"``, ``"parity cross-check agrees"``, ``"unverifiable rebuild"`` or ``"unverified copy"``. It
is never empty, and ranges with different verdicts are never merged. Synthetic in-memory arrays and
the small md fixtures of this repository, so the tests need no external corpus.
"""

from __future__ import annotations

from io import BytesIO
from typing import BinaryIO

import pytest

from dissect.volume.md.md import MD
from dissect.volume.raid.stream import (
    VERDICT_CHECKSUM_VERIFIED,
    VERDICT_CROSS_CHECK_AGREES,
    VERDICT_UNVERIFIABLE_REBUILD,
    VERDICT_UNVERIFIED_COPY,
    VERDICTS,
    PartialRead,
    RecoveredRange,
    UnrecoverableRange,
    _append_coalesced,
)

from .test_stream import STRIPE_SIZE, _make_raid5, _make_raid6


def test_vocabulary_is_exactly_the_four_strings() -> None:
    assert VERDICTS == {
        "block checksum verified",
        "parity cross-check agrees",
        "unverifiable rebuild",
        "unverified copy",
    }
    assert VERDICT_CHECKSUM_VERIFIED == "block checksum verified"
    assert VERDICT_CROSS_CHECK_AGREES == "parity cross-check agrees"
    assert VERDICT_UNVERIFIABLE_REBUILD == "unverifiable rebuild"
    assert VERDICT_UNVERIFIED_COPY == "unverified copy"


@pytest.mark.parametrize("bad", ["", None, "verified", "UNVERIFIABLE REBUILD", "unverified: single parity"])
def test_recovered_range_refuses_an_empty_or_unknown_verdict(bad) -> None:
    with pytest.raises(ValueError, match="verdict"):
        RecoveredRange(0, 16, "detail", bad)


def test_recovered_range_has_no_three_field_form() -> None:
    with pytest.raises(TypeError):
        RecoveredRange(0, 16, "detail")  # type: ignore[call-arg]
    r = RecoveredRange(0, 16, "detail", VERDICT_UNVERIFIED_COPY)
    assert r == (0, 16, "detail", "unverified copy")
    assert r.verdict == "unverified copy"


def test_adjacent_ranges_with_different_verdicts_are_not_merged() -> None:
    ranges: list[RecoveredRange] = []
    _append_coalesced(ranges, RecoveredRange(0, 16, "d", VERDICT_UNVERIFIED_COPY))
    _append_coalesced(ranges, RecoveredRange(16, 16, "d", VERDICT_UNVERIFIABLE_REBUILD))
    assert [(r.offset, r.length, r.verdict) for r in ranges] == [
        (0, 16, VERDICT_UNVERIFIED_COPY),
        (16, 16, VERDICT_UNVERIFIABLE_REBUILD),
    ]
    _append_coalesced(ranges, RecoveredRange(32, 16, "d", VERDICT_UNVERIFIABLE_REBUILD))
    assert [(r.offset, r.length, r.verdict) for r in ranges] == [
        (0, 16, VERDICT_UNVERIFIED_COPY),
        (16, 32, VERDICT_UNVERIFIABLE_REBUILD),
    ]


def _verdicts(res) -> set[str]:
    return {r.verdict for r in res.recovered}


# ----------------------------------------------------------------------------- synthetic arrays


@pytest.mark.parametrize("missing", [0, 1, 2])
def test_raid5_one_data_member_missing_is_unverifiable(missing: int) -> None:
    stream, blocks = _make_raid5(missing={missing})
    res = stream.read_partial(0, STRIPE_SIZE * 3)
    assert res.data == b"".join(blocks[:3])
    assert not res.failures
    assert res.recovered
    assert _verdicts(res) == {VERDICT_UNVERIFIABLE_REBUILD}
    assert all("single parity" in r.detail for r in res.recovered)  # the free text is unchanged


def test_raid5_nothing_rebuilt_has_no_recovered_ranges() -> None:
    stream, _blocks = _make_raid5(missing={3})  # only the parity member is gone: no data is rebuilt
    res = stream.read_partial(0, STRIPE_SIZE * 3)
    assert res.recovered == []


@pytest.mark.parametrize("missing", [0, 1, 2])
def test_raid6_one_data_member_missing_cross_checks(missing: int) -> None:
    stream, blocks = _make_raid6(missing={missing})
    res = stream.read_partial(0, STRIPE_SIZE * 3)
    assert res.data == b"".join(blocks[:3])
    assert res.recovered
    assert _verdicts(res) == {VERDICT_CROSS_CHECK_AGREES}
    assert all("P and Q rebuilds agree" in r.detail for r in res.recovered)


@pytest.mark.parametrize("missing", [{0, 1}, {0, 2}, {1, 2}, {0, 3}, {1, 4}], ids=str)
def test_raid6_second_member_unavailable_is_unverifiable(missing: set[int]) -> None:
    stream, blocks = _make_raid6(missing=missing)
    res = stream.read_partial(0, STRIPE_SIZE * 3)
    assert res.data == b"".join(blocks[:3])
    assert res.recovered
    assert _verdicts(res) == {VERDICT_UNVERIFIABLE_REBUILD}
    assert all("second member is unavailable" in r.detail for r in res.recovered)


def test_raid6_one_member_missing_and_a_bad_sector_on_another_is_unverifiable() -> None:
    """P and Q rebuilds exist only where every other member reads: a bad sector on P at the rebuilt
    span leaves one parity, so the span is no longer cross-checked."""

    class _Flaky:
        def __init__(self, fh: BinaryIO, bad: tuple[int, int]):
            self.fh, self.bad = fh, bad

        def seek(self, *args) -> int:
            return self.fh.seek(*args)

        def tell(self) -> int:
            return self.fh.tell()

        def read(self, n: int = -1) -> bytes:
            pos = self.fh.tell()
            if pos < self.bad[1] and pos + n > self.bad[0]:
                raise OSError("bad sector")
            return self.fh.read(n)

    stream, blocks = _make_raid6(missing={0})
    stream.disk_map[3][1].fh = _Flaky(stream.disk_map[3][1].fh, (0, STRIPE_SIZE))  # P
    res = stream.read_partial(0, STRIPE_SIZE * 3)
    assert res.data == b"".join(blocks[:3])
    assert _verdicts(res) == {VERDICT_UNVERIFIABLE_REBUILD}


# ----------------------------------------------------------------------------- md fixtures


def _md_read_partial(fhs: list[BinaryIO], members: tuple[int, ...]):
    md = MD([fhs[i] for i in members])
    vd = md.configurations[0].virtual_disks[0]
    return vd, vd.open().read_partial(0, vd.size)


@pytest.mark.parametrize("dropped", [0, 1, 2])
def test_md_raid5_one_member_missing_every_range_is_unverifiable(md_raid5: list[BinaryIO], dropped: int) -> None:
    members = tuple(i for i in range(3) if i != dropped)
    vd, res = _md_read_partial(md_raid5, members)
    assert not res.failures
    assert res.recovered
    assert {r.verdict for r in res.recovered} == {VERDICT_UNVERIFIABLE_REBUILD}
    assert all(r.verdict in VERDICTS for r in res.recovered)


@pytest.mark.parametrize("dropped", [0, 1, 2, 3])
def test_md_raid6_one_member_missing_every_range_cross_checks(md_raid6: list[BinaryIO], dropped: int) -> None:
    members = tuple(i for i in range(4) if i != dropped)
    vd, res = _md_read_partial(md_raid6, members)
    assert not res.failures
    assert res.recovered
    assert {r.verdict for r in res.recovered} == {VERDICT_CROSS_CHECK_AGREES}


@pytest.mark.parametrize("dropped", [(0, 1), (0, 2), (1, 3), (2, 3)])
def test_md_raid6_two_members_missing_every_range_is_unverifiable(md_raid6: list[BinaryIO], dropped) -> None:
    members = tuple(i for i in range(4) if i not in dropped)
    vd, res = _md_read_partial(md_raid6, members)
    assert not res.failures
    assert res.recovered
    assert {r.verdict for r in res.recovered} == {VERDICT_UNVERIFIABLE_REBUILD}


@pytest.mark.parametrize("members", [(0,), (1,)], ids=["first", "second"])
def test_md_raid1_member_missing_is_an_unverified_copy(md_raid1: list[BinaryIO], members: tuple[int, ...]) -> None:
    vd, res = _md_read_partial(md_raid1, members)
    assert not res.failures
    if 0 in vd.disk_map:
        assert res.recovered == []  # the primary copy served everything
    else:
        assert sum(r.length for r in res.recovered) == vd.size
        assert {r.verdict for r in res.recovered} == {VERDICT_UNVERIFIED_COPY}


@pytest.mark.parametrize("members", [(0,), (1,)], ids=["first", "second"])
def test_md_raid10_member_missing_is_an_unverified_copy(md_raid10: list[BinaryIO], members: tuple[int, ...]) -> None:
    vd, res = _md_read_partial(md_raid10, members)
    assert not res.failures
    if 0 in vd.disk_map:
        assert res.recovered == []  # the primary copy served everything
    else:
        assert res.recovered
        assert {r.verdict for r in res.recovered} == {VERDICT_UNVERIFIED_COPY}


def test_md_partial_read_keeps_the_verdicts(md_raid5: list[BinaryIO]) -> None:
    """The md layer hands the stream's recovered ranges through unchanged."""
    vd, res = _md_read_partial(md_raid5, (0, 1))
    assert res.recovered
    assert all(isinstance(r, RecoveredRange) and r.verdict in VERDICTS for r in res.recovered)


def test_mirror_sector_retry_keeps_one_verdict(md_raid10: list[BinaryIO]) -> None:
    """Bad sectors on the primary of a mirrored pair: the sector-by-sector retry coalesces its copies
    into runs of one verdict."""
    class _Flaky:
        def __init__(self, fh: BinaryIO, bad: list[tuple[int, int]]):
            self.fh, self.bad = fh, bad

        def seek(self, *args) -> int:
            return self.fh.seek(*args)

        def tell(self) -> int:
            return self.fh.tell()

        def read(self, n: int = -1) -> bytes:
            pos = self.fh.tell()
            end = pos + (n if n is not None and n >= 0 else 1 << 62)
            if any(s < end and pos < e for s, e in self.bad):
                raise OSError("bad sector")
            return self.fh.read(n)

    flaky = [_Flaky(fh, []) for fh in md_raid10]
    md = MD(flaky)
    vd = md.configurations[0].virtual_disks[0]
    stream = vd.open()
    start, disk = vd.disk_map[0]
    base = disk.offset + start
    disk.fh.bad = [(base + 0x200, base + 0x400)]
    res = stream.read_partial(0, vd.size)
    assert res.recovered
    assert {r.verdict for r in res.recovered} == {VERDICT_UNVERIFIED_COPY}
    assert BytesIO  # keep the import used by type checkers


def test_read_level_outcome_and_deprecated_verdict_alias() -> None:
    """``PartialRead.outcome`` is the read-level normal/recovered/partial value; ``.verdict`` on the whole
    result is only a deprecated alias of it (and is not the per-range ``RecoveredRange.verdict``)."""
    rec = RecoveredRange(0, 4, "d", VERDICT_UNVERIFIABLE_REBUILD)
    fail = UnrecoverableRange(4, 4, "r")
    cases = [
        (PartialRead(b"x", [], []), "normal"),
        (PartialRead(b"x", [], [rec]), "recovered"),
        (PartialRead(b"x", [fail], [rec]), "partial"),
    ]
    for res, expected in cases:
        assert res.outcome == expected
        with pytest.warns(DeprecationWarning, match="use .outcome"):
            assert res.verdict == expected
    assert rec.verdict == VERDICT_UNVERIFIABLE_REBUILD  # the per-range verdict is unchanged
