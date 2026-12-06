"""Every parity-rebuilt range of ``ChunkStream.read_partial`` carries a check verdict.

``RecoveredRange.verdict`` is one of ``"block checksum verified"`` (the rebuilt sector matched the
data checksum), ``"unverifiable rebuild"`` (nothing left to check it: no data checksum, a csum type
that is not implemented, the check switched off, no filesystem to ask) or the two verdicts the
sibling packages use. It is never empty. Hand-built in-memory chunks with a stand-in for the
filesystem's checksum lookup.
"""

from __future__ import annotations

import pytest

from dissect.btrfs.stream import (
    VERDICT_CHECKSUM_VERIFIED,
    VERDICT_UNVERIFIABLE_REBUILD,
    VERDICTS,
    PartialRead,
    RecoveredRange,
    UnrecoverableRange,
)

from .test_raid56_recovery import STRIPE_LENGTH, _build_raid_chunk, _drop_devices, _flatten, _make_stream

SECTOR = 16


class _FakeFS:
    """Stand-in for :class:`Btrfs`: ``verify_data_sector`` compares with known bytes, except for the
    sectors in ``nodatasum`` (``None``: no checksum) and ``stale`` (``False``: mismatch)."""

    sector_size = SECTOR

    def __init__(self, truth: bytes, nodatasum: frozenset[int] = frozenset(), stale: frozenset[int] = frozenset()):
        self.truth = truth
        self.nodatasum = nodatasum
        self.stale = stale

    def verify_data_sector(self, logical: int, data: bytes) -> bool | None:
        if logical in self.nodatasum:
            return None
        if logical in self.stale:
            return False
        return data == self.truth[logical : logical + len(data)]

    def csum_unverified_reason(self, logical: int) -> str:
        return "unverified: no data checksum for this sector (nodatasum or not a checksummed extent)"


def _degraded(nparity: int, missing: int, fs: type | None = None, **fs_kwargs):
    chunk, _fhs, original = _build_raid_chunk(data_stripes=3, nparity=nparity, num_rows=4, seed=7)
    expected = _flatten(original)
    stream = _make_stream(_drop_devices(chunk, [missing]))
    if fs is not None:
        stream.btrfs = fs(expected, **fs_kwargs)
    return stream, expected, chunk.length


@pytest.mark.parametrize("nparity", [1, 2])
@pytest.mark.parametrize("missing", [0, 1, 2, 3])
def test_no_filesystem_to_ask_is_an_unverifiable_rebuild(nparity: int, missing: int) -> None:
    stream, expected, length = _degraded(nparity, missing)
    res = stream.read_partial(0, length)
    assert res.data == expected
    assert res.recovered
    assert {r.verdict for r in res.recovered} == {VERDICT_UNVERIFIABLE_REBUILD}
    assert all(isinstance(r, RecoveredRange) for r in res.recovered)


@pytest.mark.parametrize("nparity", [1, 2])
def test_csum_matching_rebuild_is_block_checksum_verified(nparity: int) -> None:
    stream, expected, length = _degraded(nparity, 1, _FakeFS)
    res = stream.read_partial(0, length)
    assert res.data == expected
    assert not res.failures
    assert res.recovered
    assert {r.verdict for r in res.recovered} == {VERDICT_CHECKSUM_VERIFIED}
    assert all(r.detail.endswith("csum verified") for r in res.recovered)  # the free text is unchanged


def test_check_switched_off_is_an_unverifiable_rebuild() -> None:
    stream, expected, length = _degraded(1, 1, _FakeFS)
    res = stream.read_partial(0, length, verify_csum=False)
    assert res.data == expected
    assert {r.verdict for r in res.recovered} == {VERDICT_UNVERIFIABLE_REBUILD}


def test_nodatasum_sectors_are_unverifiable_and_checked_ones_are_verified() -> None:
    """Sectors with no data checksum next to checksummed ones: each range keeps its own verdict and
    adjacent ranges with different verdicts are not merged."""
    nodatasum = frozenset(range(0, 4 * STRIPE_LENGTH, 2 * SECTOR))  # every other sector
    stream, expected, length = _degraded(1, 1, _FakeFS, nodatasum=nodatasum)
    res = stream.read_partial(0, length)
    assert res.data == expected
    assert not res.failures
    by_verdict: dict[str, int] = {}
    for r in res.recovered:
        by_verdict[r.verdict] = by_verdict.get(r.verdict, 0) + r.length
        assert r.verdict in VERDICTS
        # a range lies wholly in sectors of one verdict
        sectors = range(r.offset // SECTOR * SECTOR, r.offset + r.length, SECTOR)
        assert len({(s in nodatasum) for s in sectors}) == 1
        assert (r.verdict == VERDICT_UNVERIFIABLE_REBUILD) == (sectors[0] in nodatasum)
    assert set(by_verdict) == {VERDICT_CHECKSUM_VERIFIED, VERDICT_UNVERIFIABLE_REBUILD}
    for a, b in zip(res.recovered, res.recovered[1:]):
        assert not (a.offset + a.length == b.offset and a.verdict == b.verdict and a.detail == b.detail)


def test_csum_mismatch_becomes_a_gap_not_a_range() -> None:
    stream, expected, length = _degraded(1, 1, _FakeFS)
    bad = stream.read_partial(0, length).recovered[0].offset // SECTOR * SECTOR  # a rebuilt sector
    stream.btrfs.stale = frozenset({bad})
    res = stream.read_partial(0, length)
    assert [(f.offset, f.length) for f in res.failures] == [(bad, SECTOR)]
    assert isinstance(res.failures[0], UnrecoverableRange)
    assert all(not (r.offset <= bad < r.offset + r.length) for r in res.recovered)
    assert all(r.verdict in VERDICTS for r in res.recovered)


def test_a_recovered_range_cannot_be_built_without_a_verdict() -> None:
    for bad in ("", None, "csum verified"):
        with pytest.raises(ValueError, match="verdict"):
            RecoveredRange(0, 16, "detail", bad)
    with pytest.raises(TypeError):
        RecoveredRange(0, 16, "detail")  # type: ignore[call-arg]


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
