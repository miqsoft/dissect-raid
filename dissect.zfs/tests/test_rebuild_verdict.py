"""Every parity-rebuilt range of the RAID-Z and dRAID readers carries a check verdict.

``RecoveredRange.verdict`` is one of ``"block checksum verified"``, ``"parity cross-check agrees"``,
``"unverifiable rebuild"`` or ``"unverified copy"``; it is never empty. At the vdev layer a rebuilt
row has no block checksum to check it, so it is ``"unverifiable rebuild"`` (single parity, a single
reconstruction, nothing to compare) unless every rebuilt sector position was rebuilt from two
parities that agree (``"parity cross-check agrees"``). Where a block checksum verified the rebuilt
block the verdict is ``"block checksum verified"``. Synthetic in-memory vdevs from the EOF tests.
"""

from __future__ import annotations

import pytest

from dissect.zfs import raidz
from dissect.zfs.draid_stream import DraidBlock, DraidStream
from dissect.zfs.stream import (
    VERDICT_CHECKSUM_VERIFIED,
    VERDICT_CROSS_CHECK_AGREES,
    VERDICT_UNVERIFIABLE_REBUILD,
    VERDICTS,
    PartialRead,
    RaidzStream,
    RecoveredRange,
    UnrecoverableRange,
)

from .test_eof_known_zero import (
    ASHIFT,
    DRAID1,
    DRAID2,
    SECTOR,
    _bad,
    _cksum,
    _draid_case,
    _draid_damage,
    _raidz_case,
)


def _verdicts(res) -> set[str]:
    return {r.verdict for r in res.recovered}


def _stream(nparity: int, kids: dict, ndata: int = 3, q: int = 4) -> RaidzStream:
    return RaidzStream(nparity + ndata, nparity, ASHIFT, kids, ndata * q * SECTOR)


def test_vocabulary_is_exactly_the_four_strings() -> None:
    assert VERDICTS == {
        "block checksum verified",
        "parity cross-check agrees",
        "unverifiable rebuild",
        "unverified copy",
    }


@pytest.mark.parametrize("bad", ["", None, "verified", "UNVERIFIABLE REBUILD"])
def test_recovered_range_refuses_an_empty_or_unknown_verdict(bad) -> None:
    with pytest.raises(ValueError, match="verdict"):
        RecoveredRange(0, 16, "detail", bad)
    with pytest.raises(TypeError):
        RecoveredRange(0, 16, "detail")  # type: ignore[call-arg]


# ------------------------------------------------------------------ rebuild_verdict over real details


def test_rebuild_verdict_of_what_read_row_tolerant_reports() -> None:
    rmap, children, truth, _eof = _raidz_case(2)
    gone = rmap.data_columns[0].devidx
    kids = dict(children)
    kids[gone] = None
    verify = raidz.make_blkptr_verifier(_cksum(truth))

    # checksum given and matching
    _data, failures, detail = raidz.read_row_tolerant(rmap, kids, SECTOR, verify)
    assert failures == [] and raidz.rebuild_verdict(detail) == VERDICT_CHECKSUM_VERIFIED
    # no checksum, one data column absent, P and Q both read: every position rebuilt twice, all agree
    _data, failures, detail = raidz.read_row_tolerant(rmap, kids, SECTOR)
    assert failures == [] and raidz.rebuild_verdict(detail) == VERDICT_CROSS_CHECK_AGREES
    # two data columns absent: one reconstruction only (P and Q are both consumed by the rebuild)
    kids[rmap.data_columns[1].devidx] = None
    _data, failures, detail = raidz.read_row_tolerant(rmap, kids, SECTOR)
    assert failures == [] and raidz.rebuild_verdict(detail) == VERDICT_UNVERIFIABLE_REBUILD
    # a checksum that does not match, or no rebuild at all, never reads as better checked
    assert raidz.rebuild_verdict(None) == VERDICT_UNVERIFIABLE_REBUILD
    assert raidz.rebuild_verdict("block checksum matches no reconstruction (tried P); rebuilt sectors withheld") == (
        VERDICT_UNVERIFIABLE_REBUILD
    )


def test_a_row_mixing_single_and_double_reconstructions_is_unverifiable() -> None:
    rmap, children, _truth, _eof = _raidz_case(2)
    kids = dict(children)
    kids[rmap.data_columns[0].devidx] = None
    # one sector position also loses its Q: that position has a single reconstruction only
    k = rmap.columns[-1].size - SECTOR
    _bad(kids, rmap.columns[1], k, k + SECTOR)
    _data, failures, detail = raidz.read_row_tolerant(rmap, kids, SECTOR)
    assert failures == []
    assert "unverified" in detail
    assert raidz.rebuild_verdict(detail) == VERDICT_UNVERIFIABLE_REBUILD


# ------------------------------------------------------------------ RAID-Z at the vdev layer


@pytest.mark.parametrize("nparity", [1, 2, 3])
def test_raidz_one_data_member_missing(nparity: int) -> None:
    rmap, children, truth, _eof = _raidz_case(nparity)
    kids = dict(children)
    kids[rmap.data_columns[0].devidx] = None
    res = _stream(nparity, kids).read_partial(0, len(truth))
    assert res.data == truth and not res.failures
    assert res.recovered
    # RAID-Z1 has one parity: nothing to cross-check. RAID-Z2/3 rebuild every position from several parities.
    expected = VERDICT_UNVERIFIABLE_REBUILD if nparity == 1 else VERDICT_CROSS_CHECK_AGREES
    assert _verdicts(res) == {expected}
    assert all(r.verdict in VERDICTS for r in res.recovered)


def test_raidz2_two_data_members_missing_is_unverifiable() -> None:
    rmap, children, truth, _eof = _raidz_case(2)
    kids = dict(children)
    for c in rmap.data_columns[:2]:
        kids[c.devidx] = None
    res = _stream(2, kids).read_partial(0, len(truth))
    assert res.data == truth and not res.failures
    assert _verdicts(res) == {VERDICT_UNVERIFIABLE_REBUILD}


@pytest.mark.parametrize("nparity", [1, 2])
def test_raidz_bad_sector_rebuild(nparity: int) -> None:
    rmap, children, truth, _eof = _raidz_case(nparity)
    col = rmap.data_columns[0]
    _bad(children, col, SECTOR, 2 * SECTOR)
    res = _stream(nparity, children).read_partial(0, len(truth))
    assert res.data == truth and not res.failures
    assert res.recovered
    expected = VERDICT_UNVERIFIABLE_REBUILD if nparity == 1 else VERDICT_CROSS_CHECK_AGREES
    assert _verdicts(res) == {expected}


def test_raidz_nothing_rebuilt_has_no_recovered_ranges() -> None:
    rmap, children, truth, _eof = _raidz_case(2)
    kids = dict(children)
    kids[rmap.parity_columns[0].devidx] = None  # a parity member is not needed to read data
    assert _stream(2, kids).read_partial(0, len(truth)).recovered == []


# ------------------------------------------------------------------ dRAID


@pytest.mark.parametrize("cfg", [DRAID1, DRAID2], ids=["draid1", "draid2"])
def test_draid_one_child_missing_is_unverifiable(cfg) -> None:
    psize = cfg.ndata * 4 * SECTOR
    rows, children, truth = _draid_case(cfg, psize, psize - SECTOR - 1000)
    gone = rows[0].rmap.data_columns[0].devidx
    kids = {i: fh for i, fh in children.items() if i != gone}
    res = DraidStream(cfg, kids, [DraidBlock(0, psize)]).read_partial(0, psize)
    assert res.data == truth and not res.failures
    assert res.recovered
    assert _verdicts(res) == {VERDICT_UNVERIFIABLE_REBUILD}  # read_row rebuilds from one parity, no cross-check


@pytest.mark.parametrize("cfg", [DRAID1, DRAID2], ids=["draid1", "draid2"])
def test_draid_bad_sector_rebuild(cfg) -> None:
    psize = cfg.ndata * 4 * SECTOR
    rows, children, truth = _draid_case(cfg, psize, psize - SECTOR - 1000)
    _bad(children, rows[0].rmap.data_columns[0], SECTOR, 2 * SECTOR)
    res = DraidStream(cfg, children, [DraidBlock(0, psize)]).read_partial(0, psize)
    assert res.data == truth and not res.failures
    assert res.recovered
    expected = VERDICT_UNVERIFIABLE_REBUILD if cfg.nparity == 1 else VERDICT_CROSS_CHECK_AGREES
    assert _verdicts(res) == {expected}


@pytest.mark.parametrize("cfg", [DRAID1, DRAID2], ids=["draid1", "draid2"])
def test_draid_block_checksum_verified_rebuild(cfg) -> None:
    psize = cfg.ndata * 4 * SECTOR
    eof = psize - SECTOR - 1000
    rows, children, truth = _draid_case(cfg, psize, eof)
    _draid_damage(rows, children)  # solvable only with the zero padding past EOF taken as known
    verify = raidz.make_blkptr_verifier(_cksum(truth))
    res = DraidStream(cfg, children, [DraidBlock(0, psize)], eof_known_zero=[(eof, verify)]).read_partial(0, psize)
    assert res.failures == [] and res.data == truth
    assert res.recovered
    assert _verdicts(res) == {VERDICT_CHECKSUM_VERIFIED}


def test_draid_read_partial_subrange_keeps_the_verdicts() -> None:
    cfg = DRAID1
    psize = cfg.ndata * 4 * SECTOR
    rows, children, truth = _draid_case(cfg, psize, psize - SECTOR - 1000)
    gone = rows[0].rmap.data_columns[0].devidx
    kids = {i: fh for i, fh in children.items() if i != gone}
    res = DraidStream(cfg, kids, [DraidBlock(0, psize)]).read_partial(SECTOR, 3 * SECTOR)
    assert res.data == truth[SECTOR : 4 * SECTOR]
    assert _verdicts(res) <= VERDICTS and res.recovered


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
