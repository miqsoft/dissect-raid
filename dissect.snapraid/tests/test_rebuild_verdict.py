"""Every rebuilt SnapRAID block or span carries a check verdict.

``RecoveredBlock.verdict`` (and ``FileSpan.verdict``) is ``"block checksum verified"`` for a rebuild
whose bytes hash to the content file's stored block hash and ``"unverifiable rebuild"`` for every
other rebuild (a partial block cannot be hashed). A ``"direct"`` read is not a recovery: nothing is
rebuilt, so it has no verdict (``None``) and is left out of ``PartialRecovery.rebuilds``. Synthetic
arrays of test_parity_past_limit.py and test_sector_rebuild.py.
"""

from __future__ import annotations

import pytest

from dissect.snapraid.array import (
    VERDICT_CHECKSUM_VERIFIED,
    VERDICT_CROSS_CHECK_AGREES,
    VERDICT_UNVERIFIABLE_REBUILD,
    VERDICT_UNVERIFIED_COPY,
    VERDICTS,
    FileSpan,
    PartialRecovery,
    RecoveredBlock,
    UnrecoverableBlock,
    file_spans,
    rebuild_verdict,
)
from tests.test_parity_past_limit import TAIL_CHECK, _build, _e1b_shaped
from tests.test_sector_rebuild import G, _array, _files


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


@pytest.mark.parametrize("source", ["reconstructed", "reconstructed_partial"])
def test_a_rebuild_always_has_a_verdict_from_the_vocabulary(source: str) -> None:
    for verified in (True, None, False):
        assert rebuild_verdict(source, verified) in VERDICTS
    assert rebuild_verdict(source, True) == VERDICT_CHECKSUM_VERIFIED
    assert rebuild_verdict(source, None) == VERDICT_UNVERIFIABLE_REBUILD
    assert RecoveredBlock(0, source, "d").verdict == VERDICT_UNVERIFIABLE_REBUILD
    assert RecoveredBlock(0, source, "d", 0, None, True).verdict == VERDICT_CHECKSUM_VERIFIED


def test_a_direct_read_or_a_failed_span_is_not_a_recovery() -> None:
    assert rebuild_verdict("direct", None) is None
    assert rebuild_verdict("failed", None) is None
    assert RecoveredBlock(0, "direct", "d").verdict is None


def test_hash_verified_rebuild() -> None:
    files = _e1b_shaped()
    with _build(files, {"d0", "d2"}) as arr:
        res = arr.recover_file_partial("d1", "fixture_1.bin")
        (rec,) = res.recovered
        assert (rec.source, rec.verified) == ("reconstructed", True)
        assert rec.verdict == VERDICT_CHECKSUM_VERIFIED
        assert res.rebuilds == [rec]
        assert res.unverified == []


@pytest.mark.parametrize("survivors", [s for s, t in TAIL_CHECK.items() if any(v for v in t.values())])
def test_partial_rebuild_past_the_limit_is_unverifiable(survivors: tuple) -> None:
    files = _e1b_shaped()
    with _build(files, set(survivors)) as arr:
        for disk, span in TAIL_CHECK[survivors].items():
            res = arr.recover_file_partial(disk, files[disk][0])
            if span is None:
                continue
            (rec,) = res.recovered
            assert rec.source == "reconstructed_partial"
            assert rec.verdict == VERDICT_UNVERIFIABLE_REBUILD
            assert res.rebuilds == [rec]
            assert res.unverified == [rec]


def test_sector_granular_recovery_mixes_direct_and_verified_rebuilt_ranges() -> None:
    files = _files()
    with _array(files, bad_files={"d1": [(0, 8)]}, bad_parity=[(32, 40)]) as arr:
        res = arr.recover_file_partial("d1", "b", granule=G)
        assert [(r.source, r.verdict) for r in res.recovered] == [
            ("reconstructed", VERDICT_CHECKSUM_VERIFIED),
            ("direct", None),
        ]
        assert [r.verdict for r in res.rebuilds] == [VERDICT_CHECKSUM_VERIFIED]


def test_sector_granular_partial_rebuild_is_unverifiable() -> None:
    files = _files()
    with _array(files, bad_files={"d1": [(0, 16)], "d2": [(8, 16)]}) as arr:
        res = arr.recover_file_partial("d1", "b", granule=G)
        assert [(r.source, r.verdict) for r in res.recovered] == [
            ("reconstructed_partial", VERDICT_UNVERIFIABLE_REBUILD),
            ("direct", None),
        ]
        assert all(r.verdict in VERDICTS for r in res.rebuilds) and res.rebuilds


def test_every_rebuild_in_every_recovery_has_a_verdict_and_file_spans_carry_it() -> None:
    files = _e1b_shaped()
    block_size = 64
    seen = set()
    for survivors, targets in TAIL_CHECK.items():
        with _build(files, set(survivors)) as arr:
            for disk in targets:
                path = files[disk][0]
                res = arr.recover_file_partial(disk, path)
                for r in res.recovered:
                    assert (r.verdict is None) == (r.source == "direct")
                    if r.verdict is not None:
                        assert r.verdict in VERDICTS
                        seen.add(r.verdict)
                _fails, recs = file_spans(arr.content.get_file(disk, path), res, block_size)
                assert all(isinstance(s, FileSpan) for s in recs)
                assert [s.verdict for s in recs] == [r.verdict for r in res.recovered if r.end != r.start]
    assert seen == {VERDICT_UNVERIFIABLE_REBUILD}


def test_read_level_outcome_and_deprecated_verdict_alias() -> None:
    """``PartialRecovery.outcome`` is the read-level normal/recovered/partial value; ``.verdict`` on the
    whole result is only a deprecated alias of it (and is not the per-block ``RecoveredBlock.verdict``)."""
    direct = RecoveredBlock(0, "direct", "d")
    rebuilt = RecoveredBlock(1, "reconstructed", "d")
    fail = UnrecoverableBlock(2, "r")
    cases = [
        (PartialRecovery(b"x", [], [direct]), "normal"),
        (PartialRecovery(b"x", [], [direct, rebuilt]), "recovered"),
        (PartialRecovery(b"x", [fail], [direct, rebuilt]), "partial"),
    ]
    for res, expected in cases:
        assert res.outcome == expected
        with pytest.warns(DeprecationWarning, match="use .outcome"):
            assert res.verdict == expected
    assert rebuilt.verdict == VERDICT_UNVERIFIABLE_REBUILD  # the per-block verdict is unchanged
