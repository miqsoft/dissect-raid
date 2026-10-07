"""file_spans: a recover_file_partial result as FILE byte ranges.

Whole-block "not exact" SnapRAID rows in the evaluation were a reporting gap, not a recovery gap: the reader
rebuilt the parity tail ("reconstructed_partial" [lo, end)), but its consumer keyed failures by block
position and failed the whole block. file_spans maps each entry's start/end onto the file, so the
bytes a failure does NOT cover are exactly the bytes the reader returned.

Synthetic arrays (tests/test_parity_past_limit.py's builder), no corpus.
"""

from __future__ import annotations

import pytest

from dissect.snapraid.array import FileSpan, file_spans
from tests.test_parity_past_limit import BS, TAIL_CHECK, _build, _e1b_shaped, _pattern


@pytest.mark.parametrize("survivors", list(TAIL_CHECK))
def test_spans_cover_the_file_exactly_once(survivors: tuple) -> None:
    files = _e1b_shaped()
    with _build(files, set(survivors)) as arr:
        for disk in ("d0", "d1", "d2"):
            path, truth, _ = files[disk]
            res = arr.recover_file_partial(disk, path)
            entry = arr.content.get_file(disk, path)
            fails, recs = file_spans(entry, res, BS)
            covered = sorted((s.offset, s.offset + s.length) for s in fails + recs)
            pos = 0
            for a, b in covered:  # disjoint and gap-free over [0, size)
                assert a == pos
                pos = b
            assert pos == len(truth)
            for s in recs:  # every returned byte is the truth; every failed byte is zero
                assert res.data[s.offset : s.offset + s.length] == truth[s.offset : s.offset + s.length]
            for s in fails:
                assert res.data[s.offset : s.offset + s.length] == bytes(s.length)
                assert s.source == "failed" and s.verified is None


def test_partial_block_fails_only_its_head() -> None:
    """d0 and d1 missing (survivors: d2 + parity): d1's [16, 32) is rebuilt, only [0, 16) fails --
    a position-keyed consumer would fail all 32 bytes."""
    files = _e1b_shaped()
    with _build(files, {"d2"}) as arr:
        path, truth, _ = files["d1"]
        res = arr.recover_file_partial("d1", path)
        fails, recs = file_spans(arr.content.get_file("d1", path), res, BS)
        assert [(s.offset, s.length, s.position) for s in fails] == [(0, 16, 0)]
        assert [(s.offset, s.length, s.source, s.verified) for s in recs] == [(16, 16, "reconstructed_partial", None)]
        assert {f.position for f in res.failures} == {0}  # the position alone names the whole block


def test_multi_block_file_offsets() -> None:
    """A 3-block file whose middle block's disk peer is missing: spans land at i * block_size."""
    files = {"d0": ("big.bin", _pattern(3 * BS, 5), [0, 1, 2]),
             "d1": ("small.bin", _pattern(BS // 2, 6), [1]),
             "d2": ("other.bin", _pattern(BS, 7), [2])}
    with _build(files, {"d2"}) as arr:  # d0 and d1 missing
        res = arr.recover_file_partial("d0", "big.bin")
        fails, recs = file_spans(arr.content.get_file("d0", "big.bin"), res, BS)
        truth = files["d0"][1]
        assert [(s.offset, s.length) for s in fails] == [(BS, BS // 2)]  # block 1 head: two unknowns
        got = {(s.offset, s.length, s.source) for s in recs}
        assert got == {(0, BS, "reconstructed"), (BS + BS // 2, BS // 2, "reconstructed_partial"),
                       (2 * BS, BS, "reconstructed")}
        for s in recs:
            assert res.data[s.offset : s.offset + s.length] == truth[s.offset : s.offset + s.length]


def test_short_last_block_is_clipped_to_the_file() -> None:
    files = _e1b_shaped()
    with _build(files, {"d0", "d1"}) as arr:  # d2 (1 byte in a 64-byte block) missing, rebuilt whole
        res = arr.recover_file_partial("d2", "fixture_2.txt")
        fails, recs = file_spans(arr.content.get_file("d2", "fixture_2.txt"), res, BS)
        assert fails == []
        assert recs == [FileSpan(0, 1, 0, "reconstructed", True, recs[0].detail)]
