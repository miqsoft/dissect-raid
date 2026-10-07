"""RAID456Stream.read_partial past the limit: the unsolvable-unit fast path and the sub-block fallback.

Past the limit by ``disk_map`` membership (more members absent than ``max_degraded``), a stripe unit
whose own member is absent cannot be solved at any position. ``read_partial`` records such a unit
without the sub-block retry (``partial_skip_unsolvable_split``); every other unit still takes the
whole-unit read and, when that fails, the sub-block retry.

The fast path must not change output. Every test here compares the fast path against the same
stream with ``partial_skip_unsolvable_split = False`` (the retry everywhere, i.e. the behaviour
before the fast path): the returned bytes, the failure list (offset, length AND reason text) and
the recovered list must be identical. Other tests pin down that the fallback is still exercised
where it can succeed (heterogeneous damage within tolerance at each position, and a present member
with bad sectors while the array is past the limit), and that the fast path really avoids the
per-sub-block probing.

Synthetic members (in-memory, left-symmetric RAID5, encoded from the md rule directly), so the
tests need no corpus; the real-corpus tests at the end are skipped when the corpus is absent.
"""

from __future__ import annotations

import os
import itertools
from io import BytesIO
from pathlib import Path

import pytest

from dissect.volume.md.md import MD
from dissect.volume.raid.raid import PhysicalDisk, VirtualDisk
from dissect.volume.raid.stream import Layout, Level, PartialRead, RAID456Stream

STRIPE = 16 * 1024  # 4 x 4096 granules, 32 x 512 sub-blocks per unit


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
    """A STRIPE-sized block with a per-chunk, per-position pattern (so a misplaced byte shows)."""
    return bytes(((tag * 131 + i * 7 + 3) % 251) for i in range(STRIPE))


def _raid5(
    n: int, missing: frozenset[int], rows: int = 6, bad: dict[int, list[tuple[int, int]]] | None = None
) -> tuple[RAID456Stream, bytes]:
    """n-member left-symmetric RAID5; ``bad`` maps a member to (start, end) byte ranges that fail."""
    members = [bytearray(rows * STRIPE) for _ in range(n)]
    logical = []
    c = 0
    for row in range(rows):
        pd = (n - 1) - (row % n)
        acc = bytes(STRIPE)
        for i in range(n - 1):
            dd = (pd + 1 + i) % n
            blk = _block(c)
            members[dd][row * STRIPE : (row + 1) * STRIPE] = blk
            logical.append(blk)
            acc = bytes(a ^ b for a, b in zip(acc, blk, strict=True))
            c += 1
        members[pd][row * STRIPE : (row + 1) * STRIPE] = acc
    bad = bad or {}
    disk_map = {}
    for i in range(n):
        if i in missing:
            continue
        fh = _FlakyFile(bytes(members[i]), bad[i]) if i in bad else BytesIO(bytes(members[i]))
        disk_map[i] = (0, PhysicalDisk(fh, 0, rows * STRIPE))
    vd = VirtualDisk("t:raid5", "r5", c * STRIPE, Level.RAID5, Layout.LEFT_SYMMETRIC, STRIPE, n, disk_map)
    return RAID456Stream(vd), b"".join(logical)


def _both(stream: RAID456Stream, offset: int, length: int) -> tuple[PartialRead, PartialRead]:
    """(fast path, retry everywhere) for the same request on the same stream."""
    fast = stream.read_partial(offset, length)
    stream.partial_skip_unsolvable_split = False
    try:
        slow = stream.read_partial(offset, length)
    finally:
        del stream.partial_skip_unsolvable_split
    return fast, slow


def _assert_identical(fast: PartialRead, slow: PartialRead) -> None:
    assert fast.data == slow.data
    assert [tuple(f) for f in fast.failures] == [tuple(f) for f in slow.failures]  # incl. reason text
    assert [tuple(r) for r in fast.recovered] == [tuple(r) for r in slow.recovered]


def _count_calls(monkeypatch: pytest.MonkeyPatch, name: str) -> list[tuple]:
    calls: list[tuple] = []
    orig = getattr(RAID456Stream, name)

    def spy(self, *args, **kwargs):
        calls.append(args)
        return orig(self, *args, **kwargs)

    monkeypatch.setattr(RAID456Stream, name, spy)
    return calls


# Requests: whole volume, unaligned start/length (units shorter than a granule, units that start
# mid-granule), and a request that begins inside a failing unit.
_REQUESTS = [
    (0, None),
    (100, 5 * STRIPE + 777),
    (3 * STRIPE + 4000, 3000),
    (2 * STRIPE + 511, 4 * STRIPE + 1),
    (7 * STRIPE - 1, 2),
]


@pytest.mark.parametrize("missing", [frozenset(s) for s in itertools.combinations(range(3), 2)])
@pytest.mark.parametrize("request_", _REQUESTS)
def test_raid5_one_of_three_fast_path_is_identical_to_retry(missing: frozenset[int], request_) -> None:
    stream, expected = _raid5(3, missing)
    offset, length = request_
    length = len(expected) - offset if length is None else length
    fast, slow = _both(stream, offset, length)
    _assert_identical(fast, slow)
    # no bad sectors: exactly the geometry-predicted units fail (none if the request lies on the survivor)
    predicted = stream.failure_ranges(offset, length)
    assert sum(f.length for f in fast.failures) == sum(f.length for f in predicted)
    # and the result is right: every non-failed byte is the true byte, every failed byte is zero
    patched = bytearray(fast.data)
    for f in fast.failures:
        rel = f.offset - offset
        assert fast.data[rel : rel + f.length] == bytes(f.length)
        patched[rel : rel + f.length] = expected[f.offset : f.offset + f.length]
    assert bytes(patched) == expected[offset : offset + length]


@pytest.mark.parametrize("sizes", [(4096, 512), (8192,), (), (512,), (4096, 1024, 512)])
def test_fast_path_follows_any_subblock_ladder(sizes: tuple[int, ...]) -> None:
    """The first-leaf rule mirrors _read_span_partial for any ``partial_subblock_sizes``."""
    stream, expected = _raid5(4, frozenset({1, 3}))
    stream.partial_subblock_sizes = sizes
    for offset, length in [(0, len(expected)), (1234, 7 * STRIPE + 99), (5 * STRIPE + 4097, 511)]:
        _assert_identical(*_both(stream, offset, length))


def test_fast_path_reason_comes_from_first_finest_subblock() -> None:
    """The recorded reason is that of the first 512-byte sub-block, as with the retry."""
    stream, expected = _raid5(3, frozenset({0, 1}))
    res = stream.read_partial(0, len(expected))
    first = res.failures[0]
    assert "(+512)" in first.reason
    assert "members unavailable at this position" in first.reason


def test_fast_path_probes_once_per_unit_retry_probes_every_subblock(monkeypatch: pytest.MonkeyPatch) -> None:
    """Why it is faster: the retry solves 1 + 4 + 32 spans per failing unit here, the fast path at
    most one (the first sub-block, for its reason text), and none for a unit that extends the
    preceding failure."""
    stream, expected = _raid5(3, frozenset({1, 2}))
    calls = _count_calls(monkeypatch, "_reconstruct_probed")
    fast = stream.read_partial(0, len(expected))
    n_fast = len(calls)
    calls.clear()
    stream.partial_skip_unsolvable_split = False
    slow = stream.read_partial(0, len(expected))
    n_slow = len(calls)
    _assert_identical(fast, slow)
    n_units = len(expected) // STRIPE
    n_failed_units = sum(f.length for f in fast.failures) // STRIPE
    assert n_failed_units == 2 * n_units // 3
    assert n_fast <= len(fast.failures) <= n_failed_units
    assert n_slow == n_failed_units * (1 + 4 + 32)


def test_within_tolerance_heterogeneous_damage_still_takes_the_subblock_retry(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fallback still exercised: 4-member RAID5, no member absent (so NOT past the limit), members 0
    and 1 with bad sectors at disjoint positions in every row: 2 members fail per unit, so whole units
    fail, the sub-block retry solves every position, and the fast path never fires."""
    bad = {0: [(r * STRIPE + 1024, r * STRIPE + 2048) for r in range(6)],
           1: [(r * STRIPE + 9000, r * STRIPE + 9600) for r in range(6)]}
    stream, expected = _raid5(4, frozenset(), bad=bad)
    split = _count_calls(monkeypatch, "_read_span_partial")
    skipped = _count_calls(monkeypatch, "_fail_unsolvable_span")
    fast = stream.read_partial(0, len(expected))
    assert skipped == []
    assert any(args[-1] > 0 for args in split), "expected sub-block retries (level > 0)"
    assert fast.failures == []
    assert fast.data == expected
    split.clear()
    _assert_identical(fast, _both(stream, 0, len(expected))[1])


def test_past_limit_present_member_with_bad_sectors_takes_the_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    """Heterogeneous damage past the limit: RAID5 of 3, members 1 and 2 absent, the survivor 0 has
    bad sectors. Units on the absent members take the fast path; units on member 0 still take the
    whole-unit read and, where it fails, the sub-block retry, which recovers every readable sector
    of them. Output identical to the retry everywhere."""
    bad = {0: [(STRIPE + 700, STRIPE + 1300), (4 * STRIPE + 8192, 4 * STRIPE + 12288)]}
    stream, expected = _raid5(3, frozenset({1, 2}), bad=bad)
    split = _count_calls(monkeypatch, "_read_span_partial")
    fast = stream.read_partial(0, len(expected))
    sub = [args for args in split if args[-1] > 0]
    assert sub, "the survivor's damaged units must still be retried in sub-blocks"
    # only units on member 0 were split
    for args in sub:
        assert stream._get_stripe_read_info(args[0])[2] == 0
    split.clear()
    slow = _both(stream, 0, len(expected))[1]
    _assert_identical(fast, slow)
    # the bad sectors cost exactly their 512-byte sub-blocks on member 0, nothing more
    lost_on_0 = [f for f in fast.failures if stream._get_stripe_read_info(f.offset)[2] == 0]
    assert sum(f.length for f in lost_on_0) == 1024 + 4096


def test_not_past_limit_never_takes_the_fast_path(monkeypatch: pytest.MonkeyPatch) -> None:
    stream, expected = _raid5(3, frozenset({2}))
    skipped = _count_calls(monkeypatch, "_fail_unsolvable_span")
    res = stream.read_partial(0, len(expected))
    assert skipped == []
    assert res.failures == [] and res.data == expected


def test_failure_ranges_prediction_equals_fast_path_failures() -> None:
    """The fast path fires exactly on the units failure_ranges() predicts (no bad sectors here)."""
    stream, expected = _raid5(5, frozenset({0, 2, 4}))
    res = stream.read_partial(0, len(expected))
    assert [(f.offset, f.length) for f in res.failures] == [(f.offset, f.length) for f in stream.failure_ranges()]


# ------------------------------------------------------------------------------ real corpus (skipped)

RAID5_DIR = Path(os.environ.get("RAID_CORPUS", "corpus"), "c1_mdadm_raid5/clean_bigfile")
RAID6_DIR = Path(os.environ.get("RAID_CORPUS", "corpus"), "c1_mdadm_raid6/clean_bigfile")


def _open_md(d: Path, n: int):
    if not d.exists():
        pytest.skip(f"real fixture not present on this machine: {d}")
    fhs = [(d / f"disk{i}.raw").open("rb") for i in range(n)]
    return fhs, MD(fhs).configurations[0].virtual_disks[0]


@pytest.mark.parametrize(("d", "n", "absent"), [(RAID5_DIR, 3, (1, 2)), (RAID6_DIR, 4, (0, 1, 3))])
def test_real_mdadm_past_limit_fast_path_is_identical_to_retry(d: Path, n: int, absent: tuple[int, ...]) -> None:
    fhs, vd = _open_md(d, n)
    try:
        for idx in absent:
            del vd.disk_map[idx]
        stream = RAID456Stream(vd)
        offset = 34816 * 4096 + 12345  # inside the bigfile, unaligned
        length = 2 * (n - (2 if n == 4 else 1)) * vd.stripe_size + 4321
        fast, slow = _both(stream, offset, length)
        _assert_identical(fast, slow)
        assert fast.failures
    finally:
        for fh in fhs:
            fh.close()
