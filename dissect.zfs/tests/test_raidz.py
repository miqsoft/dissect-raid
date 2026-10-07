"""RAIDZ column-mapping and reconstruction tests.

The column-mapping algorithm (compute_row_map) and the GF(2**8) Reed-Solomon Q syndrome math
(single-column-via-Q and 2-column PQ reconstruction) have now been verified against real,
current OpenZFS source (module/zfs/vdev_raidz.c, vdev_raidz_math_impl.h,
include/sys/vdev_raidz_impl.h, module/zfs/vdev_raidz_math_scalar.c -- see raidz.py's header
comment for exactly what was cross-checked and how). These tests are still synthetic (hand-built
vectors with an independent reference P/Q implementation -- see ``_reference_p``/``_reference_q``
below), PLUS a real-corpus validation of 2-column PQ reconstruction lives in
test_raidz_real_corpus.py.
"""

from __future__ import annotations

import io

import pytest

from dissect.zfs import raidz
from dissect.zfs.exceptions import RAIDZError

ASHIFT = 12
SECTOR = 1 << ASHIFT


def test_full_stripe_no_remainder_raidz2():
    """High-confidence base case: size == ndata_cols * sector, offset == 0 -- every column
    (including both parity columns) gets exactly one sector, no rotation.
    """
    rmap = raidz.compute_row_map(offset=0, size=2 * SECTOR, ashift=ASHIFT, dcols=4, nparity=2)
    assert rmap.dcols == 4
    assert rmap.nparity == 2
    assert len(rmap.columns) == 4
    for col in rmap.columns:
        assert col.size == SECTOR
        assert col.offset == 0
    assert [c.devidx for c in rmap.columns] == [0, 1, 2, 3]
    assert [c.map_index for c in rmap.columns] == [0, 1, 2, 3]
    assert {c.devidx for c in rmap.parity_columns} == {0, 1}
    assert {c.devidx for c in rmap.data_columns} == {2, 3}


def test_full_stripe_rotation_matches_documented_real_corpus_layout():
    """Offset = 3 sectors -> f=3 (row starts at physical disk 3): map column order becomes
    devidx 3,0,1,2 -- i.e. physical disks 3 and 0 are parity, 1 and 2 are data. This *shape*
    (some rotation makes disk0/disk3 parity and disk1/disk2 data) matches a comment in
    testbed/raidcorpusgen/variants/c4_zfs_raidz2_faults.py describing one specific row of the
    real corpus. Demoted from "validation" to a plausibility check, though: re-derived during
    this work, that script's own baked-in byte offset for the row it's describing turned out
    to be stale against the corpus as it currently exists (the fixture's content is no longer
    found at that offset at all -- see raidz.py's header comment for the full story), so this
    only confirms the rotation formula produces *a* physically-plausible role split for *some*
    f, not that it reproduces that specific real row.
    """
    rmap = raidz.compute_row_map(offset=3 * SECTOR, size=2 * SECTOR, ashift=ASHIFT, dcols=4, nparity=2)
    devidx_in_map_order = [c.devidx for c in rmap.columns]
    assert devidx_in_map_order == [3, 0, 1, 2]
    assert {c.devidx for c in rmap.parity_columns} == {3, 0}
    assert {c.devidx for c in rmap.data_columns} == {1, 2}


def test_partial_row_touches_fewer_than_dcols_columns():
    """Lower-confidence case (q == 0, r != 0): a block smaller than one full data stripe.
    dcols=5, nparity=1, size=3 sectors -> only nparity+r=4 of the 5 disks are touched at all,
    which is the well-known "dynamic stripe width" property that distinguishes RAIDZ from a
    fixed-width RAID5 (a small file does NOT get spread across every member disk).
    """
    rmap = raidz.compute_row_map(offset=0, size=3 * SECTOR, ashift=ASHIFT, dcols=5, nparity=1)
    assert len(rmap.columns) == 4  # not 5 -- the 5th disk isn't part of this row's map at all
    assert all(c.size == SECTOR for c in rmap.columns)
    assert len(rmap.parity_columns) == 1
    assert len(rmap.data_columns) == 3


def test_rejects_unaligned_offset_and_size():
    with pytest.raises(RAIDZError):
        raidz.compute_row_map(offset=1, size=SECTOR, ashift=ASHIFT, dcols=4, nparity=2)
    with pytest.raises(RAIDZError):
        raidz.compute_row_map(offset=0, size=SECTOR + 1, ashift=ASHIFT, dcols=4, nparity=2)


def test_rejects_dcols_not_greater_than_nparity():
    with pytest.raises(RAIDZError):
        raidz.compute_row_map(offset=0, size=SECTOR, ashift=ASHIFT, dcols=2, nparity=2)


def _xor_bytes(*chunks: bytes) -> bytes:
    out = bytearray(chunks[0])
    for chunk in chunks[1:]:
        for i, b in enumerate(chunk):
            out[i] ^= b
    return bytes(out)


def _build_full_stripe_children(data_by_devidx: dict[int, bytes]) -> tuple[raidz.RaidzMap, dict[int, io.BytesIO]]:
    """dcols=4, nparity=2, one full stripe (offset=0) -- devidx 0,1 = parity (P, Q-placeholder),
    devidx 2,3 = data.
    """
    rmap = raidz.compute_row_map(offset=0, size=2 * SECTOR, ashift=ASHIFT, dcols=4, nparity=2)
    p_bytes = _xor_bytes(data_by_devidx[2], data_by_devidx[3])
    q_placeholder = b"\xaa" * SECTOR  # never touched by P-only recovery; content is irrelevant
    children = {
        0: io.BytesIO(p_bytes),
        1: io.BytesIO(q_placeholder),
        2: io.BytesIO(data_by_devidx[2]),
        3: io.BytesIO(data_by_devidx[3]),
    }
    return rmap, children


def test_read_row_literal_all_present():
    d2, d3 = b"A" * SECTOR, b"B" * SECTOR
    rmap, children = _build_full_stripe_children({2: d2, 3: d3})
    assert raidz.read_row(rmap, children) == d2 + d3
    assert raidz.read_row_literal(rmap, children) == d2 + d3


def test_read_row_recovers_missing_data_column_via_p():
    d2, d3 = b"A" * SECTOR, b"B" * SECTOR
    rmap, children = _build_full_stripe_children({2: d2, 3: d3})
    children[2] = None  # devidx 2's data column is "dead"
    assert raidz.read_row(rmap, children) == d2 + d3


def test_read_row_recovers_other_missing_data_column_via_p():
    d2, d3 = b"A" * SECTOR, b"B" * SECTOR
    rmap, children = _build_full_stripe_children({2: d2, 3: d3})
    children[3] = None
    assert raidz.read_row(rmap, children) == d2 + d3


def test_read_row_ignores_missing_q_when_all_data_present():
    d2, d3 = b"A" * SECTOR, b"B" * SECTOR
    rmap, children = _build_full_stripe_children({2: d2, 3: d3})
    children[1] = None  # Q missing, but no data column is missing
    assert raidz.read_row(rmap, children) == d2 + d3


def test_read_row_ignores_missing_p_when_all_data_present():
    d2, d3 = b"A" * SECTOR, b"B" * SECTOR
    rmap, children = _build_full_stripe_children({2: d2, 3: d3})
    children[0] = None  # P missing, but no data column is missing -- P isn't needed at all
    assert raidz.read_row(rmap, children) == d2 + d3


def test_read_row_raises_on_three_missing_columns_exceeds_nparity2():
    """nparity=2 tolerates at most 2 simultaneously missing columns -- 3 missing (both data
    columns AND P) must still raise, even with the new PQ capability below (superseded version
    of the old "2 missing data columns always raises" expectation, which is no longer true).
    """
    d2, d3 = b"A" * SECTOR, b"B" * SECTOR
    rmap, children = _build_full_stripe_children_real_pq({2: d2, 3: d3})
    children[2] = None
    children[3] = None
    children[0] = None
    with pytest.raises(RAIDZError):
        raidz.read_row(rmap, children)


def test_read_row_still_raises_when_data_missing_and_both_parities_missing():
    """Genuinely unrecoverable case (supersedes the old "data + P missing" expectation, which is
    no longer true now that Q-only recovery exists): 1 data column missing AND both P and Q also
    missing -- 3 total, exceeding nparity=2, no parity survives to recover from at all.
    """
    d2, d3 = b"A" * SECTOR, b"B" * SECTOR
    rmap, children = _build_full_stripe_children_real_pq({2: d2, 3: d3})
    children[2] = None
    children[0] = None
    children[1] = None
    with pytest.raises(RAIDZError):
        raidz.read_row(rmap, children)


def test_xor_recovery_never_touches_q_bytes():
    """The bug this guards against (caught and fixed during development, see raidz.py's
    docstring): naively XORing "every other column including Q" would silently corrupt the
    recovered data whenever Q's placeholder bytes aren't all-zero. Use a deliberately
    non-trivial (non-zero, non-uniform) Q placeholder to make sure it can't leak in.
    """
    d2, d3 = bytes(range(256)) * (SECTOR // 256), bytes(reversed(range(256))) * (SECTOR // 256)
    rmap = raidz.compute_row_map(offset=0, size=2 * SECTOR, ashift=ASHIFT, dcols=4, nparity=2)
    p_bytes = _xor_bytes(d2, d3)
    garbage_q = bytes((i * 37 + 5) % 256 for i in range(SECTOR))  # emphatically not all-zero
    children = {0: io.BytesIO(p_bytes), 1: io.BytesIO(garbage_q), 2: None, 3: io.BytesIO(d3)}
    assert raidz.read_row(rmap, children) == d2 + d3


# --- GF(2**8) Reed-Solomon Q/PQ reconstruction tests -----------------------------------------
#
# Independent reference P/Q implementation (deliberately NOT reusing raidz._p_syndrome_present /
# _q_syndrome_present's incremental-fold code, so these serve as a real cross-check rather than
# a tautological "test the code against itself") -- only raidz.gf_mul (a tiny, directly-verified-
# against-real-source primitive, see raidz.py's header comment) is reused, since re-deriving
# GF(2**8) multiplication from scratch here wouldn't add any real confidence.


def _gf_pow(base: int, exp: int) -> int:
    """base**exp in GF(2**8), by repeated multiplication -- deliberately not using
    raidz.gf_exp2's log-table shortcut, to keep this reference independent of that code path.
    """
    result = 1
    for _ in range(exp):
        result = raidz.gf_mul(result, base)
    return result


def _reference_p(data_columns_in_map_order: list[bytes], size: int) -> bytes:
    """Reference P: plain XOR of every data column (order doesn't matter for pure XOR)."""
    acc = bytearray(size)
    for col in data_columns_in_map_order:
        for j in range(size):
            acc[j] ^= col[j]
    return bytes(acc)


def _reference_q(data_columns_in_map_order: list[bytes], size: int) -> bytes:
    """Reference Q: direct closed-form weighted XOR (NOT the incremental fold
    raidz._q_syndrome_present uses) -- ``XOR over data columns D_i of gf_mul(D_i, 2**power_i)``,
    where ``power_i = (ndata - 1 - i)`` counting the LAST (rightmost/highest map_index) data
    column as power 0, matching the real Q_D_SYNDROME fold order derived in raidz.py's header
    comment. A boundary/off-by-one bug in the module's own fold would very likely disagree with
    this independently-computed formula.
    """
    ndata = len(data_columns_in_map_order)
    acc = bytearray(size)
    for i, col in enumerate(data_columns_in_map_order):
        weight = _gf_pow(2, ndata - 1 - i)
        for j in range(size):
            acc[j] ^= raidz.gf_mul(weight, col[j])
    return bytes(acc)


def _build_full_stripe_children_real_pq(
    data_by_devidx: dict[int, bytes],
) -> tuple[raidz.RaidzMap, dict[int, io.BytesIO]]:
    """Like ``_build_full_stripe_children``, but Q is REAL (independently reference-computed via
    ``_reference_q``), not an arbitrary garbage placeholder -- for tests that exercise Q's actual
    math (single-column-via-Q and 2-column PQ reconstruction), as opposed to the tests above that
    only check missing/unused Q is correctly ignored.
    """
    rmap = raidz.compute_row_map(offset=0, size=2 * SECTOR, ashift=ASHIFT, dcols=4, nparity=2)
    d2, d3 = data_by_devidx[2], data_by_devidx[3]
    p_bytes = _reference_p([d2, d3], SECTOR)
    q_bytes = _reference_q([d2, d3], SECTOR)
    children = {
        0: io.BytesIO(p_bytes),
        1: io.BytesIO(q_bytes),
        2: io.BytesIO(d2),
        3: io.BytesIO(d3),
    }
    return rmap, children


def test_reference_p_matches_xor_bytes_helper():
    # Sanity-check the reference implementations against each other before trusting either.
    d2, d3 = bytes(range(256)) * (SECTOR // 256), bytes(reversed(range(256))) * (SECTOR // 256)
    assert _reference_p([d2, d3], SECTOR) == _xor_bytes(d2, d3)


def test_gf_mul_div_are_inverse_and_match_known_values():
    # A few hand-checkable GF(2**8) facts (generator element 2, this field's multiplicative
    # identity/behavior), independent of the reconstruction logic entirely.
    assert raidz.gf_mul(1, 200) == 200
    assert raidz.gf_mul(0, 200) == 0
    assert raidz.gf_mul(2, 1) == 2  # 2**1
    assert raidz.gf_mul(2, 2) == 4  # 2**2
    for a in (1, 3, 17, 200, 255):
        for b in (1, 5, 9, 100, 254):
            product = raidz.gf_mul(a, b)
            assert raidz.gf_div(product, b) == a
            assert raidz.gf_div(product, a) == b


def test_pq_two_column_reconstruction_synthetic_known_bytes():
    """Hand-built vector (dcols=4, nparity=2, one full stripe): known D0/D1, independently
    reference-computed P/Q (see _reference_p/_reference_q above), remove BOTH data columns
    simultaneously, confirm read_row's new PQ reconstruction returns the exact original bytes.
    """
    d2 = bytes(range(256)) * (SECTOR // 256)
    d3 = bytes(reversed(range(256))) * (SECTOR // 256)
    rmap, children = _build_full_stripe_children_real_pq({2: d2, 3: d3})
    children[2] = None
    children[3] = None
    assert raidz.read_row(rmap, children) == d2 + d3


def test_q_only_single_column_reconstruction_synthetic_known_bytes():
    """Hand-built vector: P also missing (in addition to one data column) -- must now recover
    via Q alone instead of raising (supersedes the old "unrecoverable" expectation for this case,
    see test_read_row_still_raises_when_data_missing_and_both_parities_missing for what's still
    genuinely unrecoverable).
    """
    d2 = bytes(range(256)) * (SECTOR // 256)
    d3 = bytes(reversed(range(256))) * (SECTOR // 256)
    rmap, children = _build_full_stripe_children_real_pq({2: d2, 3: d3})
    children[2] = None
    children[0] = None  # P also gone
    assert raidz.read_row(rmap, children) == d2 + d3

    # And the other data column, symmetric case.
    rmap2, children2 = _build_full_stripe_children_real_pq({2: d2, 3: d3})
    children2[3] = None
    children2[0] = None
    assert raidz.read_row(rmap2, children2) == d2 + d3


def test_pq_reconstruction_various_missing_pairs_5disk_raidz2():
    """dcols=5, nparity=2 (P, Q, D0, D1, D2) -- exercises the PQ coefficient formula's
    dependence on each column's actual map_index/position for several different missing-pair
    combinations, going beyond the 4-disk/2-data-column corpus topology (which only ever has
    exactly one possible missing pair: {D0, D1}).
    """
    rmap = raidz.compute_row_map(offset=0, size=3 * SECTOR, ashift=ASHIFT, dcols=5, nparity=2)
    d0 = bytes((i * 3 + 1) % 256 for i in range(SECTOR))
    d1 = bytes((i * 7 + 2) % 256 for i in range(SECTOR))
    d2 = bytes((i * 13 + 5) % 256 for i in range(SECTOR))
    p_bytes = _reference_p([d0, d1, d2], SECTOR)
    q_bytes = _reference_q([d0, d1, d2], SECTOR)

    def make_children():
        return {
            0: io.BytesIO(p_bytes),
            1: io.BytesIO(q_bytes),
            2: io.BytesIO(d0),
            3: io.BytesIO(d1),
            4: io.BytesIO(d2),
        }

    expected = d0 + d1 + d2
    for missing_pair in [(2, 3), (2, 4), (3, 4)]:
        children = make_children()
        for devidx in missing_pair:
            children[devidx] = None
        assert raidz.read_row(rmap, children) == expected, f"failed for missing pair {missing_pair}"


def test_pq_recovery_raises_if_only_one_parity_survives_with_two_data_missing():
    """2 data columns missing but only ONE of P/Q survives (the other parity ALSO missing) --
    that's 3 total missing on a 2-parity vdev, must still raise (not silently attempt a
    mathematically-impossible single-parity 2-column solve).
    """
    d2, d3 = b"A" * SECTOR, b"B" * SECTOR
    rmap, children = _build_full_stripe_children_real_pq({2: d2, 3: d3})
    children[2] = None
    children[3] = None
    children[1] = None  # Q also gone -- only P survives, not enough for 2 missing data columns
    with pytest.raises(RAIDZError):
        raidz.read_row(rmap, children)
