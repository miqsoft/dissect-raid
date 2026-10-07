"""RAIDZ3 (P/Q/R, nparity=3) reconstruction tests.

R (the third, degree-2 power-sum parity column) and the generalized N-column (N<=3) Reed-Solomon
solver (_gf_matrix_inverse/_solve_missing_data_columns) are tested here -- see raidz.py's module
header comment ("RAIDZ3's R syndrome") for the derivation and why a generic Vandermonde-inverse
solver was used instead of hand-deriving separate closed-form PR/QR/PQR coefficient formulas the
way the pre-existing PQ code does.

These are synthetic vectors only (see raidz.py's header comment on R's verification status), with
an independent reference
P/Q/R implementation (_reference_p/_reference_q/_reference_r below, following the exact same
pattern test_raidz.py's own _reference_p/_reference_q already use and are cross-checked against).
Two extra safety nets beyond the synthetic vectors themselves:

1. Every PQ-only reconstruction path exercised here (on a 3-parity vdev, not just the existing
   2-parity corpus topology) is cross-checked byte-for-byte against the OLD, already-verified
   closed-form ``raidz._recover_two_via_pq`` -- if the new generic solver and the old hand-derived
   formula disagree, that is caught here before either is trusted for the genuinely new
   R-involving cases neither the old code nor a real fixture can check.
2. Every reconstructed value is checked against the TRUE original bytes (not just "the two paths
   agree with each other", which could both be wrong the same way) -- the same discipline
   test_raidz.py's own synthetic tests already follow.
"""

from __future__ import annotations

import io

import pytest

from dissect.zfs import raidz
from dissect.zfs.exceptions import RAIDZError

ASHIFT = 12
SECTOR = 1 << ASHIFT


def _gf_pow(base: int, exp: int) -> int:
    result = 1
    for _ in range(exp):
        result = raidz.gf_mul(result, base)
    return result


def _reference_p(data_columns_in_map_order: list[bytes], size: int) -> bytes:
    acc = bytearray(size)
    for col in data_columns_in_map_order:
        for j in range(size):
            acc[j] ^= col[j]
    return bytes(acc)


def _reference_q(data_columns_in_map_order: list[bytes], size: int) -> bytes:
    ndata = len(data_columns_in_map_order)
    acc = bytearray(size)
    for i, col in enumerate(data_columns_in_map_order):
        weight = _gf_pow(2, ndata - 1 - i)
        for j in range(size):
            acc[j] ^= raidz.gf_mul(weight, col[j])
    return bytes(acc)


def _reference_r(data_columns_in_map_order: list[bytes], size: int) -> bytes:
    """Reference R: same power-sum construction as _reference_q, but each column's weight is
    4**power_i == (2**power_i)**2 -- the degree-2 power sum (see raidz.py's header comment: R's
    fold multiplies the accumulator by 4 == 2**2 each step instead of Q's 2, giving every column
    weight (2**2)**w == (2**w)**2 == x_m**2 where x_m is that column's own abscissa).
    """
    ndata = len(data_columns_in_map_order)
    acc = bytearray(size)
    for i, col in enumerate(data_columns_in_map_order):
        weight = _gf_pow(4, ndata - 1 - i)
        for j in range(size):
            acc[j] ^= raidz.gf_mul(weight, col[j])
    return bytes(acc)


def _build_raidz3_full_stripe(data_by_devidx: dict[int, bytes], n_data: int) -> tuple[raidz.RaidzMap, dict]:
    """dcols = n_data + 3 (P, Q, R, then n_data data columns), one full stripe (no rotation, no
    q-vs-q+1 split -- offset=0, size an exact multiple of sector*n_data).
    """
    dcols = n_data + 3
    rmap = raidz.compute_row_map(offset=0, size=n_data * SECTOR, ashift=ASHIFT, dcols=dcols, nparity=3)
    ordered_data = [data_by_devidx[i] for i in range(3, dcols)]  # map order == devidx order here (f=0)
    p_bytes = _reference_p(ordered_data, SECTOR)
    q_bytes = _reference_q(ordered_data, SECTOR)
    r_bytes = _reference_r(ordered_data, SECTOR)
    children = {0: io.BytesIO(p_bytes), 1: io.BytesIO(q_bytes), 2: io.BytesIO(r_bytes)}
    for devidx, data in data_by_devidx.items():
        children[devidx] = io.BytesIO(data)
    return rmap, children


def _pattern(seed: int) -> bytes:
    return bytes((i * seed + seed) % 256 for i in range(SECTOR))


def test_full_stripe_raidz3_no_rotation_maps_pqr_first():
    rmap = raidz.compute_row_map(offset=0, size=3 * SECTOR, ashift=ASHIFT, dcols=6, nparity=3)
    assert [c.devidx for c in rmap.columns] == [0, 1, 2, 3, 4, 5]
    assert [c.map_index for c in rmap.columns] == [0, 1, 2, 3, 4, 5]
    assert {c.devidx for c in rmap.parity_columns} == {0, 1, 2}
    assert {c.devidx for c in rmap.data_columns} == {3, 4, 5}


def test_literal_read_all_present_ignores_pqr():
    d3, d4, d5 = _pattern(1), _pattern(2), _pattern(3)
    rmap, children = _build_raidz3_full_stripe({3: d3, 4: d4, 5: d5}, n_data=3)
    assert raidz.read_row(rmap, children) == d3 + d4 + d5


def test_r_only_single_column_reconstruction():
    """P and Q both missing (in addition to one data column) -- must recover via R alone."""
    d3, d4, d5 = _pattern(1), _pattern(2), _pattern(3)
    rmap, children = _build_raidz3_full_stripe({3: d3, 4: d4, 5: d5}, n_data=3)
    children[3] = None  # target data column
    children[0] = None  # P gone
    children[1] = None  # Q gone
    assert raidz.read_row(rmap, children) == d3 + d4 + d5

    # Symmetric case: a different missing data column.
    rmap2, children2 = _build_raidz3_full_stripe({3: d3, 4: d4, 5: d5}, n_data=3)
    children2[5] = None
    children2[0] = None
    children2[1] = None
    assert raidz.read_row(rmap2, children2) == d3 + d4 + d5


def test_r_only_matches_q_only_and_p_only_on_the_same_missing_column():
    """The three single-column recovery paths (P-only, Q-only, R-only) must all agree with each
    other AND with the true bytes for the SAME missing column -- they are three independent
    equations for the same unknown and must not diverge.
    """
    d3, d4, d5 = _pattern(7), _pattern(11), _pattern(13)

    rmap_p, children_p = _build_raidz3_full_stripe({3: d3, 4: d4, 5: d5}, n_data=3)
    children_p[4] = None  # P survives (Q, R untouched but irrelevant to the P path)
    via_p = raidz.read_row(rmap_p, children_p)

    rmap_q, children_q = _build_raidz3_full_stripe({3: d3, 4: d4, 5: d5}, n_data=3)
    children_q[4] = None
    children_q[0] = None  # force Q-only
    via_q = raidz.read_row(rmap_q, children_q)

    rmap_r, children_r = _build_raidz3_full_stripe({3: d3, 4: d4, 5: d5}, n_data=3)
    children_r[4] = None
    children_r[0] = None
    children_r[1] = None  # force R-only
    via_r = raidz.read_row(rmap_r, children_r)

    expected = d3 + d4 + d5
    assert via_p == via_q == via_r == expected


def test_pr_two_column_reconstruction():
    """Q missing, P and R both survive, 2 data columns simultaneously missing -- the new PR path
    (real OpenZFS's raidz_reconstruct_pr), not covered by the pre-existing PQ-only code at all.
    """
    d3, d4, d5 = _pattern(17), _pattern(19), _pattern(23)
    rmap, children = _build_raidz3_full_stripe({3: d3, 4: d4, 5: d5}, n_data=3)
    children[3] = None
    children[4] = None
    children[1] = None  # Q gone
    assert raidz.read_row(rmap, children) == d3 + d4 + d5


def test_qr_two_column_reconstruction():
    """P missing, Q and R both survive, 2 data columns simultaneously missing -- the new QR
    path (real OpenZFS's raidz_reconstruct_qr).
    """
    d3, d4, d5 = _pattern(29), _pattern(31), _pattern(37)
    rmap, children = _build_raidz3_full_stripe({3: d3, 4: d4, 5: d5}, n_data=3)
    children[4] = None
    children[5] = None
    children[0] = None  # P gone
    assert raidz.read_row(rmap, children) == d3 + d4 + d5


def test_pq_two_column_on_raidz3_vdev_matches_old_closed_form():
    """Sanity/consistency check: the NEW generic solver's PQ path (used here because R happens to
    also be missing -- a 3-parity vdev with only P/Q surviving) must produce byte-identical output
    to the OLD, independently-verified-against-real-OpenZFS closed-form `_recover_two_via_pq`,
    given the exact same inputs. If the generic Vandermonde solver disagreed with the trusted
    closed form here, that would be strong evidence of a bug in the new machinery -- checked
    BEFORE trusting it for the R-involving cases neither a real fixture nor the old code can check.
    """
    d3, d4, d5 = _pattern(41), _pattern(43), _pattern(47)
    rmap, children = _build_raidz3_full_stripe({3: d3, 4: d4, 5: d5}, n_data=3)
    children[4] = None
    children[5] = None
    children[2] = None  # R gone -- forces the PQ path even on this 3-parity vdev

    result_via_read_row = raidz.read_row(rmap, children)
    assert result_via_read_row == d3 + d4 + d5

    # Now call the OLD closed-form function directly on the same rmap/children and confirm it
    # agrees exactly.
    p_col, q_col = rmap.columns[0], rmap.columns[1]
    x_col = next(c for c in rmap.data_columns if c.devidx == 4)
    y_col = next(c for c in rmap.data_columns if c.devidx == 5)
    fresh_children = {0: io.BytesIO(children[0].getvalue()), 1: io.BytesIO(children[1].getvalue()),
                       3: io.BytesIO(children[3].getvalue())}
    d_x, d_y = raidz._recover_two_via_pq(rmap, fresh_children, p_col, q_col, x_col, y_col)
    assert (d_x, d_y) == (d4, d5)


def test_pqr_three_column_reconstruction():
    """All 3 data columns simultaneously missing, all 3 parities (P, Q, R) survive -- RAIDZ3's
    full simultaneous-3-column-loss guarantee, genuinely new (the pre-existing code raised
    RAIDZError unconditionally for 3 missing data columns).
    """
    d3, d4, d5 = _pattern(53), _pattern(59), _pattern(61)
    rmap, children = _build_raidz3_full_stripe({3: d3, 4: d4, 5: d5}, n_data=3)
    children[3] = None
    children[4] = None
    children[5] = None
    assert raidz.read_row(rmap, children) == d3 + d4 + d5


def test_pqr_three_column_reconstruction_5disk_various_offsets():
    """dcols=6 (3 parity + 3 data) is the minimum RAIDZ3 topology; also check a wider vdev
    (dcols=7, 4 data columns) with only 3 of the 4 data columns missing at once (the max this
    vdev's own nparity=3 can ever tolerate), to exercise the solver with a data column that
    SURVIVES alongside 3 that don't -- not just the "every data column happens to be missing"
    degenerate case above.
    """
    d3, d4, d5, d6 = _pattern(67), _pattern(71), _pattern(73), _pattern(79)
    rmap, children = _build_raidz3_full_stripe({3: d3, 4: d4, 5: d5, 6: d6}, n_data=4)
    children[3] = None
    children[5] = None
    children[6] = None
    # d4 survives untouched.
    assert raidz.read_row(rmap, children) == d3 + d4 + d5 + d6


def test_four_missing_columns_still_raises():
    """4 total missing on a 3-parity vdev (e.g. 3 data + 1 parity, or exactly the same after any
    combination) exceeds nparity=3 and must still raise, not silently attempt a doomed solve.
    """
    d3, d4, d5 = _pattern(83), _pattern(89), _pattern(97)
    rmap, children = _build_raidz3_full_stripe({3: d3, 4: d4, 5: d5}, n_data=3)
    children[3] = None
    children[4] = None
    children[5] = None
    children[0] = None  # P also gone -- 4 missing total, beyond nparity=3
    with pytest.raises(RAIDZError):
        raidz.read_row(rmap, children)


def test_three_missing_data_columns_raises_if_a_parity_is_also_missing():
    """3 data columns missing is already at nparity=3's own ceiling -- if even one parity is ALSO
    missing, that is 4 total, must raise (same case as above, phrased from the 'exactly enough
    parities' angle: PQR reconstruction needs all three, no substitute is possible once a 4th
    column is gone).
    """
    d3, d4, d5 = _pattern(101), _pattern(103), _pattern(107)
    rmap, children = _build_raidz3_full_stripe({3: d3, 4: d4, 5: d5}, n_data=3)
    children[3] = None
    children[4] = None
    children[5] = None
    children[1] = None  # Q also gone
    with pytest.raises(RAIDZError):
        raidz.read_row(rmap, children)


def test_gf_matrix_inverse_identity_and_round_trip():
    """Direct unit test of the new generic solver's linear-algebra core, independent of the
    RAIDZ-specific column/syndrome plumbing above: inverting a matrix and multiplying back by the
    original must give the identity, for a real 3x3 Vandermonde matrix built the same way
    _solve_missing_data_columns builds one (distinct powers of the generator 2).
    """
    xs = [raidz.gf_exp2(0), raidz.gf_exp2(1), raidz.gf_exp2(2)]
    matrix = [[raidz._gf_pow(x, p) for x in xs] for p in (0, 1, 2)]
    inverse = raidz._gf_matrix_inverse(matrix)

    def matmul(a, b):
        n = len(a)
        return [[
            _xor_all(raidz.gf_mul(a[i][k], b[k][j]) for k in range(n))
            for j in range(n)
        ] for i in range(n)]

    def _xor_all(values):
        acc = 0
        for v in values:
            acc ^= v
        return acc

    product = matmul(matrix, inverse)
    identity = [[1 if i == j else 0 for j in range(3)] for i in range(3)]
    assert product == identity


def test_gf_matrix_inverse_raises_on_singular_matrix():
    """Two identical rows (duplicate abscissas, which should never happen for real RAIDZ columns
    but is worth a defensive check) must raise, not silently produce a wrong inverse.
    """
    with pytest.raises(RAIDZError):
        raidz._gf_matrix_inverse([[1, 2, 3], [1, 2, 3], [4, 5, 6]])
