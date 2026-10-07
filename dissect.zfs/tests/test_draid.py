"""Tests for dissect.zfs.draid.

THE POINT OF THIS FILE. A dRAID permutation table cannot be read off the media, so a reader has to
reconstruct it -- and a reconstructed table that nothing can falsify is worthless for forensics.
These tests are the falsifiers, in increasing order of independence from our own code:

  1. the fletcher-4 self-check OpenZFS itself applies, against the ``dm_checksum`` constant
     ``draid_maps[]`` records. Always available, no external dependency.
  2. the pure-Python xoroshiro128++ against the INSTALLED libzpool's own ``vdev_draid_rand``, call
     for call, return value and both state words. Skipped where libzpool is absent.
  3. the generated table against the installed libzpool's own ``vdev_draid_generate_perms``, byte
     for byte. Skipped where libzpool is absent.

(1) is the one that matters most, because it needs nothing but this package: a mis-derived table
fails it. (2) and (3) exist because they can localise a failure that (1) only reports.
"""

from __future__ import annotations

import ctypes

import pytest

from dissect.zfs.draid import (
    DRAID_MAPS,
    VDEV_DRAID_ROWHEIGHT,
    VDEV_DRAID_SEED,
    DraidConfig,
    draid_rand,
    fletcher4_word0,
    generate_perms,
    get_perm,
    logical_to_physical,
    permute_id,
    compute_row_map,
)
from dissect.zfs.exceptions import RAIDZError


def _libzpool():
    try:
        return ctypes.CDLL("libzpool.so.5")
    except OSError:
        return None


class _DraidMapT(ctypes.Structure):
    _fields_ = [
        ("dm_children", ctypes.c_uint64),
        ("dm_nperms", ctypes.c_uint64),
        ("dm_seed", ctypes.c_uint64),
        ("dm_checksum", ctypes.c_uint64),
        ("dm_perms", ctypes.POINTER(ctypes.c_uint8)),
    ]


# --------------------------------------------------------------- (1) the self-check

@pytest.mark.parametrize("children", sorted(DRAID_MAPS))
def test_table_matches_its_own_upstream_checksum(children):
    """Every carried map generates a table whose fletcher-4 equals the checksum upstream records.

    ``generate_perms`` raises on mismatch, so reaching the assertions means the check passed; they
    are here so the test states what was checked rather than only that nothing raised.
    """
    nperms, seed, checksum = DRAID_MAPS[children]
    perms = generate_perms(children, nperms, seed, checksum)
    assert len(perms) == nperms
    assert all(sorted(row) == list(range(children)) for row in perms)
    flat = bytes(v for row in perms for v in row)
    assert fletcher4_word0(flat) == checksum


@pytest.mark.parametrize("children", sorted(DRAID_MAPS))
def test_wrong_seed_is_rejected_rather_than_used(children):
    """A perturbed seed must FAIL the checksum, not quietly yield a plausible table.

    Without this, the checksum could be a constant nobody actually compares against -- every row
    would still be a permutation and the table would still look fine.
    """
    nperms, seed, checksum = DRAID_MAPS[children]
    with pytest.raises(RAIDZError, match="failed its own fletcher-4 check"):
        generate_perms(children, nperms, seed ^ 1, checksum)


def test_shuffle_must_carry_the_previous_row_forward():
    """Restarting each row from the identity also yields valid permutations -- and a wrong table.

    This pins the one structural detail of ``vdev_draid_generate_perms`` that is easy to get wrong
    and impossible to notice by inspection, by showing the checksum catches it.
    """
    children, (nperms, seed, checksum) = 5, DRAID_MAPS[5]

    def from_identity():
        state = [VDEV_DRAID_SEED, seed]
        rows = []
        for _ in range(nperms):
            current = list(range(children))
            for j in range(children - 1, 0, -1):
                k = draid_rand(state) % (j + 1)
                current[j], current[k] = current[k], current[j]
            rows.append(current)
        return rows

    wrong = from_identity()
    assert all(sorted(r) == list(range(children)) for r in wrong), "still all permutations"
    flat = bytes(v for row in wrong for v in row)
    assert fletcher4_word0(flat) != checksum, "the checksum must separate the two constructions"


# ------------------------------------------------- (2) and (3) against installed libzpool

@pytest.mark.skipif(_libzpool() is None, reason="libzpool not installed")
def test_prng_matches_installed_libzpool():
    """20,000 consecutive calls: return value AND both state words, against the C function."""
    lib = _libzpool()
    lib.vdev_draid_rand.restype = ctypes.c_uint64
    lib.vdev_draid_rand.argtypes = [ctypes.POINTER(ctypes.c_uint64)]
    _, seed, _ = DRAID_MAPS[5]
    c_state = (ctypes.c_uint64 * 2)(VDEV_DRAID_SEED, seed)
    py_state = [VDEV_DRAID_SEED, seed]
    for i in range(20000):
        assert lib.vdev_draid_rand(c_state) == draid_rand(py_state), f"return differs at call {i}"
        assert [c_state[0], c_state[1]] == py_state, f"state differs after call {i}"


@pytest.mark.skipif(_libzpool() is None, reason="libzpool not installed")
@pytest.mark.parametrize("children", sorted(DRAID_MAPS))
def test_table_matches_installed_libzpool(children):
    """Byte for byte against ``vdev_draid_generate_perms``, which also verifies its own output."""
    lib = _libzpool()
    nperms, seed, checksum = DRAID_MAPS[children]
    lib.vdev_draid_generate_perms.restype = ctypes.c_int
    lib.vdev_draid_generate_perms.argtypes = [
        ctypes.POINTER(_DraidMapT),
        ctypes.POINTER(ctypes.POINTER(ctypes.c_uint8)),
    ]
    m = _DraidMapT(children, nperms, seed, checksum, None)
    out = ctypes.POINTER(ctypes.c_uint8)()
    assert lib.vdev_draid_generate_perms(ctypes.byref(m), ctypes.byref(out)) == 0
    c_table = [[out[i * children + j] for j in range(children)] for i in range(nperms)]
    assert generate_perms(children, nperms, seed, checksum) == c_table


# --------------------------------------------------------------- geometry and placement

def _c5() -> DraidConfig:
    """The corpus's own topology: draid1:3d:5c:1s at ashift 12."""
    return DraidConfig(children=5, nparity=1, ndata=3, nspares=1, ngroups=1, ashift=12)


def test_derived_constants_are_vdev_draid_inits():
    cfg = _c5()
    assert cfg.groupwidth == 4  # ndata + nparity
    assert cfg.ndisks == 4  # children - nspares
    assert cfg.groupsz == 4 * VDEV_DRAID_ROWHEIGHT == 64 << 20
    assert cfg.devslicesz == (cfg.groupsz * cfg.ngroups) // cfg.ndisks == 16 << 20


def test_unlisted_child_count_raises_rather_than_guessing():
    """dRAID supports 2..255 children; a seed we have not verified must not be invented."""
    with pytest.raises(RAIDZError, match="no verified dRAID permutation map"):
        DraidConfig(children=7, nparity=1, ndata=4, nspares=2, ngroups=1, ashift=12)


def test_group_width_cannot_exceed_the_non_spare_children():
    with pytest.raises(RAIDZError, match="exceeds"):
        DraidConfig(children=5, nparity=1, ndata=4, nspares=1, ngroups=1, ashift=12)


def test_row_start_alignment_is_enforced():
    """The vdev's logical space counts parity sectors, so rows start every groupwidth sectors."""
    cfg = _c5()
    with pytest.raises(RAIDZError, match="does not start a dRAID row"):
        compute_row_map(cfg, 4096, cfg.ndata << 12)


def test_only_ndisks_of_the_children_carry_a_row_and_the_spare_rotates():
    """The distributed spare is not a fixed disk: which child sits out moves with the permutation.

    That is the whole difference between a distributed spare and a hot spare, and it is the
    property RAID-Z's rotation cannot express.
    """
    cfg = _c5()
    perms = cfg.perms()
    idle = set()
    for group in range(8):
        m = compute_row_map(cfg, group * cfg.groupsz, cfg.ndata << 12, perms)
        used = {c.devidx for c in m.columns}
        assert len(used) == cfg.ndisks, "a row occupies exactly ndisks distinct children"
        assert len(m.columns) == cfg.groupwidth
        assert len(m.parity_columns) == cfg.nparity
        idle.add((set(range(cfg.children)) - used).pop())
    assert len(idle) > 1, f"the idle (spare) child must vary across permutations, got {idle}"


def test_physical_offset_determines_the_group_for_this_topology():
    """With ngroups == 1 and groupwidth == ndisks, a physical offset names exactly one group.

    The placement verification against real media relies on this, so it is pinned here rather
    than assumed there.
    """
    cfg = _c5()
    for group in range(6):
        for within in (0, 4096, cfg.devslicesz - 4096):
            logical = group * cfg.groupsz + within * cfg.groupwidth
            physical, perm, groupstart = logical_to_physical(cfg, logical)
            assert perm == group
            assert groupstart == 0
            assert physical // cfg.devslicesz == group


def test_permute_id_is_the_upstream_expression():
    cfg = _c5()
    perms = cfg.perms()
    base, iteration = get_perm(cfg, perms, 3)
    for index in range(cfg.children):
        assert permute_id(cfg, base, iteration, index) == (base[index] + iteration) % cfg.children


def test_c5_draid3_topology_opens_with_the_six_children_map():
    """c5_zfs_draid3 (draid3:2d:6c:1s): the children=6 draid_maps[] entry is carried and verified."""
    cfg = DraidConfig(children=6, nparity=3, ndata=2, nspares=1, ngroups=1, ashift=12)
    assert cfg.groupwidth == 5
    assert cfg.ndisks == 5
    perms = generate_perms(6, *DRAID_MAPS[6])
    assert len(perms) == 256
    assert all(sorted(row) == list(range(6)) for row in perms)
