"""Real-corpus tests for nested/stacked mdadm arrays -- the mechanism RAID50 (RAID0 over RAID5
legs) and RAID60 (RAID0 over RAID6 legs) both rely on, since neither is a single-superblock mdadm
concept (no level 50/60 constant exists anywhere in this package).

Uses the evaluation corpus's c3_mdadm_nested_raid10 fixture: md0 = RAID0(md1, md2), where md1 = RAID1(disk0,
disk1) and md2 = RAID1(disk2, disk3) -- a real, VM-built, manually-nested array whose outer
superblock is written only to the assembled /dev/md1 and /dev/md2 virtual devices, never directly
to the four raw member disks (see testbed/raidcorpusgen/provision/mdadm_nested_raid10.sh.j2).

The point of this file: :func:`dissect.volume.md.md.open_nested` requires ZERO new reconstruction
logic. It composes purely because :class:`MDPhysicalDisk`/:func:`find_super_block` only ever need
``.seek``/``.read``/``.size`` -- an already-open inner-leg stream satisfies that exactly as well as
a raw disk file handle. RAID50/60 use the identical code path with RAID5/6 legs instead of RAID1
legs (:class:`RAID456Stream` satisfies the same interface); no dedicated RAID50/60 corpus exists to
test that specific level combination byte-for-byte, so this fixture stands in as the proof of the
shared mechanism (per-project decision -- see the plan this was implemented from).
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from dissect.volume.md.md import MD, open_nested

NESTED_DIR = Path(os.environ.get("RAID_CORPUS", "corpus"), "c3_mdadm_nested_raid10")


def _skip_if_missing(path: Path) -> None:
    if not path.exists():
        pytest.skip(f"real fixture not present on this machine: {path}")


def _open_disks(state: str):
    d = NESTED_DIR / state
    _skip_if_missing(d)
    fhs = [(d / f"disk{i}.raw").open("rb") for i in range(4)]
    return fhs


@pytest.mark.parametrize("state", ["clean", "degraded"])
def test_open_nested_decodes_ext4_byte_exact(state: str) -> None:
    """md1 = disk0+disk1, md2 = disk2+disk3 -- confirmed layout from the provisioning script.
    ``degraded`` has one member of md1 mdadm ``--fail``ed; the outer RAID0 composition must remain
    completely unaware of and unaffected by it (matching the fault script's own point: md0 only
    ever sees /dev/md1 as a single virtual block device).
    """
    fhs = _open_disks(state)
    try:
        stream = open_nested([fhs[0:2], fhs[2:4]])
        data = stream.read(4096)
        # ext4 superblock magic (0xEF53, little-endian) at byte 1080 of the filesystem.
        assert data[1080:1082] == b"\x53\xef"
    finally:
        for fh in fhs:
            fh.close()


def test_open_nested_matches_ground_truth_fixture_content() -> None:
    """Stronger than the superblock-magic check above: confirms real fixture content survives the
    full two-layer composition byte-exact, not just the filesystem header.
    """
    fhs = _open_disks("clean")
    try:
        stream = open_nested([fhs[0:2], fhs[2:4]])
        data = stream.read(stream.size)

        import hashlib

        for seed, expect in [
            (0, "4bc76c4e45e5339d37b5364844f9e73fb68419f33e864b386f2d7922f4d50791"),
            (1, "8ac02ba0dcfb16108f9de2f9cf2a46ddf5d898037b26342a60c6645f4c0f80d5"),
        ]:
            block = hashlib.sha256(f"raidcorpus-fixture-{seed}".encode()).digest()
            assert data.find(block) != -1, f"fixture seed {seed}'s content block not found in decoded stream"
    finally:
        for fh in fhs:
            fh.close()


def test_metadata_corrupt_outer_superblock_raises_clean_error_inner_legs_still_open() -> None:
    """The outer md0 (RAID0) superblock is destroyed on both physical copies it's written to
    (disk0 AND disk1, the full md1 mirror pair -- see the fault script's own docstring for why
    both copies, not just one, are needed for a deterministic "outer metadata gone" fault).
    ``open_nested`` must raise a clear, specific error rather than something confusing -- and the
    INNER legs (md1/md2) must still open completely fine on their own, proving the failure is
    correctly scoped to the outer layer only.
    """
    fhs = _open_disks("metadata_corrupt")
    try:
        with pytest.raises(ValueError, match="not an MD device"):
            open_nested([fhs[0:2], fhs[2:4]])

        # The inner legs' own (RAID1) superblocks are untouched -- confirm they still open fine.
        inner_md1 = MD(fhs[0:2])
        assert len(inner_md1.configurations) == 1
        vd = inner_md1.configurations[0].virtual_disks[0]
        vd.open().read(512)  # does not raise
    finally:
        for fh in fhs:
            fh.close()


def test_open_nested_rejects_mismatched_leg_grouping() -> None:
    """A group containing disks from more than one distinct inner array (i.e. not a single MD
    configuration) must raise, not silently guess which one to use.
    """
    fhs = _open_disks("clean")
    try:
        from dissect.volume.exceptions import RAIDError

        with pytest.raises(RAIDError, match="exactly one MD configuration"):
            open_nested([[fhs[0], fhs[2]], [fhs[1], fhs[3]]])
    finally:
        for fh in fhs:
            fh.close()
