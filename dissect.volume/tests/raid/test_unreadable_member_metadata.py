"""One member's OWN metadata is unreadable while the set is within its redundancy.

In earlier versions, one unreadable sector inside one member's md superblock, DDF anchor / header copy,
IMSM MPB or LVM2 label / mda header made the whole array refuse, although the other members and the
parity rebuild every byte. The rule now (with ``tolerate_unlabeled=True``, as the evaluation harness
calls the readers):

- a read error (``OSError``) inside a member's own metadata makes that member ABSENT: it is excluded as
  ``member_metadata_unreadable``, never guessed, and its role is rebuilt from the redundancy where the
  level allows (the read returns the clean bytes);
- DDF first falls back to the member's secondary header copy (and its sections) before dropping it;
- without ``tolerate_unlabeled`` and past the redundancy (no member left) the behaviour is unchanged:
  the first member's own error is raised.

The unreadable sectors are simulated with a wrapper that raises ``OSError`` for any read overlapping a
range, as a ddrescue mapfile adapter does for an imaged member.
"""

from __future__ import annotations

import io

import pytest

from dissect.volume.ddf.ddf import DDF, DDFPhysicalDisk
from dissect.volume.exceptions import DDFError
from dissect.volume.imsm.imsm import IMSM
from dissect.volume.lvm.lvm2 import LVM2
from dissect.volume.md.md import MD, find_super_block
from tests.imsm.test_imsm import build_raid5 as imsm_build_raid5
from tests.raid.test_mix_member_set import UUID_A, _ddf, _lv_bytes, _lvm_mirror, _vd_bytes, md_array


class Unreadable(io.RawIOBase):
    """A seekable view of ``data`` whose reads overlapping any ``[start, end)`` of ``bad`` raise OSError."""

    def __init__(self, data: bytes, bad: list[tuple[int, int]]):
        self._b = io.BytesIO(data)
        self._bad = bad

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def seek(self, off: int, whence: int = io.SEEK_SET) -> int:
        return self._b.seek(off, whence)

    def tell(self) -> int:
        return self._b.tell()

    def read(self, size: int = -1) -> bytes:
        start = self._b.tell()
        end = start + (size if size is not None and size >= 0 else len(self._b.getbuffer()) - start)
        for s, e in self._bad:
            if start < e and end > s:
                raise OSError(f"simulated bad sector: read [{start}:{end}) overlaps [{s}:{e})")
        return self._b.read(size)

    def readinto(self, b) -> int:
        data = self.read(len(b))
        b[: len(data)] = data
        return len(data)


def _sb_range(member: bytes) -> tuple[int, int]:
    sector, _, _ = find_super_block(io.BytesIO(member))
    return sector * 512, sector * 512 + 4096


# ------------------------------------------------------------------ md


def test_md_unreadable_superblock_within_redundancy_drops_member() -> None:
    members, ref = md_array(5, UUID_A, seed=7)
    fhs = [Unreadable(members[0], [_sb_range(members[0])]), io.BytesIO(members[1]), io.BytesIO(members[2])]
    with pytest.raises(OSError, match="simulated bad sector"):
        MD(fhs)  # without tolerate_unlabeled: unchanged
    md = MD([Unreadable(members[0], [_sb_range(members[0])]), io.BytesIO(members[1]), io.BytesIO(members[2])],
            tolerate_unlabeled=True)
    conf = md.select_configuration()
    assert md.excluded_inputs == [[0, "member_metadata_unreadable"]]
    assert md.member_identity[0]["configuration_id"] is None
    assert md.metadata_unreadable_inputs[0].startswith("OSError: simulated bad sector")
    vd = conf.virtual_disks[0]
    assert len(vd.disk_map) == 2
    assert vd.open().read(vd.size) == ref  # rebuilt from the two readable members


def test_md_unreadable_superblock_every_member_raises_first_error() -> None:
    members, _ = md_array(5, UUID_A, seed=7)
    with pytest.raises(OSError, match="simulated bad sector"):
        MD([Unreadable(m, [_sb_range(m)]) for m in members], tolerate_unlabeled=True)


def test_md_unlabeled_still_unlabeled_unplaced() -> None:
    members, ref = md_array(5, UUID_A, seed=7)
    md = MD([io.BytesIO(bytes(len(members[0]))), io.BytesIO(members[1]), io.BytesIO(members[2])],
            tolerate_unlabeled=True)
    md.select_configuration()
    assert md.excluded_inputs == [[0, "unlabeled_unplaced"]]
    assert md.metadata_unreadable_inputs == {}


# ------------------------------------------------------------------ DDF


def _ddf_layout(raw: bytes) -> dict:
    pd = DDFPhysicalDisk(io.BytesIO(raw))
    ss = pd.sector_size
    an = pd.anchor
    sec_len = max(
        an.Controller_Data_Section + 1,
        an.Physical_Disk_Records_Section + an.Physical_Disk_Records_Section_Length,
        an.Virtual_Disk_Records_Section + an.Virtual_Disk_Records_Section_Length,
        an.Configuration_Records_Section + an.Configuration_Records_Section_Length,
        an.Physical_Disk_Data_Section + an.Physical_Disk_Data_Section_Length,
    ) * ss
    return {
        "anchor": (len(raw) - ss, len(raw)),
        "primary": (pd.primary_header_offset, pd.primary_header_offset + sec_len),
        "secondary": (pd.secondary_header_offset, pd.secondary_header_offset + sec_len),
    }


def test_ddf_unreadable_anchor_within_redundancy_drops_member() -> None:
    # an unreadable anchor alone is replaced by a verified header copy
    # (tests/raid/test_metadata_scan.py); the member is dropped when no header copy reads either
    raws = _ddf()
    ref = _vd_bytes(DDF([io.BytesIO(r) for r in raws]).select_configuration().virtual_disks[0])
    lay = _ddf_layout(raws[0])
    bad = [lay["anchor"], lay["primary"], lay["secondary"]]
    ddf = DDF([Unreadable(raws[0], bad), io.BytesIO(raws[1]), io.BytesIO(raws[2])],
              tolerate_unlabeled=True)
    conf = ddf.select_configuration()
    assert ddf.excluded_inputs == [[0, "member_metadata_unreadable"]]
    assert _vd_bytes(conf.virtual_disks[0]) == ref
    with pytest.raises(OSError):
        DDF([Unreadable(raws[0], bad), io.BytesIO(raws[1]), io.BytesIO(raws[2])])


def test_ddf_unreadable_primary_header_on_every_member_reads_secondary() -> None:
    raws = _ddf()
    ref = _vd_bytes(DDF([io.BytesIO(r) for r in raws]).select_configuration().virtual_disks[0])
    fhs = [Unreadable(r, [_ddf_layout(r)["primary"]]) for r in raws]
    ddf = DDF(fhs, tolerate_unlabeled=True)
    conf = ddf.select_configuration()
    assert ddf.excluded_inputs == []
    pds = conf.physical_disks
    assert {pd.active_header for pd in pds} == {"secondary"}
    assert all(pd.header_fallback_reason.startswith("OSError: simulated bad sector") for pd in pds)
    assert _vd_bytes(conf.virtual_disks[0]) == ref
    # no tolerate needed: the fallback is the member's own second copy, not a dropped member
    assert _vd_bytes(DDF([Unreadable(r, [_ddf_layout(r)["primary"]]) for r in raws])
                     .select_configuration().virtual_disks[0]) == ref


def test_ddf_both_header_copies_unreadable_one_member_drops_it() -> None:
    raws = _ddf()
    ref = _vd_bytes(DDF([io.BytesIO(r) for r in raws]).select_configuration().virtual_disks[0])
    lay = _ddf_layout(raws[0])
    ddf = DDF([Unreadable(raws[0], [lay["primary"], lay["secondary"]]), io.BytesIO(raws[1]), io.BytesIO(raws[2])],
              tolerate_unlabeled=True)
    conf = ddf.select_configuration()
    assert ddf.excluded_inputs == [[0, "member_metadata_unreadable"]]
    assert _vd_bytes(conf.virtual_disks[0]) == ref


def test_ddf_both_header_copies_unreadable_everywhere_raises() -> None:
    raws = _ddf()
    with pytest.raises(OSError, match="simulated bad sector"):
        DDF([Unreadable(r, [_ddf_layout(r)["primary"], _ddf_layout(r)["secondary"]]) for r in raws],
            tolerate_unlabeled=True)


def test_ddf_invalid_section_signature_names_the_section() -> None:
    raw = bytearray(_ddf()[0])
    pd = DDFPhysicalDisk(io.BytesIO(bytes(raw)))
    for off in (pd.primary_header_offset, pd.secondary_header_offset):
        cd = off + pd.anchor.Controller_Data_Section * pd.sector_size
        raw[cd : cd + 4] = b"\0\0\0\0"
    with pytest.raises(DDFError, match=r"^Invalid Controller_Data header"):
        DDFPhysicalDisk(io.BytesIO(bytes(raw)))


# ------------------------------------------------------------------ IMSM


def test_imsm_unreadable_mpb_within_redundancy_drops_member() -> None:
    images, logical, serials = imsm_build_raid5()  # images are not in slot order: placed by serial
    size = len(images[0])
    bad = [(size - 4096, size)]
    imsm = IMSM([Unreadable(images[0], bad), io.BytesIO(images[1]), io.BytesIO(images[2])], serials=serials,
                tolerate_unlabeled=True)
    conf = imsm.select_configuration()
    assert imsm.excluded_inputs == [[0, "member_metadata_unreadable"]]
    vd = conf.virtual_disks[0]
    assert vd.open().read(len(logical)) == logical
    with pytest.raises(OSError):
        IMSM([Unreadable(images[0], bad), io.BytesIO(images[1]), io.BytesIO(images[2])], serials=serials)


# ------------------------------------------------------------------ LVM


@pytest.mark.parametrize("bad", [(0, 4096), (4096, 8192)], ids=["pv_label", "mda_header"])
def test_lvm_unreadable_label_or_mda_header_drops_pv(bad) -> None:
    a = _lvm_mirror()
    ref = _lv_bytes(LVM2([io.BytesIO(r) for r in a]))
    lvm = LVM2([Unreadable(a[0], [bad]), io.BytesIO(a[1])], tolerate_unlabeled=True)
    assert lvm.excluded_inputs == [[0, "member_metadata_unreadable"]]
    assert _lv_bytes(lvm) == ref  # the mirror's other leg
    with pytest.raises(OSError):
        LVM2([Unreadable(a[0], [bad]), io.BytesIO(a[1])])
    with pytest.raises(OSError):
        LVM2([Unreadable(r, [bad]) for r in a], tolerate_unlabeled=True)
