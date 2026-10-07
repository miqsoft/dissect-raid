"""A member whose DDF anchor or LVM2 mda header cannot be READ is scanned for a verified copy.

Both readers used to refuse the whole array when the DDF anchor (the last sector of every member) or the
LVM2 mda header (the first sector of every metadata area) was unreadable on every member, although the DDF header
copies and the LVM2 VG texts they point at were intact. The rule now:

- DDF: an anchor that raises ``OSError`` is replaced by the first header copy, scanning backwards from the end,
  that verifies on its own (signature, CRC, primary/secondary type, its own LBA field) and agrees byte for byte
  (but for CRC and type) with its partner copy when that reads. A readable anchor with a wrong signature is NOT
  scanned for (it still means "not a DDF member"). No verified copy, or copies that disagree: the anchor's error.
- LVM2: an mda header that raises ``OSError`` is replaced by the newest VG text of that metadata area (as pvck
  finds it), accepted only when it reads in full, parses, names this PV, every copy of its seqno is identical,
  no newer text is cut by an unreadable sector, and the sector where the next text would start reads. Across the
  PVs, a scanned text is used only when it equals the text the header-read PVs of its VG hold (or, with none,
  every other scanned PV's): otherwise that PV is dropped ``member_metadata_unreadable``, as before.
- Without an unreadable anchor / mda header nothing changes.
"""

from __future__ import annotations

import io
import struct

import pytest

from dissect.volume.ddf.ddf import DDF, DDFPhysicalDisk, ddf_header_crc, scan_for_header
from dissect.volume.exceptions import DDFError
from dissect.volume.lvm.lvm2 import LVM2
from dissect.volume.lvm.physical import LVM2Device, scan_metadata_area
from tests.raid.test_unreadable_member_metadata import Unreadable, _ddf_layout
from tests.raid.test_mix_member_set import _ddf, _lv_bytes, _lvm_mirror, _vd_bytes

# ------------------------------------------------------------------ DDF


def _ref(raws: list[bytes]) -> bytes:
    return _vd_bytes(DDF([io.BytesIO(r) for r in raws]).select_configuration().virtual_disks[0])


def test_ddf_crc_formula_matches_every_fixture_header() -> None:
    for raw in _ddf():
        lay = _ddf_layout(raw)
        for off in (lay["anchor"][0], lay["primary"][0], lay["secondary"][0]):
            hdr = raw[off : off + 512]
            assert struct.unpack(">I", hdr[4:8])[0] == ddf_header_crc(hdr)


def test_ddf_unreadable_anchor_on_every_member_scans_primary_copy() -> None:
    raws = _ddf()
    ref = _ref(raws)
    lays = [_ddf_layout(r) for r in raws]
    ddf = DDF([Unreadable(r, [lay["anchor"]]) for r, lay in zip(raws, lays, strict=True)], tolerate_unlabeled=True)
    conf = ddf.select_configuration()
    assert ddf.excluded_inputs == []
    assert sorted(ddf.metadata_scanned_inputs) == [0, 1, 2]
    for i, lay in enumerate(lays):
        info = ddf.metadata_scanned_inputs[i]
        assert info["anchor_source"] == f"scan:primary@{lay['primary'][0] // 512}"
        assert info["partner"] == "agrees"
        assert info["anchor_read_error"].startswith("OSError: simulated bad sector")
    assert _vd_bytes(conf.virtual_disks[0]) == ref
    # the same members with their anchors: identity and generation unchanged
    plain = DDF([io.BytesIO(r) for r in raws])
    assert ddf.member_identity == plain.member_identity
    assert plain.metadata_scanned_inputs == {}


def test_ddf_scan_without_tolerate_unlabeled() -> None:
    raws = _ddf()
    lays = [_ddf_layout(r) for r in raws]
    ddf = DDF([Unreadable(r, [lay["anchor"]]) for r, lay in zip(raws, lays, strict=True)])
    assert _vd_bytes(ddf.select_configuration().virtual_disks[0]) == _ref(raws)


def test_ddf_anchor_and_primary_unreadable_scans_secondary_copy() -> None:
    raws = _ddf()
    lays = [_ddf_layout(r) for r in raws]
    fhs = [Unreadable(r, [lay["anchor"], lay["primary"]]) for r, lay in zip(raws, lays, strict=True)]
    ddf = DDF(fhs, tolerate_unlabeled=True)
    conf = ddf.select_configuration()
    for i, lay in enumerate(lays):
        assert ddf.metadata_scanned_inputs[i]["anchor_source"] == f"scan:secondary@{lay['secondary'][0] // 512}"
        assert ddf.metadata_scanned_inputs[i]["partner"] == "unreadable"
    assert {pd.active_header for pd in conf.physical_disks} == {"secondary"}
    assert _vd_bytes(conf.virtual_disks[0]) == _ref(raws)


def _rewrite_header(raw: bytearray, off: int, seq: int) -> None:
    raw[off + 40 : off + 44] = struct.pack(">I", seq)
    raw[off + 4 : off + 8] = struct.pack(">I", ddf_header_crc(bytes(raw[off : off + 512])))


def test_ddf_copies_that_disagree_are_never_used() -> None:
    raws = [bytearray(r) for r in _ddf()]
    for raw in raws:
        lay = _ddf_layout(bytes(raw))
        off = lay["secondary"][0]
        seq = struct.unpack(">I", raw[off + 40 : off + 44])[0]
        _rewrite_header(raw, off, seq + 1)  # a valid secondary copy of another generation
    raws = [bytes(r) for r in raws]
    lay = _ddf_layout(raws[0])
    assert scan_for_header(Unreadable(raws[0], [lay["anchor"]])) is None
    with pytest.raises(OSError, match="simulated bad sector"):
        DDF([Unreadable(r, [_ddf_layout(r)["anchor"]]) for r in raws], tolerate_unlabeled=True)
    # with its anchor readable the member reads as before (the scan is never consulted)
    assert DDF([io.BytesIO(r) for r in raws]).metadata_scanned_inputs == {}


def test_ddf_copy_with_bad_crc_is_skipped() -> None:
    raw = bytearray(_ddf()[0])
    lay = _ddf_layout(bytes(raw))
    raw[lay["primary"][0] + 60] ^= 0xFF  # inside the primary copy, its CRC no longer holds
    scan = scan_for_header(Unreadable(bytes(raw), [lay["anchor"]]))
    assert scan["type"] == "secondary"
    assert scan["partner"] == "not_a_header_copy"


def test_ddf_readable_anchor_with_wrong_signature_is_not_scanned() -> None:
    raw = bytearray(_ddf()[0])
    raw[-512:-508] = b"\xff\xff\xff\xff"  # the metadata_corrupt tier's overwrite: readable, not a DDF anchor
    with pytest.raises(DDFError, match="Invalid DDF anchor header"):
        DDFPhysicalDisk(io.BytesIO(bytes(raw)))


def test_ddf_scan_limit_bounds_the_search() -> None:
    raw = _ddf()[0]
    lay = _ddf_layout(raw)
    fh = Unreadable(raw, [lay["anchor"]])
    assert scan_for_header(fh, limit=1024 * 1024) is None  # the primary copy lies 16 MiB before the end
    assert scan_for_header(fh)["type"] == "primary"


# ------------------------------------------------------------------ LVM2

MDA_HEADER = (4096, 4608)  # the mda header sector of the fixtures (mda at 4096)


def _text_span(raw: bytes) -> tuple[int, int]:
    """(absolute offset, size with NUL) of the text the fixture's mda header points at"""
    dev = LVM2Device(io.BytesIO(raw))
    hdr, rl = dev._metadata_areas[0]
    return hdr.start + rl[0].offset, rl[0].size


def test_lvm_scan_finds_the_header_pointed_text_on_every_fixture() -> None:
    import gzip

    from tests.raid.test_mix_member_set import DATA

    for p in sorted((DATA / "lvm").glob("*.bin.gz")):
        raw = gzip.open(p).read()
        dev = LVM2Device(io.BytesIO(raw))
        hdr, rl = dev._metadata_areas[0]
        scan = scan_metadata_area(io.BytesIO(raw), hdr.start, hdr.size, dev.id)
        assert scan is not None, p
        assert scan["offset"] == rl[0].offset and scan["size"] == rl[0].size, p
        assert scan["text"] == dev.metadata["_raw"].encode(), p


def test_lvm_unreadable_mda_header_one_pv_scans_and_agrees() -> None:
    a = _lvm_mirror()
    ref = _lv_bytes(LVM2([io.BytesIO(r) for r in a]))
    lvm = LVM2([Unreadable(a[0], [MDA_HEADER]), io.BytesIO(a[1])], tolerate_unlabeled=True)
    assert lvm.excluded_inputs == []
    info = lvm.metadata_scanned_inputs[0]
    assert info["check"] == "agrees with input 1 (header read)"
    assert info["mda_header_read_error"].startswith("OSError: simulated bad sector")
    assert _lv_bytes(lvm) == ref


def test_lvm_unreadable_mda_header_every_pv_scans_and_agrees() -> None:
    a = _lvm_mirror()
    ref = _lv_bytes(LVM2([io.BytesIO(r) for r in a]))
    plain = LVM2([io.BytesIO(r) for r in a])
    lvm = LVM2([Unreadable(r, [MDA_HEADER]) for r in a], tolerate_unlabeled=True)
    assert sorted(lvm.metadata_scanned_inputs) == [0, 1]
    assert lvm.metadata_scanned_inputs[0]["check"] == "agrees with every other scanned PV of the VG (1)"
    assert lvm.member_identity == plain.member_identity
    assert _lv_bytes(lvm) == ref
    assert plain.metadata_scanned_inputs == {}


def test_lvm_successor_sector_unreadable_refuses_the_scan() -> None:
    a = _lvm_mirror()
    off, size = _text_span(a[0])
    nxt = off + size + (-(off + size) % 512)
    bad = [MDA_HEADER, (nxt, nxt + 512)]  # a newer text could start there
    with pytest.raises(OSError, match="simulated bad sector"):
        LVM2([Unreadable(r, bad) for r in a], tolerate_unlabeled=True)


def _with_newer_text(raw: bytes, cut: bool = False) -> tuple[bytes, int]:
    """raw with a copy of its current text, seqno + 1, written where the next text would start"""
    off, size = _text_span(raw)
    text = raw[off : off + size - 1]
    seq = int(text.split(b"\nseqno = ", 1)[1].split(b"\n", 1)[0])
    newer = text.replace(f"\nseqno = {seq}\n".encode(), f"\nseqno = {seq + 1}\n".encode(), 1) + b"\0"
    nxt = off + size + (-(off + size) % 512)
    buf = bytearray(raw)
    buf[nxt : nxt + len(newer)] = newer
    return bytes(buf), nxt


def test_lvm_scanned_newer_text_that_disagrees_drops_the_pv() -> None:
    a = _lvm_mirror()
    ref = _lv_bytes(LVM2([io.BytesIO(r) for r in a]))
    newer, _ = _with_newer_text(a[0])
    lvm = LVM2([Unreadable(newer, [MDA_HEADER]), io.BytesIO(a[1])], tolerate_unlabeled=True)
    assert lvm.excluded_inputs == [[0, "member_metadata_unreadable"]]
    assert lvm.metadata_scanned_inputs == {}
    assert _lv_bytes(lvm) == ref  # the mirror's other leg, as before the scan


def test_lvm_cut_newer_text_refuses_the_scan() -> None:
    a = _lvm_mirror()
    newer, nxt = _with_newer_text(a[0])
    fh = Unreadable(newer, [MDA_HEADER, (nxt + 512, nxt + 1024)])  # the newer text's second sector
    dev_id = LVM2Device(io.BytesIO(a[0])).id
    assert scan_metadata_area(fh, 4096, 1044480, dev_id) is None
    whole = scan_metadata_area(Unreadable(newer, [MDA_HEADER]), 4096, 1044480, dev_id)
    vg = next(v for v in LVM2Device(io.BytesIO(a[0])).metadata.values() if isinstance(v, dict))
    assert whole["seqno"] == int(vg["seqno"]) + 1 and whole["offset"] == nxt - 4096


def test_lvm_two_different_copies_of_one_seqno_refuse_the_scan() -> None:
    a = _lvm_mirror()
    off, size = _text_span(a[0])
    text = a[0][off : off + size - 1]
    other = text.replace(b"\nstatus = ", b"\nstatus  = ", 1) + b"\0"  # same seqno, other bytes
    nxt = off + size + (-(off + size) % 512)
    buf = bytearray(a[0])
    buf[nxt + 512 : nxt + 512 + len(other)] = other
    dev_id = LVM2Device(io.BytesIO(a[0])).id
    assert scan_metadata_area(Unreadable(bytes(buf), [MDA_HEADER]), 4096, 1044480, dev_id) is None


def test_lvm_text_naming_another_pv_is_not_a_candidate() -> None:
    a = _lvm_mirror()
    assert scan_metadata_area(Unreadable(a[0], [MDA_HEADER]), 4096, 1044480, "X" * 32) is None
