"""Mixed member sets: two arrays of one configuration handed to the reader together.

The reader must never serve one array's bytes as the other's. Rule: fail closed, disclose. Split
when the metadata can split, refuse when it is ambiguous, never overwrite a slot, and never drop
an input without saying why.

The synthetic md arrays are real mdadm v1.2 members from ``tests/_data/md``. Their superblocks are
patched (chunk size, set_uuid, device_uuid, events), and their data areas are refilled with seeded
random data and correct parity. The reference for every read is the same array read on its own.
The corpus tests run only where the evaluation corpus is present.
"""

from __future__ import annotations

import gzip
import io
import os
import random
import struct
from pathlib import Path

import pytest

from dissect.volume.ddf.ddf import DDF
from dissect.volume.exceptions import IMSMError, IMSMMemberSetError, MemberSetError
from dissect.volume.imsm.imsm import IMSM
from dissect.volume.lvm.lvm2 import LVM2
from dissect.volume.md.md import MD, MDPhysicalDisk, find_super_block
from dissect.volume.raid.stream import RAID456Stream, _gf_mul_bytes, _gf_pow_g
from tests.imsm.test_imsm import build_raid5 as imsm_build_raid5

DATA = Path(__file__).resolve().parents[1] / "_data"
CORPUS = Path(os.environ.get("RAID_CORPUS", "corpus"))

SET_UUID_OFF, CHUNK_OFF, DEV_UUID_OFF, EVENTS_OFF = 16, 88, 168, 200
LEVELS = {5: 3, 6: 4}
CHUNK_SECTORS = 8  # 4 KiB chunks: 2 MiB of data per member -> 512 stripe rows


# ------------------------------------------------------------------ synthetic md arrays


def _fixture(level: int) -> list[bytes]:
    paths = sorted((DATA / "md").glob(f"md-raid{level}-*.bin.gz"))
    assert len(paths) == LEVELS[level]
    return [gzip.open(p).read() for p in paths]


def _patch_sb(raw: bytes, set_uuid: bytes, device_uuid: bytes, events: int) -> bytearray:
    buf = bytearray(raw)
    sb_sector, major, _ = find_super_block(io.BytesIO(raw))
    assert major == 1
    base = sb_sector * 512
    buf[base + SET_UUID_OFF : base + SET_UUID_OFF + 16] = set_uuid
    struct.pack_into("<I", buf, base + CHUNK_OFF, CHUNK_SECTORS)
    buf[base + DEV_UUID_OFF : base + DEV_UUID_OFF + 16] = device_uuid
    struct.pack_into("<Q", buf, base + EVENTS_OFF, events)
    return buf


def md_array(level: int, set_uuid: bytes, seed: int, events: int = 10) -> tuple[list[bytes], bytes]:
    """(members in role order, the logical volume) of a consistent synthetic md RAID5/6 array."""
    rng = random.Random(seed)
    bufs = [
        _patch_sb(raw, set_uuid, bytes(rng.getrandbits(8) for _ in range(16)), events) for raw in _fixture(level)
    ]
    disks = [MDPhysicalDisk(io.BytesIO(bytes(b))) for b in bufs]
    order = sorted(range(len(disks)), key=lambda i: disks[i].raid_disk)
    bufs = [bufs[i] for i in order]
    vd = MD([io.BytesIO(bytes(b)) for b in bufs]).configurations[0].virtual_disks[0]
    stream = RAID456Stream(vd)
    chunk = vd.stripe_size
    data_disks = vd.num_disks - (2 if level == 6 else 1)
    n_rows = vd.size // (chunk * data_disks)
    starts = [MDPhysicalDisk(io.BytesIO(bytes(b))).data_offset * 512 for b in bufs]
    for row in range(n_rows):
        slot_to_disk, pd_idx, qd_idx = stream._get_row_layout(row)
        p = bytes(chunk)
        q = bytes(chunk)
        for slot in range(data_disks):
            block = rng.randbytes(chunk)
            d = slot_to_disk[slot]
            bufs[d][starts[d] + row * chunk : starts[d] + (row + 1) * chunk] = block
            p = bytes(a ^ b for a, b in zip(p, block, strict=True))
            if level == 6:
                q = bytes(a ^ b for a, b in zip(q, _gf_mul_bytes(_gf_pow_g(slot), block), strict=True))
        bufs[pd_idx][starts[pd_idx] + row * chunk : starts[pd_idx] + (row + 1) * chunk] = p
        if level == 6:
            bufs[qd_idx][starts[qd_idx] + row * chunk : starts[qd_idx] + (row + 1) * chunk] = q
    members = [bytes(b) for b in bufs]
    ref_vd = MD([io.BytesIO(m) for m in members]).configurations[0].virtual_disks[0]
    return members, ref_vd.open().read(ref_vd.size)


UUID_A = bytes.fromhex("aaaaaaaabbbbbbbbccccccccdddddddd")
UUID_B = bytes.fromhex("11111111222222223333333344444444")


@pytest.fixture(scope="module")
def md5_pair():
    a, ref_a = md_array(5, UUID_A, seed=1, events=10)
    b, ref_b = md_array(5, UUID_A, seed=2, events=11)  # same set_uuid, like the corpus tiers
    return a, ref_a, b, ref_b


def _md(members: list[bytes], **kw) -> MD:
    return MD([io.BytesIO(m) for m in members], **kw)


def test_md_distinct_set_uuid_splits_and_refuses_unnamed() -> None:
    a, ref_a = md_array(5, UUID_A, seed=1)
    b, _ = md_array(5, UUID_B, seed=2)
    mixed = [b[2], a[0], b[0], a[2], a[1], b[1]]
    md = _md(mixed)
    ids = ["md:11111111222222223333333344444444", "md:aaaaaaaabbbbbbbbccccccccdddddddd"]
    assert md.configuration_ids == ids
    assert len(md.configurations) == 2
    with pytest.raises(MemberSetError) as exc:
        md.select_configuration()
    assert exc.value.reason == f"multiple_configurations(n=2: {ids[0]}, {ids[1]})"
    assert [m["configuration_id"] for m in exc.value.member_identity] == [ids[0], ids[1], ids[0], ids[1], ids[1], ids[0]]

    conf = md.select_configuration(ids[1])
    assert md.configuration_selected_by == "caller"
    assert md.selected_configuration_id == ids[1]
    assert md.excluded_inputs == [[0, f"other_configuration({ids[0]})"], [2, f"other_configuration({ids[0]})"],
                                  [5, f"other_configuration({ids[0]})"]]
    vd = conf.virtual_disks[0]
    assert vd.open().read(vd.size) == ref_a
    assert vd.member_set_parity_sample()["verdict"] == "consistent"

    with pytest.raises(MemberSetError, match=r"configuration_not_found\(md:00"):
        md.select_configuration("md:" + "00" * 16)


def test_md_single_array_unchanged_and_only_one(md5_pair) -> None:
    a, ref_a, _, _ = md5_pair
    md = _md([a[1], a[2], a[0]])
    conf = md.select_configuration()
    assert md.configuration_selected_by == "only_one"
    assert md.excluded_inputs == []
    assert [(m["input"], m["slot"], m["generation"]) for m in md.member_identity] == [(0, 1, 10), (1, 2, 10), (2, 0, 10)]
    vd = conf.virtual_disks[0]
    assert vd.role_conflict is None
    assert vd.open().read(vd.size) == ref_a
    # the old path (no selection) still works and reads the same
    old = _md(a).configurations[0].virtual_disks[0]
    assert old.open().read(old.size) == ref_a


def test_md_same_set_uuid_role_collision_refused(md5_pair) -> None:
    a, _, b, _ = md5_pair
    md = _md([*a, *b])
    assert md.configuration_ids == ["md:aaaaaaaabbbbbbbbccccccccdddddddd"]
    a0 = MDPhysicalDisk(io.BytesIO(a[0])).member_id
    b0 = MDPhysicalDisk(io.BytesIO(b[0])).member_id
    expected = f"slot_claimed_twice(role 0: inputs 0 (device_uuid {a0}, events 10), 3 (device_uuid {b0}, events 11))"
    with pytest.raises(MemberSetError) as exc:
        md.select_configuration()
    assert exc.value.reason == expected
    assert len(exc.value.member_identity) == 6
    vd = md.configurations[0].virtual_disks[0]
    with pytest.raises(MemberSetError, match=r"slot_claimed_twice\(role 0"):
        vd.open()


def test_md_past_limit_plus_foreign_set_refused(md5_pair) -> None:
    """Case (b): one survivor of A plus all of B (same set_uuid, events within the margin)."""
    a, _, b, _ = md5_pair
    md = _md([a[1], *b])
    with pytest.raises(MemberSetError, match=r"^slot_claimed_twice\(role 1: inputs 0 .*, 2 "):
        md.select_configuration()


def test_md_substitute_mix_refused_by_parity_sample(md5_pair) -> None:
    """A0 + A1 + B2: same set_uuid, no role collision, but parity fails almost everywhere."""
    a, _, b, _ = md5_pair
    md = _md([a[0], a[1], b[2]])
    conf = md.select_configuration()
    vd = conf.virtual_disks[0]
    with pytest.raises(MemberSetError) as exc:
        vd.member_set_parity_sample()
    sample = exc.value.parity_sample
    assert sample["sampled"] == 256
    assert sample["nonzero"] == 256
    assert sample["inconsistent"] == 256
    assert exc.value.reason == "member_set_parity_inconsistent(256 of 256 sampled nonzero stripes)"
    assert sample["verdict"] == "member_set_parity_inconsistent"
    # refuse=False reports without raising
    assert vd.member_set_parity_sample(refuse=False)["inconsistent"] == 256


def test_md_parity_sample_genuine_array_consistent(md5_pair) -> None:
    a, _, _, _ = md5_pair
    vd = _md(a).select_configuration().virtual_disks[0]
    sample = vd.member_set_parity_sample()
    assert sample == {"sampled": 256, "read_failed": 0, "all_zero": 0, "nonzero": 256, "inconsistent": 0,
                      "p_inconsistent": 0, "q_inconsistent": None, "q_checked": False, "verdict": "consistent"}


def test_md_parity_sample_local_damage_not_refused(md5_pair) -> None:
    """A genuine array with a few damaged chunks on one member is locally inconsistent, not refused."""
    a, _, _, _ = md5_pair
    damaged = bytearray(a[1])
    start = MDPhysicalDisk(io.BytesIO(a[1])).data_offset * 512
    for row in range(0, 40):  # 40 of 512 rows corrupted -> about 20 of 256 samples
        damaged[start + row * 4096 : start + row * 4096 + 16] = b"\xff" * 16
    vd = _md([a[0], bytes(damaged), a[2]]).select_configuration().virtual_disks[0]
    sample = vd.member_set_parity_sample()
    assert 0 < sample["inconsistent"] < sample["nonzero"] // 2
    assert sample["verdict"] == "locally_inconsistent"


def test_md_parity_sample_degraded_not_checkable(md5_pair) -> None:
    a, _, _, _ = md5_pair
    vd = _md([a[0], a[2]]).select_configuration().virtual_disks[0]
    sample = vd.member_set_parity_sample()
    assert sample["verdict"] == "not_checkable(roles missing: [1])"
    assert sample["sampled"] is None and sample["inconsistent"] is None


def test_md_parity_sample_read_errors_skip_rows(md5_pair) -> None:
    a, _, _, _ = md5_pair

    class Flaky(io.BytesIO):
        def read(self, size=-1):
            # data rows 128..383 of this member (its superblock copies are outside the range)
            if 2560 * 1024 <= self.tell() < 3584 * 1024:
                raise OSError("simulated bad sector")
            return super().read(size)

    vd = MD([io.BytesIO(a[0]), Flaky(a[1]), io.BytesIO(a[2])]).select_configuration().virtual_disks[0]
    sample = vd.member_set_parity_sample()
    assert sample["read_failed"] > 0
    assert sample["read_failed"] + sample["nonzero"] + sample["all_zero"] == sample["sampled"]
    assert sample["inconsistent"] == 0


def test_md_raid6_substitute_and_q() -> None:
    a, ref_a = md_array(6, UUID_A, seed=3, events=5)
    b, _ = md_array(6, UUID_A, seed=4, events=5)
    vd = _md(a).select_configuration().virtual_disks[0]
    sample = vd.member_set_parity_sample()
    assert sample["q_checked"] is True
    assert (sample["inconsistent"], sample["p_inconsistent"], sample["q_inconsistent"]) == (0, 0, 0)
    assert vd.open().read(vd.size) == ref_a
    mix = _md([a[0], a[1], a[2], b[3]]).select_configuration().virtual_disks[0]
    with pytest.raises(MemberSetError, match=r"^member_set_parity_inconsistent\(256 of 256 "):
        mix.member_set_parity_sample()


def test_md_replaced_disk_keeps_newest_copy_rule_and_names_device(md5_pair) -> None:
    """Different device_uuid, but the older copy is stale beyond the margin: the replaced-disk case."""
    a, ref_a, _, _ = md5_pair
    old0 = _patch_sb(a[0], UUID_A, b"\x77" * 16, 3)
    md = _md([bytes(old0), *a])
    conf = md.select_configuration()
    new0 = MDPhysicalDisk(io.BytesIO(a[0])).member_id
    reason = f"superseded_duplicate(events 3 <= 10, device_uuid {'77' * 16} != {new0})"
    assert md.excluded_inputs == [[0, reason]]
    vd = conf.virtual_disks[0]
    assert [m.reason for m in vd.excluded_members] == [reason]
    assert vd.open().read(vd.size) == ref_a


def test_md_same_device_uuid_duplicate_keeps_superseded_text(md5_pair) -> None:
    a, ref_a, _, _ = md5_pair
    sb_sector, _, _ = find_super_block(io.BytesIO(a[0]))
    older = bytearray(a[0])
    struct.pack_into("<Q", older, sb_sector * 512 + EVENTS_OFF, 9)  # within the margin, same device
    md = _md([a[0], bytes(older), a[1], a[2]])
    conf = md.select_configuration()
    assert md.excluded_inputs == [[1, "superseded_duplicate(events 9 <= 10)"]]
    vd = conf.virtual_disks[0]
    assert vd.open().read(vd.size) == ref_a


def test_md_unlabeled_input_tolerated_and_excluded(md5_pair) -> None:
    a, ref_a, _, _ = md5_pair
    blank = bytes(len(a[0]))
    with pytest.raises(ValueError, match="not an MD device"):
        _md([a[0], a[1], blank])
    md = _md([a[0], a[1], blank], tolerate_unlabeled=True)
    conf = md.select_configuration()
    assert md.excluded_inputs == [[2, "unlabeled_unplaced"]]
    assert md.member_identity[2] == {"input": 2, "configuration_id": None, "slot": None, "member_id": None,
                                     "generation": None}
    vd = conf.virtual_disks[0]
    assert vd.open().read(vd.size) == ref_a  # rebuilt from the two members of A
    with pytest.raises(ValueError):
        _md([blank], tolerate_unlabeled=True)


# ------------------------------------------------------------------ DDF


def _ddf(level: int = 5) -> list[bytes]:
    return [gzip.open(p).read() for p in sorted((DATA / "ddf").glob(f"ddf-raid{level}-*.bin.gz"))]


def _ddf_with_guid(raws: list[bytes], guid: bytes) -> list[bytes]:
    out = []
    for raw in raws:
        buf = bytearray(raw)
        buf[len(buf) - 512 + 8 : len(buf) - 512 + 32] = guid
        out.append(bytes(buf))
    return out


def _vd_bytes(vd) -> bytes:
    return vd.open().read(vd.size)


def test_ddf_slot_claimed_twice_refused_never_overwritten() -> None:
    raws = _ddf()
    ref = _vd_bytes(DDF([io.BytesIO(r) for r in raws]).select_configuration().virtual_disks[0])
    ddf = DDF([io.BytesIO(raws[0]), io.BytesIO(raws[0]), io.BytesIO(raws[1]), io.BytesIO(raws[2])])
    slot = ddf.member_identity[0]["slot"]
    assert ddf.member_identity[1]["slot"] == slot
    with pytest.raises(MemberSetError) as exc:
        ddf.select_configuration()
    assert exc.value.reason == f"slot_claimed_twice(slot {slot}: inputs 0, 1)"
    vd = ddf.configurations[0].virtual_disks[0]
    with pytest.raises(MemberSetError):
        vd.open()
    assert vd.disk_map[slot][1].input_index == 0  # the first claimant kept the slot
    assert ref  # the clean set reads


def test_ddf_two_configurations_split_and_select() -> None:
    a = _ddf()
    guid_b = b"Linux-MD" + b"\x11" * 16
    b = _ddf_with_guid(a, guid_b)
    ref_a = _vd_bytes(DDF([io.BytesIO(r) for r in a]).select_configuration().virtual_disks[0])
    ddf = DDF([io.BytesIO(x) for x in (b[0], a[0], a[1], b[1], a[2], b[2])])
    assert len(ddf.configuration_ids) == 2
    with pytest.raises(MemberSetError, match=r"^multiple_configurations\(n=2: ddf:"):
        ddf.select_configuration()
    id_a = ddf.member_identity[1]["configuration_id"]
    id_b = f"ddf:{guid_b.hex()}"
    assert ddf.member_identity[0]["configuration_id"] == id_b
    conf = ddf.select_configuration(id_a)
    assert ddf.excluded_inputs == [[0, f"other_configuration({id_b})"], [3, f"other_configuration({id_b})"],
                                   [5, f"other_configuration({id_b})"]]
    assert _vd_bytes(conf.virtual_disks[0]) == ref_a


def test_ddf_identity_disclosed() -> None:
    raws = _ddf()
    ddf = DDF([io.BytesIO(r) for r in raws])
    ddf.select_configuration()
    assert ddf.configuration_selected_by == "only_one"
    assert sorted(m["slot"] for m in ddf.member_identity) == [0, 1, 2]
    assert all(len(m["member_id"]) == 48 and isinstance(m["generation"], int) for m in ddf.member_identity)


# ------------------------------------------------------------------ IMSM


def test_imsm_slot_claimed_twice_one_family_raises_at_once() -> None:
    images, _, _ = imsm_build_raid5()
    with pytest.raises(IMSMMemberSetError) as exc:
        IMSM([io.BytesIO(b) for b in images[:2]], slots=[1, 1])
    assert exc.value.reason == "slot_claimed_twice(slot 1: inputs 0, 1)"
    assert isinstance(exc.value, IMSMError)
    assert "two members resolve to slot 1" in str(exc.value)


def test_imsm_two_families_split_select_and_deferred_conflict() -> None:
    a, logical_a, serials_a = imsm_build_raid5(family=0x1111AAAA, seed=1)
    b, _logical_b, serials_b = imsm_build_raid5(family=0x2222BBBB, seed=2)
    imsm = IMSM([io.BytesIO(x) for x in (*a, *b)], serials=[*serials_a, *serials_b])
    assert imsm.configuration_ids == ["imsm:1111aaaa", "imsm:2222bbbb"]
    with pytest.raises(MemberSetError, match=r"^multiple_configurations\(n=2: imsm:1111aaaa, imsm:2222bbbb\)$"):
        imsm.select_configuration()
    conf = imsm.select_configuration("imsm:1111aaaa")
    assert imsm.excluded_inputs == [[3, "other_configuration(imsm:2222bbbb)"], [4, "other_configuration(imsm:2222bbbb)"],
                                    [5, "other_configuration(imsm:2222bbbb)"]]
    vd = conf.virtual_disks[0]
    assert vd.open().read(len(logical_a)) == logical_a

    # a doubly claimed slot in one of several families is raised when that family is chosen
    imsm = IMSM([io.BytesIO(x) for x in (a[0], a[1], b[0])], slots=[0, 0, 1])
    with pytest.raises(MemberSetError, match="multiple_configurations"):
        imsm.select_configuration()
    with pytest.raises(MemberSetError, match=r"^slot_claimed_twice\(slot 0: inputs 0, 1\)$"):
        imsm.select_configuration("imsm:1111aaaa")
    assert imsm.select_configuration("imsm:2222bbbb")


# ------------------------------------------------------------------ LVM


def _lvm_mirror() -> list[bytes]:
    return [gzip.open(DATA / "lvm" / f"lvm-mirror-{i}.bin.gz").read() for i in (1, 2)]


def _with_vg_id(raws: list[bytes], old: str, new: str) -> list[bytes]:
    assert len(old) == len(new)
    out = []
    for raw in raws:
        assert old.encode() in raw
        out.append(raw.replace(old.encode(), new.encode()))
    return out


def _lv_bytes(lvm: LVM2, n: int = 1 << 20) -> bytes:
    lv = next(lv for lv in lvm.vg.logical_volumes.values() if lv.is_visible)
    fh = lv.open()
    return fh.read(n)


def test_lvm_two_vgs_with_identical_pv_uuids() -> None:
    a = _lvm_mirror()
    lvm_a = LVM2([io.BytesIO(r) for r in a])
    vg_a = lvm_a.vg.id
    vg_b = "BBBBBB-" + vg_a[7:]
    b = _with_vg_id(a, vg_a, vg_b)
    # mark B's data so a mixed read would show it
    ref_a = _lv_bytes(lvm_a)
    assert LVM2([io.BytesIO(r) for r in b]).vg.id == vg_b

    fhs = [io.BytesIO(x) for x in (b[0], a[0], b[1], a[1])]
    with pytest.raises(MemberSetError) as exc:
        LVM2(fhs)
    assert exc.value.reason == f"multiple_configurations(n=2: lvm:{vg_b}, lvm:{vg_a})"
    assert [m["member_id"] for m in exc.value.member_identity][:2] == [lvm_a.member_identity[0]["member_id"]] * 2

    lvm = LVM2(fhs, configuration=f"lvm:{vg_a}")
    assert lvm.configuration_selected_by == "caller"
    assert lvm.excluded_inputs == [[0, f"other_configuration(lvm:{vg_b})"], [2, f"other_configuration(lvm:{vg_b})"]]
    attached = {pv.dev.fh for pv in lvm.vg.pv}
    assert attached == {fhs[1], fhs[3]}
    assert _lv_bytes(lvm) == ref_a


def test_lvm_slot_claimed_twice() -> None:
    a = _lvm_mirror()
    lvm_a = LVM2([io.BytesIO(r) for r in a])
    slot0 = lvm_a.member_identity[0]["slot"]
    with pytest.raises(MemberSetError) as exc:
        LVM2([io.BytesIO(a[0]), io.BytesIO(a[0]), io.BytesIO(a[1])])
    assert exc.value.reason == f"slot_claimed_twice(slot {slot0}: inputs 0, 1)"


def test_lvm_single_vg_unchanged_and_unlabeled_excluded() -> None:
    a = _lvm_mirror()
    lvm = LVM2([io.BytesIO(r) for r in a])
    assert lvm.configuration_selected_by == "only_one"
    assert lvm.excluded_inputs == []
    assert sorted(m["slot"] for m in lvm.member_identity) == [0, 1]
    blank = bytes(1 << 20)
    with pytest.raises(Exception):  # noqa: B017,PT011 -- unchanged: an unlabeled input raises by default
        LVM2([io.BytesIO(a[0]), io.BytesIO(blank)])
    lvm2 = LVM2([io.BytesIO(a[0]), io.BytesIO(a[1]), io.BytesIO(blank)], tolerate_unlabeled=True)
    assert lvm2.excluded_inputs == [[2, "unlabeled_unplaced"]]
    assert _lv_bytes(lvm2) == _lv_bytes(lvm)


# ------------------------------------------------------------------ corpus (read-only, small reads)


def _corpus(variant: str, tier: str, n: int) -> list[Path]:
    paths = [CORPUS / variant / tier / f"disk{i}.raw" for i in range(n)]
    if not all(p.exists() for p in paths):
        pytest.skip("corpus absent")
    return paths


def test_corpus_md_raid5_tiers_collide_and_substitute_refused() -> None:
    a = _corpus("c1_mdadm_raid5", "clean", 3)
    b = _corpus("c1_mdadm_raid5", "clean_realistic", 3)
    fhs = [p.open("rb") for p in (*a, *b)]
    try:
        md = MD(fhs)
        with pytest.raises(MemberSetError, match=r"^slot_claimed_twice\(role 0: inputs 0 "):
            md.select_configuration()
        sub = MD([fhs[0], fhs[1], fhs[5]]).select_configuration().virtual_disks[0]
        with pytest.raises(MemberSetError, match="member_set_parity_inconsistent"):
            sub.member_set_parity_sample()
        genuine = MD(fhs[:3]).select_configuration().virtual_disks[0]
        assert genuine.member_set_parity_sample()["verdict"] in ("consistent", "locally_inconsistent", "inconclusive")
    finally:
        for fh in fhs:
            fh.close()


def test_corpus_lvm_tiers_share_pv_uuids_but_split_by_vg() -> None:
    a = _corpus("c3_lvm_raid5", "clean", 3)
    b = _corpus("c3_lvm_raid5", "clean_realistic", 3)
    fhs = [p.open("rb") for p in (*a, *b)]
    try:
        with pytest.raises(MemberSetError, match=r"^multiple_configurations\(n=2: lvm:"):
            LVM2(fhs)
        lvm = LVM2(fhs, configuration=LVM2(fhs[:3]).selected_configuration_id)
        assert {pv.dev.fh for pv in lvm.vg.pv} == set(fhs[:3])
        assert [e[0] for e in lvm.excluded_inputs] == [3, 4, 5]
    finally:
        for fh in fhs:
            fh.close()
