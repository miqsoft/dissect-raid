"""IMSM slot inference without identity context (``infer_slots=True``).

The volume content is a real ext4 file system with ``metadata_csum`` made by ``mke2fs`` 1.47.0
(2 MiB, 1 KiB blocks, 4 groups, 134 inodes; deterministic recipe: a fixture script in the
evaluation repository; image sha256 FIXTURE_SHA256).
``tests/imsm/data/ext4_csum_2m.runs`` (a plain file: tests/_data is LFS-tracked) stores its non-zero
64-byte runs (format: ``EXT4RUNS``, u64 size, u32 count, then per run u32 offset, u32 length, bytes). It is striped into a synthetic
3-member IMSM RAID5 (left-asymmetric, 4 KiB chunk) with the MPB writer of ``test_imsm.py``.
"""

from __future__ import annotations

import io
import itertools
import struct
from pathlib import Path

import pytest

from dissect.volume.exceptions import IMSMError
from dissect.volume.imsm import infer
from dissect.volume.imsm.imsm import IMSM
from dissect.volume.raid.stream import PartialRead, UnrecoverableRange
from tests.imsm.test_imsm import SECTOR, _mpb_bytes, _place_mpb, build_raid5

FIXTURE = Path(__file__).resolve().parent / "data" / "ext4_csum_2m.runs"  # plain file, outside the LFS-tracked tests/_data
FIXTURE_SHA256 = "28494009644e23d04dcd4f19c32afd6a243795bd64f076f54c7c289951173838"
SERIALS = [b"B3X8T1W60D", b"H5N4C2Z77F", b"K7R2M9Q41P"]
ORDS = (2, 0, 1)  # slot s holds disk-table record ORDS[s]
CHUNK_SECTORS = 8


def load_ext4() -> bytes:
    raw = FIXTURE.read_bytes()
    assert raw[:8] == b"EXT4RUNS"
    size, count = struct.unpack_from("<QI", raw, 8)
    buf = bytearray(size)
    off = 20
    for _ in range(count):
        o, n = struct.unpack_from("<II", raw, off)
        buf[o : o + n] = raw[off + 8 : off + 8 + n]
        off += 8 + n
    import hashlib

    assert hashlib.sha256(buf).hexdigest() == FIXTURE_SHA256
    return bytes(buf)


def stripe(logical: bytes, ords: tuple[int, ...] = ORDS, chunk_sectors: int = CHUNK_SECTORS,
           corrupt_parity_row: int | None = None) -> list[bytes]:
    """Member images indexed by disk-table RECORD, holding ``logical`` as IMSM RAID5 (left-asymmetric)."""
    n = len(ords)
    chunk = chunk_sectors * SECTOR
    rows = len(logical) // (chunk * (n - 1))
    assert rows * chunk * (n - 1) == len(logical)
    slots = [bytearray(rows * chunk + 1024 * 1024) for _ in range(n)]
    c = 0
    for row in range(rows):
        pd = (n - 1) - row % n
        parity = bytearray(chunk)
        for i in range(n - 1):
            dd = i if i < pd else i + 1
            block = logical[c * chunk : (c + 1) * chunk]
            c += 1
            slots[dd][row * chunk : (row + 1) * chunk] = block
            parity = bytearray(a ^ b for a, b in zip(parity, block, strict=True))
        if row == corrupt_parity_row:
            parity[17] ^= 0x01
        slots[pd][row * chunk : (row + 1) * chunk] = parity
    mpb = _mpb_bytes(SERIALS[:n], list(ords), chunk_sectors=chunk_sectors, n_stripes=rows)
    by_record = [b""] * n
    for s, rec in enumerate(ords):
        img = bytearray(slots[s])
        _place_mpb(img, mpb)
        by_record[rec] = bytes(img)
    return by_record


def true_slot_of_record(ords: tuple[int, ...] = ORDS) -> dict[int, int]:
    return {rec: s for s, rec in enumerate(ords)}


def _vd(imsm: IMSM):
    (conf,) = imsm.configurations
    (vd,) = conf.virtual_disks
    return conf, vd


@pytest.fixture(scope="module")
def ext4() -> bytes:
    return load_ext4()


@pytest.fixture(scope="module")
def members(ext4: bytes) -> list[bytes]:
    return stripe(ext4)


def test_fixture_checks_all_verify(ext4: bytes) -> None:
    class Flat:
        def read_partial(self, o: int, n: int) -> PartialRead:
            return PartialRead(ext4[o : o + n], [], [])

    r = infer.ext4_checks(infer.Probe(Flat(), len(ext4)))
    assert r["sb_verified"]
    assert r["failed"] == 0
    assert r["passed"] == r["attempted"] == 163
    assert r["kinds"]["inode"] == [134, 134]


def test_without_flag_the_refusal_is_unchanged(members: list[bytes]) -> None:
    with pytest.raises(IMSMError) as e:
        IMSM([io.BytesIO(m) for m in members])
    msg = str(e.value)
    assert msg.startswith("cannot place an IMSM member")
    assert "slot inference" not in msg
    assert msg.endswith("supply serials= (the drive serial recorded at acquisition) or slots=")


@pytest.mark.parametrize("order", list(itertools.permutations(range(3))))
def test_three_of_three_inferred_uniquely(ext4: bytes, members: list[bytes], order: tuple[int, ...]) -> None:
    fhs = [io.BytesIO(members[r]) for r in order]
    imsm = IMSM(fhs, infer_slots=True)
    conf, vd = _vd(imsm)
    truth = true_slot_of_record()
    rec = conf.slot_inference
    assert rec["accepted"] is True
    assert rec["slot_source"] == "reader_inferred"
    assert rec["slots"] == [truth[r] for r in order]
    assert sum(c["consistent"] for c in rec["candidates"]) == 1
    assert len(rec["candidates"]) == 6
    assert rec["parity"]["attempted"] and rec["parity"]["ok"]
    assert rec["parity"]["rows_checked"] == infer.PARITY_ROWS
    for i, r in enumerate(order):
        assert next(s for s, (_, pd) in vd.disk_map.items() if pd.fh is fhs[i]) == truth[r]
        assert imsm.member_identity[i]["slot"] == truth[r]
        assert imsm.member_identity[i]["slot_source"] == "reader_inferred"
    assert all("reader-inferred" in pd.identity for pd in conf.physical_disks)
    assert vd.open().read(len(ext4)) == ext4


@pytest.mark.parametrize("missing_record", [0, 1, 2])
def test_two_of_three_inferred_and_reconstructed(ext4: bytes, members: list[bytes], missing_record: int) -> None:
    keep = [r for r in range(3) if r != missing_record]
    imsm = IMSM([io.BytesIO(members[r]) for r in keep], infer_slots=True)
    conf, vd = _vd(imsm)
    truth = true_slot_of_record()
    assert conf.slot_inference["accepted"]
    assert conf.slot_inference["slots"] == [truth[r] for r in keep]
    assert conf.slot_inference["parity"] == {
        "attempted": False, "skip_reason": "1 of 3 slots absent: no redundancy left to check"}
    res = vd.open().read_partial(0, len(ext4))
    assert res.failures == []
    assert res.data == ext4


@pytest.mark.parametrize("survivor_record", [0, 1, 2])
def test_one_of_three_refused(ext4: bytes, members: list[bytes], survivor_record: int) -> None:
    """Past the limit every survivor is refused. The slot-0 survivor's own assignment verifies (it holds
    the primary superblock), but the other two assignments read nothing checkable, so nothing
    contradicts them: a wrong assignment there could read a parity chunk as the data it equals."""
    truth = true_slot_of_record()[survivor_record]
    with pytest.raises(IMSMError) as e:
        IMSM([io.BytesIO(members[survivor_record])], infer_slots=True)
    msg = str(e.value)
    assert msg.startswith("cannot place an IMSM member")
    if truth == 0:
        assert msg.endswith("slot inference refused: 3 assignments tried, 1 consistent (superblock verifies and no "
                            "attempted ext4 metadata checksum fails); not every other assignment is contradicted: "
                            "[[1], [2]] fail no checksum (nothing they can read disagrees)")
    else:
        assert "slot inference refused: 3 assignments tried, 0 consistent" in msg
        assert msg.endswith("no verified assignment")


def test_uncontradicted_alternative_refused(ext4: bytes) -> None:
    """The parity-aliasing hazard: the TRUE assignment reads nothing checkable, a WRONG one reads bytes
    that verify (a parity chunk equal to the data it stands for). One consistent candidate is not
    enough while an alternative is uncontradicted."""

    class Flat:
        def read_partial(self, o: int, n: int) -> PartialRead:
            return PartialRead(ext4[o : o + n], [], [])

    class Zero:
        def read_partial(self, o: int, n: int) -> PartialRead:
            return PartialRead(bytes(n), [], [])

    class Gone:
        def read_partial(self, o: int, n: int) -> PartialRead:
            return PartialRead(bytes(n), [UnrecoverableRange(o, n, "missing")], [])

    streams = {(0,): Flat(), (1,): Gone(), (2,): Zero()}
    rec = infer.infer_slots(["a"], 3, "RAID5", lambda m: streams[tuple(sorted(m))], len(ext4), lambda pd: 0, 4096, 256)
    assert [c["consistent"] for c in rec["candidates"]] == [True, False, False]
    assert not rec["accepted"]
    assert rec["reason"].endswith("not every other assignment is contradicted: [[1]] fail no checksum "
                                  "(nothing they can read disagrees)")
    # with the alternative contradicted instead, the same candidate is accepted
    streams[(1,)] = Zero()
    rec = infer.infer_slots(["a"], 3, "RAID5", lambda m: streams[tuple(sorted(m))], len(ext4), lambda pd: 0, 4096, 256)
    assert rec["accepted"]
    assert rec["slots"] == [0]


def test_not_ext4_refused() -> None:
    images, _logical, _serials = build_raid5()
    with pytest.raises(IMSMError, match="slot inference refused: 6 assignments tried, 0 consistent"):
        IMSM([io.BytesIO(m) for m in images], infer_slots=True)


def test_parity_inconsistent_refused(ext4: bytes) -> None:
    images = stripe(ext4, corrupt_parity_row=5)
    with pytest.raises(IMSMError, match=r"parity inconsistent on 1 of 64 stripe rows \(first inconsistent stripe row 5\)"):
        IMSM([io.BytesIO(m) for m in images], infer_slots=True)


def test_partial_identity_is_not_inferred(members: list[bytes]) -> None:
    with pytest.raises(IMSMError) as e:
        IMSM([io.BytesIO(m) for m in members], serials=[SERIALS[0], None, None], infer_slots=True)
    assert "slot inference" not in str(e.value)


def test_identity_supplied_ignores_the_flag(ext4: bytes, members: list[bytes]) -> None:
    imsm = IMSM([io.BytesIO(m) for m in members], serials=SERIALS, infer_slots=True)
    conf, vd = _vd(imsm)
    assert conf.slot_inference is None
    assert "slot_source" not in imsm.member_identity[0]
    assert vd.open().read(len(ext4)) == ext4


def test_ambiguous_candidates_refused(ext4: bytes) -> None:
    """Two assignments that both verify are never resolved by preference."""

    class Flat:
        def read_partial(self, o: int, n: int) -> PartialRead:
            return PartialRead(ext4[o : o + n], [], [])

    class Bad:
        def read_partial(self, o: int, n: int) -> PartialRead:
            return PartialRead(bytes(n), [], [])

    def open_candidate(slot_to_pd: dict) -> object:
        # the input 'a' in slot 0 or slot 1 both read as the true volume
        return Flat() if slot_to_pd.get(0) == "a" or slot_to_pd.get(1) == "a" else Bad()

    rec = infer.infer_slots(["a", "b"], 3, "RAID5", open_candidate, len(ext4), lambda pd: 0, 4096, 256)
    assert not rec["accepted"]
    assert "ambiguous" in rec["reason"]


def test_raid1_never_inferred(ext4: bytes) -> None:
    rec = infer.infer_slots(["a", "b"], 2, "RAID1", lambda m: None, len(ext4), lambda pd: 0, 4096, 1)
    assert not rec["accepted"]
    assert rec["candidates"] == []


# ------------------------------------------------------------------ corpus (opened "rb"; skipped when absent)

CORPUS = Path(__import__("os").environ.get("RAID_CORPUS", "corpus"))


@pytest.mark.parametrize(
    ("state", "tier", "slots"),
    [
        ("c2_mdadm_imsm_raid5_scsiserial", "clean", {0: 2, 1: 0, 2: 1}),
        ("c2_mdadm_imsm_raid5_scsiserial", "clean_realistic", {0: 1, 1: 0, 2: 2}),
    ],
)
def test_corpus_three_of_three_inferred(state: str, tier: str, slots: dict[int, int]) -> None:
    """The build record's slots (the corpus builder's state record, imsm_raid_slots, as test_imsm.py's
    serial test asserts them) are what the inference finds, with no identity supplied."""
    paths = [CORPUS / state / tier / f"disk{i}.raw" for i in range(3)]
    if not all(p.exists() for p in paths):
        pytest.skip("corpus absent")
    fhs = [p.open("rb") for p in paths]
    try:
        imsm = IMSM(fhs, infer_slots=True)
        conf, vd = _vd(imsm)
        assert conf.slot_inference["accepted"]
        assert conf.slot_inference["slots"] == [slots[i] for i in range(3)]
        assert sum(c["consistent"] for c in conf.slot_inference["candidates"]) == 1
        assert conf.slot_inference["parity"]["ok"]
    finally:
        for fh in fhs:
            fh.close()
