"""IMSM (Intel Matrix Storage Manager) metadata reader.

Synthetic arrays are built in memory with a small MPB writer that follows mdadm super-intel.c's
layout (anchor at size-1024, extension sectors before it, disk table at 0xD8, dev/vol/map/ord
table). The corpus tests read only the MPB tail of the images (no volume read) and are skipped when
the corpus is absent.
"""

from __future__ import annotations

import io
import os
import random
import struct
from pathlib import Path
from typing import TYPE_CHECKING

import pytest

from dissect.volume.exceptions import IMSMError
from dissect.volume.imsm.imsm import IMSM, MPB, mpb_checksum, normalize_serial, read_mpb
from dissect.volume.raid.stream import Layout, Level, RAID456Stream

if TYPE_CHECKING:
    from dissect.volume.imsm.imsm import IMSMVirtualDisk

SECTOR = 512


def _mpb_bytes(
    serials: list[bytes],
    ords: list[int],
    *,
    level: int = 5,
    chunk_sectors: int = 8,
    n_stripes: int = 6,
    pba: int = 0,
    migr_state: int = 0,
    family: int = 0x1234ABCD,
    generation: int = 7,
    size_sectors: int | None = None,
    bad_checksum: bool = False,
) -> bytes:
    n = len(ords)
    data_disks = n - 1 if level == 5 else n
    if size_sectors is None:
        size_sectors = n_stripes * chunk_sectors * data_disks
    hdr = bytearray(0xD8)
    hdr[0:32] = b"Intel Raid ISM Cfg Sig. 1.2.02".ljust(32, b"\x00")
    struct.pack_into("<III", hdr, 0x28, family, generation, 0)
    hdr[0x38] = len(serials)
    hdr[0x39] = 1
    disks = b""
    for i, s in enumerate(serials):
        rec = bytearray(0x30)
        rec[0:16] = s.ljust(16, b"\x00")
        struct.pack_into("<III", rec, 0x10, 1 << 22, i * 256, 0x02)
        disks += bytes(rec)
    dev = bytearray(0x50)
    dev[0:16] = b"vol0".ljust(16, b"\x00")
    struct.pack_into("<II", dev, 0x10, size_sectors & 0xFFFFFFFF, size_sectors >> 32)
    vol = bytearray(0x20)
    vol[8] = migr_state
    imap = bytearray(0x30)
    struct.pack_into(
        "<IIIHBBBBBB", imap, 0, pba, n_stripes * chunk_sectors + 2048, n_stripes, chunk_sectors, 0, level, n, 1, 0xFF, 1
    )
    ordtbl = struct.pack(f"<{n}I", *ords)
    maps = bytes(imap) + ordtbl
    if migr_state:
        maps += maps
    buf = bytearray(bytes(hdr) + disks + bytes(dev) + bytes(vol) + maps)
    struct.pack_into("<I", buf, 0x24, len(buf))
    struct.pack_into("<I", buf, 0x20, 0)
    csum = mpb_checksum(bytes(buf))
    struct.pack_into("<I", buf, 0x20, (csum + (1 if bad_checksum else 0)) & 0xFFFFFFFF)
    return bytes(buf)


def _place_mpb(image: bytearray, mpb: bytes) -> None:
    size = len(image)
    image[size - 2 * SECTOR : size - SECTOR] = mpb[:SECTOR].ljust(SECTOR, b"\x00")
    extra = (len(mpb) + SECTOR - 1) // SECTOR - 1
    if extra:
        ext = mpb[SECTOR:].ljust(extra * SECTOR, b"\x00")
        image[size - SECTOR * (2 + extra) : size - 2 * SECTOR] = ext


def build_raid5(
    n: int = 3,
    chunk_sectors: int = 8,
    n_stripes: int = 6,
    ords: tuple[int, ...] = (2, 0, 1),
    serials: list[bytes] | None = None,
    seed: int = 1,
    **kw: object,
) -> tuple[list[bytes], bytes, list[bytes]]:
    """Return (member images by disk-table record index, logical volume bytes, serials)."""
    rng = random.Random(seed)
    chunk = chunk_sectors * SECTOR
    serials = serials or [b"B3X8T1W60D", b"H5N4C2Z77F", b"K7R2M9Q41P"][:n]
    member_len = n_stripes * chunk + 4 * 1024 * 1024  # data area + tail room for metadata
    slots = [bytearray(member_len) for _ in range(n)]
    logical = bytearray()
    for row in range(n_stripes):
        pd = (n - 1) - row % n  # left-asymmetric: parity rotates from the last slot down
        parity = bytearray(chunk)
        for i in range(n - 1):
            dd = i if i < pd else i + 1
            block = bytes(rng.getrandbits(8) for _ in range(chunk))
            slots[dd][row * chunk : (row + 1) * chunk] = block
            logical += block
            parity = bytearray(a ^ b for a, b in zip(parity, block, strict=True))
        slots[pd][row * chunk : (row + 1) * chunk] = parity
    mpb = _mpb_bytes(serials, list(ords), chunk_sectors=chunk_sectors, n_stripes=n_stripes, **kw)
    # slot s holds disk-table record ords[s]; return images indexed by RECORD so a test can
    # present them in any order
    by_record = [None] * n
    for s, rec in enumerate(ords):
        img = bytearray(slots[s])
        _place_mpb(img, mpb)
        by_record[rec] = bytes(img)
    return by_record, bytes(logical), serials


def _fhs(images: list[bytes]) -> list[io.BytesIO]:
    return [io.BytesIO(b) for b in images]


def _vd(imsm: IMSM) -> IMSMVirtualDisk:
    assert len(imsm.configurations) == 1
    assert len(imsm.configurations[0].virtual_disks) == 1
    return imsm.configurations[0].virtual_disks[0]


def test_mpb_parse_and_checksum() -> None:
    images, _logical, serials = build_raid5()
    raw = read_mpb(io.BytesIO(images[0]))
    assert len(raw) > SECTOR  # the extension sector is exercised
    mpb = MPB(raw)
    assert mpb.check_sum_ok
    assert mpb.version == "1.2.02"
    assert mpb.family_num == 0x1234ABCD
    assert mpb.disk_serials() == serials
    _dev, _vol, maps = mpb.devs[0]
    imap, ords = maps[0]
    assert (imap.raid_level, imap.num_members, imap.blocks_per_strip, imap.num_data_stripes_lo) == (5, 3, 8, 6)
    assert ords == [2, 0, 1]


def test_bad_checksum_refused() -> None:
    images, _, _ = build_raid5(bad_checksum=True)
    with pytest.raises(IMSMError, match="checksum"):
        IMSM(_fhs(images), serials=[b"x"] * 3)


def test_no_signature_refused() -> None:
    with pytest.raises(IMSMError, match="no IMSM anchor"):
        IMSM([io.BytesIO(bytes(1 << 20))])


def test_no_identity_refused() -> None:
    images, _, _ = build_raid5()
    with pytest.raises(IMSMError, match="cannot place"):
        IMSM(_fhs(images))


def test_unknown_serial_refused() -> None:
    images, _, serials = build_raid5()
    with pytest.raises(IMSMError, match="matches 0 disk-table records"):
        IMSM(_fhs(images), serials=[serials[0], serials[1], b"NOPE"])


def test_migrating_volume_refused() -> None:
    images, _, serials = build_raid5(migr_state=1)
    with pytest.raises(IMSMError, match="migrating"):
        IMSM(_fhs(images), serials=serials)


def test_normalize_serial() -> None:
    assert normalize_serial("  K7R2 M9Q41P \n") == b"K7R2M9Q41P"
    assert normalize_serial("WD-WX:12") == b"WD-WX;12"
    assert normalize_serial("ABCDEFGHIJKLMNOPQRSTUV") == b"GHIJKLMNOPQRSTUV"


@pytest.mark.parametrize("order", [(0, 1, 2), (2, 1, 0), (1, 2, 0)])
def test_full_array_by_serial_in_any_presentation_order(order: tuple[int, int, int]) -> None:
    images, logical, serials = build_raid5()
    imsm = IMSM(_fhs([images[i] for i in order]), serials=[serials[i] for i in order])
    vd = _vd(imsm)
    assert (vd.level, vd.layout, vd.num_disks, vd.stripe_size, vd.size) == (
        Level.RAID5,
        Layout.LEFT_ASYMMETRIC,
        3,
        8 * SECTOR,
        len(logical),
    )
    # record r sits in the slot whose ord entry is r: ords (2, 0, 1) -> record 0 in slot 1, etc.
    assert {s: pd.serial for s, (_, pd) in vd.disk_map.items()} == {0: serials[2], 1: serials[0], 2: serials[1]}
    assert vd.slot_serials == [s.decode() for s in (serials[2], serials[0], serials[1])]
    stream = vd.open()
    assert isinstance(stream, RAID456Stream)
    assert stream.read(len(logical)) == logical


@pytest.mark.parametrize("missing_record", [0, 1, 2])
def test_two_of_three_reconstructs(missing_record: int) -> None:
    images, logical, serials = build_raid5()
    keep = [r for r in range(3) if r != missing_record]
    vd = _vd(IMSM(_fhs([images[r] for r in keep]), serials=[serials[r] for r in keep]))
    assert len(vd.missing_slots) == 1
    res = vd.open().read_partial(0, len(logical))
    assert res.failures == []
    assert res.data == logical


@pytest.mark.parametrize("survivor_record", [0, 1, 2])
def test_one_of_three_serves_own_chunks_and_lists_the_rest(survivor_record: int) -> None:
    images, logical, serials = build_raid5()
    vd = _vd(IMSM(_fhs([images[survivor_record]]), serials=[serials[survivor_record]]))
    (slot,) = vd.disk_map
    stream = vd.open()
    res = stream.read_partial(0, len(logical))
    chunk = vd.stripe_size
    failed = set()
    for f in res.failures:
        assert f.offset % chunk == 0
        assert f.length % chunk == 0
        failed.update(range(f.offset // chunk, (f.offset + f.length) // chunk))
    for c in range(len(logical) // chunk):
        row, i = divmod(c, 2)
        pd = 2 - row % 3
        dd = i if i < pd else i + 1
        got = res.data[c * chunk : (c + 1) * chunk]
        if dd == slot:
            assert c not in failed
            assert got == logical[c * chunk : (c + 1) * chunk]
        else:
            assert c in failed
            assert got == bytes(chunk)
    # the geometry-only prediction equals what read_partial reported
    merged = stream.failure_ranges(0, len(logical))
    assert sum(f.length for f in merged) == sum(f.length for f in res.failures)


def test_wrong_asserted_slot_reads_wrong_bytes_silently() -> None:
    """Documents the hazard the serial requirement guards against: slots= is trusted as given."""
    images, logical, serials = build_raid5()
    vd_true = _vd(IMSM(_fhs([images[0]]), serials=[serials[0]]))
    (true_slot,) = vd_true.disk_map
    wrong = (true_slot + 1) % 3
    vd = _vd(IMSM(_fhs([images[0]]), slots=[wrong]))
    res = vd.open().read_partial(0, len(logical))
    chunk = vd.stripe_size
    served = [
        c
        for c in range(len(logical) // chunk)
        if not any(f.offset <= c * chunk < f.offset + f.length for f in res.failures)
    ]
    assert served
    assert any(res.data[c * chunk : (c + 1) * chunk] != logical[c * chunk : (c + 1) * chunk] for c in served)


def test_duplicate_slot_refused() -> None:
    images, _, _ = build_raid5()
    with pytest.raises(IMSMError, match="two members"):
        IMSM(_fhs(images[:2]), slots=[1, 1])


def test_data_offset_honoured() -> None:
    images, logical, serials = build_raid5()
    # shift every member's data area by 16 sectors and record pba_of_lba0 = 16
    shifted = []
    for img in images:
        b = bytearray(16 * SECTOR) + bytearray(img)
        shifted.append(b)
    mpb = _mpb_bytes(serials, [2, 0, 1], pba=16, chunk_sectors=8, n_stripes=6)
    for b in shifted:
        _place_mpb(b, mpb)
    vd = _vd(IMSM(_fhs([bytes(b) for b in shifted]), serials=serials))
    assert vd.open().read(len(logical)) == logical


# ------------------------------------------------------------------ corpus (MPB tail only)

CORPUS = Path(os.environ.get("RAID_CORPUS", "corpus"))
SCSI = CORPUS / "c2_mdadm_imsm_raid5_scsiserial"
BUILD_SERIALS = ["K7R2M9Q41P", "B3X8T1W60D", "H5N4C2Z77F"]  # disk{i}.raw was attached with SERIALS[i]


@pytest.mark.parametrize(
    ("tier", "slots"),
    [("clean", {0: 2, 1: 0, 2: 1}), ("clean_realistic", {0: 1, 1: 0, 2: 2})],
)
def test_corpus_scsiserial_slots(tier: str, slots: dict[int, int]) -> None:
    paths = [SCSI / tier / f"disk{i}.raw" for i in range(3)]
    if not all(p.exists() for p in paths):
        pytest.skip("corpus absent")
    fhs = [p.open("rb") for p in paths]
    try:
        vd = _vd(IMSM(fhs, serials=BUILD_SERIALS))
        assert (vd.level, vd.num_disks, vd.stripe_size, vd.size) == (Level.RAID5, 3, 524288, 4282384384)
        got = {i: next(s for s, (_, pd) in vd.disk_map.items() if pd.fh is fhs[i]) for i in range(3)}
        assert got == slots
        assert imsm_mpbs_identical(paths)
    finally:
        for fh in fhs:
            fh.close()


def imsm_mpbs_identical(paths: list[Path]) -> bool:
    raws = []
    for p in paths:
        with p.open("rb") as fh:
            raws.append(read_mpb(fh))
    return len(set(raws)) == 1


def test_corpus_devname_needs_identity() -> None:
    paths = [CORPUS / "c2_mdadm_imsm_raid5" / "clean_realistic" / f"disk{i}.raw" for i in range(3)]
    if not all(p.exists() for p in paths):
        pytest.skip("corpus absent")
    fhs = [p.open("rb") for p in paths]
    try:
        with pytest.raises(IMSMError, match="cannot place"):
            IMSM(fhs)
    finally:
        for fh in fhs:
            fh.close()
