"""FIXARM ZFSFALL: where a ZFS member's partition lies when no member's primary GPT can be read.

`_shim_zfs_survivor_walk._tolerant_partition` reads each member's primary GPT (LBA 1) and lets a member
whose own GPT is unreadable borrow a peer's. When NO member has a readable primary GPT it refused
("no member of [...] has a readable GPT"), although the backup GPT and the vdev labels may be intact
(FD2-ML `zfs_gpt__within_copy`: the primary GPT zeroed on every member, the backup intact; `zfs_gpt__past`:
both GPT copies zeroed on every member, every vdev label intact). Two fallbacks, tried only then:

  1. the member's own BACKUP GPT (header at the last LBA of the image). Accepted only if the header
     says it is the backup (MyLBA == the last LBA) and both CRC32s verify: the header's (over HeaderSize
     bytes with the CRC field zeroed) and the partition-entry array's. The largest partition wins, the
     rule `find_zfs_partition` applies to the primary.
  2. a VDEV-LABEL PROBE: the partition start is where a vdev label's config region (vdev_phys_t,
     112 KiB at +16 KiB of each 256 KiB label) verifies under ZFS's label checksum -- SHA-256 with the
     embedded zio_eck_t tail and the verifier = the region's own byte offset inside the vdev
     (zio_checksum_label_verifier, vdev_label_offset). The verifier binds the position: L0's region
     verifies only at vdev offset 16 KiB, L1's only at 272 KiB, L2's / L3's only at psize - 496 KiB /
     psize - 240 KiB. So a verified L0 or L1 fixes the start; at the end one verified region fits L2 of
     one size and L3 of another, so the adjacent L2+L3 pair must both verify to fix the (256 KiB-aligned)
     vdev size. Both ends must verify, else the probe fails. Candidates: the
     standard `zpool create` whole-disk start (LBA 2048) first, then every 512-byte offset of the
     first 16 MiB; sizes from the end of the image down 64 MiB in 256 KiB steps.
When both fail on every member, the caller refuses exactly as before. A member whose own fallbacks fail
borrows a located peer's geometry, as the pre-fix code did for a member without a primary GPT.

Stdlib only (the walk shims run in dissect.zfs's venv). Images are opened "rb".
"""
from __future__ import annotations

import hashlib
import struct
import zlib
from pathlib import Path

SECTOR_SIZE = 512
GPT_SIGNATURE = b"EFI PART"
VDEV_LABEL_SIZE = 256 * 1024
VDEV_PHYS_OFFSET = 16 * 1024
VDEV_PHYS_SIZE = 112 * 1024
ZEC_MAGIC = 0x0210DA7AB10C7A11
ZEC_SIZE = 40  # zio_eck_t: zec_magic (8) + zec_cksum (4 x 8)
#: `zpool create` on a whole disk: partition 1 at LBA 2048 (NEW_START_BLOCK, 1 MiB)
STANDARD_PARTITION_START = 2048 * SECTOR_SIZE
PROBE_START_SCAN_BYTES = 16 * 1024 * 1024
PROBE_END_SCAN_BYTES = 64 * 1024 * 1024
#: the largest entry array a backup GPT may name (128 entries x 128 B = 16 KiB on every real GPT)
GPT_MAX_ENTRY_ARRAY = 1024 * 1024


class Located:
    """A partition window (offset, size) in bytes, with first_lba / last_lba like GptEntry."""

    def __init__(self, first_lba: int, last_lba: int):
        self.first_lba = first_lba
        self.last_lba = last_lba

    @property
    def offset(self) -> int:
        return self.first_lba * SECTOR_SIZE

    @property
    def size(self) -> int:
        return (self.last_lba - self.first_lba + 1) * SECTOR_SIZE


def read_backup_gpt(path: Path, entry_cls=Located):
    """The largest partition named by the image's backup GPT; ValueError unless both CRC32s verify."""
    with path.open("rb") as fh:
        fh.seek(0, 2)
        size = fh.tell()
        if size < 2 * SECTOR_SIZE:
            raise ValueError(f"image of {size} bytes holds no backup GPT")
        last_lba = size // SECTOR_SIZE - 1
        fh.seek(last_lba * SECTOR_SIZE)
        hdr = fh.read(SECTOR_SIZE)
        if hdr[:8] != GPT_SIGNATURE:
            raise ValueError(f"no backup GPT header at the last LBA {last_lba} (got {hdr[:8]!r})")
        hsize, hcrc = struct.unpack_from("<II", hdr, 12)
        if not 92 <= hsize <= SECTOR_SIZE:
            raise ValueError(f"backup GPT header size {hsize} out of range")
        h = bytearray(hdr[:hsize])
        h[16:20] = b"\x00\x00\x00\x00"
        if zlib.crc32(bytes(h)) & 0xFFFFFFFF != hcrc:
            raise ValueError("backup GPT header CRC32 mismatch")
        my_lba = struct.unpack_from("<Q", hdr, 24)[0]
        if my_lba != last_lba:
            raise ValueError(f"backup GPT header names MyLBA {my_lba}, not the last LBA {last_lba}")
        entry_lba, count, esize = struct.unpack_from("<QII", hdr, 72)
        acrc = struct.unpack_from("<I", hdr, 88)[0]
        if esize < 128 or count * esize > GPT_MAX_ENTRY_ARRAY or entry_lba >= last_lba:
            raise ValueError(f"backup GPT entry array out of range (lba {entry_lba}, {count} x {esize})")
        fh.seek(entry_lba * SECTOR_SIZE)
        raw = fh.read(count * esize)
    if len(raw) != count * esize or zlib.crc32(raw) & 0xFFFFFFFF != acrc:
        raise ValueError("backup GPT partition-entry array CRC32 mismatch")
    entries = []
    for i in range(count):
        e = raw[i * esize : (i + 1) * esize]
        if e[0:16] == b"\x00" * 16:
            continue
        first, last = struct.unpack_from("<QQ", e, 32)
        entries.append(entry_cls(first, last))
    if not entries:
        raise ValueError("backup GPT names no partition")
    return max(entries, key=lambda e: e.size)


def label_region_verifies(region: bytes, vdev_offset: int) -> bool:
    """ZIO_CHECKSUM_LABEL: SHA-256 over the region with zec_cksum := (vdev_offset, 0, 0, 0); the stored
    words are the digest's four big-endian 64-bit words (zio_checksum_SHA256). Native little-endian only
    (a byte-swapped label does not verify here and is not accepted)."""
    if len(region) != VDEV_PHYS_SIZE:
        return False
    if struct.unpack_from("<Q", region, VDEV_PHYS_SIZE - ZEC_SIZE)[0] != ZEC_MAGIC:
        return False
    stored = struct.unpack_from("<4Q", region, VDEV_PHYS_SIZE - 32)
    b = bytearray(region)
    struct.pack_into("<4Q", b, VDEV_PHYS_SIZE - 32, vdev_offset, 0, 0, 0)
    d = hashlib.sha256(bytes(b)).digest()
    return tuple(int.from_bytes(d[8 * k : 8 * k + 8], "big") for k in range(4)) == stored


def _magic_at(buf: bytes, region_start: int) -> bool:
    o = region_start + VDEV_PHYS_SIZE - ZEC_SIZE
    return 0 <= o and o + 8 <= len(buf) and struct.unpack_from("<Q", buf, o)[0] == ZEC_MAGIC


def probe_vdev_by_label(path: Path, entry_cls=Located):
    """(entry, detail): the vdev window whose start AND end labels verify; ValueError otherwise."""
    with path.open("rb") as fh:
        fh.seek(0, 2)
        size = fh.tell()

        def region(off):
            fh.seek(off)
            return fh.read(VDEV_PHYS_SIZE)

        fh.seek(0)
        head = fh.read(PROBE_START_SCAN_BYTES + 2 * VDEV_LABEL_SIZE)
        start = None
        starts = [STANDARD_PARTITION_START] + [
            s for s in range(0, PROBE_START_SCAN_BYTES, SECTOR_SIZE) if s != STANDARD_PARTITION_START
        ]
        for s in starts:
            for lab in (0, 1):
                v = lab * VDEV_LABEL_SIZE + VDEV_PHYS_OFFSET  # the region's vdev offset (the verifier)
                if _magic_at(head, s + v) and label_region_verifies(region(s + v), v):
                    start = (s, lab)
                    break
            if start:
                break
        if start is None:
            raise ValueError("no L0/L1 vdev label verifies in the first "
                             f"{PROBE_START_SCAN_BYTES // (1024 * 1024)} MiB")
        s, lab0 = start
        top = (size - s) - (size - s) % VDEV_LABEL_SIZE
        lo = max(4 * VDEV_LABEL_SIZE, top - PROBE_END_SCAN_BYTES)
        if top < lo:
            raise ValueError(f"L{lab0} verifies at byte {s}, but the image ends before a whole vdev")
        tail_base = s + lo - 2 * VDEV_LABEL_SIZE
        fh.seek(tail_base)
        tail = fh.read(s + top - tail_base)
        # The label checksum binds a region to its vdev offset v, not to which label it is: one end region at v
        # fits L2 of a vdev of size v + 496 KiB and L3 of one of size v + 240 KiB alike. Only the adjacent PAIR
        # (L2 at v, L3 at v + 256 KiB, both verified) fixes the size, so both must verify.
        psize = None
        for p in range(top, lo - 1, -VDEV_LABEL_SIZE):
            v2 = p - 2 * VDEV_LABEL_SIZE + VDEV_PHYS_OFFSET
            v3 = p - VDEV_LABEL_SIZE + VDEV_PHYS_OFFSET
            if (_magic_at(tail, s + v3 - tail_base) and _magic_at(tail, s + v2 - tail_base)
                    and label_region_verifies(region(s + v3), v3) and label_region_verifies(region(s + v2), v2)):
                psize = p
                break
        if psize is None:
            raise ValueError(f"L{lab0} verifies at byte {s}, but no adjacent L2+L3 vdev label pair verifies in the "
                             f"last {PROBE_END_SCAN_BYTES // (1024 * 1024)} MiB")
    if s % SECTOR_SIZE or psize % SECTOR_SIZE:
        raise ValueError(f"label-probed window ({s}, {psize}) is not sector-aligned")
    entry = entry_cls(s // SECTOR_SIZE, (s + psize) // SECTOR_SIZE - 1)
    return entry, f"start byte {s} (L{lab0} label checksum verified), size {psize} (L2 and L3 label checksums verified)"


def tolerant_partition(paths, find_primary, entry_cls):
    """(entries, why, fallback): `_tolerant_partition`'s primary pass and peer borrowing, with the two
    fallbacks only when no member has a readable primary GPT. fallback = '' | 'backup_gpt' | 'label_probe'.
    Raises ValueError(f"no member of [...] has a readable GPT") -- the pre-fix text -- when nothing locates."""
    entries, why = {}, {}
    for p in paths:
        try:
            entries[p] = find_primary(p)
            why[p] = "own GPT at LBA1"
        except Exception as e:  # noqa: BLE001
            why[p] = f"PENDING:{type(e).__name__}: {e}"
    fallback = ""
    if not entries:  # FIXARM ZFSFALL: the pre-fix code refused here
        tried = {}
        for p in paths:
            try:
                entries[p] = read_backup_gpt(p, entry_cls)
                why[p] = ("own BACKUP GPT at the last LBA (header and entry-array CRC32 verified); the primary GPT "
                          f"is unreadable: {why[p][len('PENDING:'):]}")
            except Exception as e:  # noqa: BLE001
                tried[p] = f"backup GPT: {type(e).__name__}: {e}"
        if entries:
            fallback = "backup_gpt"
        else:
            for p in paths:
                try:
                    entries[p], d = probe_vdev_by_label(p, entry_cls)
                    why[p] = (f"vdev-label probe: {d}; no GPT readable on any member (primary: "
                              f"{why[p][len('PENDING:'):]}; {tried[p]})")
                except Exception as e:  # noqa: BLE001
                    tried[p] += f"; label probe: {type(e).__name__}: {e}"
            if entries:
                fallback = "label_probe"
        for p in paths:
            if p not in entries:
                why[p] = f"{why[p]}; {tried[p]}"
    donor = next(iter(entries.values()), None)
    for p in paths:
        if p not in entries:
            if donor is None:
                raise ValueError(f"no member of {[str(x) for x in paths]} has a readable GPT")
            entries[p] = donor
            why[p] = (
                f"borrowed from a peer member (identical `zpool create` layout); this member's "
                f"own GPT is unreadable: {why[p][len('PENDING:'):]}"
            )
    return entries, why, fallback
