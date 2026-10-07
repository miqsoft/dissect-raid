"""Backup superblock / group-descriptor fallback (an extension; not part of upstream dissect.extfs).

Upstream ExtFS reads the superblock only at byte 1024 and the group-descriptor table only at the block after it.
When one of those reads raises ``OSError`` (an unreadable sector: a ddrescue gap, a RAID stripe that cannot be
rebuilt), the file system used to be unreadable as a whole, although ext2/3/4 keeps backup copies of both in the
groups ``sparse_super`` (or ``sparse_super2``) names. This module finds those copies and accepts one ONLY when it is
verified:

* the file system has ``metadata_csum``: a copy is used only if its own crc32c checksum verifies (superblock:
  ``s_checksum`` over bytes [0, 0x3FC); group descriptor: ``bg_checksum``, crc32c over the checksum seed, the
  little-endian group number and the descriptor with its checksum field zeroed, low 16 bits). All verified copies
  must agree (superblocks: every byte except ``s_block_group_nr`` and ``s_checksum``; descriptors: every byte);
* no ``metadata_csum``: at least two readable copies, all of which agree as above.

Anything else (no copy, one unchecked copy, copies that disagree, copies at more than one block size) raises the
primary read's own ``OSError`` again, so the caller sees exactly the refusal it saw before.

The trigger is an ``OSError`` of the primary read only. A primary superblock that reads but is not ext (magic
mismatch), a short read at the end of the stream (``EOFError``) and every successful read are left exactly as
upstream handles them, so without an unreadable primary the behaviour is byte-identical to dissect.extfs 3.15.

Probe order (the TSK extension's tsk/fs/ext2fs.cpp reads the same offsets in the same order, so both readers record the
same failed metadata reads):

1. seed: for every block size 1 KiB .. 64 KiB (``blocks_per_group = 8 * block_size``, the mke2fs default; first data
   block 1 for 1 KiB blocks, else 0) the superblock copies of groups 1, 3, 5, 7, 9, in that order, until the first
   one that is structurally a backup of that group (magic, block size, blocks per group, first data block, its own
   ``s_block_group_nr`` and position). A seed at more than one block size is ambiguous: refused.
2. from the seed's own fields: every backup group (sparse_super2: ``s_backup_bgs``; sparse_super: 1 and the powers
   of 3, 5, 7; neither: every group), at most ``MAX_COPIES``, read in group order.
3. group descriptors: the same backup groups, the descriptor at (group's first block + 1) * block size +
   group_num * desc_size.

Not handled (refused as before): ``meta_bg`` descriptor layouts, non-default ``blocks_per_group`` when the primary
superblock is unreadable, block size != cluster size (upstream refuses those anyway).
"""

from __future__ import annotations

import struct
from typing import TYPE_CHECKING, BinaryIO

from dissect.util.hash.crc32c import update as _crc32c_update

from dissect.extfs.c_ext import c_ext

if TYPE_CHECKING:
    from dissect.extfs.extfs import ExtFS

SB_SIZE = 1024
SB_MAGIC_OFF = 0x38
SB_GROUP_NR = slice(0x5A, 0x5C)
SB_CHECKSUM_OFF = 0x3FC
GD_CHECKSUM_OFF = 0x1E
BLOCK_SIZES = (1024, 2048, 4096, 8192, 16384, 32768, 65536)
SEED_GROUPS = (1, 3, 5, 7, 9)
MAX_COPIES = 32

RO_COMPAT_SPARSE_SUPER = 0x0001
RO_COMPAT_METADATA_CSUM = 0x0400
COMPAT_SPARSE_SUPER2 = 0x0200
INCOMPAT_META_BG = 0x0010
INCOMPAT_CSUM_SEED = 0x2000


def crc32c_raw(seed: int, data: bytes) -> int:
    """The kernel's ``crc32c(seed, data)``: no pre- or post-inversion (ext4's ``ext4_chksum``)."""
    return _crc32c_update(seed ^ 0xFFFFFFFF, data) ^ 0xFFFFFFFF


def _u16(b: bytes, o: int) -> int:
    return struct.unpack_from("<H", b, o)[0]


def _u32(b: bytes, o: int) -> int:
    return struct.unpack_from("<I", b, o)[0]


def _read(fh: BinaryIO, offset: int, n: int) -> bytes | None:
    """n bytes at offset; None if unreadable (OSError) or short (end of the stream)."""
    try:
        fh.seek(offset)
        b = fh.read(n)
    except OSError:
        return None
    return b if b is not None and len(b) == n else None


def _first_data_block(block_size: int) -> int:
    return 1 if block_size == 1024 else 0


def _is_sparse_group(g: int) -> bool:
    if g in (0, 1):
        return True
    for base in (3, 5, 7):
        p = base
        while p < g:
            p *= base
        if p == g:
            return True
    return False


def sb_fields(raw: bytes) -> dict:
    return {
        "magic": _u16(raw, SB_MAGIC_OFF),
        "inodes_count": _u32(raw, 0x00),
        "blocks_count": _u32(raw, 0x04) | (_u32(raw, 0x150) << 32 if _u32(raw, 0x60) & 0x80 else 0),
        "first_data_block": _u32(raw, 0x14),
        "log_block_size": _u32(raw, 0x18),
        "blocks_per_group": _u32(raw, 0x20),
        "inodes_per_group": _u32(raw, 0x28),
        "block_group_nr": _u16(raw, 0x5A),
        "feature_compat": _u32(raw, 0x5C),
        "feature_incompat": _u32(raw, 0x60),
        "feature_ro_compat": _u32(raw, 0x64),
        "uuid": raw[0x68:0x78],
        "backup_bgs": (_u32(raw, 0x24C), _u32(raw, 0x250)),
        "checksum_type": raw[0x175],
        "checksum_seed": _u32(raw, 0x270),
        "checksum": _u32(raw, SB_CHECKSUM_OFF),
    }


def is_backup_of(raw: bytes, block_size: int, group: int, offset: int) -> bool:
    """Structurally the superblock copy of `group` of an ext file system with `block_size`, at `offset`."""
    f = sb_fields(raw)
    if f["magic"] != c_ext.EXT2_FS_MAGIC or f["log_block_size"] > 6 or (1024 << f["log_block_size"]) != block_size:
        return False
    if f["blocks_per_group"] == 0 or f["inodes_per_group"] == 0 or f["inodes_count"] < 10:
        return False
    if f["first_data_block"] != _first_data_block(block_size) or f["block_group_nr"] != group:
        return False
    return (group * f["blocks_per_group"] + f["first_data_block"]) * block_size == offset


def has_metadata_csum(f: dict) -> bool:
    return bool(f["feature_ro_compat"] & RO_COMPAT_METADATA_CSUM)


def sb_checksum_ok(raw: bytes) -> bool:
    f = sb_fields(raw)
    return f["checksum_type"] == 1 and crc32c_raw(0xFFFFFFFF, raw[:SB_CHECKSUM_OFF]) == f["checksum"]


def sb_masked(raw: bytes) -> bytes:
    """The bytes every superblock copy shares: s_block_group_nr and s_checksum zeroed."""
    b = bytearray(raw)
    b[SB_GROUP_NR] = b"\x00\x00"
    b[SB_CHECKSUM_OFF : SB_CHECKSUM_OFF + 4] = b"\x00" * 4
    return bytes(b)


def groups_count_of(f: dict) -> int:
    return (f["blocks_count"] - 1 - f["first_data_block"]) // f["blocks_per_group"] + 1


def backup_groups(f: dict, groups_count: int) -> list[int]:
    """The groups that hold a superblock + descriptor-table backup, in order, at most MAX_COPIES."""
    if f["feature_compat"] & COMPAT_SPARSE_SUPER2:
        out = []
        for g in f["backup_bgs"]:
            if 0 < g < groups_count and g not in out:
                out.append(g)
        return sorted(out)[:MAX_COPIES]
    out = []
    for g in range(1, groups_count):
        if not (f["feature_ro_compat"] & RO_COMPAT_SPARSE_SUPER) or _is_sparse_group(g):
            out.append(g)
            if len(out) == MAX_COPIES:
                break
    return out


def find_backup_superblock(fh: BinaryIO) -> tuple[bytes, dict] | None:
    """The verified backup superblock (raw 1024 bytes) and how it was found, or None (refuse)."""
    seeds = []
    probed = 0
    for bs in BLOCK_SIZES:
        fdb = _first_data_block(bs)
        for g in SEED_GROUPS:
            off = (g * 8 * bs + fdb) * bs
            probed += 1
            raw = _read(fh, off, SB_SIZE)
            if raw is not None and is_backup_of(raw, bs, g, off):
                seeds.append((bs, g, raw))
                break
    if len(seeds) != 1:
        return None
    bs, _, seed = seeds[0]
    sf = sb_fields(seed)
    groups = backup_groups(sf, groups_count_of(sf))
    copies = []  # (group, offset, raw)
    unreadable = []
    for g in groups:
        off = (g * sf["blocks_per_group"] + sf["first_data_block"]) * bs
        raw = _read(fh, off, SB_SIZE)
        if raw is None:
            unreadable.append(g)
        elif is_backup_of(raw, bs, g, off):
            copies.append((g, off, raw))
    csum = has_metadata_csum(sf)
    if csum:
        used = [c for c in copies if has_metadata_csum(sb_fields(c[2])) and sb_checksum_ok(c[2])]
        if not used:
            return None
    else:
        used = copies
        if len(used) < 2:
            return None
    if any(sb_masked(c[2]) != sb_masked(used[0][2]) for c in used):
        return None
    g, off, raw = used[0]
    return raw, {
        "structure": "superblock",
        "backup_group": g,
        "backup_offset": off,
        "block_size": bs,
        "verified_by": "metadata_csum crc32c" if csum else f"{len(used)} agreeing copies (no metadata_csum)",
        "copies_expected": len(groups),
        "copies_read": len(copies),
        "copies_unreadable": len(unreadable),
        "copies_used": len(used),
        "seed_probes": probed,
    }


def gd_checksum(sb: c_ext.ext4_super_block, group_num: int, desc: bytes) -> int:
    seed = sb.s_checksum_seed if sb.s_feature_incompat & INCOMPAT_CSUM_SEED else crc32c_raw(0xFFFFFFFF, sb.s_uuid)
    c = crc32c_raw(seed, struct.pack("<I", group_num))
    c = crc32c_raw(c, desc[:GD_CHECKSUM_OFF])
    c = crc32c_raw(c, b"\x00\x00")
    c = crc32c_raw(c, desc[GD_CHECKSUM_OFF + 2 :])
    return c & 0xFFFF


def find_backup_group_desc(extfs: ExtFS, group_num: int) -> tuple[bytes, dict] | None:
    """The verified backup copy (raw desc_size bytes) of group descriptor `group_num`, or None (refuse)."""
    sb = extfs.sb
    if sb.s_feature_incompat & INCOMPAT_META_BG:
        return None
    bs = extfs.block_size
    ds = extfs._group_desc_size
    f = {
        "feature_compat": sb.s_feature_compat,
        "feature_ro_compat": sb.s_feature_ro_compat,
        "backup_bgs": tuple(sb.s_backup_bgs),
    }
    groups = backup_groups(f, extfs.groups_count)
    copies = []
    unreadable = []
    for g in groups:
        off = (g * sb.s_blocks_per_group + sb.s_first_data_block + 1) * bs + group_num * ds
        raw = _read(extfs.fh, off, ds)
        if raw is None:
            unreadable.append(g)
        else:
            copies.append((g, off, raw))
    csum = bool(sb.s_feature_ro_compat & RO_COMPAT_METADATA_CSUM)
    if csum:
        used = [c for c in copies if gd_checksum(sb, group_num, c[2]) == _u16(c[2], GD_CHECKSUM_OFF)]
        if not used:
            return None
    else:
        used = copies
        if len(used) < 2:
            return None
    if any(c[2] != used[0][2] for c in used):
        return None
    g, off, raw = used[0]
    return raw, {
        "structure": "group_descriptor",
        "group": group_num,
        "backup_group": g,
        "backup_offset": off,
        "verified_by": "metadata_csum crc32c" if csum else f"{len(used)} agreeing copies (no metadata_csum)",
        "copies_expected": len(groups),
        "copies_read": len(copies),
        "copies_unreadable": len(unreadable),
        "copies_used": len(used),
    }
