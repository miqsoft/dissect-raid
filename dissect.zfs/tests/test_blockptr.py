"""Validation of dissect.zfs.blockptr against the evaluation corpus's real c4_zfs_raidz2 variant.

WHY A REAL-CORPUS TEST AND NOT ONLY SYNTHETIC VECTORS. Every field in a blkptr is a bitfield with
a shift and sometimes a bias, and a synthetic round-trip test only proves the decoder agrees with
whatever encoder the test itself wrote. The checks below instead pin the decoder against three
things it cannot influence: a real pool's real uberblock, that block's own stored fletcher4
checksum, and the physical bytes the DVAs address. A single wrong bit position anywhere in the
word map fails the checksum check.

THE FINDING THIS FILE EXISTS TO LOCK DOWN. The uberblock's ub_rootbp -- the root of the whole
pool -- has psize == 4096 == ONE sector on this ashift=12 vdev. With dcols=4, nparity=2 that is a
single data column plus two parity columns, and because P is the XOR of one column and Q is the
MUL2-fold seeded from that same one column, all three are byte-identical. The pool's root block
therefore exists in three identical copies on three different members, per DVA, and it carries
three ditto DVAs. `test_rootbp_parity_columns_are_identical_copies` reads all three columns off
three different member images and asserts equality; `test_rootbp_checksum_matches_addressed_bytes`
proves the bytes so obtained are the real block.
"""

from __future__ import annotations

import struct
from pathlib import Path

import pytest

from dissect.zfs import raidz
from dissect.zfs.blockptr import (
    BPE_PAYLOAD_SIZE,
    ZIO_CHECKSUM_FLETCHER_4,
    ZIO_COMPRESS_LZ4,
    ZIO_COMPRESS_OFF,
    ZIO_COMPRESS_ZLE,
    BlockPointer,
    iter_blkptrs,
)
from dissect.zfs.c_zfs import c_zfs
from dissect.zfs.exceptions import Error
from dissect.zfs.uberblock import active_uberblock, read_uberblock_ring
from tests.conftest import open_vdev_stream

ASHIFT = 12
SECTOR = 1 << ASHIFT
DCOLS = 4
NPARITY = 2
#: Byte offset of ub_rootbp inside an uberblock: 5 uint64 fields precede it.
UB_ROOTBP_OFFSET = 40
DMU_OT_OBJSET = 11


def _rootbp(disk_path: Path) -> BlockPointer:
    stream, size = open_vdev_stream(disk_path)
    ring = read_uberblock_ring(stream, 0)
    ub = active_uberblock(ring, ASHIFT)
    assert ub is not None, f"no valid uberblock in {disk_path}'s L0 ring"
    return BlockPointer.parse(ub.raw[UB_ROOTBP_OFFSET : UB_ROOTBP_OFFSET + 128])


def _read_column(disk_path: Path, col: raidz.RaidzColumn) -> bytes:
    """The raw bytes of one RAIDZ column, straight off one member's own media."""
    stream, _size = open_vdev_stream(disk_path)
    stream.seek(c_zfs.VDEV_LABEL_START_SIZE + col.offset)
    return stream.read(col.size)


def _fletcher4(buf: bytes) -> tuple[int, int, int, int]:
    """fletcher_4_native over 32-BIT words, accumulating in 64-bit registers.

    The word width is the whole subtlety: fletcher4's name refers to its four accumulators, not
    to a 4-byte-at-a-time-into-64-bit reading of the input, and doing this over uint64 words
    produces a plausible-looking checksum that never matches anything.
    """
    mask = (1 << 64) - 1
    a = b = c = d = 0
    for (word,) in struct.iter_unpack("<I", buf):
        a = (a + word) & mask
        b = (b + a) & mask
        c = (c + b) & mask
        d = (d + c) & mask
    return a, b, c, d


def test_parse_rejects_short_buffer() -> None:
    with pytest.raises(Error, match="128 bytes"):
        BlockPointer.parse(b"\x00" * 127)


def test_zero_filled_blkptr_is_a_hole() -> None:
    bp = BlockPointer.parse(b"\x00" * 128)
    assert bp.is_hole
    assert bp.dvas == ()
    assert not bp.embedded
    # The bias is what makes this unambiguous: a stored 0 decodes to the smallest representable
    # size, so "no block" is expressed by having no DVA rather than by a zero size.
    assert bp.lsize == 512
    assert bp.psize == 512


def test_iter_blkptrs_keeps_holes_at_their_own_index() -> None:
    buf = bytearray(b"\x00" * 512)
    # A live-looking DVA in slot 2 only.
    struct.pack_into("<QQ", buf, 2 * 128, 0x08, 0x1000)
    bps = iter_blkptrs(bytes(buf))
    assert len(bps) == 4
    assert [bp.is_hole for bp in bps] == [True, True, False, True]


def test_embedded_payload_is_the_fourteen_non_prop_non_birth_words() -> None:
    words = list(range(1, 17))
    # blk_prop (word 6): embedded flag (bit 39), lsize-1 = 511, psize-1 = 50, compress = LZ4.
    words[6] = (511 << 0) | (50 << 25) | (ZIO_COMPRESS_LZ4 << 32) | (1 << 39)
    buf = struct.pack("<16Q", *words)
    bp = BlockPointer.parse(buf)
    assert bp.embedded
    assert (bp.lsize, bp.psize) == (512, 51)
    assert bp.compress == ZIO_COMPRESS_LZ4
    assert bp.dvas == ()
    assert len(bp.payload) == BPE_PAYLOAD_SIZE
    # Words 6 (blk_prop) and 10 (blk_birth) are skipped; everything else is payload, in order.
    assert bp.payload == b"".join(struct.pack("<Q", words[w]) for w in range(16) if w not in (6, 10))
    with pytest.raises(Error, match="no DVA"):
        bp.columns(None, ASHIFT, DCOLS, NPARITY)


def test_aligned_psize_rounds_up_to_the_vdev_sector() -> None:
    words = [0] * 16
    # psize-1 = 0 -> psize 512, i.e. one 512-byte unit on an ashift=12 vdev.
    words[0], words[1] = 0x08, 0x1000
    bp = BlockPointer.parse(struct.pack("<16Q", *words))
    assert bp.psize == 512
    assert bp.aligned_psize(ASHIFT) == SECTOR
    # Unrounded, compute_row_map would see size >> ashift == 0 and produce no columns at all.
    assert len(bp.columns(bp.dvas[0], ASHIFT, DCOLS, NPARITY).data_columns) == 1


def test_rootbp_decodes_to_a_plausible_objset_block(clean_bigfile_disk_paths: list[Path]) -> None:
    for path in clean_bigfile_disk_paths:
        bp = _rootbp(path)
        assert bp.type == DMU_OT_OBJSET
        assert bp.level == 0
        assert bp.checksum == ZIO_CHECKSUM_FLETCHER_4
        assert bp.compress == ZIO_COMPRESS_OFF
        assert bp.lsize == bp.psize == SECTOR
        # Pool-wide metadata gets three ditto copies, and they are three DISTINCT allocations --
        # which is the only reason a single member ever holds one of them whole.
        assert len(bp.dvas) == 3, f"{path.name}: expected 3 ditto DVAs, got {len(bp.dvas)}"
        assert len({dva.offset for dva in bp.dvas}) == 3
        assert all(not dva.gang for dva in bp.dvas)


def test_rootbp_is_a_single_data_column_block(clean_bigfile_disk_paths: list[Path]) -> None:
    bp = _rootbp(clean_bigfile_disk_paths[0])
    assert bp.parity_mirrors_data(ASHIFT, DCOLS, NPARITY)
    for dva in bp.dvas:
        rmap = bp.columns(dva, ASHIFT, DCOLS, NPARITY)
        assert len(rmap.columns) == NPARITY + 1
        assert len(rmap.data_columns) == 1
        assert len(rmap.parity_columns) == NPARITY
        # Each copy lands on nparity+1 = 3 of the 4 members, one column each.
        assert len({col.devidx for col in rmap.columns}) == NPARITY + 1


def test_rootbp_parity_columns_are_identical_copies(clean_bigfile_disk_paths: list[Path]) -> None:
    """The claim `parity_mirrors_data` makes, measured on real media rather than reasoned about."""
    bp = _rootbp(clean_bigfile_disk_paths[0])
    for dva in bp.dvas:
        rmap = bp.columns(dva, ASHIFT, DCOLS, NPARITY)
        seen = {_read_column(clean_bigfile_disk_paths[col.devidx], col) for col in rmap.columns}
        assert len(seen) == 1, (
            f"dva{dva.index}: the {len(rmap.columns)} columns of a single-data-column RAIDZ2 block "
            "are not byte-identical, so P/Q are not mirrors of the data column here"
        )


def test_rootbp_checksum_matches_addressed_bytes(clean_bigfile_disk_paths: list[Path]) -> None:
    """End-to-end proof that every decoded field is right: the block the DVAs point at hashes to
    the checksum the blkptr itself stores. Uncompressed (compress=off), so psize bytes as read
    off the media ARE the block."""
    bp = _rootbp(clean_bigfile_disk_paths[0])
    assert bp.compress == ZIO_COMPRESS_OFF
    for dva in bp.dvas:
        rmap = bp.columns(dva, ASHIFT, DCOLS, NPARITY)
        data = b"".join(
            _read_column(clean_bigfile_disk_paths[col.devidx], col) for col in rmap.data_columns
        )
        assert _fletcher4(data[: bp.psize]) == bp.cksum, (
            f"dva{dva.index}: fletcher4 of the addressed bytes does not match blk_cksum"
        )


def test_rootbp_reachable_from_every_single_member(clean_bigfile_disk_paths: list[Path]) -> None:
    """Each of the four members alone holds at least one whole copy of the pool's root block.

    Counting parity columns as copies is legitimate here and only here: this block has one data
    column, so `test_rootbp_parity_columns_are_identical_copies` has already measured P and Q to
    be that column byte-for-byte.
    """
    bp = _rootbp(clean_bigfile_disk_paths[0])
    for devidx in range(DCOLS):
        holds = [
            col
            for dva in bp.dvas
            for col in bp.columns(dva, ASHIFT, DCOLS, NPARITY).columns
            if col.devidx == devidx
        ]
        assert holds, f"member {devidx} holds no column of any ditto copy of the root block"
        data = _read_column(clean_bigfile_disk_paths[devidx], holds[0])
        assert _fletcher4(data[: bp.psize]) == bp.cksum


def test_mos_objset_metadnode_indirect_is_lz4_not_zle(clean_bigfile_disk_paths: list[Path]) -> None:
    """The compression enum's exact numbering, pinned against a real block.

    ZIO_COMPRESS_ZLE is 14 and ZIO_COMPRESS_LZ4 is 15. This real L1 indirect block reports 15;
    reading that as ZLE (the off-by-one an earlier draft had) decompresses it to garbage rather
    than raising, so only a positive assertion on the number catches it.
    """
    bp = _rootbp(clean_bigfile_disk_paths[0])
    dva = bp.dvas[0]
    rmap = bp.columns(dva, ASHIFT, DCOLS, NPARITY)
    objset = b"".join(
        _read_column(clean_bigfile_disk_paths[col.devidx], col) for col in rmap.data_columns
    )
    # objset_phys_t begins with its meta-dnode; dn_blkptr[] starts 64 bytes in.
    metadnode_bp = BlockPointer.parse(objset[64:192])
    assert metadnode_bp.compress == ZIO_COMPRESS_LZ4 == 15
    assert ZIO_COMPRESS_ZLE == 14
    assert metadnode_bp.level == 1
    assert metadnode_bp.lsize == 128 * 1024
    assert metadnode_bp.psize == SECTOR
    assert len(metadnode_bp.dvas) == 3


@pytest.mark.parametrize(
    ("psize", "expect_ncols", "expect_ndata", "expect_col_sectors"),
    [
        # Hand-derived from vdev_raidz_map_alloc's own arithmetic, for ashift=12 (sector 4096),
        # dcols=4, nparity=2 -> ndata_cols = 2. s = aligned_psize >> ashift.
        #
        #   psize 4096  -> s=1:  q,r = divmod(1,2) = (0,1); r != 0 so bc = r+nparity = 3;
        #                        q == 0 so ncols = bc = 3. One data column, two parity.
        (4096, 3, 1, 1),
        #   psize 8192  -> s=2:  q,r = divmod(2,2) = (1,0); r == 0 so bc = 0;
        #                        q  > 0 so ncols = dcols = 4. Two data columns of q=1 sector.
        (8192, 4, 2, 1),
        #   psize 24576 -> s=6:  q,r = divmod(6,2) = (3,0); bc = 0; ncols = 4.
        #                        Two data columns of 3 sectors each -- this is bigfile.bin's own
        #                        L1 indirect, and the reason its address map needs two members.
        (24576, 4, 2, 3),
        #   psize 131072 -> s=32: q,r = divmod(32,2) = (16,0); bc = 0; ncols = 4.
        #                         Two data columns of 16 sectors -- one full 128KiB record.
        (131072, 4, 2, 16),
    ],
)
def test_hop1_column_arithmetic_matches_hand_derivation(
    psize: int, expect_ncols: int, expect_ndata: int, expect_col_sectors: int
) -> None:
    """The whole "how many members does this block need?" question, checked against arithmetic
    worked by hand from psize/ashift/dcols/nparity rather than against the implementation.

    A DVA offset of 0 is used deliberately: f = b % dcols = 0, so the column-to-device mapping is
    the identity and the expected column count is not entangled with the rotation.
    """
    words = [0] * 16
    # blk_prop: psize-1 in 512-byte units at bit 16; a live DVA so the blkptr is not a hole.
    words[6] = ((psize // 512) - 1) << 16
    words[0], words[1] = 0x08, 0
    bp = BlockPointer.parse(struct.pack("<16Q", *words))
    assert bp.psize == psize
    rmap = bp.columns(bp.dvas[0], ASHIFT, DCOLS, NPARITY)
    assert len(rmap.columns) == expect_ncols
    assert len(rmap.data_columns) == expect_ndata
    assert all(col.size == expect_col_sectors * SECTOR for col in rmap.data_columns)
    # And the consequence the experiment reports: a lone member can read this block directly only
    # if it holds every data column, which for expect_ndata > 1 it cannot (they are on distinct
    # devices by construction).
    assert len({col.devidx for col in rmap.data_columns}) == expect_ndata
    assert bp.parity_mirrors_data(ASHIFT, DCOLS, NPARITY) == (expect_ndata == 1)
