# References:
# - include/sys/spa.h in OpenZFS -- the authoritative definition of blkptr_t, dva_t, the
#   BF64_GET/BF64_GET_SB bitfield accessors, and the embedded-blkptr (BPE_*) layout. Every
#   accessor below is a direct transcription; the macro it comes from is named in its own
#   docstring so the mapping is checkable rather than asserted.
# - include/sys/zio.h (ZIO_CHECKSUM_*), include/sys/zio_compress.h (ZIO_COMPRESS_*) and
#   include/sys/dmu.h (dmu_object_type_t) for the three small enums whose *numeric* values this
#   module has to get exactly right. ZIO_COMPRESS_ZLE == 14 and ZIO_COMPRESS_LZ4 == 15, and the
#   off-by-one here is not hypothetical: an earlier draft of this module had LZ4 at 16, which
#   sent every real LZ4 indirect block through a ZLE decompressor and produced structurally
#   plausible but entirely wrong blkptrs (lsize 25,308,672 out of a 128 KiB block) rather than an
#   exception. The enum values below are the ones that decode the real corpus.
# - Empirically confirmed against a real RAIDZ2 pool (the evaluation corpus's c4_zfs_raidz2/clean_bigfile,
#   ashift=12, dcols=4, nparity=2). See tests/test_blockptr.py. Two independent checks:
#     * The uberblock's ub_rootbp decodes to psize=lsize=4096, compress=off, type=OBJSET,
#       checksum=fletcher4, level=0, with three ditto DVAs -- and the fletcher4 of the bytes
#       those DVAs address (reconstructed through compute_row_map) equals the checksum stored in
#       the blkptr itself. A wrong field offset anywhere in the word map fails that.
#     * Walking that pool's DMU down to a 64 MiB file's 512 L0 blkptrs reproduces, to the byte,
#       the DVA offsets that `zdb -ddddddd` reports for the same file: 510 of 511 adjacent pairs
#       exactly one row_asize (0x42000) apart, and one pair 0x8a000 apart at blkid 300.
"""Decoding of ZFS block pointers (``blkptr_t``).

A blkptr is 128 bytes -- 16 little-endian 64-bit words -- and almost nothing in it is a plain
field. Sizes, compression, object type, level and the DVA vdev/offset/asize triple are all
bitfields packed into those words, several of them with a shift (they count 512-byte units, not
bytes, regardless of the vdev's ashift) and some with a bias of 1 (a stored 0 means 1 unit, so
that a zero-filled blkptr is unambiguously "no block"). ``dissect.zfs.c_zfs`` therefore exposes
the struct as a bare word array and this module does the decoding.

Two variants share the same 128 bytes:

``BP_IS_EMBEDDED`` clear
    The normal case: up to ``SPA_DVAS_PER_BP`` (3) *ditto* DVAs, each an independent (vdev,
    offset, asize) allocation of the same content. Metadata defaults to two copies and pool-wide
    metadata (the MOS and objset blocks) to three, so a blkptr routinely names two or three
    physically distinct places the same block can be read from.

``BP_IS_EMBEDDED`` set
    The block's (compressed) contents are stored *inside the blkptr*, in the 14 words that are
    not ``blk_prop`` and ``blk_birth`` -- 112 bytes of payload, no DVA, no I/O. ``lsize`` and
    ``psize`` move to different bit positions and count bytes rather than sectors. This is not an
    exotic case: with the ``embedded_data`` feature enabled (the default), a small directory's
    entire micro-ZAP routinely lives here, so a walker that ignores it sees a garbage DVA instead
    of a directory.

Why this module also knows about RAIDZ: :meth:`BlockPointer.columns` answers the question a
forensic caller actually has -- given a blkptr and a RAIDZ geometry, *which members do I need in
order to read this block?* That is ``psize`` rounded up to the vdev's sector size, fed through
:func:`dissect.zfs.raidz.compute_row_map`. The rounding matters: a 512-byte block on an
ashift=12 vdev still occupies a whole 4096-byte sector, and passing the raw 512 to
``compute_row_map`` yields a zero-column map (``size >> ashift == 0``) rather than an error.
"""

from __future__ import annotations

import struct
from dataclasses import dataclass

from dissect.zfs import raidz
from dissect.zfs.c_zfs import c_zfs
from dissect.zfs.exceptions import Error

#: Words of a blkptr that are *not* embedded payload: ``blk_prop`` and ``blk_birth``.
#: (spa.h's embedded-blkptr diagram: word 6 carries the sizes/type, word 0xa the birth txg.)
BPE_NON_PAYLOAD_WORDS = (6, 10)
#: The 14 payload words, in the order ``decode_embedded_bp_compressed()`` concatenates them.
BPE_PAYLOAD_WORDS = tuple(w for w in range(16) if w not in BPE_NON_PAYLOAD_WORDS)
#: 14 words * 8 bytes -- the hard ceiling on how much data can be embedded in a blkptr.
BPE_PAYLOAD_SIZE = len(BPE_PAYLOAD_WORDS) * 8

#: ``zio_compress.h``. Only the values this module can act on are named; see the module
#: docstring for why the exact numbers matter.
ZIO_COMPRESS_INHERIT = 0
ZIO_COMPRESS_ON = 1
ZIO_COMPRESS_OFF = 2
ZIO_COMPRESS_LZJB = 3
ZIO_COMPRESS_EMPTY = 4
ZIO_COMPRESS_ZLE = 14
ZIO_COMPRESS_LZ4 = 15
ZIO_COMPRESS_ZSTD = 16

COMPRESS_NAMES = {
    ZIO_COMPRESS_INHERIT: "inherit",
    ZIO_COMPRESS_ON: "on",
    ZIO_COMPRESS_OFF: "off",
    ZIO_COMPRESS_LZJB: "lzjb",
    ZIO_COMPRESS_EMPTY: "empty",
    **{n: f"gzip-{n - 4}" for n in range(5, 14)},
    ZIO_COMPRESS_ZLE: "zle",
    ZIO_COMPRESS_LZ4: "lz4",
    ZIO_COMPRESS_ZSTD: "zstd",
}

#: ``zio.h``. fletcher4 is the default for everything except the ZIL and dedup tables.
ZIO_CHECKSUM_FLETCHER_2 = 6
ZIO_CHECKSUM_FLETCHER_4 = 7

#: ``dmu.h``, only the types a metadata walk has to recognise by number.
DMU_OT_OBJECT_DIRECTORY = 1
DMU_OT_PLAIN_FILE_CONTENTS = 19
DMU_OT_DIRECTORY_CONTENTS = 20
DMU_OT_MASTER_NODE = 21
DMU_OT_DNODE = 10
DMU_OT_OBJSET = 11
DMU_OT_DSL_DIR = 12


def _bf(word: int, low: int, length: int) -> int:
    """``BF64_GET(x, low, len)`` -- ``len`` bits of ``word`` starting at bit ``low``."""
    return (word >> low) & ((1 << length) - 1)


def _bf_sb(word: int, low: int, length: int, shift: int, bias: int) -> int:
    """``BF64_GET_SB(x, low, len, shift, bias)`` -- ``(field + bias) << shift``.

    The bias is what makes a wholly zero blkptr mean "no block" rather than "a 512-byte block at
    offset 0": every size field stores one less than its true value, so 0 is unrepresentable as a
    real size.
    """
    return (_bf(word, low, length) + bias) << shift


@dataclass(frozen=True)
class DVA:
    """One Data Virtual Address: a single physical allocation of a block's contents.

    ``offset`` and ``asize`` are bytes, already shifted out of the 512-byte units they are stored
    in. ``offset`` is relative to the start of the vdev's *usable* region, i.e. it still needs
    ``VDEV_LABEL_START_SIZE`` added before it addresses anything on a member's media -- and, on a
    whole-disk vdev, the ZFS partition's own offset on top of that.

    ``asize`` is the *allocated* footprint, which on RAIDZ includes parity and the allocator's
    skip sectors and so is strictly larger than the block's ``psize``. It is not a length to read;
    :func:`dissect.zfs.raidz.compute_row_asize` is the function that relates the two.
    """

    vdev: int
    offset: int
    asize: int
    gang: bool
    #: Index of this DVA within its blkptr (0..2). Which *copy* this is, for diagnostics.
    index: int = 0

    @property
    def is_empty(self) -> bool:
        return self.asize == 0 and self.offset == 0

    @classmethod
    def parse(cls, word0: int, word1: int, index: int = 0) -> DVA:
        """``DVA_GET_VDEV/GRID/ASIZE`` (word 0) and ``DVA_GET_GANG/OFFSET`` (word 1)."""
        return cls(
            # DVA_GET_VDEV: BF64_GET(word0, 32, SPA_VDEVBITS=24)
            vdev=_bf(word0, 32, 24),
            # DVA_GET_OFFSET: BF64_GET_SB(word1, 0, SPA_OFFSETBITS=63, SPA_MINBLOCKSHIFT, 0)
            offset=_bf_sb(word1, 0, 63, c_zfs.SPA_MINBLOCKSHIFT, 0),
            # DVA_GET_ASIZE: BF64_GET_SB(word0, 0, SPA_ASIZEBITS=24, SPA_MINBLOCKSHIFT, 0)
            asize=_bf_sb(word0, 0, 24, c_zfs.SPA_MINBLOCKSHIFT, 0),
            # DVA_GET_GANG: BF64_GET(word1, 63, 1)
            gang=bool(_bf(word1, 63, 1)),
            index=index,
        )


@dataclass(frozen=True)
class BlockPointer:
    """A decoded ``blkptr_t``.

    ``dvas`` holds only the non-empty DVAs, in stored order, so ``len(bp.dvas)`` is the number of
    ditto copies actually allocated. For an embedded blkptr it is empty and :attr:`payload`
    carries the (still compressed) contents instead.
    """

    lsize: int
    psize: int
    compress: int
    checksum: int | None
    type: int
    level: int
    birth: int
    fill: int
    embedded: bool
    embedded_type: int | None
    dvas: tuple[DVA, ...]
    payload: bytes | None
    cksum: tuple[int, int, int, int] | None
    words: tuple[int, ...]

    @property
    def is_hole(self) -> bool:
        """True if this blkptr names nothing at all -- a hole (sparse region) or an unused slot."""
        return not self.embedded and not self.dvas

    @property
    def compress_name(self) -> str:
        return COMPRESS_NAMES.get(self.compress, f"unknown-{self.compress}")

    @classmethod
    def parse(cls, buf: bytes) -> BlockPointer:
        """Decode 128 bytes into a :class:`BlockPointer`.

        Raises:
            Error: If fewer than ``sizeof(blkptr_t)`` bytes were supplied. Anything 128 bytes long
                decodes -- including a zero-filled slot, which is a legitimate hole and is
                reported via :attr:`is_hole` rather than as an error.
        """
        if len(buf) < 1 << c_zfs.SPA_BLKPTRSHIFT:
            raise Error(f"blkptr needs {1 << c_zfs.SPA_BLKPTRSHIFT} bytes, got {len(buf)}")
        words = struct.unpack_from("<16Q", buf, 0)
        prop = words[6]
        # BP_IS_EMBEDDED: BF64_GET(blk_prop, 39, 1)
        if _bf(prop, 39, 1):
            payload = b"".join(struct.pack("<Q", words[w]) for w in BPE_PAYLOAD_WORDS)
            return cls(
                # BPE_GET_LSIZE: BF64_GET_SB(blk_prop, 0, 25, 0, 1) -- bytes, not sectors
                lsize=_bf_sb(prop, 0, 25, 0, 1),
                # BPE_GET_PSIZE: BF64_GET_SB(blk_prop, 25, 7, 0, 1) -- at most BPE_PAYLOAD_SIZE
                psize=_bf_sb(prop, 25, 7, 0, 1),
                compress=_bf(prop, 32, 7),
                checksum=None,  # embedded data is covered by the parent's checksum, not its own
                type=_bf(prop, 48, 8),
                level=_bf(prop, 56, 5),
                birth=words[10],
                fill=1,
                embedded=True,
                # BPE_GET_ETYPE: BF64_GET(blk_prop, 40, 8)
                embedded_type=_bf(prop, 40, 8),
                dvas=(),
                payload=payload,
                cksum=None,
                words=words,
            )
        dvas = tuple(
            dva
            for dva in (DVA.parse(words[2 * i], words[2 * i + 1], i) for i in range(c_zfs.SPA_DVAS_PER_BP))
            if not dva.is_empty
        )
        return cls(
            # BP_GET_LSIZE: BF64_GET_SB(blk_prop, 0, SPA_LSIZEBITS=16, SPA_MINBLOCKSHIFT, 1)
            lsize=_bf_sb(prop, 0, 16, c_zfs.SPA_MINBLOCKSHIFT, 1),
            # BP_GET_PSIZE: BF64_GET_SB(blk_prop, 16, SPA_PSIZEBITS=16, SPA_MINBLOCKSHIFT, 1)
            psize=_bf_sb(prop, 16, 16, c_zfs.SPA_MINBLOCKSHIFT, 1),
            # BP_GET_COMPRESS: BF64_GET(blk_prop, 32, SPA_COMPRESSBITS=7)
            compress=_bf(prop, 32, 7),
            # BP_GET_CHECKSUM: BF64_GET(blk_prop, 40, 8)
            checksum=_bf(prop, 40, 8),
            # BP_GET_TYPE: BF64_GET(blk_prop, 48, 8)
            type=_bf(prop, 48, 8),
            # BP_GET_LEVEL: BF64_GET(blk_prop, 56, 5)
            level=_bf(prop, 56, 5),
            birth=words[10],
            fill=words[11],
            embedded=False,
            embedded_type=None,
            dvas=dvas,
            payload=None,
            cksum=tuple(words[12:16]),
            words=words,
        )

    def aligned_psize(self, ashift: int) -> int:
        """``psize`` rounded up to the vdev's sector size -- the length to hand ``compute_row_map``.

        ZFS stores ``psize`` in 512-byte units, so a blkptr can legitimately claim a 512-byte
        physical size on an ashift=12 vdev, where the smallest thing that can be allocated is
        4096 bytes. Passing the unrounded value to ``compute_row_map`` makes ``size >> ashift``
        zero, which yields an empty column map -- a silently unreadable block rather than a
        diagnosable one. Real ZFS rounds in ``vdev_psize_to_asize()``; so does this.
        """
        sector = 1 << ashift
        return -(-self.psize // sector) * sector

    def columns(self, dva: DVA, ashift: int, dcols: int, nparity: int) -> raidz.RaidzMap:
        """The RAIDZ column map for one of this blkptr's DVAs.

        This is the "which members do I need?" question in its exact form: the returned map's
        ``data_columns`` are the columns that carry the block's bytes, in order, and each names
        the ``devidx`` it lives on. A caller holding a subset of members can read the block
        directly iff every data column's ``devidx`` is in that subset.

        Raises:
            RAIDZError: propagated from ``compute_row_map`` for an unaligned DVA offset.
        """
        if self.embedded:
            raise Error("an embedded blkptr has no DVA and no RAIDZ columns; read `payload`")
        return raidz.compute_row_map(
            offset=dva.offset,
            size=self.aligned_psize(ashift),
            ashift=ashift,
            dcols=dcols,
            nparity=nparity,
        )

    def parity_mirrors_data(self, ashift: int, dcols: int, nparity: int) -> bool:
        """True if this block's rows have exactly ONE data column, making every parity column a
        byte-identical copy of it.

        This is a real and easily-missed property of RAIDZ, not a curiosity. P is the XOR of the
        data columns, so with a single data column P *is* that column; and Q is built by the fold
        ``acc = MUL2(acc) XOR next_column`` seeded from the first data column (see raidz.py's
        header), so with a single data column Q is that column too. A block whose ``psize`` fits
        in one sector therefore exists in ``nparity + 1`` byte-identical copies spread over
        ``nparity + 1`` different members -- per DVA, and metadata typically has two or three
        DVAs. Any claim that a block "needs at least ``dcols - nparity`` members" is false for
        exactly these blocks, which happen to include the uberblock's own MOS root block.

        Verified rather than assumed: tests/test_blockptr.py reads all three columns of a real
        single-data-column block off three different members and asserts they are identical.
        """
        if self.embedded:
            return False
        sector = 1 << ashift
        return self.aligned_psize(ashift) // sector <= (dcols - nparity) and (
            self.aligned_psize(ashift) // sector == 1
        )


def parse_blkptr(buf: bytes) -> BlockPointer:
    """Convenience alias for :meth:`BlockPointer.parse`."""
    return BlockPointer.parse(buf)


def iter_blkptrs(buf: bytes) -> list[BlockPointer]:
    """Decode a packed array of blkptrs -- e.g. the contents of an indirect (level > 0) block.

    Holes are *kept*, at their own index, because an indirect block's slot index is the low bits
    of the block id being looked up; dropping empty slots would silently shift every later blkptr
    to the wrong file offset.
    """
    size = 1 << c_zfs.SPA_BLKPTRSHIFT
    return [BlockPointer.parse(buf[i * size : (i + 1) * size]) for i in range(len(buf) // size)]
