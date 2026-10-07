# References:
# - include/sys/vdev_impl.h (vdev label geometry: VDEV_LABELS, VDEV_PAD_SIZE, VDEV_PHYS_SIZE,
#   VDEV_UBERBLOCK_RING, VDEV_LABEL_START_SIZE, VDEV_LABEL_END_SIZE)
# - include/sys/uberblock_impl.h (uberblock_t, UBERBLOCK_MAGIC, UBERBLOCK_SHIFT)
# - Empirically confirmed against a real RAIDZ2 pool's on-disk uberblock ring (see
#   tests/test_uberblock.py): magic/version/txg/guid_sum/timestamp fields and offsets match.
# - include/sys/spa.h (blkptr_t, dva_t, and the BF64_GET/BF64_GET_SB bitfield accessors that
#   define every field packed into blk_prop and the DVA words, plus the embedded-blkptr layout
#   diagram and BPE_* accessors). The struct below is deliberately a *word array* rather than a
#   field-by-field cstruct: every interesting quantity in a blkptr is a bitfield inside one of
#   those 16 words, cstruct has no bitfield-with-shift-and-bias primitive, and the embedded-data
#   variant reinterprets 14 of the same 16 words as opaque payload. Decoding therefore lives in
#   blockptr.py, which this struct only has to feed. VERIFIED against a real RAIDZ2 pool: the
#   uberblock's own ub_rootbp decodes to psize=lsize=4096, compress=off, type=OBJSET,
#   checksum=fletcher4, three ditto DVAs, and its stored fletcher4 matches the bytes those DVAs
#   address (see tests/test_blockptr.py).
from __future__ import annotations

from dissect.cstruct import cstruct

zfs_def = """
#define VDEV_PAD_SIZE           (8 * 1024)
#define VDEV_PHYS_SIZE          (112 * 1024)
#define VDEV_UBERBLOCK_RING     (128 * 1024)
#define VDEV_LABELS             4

/* offsetof(vdev_label_t, vl_vdev_phys) */
#define VDEV_LABEL_VDEV_PHYS_OFFSET (VDEV_PAD_SIZE * 2)
/* offsetof(vdev_label_t, vl_uberblock) */
#define VDEV_LABEL_UBERBLOCK_OFFSET (VDEV_PAD_SIZE * 2 + VDEV_PHYS_SIZE)
/* sizeof(vdev_label_t): 8K + 8K + 112K + 128K */
#define VDEV_LABEL_SIZE          (VDEV_PAD_SIZE * 2 + VDEV_PHYS_SIZE + VDEV_UBERBLOCK_RING)

/* 2 * sizeof(vdev_label_t) + VDEV_BOOT_SIZE(7 << 19); how far into a vdev the usable/DVA-
 * addressable data region starts (L0 and L1 live before this, plus a legacy boot area). */
#define VDEV_LABEL_START_SIZE   (2 * VDEV_LABEL_SIZE + (7 << 19))
/* 2 * sizeof(vdev_label_t); how much of the tail of a vdev is reserved for L2 and L3. */
#define VDEV_LABEL_END_SIZE     (2 * VDEV_LABEL_SIZE)

#define UBERBLOCK_MAGIC         0x00bab10c
#define UBERBLOCK_SHIFT         10
#define MAX_UBERBLOCK_SHIFT     13

/* sizeof(blkptr_t) -- 3 dva_t (48) + blk_prop (8) + blk_pad[2] (16) + blk_phys_birth (8)
 * + blk_birth (8) + blk_fill (8) + zio_cksum_t blk_cksum (32). */
#define SPA_BLKPTRSHIFT         7
#define SPA_DVAS_PER_BP         3

/* The shift applied to every DVA asize/offset and to blk_prop's lsize/psize: those fields are
 * stored in 512-byte units regardless of the vdev's ashift. */
#define SPA_MINBLOCKSHIFT       9

/* blkptr_t as 16 little-endian words. See blockptr.py for what lives in each. */
struct blkptr {
    uint64  words[16];
};

struct uberblock {
    uint64  ub_magic;
    uint64  ub_version;
    uint64  ub_txg;
    uint64  ub_guid_sum;
    uint64  ub_timestamp;
    char    ub_rootbp[128];         // blkptr_t; opaque for phase 1 (no ZPL/DMU parsing yet)
    uint64  ub_software_version;
    uint64  ub_mmp_magic;
    uint64  ub_mmp_delay;
    uint64  ub_mmp_config;
    uint64  ub_checkpoint_txg;
    uint64  ub_raidz_reflow_info;
};
"""

c_zfs = cstruct(endian="<").load(zfs_def)
