#!/usr/bin/env python3
"""Subprocess shim: run inside the dissect.zfs `feat/zfs-blockptr` worktree's OWN venv (see
badrange.py's module docstring for why raidcorpusgen never imports dissect directly).

Walks the ZFS metadata chain of a RAIDZ2 pool using the bytes of exactly ONE member, and records
the hop at which the chain breaks. Reads only from `--survivor`; every other member's image is
opened solely so its vdev label can be read to establish the children ordering (see
`_member_roles`), never for data.

WHAT IS BORROWED AND WHAT IS NEW. Borrowed from the dissect.zfs fork: `label`/`uberblock` (the
label and uberblock-ring parse that already worked from a lone member), `blockptr` (new on the
`feat/zfs-blockptr` branch -- the blkptr_t decode, including embedded blkptrs and the
psize-to-columns question), and `raidz.compute_row_map` (the DVA-to-column arithmetic). New and
local to this shim: the DMU layer -- dnode_phys_t, objset_phys_t, micro and fat ZAP, the
level-walk through indirect blocks -- plus LZ4/ZLE decompression and fletcher4. That split is
deliberate. The blkptr decode is a general library capability and belongs upstream; a partial DMU
implementation written to answer one experiment's question does not, and the repo's other shims
carry their own standalone helpers for the same reason.

READ DISCIPLINE. Every read here is a seek() plus a bounded read() of a length that came out of a
DVA or a struct field. Nothing scans, and nothing reads a member whole -- the members are 2 GB
each and a naive full-image read has already cost this project a whole tmux session. The largest
single read this shim ever issues is one 128 KiB indirect block's worth of columns.

WHY PARITY COLUMNS ARE READ AS DATA, AND WHEN THAT IS LEGITIMATE. A RAIDZ row whose psize fits in
one sector has exactly ONE data column. P is then the XOR of a single column, and Q the MUL2-fold
seeded from that same single column, so both parity columns are byte-identical to the data column
(see dissect.zfs.blockptr.BlockPointer.parity_mirrors_data, and tests/test_blockptr.py which reads
all three off three different members and asserts equality). For those blocks -- and only those --
this shim will satisfy a read from a parity column, and records `read_via=parity_mirror` when it
does. For any block with two or more data columns it will not: those need every data column, and
a lone member holding one of two cannot reconstruct the other from nothing.

WHAT A FALSE `hop_reachable` MEANS. It means this shim, holding only that member, could not obtain
the block. It does not mean the block is unobtainable in principle -- `stop_reason` names the
specific obstacle (which columns were needed, which the member held) so the claim stays as narrow
as the measurement.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import struct
import sys
from dataclasses import dataclass, field
from pathlib import Path

import lz4.block
import numpy as np

from dissect.util.stream import RelativeStream
from dissect.zfs import label as zfs_label
from dissect.zfs import raidz
from dissect.zfs.blockptr import COMPRESS_NAMES, BlockPointer
from dissect.zfs.c_zfs import c_zfs
from dissect.zfs.uberblock import iter_uberblocks, read_uberblock_ring

sys.path.insert(0, str(Path(__file__).resolve().parent))
# V7-MIX: member-set identity (pool_guid/top_guid/guid against the newest-txg anchor, no slot overwrite,
# elimination only when it is the sole candidate, all disclosed). Stdlib only.
from _shim_zfs_identity import REFUSAL_EXIT, ZfsMemberSetError, null_meta as null_mix_meta, select_members  # noqa: E402,F401
import _shim_zfs_partition as _zfs_partition  # noqa: E402  (FIXARM ZFSFALL: backup GPT / vdev-label probe)
from _fixarm import fixarm_on  # noqa: E402  (FD2-FIXARM: the repo-level fixes run on fd2d trees only)
from _fixarm import survpad_on  # noqa: E402,F401  (FD2E-SURVPAD: fd2e trees only)
from _fixarm import perpos_on  # noqa: E402,F401  (FD2F-PERPOS: fd2f trees only)

SECTOR_SIZE = 512
GPT_SIGNATURE = b"EFI PART"
#: Byte offset of ub_rootbp inside an uberblock: five uint64 fields precede it.
UB_ROOTBP_OFFSET = 40
BLKPTR_SIZE = 128
DNODE_SIZE = 512
#: dnode_phys_t: 8 one-byte fields, datablkszsec/bonuslen/extra_slots/pad2 (8), maxblkid (8),
#: used (8), pad3[4] (32) -- so dn_blkptr[] begins here.
DNODE_BLKPTR_OFFSET = 64

ZIO_COMPRESS_OFF = 2
ZIO_COMPRESS_EMPTY = 4
ZIO_COMPRESS_ZLE = 14
ZIO_COMPRESS_LZ4 = 15
ZIO_CHECKSUM_FLETCHER_4 = 7

#: zap_leaf.h / zap_impl.h. The top bit marks a ZAP block; the low bits say which kind.
ZBT_LEAF = 1 << 63
ZBT_HEADER = (1 << 63) + 1
ZBT_MICRO = (1 << 63) + 3
ZAP_MAGIC = 0x2F52AB2AB
ZAP_CHUNK_ARRAY = 251
ZAP_CHUNK_ENTRY = 252
ZAP_LEAF_CHAIN_END = 0xFFFF
#: mzap_ent_phys_t is 64 bytes: value (8), cd (4), pad (2), name (50); mz_chunk[] starts at 64.
MZAP_ENT_LEN = 64
MZAP_HEADER_LEN = 64
MZAP_NAME_OFFSET = 14

#: dsl_dir_phys_t.dd_head_dataset_obj, and dsl_dataset_phys_t.ds_bp -- both offsets into the
#: owning dnode's bonus buffer.
DSL_DIR_HEAD_DATASET_OBJ = 8
DSL_DATASET_BP = 128
#: Directory-entry ZAP values pack the object number into the low 48 bits (ZFS_DIRENT_OBJ).
ZFS_DIRENT_OBJ_MASK = (1 << 48) - 1

MOS_OBJECT_DIRECTORY = 1
ZPL_MASTER_NODE = 1


# ------------------------------------------------------------------ GPT (standalone, per shim)

@dataclass
class GptEntry:
    first_lba: int
    last_lba: int

    @property
    def offset(self) -> int:
        return self.first_lba * SECTOR_SIZE

    @property
    def size(self) -> int:
        return (self.last_lba - self.first_lba + 1) * SECTOR_SIZE


def find_zfs_partition(path: Path) -> GptEntry:
    """The largest GPT partition on a raw whole-disk image.

    Duplicated (dependency-free, standalone) from _shim_zfs_read_partial.py for the same reason
    that shim duplicates it from the fork's tests/_util/gpt.py: ZFS auto-partitions a whole-disk
    vdev, so the vdev's own address space starts ~1 MiB in, and this subprocess has no access to
    the fork's tests package.
    """
    with path.open("rb") as fh:
        fh.seek(SECTOR_SIZE)
        hdr = fh.read(SECTOR_SIZE)
        if hdr[:8] != GPT_SIGNATURE:
            raise ValueError(f"Not a GPT header at LBA1 of {path} (got {hdr[:8]!r})")
        entry_lba, entry_count, entry_size = struct.unpack_from("<QII", hdr, 72)
        fh.seek(entry_lba * SECTOR_SIZE)
        raw = fh.read(entry_count * entry_size)
    entries = []
    for i in range(entry_count):
        e = raw[i * entry_size : (i + 1) * entry_size]
        if e[0:16] == b"\x00" * 16:
            continue
        first, last = struct.unpack_from("<QQ", e, 32)
        entries.append(GptEntry(first, last))
    if not entries:
        raise ValueError(f"No GPT partitions found on {path}")
    return max(entries, key=lambda e: e.size)


# ------------------------------------------------------------------ decompression + checksum

def fletcher4(buf: bytes) -> tuple[int, int, int, int]:
    """fletcher_4_native over 32-BIT words into 64-bit accumulators.

    The word width is the whole subtlety: run this over uint64 words and you get a
    plausible-looking checksum that matches nothing. Confirmed by making it match a real block's
    stored blk_cksum only after the change.

    Runs as 4 chained numpy.cumsum passes rather than a pure-Python struct.iter_unpack loop --
    this function runs on every block pointer a survivor-walk sweep visits, and the loop form was
    ~90% of the sweep's wall-clock. Verified bit-identical to the original (including uint64
    wraparound) against a real block's own stored blk_cksum; dtype=np.uint64 is passed explicitly
    to every cumsum call since relying on numpy's implicit promotion would be a real
    cross-platform risk for a checksum whose whole point is bit-exact reproducibility.
    """
    words = np.frombuffer(buf, dtype="<u4").astype(np.uint64)
    if words.size == 0:
        return 0, 0, 0, 0
    a = np.cumsum(words, dtype=np.uint64)
    b = np.cumsum(a, dtype=np.uint64)
    c = np.cumsum(b, dtype=np.uint64)
    d = np.cumsum(c, dtype=np.uint64)
    return int(a[-1]), int(b[-1]), int(c[-1]), int(d[-1])


def zle_decompress(src: bytes, dlen: int, level: int = 64) -> bytes:
    """zle_decompress() from module/zfs/zle.c, at the level=64 the ZLE entry in the zio_compress
    table uses: a leading byte < level introduces that many+1 literal bytes, otherwise it encodes
    (byte+1-level) zero bytes."""
    out = bytearray()
    i = 0
    while i < len(src) and len(out) < dlen:
        run = 1 + src[i]
        i += 1
        if run <= level:
            out += src[i : i + run]
            i += run
        else:
            out += b"\x00" * (run - level)
    return bytes(out[:dlen])


def lz4_decompress(src: bytes, dlen: int) -> bytes:
    """ZFS's LZ4 framing: a 4-byte BIG-endian compressed length, then a plain LZ4 block.

    The big-endian length prefix is ZFS's own addition (lz4_compress_zfs writes it), not part of
    the LZ4 format, and it is counted inside psize. That framing logic is hand-written and stays
    that way (it is the opposite of the `lz4` package's own frame format, which uses a
    little-endian *uncompressed*-size prefix) -- but the inner block itself is exactly what
    `lz4.block.decompress` expects (ZFS's "raw block" format, no frame/xxhash), so that decode is
    a real dependency rather than a hand-rolled token/match-copy loop. Verified byte-identical to
    the original against a real, LZ4-compressed MOS objset metadnode indirect block.
    """
    (csize,) = struct.unpack_from(">I", src, 0)
    s = src[4 : 4 + csize]
    return lz4.block.decompress(s, uncompressed_size=dlen)


def lz4_decompress_truncated(src: bytes, dlen: int) -> tuple[bytes, str]:
    """Decompress as much of a TRUNCATED ZFS-framed LZ4 stream as is fully determined.

    This is the whole basis of the partial-address-map result, so what it does and does not do
    matters. LZ4 is a sequential stream of (literal run, back-reference) sequences: every output
    byte depends only on bytes already emitted, so a stream truncated at an arbitrary point still
    determines an exact PREFIX of its output. It has no restart points and no framing, so it
    determines nothing about the suffix -- which makes the recovery strictly asymmetric between
    the member holding the first data column and the member holding the second.

    Returns (output, why_it_stopped). The output is only ever bytes this function could fully
    justify: it stops at the first sequence that runs off the end of the input, and it never
    emits a partially-copied back-reference. `why_it_stopped` distinguishes a clean end of stream
    (nothing was truncated) from each way of running out, because "the stream ended" and "I ran
    out of input" are different claims about the result.
    """
    (csize,) = struct.unpack_from(">I", src, 0)
    s = src[4 : 4 + csize]
    out = bytearray()
    i = 0
    while i < len(s):
        token = s[i]
        i += 1
        lit = token >> 4
        if lit == 15:
            while True:
                if i >= len(s):
                    return bytes(out), "truncated inside a literal length"
                b = s[i]
                i += 1
                lit += b
                if b != 255:
                    break
        if i + lit > len(s):
            # The literal bytes present are still fully determined; emit them and stop.
            out += s[i:]
            return bytes(out), "truncated mid-literal"
        out += s[i : i + lit]
        i += lit
        if i + 2 > len(s):
            return bytes(out), "truncated before a match offset"
        (off,) = struct.unpack_from("<H", s, i)
        i += 2
        match = token & 0xF
        if match == 15:
            while True:
                if i >= len(s):
                    return bytes(out), "truncated inside a match length"
                b = s[i]
                i += 1
                match += b
                if b != 255:
                    break
        match += 4
        start = len(out) - off
        if start < 0:
            return bytes(out), "match refers to output before the start of the stream"
        for j in range(match):
            out.append(out[start + j])
        if len(out) >= dlen:
            break
    return bytes(out[:dlen]), "clean end of stream"


def decompress(bp: BlockPointer, raw: bytes) -> bytes:
    if bp.compress in (ZIO_COMPRESS_OFF, ZIO_COMPRESS_EMPTY) or bp.psize == bp.lsize:
        return raw[: bp.lsize]
    if bp.compress == ZIO_COMPRESS_ZLE:
        return zle_decompress(raw, bp.lsize)
    if bp.compress == ZIO_COMPRESS_LZ4:
        return lz4_decompress(raw, bp.lsize)
    raise NotImplementedError(f"compression {bp.compress} ({bp.compress_name}) not implemented")


# ------------------------------------------------------------------ the survivor-only reader

@dataclass
class ReadResult:
    """One attempt to obtain a block using only the survivor's media."""

    data: bytes | None
    dva_index: int | None = None
    read_via: str = ""
    reason: str = ""
    cols_needed: int | None = None
    cols_on_member: int | None = None
    parity_cols_on_member: int | None = None
    checksum_ok: bool | None = None
    per_dva: list = field(default_factory=list)
    #: PQ ROW RECONSTRUCTION PROVENANCE (see SurvivorReader.read()). `pq_attempted` is True iff
    #: this block needed the generalized raidz.compute_row_map/read_row path for at least one DVA
    #: (i.e. neither a literal all-data-columns-present read nor the single-column parity-mirror
    #: shortcut could satisfy it) -- False/default means that path was never reached, either
    #: because an earlier read already succeeded or because no DVA was even tried (embedded/hole).
    #: `pq_result` is True only for a checksum-VERIFIED reconstruction, False for an attempt that
    #: was mathematically impossible (RAIDZError: too many columns missing for this vdev's
    #: nparity) or that reconstructed bytes failing the block's own fletcher4 (REJECTED, per this
    #: project's "a wrong reconstruction must be rejected, not silently accepted" rule), and stays
    #: None when `pq_attempted` is False -- empty is never zero. `pq_members_used` names exactly
    #: which devidx's bytes fed a *successful* reconstruction (the oracle-input disclosure for
    #: this leg); empty whenever `pq_result` is not True.
    pq_attempted: bool = False
    pq_result: bool | None = None
    pq_members_used: str = ""


class SurvivorReader:
    """Reads ZFS blocks using exactly one member's bytes.

    `role` maps a member's devidx (its position in the vdev's `children[]`) to the open file plus
    that image's own partition offset. Only `survivor`'s entry is ever read from.
    """

    def __init__(self, survivor: int, handles: dict, ashift: int, dcols: int, nparity: int) -> None:
        #: The member whose point of view this walk reports. For a single-survivor run it is also
        #: the only readable member; for the control run it is one of several.
        self.survivor = survivor
        #: devidx -> (partition offset, open file). Only members in here are ever read, which is
        #: what makes "from one member alone" a property of the rig rather than of good intentions.
        self.handles = handles
        self.ashift = ashift
        self.dcols = dcols
        self.nparity = nparity

    @property
    def allowed(self) -> set:
        return set(self.handles)

    def _read_column(self, col: raidz.RaidzColumn) -> bytes:
        base, fh = self.handles[col.devidx]
        fh.seek(base + c_zfs.VDEV_LABEL_START_SIZE + col.offset)
        return fh.read(col.size)

    def describe(self, bp: BlockPointer) -> list[dict]:
        """Per-DVA column accounting -- the raw material of every hop row, computed whether or not
        the read then succeeds."""
        out = []
        for dva in bp.dvas:
            rmap = bp.columns(dva, self.ashift, self.dcols, self.nparity)
            data_cols = rmap.data_columns
            parity_cols = rmap.parity_columns
            on_data = [c for c in data_cols if c.devidx in self.allowed]
            on_parity = [c for c in parity_cols if c.devidx in self.allowed]
            out.append(
                {
                    "dva_index": dva.index,
                    "dva_vdev": dva.vdev,
                    "dva_offset": dva.offset,
                    "dva_asize": dva.asize,
                    "data_sectors": bp.aligned_psize(self.ashift) >> self.ashift,
                    "cols_needed": len(data_cols),
                    "cols_on_this_member": len(on_data),
                    "parity_cols_on_this_member": len(on_parity),
                    "data_devs": [c.devidx for c in data_cols],
                    "parity_devs": [c.devidx for c in parity_cols],
                    "block_fully_on_survivor": len(on_data) == len(data_cols)
                    or (len(data_cols) == 1 and bool(on_parity)),
                }
            )
        return out

    def read(self, bp: BlockPointer) -> ReadResult:
        """Obtain a block, verifying it before believing it.

        ORDER MATTERS, and it is ZFS's own: read the psize bytes, check the checksum, and only
        then decompress. Doing it the other way round is not merely inelegant -- an older
        uberblock's blkptr can point at space a later transaction group has since reallocated, and
        those bytes are real, readable, and unrelated. Decompressing them first either throws
        (LZ4 rejecting a bogus match offset, which is how this was found while sweeping txg 4) or,
        worse, succeeds into structurally plausible garbage. The checksum is what distinguishes
        "this is the block" from "this is whatever now lives at that address".

        A failed checksum falls through to the next ditto copy rather than giving up, which is
        also what real ZFS does: the copies are independent allocations and only one of them may
        have been overwritten.
        """
        if bp.embedded:
            try:
                return ReadResult(
                    data=decompress(bp, bp.payload[: bp.psize]),
                    read_via="embedded_in_blkptr",
                )
            except (ValueError, NotImplementedError, struct.error) as e:
                return ReadResult(data=None, reason=f"embedded payload did not decompress: {e}")
        if bp.is_hole:
            return ReadResult(data=None, reason="hole: the blkptr names no DVA")
        per_dva = self.describe(bp)
        mirrors = bp.parity_mirrors_data(self.ashift, self.dcols, self.nparity)
        rejected = []
        pq_attempted_any = False
        for dva in bp.dvas:
            rmap = bp.columns(dva, self.ashift, self.dcols, self.nparity)
            data_cols = rmap.data_columns
            pq_members: list[int] | None = None
            if all(c.devidx in self.allowed for c in data_cols):
                raw = b"".join(self._read_column(c) for c in data_cols)[: bp.psize]
                via = "data_columns"
            elif mirrors and any(c.devidx in self.allowed for c in rmap.parity_columns):
                mirror = next(c for c in rmap.parity_columns if c.devidx in self.allowed)
                raw = self._read_column(mirror)[: bp.psize]
                via = f"parity_mirror(map_index={mirror.map_index})"
            elif any(c.devidx in self.allowed for c in rmap.columns):
                # GENERALIZED ROW RECONSTRUCTION. Everything above only ever asks whether one
                # SPECIFIC column's devidx sits among the held members -- neither branch ever
                # asks the question raidz.read_row already answers for file data: are this row's
                # missing columns, collectively, within this vdev's nparity given whatever set of
                # members is currently held (which may be >1 for a degraded-but-not-single-member
                # run, not just the single-member case above)? That question was previously never
                # asked for metadata blocks at all -- this is the hook this module's docstring and
                # RAIDPaper's task both call for. `raidz.read_row` raises RAIDZError when the
                # answer is no (too many columns missing for nparity); a wrong-column count is
                # therefore never silently accepted, only ever an explicit, attributable failure.
                #
                # Gated on `any(... in self.allowed)` -- i.e. this DVA's row touches the held
                # member(s) at all -- rather than tried unconditionally: when it touches NONE of
                # them, raidz.read_row is guaranteed to fail (0 held columns can never satisfy
                # nparity's tolerance) and the bottom of this function already has a more specific,
                # named reason for that exact case ("holds no column at all of any ditto copy").
                # Trying anyway would only replace that reason with a generic rejection, for a
                # dva this cannot possibly help.
                pq_attempted_any = True
                children = {
                    i: _VdevFile(fh, base + c_zfs.VDEV_LABEL_START_SIZE)
                    for i, (base, fh) in self.handles.items()
                }
                try:
                    raw = raidz.read_row(rmap, children)[: bp.psize]
                except raidz.RAIDZError as e:
                    rejected.append(
                        f"dva{dva.index} (0x{dva.offset:x}): PQ row reconstruction attempted over "
                        f"held members {sorted(self.allowed)} and was NOT possible: {e}"
                    )
                    continue
                pq_members = sorted(self.allowed)
                via = f"pq_reconstructed(members={pq_members})"
            else:
                continue
            ck = None
            if bp.checksum == ZIO_CHECKSUM_FLETCHER_4 and bp.cksum is not None:
                ck = fletcher4(raw) == bp.cksum
                if not ck:
                    rejected.append(
                        (
                            f"dva{dva.index} (0x{dva.offset:x}) read via {via} but its fletcher4 "
                            "does not match the blkptr's -- the space has been reallocated since "
                            "this blkptr was written"
                        )
                        if pq_members is None
                        else (
                            f"dva{dva.index} (0x{dva.offset:x}) PQ-reconstructed over members "
                            f"{pq_members} but its fletcher4 does NOT match the blkptr's -- "
                            "REJECTED as a failed reconstruction, not returned as a success"
                        )
                    )
                    continue
            d = per_dva[dva.index if dva.index < len(per_dva) else 0]
            try:
                data = decompress(bp, raw)
            except (ValueError, NotImplementedError, struct.error) as e:
                rejected.append(f"dva{dva.index} passed its checksum but did not decompress: {e}")
                continue
            return ReadResult(
                data=data,
                dva_index=dva.index,
                read_via=via,
                cols_needed=d["cols_needed"],
                cols_on_member=d["cols_on_this_member"],
                parity_cols_on_member=d["parity_cols_on_this_member"],
                checksum_ok=ck,
                per_dva=per_dva,
                pq_attempted=pq_members is not None,
                pq_result=True if pq_members is not None else None,
                pq_members_used=" ".join(map(str, pq_members)) if pq_members else "",
            )
        if rejected:
            return ReadResult(
                data=None,
                cols_needed=per_dva[0]["cols_needed"] if per_dva else None,
                checksum_ok=False,
                reason="every readable ditto copy failed verification: " + "; ".join(rejected),
                per_dva=per_dva,
                pq_attempted=pq_attempted_any,
                pq_result=False if pq_attempted_any else None,
            )
        need = per_dva[0]["cols_needed"] if per_dva else 0
        detail = "; ".join(
            f"dva{d['dva_index']} needs data columns on devs {d['data_devs']}, parity on "
            f"{d['parity_devs']} (member holds {d['cols_on_this_member']} of {d['cols_needed']} "
            f"data, plus {d['parity_cols_on_this_member']} parity)"
            for d in per_dva
        )
        touches_member = any(
            d["cols_on_this_member"] or d["parity_cols_on_this_member"] for d in per_dva
        )
        # Name the actual obstacle. These are three genuinely different findings and collapsing
        # them into one message hides which of the two independent redundancies -- the parity
        # columns or the ditto copies -- ran out first.
        held = f"member {self.survivor}" if len(self.allowed) == 1 else f"members {sorted(self.allowed)}"
        if not touches_member:
            why = (
                f"{held} holds no column at all of any of the {len(bp.dvas)} ditto copies: every "
                "copy's row lands on the other members"
            )
        elif need == 1:
            why = (
                f"{held} holds no column of any ditto copy of this single-data-column block "
                "(where a parity column would have served as a mirror)"
            )
        else:
            why = (
                f"this block needs {need} data columns and {held} holds "
                f"{max(d['cols_on_this_member'] for d in per_dva)} of them; with more than one "
                "data column P and Q are no longer copies of the data, so the held column(s) "
                "cannot reconstruct the missing one(s) from this member alone"
            )
        return ReadResult(
            data=None,
            cols_needed=need,
            cols_on_member=max((d["cols_on_this_member"] for d in per_dva), default=0),
            reason=f"{why}. {detail}",
            per_dva=per_dva,
            pq_attempted=pq_attempted_any,
            pq_result=False if pq_attempted_any else None,
        )


# ------------------------------------------------------------------ the DMU layer (local)

@dataclass
class Dnode:
    type: int
    indblkshift: int
    nlevels: int
    nblkptr: int
    bonustype: int
    datablksz: int
    bonuslen: int
    maxblkid: int
    used: int
    bps: list
    bonus: bytes


def parse_dnode(buf: bytes, off: int = 0) -> Dnode:
    dtype, indblkshift, nlevels, nblkptr, bonustype, _cksum, _comp, _flags = struct.unpack_from(
        "<8B", buf, off
    )
    datablkszsec, bonuslen, _extra = struct.unpack_from("<HHB", buf, off + 8)
    maxblkid, used = struct.unpack_from("<QQ", buf, off + 16)
    bps = [
        BlockPointer.parse(buf[off + DNODE_BLKPTR_OFFSET + BLKPTR_SIZE * i :][:BLKPTR_SIZE])
        for i in range(nblkptr)
    ]
    bonus_at = off + DNODE_BLKPTR_OFFSET + BLKPTR_SIZE * nblkptr
    return Dnode(
        type=dtype,
        indblkshift=indblkshift,
        nlevels=nlevels,
        nblkptr=nblkptr,
        bonustype=bonustype,
        datablksz=datablkszsec * SECTOR_SIZE,
        bonuslen=bonuslen,
        maxblkid=maxblkid,
        used=used,
        bps=bps,
        bonus=buf[bonus_at : bonus_at + bonuslen],
    )


def resolve_blkptr(dn: Dnode, blkid: int, reader: SurvivorReader, pq_log: list | None = None):
    """Descend `dn`'s indirect tree to the blkptr for L0 block `blkid`.

    Returns (blkptr, reason). Each level is an ordinary block read, so a level whose own block is
    not on the survivor stops the descent -- and that is the measurement: the hop at which an
    address map becomes unavailable is a property of the indirect block's psize, not of the file.

    `pq_log`, if given, gets every level's `ReadResult` appended to it -- the PQ
    row-reconstruction provenance (see `SurvivorReader.read()`) that this function itself
    discards (it only ever returns the resolved blkptr or a reason string), so a caller that
    wants to know WHETHER the generalized reconstruction path fired anywhere in a whole file's
    L0 sweep (which calls this once per blkid, re-descending the same indirect block each time)
    can aggregate it instead of losing it here.
    """
    per_level = dn.indblkshift - 7  # blkptrs per indirect block, as a shift
    top = blkid >> ((dn.nlevels - 1) * per_level)
    if top >= dn.nblkptr:
        return None, f"blkid {blkid} is beyond this dnode's {dn.nblkptr} top-level blkptrs"
    bp = dn.bps[top]
    for level in range(dn.nlevels - 1, 0, -1):
        if bp.is_hole and not bp.embedded:
            return None, f"hole at L{level}"
        res = reader.read(bp)
        if pq_log is not None:
            pq_log.append(res)
        if res.data is None:
            return None, f"L{level} indirect block: {res.reason}"
        idx = (blkid >> ((level - 1) * per_level)) & ((1 << per_level) - 1)
        bp = BlockPointer.parse(res.data[idx * BLKPTR_SIZE :][:BLKPTR_SIZE])
    return bp, ""


def read_dnode_block(dn: Dnode, blkid: int, reader: SurvivorReader):
    bp, reason = resolve_blkptr(dn, blkid, reader)
    if bp is None:
        return None, reason
    if bp.is_hole and not bp.embedded:
        return None, "hole at L0"
    res = reader.read(bp)
    return res.data, (res.reason if res.data is None else res.read_via)


def get_object(meta: Dnode, objnum: int, reader: SurvivorReader):
    """Object `objnum` out of an objset's meta-dnode: a 512-byte slot in the dnode array."""
    per_block = meta.datablksz // DNODE_SIZE
    blk, detail = read_dnode_block(meta, objnum // per_block, reader)
    if blk is None:
        return None, detail
    return parse_dnode(blk, (objnum % per_block) * DNODE_SIZE), detail


def _micro_zap(blk: bytes):
    if len(blk) < MZAP_HEADER_LEN or struct.unpack_from("<Q", blk, 0)[0] != ZBT_MICRO:
        return None
    out = {}
    for off in range(MZAP_HEADER_LEN, len(blk) - MZAP_ENT_LEN + 1, MZAP_ENT_LEN):
        (value,) = struct.unpack_from("<Q", blk, off)
        name = blk[off + MZAP_NAME_OFFSET : off + MZAP_ENT_LEN].split(b"\x00")[0]
        if name:
            out[name.decode("utf-8", "replace")] = value
    return out


def _fat_zap_leaf(leaf: bytes, bs: int) -> dict:
    """Every live ENTRY chunk of one fat-ZAP leaf block.

    Layout (zap_leaf.h, for a block of 1<<bs bytes): a 48-byte header, then a hash table of
    2 * (1 << (bs - 5)) bytes, then the chunk array. Entries are enumerated directly rather than
    looked up by hash -- there is nothing to look up here, the caller wants all of them, and
    skipping the hash function removes a whole class of salt/normalisation mistakes.
    """
    n_hash = 1 << (bs - 5)
    chunk_base = 48 + 2 * n_hash
    n_chunks = ((1 << bs) - 2 * n_hash) // 24 - 2

    def chunk(i: int) -> bytes:
        return leaf[chunk_base + i * 24 : chunk_base + (i + 1) * 24]

    def array(first: int, nbytes: int) -> bytes:
        out = b""
        c = first
        while c != ZAP_LEAF_CHAIN_END and len(out) < nbytes:
            k = chunk(c)
            if not k or k[0] != ZAP_CHUNK_ARRAY:
                break
            out += k[1:22]
            (c,) = struct.unpack_from("<H", k, 22)
        return out[:nbytes]

    out = {}
    for i in range(n_chunks):
        k = chunk(i)
        if not k or k[0] != ZAP_CHUNK_ENTRY:
            continue
        value_intlen = k[1]
        name_chunk, name_numints, value_chunk, value_numints = struct.unpack_from("<HHHH", k, 4)
        name = array(name_chunk, name_numints).split(b"\x00")[0].decode("utf-8", "replace")
        raw = array(value_chunk, value_numints * value_intlen)
        # zap_leaf_array_read stores integer values BIG-endian, unlike a micro-ZAP's mze_value.
        out[name] = (
            int.from_bytes(raw[:8], "big") if value_intlen == 8 and value_numints >= 1 else raw
        )
    return out


def read_zap(dn: Dnode, reader: SurvivorReader):
    """Every (name -> value) pair of a ZAP object, micro or fat."""
    blk, detail = read_dnode_block(dn, 0, reader)
    if blk is None:
        return None, f"ZAP block 0 unreadable: {detail}"
    micro = _micro_zap(blk)
    if micro is not None:
        return micro, f"micro-ZAP via {detail} ({len(micro)} entries)"
    block_type, magic = struct.unpack_from("<QQ", blk, 0)
    if block_type != ZBT_HEADER or magic != ZAP_MAGIC:
        return None, f"not a ZAP: block_type=0x{block_type:x}"
    bs = dn.datablksz.bit_length() - 1
    zt_blk, zt_numblks, zt_shift = struct.unpack_from("<QQQ", blk, 16)
    (n_entries,) = struct.unpack_from("<Q", blk, 72)
    if zt_blk == 0:
        # Embedded pointer table: the second half of the header block, indexed as uint64s
        # starting at ZAP_EMBEDDED_PTRTBL_SHIFT = bs - 4.
        base = (1 << (bs - 4)) * 8
        table = [struct.unpack_from("<Q", blk, base + i * 8)[0] for i in range(1 << zt_shift)]
    else:
        table = []
        for i in range(zt_numblks):
            pb, d = read_dnode_block(dn, zt_blk + i, reader)
            if pb is None:
                return None, f"ZAP pointer-table block {zt_blk + i} unreadable: {d}"
            table += [struct.unpack_from("<Q", pb, j * 8)[0] for j in range(len(pb) // 8)]
    leaves = sorted({b for b in table if b})
    entries = {}
    for lb in leaves:
        leaf, d = read_dnode_block(dn, lb, reader)
        if leaf is None:
            return None, f"ZAP leaf block {lb} unreadable: {d}"
        if struct.unpack_from("<Q", leaf, 0)[0] != ZBT_LEAF:
            continue
        entries.update(_fat_zap_leaf(leaf, bs))
    return entries, f"fat-ZAP ({len(entries)} of {n_entries} entries over {len(leaves)} leaves)"


# ------------------------------------------------------------------ geometry from the labels

def _first_member_geometry(vdev_tree: dict) -> dict:
    """The geometry dict of one label's vdev_tree (raises KeyError on a non-raidz tree, as before MIX)."""
    return {
        "ashift": vdev_tree["ashift"],
        "nparity": vdev_tree["nparity"],
        "dcols": len(vdev_tree["children"]),
        "type": vdev_tree["type"],
    }


def _member_roles(disk_paths: list[Path], configuration: str | None = None,
                  mix_out: dict | None = None) -> tuple[dict, dict]:
    """(devidx -> path, geometry) from each member's own vdev label.

    A member's position comes from matching the config's TOP-LEVEL `guid` -- which is this leaf
    vdev's own guid -- against the `children[]` list every member carries in full. Neither of the
    two nearby `id` fields works: `vdev_tree["id"]` is the top-level raidz vdev's id and reads 0
    on every member, and `vdev_tree["guid"]` is that same raidz vdev's guid (equal to `top_guid`),
    not the leaf's. Recorded because reading either as the role index silently assigns every
    member index 0, which is the trap boundary_direct_readability_cow.py documents for the zdb
    text form of the same nvlist.

    V7-MIX: the members are grouped by `zfs:<pool_guid>/<top_guid>` and checked against the
    newest-txg anchor's children[] (see _shim_zfs_identity.py). More than one configuration without
    `configuration`, or a slot claimed twice, raises ZfsMemberSetError; `mix_out` receives the
    §Meta keys. The geometry is the anchor's.
    """
    configs = []
    for path in disk_paths:
        entry = find_zfs_partition(path)
        with path.open("rb") as fh:
            stream = RelativeStream(fh, entry.offset, entry.size)
            configs.append(zfs_label.read_label_config(stream, 0))
        if len(configs) == 1:
            _first_member_geometry(configs[0]["vdev_tree"])  # pre-MIX evaluation order (fails the same way)
    sel = select_members(configs, configuration)
    if mix_out is not None:
        mix_out.update(sel["meta"])
    roles: dict[int, Path] = {slot: disk_paths[i] for slot, i in sel["roles"].items()}
    vdev_tree = configs[sel["anchor"]]["vdev_tree"]
    geo = {
        "ashift": vdev_tree["ashift"],
        "nparity": vdev_tree["nparity"],
        "dcols": len(vdev_tree["children"]),
        "type": vdev_tree["type"],
    }
    return roles, geo


# ------------------------------------------------------------------ the walk

def _held_data_columns(bp: BlockPointer, reader: "SurvivorReader") -> dict:
    """{data-column index -> (bytes, ditto copy it came from)} for the columns the member holds.

    Collected ACROSS ditto copies, which is the point. The copies are byte-identical content but
    independent allocations, so their column-to-device assignments can differ -- and when they do,
    one member can hold column 0 of copy A and column 1 of copy B and splice the two into the
    whole block. Whether that happens is a property of one allocation, not of the format, so it is
    measured per block rather than assumed either way.
    """
    held: dict[int, tuple[bytes, int]] = {}
    for dva in bp.dvas:
        rmap = bp.columns(dva, reader.ashift, reader.dcols, reader.nparity)
        for col in rmap.data_columns:
            if col.devidx in reader.allowed:
                held.setdefault(col.map_index - reader.nparity, (reader._read_column(col), dva.index))
    return held


def partial_l1_recovery(bp: BlockPointer, reader: "SurvivorReader") -> dict:
    """How much of a multi-data-column indirect block can this member reconstruct?

    Three outcomes, and they are genuinely different claims:

    `splice`   -- the member holds every data column, gathered across ditto copies. The block is
                  whole, so its own fletcher4 can be checked, and a passing checksum makes the
                  recovered map self-verifying.
    `prefix`   -- the member holds data column 0 but not all of them. The compressed stream is
                  truncated, which for LZ4 still determines an exact prefix of the block, hence a
                  prefix of the blkptr array. NOT checksum-verifiable: the stored fletcher4 covers
                  the whole psize, so a prefix can never be validated against it.
    `suffix_only` / `none` -- the member holds no column 0. LZ4 has no restart points, so a
                  suffix determines nothing and the recovery is empty. The asymmetry is total.
    """
    ndata = len(bp.columns(bp.dvas[0], reader.ashift, reader.dcols, reader.nparity).data_columns)
    held = _held_data_columns(bp, reader)
    have = sorted(held)
    out = {
        "route": "none",
        "n_data_columns": ndata,
        "data_columns_held": " ".join(str(x) for x in have),
        "ditto_copies_used": " ".join(str(held[k][1]) for k in have),
        "blob": b"",
        "checksum_verified": "",
        "stop": "",
    }
    if not have:
        out["stop"] = "member holds no data column of any ditto copy"
        return out
    if have != list(range(len(have))):
        out["route"] = "suffix_only"
        out["stop"] = (
            f"member holds data columns {have}, not a prefix of the stream; LZ4 has no restart "
            "points so a non-leading fragment determines no output at all"
        )
        return out
    raw = b"".join(held[k][0] for k in have)[: bp.psize]
    if len(have) == ndata:
        ok = fletcher4(raw) == bp.cksum if bp.checksum == ZIO_CHECKSUM_FLETCHER_4 else ""
        out.update(route="splice", blob=decompress(bp, raw), checksum_verified=ok)
        if len(have) > 1:
            out["stop"] = ""
        return out
    if bp.compress != ZIO_COMPRESS_LZ4:
        out["route"] = "prefix_unsupported"
        out["stop"] = f"partial decode of {bp.compress_name} is not implemented"
        return out
    blob, why = lz4_decompress_truncated(raw, bp.lsize)
    out.update(route="prefix", blob=blob, stop=why, checksum_verified=False)
    return out


def walk_to_file(ub, roles: dict, geo: dict, path_parts: list, reader: "SurvivorReader"):
    """The whole chain, uberblock -> target file's dnode, with no row emission.

    A quiet second copy of what `walk` does step by step, used where the chain is a means rather
    than the measurement: obtaining the CURRENT pool state's address map so an older state's
    recovery can be scored against the file as it actually stands. Returns None at the first hop
    that does not resolve, since a caller in that position has nothing to score against.
    """
    root = BlockPointer.parse(ub.raw[UB_ROOTBP_OFFSET : UB_ROOTBP_OFFSET + BLKPTR_SIZE])
    res = reader.read(root)
    if res.data is None:
        return None
    mos = parse_dnode(res.data, 0)
    obj_dir, _d = get_object(mos, MOS_OBJECT_DIRECTORY, reader)
    if obj_dir is None or obj_dir.nblkptr == 0:
        return None
    ents, _z = read_zap(obj_dir, reader)
    if not ents or "root_dataset" not in ents:
        return None
    dsl_dir, _d = get_object(mos, ents["root_dataset"], reader)
    if dsl_dir is None or len(dsl_dir.bonus) < DSL_DIR_HEAD_DATASET_OBJ + 8:
        return None
    head = struct.unpack_from("<Q", dsl_dir.bonus, DSL_DIR_HEAD_DATASET_OBJ)[0]
    ds, _d = get_object(mos, head, reader)
    if ds is None or len(ds.bonus) < DSL_DATASET_BP + BLKPTR_SIZE:
        return None
    fs = reader.read(BlockPointer.parse(ds.bonus[DSL_DATASET_BP : DSL_DATASET_BP + BLKPTR_SIZE]))
    if fs.data is None:
        return None
    fs_meta = parse_dnode(fs.data, 0)
    master, _d = get_object(fs_meta, ZPL_MASTER_NODE, reader)
    if master is None or master.nblkptr == 0:
        return None
    ment, _z = read_zap(master, reader)
    if not ment or "ROOT" not in ment:
        return None
    obj = ment["ROOT"]
    for part in path_parts:
        dn, _d = get_object(fs_meta, obj, reader)
        if dn is None or dn.nblkptr == 0:
            return None
        entries, _z = read_zap(dn, reader)
        if not entries or part not in entries:
            return None
        obj = entries[part] & ZFS_DIRENT_OBJ_MASK
    dn, _d = get_object(fs_meta, obj, reader)
    return dn


def splice_audit(bp: BlockPointer, handles: dict, geo: dict, n_expected: int, true_offsets: list,
                 current_offsets: list | None = None, all_reader: "SurvivorReader | None" = None,
                 comparable: bool = True):
    """For each member in turn: given this indirect blkptr, what could that member alone do?

    THE ORACLE IS EXPLICIT AND IT MATTERS. This audit is handed the blkptr by the all-members
    control. A member that cannot reach the blkptr from its own bytes therefore appears here with
    a recovery figure it could not actually obtain in the field, and every row carries
    `chain_single_member` saying so. Reading a row with `chain_single_member=False` as a
    single-member result would be exactly the error this whole module exists to correct -- the
    figure is the arithmetic ceiling, not an achieved recovery.

    Why the audit is worth running at all: it separates two independent reasons a member gets
    nothing. One is that the block's columns are not on it. The other is that they are, but the
    path to the blkptr is not -- and those are different findings about the format, with different
    consequences for a differently-shaped pool.

    TWO SCORES, BECAUSE THEY ANSWER DIFFERENT QUESTIONS. `true_offsets` is the control's L0 DVA
    list for the pool state being walked, so `n_matching_this_txg` says whether the decode was
    correct. `current_offsets` is the list for the pool's CURRENT state, so `n_matching_current`
    says whether the recovered map still points at the file's live content -- which is the only
    thing a forensic caller cares about, and which an older uberblock can silently get wrong for
    any block rewritten since.

    THE HAZARD THIS FUNCTION EXISTS TO EXPOSE. Where those two disagree, the recovered blkptr and
    the bytes it addresses are BOTH from the old state, so they are mutually consistent: the stale
    block passes its own stale checksum. Checksum verification, the one defence that normally makes
    a recovered address map trustworthy, does not catch this. `stale_verifies` measures it directly
    by reading the block at the stale address (via `all_reader`, i.e. with every member, so the
    read itself cannot be the thing that fails) and checking it against the stale blkptr's own
    checksum. A True there means the method returns wrong bytes with a passing verification.
    """
    out = []
    ndata = len(bp.columns(bp.dvas[0], geo["ashift"], geo["dcols"], geo["nparity"]).data_columns)
    for devidx in sorted(handles):
        reader = SurvivorReader(devidx, {devidx: handles[devidx]}, geo["ashift"], geo["dcols"],
                               geo["nparity"])
        pr = partial_l1_recovery(bp, reader)
        slots = len(pr["blob"]) // BLKPTR_SIZE
        current = current_offsets if current_offsets is not None else true_offsets
        matching = matching_current = stale = 0
        first_stale = ""
        stale_verifies = ""
        # `comparable` is False when `bp` is not the immediate parent of the L0 blocks -- a file with
        # nlevels > 2 has an indirect block ABOVE the L1s, and its entries are indirect blkptrs, not
        # L0 addresses. Scoring them against the L0 DVA list would compare two different things and
        # report 0 matches for a recovery that was in fact complete, so the comparison columns are
        # left EMPTY and the reason is stated, rather than emitting a zero that reads as a failure.
        for i in range(slots if comparable else 0):
            cand = BlockPointer.parse(pr["blob"][i * BLKPTR_SIZE :][:BLKPTR_SIZE])
            if not cand.dvas:
                break
            if i < len(true_offsets) and cand.dvas[0].offset == true_offsets[i]:
                matching += 1
            if i < len(current) and cand.dvas[0].offset == current[i]:
                matching_current += 1
            else:
                stale += 1
                if not first_stale:
                    first_stale = (
                        f"blkid {i}: recovered DVA 0x{cand.dvas[0].offset:x}, the current file's "
                        f"is 0x{current[i]:x}"
                        if i < len(current)
                        else f"blkid {i}: beyond the current file's {len(current)} blocks"
                    )
                    # Does the stale block pass its own checksum? If it does, verification is no
                    # defence against this and the recovery returns wrong bytes with a clean bill.
                    if all_reader is not None and i < len(current):
                        res = all_reader.read(cand)
                        stale_verifies = res.checksum_ok if res.checksum_ok is not None else ""
        out.append(
            {
                "devidx": devidx,
                "route": pr["route"],
                "n_data_columns": ndata,
                "data_columns_held": pr["data_columns_held"],
                "ditto_copies_used": pr["ditto_copies_used"],
                "l1_bytes_determined": len(pr["blob"]),
                "self_verifying": pr["checksum_verified"],
                "n_recovered": slots if pr["blob"] else 0,
                "n_matching_this_txg": matching if comparable else "",
                "n_matching_current": matching_current if comparable else "",
                "n_stale": stale if comparable else "",
                "first_stale": first_stale,
                "stale_verifies": stale_verifies,
                "comparable": comparable,
                "level": bp.level,
                "stop": pr["stop"],
            }
        )
    return out


def _close(handles: dict) -> None:
    for _base, fh in handles.values():
        fh.close()


def _ditto_congruent(bp: BlockPointer, reader: "SurvivorReader"):
    """Do all of this blkptr's ditto copies land their data columns on the SAME devices?

    A ditto copy only widens single-member coverage if it lands somewhere else. Whether it does is
    decided by ``f = (offset >> ashift) % dcols``: two copies whose DVA offsets are congruent
    modulo ``dcols << ashift`` get an identical column-to-device assignment and the second copy is
    worth nothing to a lone member. That is not hypothetical in this pool -- it is what happens to
    the ZPL master node (offsets 0x0 and 0x20000000) and to bigfile.bin's L1 indirect (0x3000 and
    0x20003000), while the MOS root block's three copies do land on three different device sets.
    Reported per block rather than assumed either way.
    """
    if bp.embedded or len(bp.dvas) < 2:
        return ""
    sets = {tuple(sorted(d["data_devs"])) for d in reader.describe(bp)}
    return len(sets) == 1


def walk(survivor: int, roles: dict, geo: dict, path_parts: list[str], rows: list,
         allowed: set | None = None, txg: int | None = None,
         chain_single_member: set | None = None) -> None:
    allowed = {survivor} if allowed is None else set(allowed)
    handles = {}
    for devidx in sorted(allowed):
        path = roles[devidx]
        handles[devidx] = (find_zfs_partition(path).offset, path.open("rb"))
    base, fh = handles[survivor]
    reader = SurvivorReader(survivor, handles, geo["ashift"], geo["dcols"], geo["nparity"])

    def emit(hop, hop_name, target="", bp=None, res=None, reachable=None, stop="", detail="",
             dva=None, extra=None):
        row = {
            "survivor_disk_index": survivor,
            "hop": hop,
            "hop_name": hop_name,
            "target": target,
            "dva_index": "" if dva is None else dva.get("dva_index", ""),
            "dva_vdev": "" if dva is None else dva.get("dva_vdev", ""),
            "dva_offset": "" if dva is None else dva.get("dva_offset", ""),
            "dva_asize": "" if dva is None else dva.get("dva_asize", ""),
            "psize": "" if bp is None else bp.psize,
            "lsize": "" if bp is None else bp.lsize,
            "compression": "" if bp is None else bp.compress_name,
            "ditto_copies": "" if bp is None else (0 if bp.embedded else len(bp.dvas)),
            "data_sectors": "" if dva is None else dva.get("data_sectors", ""),
            "cols_needed": "" if dva is None else dva.get("cols_needed", ""),
            "cols_on_this_member": "" if dva is None else dva.get("cols_on_this_member", ""),
            "parity_cols_on_this_member": ""
            if dva is None
            else dva.get("parity_cols_on_this_member", ""),
            "block_fully_on_survivor": "" if dva is None else dva.get("block_fully_on_survivor", ""),
            "parity_mirrors_data": ""
            if bp is None or bp.embedded
            else bp.parity_mirrors_data(geo["ashift"], geo["dcols"], geo["nparity"]),
            "ditto_copies_congruent": "" if bp is None else _ditto_congruent(bp, reader),
            "checksum_verified": "" if res is None or res.checksum_ok is None else res.checksum_ok,
            "read_via": "" if res is None else res.read_via,
            "hop_reachable": reachable,
            "stop_reason": stop,
            "detail": detail,
            # PQ ROW-RECONSTRUCTION PROVENANCE (see SurvivorReader.read()). `pq_reconstruction_attempted`
            # is empty (never measured) unless this hop's read actually needed the generalized
            # raidz.compute_row_map/read_row path; `pq_reconstruction_result` is empty unless it was
            # attempted, True only for a checksum-verified reconstruction, False for a mathematically
            # impossible or checksum-rejected one; `pq_members_used` names the oracle input (which
            # devidx's bytes fed a successful reconstruction), empty otherwise.
            "pq_reconstruction_attempted": "" if res is None else res.pq_attempted,
            "pq_reconstruction_result": ""
            if res is None or res.pq_result is None
            else res.pq_result,
            "pq_members_used": "" if res is None else res.pq_members_used,
        }
        row.update(extra or {})
        rows.append(row)

    # ---- hop 0: the vdev label and its uberblock ring
    entry = find_zfs_partition(roles[survivor])
    stream = RelativeStream(fh, base, entry.size)
    # All four labels, not just L0: the ring is per-label and the older slots are exactly what a
    # sweep over past pool states needs. Deduplicated by txg, since the four labels of one member
    # carry the same history.
    by_txg = {}
    for label_offset in zfs_label.label_offsets(entry.size).values():
        for u in iter_uberblocks(read_uberblock_ring(stream, label_offset), geo["ashift"]):
            by_txg.setdefault(u.txg, u)
    all_ubs = list(by_txg.values())
    ub = by_txg.get(txg) if txg is not None else (max(all_ubs, key=lambda u: u.txg) if all_ubs else None)
    emit(
        0,
        "vdev_label_uberblock",
        reachable=ub is not None,
        stop="" if ub else "no valid uberblock in this member's L0 ring",
        detail=(
            f"ashift={geo['ashift']} nparity={geo['nparity']} dcols={geo['dcols']} "
            f"type={geo['type']} role-from-guid-match; {len(all_ubs)} distinct valid txgs across "
            f"all 4 labels ({sorted(by_txg)}), walking txg={ub.txg if ub else '-'}"
        ),
        extra={"n_valid_uberblocks": len(all_ubs), "active_txg": ub.txg if ub else "",
               "all_txgs": " ".join(str(t) for t in sorted(by_txg))},
    )
    if ub is None:
        _close(handles)
        return

    rootbp = BlockPointer.parse(ub.raw[UB_ROOTBP_OFFSET : UB_ROOTBP_OFFSET + BLKPTR_SIZE])

    # ---- hop 1: is any ditto copy of the MOS root block wholly on this member?
    per_dva = reader.describe(rootbp)
    for d in per_dva:
        emit(
            1,
            "mos_rootbp_dva",
            target="MOS objset (ub_rootbp)",
            bp=rootbp,
            dva=d,
            reachable=d["block_fully_on_survivor"],
            stop=""
            if d["block_fully_on_survivor"]
            else f"data columns are on devs {d['data_devs']}, not {survivor}",
            detail=(
                f"data columns on devs {d['data_devs']}, parity on {d['parity_devs']}; "
                f"psize {rootbp.psize} = {d['data_sectors']} sector(s) -> {d['cols_needed']} data "
                f"column(s)"
            ),
        )

    # ---- hop 2: decode that block
    res = reader.read(rootbp)
    emit(
        2,
        "mos_objset_decode",
        target="MOS objset",
        bp=rootbp,
        res=res,
        reachable=res.data is not None,
        stop=res.reason,
        detail=(
            f"read_via={res.read_via} checksum={'fletcher4 OK' if res.checksum_ok else res.checksum_ok}; "
            f"compression={rootbp.compress_name}"
        )
        if res.data is not None
        else res.reason,
    )
    if res.data is None:
        _close(handles)
        return
    mos_meta = parse_dnode(res.data, 0)

    # ---- hop 3: the MOS dnode array, the object directory, the DSL, the filesystem objset
    obj_dir, detail = get_object(mos_meta, MOS_OBJECT_DIRECTORY, reader)
    ents = None
    if obj_dir is not None:
        ents, zdetail = read_zap(obj_dir, reader)
    else:
        zdetail = detail
    emit(
        3,
        "mos_object_directory",
        target="MOS object 1",
        reachable=bool(ents),
        stop="" if ents else zdetail,
        detail=f"{zdetail}; keys={sorted(ents)}" if ents else zdetail,
    )
    if not ents:
        _close(handles)
        return

    dsl_dir, d1 = get_object(mos_meta, ents["root_dataset"], reader)
    head = (
        struct.unpack_from("<Q", dsl_dir.bonus, DSL_DIR_HEAD_DATASET_OBJ)[0]
        if dsl_dir is not None
        else None
    )
    ds, d2 = get_object(mos_meta, head, reader) if head else (None, d1)
    emit(
        3,
        "dsl_root_dataset",
        target=f"MOS object {ents['root_dataset']} -> {head}",
        reachable=ds is not None,
        stop="" if ds is not None else f"{d1} / {d2}",
        detail=f"root_dataset={ents['root_dataset']} dd_head_dataset_obj={head} (via {d2})",
    )
    if ds is None:
        _close(handles)
        return

    ds_bp = BlockPointer.parse(ds.bonus[DSL_DATASET_BP : DSL_DATASET_BP + BLKPTR_SIZE])
    fs_res = reader.read(ds_bp)
    fs_dvas = reader.describe(ds_bp)
    emit(
        3,
        "fs_objset",
        target="filesystem objset (ds_bp)",
        bp=ds_bp,
        res=fs_res,
        dva=fs_dvas[0] if fs_dvas else None,
        reachable=fs_res.data is not None,
        stop=fs_res.reason,
        detail=f"read_via={fs_res.read_via}" if fs_res.data is not None else fs_res.reason,
    )
    if fs_res.data is None:
        _close(handles)
        return
    fs_meta = parse_dnode(fs_res.data, 0)

    master, dm = get_object(fs_meta, ZPL_MASTER_NODE, reader)
    ment = None
    if master is not None:
        ment, dmz = read_zap(master, reader)
    else:
        dmz = dm
    emit(
        3,
        "zpl_master_node",
        target="filesystem object 1",
        reachable=bool(ment),
        stop="" if ment else dmz,
        detail=f"{dmz}; keys={sorted(ment)}" if ment else dmz,
    )
    if not ment:
        _close(handles)
        return

    # ---- hop 3 (cont.): resolve the path by name, directory by directory
    obj = ment["ROOT"]
    walked = ["/"]
    for part in path_parts:
        dn, dd = get_object(fs_meta, obj, reader)
        if dn is None:
            emit(3, "zpl_path_resolve", target="/".join(walked), reachable=False, stop=dd,
                 detail=f"dnode for object {obj} unreadable: {dd}")
            _close(handles)
            return
        entries, dz = read_zap(dn, reader)
        if not entries:
            emit(3, "zpl_path_resolve", target="/".join(walked), reachable=False, stop=dz,
                 detail=dz)
            _close(handles)
            return
        if part not in entries:
            emit(3, "zpl_path_resolve", target="/".join(walked), reachable=False,
                 stop=f"{part!r} not present", detail=f"{dz}; entries={sorted(entries)}")
            _close(handles)
            return
        obj = entries[part] & ZFS_DIRENT_OBJ_MASK
        walked.append(part)
        emit(3, "zpl_path_resolve", target="/".join(walked[1:]), reachable=True,
             detail=f"{part} -> object {obj} ({dz})")

    # ---- hop 4: the file's own address map, for every sibling in the containing directory.
    # Sweeping the siblings is not padding: it is what turns "this file's map is unavailable" into
    # the measured claim that availability tracks the indirect block's psize, since these files
    # share a directory, a pool and a member set and differ only in size.
    def resolve_dir(parts):
        """Object number of the directory named by `parts`, walking from ROOT."""
        cur = ment["ROOT"]
        for part in parts:
            dn_, _d = get_object(fs_meta, cur, reader)
            if dn_ is None:
                return None
            ents_, _z = read_zap(dn_, reader)
            if not ents_ or part not in ents_:
                return None
            cur = ents_[part] & ZFS_DIRENT_OBJ_MASK
        return cur

    parent = resolve_dir(path_parts[:-1])
    siblings = {}
    if parent is not None:
        pdn, _ = get_object(fs_meta, parent, reader)
        if pdn is not None:
            pents, _z = read_zap(pdn, reader)
            siblings = {k: v & ZFS_DIRENT_OBJ_MASK for k, v in (pents or {}).items()}
    if not siblings:
        siblings = {path_parts[-1]: obj}

    audit_target = None
    chain_reached: set = set()
    for name, objnum in sorted(siblings.items()):
        fdn, fd = get_object(fs_meta, objnum, reader)
        target = f"{'/'.join(path_parts[:-1])}/{name}".lstrip("/")
        if fdn is None:
            emit(4, "file_dnode", target=target, reachable=False, stop=fd, detail=fd)
            continue
        if name == path_parts[-1]:
            audit_target = (fdn, objnum, target)
            chain_reached = set(chain_single_member or ())
        emit(
            3,
            "file_dnode",
            target=target,
            reachable=True,
            detail=(
                f"object {objnum} type={fdn.type} nlevels={fdn.nlevels} "
                f"datablksz={fdn.datablksz} maxblkid={fdn.maxblkid} used={fdn.used} (via {fd})"
            ),
            extra={"file_object": objnum, "file_nlevels": fdn.nlevels,
                   "file_datablksz": fdn.datablksz, "file_maxblkid": fdn.maxblkid},
        )
        # The indirect blkptr, if any -- this is the block that decides the whole question.
        if fdn.nlevels > 1:
            for d in reader.describe(fdn.bps[0]):
                emit(
                    4,
                    "file_indirect_dva",
                    target=target,
                    bp=fdn.bps[0],
                    dva=d,
                    reachable=d["block_fully_on_survivor"],
                    stop=""
                    if d["block_fully_on_survivor"]
                    else f"data columns on devs {d['data_devs']}, member is {survivor}",
                    detail=(
                        f"L{fdn.bps[0].level} indirect, psize {fdn.bps[0].psize} = "
                        f"{d['data_sectors']} sectors -> {d['cols_needed']} data columns on devs "
                        f"{d['data_devs']}, parity on {d['parity_devs']}"
                    ),
                )
        n_expected = fdn.maxblkid + 1
        recovered = 0
        first_reason = ""
        offsets = []
        #: Every level-read `ReadResult` from every blkid's descent, so the PQ row-reconstruction
        #: provenance (see `SurvivorReader.read()`) that `resolve_blkptr` itself discards (it only
        #: returns a blkptr or a reason string) survives long enough to reach this hop's own row --
        #: `nlevels == 2` files share ONE indirect block across all 512 blkids, so this aggregates
        #: up to `n_expected` redundant reads of that same block into a single per-file verdict.
        pq_log: list = []
        for blkid in range(n_expected):
            bp, reason = resolve_blkptr(fdn, blkid, reader, pq_log)
            if bp is None:
                if not first_reason:
                    first_reason = reason
                continue
            recovered += 1
            if bp.dvas:
                offsets.append((blkid, bp.dvas[0].offset))
        # Empty (not False) when `pq_log` itself is empty -- that happens for an `nlevels == 1`
        # file, which has no indirect tree at all to descend, so there was no leg here to check in
        # the first place (a structural non-applicability, not a checked-and-not-needed False).
        pq_attempted = any(r.pq_attempted for r in pq_log) if pq_log else ""
        pq_result = (any(r.pq_result for r in pq_log) if pq_attempted else "")
        pq_members_used = " | ".join(
            sorted({r.pq_members_used for r in pq_log if r.pq_members_used})
        )
        # The recovered map's own internal structure, so a map that "succeeded" can still be
        # checked. row_asize is the expected step between two back-to-back same-size rows
        # (compute_row_asize); anything else is a real allocation discontinuity, and one of those
        # is exactly what _shim_zfs_read_partial.py has to special-case with a frozen zdb-derived
        # constant. Reporting it here re-derives that constant from raw member bytes instead.
        row_asize = anomalies = ""
        if len(offsets) > 1:
            expect = raidz.compute_row_asize(
                fdn.datablksz, geo["ashift"], geo["dcols"], geo["nparity"]
            )
            steps = [offsets[i][1] - offsets[i - 1][1] for i in range(1, len(offsets))]
            odd = [
                f"after blkid {offsets[i][0]}: 0x{steps[i]:x} (expected 0x{expect:x}, "
                f"excess 0x{steps[i] - expect:x})"
                for i in range(len(steps))
                if steps[i] != expect
            ]
            row_asize = f"0x{expect:x} held for {len(steps) - len(odd)} of {len(steps)} steps"
            anomalies = "; ".join(odd) if odd else "none"
        emit(
            4,
            "file_l0_address_map",
            target=target,
            reachable=recovered == n_expected,
            stop="" if recovered == n_expected else first_reason,
            detail=(
                f"{recovered} of {n_expected} L0 blkptrs recovered from "
                f"{'member ' + str(survivor) if len(allowed) == 1 else 'members ' + str(sorted(allowed))}"
                + (f"; first break: {first_reason}" if first_reason else "")
                + (f"; row_asize {row_asize}; discontinuities: {anomalies}" if row_asize else "")
            ),
            extra={"n_l0_expected": n_expected, "n_l0_recovered": recovered,
                   "file_object": objnum, "file_nlevels": fdn.nlevels,
                   "l0_row_asize_check": row_asize, "l0_discontinuities": anomalies,
                   "pq_reconstruction_attempted": pq_attempted,
                   "pq_reconstruction_result": pq_result,
                   "pq_members_used": pq_members_used},
        )

        # ---- hop 5: if the whole map was out of reach, how much of it is still recoverable?
        # This is the difference between "the precondition fails" and "the precondition fails
        # completely", and only the second of those would justify calling the method inapplicable.
        if fdn.nlevels > 1 and recovered < n_expected:
            pr = partial_l1_recovery(fdn.bps[0], reader)
            slots = len(pr["blob"]) // BLKPTR_SIZE
            live = 0
            for i in range(slots):
                candidate = BlockPointer.parse(pr["blob"][i * BLKPTR_SIZE :][:BLKPTR_SIZE])
                if not candidate.dvas:
                    break
                live += 1
            emit(
                5,
                "file_l1_partial_recovery",
                target=target,
                bp=fdn.bps[0],
                reachable=live > 0,
                stop=pr["stop"],
                detail=(
                    f"route={pr['route']}; member holds data columns [{pr['data_columns_held']}] "
                    f"of {pr['n_data_columns']} (from ditto copies [{pr['ditto_copies_used']}]); "
                    f"{len(pr['blob'])} of {fdn.bps[0].lsize} bytes of the "
                    f"L{fdn.bps[0].level} determined -> {live} consecutive "
                    f"L{fdn.bps[0].level - 1} blkptrs"
                    + (
                        f" of {n_expected}"
                        if fdn.bps[0].level == 1
                        else "; this block is two or more levels above L0, so those entries are "
                        f"indirect blkptrs and not {n_expected} L0 addresses"
                    )
                    + (
                        "; the block is whole so its own fletcher4 applies"
                        if pr["route"] == "splice"
                        else "; a truncated stream cannot be checksum-verified, since the stored "
                        "fletcher4 covers the whole psize"
                        if pr["route"] == "prefix"
                        else ""
                    )
                ),
                extra={
                    "n_l0_expected": n_expected,
                    "n_l0_recovered": live,
                    "file_object": objnum,
                    "file_nlevels": fdn.nlevels,
                    "partial_route": pr["route"],
                    "data_columns_held": pr["data_columns_held"],
                    "ditto_copies_used": pr["ditto_copies_used"],
                    "l1_bytes_determined": len(pr["blob"]),
                    "self_verifying": pr["checksum_verified"],
                    # THE DENOMINATOR, IN THE ROW. This hop scores against THIS pool state's own
                    # L0 count, which is what `n_l0_expected` holds -- so the ratio is
                    # reconstructible from the row by dividing the two columns beside it. Hop 6
                    # uses a DIFFERENT denominator, which is why neither is called
                    # `fraction_of_map_recovered` any more: that one name carried both meanings,
                    # and on two hop-6 rows the printed value matched neither count column next
                    # to it.
                    "n_l0_denominator": n_expected,
                    "l0_denominator_basis": "this_txg",
                    "fraction_of_this_txg_map_recovered": (
                        round(live / n_expected, 6) if n_expected else ""),
                },
            )
    # ---- hop 6, control runs only: the per-member arithmetic ceiling, and the staleness hazard.
    if len(allowed) > 1 and audit_target is not None:
        fdn, objnum, target = audit_target
        if fdn.nlevels > 1:
            truth = []
            for blkid in range(fdn.maxblkid + 1):
                b, _r = resolve_blkptr(fdn, blkid, reader)
                truth.append(b.dvas[0].offset if (b and b.dvas) else None)
            # The CURRENT state's map too, so an older state's recovery can be scored against the
            # file as it actually stands rather than only against its own generation.
            current_truth = truth
            newest = max(by_txg)
            if ub.txg != newest:
                cur = walk_to_file(by_txg[newest], roles, geo, path_parts, reader)
                if cur is not None:
                    current_truth = []
                    for blkid in range(cur.maxblkid + 1):
                        b, _r = resolve_blkptr(cur, blkid, reader)
                        current_truth.append(b.dvas[0].offset if (b and b.dvas) else None)
            # An nlevels == 2 file's top blkptr IS the L1, the immediate parent of its L0s, so its
            # entries are directly comparable to the L0 DVA list. Deeper files' are not.
            comparable = fdn.bps[0].level == 1
            for a in splice_audit(fdn.bps[0], handles, geo, fdn.maxblkid + 1, truth,
                                  current_truth, reader, comparable):
                chain_ok = a["devidx"] in chain_reached
                emit(
                    6,
                    "file_l1_splice_audit",
                    target=target,
                    bp=fdn.bps[0],
                    reachable=a["n_recovered"] > 0,
                    stop=a["stop"],
                    detail=(
                        f"member {a['devidx']} holds data columns [{a['data_columns_held']}] of "
                        f"{a['n_data_columns']} across ditto copies [{a['ditto_copies_used']}] -> "
                        f"route={a['route']}, {a['n_recovered']} L{a['level'] - 1} blkptrs"
                        + (
                            f" ({a['n_matching_this_txg']} correct for this pool state, "
                            f"{a['n_matching_current']} still matching the CURRENT file, "
                            f"{a['n_stale']} stale)"
                            if a["comparable"]
                            else f"; this is an L{a['level']} block, two or more levels above L0, so "
                            "its entries are indirect blkptrs and CANNOT be scored against the "
                            "file's L0 DVA list -- the comparison columns are left empty rather "
                            "than reporting a zero that would read as a failed recovery"
                        )
                        + (
                            f"; first stale entry -- {a['first_stale']}"
                            + (
                                ". That stale block PASSES ITS OWN CHECKSUM, so verification does "
                                "not catch it and the recovery returns wrong bytes with a clean "
                                "bill of health"
                                if a["stale_verifies"] is True
                                else ""
                            )
                            if a["first_stale"]
                            else ""
                        )
                        + (
                            "; the blkptr was supplied by the control, and this member CANNOT "
                            "reach it from its own bytes -- this figure is an arithmetic ceiling, "
                            "not an achieved recovery"
                            if not chain_ok
                            else "; this member reaches the blkptr from its own bytes too"
                        )
                    ),
                    extra={
                        "audit_member": a["devidx"],
                        "partial_route": a["route"],
                        "data_columns_held": a["data_columns_held"],
                        "ditto_copies_used": a["ditto_copies_used"],
                        "l1_bytes_determined": a["l1_bytes_determined"],
                        "self_verifying": a["self_verifying"],
                        "n_l0_expected": fdn.maxblkid + 1,
                        "n_l0_recovered": a["n_matching_this_txg"],
                        "level": a["level"],
                        "n_l0_matching_current": a["n_matching_current"],
                        "n_l0_stale": a["n_stale"],
                        "stale_block_passes_own_checksum": a["stale_verifies"],
                        "chain_single_member": chain_ok,
                        "blkptr_source": "all-members control, NOT this member",
                        # THE DENOMINATOR THAT IS NOT `n_l0_expected`, and the whole reason this
                        # column was renamed. This hop's numerator is `n_l0_matching_current` and
                        # its denominator is the CURRENT pool state's L0 count -- neither of which
                        # is `n_l0_recovered` / `n_l0_expected`, the pair printed beside it. On the
                        # txg=12 rows those are 301 expected and 194 recovered while the fraction
                        # read 0.378906 = 194/512, so a reader doing the obvious division got
                        # 0.644518 instead. Both numbers were right; one name for two ratios was
                        # not. The denominator and its basis are now columns, so the ratio is
                        # reconstructible from the row alone.
                        "n_l0_denominator": (
                            len(current_truth) if (current_truth and a["comparable"]) else ""),
                        "l0_denominator_basis": (
                            "current_txg" if (current_truth and a["comparable"]) else ""),
                        "fraction_of_current_map_still_matching": round(
                            a["n_matching_current"] / len(current_truth), 6
                        )
                        if current_truth and a["comparable"]
                        else "",
                    },
                )
    _close(handles)


# ================================================================ --verify-l0: per-blkptr
# checksum verification, member attribution, and the staleness carry-forward.
#
# WHY THIS MODE EXISTS. `checksum_verification.py` says, verbatim, "EXPLICITLY NOT ATTEMPTED: any
# ZFS file-data / per-blkptr checksum path ... no DMU/objset parser exists in this fork to check it
# with", and its ZFS rows accordingly flag 0 of 16 targets and leave
# `n_targets_wrong_content_silently_unflagged` blank. The DMU walk above IS that parser. This mode
# uses it to reach every file's every L0 blkptr and ask the one question that track could not:
# does the block's own stored fletcher4 match the bytes its own DVA addresses?
#
# THE ORACLE IS INTERNAL, WHICH IS WHY EVERY FAULT TIER IS IN SCOPE. Nothing here needs a
# ground-truth copy of the file: the blkptr carries the checksum of the block it points at, so a
# mismatch is self-evident from the member bytes alone. That is exactly the property the paper
# calls self-verifying, and it is measured here per block rather than asserted.
#
# THREE DISTINCT MEASUREMENTS, KEPT SEPARATE ON PURPOSE:
#
#   1. ATTRIBUTION OF DAMAGE (`block_checksum_fail`). A failing fletcher4 says the row is wrong.
#      It does not say which member wrote the wrong bytes.
#
#   2. ATTRIBUTION TO A MEMBER (`member_attribution`). With nparity=2 a row can be re-read with any
#      ONE column omitted and that column reconstructed from P (or from P and Q for two). Omitting
#      the corrupt column therefore makes the SAME stored checksum pass. So the exclusion sweep --
#      omit each member in turn, reconstruct, recompute fletcher4 -- is a member-attribution test,
#      and it is a direct answer to the parity limitation §6 cites from krioukov2008 ("XOR cannot
#      attribute it to a member"). It is reported per fault INCLUDING the cases where it fails: two
#      corrupt columns in one row, or a corrupt P, leave no single exclusion that passes, and that
#      negative is as much the result as the positive.
#      `attribution_control` is the row class that keeps this honest. On blocks that already PASS,
#      the same sweep is run: every exclusion must still pass, because every column really is
#      reconstructible. A tier where the control fails has a broken reconstruction path, not an
#      unattributable fault, and without the control the two are indistinguishable.
#
#   3. STALENESS (`stale_blkptr`). Z1 measured an L1 blkptr from an older uberblock whose block had
#      since been reallocated, and whose stale bytes still PASSED the stale blkptr's own checksum.
#      That hazard is carried forward here at L0: for every txg the uberblock ring still holds
#      below the active one, the walk resolves the same file's L0 map and, for each blkptr whose
#      DVA differs from the current state's, reads the block and checks it against the STALE
#      blkptr's own stored checksum. A pass means the pair is mutually consistent and verification
#      is no freshness guarantee -- the one defence that normally makes a recovered address map
#      trustworthy does not catch this.
#
# WHAT IS AND IS NOT AN EXTERNAL ORACLE. `content_oracle_*` is separate from all of the above, and
# it is the only leg here that needs anything outside the pool. Its question is the one
# `n_targets_wrong_content_silently_unflagged` asks: are there blocks whose CONTENT is wrong and
# whose checksum nonetheless passes? Answering it requires knowing what the content should be, so
# the driver supplies per-block digests taken from the tier this one was derived from (byte-level
# derivations only -- see the driver's BASELINE_OF), or a known constant fill for a file whose
# derivation script wrote one. Where neither exists the leg is not attempted and its columns stay
# empty; it is never inferred from the checksum result, which would make it circular.

class _VdevFile:
    """seek()/read() in vdev-relative coordinates -- what dissect.zfs.raidz expects of a child.

    `raidz.read_row`/`read_row_literal` seek to `column.offset`, which is relative to the start of
    the vdev's data region. A raw whole-disk member image needs the GPT partition offset plus
    VDEV_LABEL_START_SIZE added to that, which is exactly the arithmetic SurvivorReader._read_column
    already does by hand; this wrapper is that same shift expressed as a file-like so the fork's
    own reconstruction path can be used unmodified. Every read is a bounded read of a column-sized
    length -- nothing here scans, and the members are 2 GB each.
    """

    def __init__(self, fh, base: int) -> None:
        self._fh = fh
        self._base = base

    def seek(self, pos: int) -> None:
        self._fh.seek(self._base + pos)

    def read(self, n: int) -> bytes:
        return self._fh.read(n)


def _cksum_hex(t) -> str:
    return "" if not t else ":".join(f"{w:016x}" for w in t)


def iter_l0_blkptrs(dn: Dnode, reader: "SurvivorReader"):
    """Yield (blkid, blkptr | None, reason) for every L0 block of `dn`, in blkid order.

    Descends the indirect tree top-down so each indirect block is read ONCE, unlike calling
    `resolve_blkptr` per blkid, which re-reads (and re-checksums) the whole chain every time. That
    is not a micro-optimisation at this scale: the dense tier's `fixture_big.bin` has over eleven
    thousand L0 blocks under a three-level tree, and the per-blkid form would read and fletcher4
    roughly 3 GB of indirect blocks to reach 1.5 GB of data.

    An indirect block that cannot be read yields None for every L0 blkid underneath it, with the
    reason naming the level -- so an unreachable subtree is counted, never silently skipped.
    """
    per_level = dn.indblkshift - 7
    n = dn.maxblkid + 1

    def descend(bp: BlockPointer, level: int, base: int):
        if level == 0:
            yield base, bp, ""
            return
        span = 1 << (level * per_level)
        if bp.is_hole and not bp.embedded:
            for i in range(min(span, n - base)):
                yield base + i, None, f"hole at L{level}"
            return
        res = reader.read(bp)
        if res.data is None:
            for i in range(min(span, n - base)):
                yield base + i, None, f"L{level} indirect block unreadable: {res.reason}"
            return
        step = 1 << ((level - 1) * per_level)
        for i in range(len(res.data) // BLKPTR_SIZE):
            child_base = base + i * step
            if child_base >= n:
                break
            child = BlockPointer.parse(res.data[i * BLKPTR_SIZE :][:BLKPTR_SIZE])
            yield from descend(child, level - 1, child_base)

    top_span = 1 << ((dn.nlevels - 1) * per_level)
    for t in range(dn.nblkptr):
        base = t * top_span
        if base >= n:
            break
        yield from descend(dn.bps[t], dn.nlevels - 1, base)


def _read_row_bytes(bp: BlockPointer, dva, geo: dict, children: dict, omit: int | None = None):
    """The row's psize bytes, optionally with one member omitted and reconstructed from parity.

    Returns (raw, route, error). `route` records how the bytes were obtained -- a literal read of
    the data columns, or a P/Q reconstruction standing in for the omitted member -- because
    "the checksum passed" means something different in each case and the distinction is the whole
    basis of the attribution result.
    """
    rmap = bp.columns(dva, geo["ashift"], geo["dcols"], geo["nparity"])
    subset = {d: h for d, h in children.items() if d != omit}
    try:
        if omit is None:
            return raidz.read_row_literal(rmap, subset)[: bp.psize], "literal", ""
        # Which of the three cases this is decides whether the result says anything about the
        # omitted member. Only omitting a DATA column forces a reconstruction; omitting a parity
        # column, or a member this row does not touch at all, leaves the data read literal and so
        # necessarily reproduces the un-omitted verdict.
        if omit in {c.devidx for c in rmap.data_columns}:
            route = "reconstructed"
        elif omit in {c.devidx for c in rmap.parity_columns}:
            route = "literal_omitted_parity_column"
        else:
            route = "literal_row_does_not_touch_this_member"
        return raidz.read_row(rmap, subset)[: bp.psize], route, ""
    except Exception as e:  # noqa: BLE001 - RAIDZError and short reads are both results here
        return None, "", f"{type(e).__name__}: {e}"


def check_parity_p(bp: BlockPointer, dva, geo: dict, children: dict):
    """Is this row's stored P (XOR) parity column consistent with its data columns?

    THE POINT OF MEASURING THIS ALONGSIDE THE CHECKSUM. §6 of the paper cites krioukov2008 for the
    limitation that XOR parity "cannot attribute [a mismatch] to a member": a P that disagrees with
    the data columns says the row is inconsistent and says nothing about which column is wrong,
    because every column enters the XOR symmetrically. This function is that check, run on exactly
    the same rows the per-blkptr fletcher4 is run on, so the two can be compared per block rather
    than argued about. It is also the only signal here that can see damage to a PARITY column: a
    corrupt P leaves every data column intact, so the block's own checksum still passes.

    Returns (P consistent | "", data columns byte-identical | "", detail). XOR is taken over the
    overlapping length only -- columns in one row legitimately differ in size by a sector, and a
    shorter column contributes implicit zeroes, which is a no-op under XOR.
    """
    rmap = bp.columns(dva, geo["ashift"], geo["dcols"], geo["nparity"])
    if not rmap.parity_columns:
        return "", "", "this row has no parity column"
    p_col = rmap.parity_columns[0]
    cols = [p_col, *rmap.data_columns]
    if any(c.devidx not in children for c in cols):
        missing = sorted({c.devidx for c in cols if c.devidx not in children})
        return "", "", f"members {missing} are not in the readable set, so P cannot be checked"
    width = max(c.size for c in cols)
    acc = 0
    stored = None
    data_chunks = []
    for c in cols:
        fh = children[c.devidx]
        fh.seek(c.offset)
        chunk = fh.read(c.size)
        if len(chunk) != c.size:
            return "", "", f"short read on member {c.devidx}: wanted {c.size}, got {len(chunk)}"
        if c is p_col:
            stored = chunk
            continue
        data_chunks.append(chunk)
        acc ^= int.from_bytes(chunk.ljust(width, b"\x00"), "big")
    computed = acc.to_bytes(width, "big")[: len(stored)]
    ok = computed == stored
    # THE DENSE-TIER CONFOUND, IN RAID-Z FORM, MEASURED PER ROW. NOTES.md records that
    # `clean_dense`'s fill is one 32-byte sha256 digest tiled, and that the period divides the
    # stripe unit, so two data chunks of one row come out byte-identical and their XOR is
    # identically zero -- correct on disk, and a confound for anything parity-sensitive. The same
    # arithmetic applies to a RAID-Z row, and it has a second consequence specific to the exclusion
    # sweep: when two data columns hold the same bytes, omitting either one and reconstructing it
    # from P returns the same block, so the sweep cannot discriminate between those members even in
    # principle. Detected here rather than reasoned about, so any attribution row from such a block
    # is visibly not a member result.
    identical = ""
    if len(data_chunks) > 1:
        n = min(len(c) for c in data_chunks)
        identical = all(c[:n] == data_chunks[0][:n] for c in data_chunks[1:])
    return ok, identical, (
        f"P column on member {p_col.devidx}: XOR of the {len(rmap.data_columns)} data column(s) "
        + ("matches" if ok else "does NOT match")
        + f" the stored parity, over {len(stored)} bytes"
        + (
            "; this row's data columns are BYTE-IDENTICAL to each other, so its XOR parity is "
            "identically zero and omitting either of them reconstructs the same bytes -- the "
            "exclusion sweep cannot tell those members apart on this row"
            if identical is True
            else ""
        )
    )


def verify_block(bp: BlockPointer, geo: dict, children: dict):
    """Check one L0 block's bytes against its OWN stored checksum. No external reference.

    Returns a dict with the stored and the computed checksum side by side, so every `checksum_ok`
    in the emitted CSV traces to two values that are both in the row -- there is no verdict here
    that is not the comparison of those two numbers.
    """
    dva = bp.dvas[0]
    rmap = bp.columns(dva, geo["ashift"], geo["dcols"], geo["nparity"])
    raw, route, err = _read_row_bytes(bp, dva, geo, children)
    out = {
        "dva_index": dva.index,
        "dva_vdev": dva.vdev,
        "dva_offset": dva.offset,
        "dva_asize": dva.asize,
        "psize": bp.psize,
        "lsize": bp.lsize,
        "compression": bp.compress_name,
        "checksum_algo": bp.checksum,
        "n_data_columns": len(rmap.data_columns),
        "data_devs": " ".join(str(c.devidx) for c in rmap.data_columns),
        "parity_devs": " ".join(str(c.devidx) for c in rmap.parity_columns),
        "stored_cksum": _cksum_hex(bp.cksum),
        "computed_cksum": "",
        "checksum_ok": "",
        "read_route": route,
        "raw": raw,
        "error": err,
    }
    # The XOR-parity view of the SAME row, so the two detectors can be compared per block. See
    # check_parity_p for why this is the measured form of §6's krioukov2008 limitation.
    pok, identical, pdetail = check_parity_p(bp, dva, geo, children)
    out["parity_p_consistent"] = pok
    out["data_columns_identical"] = identical
    out["parity_p_detail"] = pdetail
    if raw is None:
        return out
    if bp.checksum != ZIO_CHECKSUM_FLETCHER_4 or bp.cksum is None:
        out["error"] = (
            f"stored checksum algorithm is {bp.checksum}, not fletcher4 ({ZIO_CHECKSUM_FLETCHER_4}); "
            "this shim implements fletcher4 only, so this block is counted as unchecked rather "
            "than as a pass"
        )
        return out
    computed = fletcher4(raw)
    out["computed_cksum"] = _cksum_hex(computed)
    out["checksum_ok"] = computed == bp.cksum
    return out


def attribute_to_member(bp: BlockPointer, geo: dict, children: dict, dva=None):
    """Omit each member in turn, reconstruct its column from parity, and re-check the SAME checksum.

    This is the member-attribution test. Its result is one of:
      `attributed`    -- exactly one omission makes the stored checksum pass; that member's column
                         is the wrong one.
      `ambiguous`     -- more than one omission passes (would need a checksum collision, recorded
                         rather than assumed impossible).
      `unattributable`-- no omission passes: more damaged columns in this row than parity can
                         stand in for, or the damage is in P/Q itself.
    Every per-member outcome is kept in `exclusion_detail` so the verdict can be re-derived from
    the row.
    """
    dva = bp.dvas[0] if dva is None else dva
    passing, detail, n_reconstructed = [], [], 0
    repaired = None
    for devidx in sorted(children):
        raw, route, err = _read_row_bytes(bp, dva, geo, children, omit=devidx)
        if raw is None:
            detail.append(f"omit {devidx}: no read ({err})")
            continue
        ok = fletcher4(raw) == bp.cksum
        detail.append(f"omit {devidx}: {route} -> checksum {'PASS' if ok else 'fail'}")
        # Only an omission that actually forced a reconstruction is evidence about that member.
        # A block narrow enough to occupy fewer than dcols columns leaves one member holding
        # nothing of this row, and omitting THAT member changes nothing -- counting its
        # unavoidable pass as attribution would name an innocent member on every narrow block.
        if route == "reconstructed":
            n_reconstructed += 1
            if ok:
                passing.append(devidx)
                repaired = raw
    result = (
        "attributed" if len(passing) == 1 else "ambiguous" if len(passing) > 1 else "unattributable"
    )
    return {
        "attribution_result": result,
        "attributed_to_devidx": passing[0] if len(passing) == 1 else "",
        "n_exclusions_that_pass": len(passing),
        "n_exclusions_reconstructed": n_reconstructed,
        "exclusion_detail": "; ".join(detail),
        #: The bytes the single passing exclusion produced -- ZFS's own combinatorial-retry
        #: repair, which is the same operation as the attribution and is used as such by
        #: RepairingReader below.
        "repaired": repaired if len(passing) == 1 else None,
    }


class RepairingReader(SurvivorReader):
    """SurvivorReader plus ZFS's own checksum-driven combinatorial reconstruction retry.

    WHY THE PLAIN READER IS NOT ENOUGH HERE, AND HOW THAT WAS FOUND. `SurvivorReader.read` satisfies
    a block from its data columns when they are all present, checks the stored fletcher4, and gives
    up if it does not match -- correct for Z1, whose question is which members hold which columns.
    It is not enough for this mode: on the `torn_write` tier, where one member's writes were
    silently dropped, the walk stops at the ZPL master node's L2 indirect block because both ditto
    copies fail their checksum. Every column is READABLE; one of them is stale.

    Real ZFS's response to exactly that is `vdev_raidz_combrec`: on a checksum failure, retry the
    read with each column in turn excluded and reconstructed from parity, and accept the
    combination whose reconstruction reproduces the stored checksum. That is the SAME operation as
    `attribute_to_member` -- which is the point worth recording: on RAID-Z the repair and the
    attribution are one act, and the thing that makes both possible is the per-blkptr checksum. XOR
    parity alone can do neither, because it has no way to choose between the combinations.

    Every repair is appended to `self.repairs` so the driver's CSV carries it as a measurement
    (which block, at which level, reconstructed by excluding which member) rather than as a silent
    success that makes the rest of the walk look unaffected.
    """

    def __init__(self, survivor: int, handles: dict, ashift: int, dcols: int, nparity: int) -> None:
        super().__init__(survivor, handles, ashift, dcols, nparity)
        self.geo = {"ashift": ashift, "dcols": dcols, "nparity": nparity}
        self.children = {
            i: _VdevFile(fh, base + c_zfs.VDEV_LABEL_START_SIZE) for i, (base, fh) in handles.items()
        }
        self.repairs: list[dict] = []

    def read(self, bp: BlockPointer) -> ReadResult:
        res = super().read(bp)
        if res.data is not None or bp.embedded or bp.is_hole:
            return res
        if bp.checksum != ZIO_CHECKSUM_FLETCHER_4 or bp.cksum is None:
            return res
        for dva in bp.dvas:
            a = attribute_to_member(bp, self.geo, self.children, dva=dva)
            raw = a["repaired"]
            if raw is None:
                continue
            try:
                data = decompress(bp, raw)
            except (ValueError, NotImplementedError, struct.error) as e:
                a["repaired"] = None
                self.repairs.append(
                    {
                        "level": bp.level, "dva_offset": dva.offset, "psize": bp.psize,
                        "lsize": bp.lsize, "compression": bp.compress_name,
                        "attributed_to_devidx": a["attributed_to_devidx"],
                        "exclusion_detail": a["exclusion_detail"],
                        "stored_cksum": _cksum_hex(bp.cksum),
                        "repaired": False,
                        "note": f"the reconstruction matched the checksum but did not decompress: {e}",
                    }
                )
                continue
            self.repairs.append(
                {
                    "level": bp.level, "dva_offset": dva.offset, "psize": bp.psize,
                    "lsize": bp.lsize, "compression": bp.compress_name,
                    "attributed_to_devidx": a["attributed_to_devidx"],
                    "exclusion_detail": a["exclusion_detail"],
                    "stored_cksum": _cksum_hex(bp.cksum),
                    "repaired": True,
                    "note": "",
                }
            )
            return ReadResult(
                data=data,
                dva_index=dva.index,
                read_via=f"parity_reconstruction_excluding_member_{a['attributed_to_devidx']}",
                checksum_ok=True,
                per_dva=self.describe(bp),
            )
        return res


def _tolerant_partition(paths: list[Path]):
    """(path -> GptEntry, path -> provenance). A member whose own GPT is unreadable borrows a peer's.

    `metadata_corrupt` wipes disk0's first 256 KiB, which is the protective MBR and GPT and NOT any
    vdev label (the real L0 sits at partition offset 1 MiB). Refusing to open that member would
    turn a tier into an un-walked hole for a reason that has nothing to do with the pool. Every
    member of this corpus was partitioned identically by the same `zpool create`, so borrowing the
    geometry is sound -- and the row says so rather than pretending the GPT was read.

    FIXARM ZFSFALL: when NO member has a readable primary GPT, each member's CRC32-verified backup GPT,
    else a checksum-verified vdev-label probe, locates the partition (_shim_zfs_partition.py); only when
    both fail everywhere is the pre-fix refusal raised. See `_tolerant_partition_ex`.
    """
    entries, why, _fallback = _tolerant_partition_ex(paths)
    return entries, why


def _tolerant_partition_ex(paths: list[Path]):
    """(entries, why, fallback) -- fallback '' (the pre-fix path: some member's primary GPT read),
    'backup_gpt' or 'label_probe' (FIXARM ZFSFALL, _shim_zfs_partition.tolerant_partition).

    FD2-FIXARM stage B: the fallbacks run only on the trees of the fd2d arm (_fixarm.fixarm_on); on every
    other head set this is the pre-fix code, verbatim, with fallback ''."""
    if fixarm_on():
        return _zfs_partition.tolerant_partition(paths, find_zfs_partition, GptEntry)
    entries, why = {}, {}
    for p in paths:
        try:
            entries[p] = find_zfs_partition(p)
            why[p] = "own GPT at LBA1"
        except Exception as e:  # noqa: BLE001
            why[p] = f"PENDING:{type(e).__name__}: {e}"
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
    return entries, why, ""


def _tolerant_roles(paths: list[Path], configuration: str | None = None, mix_out: dict | None = None):
    """(devidx -> path, geometry, provenance) with damaged labels and damaged GPTs tolerated.

    Three fallbacks, each recorded rather than silent:
      * the GPT, per `_tolerant_partition`;
      * the label, tried L0..L3 in turn -- `metadata_corrupt_vdev_label` fills L0 with 0xFF and
        leaves L1/L2/L3 intact, so which label answered is itself the measurement;
      * the member's position, by elimination -- if every other member matched its own guid against
        the shared children[] list, the one remaining index belongs to the member that could not.

    V7-MIX (see _shim_zfs_identity.py): members are grouped by `zfs:<pool_guid>/<top_guid>`; more
    than one configuration without `configuration` raises ZfsMemberSetError (so does a slot claimed
    twice). Every member is checked against the newest-txg anchor (pool_guid, top_guid, and its guid
    = the anchor's children[slot].guid). Elimination fires only for exactly one member with NO
    readable label and exactly one free slot, and is disclosed (`placed_by_elimination`); other
    unlabeled members are excluded `unlabeled_unplaced`. `mix_out` receives the §Meta keys. The
    geometry is the anchor's.
    """
    entries, part_why, part_fallback = _tolerant_partition_ex(paths)
    label_used: dict[Path, str] = {}
    role_why: dict[Path, str] = {}
    configs = []
    for path in paths:
        entry = entries[path]
        config = None
        errs = []
        with path.open("rb") as fh:
            stream = RelativeStream(fh, entry.offset, entry.size)
            for name, off in sorted(zfs_label.label_offsets(entry.size).items()):
                try:
                    config = zfs_label.read_label_config(stream, off)
                    label_used[path] = f"L{name}"
                    break
                except Exception as e:  # noqa: BLE001
                    errs.append(f"L{name}: {type(e).__name__}")
        if config is None:
            label_used[path] = f"none readable ({', '.join(errs)})"
            role_why[path] = "no readable label on this member"
        elif all(c is None for c in configs):
            _first_member_geometry(config["vdev_tree"])  # pre-MIX evaluation order (fails the same way)
        configs.append(config)
    sel = select_members(configs, configuration)
    if mix_out is not None:
        mix_out.update(sel["meta"])
    roles: dict[int, Path] = {slot: paths[i] for slot, i in sel["roles"].items()}
    for i, slot in sel["placed_by_label"].items():
        own_children = configs[i]["vdev_tree"]["children"]
        if any(c["guid"] == configs[i]["guid"] for c in own_children):
            role_why[paths[i]] = f"own {label_used[paths[i]]} config: guid->children[] match"
        else:
            role_why[paths[i]] = (
                f"own {label_used[paths[i]]} config: guid absent from its own children[], found in "
                "the anchor's children[]"
            )
    for i, slot in sel["eliminated"].items():
        role_why[paths[i]] += (
            f" -- placed at devidx {slot} BY ELIMINATION: every other member matched its own "
            "guid, leaving exactly this position free"
        )
    vdev_tree = configs[sel["anchor"]]["vdev_tree"]
    geo = {
        "ashift": vdev_tree["ashift"],
        "nparity": vdev_tree["nparity"],
        "dcols": len(vdev_tree["children"]),
        "type": vdev_tree["type"],
    }
    prov = {
        "partition_geometry_source": "; ".join(
            f"disk {i}: {part_why[roles[i]]}" for i in sorted(roles)
        ),
        "label_used": "; ".join(f"disk {i}: {label_used[roles[i]]}" for i in sorted(roles)),
        "role_source": "; ".join(f"disk {i}: {role_why[roles[i]]}" for i in sorted(roles)),
    }
    if part_fallback:  # FIXARM ZFSFALL: only when no member had a readable primary GPT
        prov["partition_fallback"] = part_fallback
    return roles, geo, entries, prov


#: dmu.h object types. 19/20 are what a ZPL file and a ZPL directory's contents are, and they are
#: read off the dnodes this walk already parses (the Z1 rows carry `type=19` for every fixture).
DMU_OT_PLAIN_FILE_CONTENTS = 19
DMU_OT_DIRECTORY_CONTENTS = 20


def open_filesystem(ub, reader: "SurvivorReader"):
    """(fs_meta dnode, ROOT object number, reason). The chain from one uberblock to the ZPL root.

    Same hops as `walk_to_file`, stopping at the ZPL master node instead of at a named file, so a
    caller can enumerate the tree rather than resolve one path. Returns a reason string instead of
    raising, because a tier whose chain does not reach here is a result to record, not an error.
    """
    root = BlockPointer.parse(ub.raw[UB_ROOTBP_OFFSET : UB_ROOTBP_OFFSET + BLKPTR_SIZE])
    res = reader.read(root)
    if res.data is None:
        return None, None, f"MOS root block unreadable: {res.reason}"
    mos = parse_dnode(res.data, 0)
    obj_dir, d = get_object(mos, MOS_OBJECT_DIRECTORY, reader)
    if obj_dir is None or obj_dir.nblkptr == 0:
        return None, None, f"MOS object directory unreadable: {d}"
    ents, z = read_zap(obj_dir, reader)
    if not ents or "root_dataset" not in ents:
        return None, None, f"MOS object directory has no root_dataset: {z}"
    dsl_dir, d = get_object(mos, ents["root_dataset"], reader)
    if dsl_dir is None or len(dsl_dir.bonus) < DSL_DIR_HEAD_DATASET_OBJ + 8:
        return None, None, f"DSL directory unreadable: {d}"
    head = struct.unpack_from("<Q", dsl_dir.bonus, DSL_DIR_HEAD_DATASET_OBJ)[0]
    ds, d = get_object(mos, head, reader)
    if ds is None or len(ds.bonus) < DSL_DATASET_BP + BLKPTR_SIZE:
        return None, None, f"head dataset {head} unreadable: {d}"
    fs = reader.read(BlockPointer.parse(ds.bonus[DSL_DATASET_BP : DSL_DATASET_BP + BLKPTR_SIZE]))
    if fs.data is None:
        return None, None, f"filesystem objset unreadable: {fs.reason}"
    fs_meta = parse_dnode(fs.data, 0)
    master, d = get_object(fs_meta, ZPL_MASTER_NODE, reader)
    if master is None or master.nblkptr == 0:
        return None, None, f"ZPL master node unreadable: {d}"
    ment, z = read_zap(master, reader)
    if not ment or "ROOT" not in ment:
        return None, None, f"ZPL master node has no ROOT: {z}"
    return fs_meta, ment["ROOT"], ""


def enumerate_files(fs_meta: Dnode, root_obj: int, reader: "SurvivorReader", max_depth: int = 8):
    """Every plain file in the dataset, as (path, objnum, dnode), by walking directory ZAPs.

    The whole tree, not one directory: `torn_write`'s damaged file is `/torn_write_marker.bin` at
    the dataset root while the provisioned fixtures live under `fixtures/`, and a sweep that looked
    only at `fixtures/` would miss the one file the fault was injected into.
    """
    out, problems = [], []
    stack = [("", root_obj, 0)]
    seen = set()
    while stack:
        prefix, objnum, depth = stack.pop()
        if objnum in seen or depth > max_depth:
            continue
        seen.add(objnum)
        dn, d = get_object(fs_meta, objnum, reader)
        if dn is None:
            problems.append(f"{prefix or '/'}: directory dnode {objnum} unreadable ({d})")
            continue
        ents, z = read_zap(dn, reader)
        if ents is None:
            problems.append(f"{prefix or '/'}: directory ZAP unreadable ({z})")
            continue
        for name, raw in sorted(ents.items()):
            if not isinstance(raw, int):
                continue
            child = raw & ZFS_DIRENT_OBJ_MASK
            cdn, cd = get_object(fs_meta, child, reader)
            path = f"{prefix}/{name}".lstrip("/")
            if cdn is None:
                problems.append(f"{path}: dnode {child} unreadable ({cd})")
                continue
            if cdn.type == DMU_OT_DIRECTORY_CONTENTS:
                stack.append((f"{prefix}/{name}", child, depth + 1))
            elif cdn.type == DMU_OT_PLAIN_FILE_CONTENTS:
                out.append((path, child, cdn))
    return sorted(out), problems


def verify_l0(disks: list[Path], allow: set, geo_txg: int | None, cap: int,
              control_sample: int, baseline: dict, fills: dict, stale_txgs: int, rows: list,
              no_oracle_reason: str = "", configuration: str | None = None,
              mix_out: dict | None = None) -> dict:
    """The whole --verify-l0 mode. Emits the row classes described in this section's header, and
    returns {file path: {blkid: sha256 of the decompressed block}} so a clean tier's run can serve
    as the external content oracle for the tiers byte-derived from it.

    `no_oracle_reason`, when the caller supplies it, REPLACES the default "not derived byte-wise
    from another tier" clause in a file summary that has no content oracle. The driver knows things
    the shim cannot -- in particular whether a byte-level lineage was declared for this tier and
    then failed its manifest cross-check -- and stating "no lineage exists" for such a tier would be
    a false sentence in the row.
    """
    roles, geo, entries, prov = _tolerant_roles(disks, configuration, mix_out)
    allowed = set(allow) if allow else set(roles)
    handles = {i: (entries[roles[i]].offset, roles[i].open("rb")) for i in sorted(allowed)}
    reader = RepairingReader(min(allowed), handles, geo["ashift"], geo["dcols"], geo["nparity"])
    #: devidx -> vdev-relative file-like, for dissect.zfs.raidz's own reconstruction path.
    children = reader.children

    def base_row(row_class: str, **kw) -> dict:
        row = {
            "row_class": row_class,
            "members_read": " ".join(str(i) for i in sorted(allowed)),
            "raid_level": f"zfs-{geo['type']}{geo['nparity']}",
            "geometry_source": (
                f"vdev label read from the members themselves: ashift={geo['ashift']} "
                f"nparity={geo['nparity']} dcols={geo['dcols']} type={geo['type']}"
            ),
            "blkptr_source": "decoded from this tier's own member bytes",
            "oracle_tool": (
                "dissect.zfs feat/zfs-blockptr (blkptr decode, compute_row_map, read_row P/Q "
                "reconstruction); DMU, ZAP, LZ4/ZLE and fletcher4 local to this shim"
            ),
        }
        row.update(prov)
        row.update(kw)
        rows.append(row)
        return row

    def drain_repairs(context: str, txg) -> None:
        """Emit one row per checksum-driven reconstruction the walk needed to get this far.

        Drained rather than emitted inline because the repair happens inside the reader, several
        DMU layers below the code that knows which file or hop it was serving. A tier with rows
        here is a tier whose metadata chain was NOT readable literally -- so a summary row further
        down showing every block passing must be read together with these.
        """
        # One block gets re-read many times over a walk (the meta-dnode's indirect blocks are on
        # the path to every object), so the same repair recurs. Emitted once per distinct block per
        # context, with the repeat count, rather than once per read.
        seen: dict[tuple, int] = {}
        order: list = []
        for r in reader.repairs:
            key = (r["level"], r["dva_offset"], r["attributed_to_devidx"], r["repaired"])
            if key not in seen:
                seen[key] = 0
                order.append(r)
            seen[key] += 1
        for r in order:
            n_hits = seen[(r["level"], r["dva_offset"], r["attributed_to_devidx"], r["repaired"])]
            base_row(
                "metadata_repair",
                target=context, txg=txg,
                level=r["level"], dva_offset=r["dva_offset"], psize=r["psize"], lsize=r["lsize"],
                compression=r["compression"], stored_cksum=r["stored_cksum"],
                attribution_attempted=True,
                attribution_result="attributed" if r["repaired"] else "reconstruction_did_not_hold",
                attributed_to_devidx=r["attributed_to_devidx"],
                exclusion_detail=r["exclusion_detail"],
                walk_reached=r["repaired"],
                detail=(
                    f"an L{r['level']} block at DVA 0x{r['dva_offset']:x} failed its stored "
                    f"fletcher4 on a literal read of its data columns; excluding member "
                    f"{r['attributed_to_devidx']} and reconstructing its column from parity "
                    + ("reproduced the stored checksum, so the walk continued through a block that "
                       "no literal read could obtain. Reached while: " + context
                       if r["repaired"]
                       else "did not yield a usable block: " + r["note"])
                    + f". Needed {n_hits} time(s) during this stage of the walk"
                    + f". Exclusion sweep: {r['exclusion_detail']}"
                ),
                n_reads_needing_this_repair=n_hits,
            )
        reader.repairs.clear()

    # ---- the uberblock ring, read per member and unioned.
    # Per member and not just once, because the members can DISAGREE about which pool states exist,
    # and that disagreement is forensic evidence in its own right: a member whose writes were
    # silently dropped is missing exactly the ring slots written during the fault window even though
    # its final label converged to the same active txg. checksum_verification.py already reports
    # this as an "UNEVEN" ring-slot count without being able to say which txgs are absent; this
    # names them.
    by_txg = {}
    per_member_txgs: dict[int, list] = {}
    for m in sorted(allowed):
        entry_m = entries[roles[m]]
        base_m, fh_m = handles[m]
        stream = RelativeStream(fh_m, base_m, entry_m.size)
        seen = set()
        for label_offset in zfs_label.label_offsets(entry_m.size).values():
            try:
                for u in iter_uberblocks(read_uberblock_ring(stream, label_offset), geo["ashift"]):
                    by_txg.setdefault(u.txg, u)
                    seen.add(u.txg)
            except Exception:  # noqa: BLE001 - a wiped label contributes no txgs, which is a result
                continue
        per_member_txgs[m] = sorted(seen)
    union = sorted(by_txg)
    missing_per_member = {m: [t for t in union if t not in ts] for m, ts in per_member_txgs.items()}
    base_row(
        "uberblock_ring",
        walk_reached=True,
        n_valid_uberblocks=len(union),
        all_txgs=" ".join(str(t) for t in union),
        txg="", is_current_txg="",
        detail=(
            f"union of every label's ring across members {sorted(allowed)}: {union}. Per member: "
            + "; ".join(
                f"disk {m} has {len(ts)} of {len(union)}"
                + (f" (missing {missing_per_member[m]})" if missing_per_member[m] else "")
                for m, ts in sorted(per_member_txgs.items())
            )
            + (
                ". A member missing ring slots the others carry did not persist the writes of those "
                "transaction groups"
                if any(missing_per_member.values())
                else ". Every member carries the same set, so no member missed a ring-slot write"
            )
        ),
    )
    if not by_txg:
        base_row("pool_entry", walk_reached=False,
                 stop_reason="no valid uberblock in any label of any readable member",
                 detail="the pool has no entry point on these members, so no blkptr can be reached",
                 txg="", is_current_txg="")
        _close(handles)
        return {}
    current_txg = geo_txg if geo_txg is not None else max(by_txg)
    ub = by_txg[current_txg]

    fs_meta, root_obj, why = open_filesystem(ub, reader)
    base_row(
        "pool_entry",
        txg=current_txg,
        is_current_txg=current_txg == max(by_txg),
        walk_reached=fs_meta is not None,
        stop_reason=why,
        detail=(
            f"{len(by_txg)} distinct valid uberblock txgs across all labels ({sorted(by_txg)}); "
            f"walking txg={current_txg}"
            + ("" if fs_meta is not None else f"; chain stopped: {why}")
        ),
    )
    drain_repairs("walking the uberblock -> MOS -> DSL -> filesystem objset -> ZPL master node "
                  "chain", current_txg)
    if fs_meta is None:
        _close(handles)
        return {}

    files, problems = enumerate_files(fs_meta, root_obj, reader)
    drain_repairs("enumerating the dataset's directory tree", current_txg)
    if problems:
        base_row("pool_entry", txg=current_txg, is_current_txg=current_txg == max(by_txg),
                 walk_reached=True, stop_reason="",
                 detail="directory-walk problems: " + "; ".join(problems))

    current_map: dict[str, dict] = {}
    for path, objnum, fdn in files:
        #: Per FILE, not per tier: the control has to cover every file, or a file with no failing
        #: block would carry no evidence that its own rows' reconstruction path works.
        n_control_done = 0
        n_expected = fdn.maxblkid + 1
        checked = passed = failed = unreadable = holes = unchecked = embedded = 0
        p_ok = p_bad = p_unchecked = n_identical = 0
        capped = False
        fail_rows = []
        digests: dict[int, str] = {}
        offsets: dict[int, int] = {}
        base_digests = (baseline or {}).get(path)
        fill = (fills or {}).get(path)
        wrong_fill: list = []
        psizes: set = set()
        compressions: set = set()
        for blkid, bp, reason in iter_l0_blkptrs(fdn, reader):
            if cap and checked >= cap:
                capped = True
                break
            if bp is None:
                unreadable += 1
                continue
            if bp.embedded:
                embedded += 1
                continue
            if bp.is_hole:
                holes += 1
                continue
            offsets[blkid] = bp.dvas[0].offset
            v = verify_block(bp, geo, children)
            if v["parity_p_consistent"] is True:
                p_ok += 1
            elif v["parity_p_consistent"] is False:
                p_bad += 1
            else:
                p_unchecked += 1
            if v["data_columns_identical"] is True:
                n_identical += 1
            if v["checksum_ok"] == "":
                unchecked += 1
                if v["error"]:
                    base_row("block_unchecked", target=path, file_object=objnum, blkid=blkid,
                             walk_reached=False, stop_reason=v["error"],
                             detail=v["error"],
                             **{k: v[k] for k in ("dva_index", "dva_vdev", "dva_offset",
                                                  "dva_asize", "psize", "lsize", "compression",
                                                  "checksum_algo", "n_data_columns", "data_devs",
                                                  "parity_devs", "stored_cksum")})
                continue
            checked += 1
            psizes.add(bp.psize)
            compressions.add(bp.compress_name)
            raw = v.pop("raw")
            if v["checksum_ok"]:
                passed += 1
            else:
                failed += 1
            try:
                data = decompress(bp, raw)
            except Exception:  # noqa: BLE001 - a block that will not decompress has no digest
                data = None
                digests[blkid] = ""
            if data is not None:
                digests[blkid] = hashlib.sha256(data).hexdigest()
            if fill is not None and (data is None or data.strip(bytes([fill]))):
                wrong_fill.append(blkid)
            if not v["checksum_ok"]:
                # The external content oracle, where the driver supplied one. Kept separate from
                # the checksum verdict: this says the bytes are wrong, the checksum says the pool
                # noticed, and the interesting cell is the one where those two disagree.
                fail_rows.append((blkid, bp, dict(v)))
            elif control_sample and n_control_done < control_sample:
                # Positive control on a PASSING block: every column must be reconstructible, or an
                # "unattributable" verdict below would be a broken reconstruction path rather than
                # a real limit of parity.
                a = attribute_to_member(bp, geo, children)
                tried = a["n_exclusions_reconstructed"]
                n_ok = a["n_exclusions_that_pass"]
                base_row(
                    "attribution_control",
                    target=path, file_object=objnum, blkid=blkid,
                    control_attempted=True,
                    n_control_exclusions_tried=tried,
                    n_control_exclusions_ok=n_ok,
                    exclusion_detail=a["exclusion_detail"],
                    walk_reached=n_ok == tried and tried > 0,
                    detail=(
                        f"control on a block whose checksum already passes: of the {len(children)} "
                        f"members, omitting {tried} of them forces a column to be reconstructed "
                        f"from parity, and {n_ok} of those {tried} reconstructions reproduce the "
                        "stored fletcher4. Anything below "
                        f"{tried}/{tried} means the reconstruction path itself is wrong, and an "
                        "\"unattributable\" verdict elsewhere in this tier could not then be read "
                        "as a limit of parity"
                    ),
                    **{k: v[k] for k in ("dva_offset", "psize", "lsize", "compression",
                                         "n_data_columns", "data_devs", "parity_devs",
                                         "stored_cksum", "computed_cksum", "checksum_ok",
                                         "data_columns_identical")},
                )
                n_control_done += 1
        drain_repairs(f"resolving the L0 address map of {path}", current_txg)
        current_map[path] = {"offsets": offsets, "digests": digests, "objnum": objnum}

        # ---- the block the whole single-member question turns on, measured for every file.
        # Z1's break is ONE block: the top-level indirect, whose `psize` decides how many data
        # columns its row needs, and a one-data-column row has parity columns that are byte-copies
        # of it (hence obtainable from a single member). With nlevels == 1 there is no such block at
        # all -- the L0 blkptrs sit in the dnode. Recording psize and the column count per file is
        # what makes "the precondition is file-size-dependent" a measured ladder rather than a claim
        # about one file, and it is what the dense tier's prediction (a sparse blkptr array
        # compresses to a single sector) is tested against.
        top_psize = top_lsize = top_compr = top_ndata = top_devs = top_single = ""
        if fdn.nlevels > 1 and fdn.bps and not fdn.bps[0].is_hole:
            tbp = fdn.bps[0]
            top_psize, top_lsize, top_compr = tbp.psize, tbp.lsize, tbp.compress_name
            if not tbp.embedded and tbp.dvas:
                trmap = tbp.columns(tbp.dvas[0], geo["ashift"], geo["dcols"], geo["nparity"])
                top_ndata = len(trmap.data_columns)
                top_devs = " ".join(str(c.devidx) for c in trmap.data_columns)
                top_single = top_ndata == 1

        # ---- the external content oracle, per file. This is the ONLY leg here that looks outside
        # the pool, and it is the one that answers the question checksum_verification.csv leaves
        # blank: `wrong_content_silently_unflagged` counts blocks whose bytes are demonstrably
        # wrong AND whose own stored checksum passes anyway. It is never inferred from the
        # checksum result -- with no external reference the leg is simply not attempted.
        oracle_attempted, oracle_result, matches, silent = False, "", "", ""
        wrong_blocks = []
        if base_digests:
            oracle_attempted = True
            oracle_result = "per-block digests from the tier this one was byte-derived from"
            wrong_blocks = sorted(
                b for b, d in digests.items()
                if str(b) in base_digests and d and d != base_digests[str(b)]
            )
        elif fill is not None:
            oracle_attempted = True
            oracle_result = (
                f"every byte should be 0x{fill:02x}, the constant fill this tier's own derivation "
                "script wrote into this file"
            )
            wrong_blocks = sorted(wrong_fill)
        if oracle_attempted:
            flagged = {b for b, _bp, _v in fail_rows}
            matches = not wrong_blocks
            silent = len([b for b in wrong_blocks if b not in flagged])
        base_row(
            "file_l0_summary",
            target=path, file_object=objnum, blkid="",
            file_nlevels=fdn.nlevels, file_datablksz=fdn.datablksz, file_maxblkid=fdn.maxblkid,
            txg=current_txg, is_current_txg=current_txg == max(by_txg),
            n_l0_expected=n_expected, n_l0_checked=checked, n_l0_pass=passed, n_l0_fail=failed,
            n_l0_unreadable=unreadable, n_l0_hole=holes, n_l0_unchecked=unchecked,
            n_l0_embedded=embedded,
            n_l0_parity_p_consistent=p_ok, n_l0_parity_p_inconsistent=p_bad,
            n_l0_parity_p_unchecked=p_unchecked,
            n_l0_data_columns_identical=n_identical,
            l0_psize_min=min(psizes) if psizes else "", l0_psize_max=max(psizes) if psizes else "",
            l0_compression_seen=" ".join(sorted(compressions)),
            top_indirect_psize=top_psize, top_indirect_lsize=top_lsize,
            top_indirect_compression=top_compr, top_indirect_n_data_columns=top_ndata,
            top_indirect_data_devs=top_devs, top_indirect_single_data_column=top_single,
            blocks_capped=capped, cap=cap if cap else "",
            content_oracle_attempted=oracle_attempted,
            content_oracle_result=oracle_result,
            content_matches_oracle=matches,
            wrong_content_silently_unflagged=silent,
            walk_reached=True,
            detail=(
                f"{checked} of {n_expected} L0 blkptrs checked against their own stored fletcher4: "
                f"{passed} pass, {failed} FAIL"
                + (f", {unreadable} unreadable" if unreadable else "")
                + (f", {holes} holes" if holes else "")
                + (f", {embedded} embedded (covered by the parent's checksum, no own DVA)"
                   if embedded else "")
                + (f", {unchecked} unchecked (non-fletcher4 algorithm)" if unchecked else "")
                + (
                    f". nlevels={fdn.nlevels}, so the L0 blkptrs live in the dnode itself and no "
                    "indirect block stands between a lone member and this file's address map"
                    if fdn.nlevels == 1
                    else f". nlevels={fdn.nlevels}; the top-level indirect block has psize "
                    f"{top_psize} ({top_compr}), needing {top_ndata} data column(s) on devs "
                    f"[{top_devs}]"
                    + (
                        " -- one data column, so both parity columns are byte-copies of it and any "
                        "of three members can supply it"
                        if top_single is True
                        else " -- more than one data column, so P and Q are no longer copies of the "
                        "data and no single member holds the whole block"
                        if top_single is False
                        else ""
                    )
                )
                + (f". The XOR-parity view of the same rows: {p_ok} consistent, {p_bad} "
                   f"INCONSISTENT"
                   + (f", {p_unchecked} not checkable" if p_unchecked else "")
                   + ". A P mismatch localises damage to a row and no further; the per-blkptr "
                     "checksum plus the exclusion sweep below localises it to a member"
                   + (
                       f". {n_identical} of the checked rows have BYTE-IDENTICAL data columns, so "
                       "their XOR parity is identically zero and no exclusion sweep on them can "
                       "discriminate between the members holding those columns -- the dense-tier "
                       "confound NOTES.md records for mdadm, in RAID-Z form"
                       if n_identical else ""
                   ))
                + (f"; block budget of {cap} reached, blocks beyond it not checked" if capped else "")
                + (
                    f"; content oracle = {oracle_result}: "
                    + (
                        "every checked block matches"
                        if matches is True
                        else f"{len(wrong_blocks)} block(s) differ, of which {silent} pass their own "
                        "checksum anyway"
                    )
                    if oracle_attempted
                    else f"; {no_oracle_reason}, so wrong-content-silently-unflagged is not "
                    "attempted here"
                    if no_oracle_reason
                    else "; no external content oracle exists for this tier (no byte-level lineage "
                    "is declared for it, and no derivation-script constant fill covers this file), "
                    "so wrong-content-silently-unflagged is not attempted here"
                )
            ),
        )

        # ---- per failing block: the failure itself, then the attribution sweep
        for blkid, bp, v in fail_rows:
            base_row(
                "block_checksum_fail",
                target=path, file_object=objnum, blkid=blkid,
                txg=current_txg, is_current_txg=current_txg == max(by_txg),
                walk_reached=True,
                detail=(
                    f"L0 blkid {blkid}: fletcher4 of the {bp.psize} bytes at DVA "
                    f"0x{bp.dvas[0].offset:x} (data columns on devs [{v['data_devs']}], parity on "
                    f"[{v['parity_devs']}]) computes {v['computed_cksum']}, the blkptr stores "
                    f"{v['stored_cksum']}"
                ),
                **{k: v[k] for k in ("dva_index", "dva_vdev", "dva_offset", "dva_asize", "psize",
                                     "lsize", "compression", "checksum_algo", "n_data_columns",
                                     "data_devs", "parity_devs", "stored_cksum", "computed_cksum",
                                     "checksum_ok", "parity_p_consistent",
                                     "data_columns_identical", "parity_p_detail")},
            )
            a = attribute_to_member(bp, geo, children)
            base_row(
                "member_attribution",
                target=path, file_object=objnum, blkid=blkid,
                txg=current_txg, is_current_txg=current_txg == max(by_txg),
                attribution_attempted=True,
                walk_reached=a["attribution_result"] == "attributed",
                detail=(
                    f"omitting each member in turn and reconstructing its column from parity: "
                    f"{a['exclusion_detail']} -> {a['attribution_result']}"
                    + (
                        f"; the wrong bytes are on member {a['attributed_to_devidx']}"
                        if a["attribution_result"] == "attributed"
                        else "; more than one omission reproduces the stored checksum, so the sweep "
                        "does not single out a member"
                        if a["attribution_result"] == "ambiguous"
                        else "; no single omission reproduces the stored checksum, so this row's "
                        "damage cannot be attributed to one member from parity alone -- either more "
                        "columns of this row are wrong than parity can stand in for, or the damage "
                        "is in P/Q itself, which a data-covering checksum cannot see"
                    )
                    + (
                        ". NOTE: this row's data columns are byte-identical, so no exclusion sweep "
                        "on it can discriminate between the members holding them"
                        if v["data_columns_identical"] is True
                        else ""
                    )
                ),
                **{k: v[k] for k in ("dva_offset", "psize", "lsize", "n_data_columns", "data_devs",
                                     "parity_devs", "stored_cksum", "computed_cksum",
                                     "parity_p_consistent", "data_columns_identical",
                                     "parity_p_detail")},
                **{k: x for k, x in a.items() if k != "repaired"},
            )

    # ---- the staleness carry-forward, one older pool state at a time
    older = [t for t in sorted(by_txg, reverse=True) if t < current_txg]
    if stale_txgs > 0:
        older = older[:stale_txgs]
    if not older:
        base_row("stale_blkptr", stale_attempted=False, txg="", walk_reached="",
                 detail="the uberblock ring on these members carries no txg below the active one, "
                        "so there is no older pool state to test staleness against")
    for txg in older:
        ofs_meta, oroot, owhy = open_filesystem(by_txg[txg], reader)
        if ofs_meta is None:
            base_row("stale_blkptr", stale_attempted=True, txg=txg, is_current_txg=False,
                     walk_reached=False, stop_reason=owhy,
                     detail=f"txg {txg}: {owhy}")
            continue
        ofiles, _p = enumerate_files(ofs_meta, oroot, reader)
        drain_repairs(f"walking the txg-{txg} state's directory tree", txg)
        for path, objnum, fdn in ofiles:
            cur = current_map.get(path)
            differs = stale_pass = stale_fail = 0
            first = ""
            n_seen = 0
            for blkid, bp, _r in iter_l0_blkptrs(fdn, reader):
                if cap and n_seen >= cap:
                    break
                if bp is None or bp.embedded or bp.is_hole:
                    continue
                n_seen += 1
                now = (cur or {}).get("offsets", {}).get(blkid)
                if now is not None and now == bp.dvas[0].offset:
                    continue
                differs += 1
                v = verify_block(bp, geo, children)
                v.pop("raw", None)
                if v["checksum_ok"] is True:
                    stale_pass += 1
                elif v["checksum_ok"] is False:
                    stale_fail += 1
                if not first:
                    first = (
                        f"blkid {blkid}: the txg-{txg} blkptr addresses 0x{bp.dvas[0].offset:x}"
                        + (
                            f", the current state's is 0x{now:x}"
                            if now is not None
                            else " and the file does not exist in the current state at all"
                        )
                        + f"; the block there {'PASSES' if v['checksum_ok'] is True else 'fails'} "
                        "the stale blkptr's own stored fletcher4"
                    )
            base_row(
                "stale_blkptr",
                target=path, file_object=objnum, txg=txg, is_current_txg=False,
                stale_attempted=True,
                n_l0_dva_differs_from_current=differs,
                n_stale_pass_own_checksum=stale_pass,
                stale_block_passes_own_checksum=(stale_pass > 0) if differs else "",
                walk_reached=True,
                detail=(
                    f"txg {txg} vs the active txg {current_txg}: {differs} of {n_seen} L0 blkptrs "
                    f"address a different DVA than the current state"
                    + (
                        f"; {stale_pass} of those {differs} blocks PASS the stale blkptr's own "
                        f"checksum and {stale_fail} do not. A pass here means the recovered blkptr "
                        "and the bytes it addresses are both from the old state, hence mutually "
                        "consistent: checksum verification is not a freshness guarantee. "
                        + first
                        if differs
                        else "; this file's address map is unchanged between the two states, so "
                        "there is no staleness to test on it"
                    )
                ),
            )
    _close(handles)
    return {p: {str(b): d for b, d in v["digests"].items() if d}
            for p, v in current_map.items()}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--disk", action="append", required=True, help="member image (repeat, any order)")
    ap.add_argument("--survivor", type=int, required=True,
                    help="devidx this walk reports from (and, unless --allow is given, the only "
                         "member it may read)")
    ap.add_argument("--allow", type=int, action="append",
                    help="devidx that may be read (repeat). Defaults to --survivor alone; pass "
                         "the full set to run the all-members control that validates the decoder.")
    ap.add_argument("--path", required=True, help="e.g. fixtures/bigfile.bin")
    ap.add_argument("--chain-reached", type=int, action="append",
                    help="devidx that reached the target file's dnode on its OWN bytes, as "
                         "measured by this run's own single-member walks. Only labels the control "
                         "run's splice-audit rows; never affects what is read.")
    ap.add_argument("--txg", type=int,
                    help="walk this uberblock txg instead of the highest one. The ring keeps "
                         "older slots, and an older pool state can have the same block allocated "
                         "differently -- which is a measurement, not a trick.")
    ap.add_argument("--verify-l0", action="store_true",
                    help="per-blkptr checksum verification mode: walk EVERY file in the dataset, "
                         "resolve every L0 blkptr, and compare the block's computed fletcher4 "
                         "against that blkptr's OWN stored checksum. See the --verify-l0 section "
                         "header for what else this mode measures.")
    ap.add_argument("--max-blocks-per-file", type=int, default=0,
                    help="verify-l0: stop after this many checked L0 blocks per file (0 = every "
                         "block). Recorded in the row as `cap`/`blocks_capped` when it bites.")
    ap.add_argument("--control-blocks", type=int, default=8,
                    help="verify-l0: how many already-PASSING blocks to run the exclusion sweep "
                         "over as a positive control on the reconstruction path.")
    ap.add_argument("--stale-txgs", type=int, default=0,
                    help="verify-l0: how many older uberblock txgs to test for the "
                         "stale-blkptr-passes-its-own-checksum hazard, newest first. 0 (the "
                         "default) means EVERY txg the ring still carries -- the hazard only shows "
                         "up in a state old enough to predate the change, so a small window can "
                         "report a clean sweep purely because it never looked far enough back.")
    ap.add_argument("--baseline-digests",
                    help="verify-l0: JSON {path: {blkid: sha256}} from the tier this one was "
                         "byte-derived from -- the external content oracle. Omit and the "
                         "content-oracle leg is not attempted.")
    ap.add_argument("--expect-fill", action="append", default=[],
                    help="verify-l0: NAME=0xHH -- a file whose every byte a derivation script "
                         "wrote as one constant, usable as an external content oracle (repeat).")
    ap.add_argument("--no-oracle-reason", default="",
                    help="verify-l0: the reason THIS tier has no external content oracle, for the "
                         "file-summary detail sentence. The shim's own default clause says no "
                         "byte-level lineage is declared -- false for a tier whose declared lineage "
                         "was checked and REJECTED, which only the driver can know. Supply it and "
                         "the row states the real reason instead of concealing a failed check.")
    ap.add_argument("--dump-digests",
                    help="verify-l0: write {path: {blkid: sha256}} here, to serve as another "
                         "tier's baseline.")
    ap.add_argument("--configuration", default=None,
                    help="V7-MIX: configuration ID zfs:<pool_guid>/<top_guid> to select when the "
                         "--disk images hold more than one")
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)

    disks = [Path(d) for d in args.disk]
    mix: dict = {}
    if args.verify_l0:
        rows: list[dict] = []
        baseline = json.loads(Path(args.baseline_digests).read_text()) if args.baseline_digests else {}
        fills = {}
        for spec in args.expect_fill:
            name, _, val = spec.partition("=")
            fills[name] = int(val, 0)
        try:
            digests = verify_l0(
                disks, set(args.allow or ()), args.txg, args.max_blocks_per_file,
                args.control_blocks, baseline, fills, args.stale_txgs, rows,
                args.no_oracle_reason, args.configuration, mix,
            )
        except ZfsMemberSetError as e:  # V7-MIX refusal: meta only, no rows
            Path(args.out).write_text(json.dumps({"rows": [], **e.meta}, indent=1))
            return REFUSAL_EXIT
        for row in rows:
            row.setdefault("run_kind", "verify_l0")
        Path(args.out).write_text(json.dumps({"rows": rows, **mix}, indent=1))
        if args.dump_digests:
            Path(args.dump_digests).write_text(json.dumps(digests))
        return 0

    try:
        roles, geo = _member_roles(disks, args.configuration, mix)
    except ZfsMemberSetError as e:  # V7-MIX refusal: meta only, no rows
        Path(args.out).write_text(json.dumps({"geometry": None, "rows": [], **e.meta}, indent=1))
        return REFUSAL_EXIT
    if args.survivor not in roles:
        raise SystemExit(f"survivor devidx {args.survivor} not among {sorted(roles)}")
    allowed = set(args.allow) if args.allow else {args.survivor}
    rows: list[dict] = []
    reached = set(args.chain_reached or ())
    walk(args.survivor, roles, geo, args.path.strip("/").split("/"), rows, allowed, args.txg,
         reached)
    for row in rows:
        row["members_read"] = " ".join(str(x) for x in sorted(allowed))
        row["run_kind"] = (
            "control"
            if len(allowed) == geo["dcols"]
            # DEGRADED: more than one member held, but not all of them -- the config this module's
            # PQ row-reconstruction generalization actually needs to be exercised by anything other
            # than the trivial (nothing missing) all-members control. See boundary_zfs_survivor_walk.py
            # for what drives this.
            else "degraded"
            if len(allowed) > 1
            else "survivor"
            if args.txg is None
            else "survivor_txg"
        )
        row["walk_txg"] = args.txg if args.txg is not None else ""
    Path(args.out).write_text(json.dumps({"geometry": geo, "rows": rows, **mix}, indent=1))
    return 0


def eof_padding_read(reader, bp, blkid, bs, size, geo):
    """FD2E-SURVPAD: the EOF known-zero rebuild of one L0 block the survivor read refused.

    A file's last record is written whole and zero-padded past the file's end, and the padding is covered by the
    block checksum. When the block is uncompressed (psize == lsize, compression off) and the file's size is known
    from its OWN dnode bonus (``size``; never from outside the images), every 512-byte piece of a data column lying
    wholly at or past EOF is known zero (raidz.eof_known_sectors, the same rule as FD2-PADFIX on the bad-sector
    path). The row is then rebuilt by raidz.read_row_tolerant with those pieces taken as zeros, and served only if
    it has no gap and its fletcher4 equals the block pointer's. Returns (data | None, note): data is the block's
    psize bytes; note says why the rule did not apply or did not serve (None: not a tail block)."""
    if size is None:
        return None, "eof_known_zero_not_served: file size unparsed from the dnode bonus"
    if bp.embedded or bp.is_hole or not bp.dvas:
        return None, None
    eof = size - blkid * bs
    if not 0 <= eof < bp.psize:
        return None, None
    if bp.psize != bp.lsize or bp.compress != ZIO_COMPRESS_OFF:
        return None, "eof_known_zero_not_served: compressed block (the bytes past the payload are not padding)"
    if bp.checksum != ZIO_CHECKSUM_FLETCHER_4 or bp.cksum is None:
        return None, "eof_known_zero_not_served: no fletcher4 in the block pointer to verify the rebuild"
    want = tuple(bp.cksum)

    def verify(d):
        return fletcher4(bytes(d[: bp.psize])) == want

    children = {i: _VdevFile(fh, base + c_zfs.VDEV_LABEL_START_SIZE) for i, (base, fh) in reader.handles.items()}
    why = []
    for k, dva in enumerate(bp.dvas):
        rmap = bp.columns(dva, geo["ashift"], geo["dcols"], geo["nparity"])
        known = raidz.eof_known_sectors(rmap, eof, bp.psize)
        if not known:
            why.append(f"dva{k}: no data piece wholly past EOF")
            continue
        try:
            data, fail, _detail = raidz.read_row_tolerant(rmap, children, 1 << geo["ashift"], verify, None,
                                                           known_zero=known, known_zero_verify=verify)
        except (raidz.RAIDZError, OSError) as e:
            why.append(f"dva{k}: {type(e).__name__}: {e}"[:200])
            continue
        if not fail and verify(data):
            return bytes(data[: bp.psize]), f"eof_known_zero(dva{k},known_pieces={len(known)})"
        why.append(f"dva{k}: {len(fail)} gap ranges remain or the checksum rejects the rebuild")
    return None, "eof_known_zero_not_served: " + "; ".join(why)[:300]


def _merge_ranges(rs):
    """Sorted, coalesced (offset, length) ranges."""
    out = []
    for o, n in sorted((o, n) for o, n in rs if n > 0):
        if out and out[-1][0] + out[-1][1] >= o:
            out[-1] = (out[-1][0], max(out[-1][0] + out[-1][1], o + n) - out[-1][0])
        else:
            out.append((o, n))
    return out


def per_position_read(reader, bp, blkid, bs, size, geo):
    """FD2F-PERPOS: the per-position read of one L0 FILE-DATA block the survivor read refused (fd2f trees only).

    The walk reaches this block through block pointers it verified itself (the dnode and every indirect block above
    it passed their fletcher4); only this block's own data cannot be rebuilt whole, because some sector position has
    more than nparity unknown columns. Instead of one whole-block gap the block is returned per position, as the
    unreadable-sector path does (raidz.read_row_tolerant over the held members; an absent member is an absent child):

      * every byte of a held data column is returned as read;
      * every position (refined to 512-byte pieces) with at most nparity unknown columns is rebuilt from parity and
        returned, its ranges listed as rebuilt;
      * every other byte is a gap, with read_row_tolerant's reason (unknown columns vs nparity at that position);
      * with the file size from the file's OWN dnode bonus (``size``), the 512-byte data pieces wholly at or past EOF
        and the alignment padding past psize are known zeros (raidz.eof_known_sectors, the bound's known_past_eof),
        taken without a checksum to confirm them;
      * where the result has no gap the block checksum can decide, and it must match (else nothing is served).

    Only for an uncompressed block (psize == lsize, compression off): the columns of a compressed block hold the
    compressed stream, not file bytes. Metadata blocks never come here. Every DVA is tried; the one with the fewest
    gap bytes inside the file is kept. Returns (data | None, gaps [(rel_off, len, reason)], rebuilt [(rel_off, len)],
    note); data is the block's first min(psize, bs) bytes (zero in the gaps)."""
    if bp.embedded or bp.is_hole or not bp.dvas:
        return None, [], [], None
    if bp.psize != bp.lsize or bp.compress != ZIO_COMPRESS_OFF:
        return None, [], [], "per_position_not_served: compressed block (its columns are not file bytes)"
    want = tuple(bp.cksum) if (bp.checksum == ZIO_CHECKSUM_FLETCHER_4 and bp.cksum is not None) else None

    def verify(d):
        return None if want is None else fletcher4(bytes(d[: bp.psize])) == want

    n = min(bp.psize, bs)
    eof = None if size is None else size - blkid * bs
    lim = n if eof is None else max(0, min(n, eof))  # the file's bytes in this block
    base = {i: _VdevFile(fh, b + c_zfs.VDEV_LABEL_START_SIZE) for i, (b, fh) in reader.handles.items()}
    best = None
    why = []
    for k, dva in enumerate(bp.dvas):
        if dva.gang:
            why.append(f"dva{k}: gang block")
            continue
        rmap = bp.columns(dva, geo["ashift"], geo["dcols"], geo["nparity"])
        children = base
        used: set = set()
        if eof is not None and eof >= 0:
            known = raidz.eof_known_sectors(rmap, min(eof, bp.psize), None)
            if known:
                children = raidz.known_zero_children(rmap, base, known, used)
        rebuilt: list = []
        try:
            data, fail, detail = raidz.read_row_tolerant(rmap, children, 1 << geo["ashift"], verify, rebuilt)
        except (raidz.RAIDZError, OSError) as e:
            why.append(f"dva{k}: {type(e).__name__}: {e}"[:200])
            continue
        gaps = [(o, min(o + ln, n) - o, f"dva{k}: {r}") for o, ln, r in fail if o < n]
        if not gaps and verify(data) is False:
            why.append(f"dva{k}: complete, but the block checksum rejects it")
            continue
        lost = sum(max(0, min(o + ln, lim) - o) for o, ln, _r in gaps)
        rb = [(o, min(o + ln, n) - o) for o, ln in _merge_ranges(rebuilt) if o < n]
        note = (f"per_position(dva{k}{',padding_as_zero=' + str(len(used)) if used else ''}"
                f",gap_bytes={sum(g[1] for g in gaps)},rebuilt_bytes={sum(r[1] for r in rb)}): {detail or ''}")[:300]
        if best is None or lost < best[4]:
            best = (bytes(data[:n]), gaps, rb, note, lost)
    if best is None:
        return None, [], [], "per_position_not_served: " + "; ".join(why)[:300]
    return best[0], best[1], best[2], best[3]


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as e:  # noqa: BLE001 - the driver reads stderr and records the failure
        print(f"[_shim_zfs_survivor_walk] FAILED: {e}", file=sys.stderr)
        raise
