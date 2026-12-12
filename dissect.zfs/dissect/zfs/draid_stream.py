"""dRAID block reads, and a degraded (``read_partial``) reader over one file's blocks.

WHAT ``dissect.zfs.draid`` ALREADY GAVE, AND WHAT WAS MISSING. ``draid`` generates the permutation
table (seeded, self-checked against upstream's fletcher-4) and maps ONE fixed-width row of
``ndata`` single-sector columns to children. That is enough to verify placement and not enough to
read a file: a real ZFS block of ``psize`` bytes is not a run of single-sector rows. It is ONE
``raidz_row_t`` whose columns are each many sectors long, laid out column-major -- the block's first
``(q+1)`` sectors on the first data column, the next on the second, and so on -- exactly as in
RAID-Z, except that the row width is fixed and the child of each column comes from the permutation.
Reading one-sector rows in order interleaves the columns and returns every sector in the wrong
place.

This module adds three things, each a transcription of one OpenZFS function (module/zfs/
vdev_draid.c, 2.2):

  * ``draid_asize`` / ``draid_asize_to_psize`` -- ``vdev_draid_asize()`` and
    ``vdev_draid_asize_to_psize()``. A 128 KiB block on a 3d dRAID is ``ceil(32/3) = 11`` rows of
    ``groupwidth = 4`` sectors = 44 sectors = ``0x2c000``, which is the asize ``zdb`` prints.
  * ``compute_block_rows`` -- ``vdev_draid_map_alloc()`` plus ``vdev_draid_map_alloc_row()``: a
    block is one row, or TWO when it straddles the logical end of a group (the first row is cut to
    what fits, the remainder starts at the next group's first byte with that group's own
    permutation). The "wrap" case (``groupstart + groupwidth > ndisks``: the tail columns move one
    ``VDEV_DRAID_ROWHEIGHT`` further down) is implemented as the source states it, but see
    LIMITATIONS: no corpus fixture exercises it.
  * ``DraidStream.read_partial`` -- a best-effort read over one file's blocks (given as a list of
    DVA offset + psize, i.e. what the file's own L0 block pointers say), returning the same
    ``PartialRead`` contract ``RaidzStream.read_partial`` returns: always ``length`` bytes,
    zero-filled wherever unrecoverable, with every unrecoverable span localised in ``.failures``
    and every parity-reconstructed span named in ``.recovered``. Both are COLUMN-granular: a
    reconstructed row reports only the bytes that sat on its missing child, so ``length - failed -
    recovered`` is exactly the bytes read literally off a surviving child (``RaidzStream`` reports
    ``recovered`` per whole row instead).

RECONSTRUCTION IS NOT NEW ARITHMETIC. Each dRAID row is handed to ``raidz.read_row`` as a
``RaidzMap`` of the row's own columns: dRAID generates and reconstructs parity with the RAID-Z
routines over the row's columns in map order, so P (and Q) are the same functions of the same
column sequence. When the row has more columns missing than ``nparity``, ``read_partial`` does not
drop the whole row: every data column whose child is present is still read literally (the
column-granular partial credit ``RaidzStream.read_partial`` has), and only
the columns that are genuinely gone are reported.

THE DISTRIBUTED SPARE IS WHY dRAID IS NOT "ROTATION-INVARIANT" PAST ITS LIMIT. A row occupies
``groupwidth`` of the ``children``; on a healthy (never-rebuilt) pool the spare slot of each
permutation row holds nothing. So with two children missing on a draid1, every row in which one
of the two is that row's spare slot is missing only ONE column and is fully recoverable, and which
rows those are depends on WHICH two children are gone. A caller measuring this format must sweep
survivor SETS, not just survivor counts.

WHAT THIS DOES NOT DO. It does not find the file: the block list is an input. On a pool past its
redundancy limit the block pointers themselves (indirect blocks, dnode, MOS) are on the same
damaged vdev, so a caller that obtained them from a healthy copy of the pool must say so. It does
not read a rebuilt (resilvered-into-spare) pool, whose columns have moved onto the distributed
spare. And ``fletcher4`` is provided so a caller can check a reconstructed block against its own
block pointer's checksum; ``read_partial`` itself does not.

CHILD IDENTITY CHECK. ``check_child_by_checksums`` answers one question with those checksums: does a child
that no label identifies (placed by elimination) carry THIS pool's bytes? Every complete block it holds
data for must match its block pointer's fletcher-4; it reads only and serves nothing.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import BinaryIO, NamedTuple

from dissect.zfs.draid import (
    VDEV_DRAID_ROWHEIGHT,
    DraidConfig,
    get_perm,
    logical_to_physical,
    permute_id,
)
from dissect.zfs.exceptions import RAIDZError
from dissect.zfs import raidz as _raidz
from dissect.zfs.raidz import (
    EOF_KNOWN_ZERO_NOT_SERVED,
    MIN_READ_SECTOR,
    RaidzColumn,
    RaidzMap,
    _ranges_minus,
    _rejected_kinds,
    _split_rejected,
    eof_known_sectors,
    eof_unverified_note,
    known_zero_children,
    read_row,
    read_row_tolerant,
    readable_padding_nonzero,
    rebuild_verdict,
)
from dissect.zfs.stream import (
    VERDICT_CHECKSUM_VERIFIED,
    VERDICT_UNVERIFIABLE_REBUILD,
    PartialRead,
    RecoveredRange,
    UnrecoverableRange,
)

_MASK64 = (1 << 64) - 1


def draid_asize(config: DraidConfig, psize: int) -> int:
    """``vdev_draid_asize()``: allocated bytes for ``psize`` data bytes -- whole rows of
    ``groupwidth`` sectors, ``ndata`` of which carry data.
    """
    if psize <= 0:
        raise RAIDZError(f"psize must be > 0, got {psize}")
    rows = ((psize - 1) // (config.ndata << config.ashift)) + 1
    return (rows * config.groupwidth) << config.ashift


def draid_asize_to_psize(config: DraidConfig, asize: int) -> int:
    """``vdev_draid_asize_to_psize()``: the data bytes a span of ``asize`` allocated bytes holds."""
    return ((asize >> config.ashift) // config.groupwidth) * config.ndata << config.ashift


@dataclass(frozen=True)
class DraidBlockRow:
    """One ``raidz_row_t`` of a dRAID block: which slice of the block it carries, and where."""

    abd_offset: int  #: Offset of this row's data within the block's own (psize) bytes.
    data_size: int  #: Data bytes this row carries.
    io_offset: int  #: dRAID logical offset this row starts at.
    perm: int
    iteration: int
    groupstart: int
    rmap: RaidzMap  #: The row's columns, parity first, in map order -- as raidz.read_row wants.


def _alloc_row(config: DraidConfig, perms: list[list[int]], io_offset: int, abd_offset: int,
               abd_size: int) -> DraidBlockRow:
    """``vdev_draid_map_alloc_row()``."""
    ashift = config.ashift
    sector = 1 << ashift
    io_size = abd_size
    io_asize = draid_asize(config, io_size)
    group = io_offset // config.groupsz
    next_group_offset = (group + 1) * config.groupsz

    # Limit the row to what remains of this group; the caller makes a second row for the rest.
    if io_offset + io_asize > next_group_offset:
        io_size = draid_asize_to_psize(config, next_group_offset - io_offset)
        if io_size <= 0:
            raise RAIDZError(
                f"block at logical {io_offset} leaves no whole row before the group boundary at "
                f"{next_group_offset}; OpenZFS never allocates that"
            )

    physical, perm, groupstart = logical_to_physical(config, io_offset)
    base, iteration = get_perm(config, perms, perm)

    ndisks, groupwidth = config.ndisks, config.groupwidth
    wrap = groupwidth
    if groupstart + groupwidth > ndisks:
        wrap = ndisks - groupstart

    psize_sectors = io_size >> ashift
    q, r = divmod(psize_sectors, config.ndata)
    bc = 0 if r == 0 else r + config.nparity
    if bc >= groupwidth:
        raise RAIDZError(f"big-column count {bc} >= group width {groupwidth}; impossible geometry")

    columns = []
    for i in range(groupwidth):
        c = (groupstart + i) % ndisks
        if i == wrap:
            physical += VDEV_DRAID_ROWHEIGHT
        size = (q + 1) * sector if i < bc else q * sector
        columns.append(RaidzColumn(map_index=i, devidx=permute_id(config, base, iteration, c),
                                   offset=physical, size=size))
    if len({col.devidx for col in columns}) != groupwidth:
        raise RAIDZError(f"row at logical {io_offset} maps two columns onto one child: {columns}")

    return DraidBlockRow(
        abd_offset=abd_offset,
        data_size=io_size,
        io_offset=io_offset,
        perm=perm,
        iteration=iteration,
        groupstart=groupstart,
        rmap=RaidzMap(dcols=groupwidth, nparity=config.nparity, columns=columns),
    )


def compute_block_rows(config: DraidConfig, logical_offset: int, psize: int,
                       perms: list[list[int]] | None = None) -> list[DraidBlockRow]:
    """``vdev_draid_map_alloc()``: the one or two rows a block of ``psize`` bytes at
    ``logical_offset`` (its DVA offset) occupies.
    """
    sector = 1 << config.ashift
    if psize <= 0 or psize % sector:
        raise RAIDZError(f"psize {psize} must be a positive multiple of the sector size {sector}")
    row_stride = config.groupwidth * sector
    if logical_offset % row_stride:
        raise RAIDZError(
            f"logical offset {logical_offset} does not start a dRAID row (rows begin every "
            f"{row_stride} bytes); a DVA that is not so aligned is not a dRAID block pointer"
        )
    if perms is None:
        perms = config.perms()

    first = _alloc_row(config, perms, logical_offset, 0, psize)
    rows = [first]
    if first.data_size < psize:
        io_offset = logical_offset + draid_asize(config, first.data_size)
        second = _alloc_row(config, perms, io_offset, first.data_size, psize - first.data_size)
        if second.data_size != psize - first.data_size:
            raise RAIDZError(f"block at logical {logical_offset} spans more than two groups")
        rows.append(second)
    return rows


def fletcher4(data: bytes) -> tuple[int, int, int, int]:
    """``fletcher_4_native()``: the four 64-bit accumulators ZFS stores as a block's checksum
    (what ``zdb`` prints as ``cksum=a:b:c:d``). Pure Python; about 10 ms per 128 KiB block.
    """
    if len(data) % 4:
        raise RAIDZError(f"fletcher-4 input must be a multiple of 4 bytes, got {len(data)}")
    a = b = c = d = 0
    for w in memoryview(data).cast("I"):
        a += w
        b += a
        c += b
        d += c
    return a & _MASK64, b & _MASK64, c & _MASK64, d & _MASK64


class DraidBlock(NamedTuple):
    """One L0 block of the file: where its block pointer says it is, and how big it is."""

    dva_offset: int
    psize: int


def _read_exact(fh: BinaryIO, offset: int, size: int) -> bytes:
    fh.seek(offset)
    data = fh.read(size)
    if len(data) != size:
        raise RAIDZError(f"short read at {offset}: wanted {size}, got {len(data)}")
    return data


class DraidStream:
    """A file on a dRAID vdev, as the concatenation of its L0 blocks, read best-effort.

    Args:
        config: The vdev's geometry (from its label -- see ``dissect.zfs.vdev.DraidInfo``).
        children: devidx -> a seekable reader over that child's vdev-physical address space (i.e.
            starting after the 4 MiB ``VDEV_LABEL_START_SIZE`` reserve), or ``None``/absent for a
            child that is missing.
        blocks: The file's L0 blocks, in file order. Each block contributes ``psize`` bytes; the
            file's logical size is their sum (a caller with a shorter real file size trims).
        perms: A pre-generated permutation table, to avoid regenerating it per stream.
        eof_known_zero: Optional, one entry per block: ``None``, or ``(eof, verify)`` or
            ``(eof, verify, unverified_ok)`` for an UNCOMPRESSED, unencrypted block (``lsize == psize``)
            -- ``eof`` the file's end as an offset into the block's psize bytes (``file_size - file
            offset of the block``), ``verify`` the block checksum predicate
            (``raidz.make_blkptr_verifier``) or ``None``, ``unverified_ok`` (default False) True only
            where the caller knows the block to be unencrypted: otherwise only a rebuild the block
            checksum verifies is served. See
            :meth:`read_block_partial`. ``None`` (the default) or an all-``None`` list: behaviour
            byte-identical to the stream without this argument.
    """

    def __init__(self, config: DraidConfig, children: dict[int, BinaryIO | None],
                 blocks: list[DraidBlock], perms: list[list[int]] | None = None,
                 eof_known_zero: list[tuple[int, object] | None] | None = None):
        self.config = config
        self.children = {k: v for k, v in children.items() if v is not None}
        self.blocks = [DraidBlock(*b) for b in blocks]
        self.perms = perms if perms is not None else config.perms()
        self._starts = []
        pos = 0
        for blk in self.blocks:
            self._starts.append(pos)
            pos += blk.psize
        self.size = pos
        # Validate every block's geometry eagerly: a bad block pointer is a caller error, not a
        # degraded-read outcome, and should not surface as a "failure" range.
        self._rows = [compute_block_rows(config, b.dva_offset, b.psize, self.perms) for b in self.blocks]
        if eof_known_zero is not None and len(eof_known_zero) != len(self.blocks):
            raise ValueError(f"eof_known_zero has {len(eof_known_zero)} entries for {len(self.blocks)} blocks")
        self.eof_known_zero = eof_known_zero

    def block_rows(self, index: int) -> list[DraidBlockRow]:
        return self._rows[index]

    def read_block_partial(self, index: int) -> PartialRead:
        """Block ``index``'s ``psize`` bytes, offsets relative to the block's first byte.

        With an ``eof_known_zero`` entry for this block and gaps in the result, the block is read
        again with the zero padding past the file's EOF taken as known (``raidz.read_row_tolerant``'s
        ``known_zero``, from ``raidz.eof_known_sectors`` per row; never a piece that straddles EOF).
        That second read is served if every row of it is gap-free AND the block checksum verifies
        the whole block; or, when gaps remain (so the block checksum cannot decide), if nothing in it
        was rejected and every readable padding piece reads as zero, with each row's own parity
        verdict (:data:`raidz.SERVE_UNVERIFIED_EOF_PADDING`); otherwise the first result is returned, with
        ``[eof_known_zero_not_served: <why>]`` appended to the reason of each gap the mask would
        have closed (see :meth:`_read_block_eof_known_zero`).
        """
        res = self._read_block_partial(index)
        if self.eof_known_zero is None or self.eof_known_zero[index] is None or not res.failures:
            return res
        return self._read_block_eof_known_zero(index, res)

    def _read_block_eof_known_zero(self, index: int, first: PartialRead) -> PartialRead:
        """The EOF known-zero re-read of block ``index`` (see :meth:`read_block_partial`)."""
        entry = self.eof_known_zero[index]
        eof, verify = entry[0], entry[1]
        unverified_ok = entry[2] if len(entry) > 2 else False
        blk = self.blocks[index]
        sector = 1 << self.config.ashift
        buf = bytearray(blk.psize)
        used: set = set()
        fails: list[tuple[int, int, str]] = []
        rebuilt: list[tuple[int, int, str]] = []
        for row in self._rows[index]:
            known = eof_known_sectors(row.rmap, eof - row.abd_offset, row.data_size, MIN_READ_SECTOR)
            children = known_zero_children(row.rmap, self.children, known, used) if known else self.children
            served: list[tuple[int, int]] = []
            data, row_fail, detail = read_row_tolerant(row.rmap, children, sector, None, served)
            n = row.data_size
            buf[row.abd_offset: row.abd_offset + n] = data[:n]
            for rel, rlen, _why in row_fail:
                lo, hi = max(0, rel), min(rel + rlen, n)
                if hi > lo:
                    fails.append((row.abd_offset + lo, hi - lo, _why))
            where = (f"block {index} (DVA {blk.dva_offset:#x}) row at logical {row.io_offset:#x} "
                     f"perm {row.perm}")
            for rel, rlen in served:
                lo, hi = max(0, rel), min(rel + rlen, n)
                if hi > lo:
                    rebuilt.append((row.abd_offset + lo, hi - lo, f"{where}: {detail}"))
        if not used:
            return first
        rejected, unsolved = _split_rejected(fails)
        closable = _ranges_minus([(f.offset, f.length) for f in first.failures], unsolved)
        if not closable:
            return first
        if unsolved and not rejected and _raidz.SERVE_UNVERIFIED_EOF_PADDING and unverified_ok:
            # other bytes of the block stay lost, so the block checksum cannot decide: serve the rows read
            # with the padding as zeros, each with its own parity verdict, if every READABLE padding piece of
            # the block reads as zero (raidz.read_row_tolerant step 4)
            nonzero = sum(
                readable_padding_nonzero(
                    row.rmap, self.children,
                    eof_known_sectors(row.rmap, eof - row.abd_offset, row.data_size, MIN_READ_SECTOR))
                for row in self._rows[index])
            if not nonzero:
                note = eof_unverified_note(len(used), sum(n for _o, n, _w in unsolved))
                return PartialRead(
                    bytes(buf),
                    [UnrecoverableRange(o, n, w) for o, n, w in fails],
                    [RecoveredRange(o, n, f"{d}; {note}", rebuild_verdict(d)) for o, n, d in rebuilt],
                )
            why = f"{nonzero} readable padding pieces of the block are not zero"
        elif unsolved:
            why = (f"{sum(n for _o, n, _w in unsolved)} bytes stay gaps even with the padding taken as zeros, "
                   "so the block checksum cannot decide")
        elif rejected:
            why = f"the rebuild that takes the padding as zeros is rejected ({_rejected_kinds(rejected)})"
        elif verify is None:
            why = "no block checksum to verify the rebuild that takes the padding as zeros"
        else:
            ok = verify(bytes(buf))
            if ok:
                note = (f"EOF zero padding: {len(used)} unreadable {MIN_READ_SECTOR}-byte pieces wholly past the "
                        "file's EOF taken as known zeros; block checksum verified")
                # the block checksum verified the whole block, so every rebuilt range in it is checksum verified
                return PartialRead(
                    bytes(buf),
                    [],
                    [RecoveredRange(o, n, f"{d}; {note}", VERDICT_CHECKSUM_VERIFIED) for o, n, d in rebuilt],
                )
            why = ("the block checksum cannot decide (algorithm unknown)" if ok is None else
                   "the block checksum rejects the rebuild that takes the padding as zeros")
        marked = []
        for f in first.failures:
            if any(o < f.offset + f.length and f.offset < o + n for o, n in closable):
                f = UnrecoverableRange(f.offset, f.length, f"{f.reason} [{EOF_KNOWN_ZERO_NOT_SERVED}: {why}]")
            marked.append(f)
        return PartialRead(first.data, marked, first.recovered)

    def _read_block_partial(self, index: int) -> PartialRead:
        """Block ``index`` read without the EOF known-zero mask (the reader without that mask)."""
        blk = self.blocks[index]
        buf = bytearray(blk.psize)
        failures: list[UnrecoverableRange] = []
        recovered: list[RecoveredRange] = []
        for row in self._rows[index]:
            rmap = row.rmap
            where = (f"block {index} (DVA {blk.dva_offset:#x}) row at logical {row.io_offset:#x} "
                     f"perm {row.perm}")
            missing = sorted(c.devidx for c in rmap.columns if c.devidx not in self.children)
            missing_data = [c.devidx for c in rmap.data_columns if c.devidx not in self.children]
            try:
                data = read_row(rmap, self.children)
                if len(data) < row.data_size:
                    raise RAIDZError(f"row returned {len(data)} bytes, wanted {row.data_size}")
                buf[row.abd_offset: row.abd_offset + row.data_size] = data[: row.data_size]
                # Column-granular provenance: only the spans that sat on a missing child were
                # reconstructed; the rest of the row was read literally off its own child.
                pos = row.abd_offset
                for col in rmap.data_columns:
                    take = min(col.size, row.abd_offset + row.data_size - pos)
                    if take > 0 and col.devidx in missing_data:
                        recovered.append(RecoveredRange(
                            pos, take,
                            f"{where}: data column on child {col.devidx} reconstructed from parity "
                            f"(missing children {missing})",
                            VERDICT_UNVERIFIABLE_REBUILD))  # read_row rebuilds from one parity, no cross-check
                    pos += take
                continue
            except (RAIDZError, OSError) as exc:
                reason = str(exc)

            # Sector-granular: a present child that fails to READ is not "missing" to
            # read_row, so one unreadable sector on one column used to fail the whole column here
            # although parity covers it. raidz.read_row_tolerant probes each column, rebuilds
            # around the unreadable ones, and past nparity solves every sector position (and
            # 512-byte piece) from the columns readable THERE, returning the readable data columns'
            # literal bytes where a position is unsolvable. A data byte fails iff its own column is
            # unreadable over its piece and more than nparity of the row's columns are unreadable
            # over that same piece. (Missing children are still missing: with no read error the
            # outcome is the old column-granular partial credit, byte for byte.)
            data, row_fail, detail = read_row_tolerant(rmap, self.children, 1 << self.config.ashift)
            n = row.data_size
            buf[row.abd_offset: row.abd_offset + n] = data[:n]
            fails = []
            for rel, rlen, why in row_fail:
                lo, hi = max(0, rel), min(rel + rlen, n)
                if hi > lo:
                    fails.append((lo, hi))
                    failures.append(UnrecoverableRange(
                        row.abd_offset + lo, hi - lo,
                        f"{where}: {why} (missing children {missing}, nparity {rmap.nparity}; "
                        f"whole-row read: {reason})"))
            # Provenance, column-granular as above: the served bytes of every data column whose
            # child is missing or did not read whole were reconstructed (or, past the limit at a
            # position, are absent from this list because they are in ``failures``).
            pos = 0
            for col in rmap.data_columns:
                take = min(col.size, n - pos)
                if take <= 0:
                    break
                fh = self.children.get(col.devidx)
                unavailable = fh is None
                if not unavailable:
                    try:
                        _read_exact(fh, col.offset, take)
                    except (RAIDZError, OSError):
                        unavailable = True
                if unavailable:
                    cur = pos
                    for lo, hi in sorted(fails):
                        if hi <= cur or lo >= pos + take:
                            continue
                        if lo > cur:
                            recovered.append(RecoveredRange(
                                row.abd_offset + cur, lo - cur,
                                f"{where}: data column on child {col.devidx} rebuilt around unreadable "
                                f"sectors ({detail})", rebuild_verdict(detail)))
                        cur = max(cur, hi)
                    if cur < pos + take:
                        recovered.append(RecoveredRange(
                            row.abd_offset + cur, pos + take - cur,
                            f"{where}: data column on child {col.devidx} rebuilt around unreadable "
                            f"sectors ({detail})", rebuild_verdict(detail)))
                pos += take
        return PartialRead(bytes(buf), failures, recovered)

    def read_partial(self, offset: int, length: int) -> PartialRead:
        """Best-effort read of ``[offset, offset + length)`` of the file (clipped to its size)."""
        if length <= 0 or offset >= self.size:
            return PartialRead(b"", [], [])
        length = min(length, self.size - offset)
        end = offset + length
        buf = bytearray(length)
        failures: list[UnrecoverableRange] = []
        recovered: list[RecoveredRange] = []

        for index, blk in enumerate(self.blocks):
            bstart = self._starts[index]
            bend = bstart + blk.psize
            if bend <= offset or bstart >= end:
                continue
            res = self.read_block_partial(index)
            lo, hi = max(offset, bstart), min(end, bend)
            buf[lo - offset: hi - offset] = res.data[lo - bstart: hi - bstart]
            for f in res.failures:
                a, b = max(lo, bstart + f.offset), min(hi, bstart + f.offset + f.length)
                if b > a:
                    failures.append(UnrecoverableRange(a, b - a, f.reason))
            for r in res.recovered:
                a, b = max(lo, bstart + r.offset), min(hi, bstart + r.offset + r.length)
                if b > a:
                    recovered.append(RecoveredRange(a, b - a, r.detail, r.verdict))
        return PartialRead(bytes(buf), failures, recovered)


# ---------------------------------------------------------------------------------------------------
# Child identity check: is a child that nothing identifies really this vdev's child? Ask the block checksums.
#
# A member whose vdev labels are all unreadable carries no identity. A caller may still place it into
# the one child slot no labelled member claims ("placement by elimination"), but the placement is a
# guess: a disk of ANOTHER pool with its labels gone fits the free slot just as well, and read_partial
# then serves its bytes as this file's (the evaluation's elimination_trap case: 22,599,057 foreign bytes, verdict
# "normal", 0 of 512 blocks matching their own fletcher-4). The block pointers' checksums are the one
# piece of evidence that ties a column's bytes to THIS pool's blocks, so the placement is accepted only
# when they confirm it.


def _data_bytes_on_child(row: DraidBlockRow, child: int) -> int:
    """How many of the row's data bytes sit on ``child`` (the same column walk as read_block_partial)."""
    n, pos = 0, 0
    for col in row.rmap.data_columns:
        take = min(col.size, row.data_size - pos)
        if take <= 0:
            break
        if col.devidx == child:
            n += take
        pos += take
    return n


@dataclass
class ChildChecksumCheck:
    """The block-checksum evidence for one child, over the blocks of one :class:`DraidStream`.

    ``contributed``: blocks in which ``child`` holds at least one data byte (a block where it holds
    only parity or is the spare reads nothing off it on a full read, so it says nothing either way).
    Of those, ``checked`` read back with no failure and have a checksum to compare against; each is
    ``verified`` (fletcher-4 equal) or ``failed``. ``unchecked`` = contributed - checked.

    ``verdict``: ``"failed"`` if ANY checked block fails, else ``"verified"`` if at least one passes,
    else ``"unverifiable"``. One failing block is enough: a genuine child of an intact pool makes every
    complete block it carries data for match its pointer.
    """

    child: int
    n_blocks: int
    contributed: int
    checked: int
    verified: int
    failed: int
    failed_blocks: list[int]

    @property
    def unchecked(self) -> int:
        return self.contributed - self.checked

    @property
    def verdict(self) -> str:
        if self.failed:
            return "failed"
        if self.verified:
            return "verified"
        return "unverifiable"

    def as_dict(self, max_blocks: int = 64) -> dict:
        return {
            "child": self.child, "n_blocks": self.n_blocks, "contributed": self.contributed,
            "checked": self.checked, "verified": self.verified, "failed": self.failed,
            "unchecked": self.unchecked, "verdict": self.verdict,
            "failed_blocks_first": self.failed_blocks[:max_blocks],
        }


def check_child_by_checksums(stream: DraidStream, child: int,
                             checksums: list[tuple[int, int, int, int] | None]) -> ChildChecksumCheck:
    """Check every block of ``stream`` that ``child`` carries data for against its own checksum.

    ``checksums[i]`` is block ``i``'s fletcher-4 (the four words its block pointer records), or ``None``
    when the caller has none. Only blocks that ``read_block_partial`` returns with NO failure are
    checked: a block with a hole cannot match, and its mismatch would not be the child's doing.
    Reads only; ``stream`` is not changed.
    """
    if len(checksums) != len(stream.blocks):
        raise ValueError(f"{len(checksums)} checksums for {len(stream.blocks)} blocks")
    contributed = checked = verified = failed = 0
    failed_blocks: list[int] = []
    for i in range(len(stream.blocks)):
        if not any(_data_bytes_on_child(row, child) for row in stream.block_rows(i)):
            continue
        contributed += 1
        want = checksums[i]
        if want is None or stream.blocks[i].psize % 4:
            continue
        res = stream.read_block_partial(i)
        if res.failures:
            continue
        checked += 1
        if tuple(fletcher4(res.data)) == tuple(int(w) for w in want):
            verified += 1
        else:
            failed += 1
            failed_blocks.append(i)
    return ChildChecksumCheck(child, len(stream.blocks), contributed, checked, verified, failed, failed_blocks)
