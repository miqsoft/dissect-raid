# References:
# - dissect/volume/raid/stream.py's RAID456Stream (dissect.volume, a sibling package in this same
#   codebase family) for the general shape adopted here: a dissect.util.stream.AlignedStream
#   subclass that dispatches each aligned chunk to an existing row/stripe-level read primitive.
#   RAID456Stream can do this with a single, FIXED stripe_size for the whole vdev's lifetime,
#   because traditional RAID4/5/6 striping is a static function of (offset, stripe_size) alone.
# - dissect/zfs/raidz.py (compute_row_map, read_row) -- the existing single-row primitive this
#   module chains. See that module's docstring for why RAIDZ does NOT have a RAID456Stream-style
#   static stripe function: real RAIDZ uses "dynamic-stripe-width" rows, where each row's column
#   layout depends on the *actual size of that specific ZIO/block*, and in real ZFS every row IS
#   exactly one ZFS block -- the vdev-raidz layer never independently decides row boundaries.
#
# The real gap this module fills, and the assumption it necessarily makes to fill it:
#
# There is no such thing as a filesystem-independent, purely-geometric "RAIDZ flat address space
# reader" the way RAID456Stream is a purely-geometric RAID5 reader. Two identical byte offsets in
# a RAIDZ vdev's DVA-style address space map to physically DIFFERENT disks/roles depending on
# what size the block starting there was -- because the column-rotation start disk `f = b % dcols`
# and the per-column chunk sizes both depend on that row's OWN size (not just its start offset).
# Concretely (worked out empirically while building this module, see the stream tests for the
# actual vectors): splitting a single real 9-sector RAIDZ1 row into two independent
# compute_row_map calls of 3 and 6 sectors does NOT reproduce the original row's physical layout
# byte-for-byte -- devidx 3 is a *data* column (map_index 3) in the single 9-sector row, but
# becomes the *parity* column (map_index 0) in the second 6-sector sub-row. A generic multi-row
# reader therefore cannot arbitrarily re-chunk a real row's bytes and expect correct output.
#
# What DOES chain correctly (also verified empirically, see tests below, AND against the real
# multi-record "clean_bigfile" corpus fixture, see tests/test_raidz_real_corpus.py) is a sequence
# of *independent, same-size* rows read back-to-back, where each row's DVA offset is the previous
# row's DVA offset plus the previous row's ALLOCATOR-PADDED asize, computed by
# raidz.compute_row_asize() -- NOT simply the sum of that row's own column sizes (a first attempt
# at this module used exactly that naive sum, which is real OpenZFS vdev_raidz_psize_to_asize()'s
# own intermediate `asize` value BEFORE its final `roundup(asize, nparity + 1) << ashift` step --
# see compute_row_asize()'s docstring for the exact source and for how a real-corpus multi-row
# check caught this: every row after the first landed exactly nparity sectors further out than
# the naive sum predicted, silently, for the corpus's whole 512-record real file, with no error
# at all -- read_row happily "succeeded" against whatever real bytes were sitting at the wrong,
# drifted offset). This module models one specific, common, and useful case: a RAIDZ vdev written
# as a sequence of same-sized rows (e.g. every real ZFS block using one fixed recordsize) starting
# at DVA offset 0 -- e.g. one large, contiguously-allocated file on a freshly-provisioned pool. It
# does NOT (and, without external per-block DVA/size metadata such as a real block-pointer tree,
# cannot) correctly model a RAIDZ vdev whose real rows have varying sizes, or whose blocks were
# allocated out of order / with intervening free-space gaps. Callers with real per-block (offset,
# size) pairs (e.g. from ZFS block pointers) should call raidz.compute_row_map/read_row directly
# per block instead of this class -- this class is for the "I just want to read N bytes starting
# at some offset, treating the vdev as one big fixed-block-size flat address space" case, which is
# the closest RAIDZ analog to what RAID456Stream provides for RAID4/5/6, and the maximum a
# purely-geometric reader can promise without lying about doing more than that.
"""A multi-row, byte-range-oriented reader over a RAIDZ vdev's flat address space.

See the module header above for the real "dynamic-stripe-width" subtlety this had to resolve to
be correct at all, and exactly what assumption (fixed per-row size, contiguous allocation from DVA
offset 0) it makes as a result.
"""

from __future__ import annotations

import warnings
from typing import BinaryIO, NamedTuple

from dissect.util.stream import AlignedStream

from dissect.zfs.exceptions import RAIDZError
from dissect.zfs.raidz import (
    PARITY_INCONSISTENT,
    VERDICT_CHECKSUM_VERIFIED,
    VERDICT_CROSS_CHECK_AGREES,
    VERDICT_UNVERIFIABLE_REBUILD,
    VERDICT_UNVERIFIED_COPY,
    VERDICTS,
    compute_row_asize,
    compute_row_map,
    read_row,
    read_row_tolerant,
    rebuild_verdict,
)

__all__ = [
    "VERDICTS",
    "VERDICT_CHECKSUM_VERIFIED",
    "VERDICT_CROSS_CHECK_AGREES",
    "VERDICT_UNVERIFIABLE_REBUILD",
    "VERDICT_UNVERIFIED_COPY",
    "PartialRead",
    "RaidzStream",
    "RecoveredRange",
    "UnrecoverableRange",
]


class UnrecoverableRange(NamedTuple):
    """A byte range within a :meth:`RaidzStream.read_partial` request that could not be reconstructed.

    ``offset``/``length`` are absolute stream offsets (i.e. directly comparable to the ``offset``
    passed to ``read_partial``, not relative to it). ``reason`` is a description of why this
    specific span failed.

    Granularity: per-row when the whole row's own map computation itself failed (no row map means
    no column-level fallback is possible either); per-COLUMN when the row's map was known but
    ``read_row``'s own reconstruction failed row-wide --
    in that case each still-unreadable data column of the row gets its own, separately-sized span
    (via ``raidz.read_row_partial``), rather than the whole row being reported as one unrecoverable
    unit even though some of its columns were directly, trivially readable. A row can therefore
    contribute *multiple* ``UnrecoverableRange`` entries (one per still-missing column) alongside
    real bytes written into ``.data`` for the columns that WERE readable.
    """

    offset: int
    length: int
    reason: str


class _RecoveredRangeBase(NamedTuple):
    offset: int
    length: int
    detail: str
    verdict: str


class RecoveredRange(_RecoveredRangeBase):
    """A byte range within a :meth:`RaidzStream.read_partial` request that came back correct but
    required parity reconstruction, because at least one data or parity column of that row's
    child vdev was missing (``children.get(devidx) is None``).

    ``offset``/``length`` are absolute stream offsets, same convention as :class:`UnrecoverableRange`.
    Granularity is per-row (there is no sub-row read primitive to do better with for the
    successful-reconstruction case -- unlike the column-granular fallback ``UnrecoverableRange``
    can now report, see that class's docstring). A range NOT recorded here (and not in
    ``.failures``) was a plain, fully-present-column row OR a column read directly without
    reconstruction via the beyond-nparity column-level fallback -- the common "normal" case, and
    the fallback's directly-read columns, are both deliberately not enumerated here, to avoid this
    list growing as large as the read itself and because neither required reconstruction.

    ``verdict`` says how far the served bytes could be checked and is never empty: one of
    :data:`VERDICTS`. At the vdev layer a rebuilt row has no block checksum to check it, so it is
    ``"parity cross-check agrees"`` where every rebuilt sector position was rebuilt from two parities
    that agree, and ``"unverifiable rebuild"`` otherwise (see :func:`~dissect.zfs.raidz.rebuild_verdict`).
    ``detail`` is the free-text provenance. Constructing a range with any other verdict raises
    ``ValueError``.
    """

    __slots__ = ()

    def __new__(cls, offset: int, length: int, detail: str, verdict: str) -> RecoveredRange:
        if verdict not in VERDICTS:
            raise ValueError(f"RecoveredRange verdict must be one of {sorted(VERDICTS)}, got {verdict!r}")
        return super().__new__(cls, offset, length, detail, verdict)


class PartialRead(NamedTuple):
    """Result of :meth:`RaidzStream.read_partial`.

    ``data`` is always exactly the requested ``length`` bytes: real, byte-exact content wherever
    recoverable, zero-fill placeholder wherever not. ``failures`` lists every unrecoverable
    sub-range, so a caller can tell which parts of ``data`` are real and which are placeholder.
    ``recovered`` lists every row that required parity reconstruction to come back correct.
    """

    data: bytes
    failures: list[UnrecoverableRange]
    recovered: list[RecoveredRange]

    @property
    def outcome(self) -> str:
        """The read-level outcome: "normal" (no failures, no reconstruction), "recovered" (fully recovered, but at least
        one row was parity-reconstructed), or "partial" (some bytes unrecoverable -- see ``.failures``).
        """
        if self.failures:
            return "partial"
        if self.recovered:
            return "recovered"
        return "normal"

    @property
    def verdict(self) -> str:
        """Deprecated alias of :attr:`outcome`; emits a :class:`DeprecationWarning`. This is the read-level
        outcome, NOT the per-range ``verdict`` of a :class:`RecoveredRange`.
        """
        warnings.warn(
            "PartialRead.verdict is deprecated (it is the read-level outcome, not a range verdict); use .outcome",
            DeprecationWarning,
            stacklevel=2,
        )
        return self.outcome

    def summary(self) -> str:
        total = len(self.data)
        reconstructed = sum(r.length for r in self.recovered)
        failed = sum(f.length for f in self.failures)
        return f"{total} bytes: {total - reconstructed - failed} direct, {reconstructed} reconstructed, {failed} unrecoverable"


def mark_unrecoverable(
    data: bytes, failures: list[UnrecoverableRange], data_start_offset: int = 0, pattern: bytes = b"BADSECT!"
) -> bytes:
    """Overwrite every ``UnrecoverableRange``'s span in ``data`` with a tiled copy of ``pattern``,
    so a persisted partial-recovery artifact visibly signals "reconstructed and unsafe" instead of
    reading as authentic zero-fill content. Pure post-processing over an already-produced
    ``PartialRead.data`` buffer -- does not change ``read_partial``'s own return contract.

    ``failures[i].offset`` is an ABSOLUTE stream offset (the same convention ``read_partial``'s own
    ``offset`` argument uses -- see :class:`UnrecoverableRange`), not necessarily 0-relative to
    ``data`` itself: pass ``data_start_offset`` (the ``offset`` originally passed to
    ``read_partial``) so this can correctly locate each failure's span within ``data``'s own
    0-relative indexing.
    """
    buf = bytearray(data)
    for f in failures:
        rel = f.offset - data_start_offset
        tile = (pattern * (f.length // len(pattern) + 1))[: f.length]
        buf[rel : rel + f.length] = tile
    return bytes(buf)


class RaidzStream(AlignedStream):
    """Reads an arbitrary ``[offset, offset + length)`` byte range of a RAIDZ vdev's flat,
    fixed-row-size logical address space, transparently chaining as many rows as needed (see
    module header for why "fixed-row-size" is a necessary, explicit assumption here, not an
    implementation shortcut) and delegating each row's actual reconstruction to
    ``raidz.read_row``.

    Args:
        ndisks: Total number of child vdevs (disks) in this RAIDZ vdev (``dcols`` in raidz.py).
        nparity: 1 (RAIDZ1), 2 (RAIDZ2) or 3 (RAIDZ3).
        ashift: The vdev's ashift (sector size = ``1 << ashift``).
        children: Maps devidx -> an open, readable, seekable file-like object for that child
            vdev, OR omits (or maps to ``None`` for) any child that's missing/dead -- same
            convention as ``raidz.read_row``'s ``children`` argument. This dict is read live on
            every row read (not copied at construction time), so a caller can mutate it in place
            to model a disk going away mid-read.
        row_size: The fixed size, in DATA bytes (excludes parity), of every row -- must be a
            multiple of the sector size and would, in a real pool, correspond to the on-disk
            block size (e.g. ZFS's recordsize) blocks were actually written with. Every row is
            assumed to be exactly this size; see module header for why a real RAIDZ vdev with
            varying real block sizes cannot be modeled this way without external per-block
            metadata.
        size: Optional total logical size of the stream, in bytes, forwarded to
            ``AlignedStream`` for bounds-checked ``seek``/``read``. ``None`` (the default) means
            unknown/unbounded -- reads are only limited by whatever ``length`` the caller passes.

    Raises:
        RAIDZError: At construction time, for invalid nparity/row_size/ndisks combinations
            (mirrors ``raidz.compute_row_map``'s own validation, run eagerly here against
            ``row_size`` so a bad geometry fails immediately rather than on first read).
    """

    def __init__(
        self,
        ndisks: int,
        nparity: int,
        ashift: int,
        children: dict[int, BinaryIO],
        row_size: int,
        size: int | None = None,
    ):
        self.ndisks = ndisks
        self.nparity = nparity
        self.ashift = ashift
        self.children = children
        self.row_size = row_size

        # Eagerly validate the geometry/row_size combination by computing one row map at offset
        # 0 -- this is also how _row_asize (the fixed per-row physical-footprint advance, see
        # module header) is derived, so the validation isn't extra work, just reused for its
        # side effect too.
        self._row_asize = self._compute_row_asize(row_size)

        super().__init__(size=size, align=row_size)

    def _compute_row_asize(self, row_size: int) -> int:
        """The real, allocator-padded physical footprint (in bytes) of one full-size row --
        constant across every row for a fixed ``row_size``, since ``compute_row_asize`` depends
        only on ``(row_size, ashift, ndisks, nparity)``, never on the row's starting
        offset/rotation. This is the amount by which consecutive same-size rows' DVA offsets
        must differ for them to tile the vdev's physical address space the way real ZFS's
        allocator actually does -- see module header and ``raidz.compute_row_asize``'s docstring
        for why this is NOT the same as ``sum(col.size for col in compute_row_map(...).columns)``
        (that sum is this value's own pre-rounding intermediate, not the real answer) -- a real
        gap this class had until a real multi-row corpus check caught it.
        """
        return compute_row_asize(row_size, self.ashift, self.ndisks, self.nparity)

    def _dva_offset_for_row(self, row_index: int) -> int:
        """The DVA-style offset (see ``compute_row_map``) row ``row_index`` (0-based, counting
        full ``row_size``-sized rows from the start of the vdev's address space) starts at,
        assuming every prior row was also a full ``row_size`` row allocated contiguously from
        DVA offset 0 (see module header for this assumption's scope).
        """
        return row_index * self._row_asize

    def _read(self, offset: int, length: int) -> bytes:
        """Read ``[offset, offset + length)`` of this stream's flat logical address space,
        chaining however many ``row_size``-sized rows are needed and trimming the first/last
        row's contribution to the requested range -- deliberately NOT assuming ``offset``/
        ``length`` are themselves row-aligned (``AlignedStream`` only guarantees that when
        ``size`` is known; this stays correct either way).

        Raises:
            RAIDZError: If any single row within the requested range is unrecoverable (too many
                columns missing for this vdev's nparity, or a genuinely short/broken read on a
                surviving column) -- re-raised with the specific row's index and byte range
                attached, per this project's "loud, specific failure" convention (see raidz.py).
                A row that itself needs no reconstruction at all is unaffected by any *other*
                row's failure: rows are read and can fail independently.
        """
        if length <= 0:
            return b""

        row_size = self.row_size
        start_row = offset // row_size
        # -1 to make this the index of the last row touched (exclusive end -> inclusive last row).
        last_row = (offset + length - 1) // row_size

        chunks = []
        for row_index in range(start_row, last_row + 1):
            row_start = row_index * row_size
            row_end = row_start + row_size
            dva_offset = self._dva_offset_for_row(row_index)

            try:
                rmap = compute_row_map(
                    offset=dva_offset, size=row_size, ashift=self.ashift, dcols=self.ndisks, nparity=self.nparity
                )
                row_bytes = read_row(rmap, self.children)
            except RAIDZError as exc:
                raise RAIDZError(
                    f"Row {row_index} (logical offset [{row_start}, {row_end}), vdev DVA offset "
                    f"{dva_offset}) unreadable: {exc}"
                ) from exc

            slice_start = max(offset, row_start) - row_start
            slice_end = min(offset + length, row_end) - row_start
            chunks.append(row_bytes[slice_start:slice_end])

        return b"".join(chunks)

    def read_partial(self, offset: int, length: int) -> PartialRead:
        """Best-effort read of ``[offset, offset + length)``, tolerating per-row reconstruction failures.

        Mirrors ``dissect.volume.raid.stream.RAID456Stream.read_partial`` (that package's sibling
        fix for the same bug class): unlike ``_read`` above, a row that raises does not discard
        every byte already decoded for other rows in the same call. Instead, this method walks one
        row at a time, writes each successfully-reconstructed row's bytes directly into a
        pre-allocated, zero-filled buffer, and on a per-row failure records an
        :class:`UnrecoverableRange` and continues to the next row -- so a caller reading across a
        good -> bad -> good span of rows gets the good bytes back, with the bad span specifically
        and precisely localized, instead of the whole call failing.

        This method always returns exactly ``length`` bytes: real, byte-exact reconstructed content
        wherever a row was recoverable, and zero-fill placeholder wherever it was not -- with every
        unrecoverable sub-range separately localized in ``.failures`` (as absolute offsets into the
        *stream*, i.e. directly comparable to ``offset``).

        .. important:: **Present-but-``OSError``-raising children and bad sectors on several
            disks.** When ``read_row`` fails, the row goes through
            ``raidz.read_row_tolerant``: every column is probed, a child whose read fails is
            treated as unavailable for this row and the row is reconstructed around it; if the row
            is still beyond ``nparity`` as a whole, it is solved sector by sector, so bad sectors on
            more disks than ``nparity`` are recovered wherever no single sector position is
            unreadable on more than ``nparity`` columns. Only data sectors no strategy solves are
            listed in ``.failures`` (readable columns' literal bytes are still returned there).

        .. important:: **Stale parity (write hole).** A row that needs any rebuild (an
            absent data child, or a read that fails) goes through ``read_row_tolerant``, which
            rebuilds only the data sectors that do not read and, with no block checksum available
            here, withholds (as a ``parity_inconsistent`` failure) every sector whose P and Q
            rebuilds disagree. ``.recovered`` covers every row that needed a rebuild, minus that
            row's failures (a row with failures used to get no ``RecoveredRange`` at all). The row geometry is assumed here (fixed ``row_size`` rows
            from DVA 0), so a ``parity_inconsistent`` failure can also mean that assumption does not
            match the real allocation; the reason says so.

        .. important:: **Known limitation, inherited structurally from ``raidz.read_row``:** the
            P-vs-Q-vs-dual-data reconstruction strategy for a given row is chosen once, from live
            ``children`` membership, with no retry via an alternate viable strategy if the chosen
            one's own read fails on a secondary disk it needs. This is the same residual gap
            documented in ``dissect.volume``'s ``read_partial``; only the weaker invariant "no
            wrong bytes are ever returned unflagged" is claimed here, not "every theoretically
            recoverable row is always recovered."

        .. note:: **Column-granular partial credit within an unrecoverable row.** When ``read_row``
            raises because too many columns are
            missing/unavailable row-wide for parity reconstruction (beyond this vdev's own
            nparity), this method does NOT treat the entire row as unrecoverable the way it used
            to. It falls back to ``raidz.read_row_partial``, which independently attempts a plain,
            math-free literal read of every data column in the row -- so however many of the
            row's columns happen to sit on a still-surviving disk are still returned as real
            bytes, with only the genuinely-unreadable columns recorded in ``.failures`` (one
            ``UnrecoverableRange`` per still-missing column, not one per row). This was a real,
            measured bug: a 1-of-4-disk RAIDZ2 read on this project's own real corpus fixture
            scored *below chance* (``byte_fraction`` 0.0029) purely because of this row-level
            all-or-nothing granularity, despite the surviving disk's own data columns being
            trivially present the whole time.
        """
        if length <= 0:
            return PartialRead(b"", [], [])

        row_size = self.row_size
        start_row = offset // row_size
        last_row = (offset + length - 1) // row_size

        buf = bytearray(length)
        failures: list[UnrecoverableRange] = []
        recovered: list[RecoveredRange] = []

        for row_index in range(start_row, last_row + 1):
            row_start = row_index * row_size
            row_end = row_start + row_size
            dva_offset = self._dva_offset_for_row(row_index)

            slice_start = max(offset, row_start) - row_start
            slice_end = min(offset + length, row_end) - row_start
            abs_start = row_start + slice_start
            abs_len = slice_end - slice_start

            try:
                rmap = compute_row_map(
                    offset=dva_offset, size=row_size, ashift=self.ashift, dcols=self.ndisks, nparity=self.nparity
                )
            except RAIDZError as exc:
                # No row map at all -- a geometry problem, not a "which columns survived"
                # problem, so there is nothing for the column-level fallback below to work with;
                # the whole row is genuinely, uniformly unrecoverable here.
                failures.append(
                    UnrecoverableRange(
                        abs_start,
                        abs_len,
                        f"Row {row_index} (logical offset [{row_start}, {row_end}), vdev DVA offset "
                        f"{dva_offset}): invalid row geometry: {exc}",
                    )
                )
                continue

            # Cheaply recompute the same missing-*data*-column check `read_row` performs
            # internally (it discards this once it's decided how to reconstruct) -- a
            # duplicated *check*, not duplicated reconstruction math, just for provenance
            # labeling. A missing *parity* column alone (data fully present) does not trigger
            # reconstruction -- read_row takes the plain literal-read path for that case (see
            # its own `if not missing_data:` branch) -- so only `data_columns` counts here.
            missing_data = [col.devidx for col in rmap.data_columns if self.children.get(col.devidx) is None]

            try:
                if missing_data:
                    # An absent data child: every rebuild goes through read_row_tolerant, which
                    # cross-checks P against Q (RAIDZ2+) instead of trusting P alone.
                    raise RAIDZError(f"data devidx {sorted(missing_data)} absent, reconstruction needed")
                row_bytes = read_row(rmap, self.children)
            except (RAIDZError, OSError) as exc:
                # Row-wide reconstruction failed. Fall back to raidz.read_row_tolerant: probe which
                # present children actually fail to read (attribution), reconstruct around them,
                # and if the row is still beyond nparity as a whole, solve it sector by sector --
                # every data sector recoverable from what is readable at its own position comes
                # back, and only the rest is flagged (literal bytes of readable columns are kept,
                # as the earlier column-level fallback did).
                row_bytes, row_failures, detail = read_row_tolerant(rmap, self.children, 1 << self.ashift)
                for rel, rlen, reason in row_failures:
                    seg_start = max(rel, slice_start)
                    seg_end = min(rel + rlen, slice_end)
                    if seg_end > seg_start:
                        if reason.startswith(PARITY_INCONSISTENT):
                            # This stream assumes each row's geometry (fixed row_size from DVA 0);
                            # where that differs from the real allocation the rebuilds disagree too.
                            reason += " (stale parity, or a row geometry here that differs from the real allocation)"
                        failures.append(
                            UnrecoverableRange(
                                row_start + seg_start,
                                seg_end - seg_start,
                                f"Row {row_index} (logical offset [{row_start}, {row_end}), vdev DVA "
                                f"offset {dva_offset}): {reason} (row-wide read failed: {exc})",
                            )
                        )
                if detail is not None:
                    # A row that needed a rebuild is covered by RecoveredRange (row granularity, as
                    # before), minus its failures: a row with failures used to get no RecoveredRange
                    # at all, so the rebuilt bytes it did serve went unlabelled.
                    cur = slice_start
                    for rel, rlen, _reason in sorted(row_failures) + [(slice_end, 0, "")]:
                        seg_end = min(max(rel, slice_start), slice_end)
                        if seg_end > cur:
                            recovered.append(
                                RecoveredRange(
                                    row_start + cur,
                                    seg_end - cur,
                                    f"Row {row_index}: {detail}",
                                    rebuild_verdict(detail),
                                )
                            )
                        cur = max(cur, min(rel + rlen, slice_end))
                buf_offset = abs_start - offset
                buf[buf_offset : buf_offset + abs_len] = row_bytes[slice_start:slice_end]
                continue

            if missing_data:
                recovered.append(
                    RecoveredRange(
                        abs_start,
                        abs_len,
                        f"Row {row_index}: reconstructed (missing data devidx {sorted(missing_data)})",
                        VERDICT_UNVERIFIABLE_REBUILD,  # read_row rebuilds from one parity, no cross-check
                    )
                )

            buf_offset = abs_start - offset
            buf[buf_offset : buf_offset + abs_len] = row_bytes[slice_start:slice_end]

        return PartialRead(bytes(buf), failures, recovered)

    def read_at(self, offset: int, size: int) -> bytes:
        """Convenience non-stateful read: equivalent to ``seek(offset)`` followed by
        ``read(size)``, for callers that don't want to manage the stream's own position cursor.
        """
        self.seek(offset)
        return self.read(size)
