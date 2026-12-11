from __future__ import annotations

import io
import sys
import warnings
import zlib
from bisect import bisect_right
from functools import cache
from typing import TYPE_CHECKING, BinaryIO, NamedTuple
from uuid import UUID

from dissect.util.compression import lzo
from dissect.util.stream import AlignedStream

try:
    if sys.version_info >= (3, 14):
        from compression import zstd  # novermin
    else:
        from backports import zstd
    HAS_ZSTD = True
except ImportError:
    HAS_ZSTD = False

from dissect.btrfs.c_btrfs import (
    BTRFS_BLOCK_GROUP,
    BTRFS_BLOCK_GROUP_PROFILE_MASK,
    BTRFS_BLOCK_GROUP_RAID1_MASK,
    BTRFS_BLOCK_GROUP_RAID56_MASK,
    BTRFS_BLOCK_GROUP_STRIPE_MASK,
    BTRFS_RAID_ATTRIBUTES,
    c_btrfs,
)
from dissect.btrfs.exceptions import Error

if TYPE_CHECKING:
    from dissect.btrfs.btrfs import Btrfs


class UnrecoverableRange(NamedTuple):
    """A byte range within a :meth:`ChunkStream.read_partial` request that could not be reconstructed.

    ``offset``/``length`` are absolute stream offsets (i.e. directly comparable to the ``offset``
    passed to ``read_partial``, not relative to it). ``reason`` is the stringified exception
    (``Error`` or ``OSError``) that caused this specific stripe to fail.
    """

    offset: int
    length: int
    reason: str


# Closed vocabulary of the check verdict every :class:`RecoveredRange` carries: how far the served
# bytes could be checked. The other packages of this release use the same four strings.
VERDICT_CHECKSUM_VERIFIED = "block checksum verified"  # matched the data checksum (csum tree)
VERDICT_CROSS_CHECK_AGREES = "parity cross-check agrees"  # independent rebuilds agree
VERDICT_UNVERIFIABLE_REBUILD = "unverifiable rebuild"  # rebuilt from parity, nothing left to check it
VERDICT_UNVERIFIED_COPY = "unverified copy"  # served from another mirror copy no checksum checked
VERDICTS = frozenset(
    {
        VERDICT_CHECKSUM_VERIFIED,
        VERDICT_CROSS_CHECK_AGREES,
        VERDICT_UNVERIFIABLE_REBUILD,
        VERDICT_UNVERIFIED_COPY,
    }
)


class _RecoveredRangeBase(NamedTuple):
    offset: int
    length: int
    detail: str
    verdict: str


class RecoveredRange(_RecoveredRangeBase):
    """A byte range within a :meth:`ChunkStream.read_partial` request that was not served from its
    first copy: either rebuilt from RAID5/6 parity (the targeted physical stripe formally missing,
    ``stripe.fh is None``, or a present stripe's own read failed and reconstruction was used as a
    fallback), or, on a RAID1/RAID1C3/RAID1C4/DUP/RAID10 chunk, served from a mirror copy other than
    the first one the reader tries (stripe 0; on RAID10 the first stripe of the mirror group),
    because that copy's device is missing or its read failed there.

    ``offset``/``length`` are absolute stream offsets, same convention as :class:`UnrecoverableRange`.
    A range NOT recorded here (and not in ``.failures``) was a plain direct read off a present
    stripe (on a mirror chunk: off the first copy) -- the common "normal" case is deliberately not
    enumerated, to avoid this list growing as large as the read itself for the fully-healthy path.

    ``verdict`` says how far the served bytes could be checked and is never empty: one of
    :data:`VERDICTS`. A rebuild whose sector matches the csum tree is ``"block checksum verified"``;
    one with no data checksum to check it (nodatasum, metadata, csum type not implemented, csum tree
    unreadable, part of the sector unrecoverable) or with the check switched off
    (``verify_csum=False``) is ``"unverifiable rebuild"``. Bytes served from another mirror copy are
    ``"unverified copy"``: the reader serves the first copy that reads and does not check it against
    the csum tree. ``detail`` is the free-text provenance. Constructing a range with any other
    verdict raises ``ValueError``.
    """

    __slots__ = ()

    def __new__(cls, offset: int, length: int, detail: str, verdict: str) -> RecoveredRange:
        if verdict not in VERDICTS:
            raise ValueError(f"RecoveredRange verdict must be one of {sorted(VERDICTS)}, got {verdict!r}")
        return super().__new__(cls, offset, length, detail, verdict)


class PartialRead(NamedTuple):
    """Result of :meth:`ChunkStream.read_partial`.

    ``data`` is always exactly the requested ``length`` bytes: real, byte-exact content wherever
    recoverable, zero-fill placeholder wherever not. ``failures`` lists every unrecoverable
    sub-range, so a caller can tell which parts of ``data`` are real and which are placeholder.
    ``recovered`` lists every sub-range that required RAID5/6 parity reconstruction, or that was
    served from a mirror copy other than the first one (see :class:`RecoveredRange`).
    """

    data: bytes
    failures: list[UnrecoverableRange]
    recovered: list[RecoveredRange]

    @property
    def outcome(self) -> str:
        """The read-level outcome: "normal" (no failures, no reconstruction), "recovered" (fully recovered, but at least
        one byte was parity-reconstructed), or "partial" (some bytes unrecoverable -- see ``.failures``).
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


class Stripe(NamedTuple):
    fh: BinaryIO
    offset: int
    devid: int
    dev_uuid: UUID


class Chunk(NamedTuple):
    offset: int
    length: int
    stripe_length: int
    type: c_btrfs.BTRFS_BLOCK_GROUP
    num_stripes: int
    sub_stripes: int
    data_stripes: int
    stripes: list[Stripe]
    #: True when more of this chunk's devices are missing than its profile tolerates. Only ever
    #: set when the filesystem was opened with ``allow_missing_beyond_tolerance=True``; a stripe
    #: of such a chunk that has no surviving copy raises :class:`Error` on read (and is reported
    #: in :meth:`ChunkStream.read_partial`'s ``.failures``) instead of being substituted.
    beyond_tolerance: bool = False


class ChunkStream(AlignedStream):
    """Implements a stream over Btrfs chunks, including basic RAID support.

    Args:
        btrfs: The filesystem this stream belongs to.
    """

    def __init__(self, btrfs: Btrfs):
        self.btrfs = btrfs
        self.chunks: list[Chunk] = []
        self._chunk_offsets: list[int] = []
        super().__init__(align=0x10000)

    def add(self, offset: int, chunk: c_btrfs.btrfs_chunk) -> None:
        """Add a chunk to the stream.

        This will iterate all stripes and link them to the appropriate devices.
        Allows for missing devices, if the RAID profile allows this.

        Args:
            offset: The logical offset to add this chunk for.
            chunk: The chunk item to add.
        """
        chunk_idx = bisect_right(self._chunk_offsets, offset)
        if chunk_idx > 0:
            # Check if we already have a chunk for this offset
            existing_chunk = self.chunks[chunk_idx - 1]
            if existing_chunk.offset <= offset and existing_chunk.offset + existing_chunk.length > offset:
                return

        ncopies, nparity, tolerated_failures = BTRFS_RAID_ATTRIBUTES[chunk.type & BTRFS_BLOCK_GROUP_PROFILE_MASK]
        data_stripes = (chunk.num_stripes - nparity) // ncopies
        # RAID10 survives any number of missing devices as long as no mirror group (``sub_stripes``
        # consecutive stripes) loses every copy, and even then only that group's stripes are lost: the
        # per-group check happens at read time (``_read_mirrored``), where ``read_partial`` turns a
        # fully-missing group into a listed failure instead of refusing the whole chunk here.
        is_raid10 = bool(chunk.type & BTRFS_BLOCK_GROUP.RAID10)

        stripes = []
        missing_devices = 0
        for stripe in chunk.stripe:
            fh = self.btrfs.devices.get(stripe.devid)
            dev_uuid = UUID(bytes=stripe.dev_uuid)

            if fh is None:
                missing_devices += 1
                # RAID10: never refused here, the per-mirror-group check is at read time.
                # Other profiles: refused beyond tolerance unless allow_missing_beyond_tolerance is set.
                if (
                    missing_devices > tolerated_failures
                    and not is_raid10
                    and not getattr(self.btrfs, "allow_missing_beyond_tolerance", False)
                ):
                    raise Error(f"Missing stripe disk for chunk offset {offset:#x}: {stripe.devid} ({dev_uuid})")

            stripe = Stripe(fh, stripe.offset, stripe.devid, dev_uuid)
            stripes.append(stripe)

        chunk = Chunk(
            offset,
            chunk.length,
            chunk.stripe_len,
            chunk.type,
            chunk.num_stripes,
            chunk.sub_stripes,
            data_stripes,
            stripes,
            # RAID10 is never 'beyond tolerance' as a chunk: a fully-missing mirror group is a read-time
            # failure of that group's stripes only (_read_mirrored), never a substitution.
            missing_devices > tolerated_failures and not is_raid10,
        )

        idx = bisect_right(self._chunk_offsets, offset)
        self._chunk_offsets.insert(idx, offset)
        self.chunks.insert(idx, chunk)

    def _read(self, offset: int, length: int) -> bytes:
        r = []

        chunk_idx = bisect_right(self._chunk_offsets, offset)
        chunks_len = len(self.chunks)

        while length > 0:
            if chunk_idx > chunks_len:
                # We somehow requested more data than we have chunks for
                break

            if chunk_idx == 0:
                # Read below the lowest chunk, just fill with zero bytes until the next chunk
                read_count = min(self._chunk_offsets[0] - offset, length)
                r.append(b"\x00" * read_count)

                offset += read_count
                length -= read_count
            else:
                chunk = self.chunks[chunk_idx - 1]

                chunk_offset = offset - chunk.offset
                chunk_remaining = chunk.length - chunk_offset

                while length > 0 and chunk_remaining > 0:
                    stripe_num, stripe_idx, stripe_offset, stripe_remaining = _get_stripe_read_info(chunk, chunk_offset)
                    stripe_read = min(stripe_remaining, length)

                    r.append(_read_stripe(chunk, stripe_num, stripe_idx, stripe_offset, stripe_read))

                    offset += stripe_read
                    length -= stripe_read
                    chunk_offset += stripe_read
                    chunk_remaining -= stripe_read

            chunk_idx += 1

        return b"".join(r)

    def read_partial(self, offset: int, length: int, verify_csum: bool = True) -> PartialRead:
        """Best-effort read of ``[offset, offset + length)``, tolerating per-stripe reconstruction failures.

        Mirrors ``dissect.volume.raid.stream.RAID456Stream.read_partial`` and
        ``dissect.zfs.stream.RaidzStream.read_partial`` (the same bug class, in the two sibling
        packages in this codebase family): ``_read`` above calls ``_read_stripe`` once per stripe
        inside a loop and lets any ``Error``/``OSError`` propagate straight out, discarding every
        byte already decoded for earlier, perfectly good stripes in the same call. There is no way
        to ask for "give me what you can recover, and tell me precisely which parts you can't" --
        only all-or-nothing. This is a deliberately *new*, separate method rather than a change to
        ``.read()``'s existing all-or-nothing contract, mirroring the same design choice made in
        both sibling packages above.

        This method always returns exactly ``length`` bytes: real, byte-exact reconstructed content
        wherever a stripe was recoverable, and zero-fill placeholder wherever it was not -- with
        every unrecoverable sub-range separately and precisely localized in ``.failures`` (as
        absolute offsets into the *stream*, i.e. directly comparable to ``offset``).

        Unlike ``dissect.zfs.stream.RaidzStream.read_partial`` (but like
        ``RAID456Stream.read_partial``), a present-but-``OSError``-raising physical stripe IS
        retried via parity reconstruction here, scoped to RAID5/6 chunks only (mirroring
        ``RAID456Stream.read_partial``'s own choice to scope its analogous fallback to that
        package's RAID4/5/6 stream and not its RAID10 one): ``_read_stripe``'s per-stripe dispatch
        already knows exactly which physical ``stripe_idx`` a given call targets, so (unlike ZFS's
        ``raidz.read_row``, which only signals "missing" via ``children`` membership with no
        per-column attribution on a present child's own ``OSError``) there is no attribution
        problem here -- the failing physical device is already known, so retrying via
        ``_reconstruct_raid56`` as if it were absent for this one stripe is safe and cheap.

        .. important:: **Heterogeneous bad sectors on several devices.** A stripe unit that no
            strategy solves as a whole is re-read in sub-blocks (:data:`PARTIAL_SUBBLOCK_SIZES`),
            and for every span the strategy is chosen from the stripes that actually fail to read
            there (``_probe_unavailable``), not only from the first read that failed. So bad sectors
            on more devices than the profile tolerates are recovered as long as no single position
            is unreadable on more stripes than the profile tolerates; ``.failures`` then lists
            exactly the positions that are, at the finest sub-block size.

        .. important:: **Stale parity (write hole).** Only the sub-blocks that do not read are
            rebuilt; every byte readable on its own device is returned as read. With
            ``verify_csum`` (the default) every rebuilt data sector is then checked against the csum
            tree (:meth:`_verify_rebuilt`): a mismatch turns the rebuilt bytes of that sector into a
            failure with reason ``rebuild_csum_mismatch...`` (zero-filled), a sector with no data
            checksum (nodatasum) is served with its recovered-range detail ending "unverified: ...".
        """
        if length <= 0:
            return PartialRead(b"", [], [])

        buf = bytearray(length)
        failures: list[UnrecoverableRange] = []
        recovered: list[RecoveredRange] = []

        pos = offset
        remaining = length
        chunk_idx = bisect_right(self._chunk_offsets, pos)
        chunks_len = len(self.chunks)

        while remaining > 0:
            if chunk_idx > chunks_len:
                # No chunk covers the rest of the request -- leave it zero-filled (already true)
                # AND flag it: "no chunk mapped" is just as much "not real data" as a
                # reconstruction failure, from read_partial's contract's point of view.
                failures.append(UnrecoverableRange(pos, remaining, "no chunk mapped for this offset"))
                break

            if chunk_idx == 0:
                read_count = min(self._chunk_offsets[0] - pos, remaining)
                pos += read_count  # legitimate sparse gap before the first chunk: zero, not a
                remaining -= read_count  # failure -- buf is already zero, nothing to flag
            else:
                chunk = self.chunks[chunk_idx - 1]
                chunk_offset = pos - chunk.offset
                chunk_remaining = chunk.length - chunk_offset

                while remaining > 0 and chunk_remaining > 0:
                    stripe_num, stripe_idx, stripe_offset, stripe_remaining = _get_stripe_read_info(chunk, chunk_offset)
                    stripe_read = min(stripe_remaining, remaining)

                    _read_span_partial(
                        chunk, stripe_num, stripe_idx, stripe_offset, stripe_read, pos, offset, buf, failures,
                        recovered, 0,
                    )

                    pos += stripe_read
                    remaining -= stripe_read
                    chunk_offset += stripe_read
                    chunk_remaining -= stripe_read

            chunk_idx += 1

        # Mirror-copy ranges are tags only: they never go through the parity-rebuild csum check,
        # which zero-fills a mismatching rebuild (the bytes and gaps of a copy read stay as served).
        copies = [r for r in recovered if r.verdict == VERDICT_UNVERIFIED_COPY]
        recovered = [r for r in recovered if r.verdict != VERDICT_UNVERIFIED_COPY]
        if verify_csum and recovered:
            recovered = self._verify_rebuilt(offset, length, buf, failures, recovered)
            failures.sort(key=lambda f: f.offset)
            merged: list[UnrecoverableRange] = []
            for f in failures:
                _add_failure(merged, f.offset, f.length, f.reason)
            failures = merged
        if copies:
            recovered = sorted(recovered + copies, key=lambda r: r.offset)

        return PartialRead(bytes(buf), failures, recovered)

    def _verify_rebuilt(
        self,
        offset: int,
        length: int,
        buf: bytearray,
        failures: list[UnrecoverableRange],
        recovered: list[RecoveredRange],
    ) -> list[RecoveredRange]:
        """Check every parity-rebuilt byte against the data checksum of its sector.

        For each sector (``btrfs.sector_size``, sector-aligned in logical space) that holds rebuilt
        bytes, the sector as served (rebuilt bytes plus the bytes read directly) is hashed and
        compared with the csum tree:

        - match: the rebuilt ranges there get "; csum verified";
        - mismatch: the rebuilt bytes of that sector are zero-filled and become failures whose
          reason starts with :data:`REBUILD_CSUM_MISMATCH` (the directly read bytes stay as read);
        - no checksum (nodatasum extent, metadata, csum type not supported, csum tree unreadable),
          or part of the sector unrecoverable, inside or outside this request (the zero fill would
          fail any checksum whatever the rebuilt bytes are): the rebuilt ranges get
          "; unverified: <why>" and are served -- no gap, since nothing contradicts them.

        Returns the new recovered list (ranges split at sector boundaries where outcomes differ).
        """
        fs = getattr(self, "btrfs", None)  # a stream built without a filesystem has no csum tree
        verify = getattr(fs, "verify_data_sector", None)
        if verify is None:
            return recovered
        sector = fs.sector_size
        end = offset + length
        outcome: dict[int, tuple[str, str]] = {}  # sector start -> (kind, text)
        verdicts = {"ok": VERDICT_CHECKSUM_VERIFIED, "unverified": VERDICT_UNVERIFIABLE_REBUILD}

        for r in recovered:
            s = r.offset // sector * sector
            while s < r.offset + r.length:
                if s not in outcome:
                    # Any unrecoverable (zero-filled) byte of this sector makes its checksum
                    # meaningless: a mismatch would then say nothing about the rebuilt bytes.
                    lost_here = any(f.offset < s + sector and s < f.offset + f.length for f in failures)
                    if lost_here:
                        data = b""
                        whole = False
                    elif s >= offset and s + sector <= end:
                        data = bytes(buf[s - offset : s - offset + sector])
                        whole = True
                    else:
                        # The sector straddles the request: fetch the rest (unverified, to avoid recursion)
                        # and overlay the bytes this request served.
                        outer = self.read_partial(s, sector, verify_csum=False)
                        whole = not outer.failures
                        tmp = bytearray(outer.data)
                        lo, hi = max(s, offset), min(s + sector, end)
                        tmp[lo - s : hi - s] = buf[lo - offset : hi - offset]
                        data = bytes(tmp)
                    if not whole:
                        outcome[s] = ("unverified", "unverified: part of the sector is unrecoverable")
                    else:
                        try:
                            ok = verify(s, data)
                        except Exception as exc:  # noqa: BLE001 -- a damaged csum tree must not fail the read
                            ok = None
                            why = f"unverified: csum lookup failed ({exc})"
                        else:
                            why = fs.csum_unverified_reason(s) if ok is None else ""
                        if ok is True:
                            outcome[s] = ("ok", "csum verified")
                        elif ok is False:
                            outcome[s] = (
                                "bad",
                                f"{REBUILD_CSUM_MISMATCH}: rebuilt data sector at logical {s:#x} does not match its "
                                "data checksum (stale or corrupt parity)",
                            )
                        else:
                            outcome[s] = ("unverified", why)
                s += sector

        new_recovered: list[RecoveredRange] = []
        for r in recovered:
            p = r.offset
            r_end = r.offset + r.length
            while p < r_end:
                s = p // sector * sector
                q = min(r_end, s + sector)
                kind, text = outcome[s]
                if kind == "bad":
                    buf[p - offset : q - offset] = bytes(q - p)
                    failures.append(UnrecoverableRange(p, q - p, text))
                else:
                    detail = f"{r.detail}; {text}"
                    verdict = verdicts[kind]
                    last = new_recovered[-1] if new_recovered else None
                    if (
                        last is not None
                        and last.offset + last.length == p
                        and last.detail == detail
                        and last.verdict == verdict
                    ):
                        new_recovered[-1] = RecoveredRange(last.offset, last.length + (q - p), detail, verdict)
                    else:
                        new_recovered.append(RecoveredRange(p, q - p, detail, verdict))
                p = q
        return new_recovered


#: Sub-block sizes (bytes) a failed RAID5/6 stripe unit is re-read at, coarsest first. See
#: ``_read_span_partial``: a stripe unit (``stripe_len`` bytes of one physical stripe) is much
#: coarser than the unit a disk fails in, and parity is position-wise, so a unit that is "too many
#: stripes missing" as a whole can still be fully recoverable sub-block by sub-block when the bad
#: sectors on the different devices do not line up.
PARTIAL_SUBBLOCK_SIZES: tuple[int, ...] = (4096, 512)


def _read_span_partial(
    chunk: Chunk,
    stripe_num: int,
    stripe_idx: int,
    stripe_offset: int,
    length: int,
    pos: int,
    base: int,
    buf: bytearray,
    failures: list[UnrecoverableRange],
    recovered: list[RecoveredRange],
    level: int,
) -> None:
    """Serve ``length`` bytes of ONE stripe unit (logical ``pos``) into ``buf``, splitting on failure.

    Used by :meth:`ChunkStream.read_partial`. **Directly readable bytes are never replaced by
    rebuilt ones.** On RAID5/6, a present stripe is read directly first; if that read fails, the
    span is re-read in sub-blocks (:data:`PARTIAL_SUBBLOCK_SIZES`) BEFORE any parity is used, so
    every sub-block that reads is served as read, and only the sub-blocks that do not read are
    rebuilt, at the finest sub-block size. (Rebuilding the whole stripe unit around one bad sector
    costs nothing while parity is right, but with stale parity -- a write hole -- it replaces
    readable, correct bytes by wrong ones: measured in write_hole.csv, 64 KiB served
    wrong per 16 KiB bad window.) A formally missing stripe has no directly readable bytes; it is
    rebuilt as a whole and split only if that fails. Only sub-blocks unsolvable at the finest size
    are recorded, coalesced with an adjacent preceding failure.
    """
    raid56 = bool(chunk.type & BTRFS_BLOCK_GROUP_RAID56_MASK)
    # Every profile may split; the direct-read-first branch below is RAID5/6 only (write hole).
    can_split = level < len(PARTIAL_SUBBLOCK_SIZES) and length > PARTIAL_SUBBLOCK_SIZES[level]
    phys = stripe_idx % chunk.num_stripes
    copy_detail = None

    try:
        if chunk.type & (BTRFS_BLOCK_GROUP.RAID10 | BTRFS_BLOCK_GROUP_RAID1_MASK | BTRFS_BLOCK_GROUP.DUP):
            # the same reads _read_unit makes through _read_stripe, plus which copy served them
            data, copy_detail = _read_copy_unit(chunk, stripe_num, phys, stripe_offset, length)
            detail = None
        elif raid56 and chunk.stripes[phys].fh is not None:
            try:
                data = _read_stripe(chunk, stripe_num, stripe_idx, stripe_offset, length)
                if len(data) != length:  # truncated device image: the tail is unavailable
                    raise OSError(f"short read on stripe {phys}: wanted {length}, got {len(data)}")
            except OSError as first:
                if can_split:
                    _split_span(chunk, stripe_num, stripe_idx, stripe_offset, length, pos, base, buf, failures,
                                recovered, level)
                    return
                data, detail = _rebuild_unit(chunk, stripe_num, phys, stripe_offset, length, first)
            else:
                detail = None
        else:
            data, detail = _read_unit(chunk, stripe_num, stripe_idx, stripe_offset, length)
    except (Error, OSError) as e:
        # Every profile, not only RAID5/6: a bad sector on a mirror copy (RAID1/1C3/1C4/DUP/RAID10)
        # or on a RAID0/single stripe fails the whole unit read, so the unit is re-read in
        # sub-blocks and only the sub-blocks no copy can serve are listed. Before, an
        # OSError on a non-RAID5/6 chunk escaped read_partial (the whole read failed) and a
        # RAID10 unit whose copies failed at DIFFERENT positions was listed as lost in full.
        if can_split:
            first = len(recovered)
            _split_span(chunk, stripe_num, stripe_idx, stripe_offset, length, pos, base, buf, failures, recovered,
                        level)
            if level == 0:
                # the sub-block copy ranges of one stripe unit coalesce among themselves only, never
                # into a neighbouring unit's entry (as dissect.volume's RAID10 sector retry)
                recovered[first:] = _coalesce_copies(recovered[first:])
            return
        _add_failure(failures, pos, length, str(e))
        return

    buf[pos - base : pos - base + length] = data
    if detail is not None:
        # parity rebuild; read_partial's csum check (_verify_rebuilt) upgrades this where a checksum matches
        recovered.append(RecoveredRange(pos, length, detail, VERDICT_UNVERIFIABLE_REBUILD))
    elif copy_detail is not None:
        # served from a mirror copy other than the first one; nothing checked that copy
        recovered.append(RecoveredRange(pos, length, copy_detail, VERDICT_UNVERIFIED_COPY))


def _coalesce_copies(ranges: list[RecoveredRange]) -> list[RecoveredRange]:
    """Merge adjacent mirror-copy ranges (the first one's detail kept); other ranges stay as they are."""
    out: list[RecoveredRange] = []
    for r in ranges:
        last = out[-1] if out else None
        if (
            last is not None
            and r.verdict == VERDICT_UNVERIFIED_COPY
            and last.verdict == VERDICT_UNVERIFIED_COPY
            and last.offset + last.length == r.offset
        ):
            out[-1] = last._replace(length=last.length + r.length)
        else:
            out.append(r)
    return out


def _read_copy_unit(
    chunk: Chunk, stripe_num: int, phys: int, stripe_offset: int, length: int
) -> tuple[bytes, str | None]:
    """Read one span of a RAID1/RAID1C3/RAID1C4/DUP/RAID10 chunk as :func:`_read_stripe` does;
    ``(bytes, detail)`` with ``detail`` ``None`` when the first copy served it, else naming the copy used."""
    if chunk.type & BTRFS_BLOCK_GROUP.RAID10:
        preferred = phys
        data, used = _read_mirrored_copy(chunk, stripe_num, phys, stripe_offset, length)
    else:
        preferred = 0
        data, used = _read_any_copy_idx(chunk, stripe_num, stripe_offset, length)
    if used == preferred:
        return data, None
    first, served = chunk.stripes[preferred], chunk.stripes[used]
    return data, (
        f"primary stripe {preferred} (devid {first.devid}) unavailable/unreadable, "
        f"used mirror copy on stripe {used} (devid {served.devid})"
    )


def _split_span(
    chunk: Chunk,
    stripe_num: int,
    stripe_idx: int,
    stripe_offset: int,
    length: int,
    pos: int,
    base: int,
    buf: bytearray,
    failures: list[UnrecoverableRange],
    recovered: list[RecoveredRange],
    level: int,
) -> None:
    granule = PARTIAL_SUBBLOCK_SIZES[level]
    off = stripe_offset
    end = stripe_offset + length
    while off < end:
        nxt = min(end, (off // granule + 1) * granule)
        _read_span_partial(
            chunk, stripe_num, stripe_idx, off, nxt - off, pos + (off - stripe_offset), base, buf,
            failures, recovered, level + 1,
        )
        off = nxt


#: Prefix of the ``UnrecoverableRange.reason`` for a rebuilt data sector whose crc32c does not
#: match the csum tree (see :meth:`ChunkStream.read_partial`).
REBUILD_CSUM_MISMATCH = "rebuild_csum_mismatch"


def _add_failure(failures: list[UnrecoverableRange], pos: int, length: int, reason: str) -> None:
    """Append a failure, coalescing with an adjacent preceding one of the same kind."""
    if failures and failures[-1].offset + failures[-1].length == pos:
        prev = failures[-1]
        if prev.reason.startswith(REBUILD_CSUM_MISMATCH) == reason.startswith(REBUILD_CSUM_MISMATCH):
            failures[-1] = UnrecoverableRange(prev.offset, prev.length + length, prev.reason)
            return
    failures.append(UnrecoverableRange(pos, length, reason))


def _read_unit(
    chunk: Chunk, stripe_num: int, stripe_idx: int, stripe_offset: int, length: int
) -> tuple[bytes, str | None]:
    """Read one stripe-unit span directly, or via RAID5/6 reconstruction; ``(bytes, detail)``.

    ``detail`` is ``None`` for a plain direct read. On RAID5/6, a failed direct read (or a
    formally missing stripe whose static reconstruction failed) is retried by
    ``_reconstruct_raid56`` excluding the target, and then once more excluding every other stripe
    that actually fails to read at this span (``_probe_unavailable``), so the strategy is chosen from
    what is readable here rather than from which read happened to fail first.

    This is the whole-span primitive: a failed direct read rebuilds the WHOLE span.
    :meth:`ChunkStream.read_partial` uses it only for formally missing stripes and non-RAID5/6
    chunks (see :func:`_read_span_partial`).
    """
    phys = stripe_idx % chunk.num_stripes
    raid56 = bool(chunk.type & BTRFS_BLOCK_GROUP_RAID56_MASK)
    # Mirrors exactly the check `_read_stripe` itself makes (`while stripe.fh is None`) -- masked to
    # RAID5/6 so a DUP/mirror chunk's fallback to its other copy is never mislabeled as parity
    # reconstruction, matching dissect.volume's RAID10 exclusion.
    was_missing = raid56 and chunk.stripes[phys].fh is None
    try:
        data = _read_stripe(chunk, stripe_num, stripe_idx, stripe_offset, length)
        if raid56 and len(data) != length:  # truncated device image: the tail is unavailable
            raise OSError(f"short read on stripe {phys}: wanted {length}, got {len(data)}")
    except (Error, OSError) as exc:
        if not raid56:
            raise
        first = exc
    else:
        return data, (f"stripe {phys} missing" if was_missing else None)

    return _rebuild_unit(chunk, stripe_num, phys, stripe_offset, length, None if was_missing else first)


def _rebuild_unit(
    chunk: Chunk, stripe_num: int, phys: int, stripe_offset: int, length: int, first: Exception | None
) -> tuple[bytes, str]:
    """Rebuild physical stripe ``phys`` at this span from parity; ``first`` is the failed direct
    read's exception, or ``None`` for a formally missing stripe."""
    if first is None:
        detail = f"stripe {phys} missing"
    else:
        detail = f"stripe read failed ({first}), reconstructed"
        try:
            return _reconstruct_raid56(chunk, stripe_num, phys, stripe_offset, length), detail
        except (Error, OSError):
            pass
    extra = _probe_unavailable(chunk, stripe_num, stripe_offset, length, exclude=phys)
    return _reconstruct_raid56(chunk, stripe_num, phys, stripe_offset, length, extra_missing=extra), detail


def _probe_unavailable(chunk: Chunk, row: int, stripe_offset: int, length: int, exclude: int) -> frozenset[int]:
    """Physical stripe indices (other than ``exclude``) that are absent, or fail/short-read at this span."""
    bad = set()
    for p, s in enumerate(chunk.stripes):
        if p == exclude:
            continue
        if s.fh is None:
            bad.add(p)
            continue
        try:
            s.fh.seek(s.offset + stripe_offset + row * chunk.stripe_length)
            got = s.fh.read(length)
        except OSError:
            bad.add(p)
            continue
        if len(got) != length:
            bad.add(p)
    return frozenset(bad)


def _get_stripe_read_info(chunk: Chunk, offset: int) -> tuple[int, int, int, int]:
    # Reference: __btrfs_map_block
    stripe_num, stripe_offset = divmod(offset, chunk.stripe_length)
    stripe_idx = 0

    if chunk.type & BTRFS_BLOCK_GROUP.RAID0:
        stripe_num, stripe_idx = divmod(stripe_num, chunk.num_stripes)
    elif chunk.type & BTRFS_BLOCK_GROUP_RAID1_MASK:
        # We don't care from which mirror we read
        stripe_idx = 0
    elif chunk.type & BTRFS_BLOCK_GROUP.DUP:
        # We don't care from which duplicate we read
        stripe_idx = 0
    elif chunk.type & BTRFS_BLOCK_GROUP.RAID10:
        # Reference: __btrfs_map_block (BTRFS_BLOCK_GROUP_RAID10):
        #   factor = num_stripes / sub_stripes; stripe_index = (stripe_nr % factor) * sub_stripes;
        #   stripe_nr /= factor
        # The ``sub_stripes`` consecutive physical stripes starting at ``stripe_index`` are the mirror
        # copies of one another. Without the ``* sub_stripes`` the second stripe of every row was read
        # from the mirror copy of the first one (wrong bytes, silently, with all devices present).
        factor = chunk.num_stripes // chunk.sub_stripes
        stripe_num, stripe_idx = divmod(stripe_num, factor)
        stripe_idx *= chunk.sub_stripes
    elif chunk.type & BTRFS_BLOCK_GROUP_RAID56_MASK:
        stripe_num, stripe_idx = divmod(stripe_num, chunk.data_stripes)
        stripe_idx = (stripe_num + stripe_idx) % chunk.num_stripes
    else:
        stripe_num, stripe_idx = divmod(stripe_num, chunk.num_stripes)

    if chunk.type & BTRFS_BLOCK_GROUP_STRIPE_MASK:
        stripe_remaining = chunk.stripe_length - stripe_offset
    else:
        stripe_remaining = chunk.length - offset

    return stripe_num, stripe_idx, stripe_offset, stripe_remaining


def _read_stripe(chunk: Chunk, stripe_num: int, stripe_idx: int, stripe_offset: int, length: int) -> bytes:
    """Read ``length`` bytes at ``stripe_offset`` within logical row ``stripe_num``, for the physical
    stripe at (rotated) column ``stripe_idx``.

    Transparently resolves missing devices: for ``DUP`` chunks this simply picks the surviving copy, and
    for RAID5/6 chunks this reconstructs the missing stripe from parity if necessary.

    Args:
        chunk: The chunk to read from.
        stripe_num: The logical row within the chunk (i.e. which "round" of stripes).
        stripe_idx: The physical stripe (device) index to read from, prior to wrapping with ``num_stripes``.
        stripe_offset: The byte offset within the stripe to start reading from.
        length: The amount of bytes to read.
    """
    if chunk.type & BTRFS_BLOCK_GROUP.RAID10:
        # Only the copies of this stripe's own mirror group are ever read (the generic
        # ``stripe_idx += 1`` below would step into the next group: different data).
        return _read_mirrored(chunk, stripe_num, stripe_idx % chunk.num_stripes, stripe_offset, length)

    if chunk.type & (BTRFS_BLOCK_GROUP_RAID1_MASK | BTRFS_BLOCK_GROUP.DUP):
        # Every stripe of a RAID1/RAID1C3/RAID1C4/DUP chunk is a full copy: serve the span from the
        # first copy whose own read succeeds (the kernel retries the next mirror on a read error).
        # Before, only stripe 0 was read while present, and its OSError ended the read.
        return _read_any_copy(chunk, stripe_num, stripe_offset, length)

    stripe = chunk.stripes[stripe_idx % chunk.num_stripes]

    if stripe.fh is None and chunk.beyond_tolerance:
        # More devices are missing than this chunk's profile tolerates (only possible when the
        # filesystem was opened with ``allow_missing_beyond_tolerance=True``). The fallbacks
        # below assume ChunkStream.add() already guaranteed a surviving copy; here nothing does.
        # In particular the generic ``stripe_idx += 1`` fallback would, for RAID0/SINGLE, read the
        # NEXT device at the same offset -- someone else's bytes, returned as if they were this
        # stripe's. So only a genuine surviving copy is ever used, and otherwise this raises.
        return _read_stripe_beyond_tolerance(chunk, stripe_num, stripe_idx, stripe_offset, length)

    while stripe.fh is None:
        # We already checked for the maximum amount of tolerated failures when adding the chunk,
        # so looping here should be safe
        if chunk.type & BTRFS_BLOCK_GROUP.DUP:
            stripe_idx = 1
        elif chunk.type & BTRFS_BLOCK_GROUP_RAID56_MASK:
            return _reconstruct_raid56(chunk, stripe_num, stripe_idx % chunk.num_stripes, stripe_offset, length)
        else:
            stripe_idx += 1

        stripe = chunk.stripes[stripe_idx % chunk.num_stripes]

    stripe.fh.seek(stripe.offset + stripe_offset + stripe_num * chunk.stripe_length)
    return stripe.fh.read(length)


def _read_any_copy(chunk: Chunk, stripe_num: int, stripe_offset: int, length: int) -> bytes:
    """Read a span of a RAID1/RAID1C3/RAID1C4/DUP chunk from the first present copy whose read succeeds.

    Raises ``Error`` when no copy could be read (every copy missing, raising ``OSError`` or reading
    short), so :meth:`ChunkStream.read_partial` lists exactly that span as a failure.
    """
    return _read_any_copy_idx(chunk, stripe_num, stripe_offset, length)[0]


def _read_any_copy_idx(chunk: Chunk, stripe_num: int, stripe_offset: int, length: int) -> tuple[bytes, int]:
    """:func:`_read_any_copy`, also returning the index of the stripe that served the span."""
    reasons = []
    for idx, stripe in enumerate(chunk.stripes):
        if stripe.fh is None:
            reasons.append(f"stripe {idx} (devid {stripe.devid}) missing")
            continue
        try:
            stripe.fh.seek(stripe.offset + stripe_offset + stripe_num * chunk.stripe_length)
            data = stripe.fh.read(length)
        except OSError as e:
            reasons.append(f"stripe {idx} (devid {stripe.devid}) read failed: {e}")
            continue
        if len(data) != length:
            reasons.append(f"stripe {idx} (devid {stripe.devid}) short read {len(data)}/{length}")
            continue
        return data, idx
    if all(stripe.fh is None for stripe in chunk.stripes):
        profile = chunk.type & BTRFS_BLOCK_GROUP_PROFILE_MASK
        raise Error(
            f"No surviving copy for chunk {chunk.offset:#x} ({profile!r}): all {chunk.num_stripes} stripes missing"
        )
    raise Error(f"No readable copy for chunk offset {chunk.offset:#x} row {stripe_num}: " + "; ".join(reasons))


def _read_mirrored(chunk: Chunk, stripe_num: int, stripe_idx: int, stripe_offset: int, length: int) -> bytes:
    """Read a RAID10 stripe from the first present copy of its mirror group whose own read succeeds.

    The group is the ``sub_stripes`` consecutive stripes starting at ``stripe_idx - stripe_idx %
    sub_stripes`` (``__btrfs_map_block``). Mirrors the kernel's retry of the next mirror on a failed
    read. Raises ``Error`` when no copy of the group could be read (every copy's device missing, or
    every present copy's read raising ``OSError``), so ``read_partial`` lists the range as a failure.
    """
    return _read_mirrored_copy(chunk, stripe_num, stripe_idx, stripe_offset, length)[0]


def _read_mirrored_copy(
    chunk: Chunk, stripe_num: int, stripe_idx: int, stripe_offset: int, length: int
) -> tuple[bytes, int]:
    """:func:`_read_mirrored`, also returning the index of the stripe that served the span."""
    sub = chunk.sub_stripes
    base = stripe_idx - stripe_idx % sub
    reasons = []
    for i in range(sub):
        idx = base + (stripe_idx - base + i) % sub
        stripe = chunk.stripes[idx]
        if stripe.fh is None:
            reasons.append(f"stripe {idx} (devid {stripe.devid}) missing")
            continue
        try:
            stripe.fh.seek(stripe.offset + stripe_offset + stripe_num * chunk.stripe_length)
            return stripe.fh.read(length), idx
        except OSError as e:
            reasons.append(f"stripe {idx} (devid {stripe.devid}) read failed: {e}")
    raise Error(f"No readable copy for chunk offset {chunk.offset:#x} row {stripe_num}: " + "; ".join(reasons))


def _read_stripe_beyond_tolerance(
    chunk: Chunk, stripe_num: int, stripe_idx: int, stripe_offset: int, length: int
) -> bytes:
    """Read a stripe whose device is missing, in a chunk with more missing devices than its profile
    tolerates. Returns bytes only from a genuine surviving copy; raises :class:`Error` otherwise.

    - RAID1/RAID1C3/RAID1C4/DUP: every stripe of the chunk is a full copy, so any present stripe
      at the same offset is a correct copy.
    - RAID5/RAID6: parity reconstruction, which itself raises when too few peers survive.
    - RAID0/SINGLE: no redundancy -- the stripe's bytes exist only on the missing device.
    - RAID10: raises (conservative: the mirror of this stripe is not resolved here, so a present
      stripe elsewhere in the chunk is never assumed to be its copy).
    """
    idx = stripe_idx % chunk.num_stripes
    missing = chunk.stripes[idx]
    profile = chunk.type & BTRFS_BLOCK_GROUP_PROFILE_MASK

    if chunk.type & BTRFS_BLOCK_GROUP_RAID56_MASK:
        return _reconstruct_raid56(chunk, stripe_num, idx, stripe_offset, length)

    if chunk.type & (BTRFS_BLOCK_GROUP_RAID1_MASK | BTRFS_BLOCK_GROUP.DUP):
        for copy in chunk.stripes:
            if copy.fh is not None:
                copy.fh.seek(copy.offset + stripe_offset + stripe_num * chunk.stripe_length)
                return copy.fh.read(length)
        raise Error(
            f"No surviving copy for chunk {chunk.offset:#x} ({profile!r}): all {chunk.num_stripes} stripes missing"
        )

    raise Error(
        f"Stripe {idx} of chunk {chunk.offset:#x} ({profile!r}) is on missing device {missing.devid} "
        f"({missing.dev_uuid}) and the profile holds no other copy of it"
    )


def _reconstruct_raid56(
    chunk: Chunk,
    row: int,
    missing_idx: int,
    stripe_offset: int,
    length: int,
    extra_missing: frozenset[int] = frozenset(),
) -> bytes:
    """Reconstruct the data for a missing (degraded) RAID5/6 stripe from its surviving peers.

    Btrfs RAID5/6 chunks rotate their P (and, for RAID6, Q) parity across the participating devices on a
    per-``row`` basis (a "row" being one pass of ``stripe_length`` bytes over all data stripes). For a given
    row, the physical stripe (device) holding logical data column ``c`` (``0 <= c < data_stripes``) is::

        physical_index = (row + c) % num_stripes

    with column ``data_stripes`` holding P, and (RAID6 only) column ``data_stripes + 1`` holding Q. This
    mirrors ``__btrfs_map_block``/``_get_stripe_read_info`` above, just solved in reverse to find which
    logical column a given physical stripe represents for this row.

    RAID5 (and single-data-disk-loss RAID6) reconstruction is a straight XOR of all surviving stripes in the
    row, since P is defined such that ``D_0 ^ D_1 ^ ... ^ D_(k-1) ^ P == 0``. Reconstructing a missing data
    disk while Q (but not P) is also missing solves the single Q equation for the one unknown. Reconstructing
    two missing data disks (only possible on RAID6, which tolerates 2 failures) uses the standard RAID6 dual
    erasure recovery (see e.g. H. Peter Anvin, "The mathematics of RAID-6").

    Args:
        chunk: The chunk to reconstruct a stripe for.
        row: The logical row within the chunk.
        missing_idx: The (already wrapped) physical stripe index that is missing and needs reconstructing.
        stripe_offset: The byte offset within the stripe to start reading from.
        length: The amount of bytes to reconstruct.
        extra_missing: Further physical stripe indices to treat as unavailable for this span (present
            devices whose read is known to fail here), so the strategy is chosen from the real
            unavailable set.
    """
    num_stripes = chunk.num_stripes
    data_stripes = chunk.data_stripes
    is_raid6 = bool(chunk.type & BTRFS_BLOCK_GROUP.RAID6)

    def column_of(physical_idx: int) -> int:
        return (physical_idx - row) % num_stripes

    def read_physical(physical_idx: int) -> bytes:
        s = chunk.stripes[physical_idx]
        s.fh.seek(s.offset + stripe_offset + row * chunk.stripe_length)
        got = s.fh.read(length)
        if len(got) != length:  # truncated device image: unavailable here, like a bad sector
            raise OSError(f"short read on stripe {physical_idx}: wanted {length}, got {len(got)}")
        return got

    target_col = column_of(missing_idx)
    if target_col >= data_stripes:
        # Reads only ever target a logical data column, never P/Q directly
        raise Error(f"Cannot reconstruct non-data stripe column {target_col} for chunk offset {chunk.offset:#x}")

    # missing_idx itself must always be treated as unavailable here, regardless of whether its own
    # stripe.fh happens to be None: a caller (e.g. ChunkStream.read_partial) may invoke this for a
    # physical stripe that IS present but whose own read just failed for this one call (e.g. a real
    # bad sector on an otherwise-intact disk) -- that stripe must still be excluded from
    # `present_data` below (never read again here), or its failure would simply repeat, uncaught by
    # anything except the exact same exception this call exists to recover from.
    missing_physical = {p for p, s in enumerate(chunk.stripes) if s.fh is None}
    missing_physical.add(missing_idx)
    # Stripes that are present but known (from a probe) to fail at this span -- see _read_unit.
    missing_physical |= set(extra_missing)
    missing_cols = {column_of(p) for p in missing_physical}
    missing_data_cols = sorted(c for c in missing_cols if c < data_stripes)
    p_missing = data_stripes in missing_cols
    q_missing = is_raid6 and (data_stripes + 1) in missing_cols

    present_data = {
        c: read_physical((row + c) % num_stripes) for c in range(data_stripes) if c not in missing_data_cols
    }

    if len(missing_data_cols) == 1:
        missing_col = missing_data_cols[0]

        if not p_missing:
            # Single data disk lost, P survives: D_missing = P ^ (XOR of surviving data disks)
            result = read_physical((row + data_stripes) % num_stripes)
            for buf in present_data.values():
                result = _xor(result, buf)
            return result

        if is_raid6 and not q_missing:
            # Single data disk lost, only Q survives:
            # Q = sum(g^c * D_c); D_missing = ginv(g^missing_col) * (Q ^ sum(g^c * D_c for surviving c))
            acc = read_physical((row + data_stripes + 1) % num_stripes)
            for c, buf in present_data.items():
                acc = _xor(acc, _gf_mul_const(buf, _GF_EXP[c]))
            return _gf_mul_const(acc, _gf_inv(_GF_EXP[missing_col]))

        raise Error(
            f"Cannot reconstruct chunk offset {chunk.offset:#x}: "
            "missing data stripe with no surviving parity to reconstruct it from"
        )

    if len(missing_data_cols) == 2 and is_raid6 and not p_missing and not q_missing:
        # Two data disks lost (RAID6 only), both P and Q survive: classic dual-erasure recovery.
        # Reference: H. Peter Anvin, "The mathematics of RAID-6", section "Two Data Disks Missing".
        x, y = missing_data_cols

        pxy = read_physical((row + data_stripes) % num_stripes)
        qxy = read_physical((row + data_stripes + 1) % num_stripes)
        for c, buf in present_data.items():
            pxy = _xor(pxy, buf)
            qxy = _xor(qxy, _gf_mul_const(buf, _GF_EXP[c]))

        gx = _GF_EXP[x]
        gy = _GF_EXP[y]
        dx = _gf_mul_const(_xor(qxy, _gf_mul_const(pxy, gy)), _gf_inv(gx ^ gy))
        dy = _xor(dx, pxy)

        return dx if target_col == x else dy

    raise Error(f"Cannot reconstruct chunk offset {chunk.offset:#x}: too many missing stripes to recover")


def _xor(a: bytes, b: bytes) -> bytes:
    return (int.from_bytes(a, "little") ^ int.from_bytes(b, "little")).to_bytes(len(a), "little")


# GF(2^8) tables for RAID6 Q parity, using the same field as Linux's raid6/ZFS's raidz2: the field defined by
# the primitive polynomial x^8 + x^4 + x^3 + x^2 + 1 (0x11d), with primitive element/generator 2.
# Reference: H. Peter Anvin, "The mathematics of RAID-6"; Linux kernel lib/raid6/.
_GF_POLY = 0x11D
_GF_EXP = [0] * 512
_GF_LOG = [0] * 256


def _init_gf_tables() -> None:
    x = 1
    for i in range(255):
        _GF_EXP[i] = x
        _GF_LOG[x] = i
        x <<= 1
        if x & 0x100:
            x ^= _GF_POLY
    for i in range(255, 512):
        _GF_EXP[i] = _GF_EXP[i - 255]


_init_gf_tables()


def _gf_mul(a: int, b: int) -> int:
    if a == 0 or b == 0:
        return 0
    return _GF_EXP[_GF_LOG[a] + _GF_LOG[b]]


def _gf_inv(a: int) -> int:
    return _GF_EXP[255 - _GF_LOG[a]]


@cache
def _gf_mul_table(c: int) -> bytes:
    return bytes(_gf_mul(a, c) for a in range(256))


def _gf_mul_const(buf: bytes, c: int) -> bytes:
    """Multiply every byte in ``buf`` by the constant GF(2^8) element ``c``."""
    if c == 0:
        return b"\x00" * len(buf)
    if c == 1:
        return buf
    return buf.translate(_gf_mul_table(c))


class Extent(NamedTuple):
    compression: int
    encryption: int
    disk_offset: int
    disk_length: int
    offset: int
    length: int


class ExtentStream(AlignedStream):
    """Implement a stream over Btrfs file extents.

    Supports compression.

    Args:
        fh: The file-like object to read the data from, usually the :class:`ChunkStream` of the filesystem.
        extents: The list of extents to open the stream on.
        sector_size: The sector size of the filesystem, necessary for LZO decompression.
    """

    def __init__(self, fh: BinaryIO, extents: list[Extent], size: int, sector_size: int):
        self._fh = fh

        self.extents = extents
        self._extent_offsets = []

        offset = 0
        for extent in self.extents:
            if offset != 0:
                self._extent_offsets.append(offset)
            offset += extent.length

        self.sector_size = sector_size

        super().__init__(size, sector_size)

    def _read(self, offset: int, length: int) -> bytes:
        result = []

        extent_idx = bisect_right(self._extent_offsets, offset)
        extents_len = len(self.extents)
        size = self.size

        while length > 0:
            if extent_idx >= extents_len:
                # We somehow requested more data than we have runs for
                break

            # If run_idx == 0, we only have a single run
            extent_pos = 0 if extent_idx == 0 else self._extent_offsets[extent_idx - 1]
            extent = self.extents[extent_idx]
            extent_pos = offset - extent_pos
            extent_remaining = extent.length - extent_pos

            # The relative extent offset is only relevant for knowing where to actually start reading on the disk
            # Add it to the current extent_pos because that's where this variable is only going to be used for
            extent_pos += extent.offset

            # Sometimes the self.size is way larger than what we actually have runs for?
            # Stop reading if we reach a negative run_remaining
            if extent_remaining < 0:
                break

            read_count = min(size - offset, min(extent_remaining, length))

            # Sparse run
            if (extent.disk_offset, extent.disk_length) == (0, 0):
                result.append(b"\x00" * read_count)
            else:
                if (extent.compression, extent.encryption) == (c_btrfs.BTRFS_COMPRESS_NONE, 0):
                    # Quick path for no compression and no encryption
                    self._fh.seek(extent.disk_offset + extent_pos)
                    buf = self._fh.read(read_count)
                else:
                    self._fh.seek(extent.disk_offset)
                    buf = decode_extent(
                        self._fh.read(extent.disk_length),
                        extent.compression,
                        extent.encryption,
                        self.sector_size,
                    )

                    if extent_pos or read_count != len(buf):
                        buf = buf[extent_pos : extent_pos + read_count]
                result.append(buf)

            offset += read_count
            length -= read_count
            extent_idx += 1

        return b"".join(result)


def decode_extent(buf: bytes, compression: int, encryption: int, sector_size: int) -> bytes:
    """Decode a compressed extent.

    Args:
        buf: The extent data to decode.
        compression: The compression type to decompress from.
        encryption: The encryption type - currently unused.
        sector_size: The sector size of the filesystem, necessary for LZO decompression.
    """
    if compression == c_btrfs.BTRFS_COMPRESS_ZLIB:
        buf = zlib.decompress(buf)
    elif compression == c_btrfs.BTRFS_COMPRESS_LZO:
        # Reference: lzo.c
        lzo_buf = io.BytesIO(buf)
        lzo_buf.read(4)  # total size of compressed data
        lzo_out_size = _lzo_worst_compress(sector_size)

        decompressed_buf = bytearray()
        while True:
            lzo_segment_size = int.from_bytes(lzo_buf.read(4), "little")
            if lzo_segment_size == 0:
                break

            lzo_payload = lzo_buf.read(lzo_segment_size)
            decompressed_buf.extend(lzo.decompress(lzo_payload, False, lzo_out_size))

            sector_remaining = sector_size - (lzo_buf.tell() % sector_size)
            if sector_remaining >= 4:
                continue
            lzo_buf.seek(sector_remaining, io.SEEK_CUR)

        buf = bytes(decompressed_buf)
    elif compression == c_btrfs.BTRFS_COMPRESS_ZSTD:
        if not HAS_ZSTD:
            raise RuntimeError("Install `backports.zstd` to read zstandard compressed files")

        # Slightly modified zstd.decompress function that breaks on EOF
        data = buf
        results = []
        while True:
            decomp = zstd.ZstdDecompressor()
            results.append(decomp.decompress(data))
            if decomp.eof:
                break
            data = decomp.unused_data
            if not data:
                break

        buf = b"".join(results)
    if encryption:
        # btrfs doesn't actually support extent encryption yet
        raise NotImplementedError("BTRFS extent encryption is not supported")

    return buf


def _lzo_worst_compress(size: int) -> int:
    return size + (size // 16) + 64 + 3
