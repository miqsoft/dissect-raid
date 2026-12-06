"""Ties a parsed :class:`~dissect.snapraid.content.ContentFile` together with the actual
member disks (raw disk images, read via ``dissect.extfs`` -- a separate, mature Dissect
package; this module does not reimplement ext4 parsing) and the parity file, to provide the
two capabilities this package exists for:

- :meth:`SnapraidArray.stale_files` -- offline staleness detection: which files the content
  file still names on some disk are missing from that disk's *live* directory listing.
- :meth:`SnapraidArray.recover_file` -- offline parity-based recovery: reconstruct a stale
  file's exact bytes by XORing the parity file against every other disk's live blocks at the
  same recorded parity-row positions, without running SnapRAID itself.
"""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import TYPE_CHECKING, BinaryIO, Literal, NamedTuple

from dissect.snapraid.content import Block, ContentFile, FileEntry
from dissect.snapraid.exceptions import RecoveryError
from dissect.snapraid.hash import block_hash, hash_unavailable_reason
from dissect.snapraid.parity import ParityFile

if TYPE_CHECKING:
    from dissect.extfs import ExtFS


class DiskSource:
    """Lazy, read-only access to one data disk's live ext4 filesystem. Kept separate from
    :class:`SnapraidArray` so the core content/parity parsing has no hard dependency on
    ``dissect.extfs`` -- only staleness detection and recovery, which actually need to read
    live filesystem bytes, do.
    """

    def __init__(self, image_path: Path):
        self.image_path = image_path
        self._fh: BinaryIO | None = None
        self._fs: ExtFS | None = None

    def _open(self) -> ExtFS:
        if self._fs is None:
            try:
                from dissect.extfs import ExtFS
            except ImportError as e:
                raise RecoveryError(
                    "dissect.extfs is required to read live disk content (staleness "
                    "detection / parity recovery) -- install the 'dev'/'test' extra"
                ) from e
            self._fh = self.image_path.open("rb")
            self._fs = ExtFS(self._fh)
        return self._fs

    def listdir_root(self) -> set[str]:
        entry = self._open().get("/")
        return set(entry.listdir().keys()) - {".", ".."}

    def open_file(self, path: str) -> BinaryIO:
        """Return a seekable read stream for ``path`` on this disk's live ext4 filesystem.
        Kept alive for as long as this ``DiskSource`` is (i.e. until :meth:`close`), since the
        underlying ``dissect.extfs`` file object holds a reference back to the disk image's
        own file handle.
        """
        entry = self._open().get("/" + path.lstrip("/"))
        return entry.open()

    def read_block(self, path: str, block_idx: int, block_size: int, file_size: int) -> bytes:
        """Read the ``block_idx``-th ``block_size``-byte block of ``path`` as it actually sits
        on this disk right now, zero-padding a short final block the same way SnapRAID pads
        the last (partial) block of a file when folding it into parity.
        """
        fh = self.open_file(path)
        offset = block_idx * block_size
        remaining = max(0, file_size - offset)
        want = min(block_size, remaining)
        fh.seek(offset)
        data = fh.read(want) if want else b""
        if len(data) < block_size:
            data = data + b"\x00" * (block_size - len(data))
        return data

    def read_block_ranges(
        self, path: str, block_idx: int, block_size: int, file_size: int, granule: int = 512
    ) -> tuple[bytes, list[tuple[int, int]]]:
        """:meth:`read_block` that does not give up on the whole block when part of it is unreadable.

        Returns ``(data, bad)``: ``data`` is the block zero-padded to ``block_size`` exactly as
        :meth:`read_block` pads it, and ``bad`` lists the block-relative byte ranges ``[start, end)``
        (within the file's bytes of this block) that could not be read -- zero in ``data``. The file's
        extents are read straight off the image through ``INode.dataruns()`` (the same runs the
        ``dissect.extfs`` file stream reads), not through that stream: the stream reads whole
        filesystem blocks, so one unreadable 512-byte sector would fail its whole 4 KiB block. A run
        that fails is re-read ``granule`` bytes at a time (block-relative granules), so ``bad`` is
        exact to the granule. Filesystem metadata (inode, extent tree) must read cleanly: an error
        there raises, as in :meth:`read_block`.
        """
        fs = self._open()
        inode = fs.get("/" + path.lstrip("/"))
        fs_bs = fs.block_size
        start = block_idx * block_size
        want = min(block_size, max(0, file_size - start))
        end = start + want
        out = bytearray(block_size)
        bad: list[tuple[int, int]] = []
        file_off = 0
        for blk, count in inode.dataruns():
            run_start, run_end = file_off, file_off + count * fs_bs
            file_off = run_end
            a, b = max(run_start, start), min(run_end, end)
            if a < b and blk is not None:  # a sparse run reads as zeros
                self._read_raw(out, a - start, blk * fs_bs + (a - run_start), b - a, granule, bad)
            if file_off >= end:
                break
        merged: list[tuple[int, int]] = []
        for s, e in sorted(bad):
            if merged and s <= merged[-1][1]:
                merged[-1] = (merged[-1][0], max(merged[-1][1], e))
            else:
                merged.append((s, e))
        return bytes(out), merged

    def _read_raw(self, out: bytearray, rel: int, img: int, n: int, granule: int, bad: list) -> None:
        fh = self._fh
        try:
            fh.seek(img)
            data = fh.read(n)
            if len(data) == n:
                out[rel : rel + n] = data
                return
        except OSError:
            pass
        pos = rel
        while pos < rel + n:
            step = min(granule - pos % granule, rel + n - pos)  # block-relative granule boundaries
            try:
                fh.seek(img + (pos - rel))
                data = fh.read(step)
            except OSError:
                data = None
            if data is not None and len(data) == step:
                out[pos : pos + step] = data
            else:
                bad.append((pos, pos + step))
            pos += step

    def close(self) -> None:
        if self._fh is not None:
            self._fh.close()
            self._fh = None
            self._fs = None


def _xor_into(acc: bytearray, data: bytes) -> None:
    n = len(acc)
    combined = int.from_bytes(bytes(acc), "little") ^ int.from_bytes(data, "little")
    acc[:] = combined.to_bytes(n, "little")


# Closed vocabulary of the check verdict of a recovered range: how far the served bytes could be
# checked. The other packages of this release use the same four strings. SnapRAID only produces the
# first and the third: it has no second parity to cross-check against here and serves no mirror copy.
VERDICT_CHECKSUM_VERIFIED = "block checksum verified"  # matched the content file's block hash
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


def rebuild_verdict(source: str, verified: bool | None) -> str | None:
    """The verdict of one recovered block or file span, from its ``source`` and ``verified``.

    A rebuild (``"reconstructed"`` or ``"reconstructed_partial"``) whose bytes matched the stored block
    hash is ``"block checksum verified"``; every other rebuild (no stored hash, hash algorithm not
    implemented, a partial block that cannot be hashed) is ``"unverifiable rebuild"``. A ``"direct"``
    read is not a recovery -- nothing was rebuilt or copied -- and a ``"failed"`` span served nothing,
    so both have no verdict (``None``).
    """
    if source in ("direct", "failed"):
        return None
    return VERDICT_CHECKSUM_VERIFIED if verified is True else VERDICT_UNVERIFIABLE_REBUILD


class UnrecoverableBlock(NamedTuple):
    """One block of a :meth:`SnapraidArray.recover_file_partial` target that could not be
    reconstructed. ``position`` is ``Block.position`` -- the parity-row index SnapRAID itself
    addresses blocks by -- not a byte offset, since this format has no byte-range/offset+length
    stream abstraction to speak of (unlike the striped RAID4/5/6/RAIDZ formats the other Dissect
    readers model).

    ``start``/``end`` narrow the failure to the byte range ``[start, end)`` of the block, counted
    from the block's first byte; ``end=None`` means "to the end of the file's bytes in this
    block". The default ``(0, None)`` is the whole block, which is what every failure was before
    parity rebuilds past the limit existed. A narrower range appears only together with a
    ``"reconstructed_partial"`` :class:`RecoveredBlock` for the rest of the same block.
    """

    position: int
    reason: str
    start: int = 0
    end: int | None = None


class RecoveredBlock(NamedTuple):
    """One block (or part of one) of a :meth:`SnapraidArray.recover_file_partial` target that came
    back. ``source`` is:

    - ``"direct"``: a plain read off ``disk_name``'s own live disk;
    - ``"reconstructed"``: the direct read failed (or the block's own disk isn't registered at
      all) and the whole block was XOR-reconstructed from parity + every other disk's live block
      at the same parity-row position;
    - ``"reconstructed_partial"``: only the byte range ``[start, end)`` of the block was rebuilt
      from parity. At least one other disk's block at this position is unknown too (its disk is
      missing, its read failed, or it failed its own hash check), so single parity has two
      unknowns there -- except past the end of every unknown co-owner's file bytes, where that
      co-owner contributes SnapRAID's zero padding. Those bytes are determined. The rest of the
      block, ``[0, start)``, is listed in ``.failures``.

    ``verified`` is the content-file block-hash check of a rebuilt block: ``True`` when the rebuilt
    bytes hash to the stored block hash, ``None`` when no check was possible (a partial block
    cannot be hashed; no stored hash; block state other than ``"blk"``; hash algorithm not
    implemented) -- ``detail`` says which. A rebuild whose hash does NOT match is never returned: it
    goes to ``.failures``. Direct reads are not hash-checked (``verified`` stays ``None``).
    ``PartialRecovery.unverified`` lists every rebuild that was not verified.

    Every block ends up in exactly one of ``.recovered``/``.failures``, except a partially rebuilt
    block, which has one entry in each (disjoint byte ranges). This format's coarse per-block
    granularity makes enumerating every block cheap (unlike the byte-range ``RecoveredRange`` /
    ``UnrecoverableRange`` of the sibling RAID-stream readers, which leave the normal case
    unenumerated).
    """

    position: int
    source: Literal["direct", "reconstructed", "reconstructed_partial"]
    detail: str
    start: int = 0
    end: int | None = None
    verified: bool | None = None

    @property
    def verdict(self) -> str | None:
        """How far the served bytes were checked, one of :data:`VERDICTS`: ``"block checksum verified"``
        for a rebuild whose bytes hash to the stored block hash, ``"unverifiable rebuild"`` for any other
        rebuild. ``None`` for a ``"direct"`` read, which is not a recovery (nothing was rebuilt).
        Derived from ``source`` and ``verified``, so it can never be empty for a rebuild.
        """
        return rebuild_verdict(self.source, self.verified)


class PartialRecovery(NamedTuple):
    """Result of :meth:`SnapraidArray.recover_file_partial`. ``data`` is always exactly
    ``target.size`` bytes, with every unrecoverable byte range left zero-filled and named in
    ``failures``. ``recovered`` names every block (or block range) that came back, and whether it
    was a plain direct read or required XOR reconstruction.
    """

    data: bytes
    failures: list[UnrecoverableBlock]
    recovered: list[RecoveredBlock]

    @property
    def outcome(self) -> str:
        """The read-level outcome: "normal" (no failures, every block read directly), "recovered" (fully recovered, but
        at least one block was XOR-reconstructed), or "partial" (some blocks unrecoverable --
        see ``.failures``).
        """
        if self.failures:
            return "partial"
        if any(r.source != "direct" for r in self.recovered):
            return "recovered"
        return "normal"

    @property
    def verdict(self) -> str:
        """Deprecated alias of :attr:`outcome`; emits a :class:`DeprecationWarning`. This is the read-level
        outcome, NOT the per-range ``verdict`` of a :class:`RecoveredRange`.
        """
        warnings.warn(
            "PartialRecovery.verdict is deprecated (it is the read-level outcome, not a range verdict); use .outcome",
            DeprecationWarning,
            stacklevel=2,
        )
        return self.outcome

    @property
    def unverified(self) -> list[RecoveredBlock]:
        """Every parity rebuild (whole or partial) that was NOT confirmed by the content file's
        block hash.
        """
        return [r for r in self.recovered if r.source != "direct" and r.verified is not True]

    @property
    def rebuilds(self) -> list[RecoveredBlock]:
        """Every recovered block that was rebuilt from parity, each with a non-empty ``verdict``
        (direct reads are not recoveries and are left out).
        """
        return [r for r in self.recovered if r.source != "direct"]


class FileSpan(NamedTuple):
    """One entry of :func:`file_spans`: the byte range ``[offset, offset + length)`` of the FILE (not
    of a block) that one :class:`UnrecoverableBlock` or :class:`RecoveredBlock` names. ``source`` is
    ``"failed"`` for a failure, else the recovery's source; ``verified`` and ``detail`` are the entry's
    own (a failure's ``detail`` is its reason).
    """

    offset: int
    length: int
    position: int
    source: str
    verified: bool | None
    detail: str

    @property
    def verdict(self) -> str | None:
        """As :attr:`RecoveredBlock.verdict`; ``None`` for a ``"failed"`` or ``"direct"`` span."""
        return rebuild_verdict(self.source, self.verified)


def file_spans(target: FileEntry, result: PartialRecovery, block_size: int) -> tuple[list[FileSpan], list[FileSpan]]:
    """``(failures, recovered)`` of a :meth:`SnapraidArray.recover_file_partial` result as FILE byte
    ranges, so a consumer never has to fall back to "a failed position fails its whole block".

    Since parity rebuilds past the limit, one block position can carry a failure for ``[0, lo)`` AND a
    ``"reconstructed_partial"`` recovery for ``[lo, end)``; a consumer that keys failures by position
    alone (``{f.position for f in result.failures}``) fails bytes the reader did return. This maps each
    entry's ``start``/``end`` (block-relative; ``end=None`` = the file's last byte in that block) onto
    the file: block ``i`` of ``target`` covers ``[i * block_size, min((i + 1) * block_size, size))``.
    An empty range (a block with no file bytes) is dropped. Pure arithmetic over the result: it reads
    nothing and changes nothing.
    """
    idx_of = {b.position: i for i, b in enumerate(target.blocks)}

    def span(x, source: str, verified: bool | None, detail: str) -> FileSpan | None:
        i = idx_of[x.position]
        tlen = max(0, min(block_size, target.size - i * block_size))
        s = x.start
        e = tlen if x.end is None else min(x.end, tlen)
        if e <= s:
            return None
        return FileSpan(i * block_size + s, e - s, x.position, source, verified, detail)

    fails = [sp for x in result.failures if (sp := span(x, "failed", None, x.reason)) is not None]
    recs = [sp for x in result.recovered if (sp := span(x, x.source, x.verified, x.detail)) is not None]
    return fails, recs


class SnapraidArray:
    """A SnapRAID array as seen from one already-parsed content file, plus the raw disk images
    needed to actually read/recover bytes.
    """

    def __init__(
        self,
        content: ContentFile,
        disk_images: dict[str, Path],
        parity_image: Path,
        parity_inner_path: str = "snapraid.parity",
    ):
        """``parity_image`` is the *raw disk image* backing the parity member disk, which --
        like every data disk in this project's corpus -- carries its own ordinary ext4
        filesystem; the actual parity blocks live in a plain file inside it
        (``parity_inner_path``, matching the ``parity /mnt/parity/snapraid.parity`` line of
        the array's ``snapraid.conf``). The content file records that split by filesystem
        UUID, not by name (see ``content.ParitySplit.path``, which upstream's own 'P'/'Q' tags
        leave blank/unknown for the deprecated single-split form this corpus uses) -- so the
        inner filename itself is *not* recoverable from the content file alone and must be
        supplied by the caller, exactly as SnapRAID itself needs it from ``snapraid.conf``.
        """
        self.content = content
        self.disk_images = disk_images
        self.parity_image = parity_image
        self.parity_inner_path = parity_inner_path
        self._sources: dict[str, DiskSource] = {}
        self._parity_source: DiskSource | None = None
        self._parity: ParityFile | None = None
        self._owner_index: dict[int, list[tuple[int, FileEntry, int]]] | None = None
        self._deleted_index: dict[int, list[int]] | None = None

    def _source(self, disk_name: str) -> DiskSource:
        if disk_name not in self._sources:
            if disk_name not in self.disk_images:
                raise RecoveryError(f"No disk image registered for disk '{disk_name}'")
            self._sources[disk_name] = DiskSource(self.disk_images[disk_name])
        return self._sources[disk_name]

    def _parity_file(self) -> ParityFile:
        if self._parity is None:
            self._parity_source = DiskSource(self.parity_image)
            fh = self._parity_source.open_file(self.parity_inner_path)
            self._parity = ParityFile(fh, self.content.block_size)
        return self._parity

    def stale_files(self) -> list[FileEntry]:
        """Files the content file still names on some disk, but whose path is no longer
        present in that disk's live root-directory listing -- the pre-sync staleness window
        this package targets (see README). Only checks the flat top-level directory, matching
        this project's own ``c5_snapraid`` fixture layout; nested paths are not walked.
        """
        stale = []
        for disk in self.content.disks:
            live = self._source(disk.name).listdir_root()
            for f in self.content.files_for_disk(disk.name):
                if "/" in f.path or f.path in live:
                    continue
                stale.append(f)
        return stale

    def recover_file(self, disk_name: str, path: str) -> bytes:
        """Reconstruct a stale file's exact bytes by XORing, for each of its recorded blocks,
        the parity file's block at that position against every *other* disk's live block at
        the same position -- the single-parity RAID4/5-style invariant SnapRAID's own parity
        maintains (parity[p] == XOR of every disk's block at row p), solved here for the one
        disk that's missing.

        Only parity level 0 (single parity) is supported -- see README for why level >= 1
        (multi-disk Reed-Solomon, RAID6-style) is out of scope.
        """
        target = self.content.get_file(disk_name, path)
        if target is None:
            raise RecoveryError(f"Content file has no record of '{disk_name}:{path}'")
        if 0 not in self.content.parity_levels:
            raise RecoveryError("Content file records no parity level 0 -- nothing to recover from")

        block_size = self.content.block_size
        parity = self._parity_file()
        disks_by_index = {d.mapping_index: d for d in self.content.disks}
        out = bytearray()

        for block in target.blocks:
            acc = bytearray(parity.read_block(block.position))
            for owner_disk_index, owner_file, owner_idx in self.content.block_owners_at(block.position):
                if owner_file is target:
                    continue
                owner_disk = disks_by_index[owner_disk_index]
                live_bytes = self._source(owner_disk.name).read_block(
                    owner_file.path, owner_idx, block_size, owner_file.size
                )
                _xor_into(acc, live_bytes)
            out.extend(acc)

        return bytes(out[: target.size])

    def _owners_at(self, position: int) -> list[tuple[int, FileEntry, int]]:
        """``ContentFile.block_owners_at``, from an index built once (same owners, same order)."""
        if self._owner_index is None:
            index: dict[int, list[tuple[int, FileEntry, int]]] = {}
            for f in self.content.files:
                for idx, block in enumerate(f.blocks):
                    index.setdefault(block.position, []).append((f.disk_index, f, idx))
            self._owner_index = index
        return self._owner_index.get(position, [])

    def _deleted_at(self, position: int) -> list[int]:
        """Mapping indices of the disks with a DELETED block (``'h'``/``'o'``) at ``position``."""
        if self._deleted_index is None:
            index: dict[int, list[int]] = {}
            for disk_index, pos in self.content.deleted_blocks:
                index.setdefault(pos, []).append(disk_index)
            self._deleted_index = index
        return self._deleted_index.get(position, [])

    def _verify(self, block: Block, data: bytes) -> tuple[bool | None, str]:
        """Check ``data`` (the file's bytes of this block, unpadded) against the content file's
        stored hash of ``block``: ``(True|False, why)``, or ``(None, why)`` if no check is possible.
        """
        if block.hash is None:
            return None, f"UNVERIFIED: no hash stored for this block (state {block.state!r})"
        if block.state != "blk":
            return None, (f"UNVERIFIED: block state {block.state!r}, so its stored hash need not be of the "
                          "data parity holds")
        if not any(block.hash):
            return None, "UNVERIFIED: the stored hash is all zero"
        h = block_hash(self.content.hash_algo, self.content.hash_seed, data, len(block.hash))
        if h is None:
            return None, "UNVERIFIED: " + hash_unavailable_reason(self.content.hash_algo, self.content.hash_seed)
        if h == block.hash:
            return True, f"hash-verified ({self.content.hash_algo} == the content file's block hash)"
        return False, f"{self.content.hash_algo} does NOT match the content file's block hash"

    def recover_file_partial(self, disk_name: str, path: str, granule: int | None = 512) -> PartialRecovery:
        """Like :meth:`recover_file`, but reconstructs each block independently, and -- unlike
        ``recover_file`` -- first tries a plain direct read of the target's own block off
        ``disk_name`` itself before falling back to XOR reconstruction. For a live, non-stale
        file (the common case: most files on a healthy array were never touched by
        :meth:`stale_files`), this means every block is simply read directly, with no parity
        image access at all -- ``_parity_file()`` is opened lazily, only the first time a block
        actually needs the fallback, so a live file recovers even if the parity image happens to
        be unreadable.

        A block whose *reconstruction* fails too (an unreadable path/disk among the *other* disks
        it depends on) is recorded as an :class:`UnrecoverableBlock` and left zero-filled in the
        returned bytes, instead of the whole call raising and discarding every block already
        recovered -- the same all-or-nothing gap already closed this way in ``dissect.volume``,
        ``dissect.zfs``, and ``dissect.btrfs``'s degraded-read paths.

        PAST THE LIMIT. With single parity a position with two unknown blocks is not solvable as a
        whole -- but SnapRAID folds every file's last block into parity zero-padded, and a disk with
        no block at a position contributes nothing. So at byte ``j`` of a position, the unknowns
        are only the unknown blocks whose file bytes reach ``j``. Where the target is the only one,
        parity XOR the known blocks determines byte ``j``. Such a block comes back as a
        ``"reconstructed_partial"`` range ``[lo, end)`` (``lo`` = the furthest any other unknown
        block's file bytes reach) plus an :class:`UnrecoverableBlock` for ``[0, lo)``. Every known
        co-owner that reaches into ``[lo, end)`` is first checked against its own stored block hash
        (it must still hold the data parity was computed from); one that fails is treated as
        unknown. A partial rebuild cannot itself be hash-checked, so it is always ``verified=None``.

        VERIFICATION. A whole-block rebuild is checked against the target block's stored hash
        (SnapRAID's spooky2; see :mod:`dissect.snapraid.hash`). A match is ``verified=True``; a
        mismatch is a failure, not a returned block; no possible check is ``verified=None`` with the
        reason in ``detail``.

        DELETED BLOCKS. A disk with a deleted-but-still-in-parity block at the position
        (``ContentFile.deleted_blocks``) is an unknown contribution to the whole block.

        PER SECTOR (``granule``, default 512; ``None`` = whole blocks only, the earlier
        behaviour). An unreadable SECTOR is not an unknown BLOCK: SnapRAID's
        parity is a byte-wise XOR, so byte ``j`` of the target is lost only where the target AND a
        second contribution (the parity, or a co-owner whose file bytes reach ``j``) are unreadable at
        ``j``. Whenever the whole-block path above would leave any byte of a block unreturned (the
        parity block does not read, or a co-owner does not), the block is redone by
        :meth:`_recover_block_ranges`: every contribution is read range by range
        (:meth:`DiskSource.read_block_ranges`, exact to ``granule``), and each byte range of the
        target comes back ``"direct"`` where its own sectors read, rebuilt where the parity and every
        co-owner reaching it read, and is a failure only where two contributions are unreadable at
        once. A block that ends up complete is checked against its block hash (``verified=True``,
        source ``"reconstructed"`` for its rebuilt ranges; a mismatch fails the whole block); an
        incomplete one keeps the whole-block rules (fully readable co-owners used in a rebuild must pass their
        own hash; rebuilt ranges ``"reconstructed_partial"``, ``verified=None``). A block may then
        have several entries in ``.recovered`` and ``.failures``, with disjoint byte ranges.
        """
        target = self.content.get_file(disk_name, path)
        if target is None:
            raise RecoveryError(f"Content file has no record of '{disk_name}:{path}'")
        if 0 not in self.content.parity_levels:
            raise RecoveryError("Content file records no parity level 0 -- nothing to recover from")

        block_size = self.content.block_size
        disks_by_index = {d.mapping_index: d for d in self.content.disks}
        out = bytearray(len(target.blocks) * block_size)
        failures: list[UnrecoverableBlock] = []
        recovered: list[RecoveredBlock] = []
        parity: ParityFile | None = None  # opened lazily -- only if a block actually needs it

        for i, block in enumerate(target.blocks):
            base = i * block_size
            tlen = max(0, min(block_size, target.size - base))  # the target's file bytes in this block
            # Called inside this per-block try, not hoisted above the loop: recovering a
            # genuinely destroyed target disk never requires that disk's own image to be
            # registered at all (it's always skipped in the owner-XOR loop below), so hoisting
            # this call would make an unregistered target disk crash the whole call with
            # RecoveryError instead of cleanly falling through to XOR reconstruction.
            try:
                direct_bytes = self._source(disk_name).read_block(target.path, i, block_size, target.size)
            except (OSError, RecoveryError):
                direct_bytes = None

            if direct_bytes is not None:
                out[base : base + block_size] = direct_bytes
                recovered.append(
                    RecoveredBlock(block.position, "direct", f"read directly from {disk_name}:{target.path}")
                )
                continue

            try:
                if parity is None:
                    parity = self._parity_file()
                parity_bytes = parity.read_block(block.position)
            except (OSError, RecoveryError) as e:
                if granule:
                    self._take_ranges(out, failures, recovered, target, disk_name, i, block, granule)
                    continue
                failures.append(UnrecoverableBlock(block.position, str(e)))
                continue

            # every other contribution to this parity row: known (read) or unknown (with how far
            # its file bytes reach into the block -- beyond that it is zero padding)
            known: list[tuple[str, Block, bytes, int]] = []  # (label, owner block, live bytes, valid len)
            unknown: list[tuple[str, int]] = []  # (label, valid len)
            first_error: str | None = None
            for owner_disk_index, owner_file, owner_idx in self._owners_at(block.position):
                if owner_file is target:
                    continue
                owner_disk = disks_by_index[owner_disk_index]
                label = f"{owner_disk.name}:{owner_file.path}"
                olen = max(0, min(block_size, owner_file.size - owner_idx * block_size))
                try:
                    live_bytes = self._source(owner_disk.name).read_block(
                        owner_file.path, owner_idx, block_size, owner_file.size
                    )
                except (OSError, RecoveryError) as e:
                    if first_error is None:
                        first_error = str(e)
                    unknown.append((label, olen))
                    continue
                known.append((label, owner_file.blocks[owner_idx], live_bytes, olen))
            for d_idx in self._deleted_at(block.position):
                if d_idx != target.disk_index:
                    name = disks_by_index[d_idx].name if d_idx in disks_by_index else f"disk index {d_idx}"
                    unknown.append((f"{name}: deleted block still in parity", block_size))
                    if first_error is None:
                        first_error = (f"disk {name} has a deleted block at position {block.position} whose old "
                                       "data parity still holds")

            if not unknown:
                acc = bytearray(parity_bytes)
                for _label, _blk, live_bytes, _olen in known:
                    _xor_into(acc, live_bytes)
                verified, why = self._verify(block, bytes(acc[:tlen]))
                if verified is False:
                    failures.append(UnrecoverableBlock(
                        block.position,
                        f"XOR rebuild from parity + {len(known)} other disk(s) rejected: {why} (parity or a "
                        "co-owner's live block is not the data SnapRAID synced)",
                    ))
                    continue
                out[base : base + block_size] = acc
                recovered.append(RecoveredBlock(
                    block.position, "reconstructed",
                    f"XOR-reconstructed from parity + {len(known)} other disk(s); {why}", 0, None, verified,
                ))
                continue

            # Past the limit: bytes at or beyond `lo` have no unknown but the target. A known
            # co-owner reaching into that range must pass its own hash check (else it is unknown).
            rejected: list[str] = []
            rejected_idx: set[int] = set()
            n_checked = n_ok = 0
            checked: set[int] = set()
            while True:
                lo = max(olen for _label, olen in unknown)
                if lo >= tlen:
                    break
                moved = False
                for k, (label, oblk, live_bytes, olen) in enumerate(known):
                    if k in checked or olen <= lo:
                        continue
                    checked.add(k)
                    ok, why = self._verify(oblk, live_bytes[:olen])
                    n_checked += 1
                    if ok is False:
                        rejected.append(f"{label} ({why})")
                        rejected_idx.add(k)
                        unknown.append((label, olen))
                        moved = True
                    elif ok:
                        n_ok += 1
                if not moved:
                    break
            known = [x for k, x in enumerate(known) if k not in rejected_idx]
            unknown_labels = ", ".join(label for label, _ in unknown)
            if granule:  # some byte of this block is not returned whole-block: redo it per sector
                self._take_ranges(out, failures, recovered, target, disk_name, i, block, granule)
                continue
            if lo >= tlen:
                failures.append(UnrecoverableBlock(
                    block.position,
                    first_error if first_error is not None and not rejected else
                    f"co-owner(s) {unknown_labels} unknown; rejected: {'; '.join(rejected)}",
                ))
                continue

            acc = bytearray(parity_bytes)
            for _label, _blk, live_bytes, olen in known:
                if olen > lo:  # a co-owner that ends at or before `lo` is zero in [lo, tlen)
                    _xor_into(acc, live_bytes)
            out[base + lo : base + tlen] = acc[lo:tlen]
            n_used = sum(1 for x in known if x[3] > lo)
            failures.append(UnrecoverableBlock(
                block.position,
                f"bytes [0:{lo}) of this block: two or more unknowns under single parity (co-owner(s) "
                f"{unknown_labels} unknown; first error: {first_error})"
                + (f"; rejected by their own hash: {'; '.join(rejected)}" if rejected else ""),
                0, lo,
            ))
            recovered.append(RecoveredBlock(
                block.position, "reconstructed_partial",
                f"bytes [{lo}:{tlen}) of this block XOR-rebuilt from parity + {n_used} other disk(s): every "
                f"unknown co-owner ({unknown_labels}) ends at or before byte {lo} of this block (zero padding "
                f"beyond); co-owners reaching into the range hash-verified: {n_ok} of {n_checked}; UNVERIFIED: "
                "a partial block cannot be checked against its block hash",
                lo, tlen, None,
            ))

        return PartialRecovery(bytes(out[: target.size]), failures, recovered)

    # -- per-sector reconstruction ------------------------------------------------------------

    def _take_ranges(self, out, failures, recovered, target, disk_name, i, block, granule) -> None:
        data, fails, recs = self._recover_block_ranges(target, disk_name, i, block, granule)
        bs = self.content.block_size
        out[i * bs : (i + 1) * bs] = data
        failures.extend(fails)
        recovered.extend(recs)

    def _ranges_of(self, disk_name: str, path: str, idx: int, size: int, granule: int):
        """(block bytes, unreadable block-relative ranges, error of a wholly unreadable block or None)."""
        bs = self.content.block_size
        want = max(0, min(bs, size - idx * bs))
        try:
            src = self._source(disk_name)
            fn = getattr(src, "read_block_ranges", None)
            if fn is None:  # a source without ranged reads: the whole block, or nothing
                return src.read_block(path, idx, bs, size), [], None
            data, bad = fn(path, idx, bs, size, granule)
            return data, bad, None
        except (OSError, RecoveryError) as e:
            return bytes(bs), ([(0, want)] if want else []), str(e)

    def _parity_ranges(self, position: int, granule: int):
        bs = self.content.block_size
        try:
            parity = self._parity_file()
        except (OSError, RecoveryError) as e:
            return bytes(bs), [(0, bs)], str(e)
        src = self._parity_source
        try:
            if isinstance(src, DiskSource):  # sector-exact, straight off the parity disk's extents
                data, bad = src.read_block_ranges(self.parity_inner_path, position, bs, parity.size, granule)
                return data, bad, None
            return parity.read_block(position), [], None
        except (OSError, RecoveryError) as e:
            if isinstance(src, DiskSource):
                return bytes(bs), [(0, bs)], str(e)
            first = str(e)
        # an injected ParityFile: granule reads through its own handle
        buf, bad = bytearray(bs), []
        for g in range(0, bs, granule):
            off = position * bs + g
            n = min(granule, bs - g)
            if off >= parity.size:
                continue
            try:
                parity.fh.seek(off)
                d = parity.fh.read(n)
                buf[g : g + len(d)] = d
            except OSError:
                bad.append((g, g + n))
        return bytes(buf), bad, (first if bad == [(0, bs)] else None)

    def _recover_block_ranges(self, target: FileEntry, disk_name: str, i: int, block: Block, granule: int):
        """Block ``i`` of ``target``, byte range by byte range (see :meth:`recover_file_partial`)."""
        bs = self.content.block_size
        pos = block.position
        tlen = max(0, min(bs, target.size - i * bs))
        disks_by_index = {d.mapping_index: d for d in self.content.disks}

        tdata, tbad, _terr = self._ranges_of(disk_name, target.path, i, target.size, granule)
        pdata, pbad, perr = self._parity_ranges(pos, granule)
        cos = []  # [label, Block|None, data, bad, olen, error]
        for owner_disk_index, owner_file, owner_idx in self._owners_at(pos):
            if owner_file is target:
                continue
            name = disks_by_index[owner_disk_index].name
            olen = max(0, min(bs, owner_file.size - owner_idx * bs))
            data, bad, err = self._ranges_of(name, owner_file.path, owner_idx, owner_file.size, granule)
            cos.append([f"{name}:{owner_file.path}", owner_file.blocks[owner_idx], data, bad, olen, err])
        for d_idx in self._deleted_at(pos):
            if d_idx != target.disk_index:
                name = disks_by_index[d_idx].name if d_idx in disks_by_index else f"disk index {d_idx}"
                cos.append([f"{name}: deleted block still in parity", None, bytes(bs), [(0, bs)], bs,
                            f"disk {name} has a deleted block at position {pos} whose old data parity still holds"])

        def hit(ranges, a, b):
            return any(s < b and e > a for s, e in ranges)

        acc = bytearray(pdata)
        for c in cos:
            _xor_into(acc, c[2])  # beyond a co-owner's file end its bytes are zero padding

        rejected: list[str] = []
        checked: set[int] = set()
        n_checked = n_ok = 0
        while True:
            cuts = {0, tlen}
            for ranges in [tbad, pbad] + [c[3] for c in cos]:
                for s, e in ranges:
                    cuts.update((min(s, tlen), min(e, tlen)))
            for c in cos:
                cuts.add(min(c[4], tlen))
            cuts = sorted(cuts)
            spans = []  # [a, b, kind, unknown labels]
            for a, b in zip(cuts, cuts[1:]):
                if b <= a:
                    continue
                if not hit(tbad, a, b):
                    kind, unk = "direct", []
                else:
                    unk = (["parity"] if hit(pbad, a, b) else []) + [c[0] for c in cos if a < c[4] and hit(c[3], a, b)]
                    kind = "fail" if unk else "rebuild"
                if spans and spans[-1][2] == kind and spans[-1][1] == a:
                    spans[-1][1] = b
                    spans[-1][3] += [u for u in unk if u not in spans[-1][3]]
                else:
                    spans.append([a, b, kind, list(unk)])
            complete = not any(sp[2] == "fail" for sp in spans)
            rebuilt = [(a, b) for a, b, k, _u in spans if k == "rebuild"]
            if complete or not rebuilt:
                break
            # an incomplete block: a fully read co-owner that a rebuilt range uses must pass its own hash
            moved = False
            for k, c in enumerate(cos):
                if c[1] is None or c[3] or c[5] is not None or k in checked:
                    continue
                if not any(a < c[4] for a, _b in rebuilt):
                    continue
                checked.add(k)
                ok, why = self._verify(c[1], c[2][: c[4]])
                n_checked += 1
                if ok is False:
                    rejected.append(f"{c[0]} ({why})")
                    c[3] = [(0, c[4])]
                    moved = True
                elif ok:
                    n_ok += 1
            if not moved:
                break

        out = bytearray(bs)
        out[:tlen] = tdata[:tlen]
        fails: list[UnrecoverableBlock] = []
        recs: list[RecoveredBlock] = []
        n_co = len([c for c in cos if c[1] is not None])
        whole = len(spans) == 1  # one kind over the block's whole file bytes: the whole-block shapes
        if complete and rebuilt:
            for a, b in rebuilt:
                out[a:b] = acc[a:b]
            verified, why = self._verify(block, bytes(out[:tlen]))
            if verified is False:
                return bytes(bs), [UnrecoverableBlock(pos, (
                    f"XOR rebuild from parity + {n_co} other disk(s) rejected: {why} (parity or a co-owner's live "
                    "block is not the data SnapRAID synced)"))], []
            for a, b, kind, _u in spans:
                if kind == "direct":
                    recs.append(RecoveredBlock(pos, "direct", f"bytes [{a}:{b}) read directly from {disk_name}:"
                                               f"{target.path} (sector-granular)", a, b))
                elif whole:
                    recs.append(RecoveredBlock(pos, "reconstructed", (
                        f"XOR-reconstructed from parity + {n_co} other disk(s); {why}"), 0, None, verified))
                else:
                    recs.append(RecoveredBlock(pos, "reconstructed", (
                        f"bytes [{a}:{b}) XOR-rebuilt from parity + {n_co} other disk(s), sector-granular (the "
                        f"target is unreadable there, every other contribution readable); whole block {why}"),
                        a, b, verified))
            return bytes(out), fails, recs
        rej = f"; rejected by their own hash: {'; '.join(rejected)}" if rejected else ""
        partial_co = [c[0] for c in cos if c[3] and c[5] is None and c[3] != [(0, c[4])]]
        errs = [e for e in [perr] + [c[5] for c in cos] if e]  # whole-block first_error: not the target's own
        for a, b, kind, unk in spans:
            if kind == "direct":
                recs.append(RecoveredBlock(pos, "direct", f"bytes [{a}:{b}) read directly from {disk_name}:"
                                           f"{target.path} (sector-granular)", a, b))
            elif kind == "rebuild":
                out[a:b] = acc[a:b]
                recs.append(RecoveredBlock(pos, "reconstructed_partial", (
                    f"bytes [{a}:{b}) of this block XOR-rebuilt from parity + {n_co} other disk(s): the target is the "
                    f"only unreadable contribution there (sector-granular; an unknown co-owner contributes zero "
                    f"padding past its file's end); co-owners reaching into the range hash-verified: {n_ok} of "
                    f"{n_checked}{rej}; UNVERIFIED: an incomplete block cannot be checked against its block hash"
                    + (f"; co-owner(s) only partly readable, used unverified: {', '.join(partial_co)}" if partial_co
                       else "")), a, b, None))
            else:
                reason = (f"bytes [{a}:{b}) of this block: two or more unknowns under single parity (the target and "
                          f"{', '.join(unk)} unreadable there; first error: {errs[0] if errs else None}){rej}")
                if whole:
                    fails.append(UnrecoverableBlock(pos, errs[0] if errs and not rejected else reason))
                else:
                    fails.append(UnrecoverableBlock(pos, reason, a, b))
        return bytes(out), fails, recs

    def close(self) -> None:
        for source in self._sources.values():
            source.close()
        if self._parity_source is not None:
            self._parity_source.close()

    def __enter__(self) -> SnapraidArray:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()
