# References:
# - module/zfs/vdev_mirror.c in OpenZFS: vdev_mirror_map_init() gives every child of a mirror
#   top-level vdev one mirror_child_t whose mc_offset is the zio's own io_offset -- every child
#   holds the whole block at the same vdev-relative offset (no column map, no parity). A read goes
#   to one child (vdev_mirror_child_select); when it fails or its checksum does not verify,
#   vdev_mirror_io_done() retries the remaining children ("mm_tried") before giving up.
# - module/zfs/zio.c (zio_ddt_read / zio_read_bp_init / zio_vdev_io_done path): ditto copies (the
#   blkptr's DVAs) are tried in order when every child of one DVA failed.
# - include/sys/fs/zfs.h: VDEV_TYPE_MIRROR = "mirror".
"""Per-block survivor reads from a ZFS **mirror** top-level vdev.

A mirror vdev has no RAIDZ column map: each of its ``nchildren`` children stores the complete
block at ``dva.offset`` (vdev-relative; :data:`~dissect.zfs.c_zfs.VDEV_LABEL_START_SIZE` and the
partition offset are the caller's ``children`` handles' concern, exactly as for
:func:`dissect.zfs.raidz.read_row`). :func:`read_block` is the mirror counterpart of the RAIDZ
per-block read: any child holding a checksum-verified copy of any DVA serves the block. A copy is
believed only once its checksum matches the blkptr's -- a child whose copy is damaged or stale
is skipped, not served -- and every refused copy is named in :attr:`MirrorRead.rejected`.

``nparity`` does not exist on a mirror vdev_tree node (only ``raidz``/``draid`` carry it); a
mirror of ``n`` children tolerates ``n - 1`` missing children (:class:`~dissect.zfs.vdev.MirrorInfo`).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, BinaryIO, Callable, NamedTuple

from dissect.zfs.blockptr import ZIO_CHECKSUM_FLETCHER_4
from dissect.zfs.draid_stream import fletcher4
from dissect.zfs.raidz import MIN_READ_SECTOR, VERDICT_CHECKSUM_VERIFIED, VERDICT_UNVERIFIED_COPY

if TYPE_CHECKING:
    from dissect.zfs.blockptr import BlockPointer


class MirrorCopy(NamedTuple):
    """One physical copy of a block: ditto copy ``dva_index`` on mirror child ``devidx``."""

    dva_index: int
    devidx: int
    offset: int
    size: int


@dataclass
class MirrorRead:
    """Result of :func:`read_block`.

    ``data`` is the block's ``psize`` bytes (still compressed) from the first copy that verified,
    or ``None`` when no copy did. ``checksum_ok`` is ``True`` for a verified copy, ``None`` when the
    blkptr's checksum algorithm is not one this module verifies (the copy is then the first one
    readable, and the caller must say so), and ``False`` when every readable copy was refused.

    ``recovered`` lists the bytes of ``data`` served from a copy other than the first one (DVA 0 on
    child 0, the copy the reader tries first), for whatever reason the first copy did not serve them
    (its child missing, its read failed, or it failed its checksum). Bytes served from the first
    copy are not listed.
    """

    data: bytes | None
    dva_index: int | None = None
    devidx: int | None = None
    checksum_ok: bool | None = None
    rejected: list[str] = field(default_factory=list)
    #: copies whose child was not among the given children (missing member)
    missing: list[MirrorCopy] = field(default_factory=list)
    #: (block-relative offset, length, reason) of the psize bytes that NO copy could supply
    #: (:func:`read_block_tolerant` only; ``data`` is then zero there and ``checksum_ok`` is None)
    failures: list[tuple[int, int, str]] = field(default_factory=list)
    #: ``data`` was assembled sector by sector from more than one copy (:func:`read_block_tolerant`)
    pieced: bool = False
    #: (block-relative offset, length, detail, verdict) of the psize bytes of ``data`` served from a
    #: copy other than the first one (:func:`mirror_copies` order). ``verdict`` is
    #: ``"block checksum verified"`` when the blkptr's checksum verified the served block, else
    #: ``"unverified copy"`` (the same strings as :data:`dissect.zfs.raidz.VERDICTS`).
    recovered: list[tuple[int, int, str, str]] = field(default_factory=list)


def mirror_copies(bp: BlockPointer, ashift: int, nchildren: int) -> list[MirrorCopy]:
    """Every physical copy of ``bp``: each DVA on each of the ``nchildren`` children, DVA-major.

    ``size`` is ``psize`` rounded up to the sector (what the allocator wrote); the checksum covers
    only the first ``psize`` bytes.
    """
    if bp.embedded:
        raise ValueError("an embedded blkptr has no DVA; read its payload")
    size = bp.aligned_psize(ashift)
    return [MirrorCopy(dva.index, child, dva.offset, size) for dva in bp.dvas for child in range(nchildren)]


def _copy_name(copy: MirrorCopy) -> str:
    return f"dva{copy.dva_index} child {copy.devidx}"


def _copy_detail(first: MirrorCopy, used: MirrorCopy) -> str:
    return f"first copy {_copy_name(first)} unavailable/unreadable/refused, used mirror copy {_copy_name(used)}"


def _copy_verdict(checksum_ok: bool | None) -> str:
    return VERDICT_CHECKSUM_VERIFIED if checksum_ok is True else VERDICT_UNVERIFIED_COPY


def read_block(
    bp: BlockPointer,
    children: dict[int, BinaryIO | None],
    ashift: int,
    nchildren: int,
    checksum: Callable[[bytes], tuple[int, int, int, int]] = fletcher4,
) -> MirrorRead:
    """Read ``bp`` from whichever mirror child holds a checksum-verified copy.

    Args:
        bp: The block pointer (not embedded, not a hole).
        children: ``devidx -> file-like`` positioned so that offset 0 is the child's vdev data area
            (after the two front labels and the boot block); ``None`` or absent = missing child.
        ashift: The vdev's ashift.
        nchildren: The mirror's width (``len(vdev_tree["children"])``), present or not.
        checksum: fletcher-4 implementation (``data -> (a, b, c, d)``); a faster one may be passed.

    Copies are tried DVA by DVA, child by child in ``devidx`` order. Gang DVAs are refused (their
    DVA addresses a gang header, not the data).
    """
    out = MirrorRead(data=None)
    verifiable = bp.checksum == ZIO_CHECKSUM_FLETCHER_4 and bp.cksum is not None
    readable_seen = False
    copies = mirror_copies(bp, ashift, nchildren)
    for copy in copies:
        dva = next(d for d in bp.dvas if d.index == copy.dva_index)
        if dva.gang:
            out.rejected.append(f"dva{copy.dva_index}: gang block, not supported")
            continue
        fh = children.get(copy.devidx)
        if fh is None:
            out.missing.append(copy)
            continue
        try:
            fh.seek(copy.offset)
            raw = fh.read(copy.size)
        except OSError as e:
            out.rejected.append(f"dva{copy.dva_index} child {copy.devidx} (0x{copy.offset:x}): read failed: {e}")
            continue
        if len(raw) < bp.psize:
            out.rejected.append(
                f"dva{copy.dva_index} child {copy.devidx} (0x{copy.offset:x}): short read {len(raw)} < {bp.psize}"
            )
            continue
        raw = raw[: bp.psize]
        readable_seen = True
        if not verifiable:
            out.data, out.dva_index, out.devidx, out.checksum_ok = raw, copy.dva_index, copy.devidx, None
            _tag_whole(out, copies[0], copy)
            return out
        if checksum(raw) == tuple(bp.cksum):
            out.data, out.dva_index, out.devidx, out.checksum_ok = raw, copy.dva_index, copy.devidx, True
            _tag_whole(out, copies[0], copy)
            return out
        out.rejected.append(
            f"dva{copy.dva_index} child {copy.devidx} (0x{copy.offset:x}): fletcher4 does not match the blkptr"
        )
    out.checksum_ok = False if readable_seen else None
    return out


def _tag_whole(out: MirrorRead, first: MirrorCopy, used: MirrorCopy) -> None:
    """Record the whole served block in ``out.recovered`` when ``used`` is not the first copy."""
    if used != first:
        out.recovered = [(0, len(out.data), _copy_detail(first, used), _copy_verdict(out.checksum_ok))]


def _read_piece(
    children: dict[int, BinaryIO | None], copies: list[MirrorCopy], off: int, n: int, errors: list[str]
) -> tuple[bytes, MirrorCopy] | None:
    """Bytes ``[off, off + n)`` of the block and the copy that served them, from the first copy that
    reads them, else ``None``."""
    for copy in copies:
        fh = children[copy.devidx]
        try:
            fh.seek(copy.offset + off)
            got = fh.read(n)
        except OSError as e:
            errors.append(f"dva{copy.dva_index} child {copy.devidx}: {e}")
            continue
        if len(got) == n:
            return got, copy
        errors.append(f"dva{copy.dva_index} child {copy.devidx}: short read {len(got)} < {n}")
    return None


def read_block_tolerant(
    bp: BlockPointer,
    children: dict[int, BinaryIO | None],
    ashift: int,
    nchildren: int,
    checksum: Callable[[bytes], tuple[int, int, int, int]] = fletcher4,
    min_sector: int = MIN_READ_SECTOR,
) -> MirrorRead:
    """:func:`read_block`, then survivors per SECTOR across the copies when no copy reads whole.

    ``read_block`` serves a copy whole or refuses it whole. But a disk fails in sectors, and every
    copy of a mirror holds the block at the same offset: when each copy has an unreadable sector
    somewhere -- at different places -- every byte of the block is still on some readable sector
    (OpenZFS's vdev_mirror_io_done() retries the other children; a scrub repairs per I/O). Refusing
    the whole block then reports bytes as lost that every copy but one still holds. Here, when
    :func:`read_block` served nothing:

    1. Only copies whose READ failed are candidates. A copy that read whole and did not match the
       blkptr's checksum is known wrong (stale or damaged) and contributes nothing.
    2. Each ``1 << ashift`` sector of the block is taken from the first candidate that reads it; a
       sector no candidate reads whole is re-tried in ``min_sector`` pieces (default 512, the
       logical block a failing medium reports in), each from the first candidate that reads it.
    3. Every byte covered: the assembled block is checked against the blkptr's checksum (when the
       algorithm is verifiable) and served with ``pieced=True`` -- or refused if it does not match.
       Some piece unreadable on every candidate: the readable pieces are served literally,
       ``checksum_ok=None`` (a partial block cannot be verified), and the unreadable ones are listed
       in ``failures`` -- a byte is there iff no candidate copy reads its ``min_sector`` piece.

    Pieces served from a copy other than the first one (:func:`mirror_copies` order) are listed in
    ``recovered`` (adjacent pieces coalesced, the first piece's detail kept), with verdict
    ``"block checksum verified"`` when the assembled block matched the blkptr's checksum and
    ``"unverified copy"`` otherwise.
    """
    res = read_block(bp, children, ashift, nchildren, checksum)
    if res.data is not None:
        return res
    verifiable = bp.checksum == ZIO_CHECKSUM_FLETCHER_4 and bp.cksum is not None
    # read_block names each refused copy "dva<i> child <c> (0x...): <why>"; only read failures stay
    refused = {r.split(" (")[0] for r in res.rejected if "read failed" not in r}
    cands = []
    all_copies = mirror_copies(bp, ashift, nchildren)
    first = all_copies[0] if all_copies else None
    for copy in all_copies:
        dva = next(d for d in bp.dvas if d.index == copy.dva_index)
        if dva.gang or children.get(copy.devidx) is None:
            continue
        if f"dva{copy.dva_index} child {copy.devidx}" in refused:
            continue
        cands.append(copy)
    if not cands:
        return res
    size = cands[0].size
    sector = 1 << ashift
    refine = 0 < min_sector < sector and sector % min_sector == 0
    buf = bytearray(size)
    holes: list[tuple[int, int, str]] = []
    served: list[tuple[int, int, str]] = []  # (offset, length, detail) of pieces from a non-first copy

    def took(po: int, pn: int, copy: MirrorCopy) -> None:
        if copy == first:
            return
        if served and served[-1][0] + served[-1][1] == po:
            served[-1] = (served[-1][0], served[-1][1] + pn, served[-1][2])
        else:
            served.append((po, pn, _copy_detail(first, copy)))

    def hole(po: int, pn: int, why: str) -> None:
        if holes and holes[-1][0] + holes[-1][1] == po:
            holes[-1] = (holes[-1][0], holes[-1][1] + pn, holes[-1][2])
        else:
            holes.append((po, pn, why))

    for off in range(0, size, sector):
        n = min(sector, size - off)
        errors: list[str] = []
        got = _read_piece(children, cands, off, n, errors)
        if got is not None:
            buf[off : off + n] = got[0]
            took(off, n, got[1])
            continue
        if not refine:
            hole(off, n, "no copy readable: " + "; ".join(errors))
            continue
        for po in range(off, off + n, min_sector):
            pn = min(min_sector, off + n - po)
            perr: list[str] = []
            pg = _read_piece(children, cands, po, pn, perr)
            if pg is not None:
                buf[po : po + pn] = pg[0]
                took(po, pn, pg[1])
            else:
                hole(po, pn, f"no copy readable ({min_sector}-byte pieces): " + "; ".join(perr))
    psize = bp.psize
    holes = [(o, min(n, psize - o), why) for o, n, why in holes if o < psize]
    served = [(o, min(n, psize - o), why) for o, n, why in served if o < psize]
    out = MirrorRead(data=None, rejected=list(res.rejected), missing=list(res.missing), pieced=True)
    data = bytes(buf[:psize])

    def tag() -> None:
        out.recovered = [(o, n, why, _copy_verdict(out.checksum_ok)) for o, n, why in served]

    if holes:
        out.data, out.checksum_ok, out.failures = data, None, holes
        tag()
        return out
    if not verifiable:
        out.data, out.checksum_ok = data, None
        tag()
        return out
    if checksum(data) == tuple(bp.cksum):
        out.data, out.checksum_ok = data, True
        tag()
        return out
    out.rejected.append("sector-pieced block from the readable copies: fletcher4 does not match the blkptr")
    out.checksum_ok = False
    out.pieced = False
    return out
