"""Member-set identity for Btrfs: which of the given images belong to one filesystem.

An examiner may hand the reader the member images of two arrays at once. Both can carry the same
``fsid`` (the corpus pins it). The superblock of every member still names its own array's devices:
the ``sys_chunk_array`` lists the (devid, dev_uuid) of every SYSTEM-chunk stripe. That list is the
member's view of its device set, and it is what splits two same-fsid arrays.

Configuration ID of one input (read from that input's own primary superblock only)::

    btrfs:<fsid, 32 lowercase hex>/devset:<first 16 hex of sha256("\\n".join(sorted(pairs)))>

where ``pairs`` is the set of ``"<devid decimal>:<dev_uuid 32 lowercase hex>"`` strings over every
stripe of every chunk in the member's ``sys_chunk_array``. The strings are deduplicated, sorted as
plain ASCII strings, joined with ``"\\n"`` (no trailing newline), and encoded as ASCII. An input whose
``sys_chunk_array`` cannot be parsed (or lists no stripe) has configuration ID ``None`` ("unlabeled").

Selection (fail closed, disclose):

* several non-null configuration IDs and the caller named none -> ``MemberSetError``
  ``multiple_configurations(n=<n>: <id1>, <id2>, ...)`` (IDs sorted);
* the caller named an ID that is not present -> ``MemberSetError``
  ``configuration_not_found(<id>; present: <id1>, ...)``;
* inputs of another configuration are excluded with ``other_configuration(<their id>)``; unlabeled
  inputs with ``unlabeled_unplaced``. They are never used as devices.
* anchor = the selected input with the newest superblock generation (ties: lowest input index).
* a member whose (devid, dev_uuid) the anchor's ``sys_chunk_array`` lists is verified. A member whose
  devid is listed with a different dev_uuid is excluded
  ``foreign_member(input <i>: dev_uuid <u> != anchor <v>)``.
* a member whose devid the anchor's ``sys_chunk_array`` does not list at all (a device that holds no
  SYSTEM chunk, e.g. ``-m raid1`` on three devices) cannot be verified from superblocks. It is
  verified after the chunk tree is read, against the chunk tree's ``DEV_ITEM`` for that devid (the
  chunk tree lives in SYSTEM chunks, so it is read only from already-verified devices). On mismatch it
  is excluded ``foreign_member(input <i>: dev_uuid <u> != anchor <v>)`` or
  ``foreign_member(input <i>: devid <d> not in anchor chunk tree)``.
* two inputs with the same (devid, dev_uuid): the newest generation is kept; each older one is excluded
  ``superseded_duplicate(devid <d> generation <a> < <b>)``. Equal newest generation with different
  superblock bytes -> ``MemberSetError`` ``slot_claimed_twice(devid <d>: inputs <i>, <j>)``. Equal
  generation with byte-identical superblocks (the same image given twice) keeps the lowest input index
  and excludes the other ``identical_duplicate(devid <d>: input <j> == input <i>)``.
"""

from __future__ import annotations

import hashlib
import io
from dataclasses import dataclass, field
from typing import Any, BinaryIO

from dissect.btrfs.c_btrfs import c_btrfs
from dissect.btrfs.exceptions import MemberSetError

SUPERBLOCK_SIZE = len(c_btrfs.btrfs_super_block)


def sys_chunk_stripe_pairs(sb: Any) -> set[tuple[int, str]] | None:
    """The (devid, dev_uuid hex) of every stripe in this superblock's own ``sys_chunk_array``.

    ``None`` if the array cannot be parsed or lists no stripe.
    """
    try:
        size = int(sb.sys_chunk_array_size)
        raw = bytes(sb.sys_chunk_array)
        if size <= 0 or size > len(raw):
            return None
        buf = io.BytesIO(raw[:size])
        pairs: set[tuple[int, str]] = set()
        while buf.tell() < size:
            key = c_btrfs.btrfs_disk_key(buf)
            if key.type != c_btrfs.BTRFS_CHUNK_ITEM_KEY:
                return None
            chunk = c_btrfs.btrfs_chunk(buf)
            for stripe in chunk.stripe:
                pairs.add((int(stripe.devid), bytes(stripe.dev_uuid).hex()))
        return pairs or None
    except Exception:  # noqa: BLE001 - an unparsable array means "unlabeled", never a crash
        return None


def devset_digest(pairs: set[tuple[int, str]]) -> str:
    text = "\n".join(sorted({f"{devid}:{uuid}" for devid, uuid in pairs}))
    return hashlib.sha256(text.encode("ascii")).hexdigest()[:16]


def configuration_id(sb: Any, pairs: set[tuple[int, str]] | None) -> str | None:
    if not pairs:
        return None
    return f"btrfs:{bytes(sb.fsid).hex()}/devset:{devset_digest(pairs)}"


@dataclass
class MemberSet:
    """Outcome of :func:`select_member_set` (see the module docstring)."""

    configuration_ids: list[str] = field(default_factory=list)
    selected_configuration_id: str | None = None
    configuration_selected_by: str | None = None
    member_identity: list[dict] = field(default_factory=list)
    excluded_inputs: list[list] = field(default_factory=list)
    #: input indices used as devices (input order)
    placed: list[int] = field(default_factory=list)
    #: placed inputs whose devid the anchor's sys_chunk_array does not list (verify via chunk tree)
    pending: list[int] = field(default_factory=list)
    #: input -> how its membership was verified
    member_verification: dict[int, str] = field(default_factory=dict)
    anchor: int | None = None
    legacy: bool = False

    def as_dict(self) -> dict:
        return {
            "configuration_ids": list(self.configuration_ids),
            "selected_configuration_id": self.selected_configuration_id,
            "configuration_selected_by": self.configuration_selected_by,
            "member_identity": [dict(m) for m in self.member_identity],
            "excluded_inputs": [list(e) for e in self.excluded_inputs],
        }


#: the superblock copies btrfs writes on every device (fs/btrfs/disk-io.h btrfs_sb_offset():
#: 64 KiB, then 16 KiB << (12 * i) for i = 1, 2: 64 MiB and 256 GiB), each only where it fits on the device.
#: the excluded_inputs reason of a device none of whose superblock copies can be read (as dissect.volume's)
UNREADABLE_REASON = "member_metadata_unreadable"
SUPERBLOCK_MIRRORS = (c_btrfs.BTRFS_SUPER_INFO_OFFSET, 64 << 20, 256 << 30)
SUPERBLOCK_CSUM_SPAN = 4096  # BTRFS_SUPER_INFO_SIZE: the checksum covers [BTRFS_CSUM_SIZE, 4096)


def _superblock_valid(raw: bytes, offset: int) -> str | None:
    """None if ``raw`` (4096 bytes read at ``offset``) is a valid superblock copy, else why not."""
    sb = c_btrfs.btrfs_super_block(raw)
    if sb.magic != c_btrfs.BTRFS_MAGIC:
        return "bad magic"
    if sb.bytenr != offset:
        return f"bytenr {sb.bytenr:#x} != copy offset {offset:#x}"
    if sb.csum_type == 0:  # crc32c; other checksum types are not verified here (unchanged behaviour)
        from dissect.util.hash import crc32c

        if crc32c.crc32c(raw[32:SUPERBLOCK_CSUM_SPAN]).to_bytes(4, "little") != bytes(raw[:4]):
            return "checksum mismatch"
    return None


def read_superblock(fh: BinaryIO) -> tuple[Any, int, str | None]:
    """The superblock to use for one device -> ``(parsed superblock, offset of the copy, fallback reason)``.

    The primary copy (64 KiB) is used whenever it can be read: the upstream behaviour (a primary that
    reads but carries no magic keeps the old refusal). When reading it raises a read error, the mirror copies
    that lie inside the device are tried (each must carry the magic, its own offset as bytenr and, for crc32c,
    a matching checksum), as btrfs-progs does when it recovers a device's superblock (btrfs_read_dev_super with
    SBREAD_RECOVER: every valid copy, the highest generation wins). The fallback reason says why the primary
    was not used. With no valid mirror, :class:`SuperblockUnreadableError` (a MetadataError: the reader refuses).
    """
    from dissect.btrfs.exceptions import SuperblockUnreadableError

    primary = SUPERBLOCK_MIRRORS[0]
    read_error = None
    raw = None
    try:
        fh.seek(primary)
        raw = fh.read(SUPERBLOCK_SIZE)
    except OSError as e:
        read_error = e
    if raw is not None:
        # a primary that READ is used as upstream uses it, whatever it holds (no magic: the caller's old refusal).
        # Its bytenr and checksum are not checked: member-set tests and identity experiments patch primary
        # superblocks without re-checksumming them, and a test here would silently switch those to a mirror.
        return c_btrfs.btrfs_super_block(raw), primary, None
    why = f"{type(read_error).__name__}: {read_error}"
    size = fh.seek(0, io.SEEK_END)
    best = None
    for off in SUPERBLOCK_MIRRORS[1:]:
        if off + SUPERBLOCK_CSUM_SPAN > size:
            break
        try:
            fh.seek(off)
            mraw = fh.read(SUPERBLOCK_CSUM_SPAN)
        except OSError:
            continue
        if len(mraw) == SUPERBLOCK_CSUM_SPAN and _superblock_valid(mraw, off) is None:
            msb = c_btrfs.btrfs_super_block(mraw)
            if best is None or msb.generation > best[0].generation:
                best = (msb, off)
    if best is not None:
        return best[0], best[1], f"primary superblock at {primary:#x} not used: {why}"
    raise SuperblockUnreadableError(primary, SUPERBLOCK_CSUM_SPAN, why)


def _raw_superblock(fh: BinaryIO, offset: int = c_btrfs.BTRFS_SUPER_INFO_OFFSET) -> bytes:
    fh.seek(offset)
    return fh.read(SUPERBLOCK_SIZE)


def select_member_set(sb_fhs: list[tuple[Any, BinaryIO]], configuration: str | None = None) -> MemberSet:
    """Group the inputs by configuration ID, select one, verify its members, resolve duplicates.

    ``sb_fhs[i]`` is (parsed superblock, file handle) of input ``i``; the superblock is ``None`` for an input
    whose every superblock copy is unreadable: it is listed with every identity field null and
    excluded ``member_metadata_unreadable`` -- an absent device, never placed. Raises :class:`MemberSetError`
    on a refusal; the exception carries the same attributes as the result.
    """
    ms = MemberSet()
    pairs_by_input = []
    cids = []
    unreadable = {i for i, (sb, _) in enumerate(sb_fhs) if sb is None}
    for i, (sb, _) in enumerate(sb_fhs):
        if sb is None:
            pairs_by_input.append(None)
            cids.append(None)
            ms.member_identity.append(
                {"input": i, "configuration_id": None, "slot": None, "member_id": None, "generation": None}
            )
            continue
        pairs = sys_chunk_stripe_pairs(sb)
        cid = configuration_id(sb, pairs)
        pairs_by_input.append(pairs)
        cids.append(cid)
        ms.member_identity.append(
            {
                "input": i,
                "configuration_id": cid,
                "slot": int(sb.dev_item.devid),
                "member_id": bytes(sb.dev_item.uuid).hex(),
                "generation": int(sb.generation),
            }
        )
    ms.configuration_ids = sorted({c for c in cids if c is not None})

    def refuse(reason: str) -> MemberSetError:
        return MemberSetError(reason, **ms.as_dict())

    if not ms.configuration_ids:
        # No input has a parsable sys_chunk_array: keep the legacy behaviour (every input is a
        # device; the system-chunk bootstrap then fails exactly as it did before).
        ms.legacy = True
        ms.placed = [i for i in range(len(sb_fhs)) if i not in unreadable]
        ms.excluded_inputs = [[i, UNREADABLE_REASON] for i in sorted(unreadable)]
        return ms

    if configuration is not None:
        if configuration not in ms.configuration_ids:
            raise refuse(f"configuration_not_found({configuration}; present: {', '.join(ms.configuration_ids)})")
        ms.selected_configuration_id = configuration
        ms.configuration_selected_by = "caller"
    elif len(ms.configuration_ids) > 1:
        n = len(ms.configuration_ids)
        raise refuse(f"multiple_configurations(n={n}: {', '.join(ms.configuration_ids)})")
    else:
        ms.selected_configuration_id = ms.configuration_ids[0]
        ms.configuration_selected_by = "only_one"

    excluded: dict[int, str] = {}
    selected = []
    for i, cid in enumerate(cids):
        if cid is None:
            excluded[i] = UNREADABLE_REASON if i in unreadable else "unlabeled_unplaced"
        elif cid != ms.selected_configuration_id:
            excluded[i] = f"other_configuration({cid})"
        else:
            selected.append(i)

    gen = {i: int(sb_fhs[i][0].generation) for i in selected}
    anchor = min(selected, key=lambda i: (-gen[i], i))
    ms.anchor = anchor
    anchor_map: dict[int, str] = {}
    for devid, uuid in sorted(pairs_by_input[anchor]):
        anchor_map.setdefault(devid, uuid)

    candidates = []
    for i in selected:
        devid = ms.member_identity[i]["slot"]
        uuid = ms.member_identity[i]["member_id"]
        if devid in anchor_map:
            if uuid != anchor_map[devid]:
                excluded[i] = f"foreign_member(input {i}: dev_uuid {uuid} != anchor {anchor_map[devid]})"
                continue
            ms.member_verification[i] = "sys_chunk_array"
        else:
            ms.member_verification[i] = "pending_chunk_tree"
        candidates.append(i)

    # Duplicates of one (devid, dev_uuid): newest generation wins, never the oldest.
    groups: dict[tuple[int, str], list[int]] = {}
    for i in candidates:
        groups.setdefault((ms.member_identity[i]["slot"], ms.member_identity[i]["member_id"]), []).append(i)
    keep = set()
    for (devid, _), members in groups.items():
        if len(members) == 1:
            keep.add(members[0])
            continue
        top = max(gen[i] for i in members)
        tops = sorted(i for i in members if gen[i] == top)
        winner = tops[0]
        if len(tops) > 1:
            # the parsed copy each input uses (that can be a mirror copy), byte for byte
            raw_winner = sb_fhs[winner][0].dumps()
            for j in tops[1:]:
                if sb_fhs[j][0].dumps() != raw_winner:
                    raise refuse(f"slot_claimed_twice(devid {devid}: inputs {winner}, {j})")
                excluded[j] = f"identical_duplicate(devid {devid}: input {j} == input {winner})"
        for j in members:
            if gen[j] < top:
                excluded[j] = f"superseded_duplicate(devid {devid} generation {gen[j]} < {top})"
        keep.add(winner)

    # Two different dev_uuids for one devid that the sys_chunk_array does not list: neither can be
    # placed before the chunk tree says which one is genuine.
    by_devid: dict[int, list[int]] = {}
    for i in keep:
        by_devid.setdefault(ms.member_identity[i]["slot"], []).append(i)
    held = {d: sorted(v) for d, v in by_devid.items() if len(v) > 1}

    ms.placed = sorted(i for i in keep if ms.member_identity[i]["slot"] not in held)
    ms.pending = sorted(i for i in keep if ms.member_verification.get(i) == "pending_chunk_tree")
    ms.excluded_inputs = [[i, excluded[i]] for i in sorted(excluded)]
    for i in excluded:
        ms.member_verification.pop(i, None)
    return ms


def apply_chunk_tree_verification(ms: MemberSet, dev_items: dict[int, str] | None, error: str | None) -> bool:
    """Verify the pending members against the chunk tree's DEV_ITEMs. Returns True if ``placed`` changed.

    ``dev_items`` maps devid -> dev_uuid hex, read from the chunk tree; ``None`` with ``error`` set if the
    chunk tree's DEV_ITEMs could not be read (then the pending members stay placed, and that is disclosed
    in ``member_verification`` as ``unverified(...)``).
    """
    if not ms.pending:
        return False
    if dev_items is None:
        held: dict[int, list[int]] = {}
        for i in ms.pending:
            if i not in ms.placed:
                held.setdefault(ms.member_identity[i]["slot"], []).append(i)
        for devid, members in sorted(held.items()):
            # Two dev_uuids for one devid and nothing to tell them apart: never pick one.
            raise MemberSetError(
                f"slot_claimed_twice(devid {devid}: inputs {members[0]}, {members[1]})", **ms.as_dict()
            )
        for i in ms.pending:
            ms.member_verification[i] = f"unverified(chunk tree DEV_ITEM read failed: {error})"
        ms.pending = []
        return False

    changed = False
    excluded = {i: r for i, r in ms.excluded_inputs}
    placed = set(ms.placed)
    for i in ms.pending:
        devid = ms.member_identity[i]["slot"]
        uuid = ms.member_identity[i]["member_id"]
        if devid not in dev_items:
            reason = f"foreign_member(input {i}: devid {devid} not in anchor chunk tree)"
        elif dev_items[devid] != uuid:
            reason = f"foreign_member(input {i}: dev_uuid {uuid} != anchor {dev_items[devid]})"
        else:
            ms.member_verification[i] = "chunk_tree_dev_item"
            if i not in placed:
                placed.add(i)
                changed = True
            continue
        excluded[i] = reason
        ms.member_verification.pop(i, None)
        if i in placed:
            placed.discard(i)
            changed = True
    ms.placed = sorted(placed)
    ms.pending = []
    ms.excluded_inputs = [[i, excluded[i]] for i in sorted(excluded)]
    return changed
