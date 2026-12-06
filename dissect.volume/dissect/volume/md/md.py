from __future__ import annotations

import io
import logging
import operator
import struct
from typing import TYPE_CHECKING, BinaryIO, NamedTuple
from uuid import UUID

from dissect.util import ts

from dissect.volume.exceptions import MemberSetError, RAIDError
from dissect.volume.md.c_md import SECTOR_SIZE, c_md
from dissect.volume.raid.raid import RAID, Configuration, PhysicalDisk, VirtualDisk, is_member_metadata_read_error
from dissect.volume.raid.stream import (
    Level,
    PartialRead,
    RAID1Stream,
    RAID456Stream,
    UnrecoverableRange,
    _gf_mul_bytes,
    _gf_pow_g,
)

if TYPE_CHECKING:
    import datetime

log = logging.getLogger(__name__)

#: How much older (in superblock ``events``) a member may be than the most recent member of its set
#: and still count as up to date. This is mdadm's own rule (Assemble.c, assemble path: ``int
#: event_margin = 1; /* always allow a difference of '1' like the kernel does */`` and the test
#: ``devices[j].i.events + event_margin >= devices[most_recent].i.events``); the kernel's
#: super_1_validate()/super_90_validate() likewise accept ``ev1 + 1 >= mddev->events``.
EVENT_MARGIN = 1


class ExcludedMember(NamedTuple):
    """A member the reader did not put in service as-is, and why (see :class:`MDVirtualDisk`).

    ``reason`` is ``"stale_member(events a < b)"`` (older than the set by more than
    :data:`EVENT_MARGIN`), ``"stale_member_served(events a < b)"`` (the same, but re-admitted
    because ``allow_stale=True`` and the set is past its redundancy without it), or
    ``"superseded_duplicate(events a <= b)"`` (a second copy of a role that another, at least as
    recent, copy already fills; mdadm keeps the copy with the higher events for each slot).
    """

    raid_disk: int
    device_uuid: object
    events: int
    max_events: int
    reason: str
    served: bool
    disk: object


class MD(RAID):
    """Read an MD RAID set of one or multiple devices/file-like objects.

    Use this class to read from a RAID set.

    Member-set identity: every input's configuration ID is ``md:<set_uuid hex>`` (the 16 set_uuid
    bytes as stored in the superblock). Inputs are grouped into one :class:`MDConfiguration` per ID,
    as before. :meth:`~dissect.volume.raid.raid.RAID.select_configuration` returns the one to read,
    or raises :class:`~dissect.volume.exceptions.MemberSetError` when several IDs are present and
    none is named, or when two copies of one role have different device_uuids and both are within
    :data:`EVENT_MARGIN` of the newest member (``slot_claimed_twice(role ...)``). Copies with the
    same device_uuid keep the newest-copy rule (newest wins, the rest ``superseded_duplicate``).
    :meth:`MDVirtualDisk.member_set_parity_sample` checks whether a full RAID4/5/6 set's members
    belong together at all.

    Args:
        fh: A single file-like object or :class:`MDPhysicalDisk`, or a list of multiple belonging to the same RAID set.
        allow_stale: See :class:`MDVirtualDisk`.
        tolerate_unlabeled: When ``True``, an input without an MD superblock is listed as unlabeled
            (configuration ID ``None``, excluded as ``unlabeled_unplaced`` by ``select_configuration``)
            instead of raising. An input whose superblock cannot be READ (an ``OSError`` inside it)
            is listed the same way but excluded as ``member_metadata_unreadable``: an
            absent member, rebuilt from the redundancy where the level allows. At least one input
            must still be an MD member.
    """

    def __init__(
        self,
        fh: list[BinaryIO | MDPhysicalDisk] | BinaryIO | MDPhysicalDisk,
        allow_stale: bool = False,
        tolerate_unlabeled: bool = False,
    ):
        fhs = [fh] if not isinstance(fh, list) else fh
        physical_disks = []
        self.member_identity = []
        first_error = None
        unreadable: dict[int, str] = {}
        for i, f in enumerate(fhs):
            if isinstance(f, MDPhysicalDisk):
                disk = f
            else:
                try:
                    disk = MDPhysicalDisk(f)
                except (ValueError, EOFError, OSError) as e:
                    if not tolerate_unlabeled or (isinstance(e, OSError) and not is_member_metadata_read_error(e)):
                        raise
                    first_error = first_error or e
                    if is_member_metadata_read_error(e):
                        # this member's own superblock could not be read: an ABSENT member
                        unreadable[i] = f"{type(e).__name__}: {e}"
                    self.member_identity.append(_unlabeled_identity(i))
                    continue
            disk.input_index = i
            physical_disks.append(disk)
            self.member_identity.append(
                {
                    "input": i,
                    "configuration_id": disk.configuration_id,
                    "slot": disk.raid_disk,
                    "member_id": disk.member_id,
                    "generation": disk.events,
                }
            )
        if not physical_disks and first_error is not None:
            # no input is an MD member: raise what the first one raised, exactly as without tolerate_unlabeled
            raise first_error

        config_map = {}
        for disk in physical_disks:
            config_map.setdefault(disk.set_uuid, []).append(disk)

        self.metadata_unreadable_inputs = unreadable
        super().__init__([MDConfiguration(disks, allow_stale=allow_stale) for disks in config_map.values()])


def _unlabeled_identity(i: int) -> dict:
    return {"input": i, "configuration_id": None, "slot": None, "member_id": None, "generation": None}


class MDConfiguration(Configuration):
    def __init__(self, physical_disks: list[MDPhysicalDisk], allow_stale: bool = False):
        physical_disks = sorted(physical_disks, key=operator.attrgetter("raid_disk"))

        if len({disk.set_uuid for disk in physical_disks}) != 1:
            raise ValueError("Multiple MD sets detected, supply only the disks of a single set")

        self.configuration_id = physical_disks[0].configuration_id
        vdisk = MDVirtualDisk(physical_disks, allow_stale=allow_stale)
        self.member_set_error = vdisk.role_conflict
        self.excluded_inputs = [
            [item.disk.input_index, item.reason]
            for item in vdisk.excluded_members
            if not item.served and getattr(item.disk, "input_index", None) is not None
        ]
        super().__init__(physical_disks, [vdisk])


def _select_members(
    physical_disks: list[MDPhysicalDisk], level: int, raid_disks: int, allow_stale: bool
) -> tuple[dict, dict, list[ExcludedMember]]:
    """Pick the copy that fills each role and drop members older than the set, as mdadm does.

    Returns ``(geometry_map, disk_map, excluded)``. ``geometry_map`` holds the best copy of every
    role (it sizes the array: a member's size fields are geometry, not data). ``disk_map`` holds
    the members put in service. Rules, following mdadm's Assemble.c (assemble path):

    - ``most_recent`` is the highest ``events`` over members with an active role (Assemble.c:
      ``if (most_recent < 0 || devices[devcnt].i.events > devices[most_recent].i.events)``, taken
      over active+sync members only; spares, which carry no role here, are ignored).
    - one copy per role: the one with the higher ``events``; on a tie the first presented copy stays
      (Assemble.c: ``if (best[i] == -1 || (devices[best[i]].i.events < devices[devcnt].i.events))
      best[i] = devcnt;``). The other copies are ``superseded_duplicate``.
    - a copy is up to date iff ``events + EVENT_MARGIN >= most_recent.events`` (Assemble.c:
      ``event_margin = 1`` and ``devices[j].i.events+event_margin >= devices[most_recent].i.events``).
      Anything older is ``stale_member(events a < b)`` and is left out of ``disk_map``, so the
      stream rebuilds its range from the up-to-date members and parity where the level allows,
      and reports it as a failure range otherwise.
    - ``allow_stale=True``: only when the up-to-date members alone are past the level's
      redundancy, stale members are re-admitted newest first until the set is within it again (the
      order of mdadm's ``--force``, Assemble.c force_array: "Choose the newest best drive which is
      not up-to-date"). They are recorded as ``stale_member_served(events a < b)`` and every range
      they contribute to is listed by the stream's ``stale_ranges()``.

    Only ``events`` is compared. 0.90's ``cp_events`` is the event count at the last checkpoint,
    which the kernel uses solely to decide whether ``recovery_cp`` is still valid
    (super_90_validate); it says nothing about whether a member is older than its peers.
    mdadm's second rejection rule (a member whose own role table marks ``most_recent`` as failed,
    "ignoring %s as it reports %s as failed") is not applied.
    """
    active = [disk for disk in physical_disks if disk.raid_disk is not None]
    geometry_map: dict = {}
    excluded: list[ExcludedMember] = []
    for disk in active:
        cur = geometry_map.get(disk.raid_disk)
        if cur is None or cur[1].events < disk.events:
            if cur is not None:
                excluded.append(_excluded(cur[1], disk.events, "superseded_duplicate", "<=", False))
            geometry_map[disk.raid_disk] = (0, disk)
        else:
            excluded.append(_excluded(disk, cur[1].events, "superseded_duplicate", "<=", False))

    if not geometry_map:
        return geometry_map, {}, excluded

    max_events = max(disk.events for _, disk in geometry_map.values())
    stale = {idx for idx, (_, disk) in geometry_map.items() if disk.events + EVENT_MARGIN < max_events}
    readmit: set[int] = set()
    if allow_stale and stale:
        tolerance = {Level.LINEAR: 0, Level.RAID0: 0, Level.RAID1: raid_disks - 1, Level.RAID4: 1,
                     Level.RAID5: 1, Level.RAID6: 2}.get(level)
        n_missing = raid_disks - (len(geometry_map) - len(stale))
        for idx in sorted(stale, key=lambda i: geometry_map[i][1].events, reverse=True):
            if tolerance is not None and n_missing <= tolerance:
                break
            readmit.add(idx)
            n_missing -= 1

    disk_map = {}
    for idx, entry in geometry_map.items():
        if idx in stale:
            served = idx in readmit
            kind = "stale_member_served" if served else "stale_member"
            excluded.append(_excluded(entry[1], max_events, kind, "<", served))
            if not served:
                continue
        disk_map[idx] = entry

    excluded = _note_replaced_devices(geometry_map, excluded)
    for item in excluded:
        log.warning(
            "MD set %s: member role %s (device %s) %s", item.disk.set_uuid, item.raid_disk, item.device_uuid, item.reason
        )
    return geometry_map, disk_map, excluded


def _role_conflict(physical_disks: list[MDPhysicalDisk]) -> str | None:
    """Two copies of one role that are different devices and both current: refuse, never pick one.

    Copies with the same ``device_uuid`` are one device seen twice (a clone, or an older image of
    it). The newest-copy rule handles them: the newest wins. Copies whose ``device_uuid`` differs are two
    devices. If one of them is older than the set by more than :data:`EVENT_MARGIN`, that is the
    replaced-disk case, and the newest-copy rule still applies. If both are within the margin, the metadata
    cannot say which one belongs, so the set is refused:
    ``slot_claimed_twice(role <r>: inputs <i> (device_uuid <u>, events <e>), <j> (device_uuid <u>, events <e>))``.
    The lowest such role is reported, with the first two such copies in input order.
    0.90 members have no device_uuid and are never in conflict.
    """
    active = [disk for disk in physical_disks if disk.raid_disk is not None]
    if not active:
        return None
    max_events = max(disk.events for disk in active)
    by_role: dict[int, list[MDPhysicalDisk]] = {}
    for disk in sorted(active, key=lambda d: getattr(d, "input_index", 0)):
        by_role.setdefault(disk.raid_disk, []).append(disk)
    for role in sorted(by_role):
        current = [d for d in by_role[role] if d.events + EVENT_MARGIN >= max_events and d.member_id is not None]
        for a_idx, a in enumerate(current):
            other = next((b for b in current[a_idx + 1 :] if b.member_id != a.member_id), None)
            if other is not None:
                return (
                    f"slot_claimed_twice(role {role}: "
                    f"inputs {getattr(a, 'input_index', None)} (device_uuid {a.member_id}, events {a.events}), "
                    f"{getattr(other, 'input_index', None)} (device_uuid {other.member_id}, events {other.events}))"
                )
    return None


def _note_replaced_devices(geometry_map: dict, excluded: list[ExcludedMember]) -> list[ExcludedMember]:
    """Add the device_uuid to a superseded copy's reason when it is a different device than the winner."""
    out = []
    for item in excluded:
        winner = geometry_map.get(item.raid_disk, (None, None))[1]
        if (
            item.reason.startswith("superseded_duplicate(")
            and winner is not None
            and item.disk.member_id is not None
            and winner.member_id is not None
            and item.disk.member_id != winner.member_id
        ):
            reason = f"{item.reason[:-1]}, device_uuid {item.disk.member_id} != {winner.member_id})"
            item = item._replace(reason=reason)
        out.append(item)
    return out


def _excluded(disk: MDPhysicalDisk, other_events: int, kind: str, op: str, served: bool) -> ExcludedMember:
    return ExcludedMember(
        disk.raid_disk,
        disk.device_uuid,
        disk.events,
        other_events,
        f"{kind}(events {disk.events} {op} {other_events})",
        served,
        disk,
    )


class MDVirtualDisk(VirtualDisk):
    """The MD array of one set.

    Members older than the set (see :func:`_select_members`) are not read as data by default: their
    ranges are rebuilt from the up-to-date members where the level allows, and otherwise returned
    only as failure ranges whose reason names ``stale_member(events a < b)``. ``allow_stale=True``
    re-admits them where the set needs them, and the stream then lists every range that depends on
    them in ``stale_ranges()`` (reason ``stale_member_served(events a < b)``). What was left out or
    re-admitted, and why, is in :attr:`excluded_members`.
    """

    def __init__(self, physical_disks: list[MDPhysicalDisk], allow_stale: bool = False):
        reference_disk = sorted(physical_disks, key=operator.attrgetter("events"), reverse=True)[0]
        self.size_inferred = False
        self.allow_stale = allow_stale
        disk_map, service_map, self.excluded_members = _select_members(
            physical_disks, reference_disk.level, reference_disk.raid_disks, allow_stale
        )
        #: ``slot_claimed_twice(role ...)`` when two different, current devices claim one role (see
        #: :func:`_role_conflict`); :meth:`open` then refuses. ``None`` otherwise.
        self.role_conflict = _role_conflict(physical_disks)
        #: the last :meth:`member_set_parity_sample` result (``None``: not run)
        self.parity_sample = None

        if reference_disk.level == Level.LINEAR:
            size = sum(disk.size for _, disk in disk_map.values())
        elif reference_disk.level == Level.RAID0:
            size = 0
            for _, disk in disk_map.values():
                size += disk.size & ~(reference_disk.chunk_size - 1)
            # A RAID0 member's data size is recorded only in that member's own superblock (mdadm
            # writes sb.size = 0 for RAID0), so a MISSING member's size is unknown. Summing only
            # the present members understated the array (2 of 3 members -> 2/3 of its size), which
            # moved every offset past the first missing stripe. Assume each missing member matches
            # the reference disk -- the same assumption RAID0Stream's degraded path makes and
            # enforces (it refuses when the present members themselves differ in size) -- and say
            # so in `size_inferred`.
            n_missing = reference_disk.raid_disks - len(disk_map)
            if n_missing > 0:
                size += n_missing * (reference_disk.size & ~(reference_disk.chunk_size - 1))
                self.size_inferred = True
        elif reference_disk.level == Level.RAID10:
            # sb.size is the per-COMPONENT-device data area size (identical across every member),
            # not the array's own total usable size -- as it is for every level (only on RAID1 does
            # the component size coincide with the array size). The real array size is
            # component_sectors * raid_disks /
            # (near_copies * far_copies) -- confirmed directly against a real corpus fixture's own
            # formatted ext4 superblock (s_blocks_count * block_size), which disagreed with the
            # naive `size = sb.size` formula by exactly a factor of near_copies (2x, on a 4-disk
            # near2 array). Previously undetected because the only existing RAID10 test fixture
            # uses 2 disks with near_copies=2 -- raid_disks == near_copies there, so the missing
            # division happens to cancel out and the bug is invisible.
            near_copies = reference_disk.layout & 0xFF
            far_copies = (reference_disk.layout >> 8) & 0xFF
            size = (reference_disk.component_sectors * reference_disk.raid_disks // (near_copies * far_copies)) * SECTOR_SIZE
        elif reference_disk.level == Level.RAID1:
            # RAID1: every member holds the whole array, so the per-component size IS the array size.
            size = reference_disk.component_sectors * SECTOR_SIZE
        elif reference_disk.level in (Level.RAID4, Level.RAID5, Level.RAID6):
            # sb.size is the used size of EACH COMPONENT device (md_p.h: "used size of component
            # devices, in 512byte sectors"), not the array's logical size. The kernel's raid5_size()
            # rounds it down to a whole number of chunks and multiplies by the data-disk count
            # (raid_disks - max_degraded). Taking sb.size alone sized a 3 x 2 GiB RAID5 at 2 GiB, so
            # every read past the first component's worth of array space hit EOF -- invisible to the
            # existing fixture test, which reads only the first 2 MiB of a 4 MiB array.
            max_degraded = 2 if reference_disk.level == Level.RAID6 else 1
            chunk_sectors = reference_disk.chunk_size // SECTOR_SIZE
            per_disk = reference_disk.component_sectors
            if chunk_sectors:
                # The kernel masks (sectors &= ~(chunk_sectors - 1)); raid456 refuses a chunk size that
                # is not a power of two, where mask and modulo agree. Modulo stays correct regardless.
                per_disk -= per_disk % chunk_sectors
            size = per_disk * (reference_disk.raid_disks - max_degraded) * SECTOR_SIZE
        else:
            raise ValueError(
                "Invalid MD RAID configuration: No valid RAID level found for the reference disk, found: %d",
                reference_disk.level,
            )

        super().__init__(
            reference_disk.set_name,
            str(reference_disk.set_uuid),
            size,
            reference_disk.level,
            reference_disk.layout,
            reference_disk.chunk_size,
            reference_disk.raid_disks,
            service_map,
        )

    def open(self) -> BinaryIO:
        """Return a file-like object of the RAID volume, annotated with any stale member (see class doc).

        Raises :class:`~dissect.volume.exceptions.MemberSetError` when two different current devices
        claim one role (:attr:`role_conflict`): neither copy is served.
        """
        if self.role_conflict:
            raise MemberSetError(self.role_conflict)
        if self.level == Level.RAID1:
            # md RAID1 gets the gap-list contract (read_partial/failure_ranges) the other md levels
            # have; VirtualDisk.open()'s first-member RangeStream is left as is for the other formats.
            stream = RAID1Stream(self)
        else:
            stream = super().open()
        stale = [item for item in self.excluded_members if item.reason.startswith("stale_member")]
        if stale:
            _annotate_stale(stream, self, stale)
        return stream

    def member_set_parity_sample(self, refuse: bool = True) -> dict | None:
        """Check, from a fixed sample of stripes, that the members in service belong to one array.

        Two arrays with the same set_uuid (clones, or tiers provisioned with a pinned UUID) group
        into one set. A mix of them, with one member of each role, has no role collision, yet parity
        fails on almost every stripe. A genuine array with local damage fails on few.

        Only for RAID4/5/6, and only when every role is in service (``None`` is returned for other
        levels). Up to :data:`PARITY_SAMPLE_STRIPES` stripe rows are visited, spread evenly and
        deterministically: with ``N`` rows, sample ``k`` (0..255) is row ``(k * (N - 1)) // 255``.
        A sample that lands on the same row as the one before it is skipped. Sample ``k`` reads
        ``min(4096, chunk - off)`` bytes at in-chunk offset ``off = (k * 4096) % chunk`` from every
        member. If any read fails, the row counts as ``read_failed``. If every data slice is all
        zero, it counts as ``all_zero``. Otherwise it is ``nonzero``, and P (XOR) is checked; on
        RAID6 with an md layout, Q is checked too. A row where either check fails is
        ``inconsistent``.

        Raises :class:`~dissect.volume.exceptions.MemberSetError`
        ``member_set_parity_inconsistent(<x> of <m> sampled nonzero stripes)`` when ``m >= 8`` and
        ``2 * x >= m`` (unless ``refuse=False``). The dict is attached as ``.parity_sample``.
        """
        if self.level not in (Level.RAID4, Level.RAID5, Level.RAID6):
            return None
        missing = sorted(set(range(self.num_disks)) - set(self.disk_map))
        if missing:
            return {
                "sampled": None, "read_failed": None, "all_zero": None, "nonzero": None, "inconsistent": None,
                "p_inconsistent": None, "q_inconsistent": None, "q_checked": None,
                "verdict": f"not_checkable(roles missing: [{', '.join(str(r) for r in missing)}])",
            }

        stream = RAID456Stream(self)
        max_degraded = 2 if self.level == Level.RAID6 else 1
        data_disks = self.num_disks - max_degraded
        chunk = self.stripe_size
        n_rows = self.size // (chunk * data_disks) if chunk and data_disks > 0 else 0
        ddf_layout = stream._get_stripe_read_info(0)[5] if n_rows else False
        q_checked = self.level == Level.RAID6 and not ddf_layout
        counts = {"sampled": 0, "read_failed": 0, "all_zero": 0, "nonzero": 0, "inconsistent": 0,
                  "p_inconsistent": 0, "q_inconsistent": 0 if self.level == Level.RAID6 else None}
        prev_row = None
        for k in range(PARITY_SAMPLE_STRIPES if n_rows else 0):
            row = (k * (n_rows - 1)) // (PARITY_SAMPLE_STRIPES - 1)
            if row == prev_row:
                continue
            prev_row = row
            off = (k * PARITY_SAMPLE_SLICE) % chunk
            length = min(PARITY_SAMPLE_SLICE, chunk - off)
            counts["sampled"] += 1
            slot_to_disk, pd_idx, qd_idx = stream._get_row_layout(row)
            try:
                blocks = {d: stream._read_disk_block(d, row * chunk + off, length) for d in range(self.num_disks)}
            except OSError:
                counts["read_failed"] += 1
                continue
            # slot -> data block; the slot is the Q coefficient exponent (see _get_row_layout)
            coef_data = [(slot, blocks[disk]) for slot, disk in sorted(slot_to_disk.items())]
            data = [b for _, b in coef_data]
            if not any(any(b) for b in data):
                counts["all_zero"] += 1
                continue
            counts["nonzero"] += 1
            p = 0
            for b in data:
                p ^= int.from_bytes(b, "little")
            bad_p = p != int.from_bytes(blocks[pd_idx], "little")
            bad_q = False
            if q_checked and qd_idx is not None:
                q = 0
                for slot, b in coef_data:
                    q ^= int.from_bytes(_gf_mul_bytes(_gf_pow_g(slot), b), "little")
                bad_q = q != int.from_bytes(blocks[qd_idx], "little")
            counts["p_inconsistent"] += bad_p
            if counts["q_inconsistent"] is not None:
                counts["q_inconsistent"] += bad_q
            counts["inconsistent"] += bad_p or bad_q

        m, x = counts["nonzero"], counts["inconsistent"]
        refused = m >= PARITY_SAMPLE_MIN_NONZERO and 2 * x >= m
        if refused:
            verdict = "member_set_parity_inconsistent"
        elif m < PARITY_SAMPLE_MIN_NONZERO:
            verdict = "inconclusive"
        elif x:
            verdict = "locally_inconsistent"
        else:
            verdict = "consistent"
        sample = {**counts, "q_checked": q_checked, "verdict": verdict}
        self.parity_sample = sample
        if refused and refuse:
            raise MemberSetError(
                f"member_set_parity_inconsistent({x} of {m} sampled nonzero stripes)", parity_sample=sample
            )
        return sample


#: md parity-consistency sample (see :meth:`MDVirtualDisk.member_set_parity_sample`)
PARITY_SAMPLE_STRIPES = 256
PARITY_SAMPLE_SLICE = 4096
PARITY_SAMPLE_MIN_NONZERO = 8


def _annotate_stale(stream: BinaryIO, vdisk: MDVirtualDisk, stale: list[ExcludedMember]) -> None:
    """Attach stale-member disclosure to an opened stream, without changing the stream classes.

    - ``stream.excluded_members``: the stale members (left out, or served under ``allow_stale``).
    - ``stream.stale_ranges(offset=0, length=None)``: ranges whose bytes come from, or were
      reconstructed with, a served stale member (empty unless ``allow_stale`` re-admitted one).
    - ``read_partial``/``failure_ranges``: every failure range names the excluded stale member(s)
      whose absence it depends on; with ``allow_stale`` the result's ``stale`` lists the served
      ranges and ``outcome`` is ``"stale_served"`` when that is the only thing to report.
    - ``read``: an error raised because a stale member was left out names it.
    """
    left_out = {item.raid_disk: item for item in stale if not item.served}
    served = {item.raid_disk: item for item in stale if item.served}
    stream.excluded_members = list(vdisk.excluded_members)
    unit_info = getattr(stream, "_get_stripe_read_info", None)

    def _units(offset: int, length: int):
        """(pos, step, dd_idx) per stripe unit; dd_idx is None where the level has no such notion."""
        if unit_info is None:
            yield offset, length, None
            return
        pos, end = offset, offset + length
        while pos < end:
            _, offset_in_stripe, dd_idx, _, _, _ = unit_info(pos)
            step = min(end - pos, vdisk.stripe_size - offset_in_stripe)
            yield pos, step, dd_idx
            pos += step

    def _merge(ranges: list[UnrecoverableRange]) -> list[UnrecoverableRange]:
        out: list[UnrecoverableRange] = []
        for r in sorted(ranges, key=lambda r: r.offset):
            if out and out[-1].reason == r.reason and out[-1].offset + out[-1].length == r.offset:
                out[-1] = UnrecoverableRange(out[-1].offset, out[-1].length + r.length, r.reason)
            else:
                out.append(r)
        return out

    def _names(items) -> str:
        return ", ".join(f"{item.reason} on role {item.raid_disk}" for item in items)

    def _tag_failures(failures: list[UnrecoverableRange]) -> list[UnrecoverableRange]:
        if not left_out:
            return failures
        tagged = []
        for f in failures:
            for pos, step, dd_idx in _units(f.offset, f.length):
                if dd_idx in left_out:
                    reason = f"{left_out[dd_idx].reason}: role {dd_idx} excluded as stale, not read ({f.reason})"
                else:
                    reason = f"{f.reason}; needs excluded {_names(left_out.values())}"
                tagged.append(UnrecoverableRange(pos, step, reason))
        return _merge(tagged)

    def stale_ranges(offset: int = 0, length: int | None = None) -> list[UnrecoverableRange]:
        if length is None:
            length = vdisk.size - offset
        if not served or length <= 0:
            return []
        out = []
        for pos, step, dd_idx in _units(offset, length):
            if dd_idx is None or dd_idx in served or dd_idx not in vdisk.disk_map:
                # the data member itself is stale, or the unit is rebuilt from parity over a row that
                # includes the stale member (every RAID4/5/6 row spans all members); other levels are
                # marked whole, as their ranges are not localised here
                if dd_idx in served:
                    reason = f"{served[dd_idx].reason}: role {dd_idx} read from a stale member"
                else:
                    reason = f"reconstructed with {_names(served.values())}"
                out.append(UnrecoverableRange(pos, step, reason))
        return _merge(out)

    stream.stale_ranges = stale_ranges

    orig_read_partial = getattr(stream, "read_partial", None)
    if orig_read_partial is not None:

        def read_partial(offset: int, length: int) -> PartialRead:
            res = orig_read_partial(offset, length)
            return MDPartialRead(res.data, _tag_failures(res.failures), res.recovered, stale_ranges(offset, length))

        stream.read_partial = read_partial

    orig_failure_ranges = getattr(stream, "failure_ranges", None)
    if orig_failure_ranges is not None:

        def failure_ranges(offset: int = 0, length: int | None = None) -> list[UnrecoverableRange]:
            return _tag_failures(orig_failure_ranges(offset, length))

        stream.failure_ranges = failure_ranges

    orig_read = getattr(stream, "_read", None)
    if orig_read is not None and left_out:

        def _read(offset: int, length: int) -> bytes:
            try:
                return orig_read(offset, length)
            except RAIDError as e:
                raise RAIDError(f"{e}; excluded {_names(left_out.values())}") from e

        stream._read = _read


class MDPartialRead(PartialRead):
    """:class:`PartialRead` plus ``stale``: ranges of ``data`` served from a stale member (``allow_stale``)."""

    def __new__(cls, data, failures, recovered, stale=()):
        self = super().__new__(cls, data, failures, recovered)
        self.stale = list(stale)
        return self

    @property
    def outcome(self) -> str:
        """As :attr:`PartialRead.outcome`, plus ``"stale_served"`` when ranges came from a stale member and nothing failed."""
        if not self.failures and self.stale:
            return "stale_served"
        return super().outcome


class MDPhysicalDisk(PhysicalDisk):
    """Parse metadata from an MD device.

    Supports 0.90 and 1.x metadata.

    Args:
        fh: The file-like object to read metadata from.
    """

    def __init__(self, fh: BinaryIO):
        sb_offset, sb_major, sb_minor = find_super_block(fh)
        if sb_offset is None:
            raise ValueError("File-like object is not an MD device")

        fh.seek(sb_offset * SECTOR_SIZE)
        if sb_major == 1:
            self.sb = c_md.mdp_superblock_1(fh)
        elif sb_major == 0:
            self.sb = c_md.mdp_super_t(fh)
        else:
            raise ValueError(f"Invalid MD version at {sb_offset:#x}: {sb_major}.{sb_minor}")

        if self.sb.major_version == 1:
            self.set_uuid = UUID(bytes_le=self.sb.set_uuid)
            self.set_name = self.sb.set_name.split(b"\x00", 1)[0].decode(errors="surrogateescape")
            self.events = self.sb.events
            self.chunk_sectors = self.sb.chunksize
            self.chunk_size = self.chunk_sectors * SECTOR_SIZE
            self.data_offset = self.sb.data_offset
            self.data_size = self.sb.data_size
            # v1.x: sb.size is "used size of component devices, in 512byte sectors"
            self.component_sectors = self.sb.size
            self.dev_number = self.sb.dev_number
            self.device_uuid = UUID(bytes_le=self.sb.device_uuid)

            role = self.sb.dev_roles[self.sb.dev_number]
            if role == c_md.MD_DISK_ROLE_JOURNAL:
                self.raid_disk = 0
            elif role <= c_md.MD_DISK_ROLE_MAX:
                self.raid_disk = role
            else:
                self.raid_disk = None

        else:
            self.set_uuid = UUID(bytes_le=self.sb.set_uuid0 + self.sb.set_uuid1 + self.sb.set_uuid2 + self.sb.set_uuid3)
            self.set_name = None
            self.events = (self.sb.events_hi << 32) | self.sb.events_lo
            self.chunk_size = self.sb.chunk_size
            self.chunk_sectors = self.chunk_size // SECTOR_SIZE
            self.data_offset = 0
            self.data_size = sb_offset
            # v0.90: sb.size is in KiB (the kernel: mddev->dev_sectors = sb->size * 2)
            self.component_sectors = self.sb.size * 2
            self.dev_number = self.sb.this_disk.number
            self.device_uuid = None
            self.raid_disk = self.sb.disks[self.dev_number].raid_disk

        self.creation_time = _parse_ts(self.sb.ctime)
        self.update_time = _parse_ts(self.sb.ctime)
        self.level = self.sb.level
        self.layout = self.sb.layout
        self.raid_disks = self.sb.raid_disks
        self.sectors = self.data_size

        #: ``md:<the 16 set_uuid bytes as stored, hex>``: this member's own array identity
        self.configuration_id = f"md:{self.set_uuid.bytes_le.hex()}"
        #: the device_uuid as stored (hex), or ``None`` (0.90 has none)
        self.member_id = self.device_uuid.bytes_le.hex() if self.device_uuid is not None else None

        super().__init__(fh, self.data_offset * SECTOR_SIZE, self.data_size * SECTOR_SIZE)


def find_super_block(fh: BinaryIO) -> tuple[int | None, int | None, int | None]:
    """Find the super block of an MD device.

    Args:
        fh: The file-like object to search for the super block.

    Returns:
        A tuple containing the sector, major version, and minor version of the super block, or a
        tuple of ``None`` if no super block was found.
    """
    size = fh.size if (hasattr(fh, "size") and fh.size is not None) else fh.seek(0, io.SEEK_END)
    size //= SECTOR_SIZE

    # Super block can start at a couple of places, depending on version
    # Just try them all until we find one
    possible_sectors = [
        # 0.90.0
        (size & ~(c_md.MD_RESERVED_SECTORS - 1)) - c_md.MD_RESERVED_SECTORS,
        # Major version 1
        # 0: At least 8K, but less than 12K, from end of device
        size - 8 * 2,
        # 1: At start of device
        0,
        # 2: 4K from start of device.
        8,
    ]

    for sector in possible_sectors:
        if sector < 0:
            continue

        fh.seek(sector * SECTOR_SIZE)
        peek = fh.read(12)
        if len(peek) != 12:
            continue

        magic, major, minor = struct.unpack("<3I", peek)
        if magic == c_md.MD_SB_MAGIC:
            return sector, major, minor

    return None, None, None


def open_nested(disk_groups: list[list[BinaryIO]]) -> BinaryIO:
    """Open a nested/stacked mdadm array -- e.g. RAID50 (RAID0 over RAID5 legs) or RAID60 (RAID0
    over RAID6 legs) -- from its raw member disks, grouped by which independently-superblocked
    inner leg each disk belongs to.

    mdadm has no single-superblock concept for RAID50/60 (no such level constant exists anywhere
    in this package's own ``c_md``/``Level``): each inner leg is its own ordinary MD array with its
    own superblock, and the outer array's own superblock lives only on the assembled inner legs'
    own virtual block devices -- never written to the raw member disks directly.

    This works with no new reconstruction logic at all: :class:`MDPhysicalDisk`/:func:`find_super_block`
    only ever need ``.seek()``/``.read()``/``.size`` from whatever they're handed, and an already-open
    RAID stream (the result of one leg's own :meth:`VirtualDisk.open`) satisfies that exactly as
    well as a raw disk file handle does -- so the same :class:`MD`/:meth:`VirtualDisk.open` dispatch
    that finds and decodes an array's superblock on a raw disk also finds and decodes an OUTER
    array's superblock on an inner leg's own stream. Verified directly against a real nested
    RAID0-over-RAID1 array (mdadm's manually-nested RAID10 idiom); the same mechanism applies to
    RAID50/60 legs unchanged, since :class:`~dissect.volume.raid.stream.RAID456Stream` satisfies the
    identical interface.

    Args:
        disk_groups: One list of raw disk file-like objects per inner leg. Grouping raw disks into
            legs is the caller's responsibility -- :class:`MD` already groups disks *within* one
            leg by their own ``set_uuid``, but there is no way to auto-discover the top-level
            (leg-to-leg) grouping without either a caller-supplied hint or exhaustively trying every
            combination, and this function does not attempt that.

    Returns:
        The outer array's opened stream (whatever level it turns out to be -- typically
        :class:`~dissect.volume.raid.stream.RAID0Stream` for RAID50/60/nested-RAID10's outer layer,
        but nothing here assumes a specific outer level).

    Raises:
        RAIDError: If any leg group, or the outer disk group, does not resolve to exactly one MD
            configuration (e.g. disks from more than one array mixed into a single group).
    """
    legs = []
    for group in disk_groups:
        inner = MD(group)
        if len(inner.configurations) != 1:
            raise RAIDError(f"Expected exactly one MD configuration in leg group, found {len(inner.configurations)}")
        legs.append(inner.configurations[0].virtual_disks[0].open())

    outer = MD(legs)
    if len(outer.configurations) != 1:
        raise RAIDError(f"Expected exactly one outer MD configuration, found {len(outer.configurations)}")
    return outer.configurations[0].virtual_disks[0].open()


def _parse_ts(timestamp: int) -> datetime.datetime:
    """Utility method for parsing MD timestamps.

    Lower 40 bits are seconds, upper 24 are microseconds.
    """
    seconds = timestamp & 0xFFFFFFFFFF
    micro = timestamp >> 40
    return ts.from_unix_us((seconds * 1000000) + micro)
