"""Minimal reader for Intel Matrix Storage Manager (IMSM / Intel RST) firmware-RAID metadata.

Reference: mdadm ``super-intel.c`` (``load_imsm_mpb``, ``__gen_imsm_checksum``, ``imsm_read_serial``,
``get_imsm_dev``, ``get_imsm_map``, ``ord_to_idx``, ``imsm_level_to_layout``).

What the metadata holds, and what it does not
---------------------------------------------
Every member carries the same *Metadata Parameter Block* (MPB) near its end: the anchor sector at
``size - 2 * 512`` and, when the MPB is longer than one sector, the rest in the sectors immediately
*before* the anchor (``load_imsm_mpb`` reads them from ``size - 512 * (2 + extra)``). The MPB holds a
disk table (one record per member: drive serial, size, SCSI id, status) and, per volume, a map with
the geometry (level, member count, chunk, data start, stripe count) and ``disk_ord_tbl``, which gives
for each RAID slot the index of its disk-table record.

The MPB does **not** say which record is *this* member. mdadm answers that by reading the drive's
own serial from the hardware (SCSI INQUIRY VPD page 0x80, or the device name with
``IMSM_DEVNAME_AS_SERIAL``) and matching it against the disk table. A disk *image* has no hardware
serial, and the MPB bytes are identical on every member, so an image alone cannot be placed. This
module therefore places a member only from an identity the caller supplies:

- ``serials``: the drive serial recorded for each image at acquisition (normalised exactly as
  ``imsm_read_serial`` does: bytes <= 0x20 dropped, ``:`` -> ``;``, rightmost 16 characters kept).
  The serial selects a disk-table record, and ``disk_ord_tbl`` gives its slot.
- ``slots``: the RAID slot of each image, asserted directly by the caller.

With neither, :class:`IMSM` raises :class:`IMSMError` rather than guess an order: a wrong order is
read without any error by the RAID layer and returns wrong bytes.

Slot inference, opt-in: with ``infer_slots=True`` and no serial and no slot for any
member, the reader tries every slot assignment and accepts one only when the volume's own ext4
metadata checksums verify it UNIQUELY (and RAID5 parity is consistent where every slot is present);
see :mod:`dissect.volume.imsm.infer`. The accepted slots are labelled ``reader_inferred``
(:attr:`IMSMConfiguration.slot_inference`, ``member_identity[i]["slot_source"]``). Anything else is
refused as before. Without ``infer_slots`` nothing changes.

Scope: RAID0, RAID1, RAID5 (left-asymmetric, as ``imsm_level_to_layout``) and RAID10 (near 2) on
the first map of each volume. A volume whose ``migr_state`` is non-zero (migration, rebuild,
initialisation in progress) has a second map and is refused.
"""

from __future__ import annotations

import io
import struct
from typing import BinaryIO

from dissect.volume.exceptions import IMSMError, IMSMMemberSetError
from dissect.volume.imsm import infer
from dissect.volume.imsm.c_imsm import IMSM_ORD_REBUILD, MPB_SIGNATURE, SECTOR_SIZE, c_imsm
from dissect.volume.raid.raid import RAID, Configuration, PhysicalDisk, VirtualDisk, is_member_metadata_read_error
from dissect.volume.raid.stream import Layout, Level

DISK_TABLE_OFFSET = 0xD8
DISK_RECORD_SIZE = 0x30
DEV_HEADER_SIZE = 0x50
VOL_HEADER_SIZE = 0x20
MAP_HEADER_SIZE = 0x30
MAX_RAID_SERIAL_LEN = 16


def normalize_serial(serial: str | bytes) -> bytes:
    """Normalise a drive serial the way mdadm's ``imsm_read_serial`` stores it in the disk table."""
    raw = serial.encode() if isinstance(serial, str) else bytes(serial)
    kept = bytes(b if b != ord(":") else ord(";") for b in raw if b > 0x20)
    return kept[-MAX_RAID_SERIAL_LEN:]


def _record_serial(raw: bytes) -> bytes:
    return raw.split(b"\x00", 1)[0]


def mpb_checksum(buf: bytes) -> int:
    """``__gen_imsm_checksum``: the 32-bit sum of every little-endian u32 of the MPB, minus ``check_sum``."""
    mpb_size = int.from_bytes(buf[0x24:0x28], "little")
    words = struct.unpack(f"<{mpb_size // 4}I", buf[: mpb_size // 4 * 4])
    return (sum(words) - int.from_bytes(buf[0x20:0x24], "little")) & 0xFFFFFFFF


def read_mpb(fh: BinaryIO, sector_size: int = SECTOR_SIZE) -> bytes:
    """Return the complete MPB of the member ``fh`` (anchor sector first, extension appended)."""
    size = fh.seek(0, io.SEEK_END)
    if size < 2 * sector_size:
        raise IMSMError(f"device of {size} bytes is too small to carry an IMSM anchor")
    fh.seek(size - 2 * sector_size)
    anchor = fh.read(sector_size)
    if not anchor.startswith(MPB_SIGNATURE):
        raise IMSMError(f"no IMSM anchor at {size - 2 * sector_size}: signature {anchor[:24]!r}")
    mpb_size = int.from_bytes(anchor[0x24:0x28], "little")
    if mpb_size < DISK_TABLE_OFFSET or mpb_size > 128 * sector_size:
        raise IMSMError(f"implausible mpb_size {mpb_size}")
    extra = (mpb_size + sector_size - 1) // sector_size - 1
    buf = anchor
    if extra:
        fh.seek(size - sector_size * (2 + extra))
        buf += fh.read(sector_size * extra)
    buf = buf[:mpb_size]
    if len(buf) != mpb_size:
        raise IMSMError(f"short MPB read: {len(buf)} of {mpb_size} bytes")
    return buf


class MPB:
    """A parsed Metadata Parameter Block."""

    def __init__(self, buf: bytes):
        self.buf = buf
        self.header = c_imsm.imsm_super(buf)
        self.signature = bytes(self.header.sig).rstrip(b"\x00")
        self.version = self.signature[len(MPB_SIGNATURE) :].decode(errors="replace")
        self.family_num = self.header.family_num
        self.generation_num = self.header.generation_num
        self.check_sum = self.header.check_sum
        self.check_sum_ok = mpb_checksum(buf) == self.check_sum

        self.disks = []
        off = DISK_TABLE_OFFSET
        for _ in range(self.header.num_disks):
            self.disks.append(c_imsm.imsm_disk(buf[off : off + DISK_RECORD_SIZE]))
            off += DISK_RECORD_SIZE

        self.devs = []
        for _ in range(self.header.num_raid_devs):
            dev = c_imsm.imsm_dev(buf[off : off + DEV_HEADER_SIZE])
            vol = c_imsm.imsm_vol(buf[off + DEV_HEADER_SIZE : off + DEV_HEADER_SIZE + VOL_HEADER_SIZE])
            moff = off + DEV_HEADER_SIZE + VOL_HEADER_SIZE
            maps = []
            for _ in range(2 if vol.migr_state else 1):
                imap = c_imsm.imsm_map(buf[moff : moff + MAP_HEADER_SIZE])
                n = imap.num_members
                tbl_off = moff + MAP_HEADER_SIZE
                ords = [int.from_bytes(buf[tbl_off + 4 * i : tbl_off + 4 * i + 4], "little") for i in range(n)]
                maps.append((imap, ords))
                moff = tbl_off + 4 * n
            self.devs.append((dev, vol, maps))
            off = moff

    def disk_serials(self) -> list[bytes]:
        return [_record_serial(bytes(d.serial)) for d in self.disks]

    def __repr__(self) -> str:
        return (
            f"<MPB version={self.version} family={self.family_num:#010x} generation={self.generation_num} "
            f"disks={len(self.disks)} devs={len(self.devs)} check_sum_ok={self.check_sum_ok}>"
        )


class IMSMPhysicalDisk(PhysicalDisk):
    """One member image. ``serial`` / ``slot`` are the caller-supplied identity (see module docstring)."""

    def __init__(
        self,
        fh: BinaryIO,
        serial: str | bytes | None = None,
        slot: int | None = None,
        sector_size: int = SECTOR_SIZE,
    ):
        self.sector_size = sector_size
        self.mpb = MPB(read_mpb(fh, sector_size))
        if not self.mpb.check_sum_ok:
            raise IMSMError(f"IMSM MPB checksum mismatch (stored {self.mpb.check_sum:#010x})")
        self.serial = normalize_serial(serial) if serial is not None else None
        self.slot = slot
        #: where ``slot`` came from: None (no slot), "caller" or "reader_inferred" (slot inference)
        self.slot_source = "caller" if slot is not None else None
        size = fh.seek(0, io.SEEK_END)
        super().__init__(fh, 0, size)

    @property
    def identity(self) -> str:
        if self.slot is not None and self.slot_source == infer.SLOT_SOURCE:
            return f"slot {self.slot} (reader-inferred: ext4 metadata checksums verify this assignment uniquely)"
        if self.slot is not None:
            return f"slot {self.slot} (asserted by caller)"
        if self.serial is not None:
            return f"serial {self.serial.decode(errors='replace')} (supplied by caller)"
        return "none"

    def __repr__(self) -> str:
        return f"<IMSMPhysicalDisk family={self.mpb.family_num:#010x} identity={self.identity} size={self.size}>"


class IMSM(RAID):
    """Read IMSM RAID volumes from member images.

    Member-set identity: every input's configuration ID is ``imsm:<family_num, 8 hex digits>``.
    Inputs are grouped into one :class:`IMSMConfiguration` per family, as before.
    :meth:`~dissect.volume.raid.raid.RAID.select_configuration` returns the one to read, or raises
    :class:`~dissect.volume.exceptions.MemberSetError` when several families are present and none
    is named. Two inputs resolving to one slot are ``slot_claimed_twice(slot <s>: inputs <i>, <j>)``
    and the slot is never overwritten. With one family, the constructor raises it at once
    (:class:`~dissect.volume.exceptions.IMSMMemberSetError`, which is also an ``IMSMError``). With
    several, ``select_configuration`` raises it for the family that is chosen.

    Args:
        fh: A file-like object or :class:`IMSMPhysicalDisk`, or a list of them.
        serials: Optional, one per ``fh``: the drive serial each image was acquired from.
        slots: Optional, one per ``fh``: the RAID slot of each image, asserted by the caller.
        tolerate_unlabeled: When ``True``, an input without a valid IMSM anchor is listed as
            unlabeled instead of raising. An input whose MPB cannot be READ (an ``OSError``) is
            listed the same way but excluded as ``member_metadata_unreadable``: an
            absent member. At least one input must still be an IMSM member.
        infer_slots: Opt-in slot inference, default ``False``. When ``True`` and no input of a
            container has a serial or a slot, place the members by a uniquely verified assignment
            (:mod:`dissect.volume.imsm.infer`) instead of refusing; refuse as before when none is.
    """

    def __init__(
        self,
        fh: list[BinaryIO | IMSMPhysicalDisk] | BinaryIO | IMSMPhysicalDisk,
        serials: list[str | bytes | None] | None = None,
        slots: list[int | None] | None = None,
        sector_size: int = SECTOR_SIZE,
        tolerate_unlabeled: bool = False,
        infer_slots: bool = False,
    ):
        fhs = [fh] if not isinstance(fh, list) else fh
        serials = list(serials) if serials is not None else [None] * len(fhs)
        slots = list(slots) if slots is not None else [None] * len(fhs)
        if len(serials) != len(fhs) or len(slots) != len(fhs):
            raise ValueError("serials/slots must have one entry per member")

        pds = []
        identity = {}
        first_error = None
        unreadable: dict[int, str] = {}
        for i, (f, serial, slot) in enumerate(zip(fhs, serials, slots, strict=True)):
            if isinstance(f, IMSMPhysicalDisk):
                pd = f
            else:
                try:
                    pd = IMSMPhysicalDisk(f, serial, slot, sector_size)
                except (IMSMError, OSError) as e:
                    if not tolerate_unlabeled or (isinstance(e, OSError) and not is_member_metadata_read_error(e)):
                        raise
                    first_error = first_error or e
                    if is_member_metadata_read_error(e):
                        # this member's own MPB could not be read: an ABSENT member
                        unreadable[i] = f"{type(e).__name__}: {e}"
                    identity[i] = {"input": i, "configuration_id": None, "slot": None, "member_id": None,
                                   "generation": None}
                    continue
            pd.input_index = i
            pds.append(pd)
        if not pds and first_error is not None:
            # no input is an IMSM member: raise what the first one raised, exactly as without tolerate_unlabeled
            raise first_error
        families: dict[int, list[IMSMPhysicalDisk]] = {}
        for pd in pds:
            families.setdefault(pd.mpb.family_num, []).append(pd)
        configurations = [IMSMConfiguration(members, infer_slots=infer_slots) for members in families.values()]
        for conf in configurations:
            for pd in conf.physical_disks:
                identity[pd.input_index] = {
                    "input": pd.input_index,
                    "configuration_id": conf.configuration_id,
                    "slot": conf.slot_of_input.get(pd.input_index),
                    "member_id": pd.serial.decode(errors="replace") if pd.serial is not None else None,
                    "generation": int(pd.mpb.generation_num),
                }
                if pd.slot_source == infer.SLOT_SOURCE:
                    # only when inference placed it, so other outputs are unchanged
                    identity[pd.input_index]["slot_source"] = infer.SLOT_SOURCE
        self.member_identity = [identity[i] for i in sorted(identity)]
        self.metadata_unreadable_inputs = unreadable
        super().__init__(configurations)
        if len(configurations) == 1 and configurations[0].member_set_error:
            # one container: refuse at once, as this reader always did for a doubly claimed slot
            conf = configurations[0]
            raise IMSMMemberSetError(
                conf.member_set_error,
                f"{conf.member_set_error}: two members resolve to slot {conf.conflict_slot}",
                **self._refusal_disclosure(),
            )


class IMSMConfiguration(Configuration):
    def __init__(self, physical_disks: list[IMSMPhysicalDisk], infer_slots: bool = False):
        # The members of one container should carry the same MPB; use the newest generation.
        self.mpb = max((pd.mpb for pd in physical_disks), key=lambda m: m.generation_num)
        self.generations = sorted({pd.mpb.generation_num for pd in physical_disks})
        self.mpb_identical = len({pd.mpb.buf for pd in physical_disks}) == 1

        record_serials = self.mpb.disk_serials()
        #: the inference record when infer_slots ran, else None
        self.slot_inference = None
        if infer_slots and all(pd.slot is None and pd.serial is None for pd in physical_disks):
            self.slot_inference = self._infer_slots(physical_disks, record_serials)
        # resolve each member to a disk-table index (or directly to a slot)
        placements: list[tuple[IMSMPhysicalDisk, int | None, int | None]] = []
        for pd in physical_disks:
            if pd.slot is not None:
                placements.append((pd, None, pd.slot))
            elif pd.serial is not None:
                matches = [i for i, s in enumerate(record_serials) if s == pd.serial]
                if len(matches) != 1:
                    raise IMSMError(
                        f"supplied serial {pd.serial!r} matches {len(matches)} disk-table records "
                        f"(records: {[s.decode(errors='replace') for s in record_serials]})"
                    )
                placements.append((pd, matches[0], None))
            else:
                raise IMSMError(
                    "cannot place an IMSM member: the MPB is the same on every member and names no member "
                    f"(disk table serials {[s.decode(errors='replace') for s in record_serials]}); "
                    "supply serials= (the drive serial recorded at acquisition) or slots="
                    + (f"; slot inference refused: {self.slot_inference['reason']}" if self.slot_inference else "")
                )

        self.configuration_id = f"imsm:{self.mpb.family_num:08x}"
        #: input -> its slot in the first volume that places it
        self.slot_of_input: dict[int, int] = {}
        self.member_set_error = None
        self.conflict_slot = None
        conflicts: list[tuple[int, int, int]] = []
        virtual_disks = []
        for dev_idx, (dev, vol, maps) in enumerate(self.mpb.devs):
            if vol.migr_state:
                raise IMSMError(f"volume {dev_idx} is migrating (migr_state={vol.migr_state}); not supported")
            imap, ords = maps[0]
            slot_of_record = {}
            for slot, ord_ in enumerate(ords):
                slot_of_record.setdefault(ord_ & ~(0xFF << 24), slot)
            disk_map = {}
            for pd, record_idx, slot in placements:
                if slot is None:
                    slot = slot_of_record.get(record_idx)
                    if slot is None:
                        continue  # this member is not part of this volume
                if not 0 <= slot < imap.num_members:
                    raise IMSMError(f"slot {slot} out of range for a {imap.num_members}-member volume")
                self.slot_of_input.setdefault(getattr(pd, "input_index", None), slot)
                if slot in disk_map:
                    # never overwrite a slot: the first input keeps it, and the set is refused
                    conflicts.append((slot, getattr(disk_map[slot][1], "input_index", None),
                                      getattr(pd, "input_index", None)))
                    continue
                data_start = ((imap.pba_of_lba0_hi << 32) | imap.pba_of_lba0_lo) * pd.sector_size
                disk_map[slot] = (data_start, pd)
            virtual_disks.append(IMSMVirtualDisk(self.mpb, dev_idx, dev, vol, imap, ords, disk_map))

        if conflicts:
            slot, a, b = min(conflicts, key=lambda c: (c[0], c[1] if c[1] is not None else -1))
            self.conflict_slot = slot
            self.member_set_error = f"slot_claimed_twice(slot {slot}: inputs {a}, {b})"
        for vd in virtual_disks:
            vd.member_set_error = self.member_set_error

        super().__init__(physical_disks, virtual_disks)

    def _infer_slots(self, physical_disks: list[IMSMPhysicalDisk], record_serials: list[bytes]) -> dict:
        """Place the members by a uniquely verified assignment, or leave them
        unplaced (the caller then refuses as before). Sets ``pd.slot`` / ``pd.slot_source`` on success."""
        if len(self.mpb.devs) != 1:
            return {"method": infer.METHOD, "slot_source": infer.SLOT_SOURCE, "accepted": False, "slots": None,
                    "reason": f"the container holds {len(self.mpb.devs)} volumes; inference reads exactly one",
                    "candidates": [], "parity": {"attempted": False, "skip_reason": "not reached"}}
        dev, vol, maps = self.mpb.devs[0]
        if vol.migr_state:
            return {"method": infer.METHOD, "slot_source": infer.SLOT_SOURCE, "accepted": False, "slots": None,
                    "reason": f"volume 0 is migrating (migr_state={vol.migr_state})", "candidates": [],
                    "parity": {"attempted": False, "skip_reason": "not reached"}}
        imap, ords = maps[0]
        level, _layout, _n = _convert_level(imap.raid_level, imap.num_members)

        def data_start_of(pd: IMSMPhysicalDisk) -> int:
            return ((imap.pba_of_lba0_hi << 32) | imap.pba_of_lba0_lo) * pd.sector_size

        def open_candidate(slot_to_pd: dict[int, IMSMPhysicalDisk]):
            disk_map = {s: (data_start_of(pd), pd) for s, pd in slot_to_pd.items()}
            return IMSMVirtualDisk(self.mpb, 0, dev, vol, imap, ords, disk_map).open()

        size = ((dev.size_high << 32) | dev.size_low) * SECTOR_SIZE
        rows = (imap.num_data_stripes_hi << 32) | imap.num_data_stripes_lo
        rec = infer.infer_slots(physical_disks, imap.num_members, Level(level).name, open_candidate, size,
                                data_start_of, imap.blocks_per_strip * SECTOR_SIZE, rows)
        if rec["accepted"]:
            for pd, slot in zip(physical_disks, rec["slots"], strict=True):
                pd.slot = slot
                pd.slot_source = infer.SLOT_SOURCE
            rec["slot_of_input"] = {
                str(getattr(pd, "input_index", i)): slot
                for i, (pd, slot) in enumerate(zip(physical_disks, rec["slots"], strict=True))
            }
        return rec


def _convert_level(raid_level: int, num_members: int) -> tuple[Level, int, int]:
    if raid_level == c_imsm.IMSM_T_RAID0:
        return Level.RAID0, 0, num_members
    if raid_level == c_imsm.IMSM_T_RAID1:
        if num_members == 2:
            return Level.RAID1, 0, num_members
        return Level.RAID10, 0x102, num_members  # get_imsm_raid_level: RAID1 over >2 members is RAID10
    if raid_level == c_imsm.IMSM_T_RAID5:
        return Level.RAID5, Layout.LEFT_ASYMMETRIC, num_members  # imsm_level_to_layout(5)
    raise IMSMError(f"unsupported IMSM raid_level {raid_level}")


class IMSMVirtualDisk(VirtualDisk):
    def __init__(
        self,
        mpb: MPB,
        dev_idx: int,
        dev: c_imsm.imsm_dev,
        vol: c_imsm.imsm_vol,
        imap: c_imsm.imsm_map,
        ords: list[int],
        disk_map: dict,
    ):
        self.mpb = mpb
        self.dev = dev
        self.vol = vol
        self.map = imap
        self.disk_ord_tbl = ords
        self.map_state = imap.map_state
        self.failed_disk_num = imap.failed_disk_num
        self.blocks_per_strip = imap.blocks_per_strip
        self.num_data_stripes = (imap.num_data_stripes_hi << 32) | imap.num_data_stripes_lo
        self.blocks_per_member = (imap.blocks_per_member_hi << 32) | imap.blocks_per_member_lo
        serials = mpb.disk_serials()
        self.slot_serials = [serials[o & ~(0xFF << 24)].decode(errors="replace") for o in ords]
        self.slot_rebuilding = [bool(o & IMSM_ORD_REBUILD) for o in ords]
        level, layout, num_disks = _convert_level(imap.raid_level, imap.num_members)
        name = bytes(dev.volume).split(b"\x00", 1)[0].decode(errors="replace")
        size = ((dev.size_high << 32) | dev.size_low) * SECTOR_SIZE
        uuid = f"{mpb.family_num:08x}:{dev_idx}"
        super().__init__(name, uuid, size, level, layout, imap.blocks_per_strip * SECTOR_SIZE, num_disks, disk_map)

    def open(self):
        """Return a file-like object of the volume; refuses when two inputs claim one slot."""
        if getattr(self, "member_set_error", None):
            raise IMSMMemberSetError(self.member_set_error)
        return super().open()

    @property
    def missing_slots(self) -> list[int]:
        return sorted(set(range(self.num_disks)) - set(self.disk_map))

    def __repr__(self) -> str:
        return (
            f"<IMSMVirtualDisk name={self.name!r} level={int(self.level)} members={self.num_disks} "
            f"chunk={self.stripe_size} size={self.size} present={sorted(self.disk_map)}>"
        )
