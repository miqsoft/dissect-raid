from __future__ import annotations

import io
import zlib
from typing import TYPE_CHECKING, BinaryIO

from dissect.util import ts

from dissect.volume.ddf.c_ddf import c_ddf
from dissect.volume.exceptions import DDFError, MemberSetError
from dissect.volume.raid.raid import (
    RAID,
    Configuration,
    PhysicalDisk,
    VirtualDisk,
    is_member_metadata_read_error,
)
from dissect.volume.raid.stream import Layout, Level

if TYPE_CHECKING:
    from dissect.volume.raid.raid import (
        DiskMap,
    )

DEFAULT_SECTOR_SIZE = 512

DECADE = 3600 * 24 * (365 * 10 + 2)


class DDF(RAID):
    """Read DDF RAID virtual disks from member images.

    Member-set identity: every input's configuration ID is ``ddf:<DDF_Header_GUID hex>`` (the 24
    bytes of the anchor header's GUID). Inputs are grouped into one :class:`DDFConfiguration` per
    ID, as before. :meth:`~dissect.volume.raid.raid.RAID.select_configuration` returns the one to
    read, or raises :class:`~dissect.volume.exceptions.MemberSetError` when several IDs are present
    and none is named, or when two inputs carry the same PD reference and so claim the same slot
    (``slot_claimed_twice(slot <s>: inputs <i>, <j>)``). Such a slot is never overwritten; the
    virtual disk then refuses to open. ``Sequence_Number`` is reported as the member's generation.
    It is not used to choose between copies.

    Args:
        tolerate_unlabeled: When ``True``, an input without a DDF anchor is listed as unlabeled
            instead of raising. An input whose anchor, or both of whose header copies, cannot be READ
            (an ``OSError``) is listed the same way but excluded as
            ``member_metadata_unreadable``: an absent member. At least one input must still be a DDF member.

    Anchor scan: when the anchor sector cannot be READ (an ``OSError``; a readable anchor with
    a wrong signature still means "not a DDF member"), the member's tail is scanned for a header copy that
    verifies on its own (signature, CRC, type, its own LBA) and agrees with its partner copy when that reads
    (:func:`scan_for_header`); it stands in for the anchor (``DDFPhysicalDisk.anchor_source``,
    ``DDF.metadata_scanned_inputs``). No verified copy: the anchor's own error, as before.

    Header copies: the sections are read relative to the primary header; when the primary
    header or one of its sections cannot be read (or carries a wrong signature), the secondary header and
    its sections are read instead (``DDFPhysicalDisk.active_header`` / ``header_fallback_reason``).
    """

    def __init__(
        self,
        fh: list[BinaryIO | DDFPhysicalDisk] | BinaryIO | DDFPhysicalDisk,
        sector_size: int = DEFAULT_SECTOR_SIZE,
        tolerate_unlabeled: bool = False,
    ):
        fhs = [fh] if not isinstance(fh, list) else fh
        physical_disks = []
        identity = {}
        first_error = None
        unreadable: dict[int, str] = {}
        #: {input: how its unreadable anchor was replaced by a verified header copy}
        scanned: dict[int, dict] = {}
        self.metadata_scanned_inputs = scanned
        for i, f in enumerate(fhs):
            if isinstance(f, DDFPhysicalDisk):
                pd = f
            else:
                try:
                    pd = DDFPhysicalDisk(f, sector_size)
                except (DDFError, EOFError, OSError) as e:
                    if not tolerate_unlabeled or (isinstance(e, OSError) and not is_member_metadata_read_error(e)):
                        raise
                    first_error = first_error or e
                    if is_member_metadata_read_error(e):
                        # anchor, or both header copies, unreadable: an ABSENT member
                        unreadable[i] = f"{type(e).__name__}: {e}"
                    identity[i] = {"input": i, "configuration_id": None, "slot": None, "member_id": None,
                                   "generation": None}
                    continue
            pd.input_index = i
            physical_disks.append(pd)
            if getattr(pd, "anchor_source", "anchor") != "anchor":
                scanned[i] = {"anchor_source": pd.anchor_source, "anchor_read_error": pd.anchor_scan_reason,
                              **pd.anchor_scan}
        if not physical_disks and first_error is not None:
            # no input is a DDF member: raise what the first one raised, exactly as without tolerate_unlabeled
            raise first_error

        config_map = {}
        for pd in physical_disks:
            config_map.setdefault(pd.anchor.DDF_Header_GUID, []).append(pd)

        configurations = [DDFConfiguration(disks) for disks in config_map.values()]
        for conf in configurations:
            for pd in conf.physical_disks:
                identity[pd.input_index] = {
                    "input": pd.input_index,
                    "configuration_id": conf.configuration_id,
                    "slot": conf.slot_of_input.get(pd.input_index),
                    "member_id": bytes(pd.guid).hex(),
                    "generation": int(pd.header.Sequence_Number),
                }
        self.member_identity = [identity[i] for i in sorted(identity)]
        self.metadata_unreadable_inputs = unreadable
        super().__init__(configurations)


class DDFConfiguration(Configuration):
    def __init__(self, physical_disks: list[DDFPhysicalDisk]):
        pd_map: dict[int, DDFPhysicalDisk] = {}
        vde_map: dict[bytes, VirtualDiskRecord] = {}
        vdcr_map: dict[bytes, VirtualDiskConfigurationRecord] = {}
        vdcr_uniq: dict[tuple[bytes, int], VirtualDiskConfigurationRecord] = {}
        #: PD reference -> every input carrying it, in input order (more than one: a slot claimed twice)
        claims: dict[int, list[DDFPhysicalDisk]] = {}

        self.configuration_id = f"ddf:{bytes(physical_disks[0].anchor.DDF_Header_GUID).hex()}"
        for pd in physical_disks:
            claims.setdefault(pd.reference, []).append(pd)
            # the first input carrying a reference keeps it: a slot is never overwritten
            pd_map.setdefault(pd.reference, pd)
            vde_map.update({vde.guid: vde for vde in pd.virtual_disk_records})
            vdcr_map.update({vdcr.guid: vdcr for vdcr in pd.virtual_disk_configuration_records})
            vdcr_uniq.update(
                {(vdcr.guid, vdcr.secondary_element_seq): vdcr for vdcr in pd.virtual_disk_configuration_records}
            )

        vd_map: dict = {}
        #: input -> its slot in the first virtual disk that maps it
        self.slot_of_input: dict[int, int] = {}
        conflicts: list[tuple[int, int, int]] = []
        for vdcr in vdcr_uniq.values():
            vd_pd_map = vd_map.setdefault(vdcr.guid, {})

            count = vdcr.primary_element_count
            sec = 0 if vdcr.secondary_element_count == 1 else vdcr.secondary_element_seq

            i = 0
            for starting_block, pds in zip(vdcr.starting_block, vdcr.physical_disk_sequence, strict=False):
                if matched_pd := pd_map.get(pds):
                    slot = sec * count + i
                    vd_pd_map[slot] = (starting_block, matched_pd)
                    claimants = claims[pds]
                    for pd in claimants:
                        self.slot_of_input.setdefault(getattr(pd, "input_index", None), slot)
                    if len(claimants) > 1:
                        conflicts.append(
                            (slot, getattr(claimants[0], "input_index", None), getattr(claimants[1], "input_index", None))
                        )

                if pds != 0xFFFFFFFF:
                    i += 1

        self.member_set_error = None
        if conflicts:
            slot, a, b = min(conflicts, key=lambda c: (c[0], c[1] if c[1] is not None else -1))
            self.member_set_error = f"slot_claimed_twice(slot {slot}: inputs {a}, {b})"

        virtual_disks = [DDFVirtualDisk(vdcr_map[guid], vde_map[guid], vd_map[guid]) for guid in vd_map]
        for vd in virtual_disks:
            vd.member_set_error = self.member_set_error
        super().__init__(physical_disks, virtual_disks)


class DDFVirtualDisk(VirtualDisk):
    def __init__(
        self,
        vdcr: VirtualDiskConfigurationRecord,
        vdr: VirtualDiskRecord,
        disks: DiskMap,
    ):
        self.vdcr = vdcr
        self.vdr = vdr
        self.disks = disks

        if (block_size := self.vdcr.block_size) == 0xFFFF:
            block_size = next(iter(disks.values()))[1].block_size

        level, layout, num_disks = _convert_raid_layout(
            vdcr.primary_raid_level,
            vdcr.raid_level_qualifier,
            vdcr.secondary_raid_level,
            vdcr.primary_element_count,
            vdcr.secondary_element_count,
        )

        super().__init__(
            self.vdr.name,
            self.vdr.guid.hex(),
            self.vdcr.size * block_size,
            level,
            layout,
            (2**self.vdcr.strip_size) * block_size,
            num_disks,
            disks,
        )

    def open(self) -> BinaryIO:
        """Return a file-like object of the virtual disk; refuses when two inputs claim one slot."""
        if getattr(self, "member_set_error", None):
            raise MemberSetError(self.member_set_error)
        return super().open()

    @property
    def virtual_disk_configuration_record(self) -> VirtualDiskConfigurationRecord:
        return self.vdcr

    @property
    def virtual_disk_record(self) -> VirtualDiskRecord:
        return self.vdr


class DDFPhysicalDisk(PhysicalDisk):
    def __init__(self, fh: BinaryIO, sector_size: int = DEFAULT_SECTOR_SIZE):
        self.sector_size = sector_size

        #: where the anchor came from ("anchor": the last sector, as always; or
        #: "scan:<primary|secondary>@<lba>": the anchor sector could not be READ and a verified header copy
        #: found by scanning the member's tail stands in for it), and the anchor's own read error then
        self.anchor_source = "anchor"
        self.anchor_scan_reason = None
        self.anchor_scan = None
        try:
            fh.seek(-sector_size, io.SEEK_END)
            self.anchor = c_ddf.DDF_Header(fh)
        except OSError as e:
            if not is_member_metadata_read_error(e):
                raise
            # only an unreadable anchor (never a readable one with a wrong signature) is scanned for
            scan = scan_for_header(fh, sector_size)
            if scan is None:
                raise
            self.anchor = scan["header"]
            self.anchor_source = f"scan:{scan['type']}@{scan['lba']}"
            self.anchor_scan_reason = f"{type(e).__name__}: {e}"
            self.anchor_scan = {k: v for k, v in scan.items() if k != "header"}
        if self.anchor.Signature != c_ddf.DDF_HEADER_SIGNATURE:
            raise DDFError(
                "Invalid DDF anchor header. "
                f"Signature: {self.anchor.Signature:#010x}, expected {c_ddf.DDF_HEADER_SIGNATURE:#x}"
            )

        self.primary_header_offset = self.anchor.Primary_Header_LBA * sector_size
        self.secondary_header_offset = None
        if self.anchor.Secondary_Header_LBA != 0xFFFFFFFFFFFFFFFF:
            self.secondary_header_offset = self.anchor.Secondary_Header_LBA * sector_size

        #: which header copy the sections were read from ("primary" | "secondary"), and why the
        #: primary was not used (None when it was). The secondary header is the DDF's own second copy of the
        #: header and its sections (SNIA DDF 2.0, 5.5); every section offset is relative to the header read.
        self.active_header = "primary"
        self.header_fallback_reason = None
        self.secondary_header = None
        try:
            self.primary_header = self._read_header_and_sections(fh, self.primary_header_offset)
        except (OSError, DDFError) as e:
            if self.secondary_header_offset is None:
                raise
            try:
                self.secondary_header = self._read_header_and_sections(fh, self.secondary_header_offset)
            except (OSError, DDFError):
                raise e from None  # neither copy reads: the primary's own error, as before
            self.primary_header = None
            self.active_header = "secondary"
            self.header_fallback_reason = f"{type(e).__name__}: {e}"
        else:
            if self.secondary_header_offset is not None:
                try:
                    fh.seek(self.secondary_header_offset)
                    self.secondary_header = c_ddf.DDF_Header(fh)
                except OSError:
                    # the primary copy read in full; an unreadable secondary header is not needed
                    self.secondary_header = None
        self.active_header_offset = (
            self.primary_header_offset if self.active_header == "primary" else self.secondary_header_offset
        )
        #: the header whose sections are in use (its Sequence_Number is the member's generation)
        self.header = self.primary_header if self.active_header == "primary" else self.secondary_header

        self.guid = self.physical_disk_data.guid
        self.reference = self.physical_disk_data.reference

        my_pdr = next((pdr for pdr in self.physical_disk_records if pdr.reference == self.reference), None)
        if not my_pdr:
            raise DDFError(f"Physical disk does not have a physical disk record: {self.reference:#010x}")

        self.type = my_pdr.type
        self.state = my_pdr.state
        self.path_information = my_pdr.path_information
        self.block_size = my_pdr.block_size if my_pdr.block_size != 0xFFFF else self.sector_size

        super().__init__(fh, 0, my_pdr.size * self.block_size)

    def _read_header_and_sections(self, fh: BinaryIO, header_offset: int) -> c_ddf.DDF_Header:
        """Read one header copy and every section relative to it; raise on any read error or bad signature."""
        sector_size = self.sector_size
        fh.seek(header_offset)
        header = c_ddf.DDF_Header(fh)

        fh.seek(header_offset + (self.anchor.Controller_Data_Section * sector_size))
        self.controller_data = ControllerData(fh)

        physical_disk_records_offset = header_offset + (self.anchor.Physical_Disk_Records_Section * sector_size)
        self.physical_disk_records = _read_physical_disk_records(fh, physical_disk_records_offset)

        virtual_disk_records_offset = header_offset + (self.anchor.Virtual_Disk_Records_Section * sector_size)
        self.virtual_disk_records = _read_virtual_disk_records(fh, virtual_disk_records_offset)

        configuration_records_offset = header_offset + (self.anchor.Configuration_Records_Section * sector_size)
        self.virtual_disk_configuration_records = _read_virtual_disk_configuration_records(
            fh,
            configuration_records_offset,
            self.anchor.Configuration_Records_Section_Length // self.anchor.Configuration_Record_Length,
            self.anchor.Configuration_Record_Length * sector_size,
            self.anchor.Max_Primary_Element_Entries,
        )

        fh.seek(header_offset + (self.anchor.Physical_Disk_Data_Section * sector_size))
        self.physical_disk_data = PhysicalDiskData(fh)
        return header

    def __repr__(self) -> str:
        return f"<DDFPhysicalDisk guid={self.guid} reference={self.reference:#08x} size={self.size}>"


class ControllerData:
    def __init__(self, fh: BinaryIO):
        self.header = _read_section_header(fh, c_ddf.Controller_Data, c_ddf.DDF_CONTROLLER_DATA_SIGNATURE)
        self.guid = self.header.Controller_GUID
        self.type = self.header.Controller_Type

    def __repr__(self) -> str:
        return f"<ControllerData guid={self.guid} type={self.type}>"


class PhysicalDiskData:
    def __init__(self, fh: BinaryIO):
        self.header = _read_section_header(fh, c_ddf.Physical_Disk_Data, c_ddf.DDF_PDD_SIGNATURE)

        self.guid = self.header.PD_GUID
        self.reference = self.header.PD_Reference

    def __repr__(self) -> str:
        return f"<PhysicalDiskData guid={self.guid} reference={self.reference:#x}>"


class PhysicalDiskRecord:
    def __init__(self, fh: BinaryIO):
        self.header = c_ddf.Physical_Disk_Entry(fh)

        self.guid = self.header.PD_GUID
        self.reference = self.header.PD_Reference
        self.type = self.header.PD_Type
        self.state = self.header.PD_State
        self.size = self.header.Configured_Size
        self.path_information = self.header.Path_Information
        self.block_size = self.header.Block_Size

    def __repr__(self) -> str:
        return f"<PhysicalDiskRecord guid={self.guid} reference={self.reference:#x}>"


class VirtualDiskRecord:
    def __init__(self, fh: BinaryIO):
        self.header = c_ddf.Virtual_Disk_Entry(fh)

        self.guid = self.header.VD_GUID
        self.number = self.header.VD_Number
        self.type = self.header.VD_Type
        self.state = self.header.VD_State
        self.init_state = self.header.Init_State
        name = self.header.VD_Name.split(b"\x00")[0]
        self.name = name.decode(encoding="utf-8") if self.type & 0x02 else name.decode(encoding="ascii")

    def __repr__(self) -> str:
        return f"<VirtualDiskRecord guid={self.guid} number={self.number} type={self.type:#x} name={self.name!r}>"


class VirtualDiskConfigurationRecord:
    def __init__(self, fh: BinaryIO, num_entries: int):
        self.header = c_ddf.VD_Configuration_Record(fh)

        self.guid = self.header.VD_GUID
        self.guid_timestamp = ts.from_unix(DECADE + int.from_bytes(self.guid[16:20], "little"))
        self.timestamp = ts.from_unix(DECADE + self.header.Timestamp)
        self.sequence_number = self.header.Sequence_Number
        self.primary_element_count = self.header.Primary_Element_Count
        self.strip_size = self.header.Strip_Size
        self.primary_raid_level = self.header.Primary_RAID_Level
        self.raid_level_qualifier = self.header.RAID_Level_Qualifier
        self.secondary_element_count = self.header.Secondary_Element_Count
        self.secondary_element_seq = self.header.Secondary_Element_Seq
        self.secondary_raid_level = self.header.Secondary_RAID_Level
        self.size = self.header.VD_Size
        self.block_size = self.header.Block_Size
        self.rotate_parity_count = self.header.Rotate_Parity_Count

        self.physical_disk_sequence = c_ddf.uint32[num_entries](fh)[: self.primary_element_count]
        self.starting_block = c_ddf.uint64[num_entries](fh)[: self.primary_element_count]

    def __repr__(self) -> str:
        return f"<VirtualDiskConfigurationRecord guid={self.guid}>"


#: how far back from the end of a member the anchor-loss scan looks for a DDF header copy. The
#: header copies sit in the metadata area at the end of the member (SNIA DDF 2.0, 5.2: the anchor points at
#: them); mdadm reserves 32 MiB there (primary 16 MiB, secondary 32 MiB before the end); the size is left to the
#: implementation, so the scan looks further, but never at the whole member.
DDF_ANCHOR_SCAN_LIMIT = 512 * 1024 * 1024
_SCAN_CHUNK = 1024 * 1024
DDF_HEADER_TYPE = {0x01: "primary", 0x02: "secondary"}
#: the bytes of a header copy that are its own: CRC (4..8) and Header_Type (112); the two copies agree on the rest
_COPY_OWN_BYTES = (range(4, 8), range(112, 113))


def ddf_header_crc(raw: bytes) -> int:
    """The DDF CRC of a 512-byte header: CRC-32 over the header with its CRC field set to 0xFFFFFFFF,
    initial value ~0 and no final inversion (as mdadm's ``calc_crc`` writes it; checked on every DDF header
    of the corpus)."""
    buf = bytearray(raw[:512])
    buf[4:8] = b"\xff\xff\xff\xff"
    return zlib.crc32(bytes(buf), 0xFFFFFFFF) ^ 0xFFFFFFFF


def _verified_copy(raw: bytes, lba: int) -> c_ddf.DDF_Header | None:
    """``raw`` (one sector at ``lba``) as a DDF header copy, or None: the signature, the CRC, a primary or
    secondary Header_Type, and the copy's own LBA field naming ``lba`` must all hold."""
    if len(raw) < 512 or raw[:4] != b"\xde\x11\xde\x11":
        return None
    hdr = c_ddf.DDF_Header(raw[:512])
    if hdr.CRC != ddf_header_crc(raw) or hdr.Header_Type not in DDF_HEADER_TYPE:
        return None
    own_lba = hdr.Primary_Header_LBA if hdr.Header_Type == 0x01 else hdr.Secondary_Header_LBA
    return hdr if own_lba == lba else None


def _same_but_own_bytes(a: bytes, b: bytes) -> bool:
    own = {i for r in _COPY_OWN_BYTES for i in r}
    return all(a[i] == b[i] for i in range(512) if i not in own)


def _read_sector(fh: BinaryIO, off: int, sector_size: int) -> bytes | None:
    """One sector, or None when it cannot be read (an OSError) or is short."""
    try:
        fh.seek(off)
        raw = fh.read(sector_size)
    except OSError as e:
        if not is_member_metadata_read_error(e):
            raise
        return None
    return raw if len(raw) == sector_size else None


def scan_for_header(
    fh: BinaryIO, sector_size: int = DEFAULT_SECTOR_SIZE, limit: int = DDF_ANCHOR_SCAN_LIMIT
) -> dict | None:
    """Find a verified DDF header copy in the member's tail when the anchor cannot be read.

    The sectors before the anchor are read backwards, at most ``limit`` bytes; an unreadable sector is
    skipped (and counted). The first sector from the end that verifies as a header copy (signature, CRC,
    primary/secondary type, its own LBA field naming the sector it was found in) is taken; its partner copy
    is then read at the LBA it names. When the partner reads and verifies, the two must agree on every byte
    but their own (CRC, Header_Type): a partner that disagrees refuses the scan (None), so a stale or foreign
    header is never used. A partner that cannot be read, or that is not a valid header copy, leaves the found
    copy standing on its own CRC. Returns {"header", "type", "lba", "partner", "unreadable_sectors",
    "scanned_bytes"} or None.
    """
    fh.seek(0, io.SEEK_END)
    size = fh.tell()
    end = size - sector_size  # the anchor sector itself is the one that did not read
    start = max(0, end - limit)
    start -= start % sector_size
    unreadable = 0
    pos = end
    while pos > start:
        lo = max(start, pos - _SCAN_CHUNK)
        try:
            fh.seek(lo)
            chunk = fh.read(pos - lo)
            if len(chunk) != pos - lo:
                raise EOFError
            sectors = [(lo + k, chunk[k : k + sector_size]) for k in range(0, len(chunk), sector_size)
                       if chunk[k : k + 4] == b"\xde\x11\xde\x11"]
        except (OSError, EOFError) as e:
            if isinstance(e, OSError) and not is_member_metadata_read_error(e):
                raise
            sectors = []
            for off in range(lo, pos, sector_size):
                raw = _read_sector(fh, off, sector_size)
                if raw is None:
                    unreadable += 1
                elif raw[:4] == b"\xde\x11\xde\x11":
                    sectors.append((off, raw))
        for off, raw in sorted(sectors, reverse=True):
            lba = off // sector_size
            hdr = _verified_copy(raw, lba)
            if hdr is None:
                continue
            partner_lba = hdr.Secondary_Header_LBA if hdr.Header_Type == 0x01 else hdr.Primary_Header_LBA
            partner = "none"
            if partner_lba != 0xFFFFFFFFFFFFFFFF and partner_lba * sector_size + sector_size <= size:
                praw = _read_sector(fh, partner_lba * sector_size, sector_size)
                if praw is None:
                    partner = "unreadable"
                elif (phdr := _verified_copy(praw, partner_lba)) is None or phdr.Header_Type == hdr.Header_Type:
                    partner = "not_a_header_copy"
                elif not _same_but_own_bytes(raw, praw):
                    return None  # the two copies disagree: neither is used
                else:
                    partner = "agrees"
            return {"header": hdr, "type": DDF_HEADER_TYPE[hdr.Header_Type], "lba": lba, "partner": partner,
                    "unreadable_sectors": unreadable, "scanned_bytes": end - off}
        pos = lo
    return None


def _type_name(structure: type) -> str:
    # cstruct structure types carry their name as __name__ (``structure.name`` raised AttributeError)
    return getattr(structure, "__name__", None) or getattr(structure, "name", None) or repr(structure)


def _read_section_header(
    fh: BinaryIO,
    structure: type[
        c_ddf.Physical_Disk_Records | c_ddf.Virtual_Disk_Records | c_ddf.Controller_Data | c_ddf.Physical_Disk_Data
    ],
    signature: int,
) -> c_ddf.Physical_Disk_Records | c_ddf.Virtual_Disk_Records | c_ddf.Controller_Data | c_ddf.Physical_Disk_Data:
    obj = structure(fh)
    if obj.Signature != signature:
        raise DDFError(f"Invalid {_type_name(structure)} header. Signature: {obj.Signature:#010x}, expected {signature:#x}")
    return obj


def _read_physical_disk_records(fh: BinaryIO, offset: int) -> list[PhysicalDiskRecord]:
    fh.seek(offset)
    header = _read_section_header(fh, c_ddf.Physical_Disk_Records, c_ddf.DDF_PDR_SIGNATURE)
    return [PhysicalDiskRecord(fh) for _ in range(header.Populated_PDEs)]


def _read_virtual_disk_records(fh: BinaryIO, offset: int) -> list[VirtualDiskRecord]:
    fh.seek(offset)
    header = _read_section_header(fh, c_ddf.Virtual_Disk_Records, c_ddf.DDF_VD_RECORD_SIGNATURE)
    return [VirtualDiskRecord(fh) for _ in range(header.Populated_VDEs)]


def _read_virtual_disk_configuration_records(
    fh: BinaryIO, offset: int, count: int, size: int, num_entries: int
) -> list[VirtualDiskConfigurationRecord]:
    result = []
    for _ in range(count):
        fh.seek(offset)
        obj = VirtualDiskConfigurationRecord(fh, num_entries)

        if obj.header.Signature != c_ddf.DDF_VDCR_SIGNATURE:
            continue

        result.append(obj)
        offset += size

    return result


def _convert_raid_layout(prl: int, rlq: int, srl: int, pec: int, sec: int) -> tuple[Level, Layout, int]:
    """Convert DDF RAID layout to a layout we can work with.

    Args:
        prl: The DDF Primary RAID Level.
        rlq: The DDF RAID Level Qualifier.
        srl: The DDF Secondary RAID Level.
        pec: The DDF Primary Element Count
        sec: The DDF Secondary Element Count.
    """
    level = None
    layout = None
    num_disks = pec

    if sec > 1:
        if prl != c_ddf.DDF_VDCR_RAID1 or srl not in (c_ddf.DDF_VDCR_2STRIPED, c_ddf.DDF_VDCR_2SPANNED):
            raise ValueError(f"Unsupported secondary RAID level: {srl}")

        if num_disks == 2 and rlq == c_ddf.DDF_VDCR_RAID1_SIMPLE:
            layout = 0x102  # 2 near copies, 1 far copy
        elif num_disks == 3 and rlq == c_ddf.DDF_VDCR_RAID1_MULTI:
            layout = 0x103  # 3 near copies, 1 far copy

        num_disks *= sec
        level = Level.RAID10

    else:
        if prl == c_ddf.DDF_VDCR_CONCAT:
            level = Level.LINEAR

        elif prl == c_ddf.DDF_VDCR_RAID0:
            if rlq != c_ddf.DDF_VDCR_RAID0_SIMPLE:
                raise ValueError(f"Unsupported DDF RAID0 layout: ({prl}, {rlq})")

            level = Level.RAID0

        elif prl == c_ddf.DDF_VDCR_RAID1:
            if not (
                (rlq == c_ddf.DDF_VDCR_RAID1_SIMPLE and num_disks == 2)
                or (rlq == c_ddf.DDF_VDCR_RAID1_MULTI and num_disks == 3)
            ):
                raise ValueError(f"Unsupported DDF RAID1 layout: ({prl}, {rlq})")

            level = Level.RAID1

        elif prl == c_ddf.DDF_VDCR_RAID1E:
            if rlq == c_ddf.DDF_VDCR_RAID1E_ADJACENT:
                layout = 0x102
            elif rlq == c_ddf.DDF_VDCR_RAID1E_OFFSET:
                layout = 0x201
            else:
                raise ValueError(f"Unsupported DDF RAID1E layout: ({prl}, {rlq})")

            level = Level.RAID10

        elif prl == c_ddf.DDF_VDCR_RAID4:
            if rlq != c_ddf.DDF_VDCR_RAID4_N:
                raise ValueError(f"Unsupported DDF RAID4 layout: ({prl}, {rlq})")

            level = Level.RAID4

        elif prl == c_ddf.DDF_VDCR_RAID5:
            if rlq == c_ddf.DDF_VDCR_RAID5_N_RESTART:
                layout = Layout.LEFT_ASYMMETRIC
            elif rlq == c_ddf.DDF_VDCR_RAID5_0_RESTART:
                layout = Layout.RIGHT_ASYMMETRIC
            elif rlq == c_ddf.DDF_VDCR_RAID5_N_CONTINUE:
                layout = Layout.LEFT_SYMMETRIC
            else:
                raise ValueError(f"Unsupported DDF RAID5 layout: ({prl}, {rlq})")

            level = Level.RAID5

        elif prl == c_ddf.DDF_VDCR_RAID6:
            if rlq == c_ddf.DDF_VDCR_RAID5_N_RESTART:
                layout = Layout.ROTATING_N_RESTART
            elif rlq == c_ddf.DDF_VDCR_RAID6_0_RESTART:
                layout = Layout.ROTATING_ZERO_RESTART
            elif rlq == c_ddf.DDF_VDCR_RAID5_N_CONTINUE:
                layout = Layout.ROTATING_N_CONTINUE
            else:
                raise ValueError(f"Unsupported DDF RAID6 layout: ({prl}, {rlq})")

            level = Level.RAID6
        else:
            raise ValueError(f"Unsupported DDF RAID layout: ({prl}, {rlq})")

    return level, layout, num_disks
