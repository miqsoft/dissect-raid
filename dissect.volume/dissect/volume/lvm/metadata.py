from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime  # noqa: TC003
from functools import cache
from types import UnionType
from typing import TYPE_CHECKING, BinaryIO, get_args, get_origin, get_type_hints

from dissect.util import ts
from dissect.util.stream import MappingStream

from dissect.volume.dm.thin import ThinPool
from dissect.volume.exceptions import LVM2Error, RAIDError
from dissect.volume.lvm.c_lvm2 import SECTOR_SIZE
from dissect.volume.lvm.physical import LVM2Device  # noqa: TC001
from dissect.volume.raid.raid import PhysicalDisk, VirtualDisk
from dissect.volume.raid.stream import Layout, Level

if TYPE_CHECKING:
    from dissect.util.stream import RunlistStream


@dataclass(init=False)
class MetaBase:
    @classmethod
    def from_dict(cls, obj: dict, name: str | None = None, parent: MetaBase | None = None) -> MetaBase:
        inst = cls()
        inst._from_dict(obj, name=name, parent=parent)
        return inst

    def _from_dict(self, obj: dict, name: str | None = None, parent: MetaBase | None = None) -> None:
        for field_name, field_type in get_type_hints(self.__class__).items():
            if field_name.startswith("_"):
                continue

            type_ = get_origin(field_type)

            if type_ is UnionType and field_type == field_type | None:
                value = obj.get(field_name)
                field_type = get_args(field_type)[0]
                type_ = get_origin(field_type)
            else:
                value = obj[field_name]

            if type_ is dict and issubclass((value_type := get_args(field_type)[1]), MetaBase):
                value = {k: value_type.from_dict(v, name=k, parent=self) for k, v in (value or {}).items()}

            setattr(self, field_name, value)


@dataclass(init=False)
class VolumeGroup(MetaBase):
    id: str
    seqno: int
    status: list[str]
    flags: list[str]
    extent_size: int
    max_lv: int
    max_pv: int
    physical_volumes: dict[str, PhysicalVolume]
    logical_volumes: dict[str, LogicalVolume]

    system_id: str | None
    allocation_policy: str | None
    profile: str | None
    metadata_copies: int | None
    tags: list[str] | None
    historical_logical_volumes: dict[str, HistoricalLogicalVolume] | None
    format: str | None
    lock_type: str | None
    lock_args: str | None

    # Internal fields
    _name: str

    def __repr__(self) -> str:
        return f"<VolumeGroup name={self.name} id={self.id}>"

    @property
    def name(self) -> str:
        return self._name

    @property
    def pv(self) -> list[PhysicalVolume]:
        return list(self.physical_volumes.values())

    @property
    def lv(self) -> list[LogicalVolume]:
        return list(self.logical_volumes.values())

    def attach(self, devices: dict[str, LVM2Device]) -> None:
        for pv in self.physical_volumes.values():
            pv._dev = devices.get(pv.id.replace("-", ""))

    def _from_dict(self, obj: dict, name: str | None = None, parent: MetaBase | None = None) -> None:
        super()._from_dict(obj, name=name, parent=parent)
        self._name = name


@dataclass(init=False)
class PhysicalVolume(MetaBase):
    id: str
    status: list[str]
    pe_start: int
    pe_count: int

    dev_size: int | None
    device: str | None
    device_id: str | None
    device_id_type: str | None
    ba_start: int | None
    ba_size: int | None
    tags: list[str] | None

    # Internal fields
    _name: str
    _volume_group: VolumeGroup
    _dev: LVM2Device | None

    def __repr__(self) -> str:
        return f"<PhysicalVolume name={self.name} id={self.id}>"

    @property
    def name(self) -> str:
        return self._name

    @property
    def vg(self) -> VolumeGroup:
        return self._volume_group

    @property
    def volume_group(self) -> VolumeGroup:
        return self._volume_group

    @property
    def dev(self) -> LVM2Device | None:
        return self._dev

    @property
    def size(self) -> int:
        """Return the size of the physical volume in bytes.

        This can sometimes be larger than what the LVM2Device dictates, in which case the VolumeGroup overwrites it:
            https://github.com/lvmteam/lvm2/blob/6e208b81ec587434097de3207fbd1ecd7a0afb8c/lib/format_text/layout.h#L44

        From the code, this is also the value the pvck tool uses to update pv_header.device_size_xl.
        """
        # This size is also displayed when showing physical device information with pvdisplay:
        #   https://github.com/lvmteam/lvm2/blob/6e208b81ec587434097de3207fbd1ecd7a0afb8c/lib/display/display.c#L291
        if self.dev_size:
            return self.dev_size * self.vg.extent_size
        # The size of the stripes on this device + size of the metadata
        return (self.pe_start + self.pe_count * self.vg.extent_size) * SECTOR_SIZE

    def _from_dict(self, obj: dict, name: str | None = None, parent: MetaBase | None = None) -> None:
        super()._from_dict(obj, name=name, parent=parent)
        self._name = name
        self._volume_group = parent

    def open(self) -> BinaryIO:
        """Opens the physical device.

        Automatically uses the corect size as determined by :attr:`size`
        """
        if self.dev is None:
            raise LVM2Error(f"Physical volume not found: {self.name} (id={self.id}, device={self.device})")

        stream: RunlistStream = self.dev.open()
        if stream.size >= self.size:
            return stream

        size = max(stream.size, self.size)
        area = self.dev._data_area_descriptors[0]

        stream.runlist = [(area.offset // SECTOR_SIZE, size // SECTOR_SIZE)]
        stream.size = size
        return stream


@dataclass(init=False)
class LogicalVolume(MetaBase):
    id: str
    status: list[str]
    flags: list[str]
    segment_count: int

    creation_time: datetime | None
    creation_host: str | None
    lock_args: str | None
    allocation_policy: str | None
    profile: str | None
    read_ahead: int | None
    tags: list[str] | None

    # Internal fields
    _name: str
    _volume_group: VolumeGroup
    _segments: list[Segment]

    def __repr__(self) -> str:
        return f"<LogicalVolume name={self.name} id={self.id} segments={len(self.segments)}>"

    @property
    def name(self) -> str:
        return self._name

    @property
    def vg(self) -> VolumeGroup:
        return self._volume_group

    @property
    def volume_group(self) -> VolumeGroup:
        return self._volume_group

    @property
    def segments(self) -> list[Segment]:
        return self._segments

    @property
    def is_visible(self) -> bool:
        return "VISIBLE" in self.status

    @property
    def type(self) -> str | None:
        return self.segments[0].type if len(self.segments) else None

    def open(self, align: int | None = None) -> BinaryIO:
        """Open the LV as one stream. ``align`` (default: the stream class's own) is the read
        granularity of this LV's mapping layers; a RAID leg is opened with ``SECTOR_SIZE`` so that
        a failing sector costs that sector, not the 8 KiB block around it (see ``RAIDSegment.open``)."""
        kw = {} if align is None else {"align": align}
        stream = MappingStream(**kw)
        extent_size = self.volume_group.extent_size * SECTOR_SIZE
        for segment in self.segments:
            offset = segment.start_extent * extent_size
            size = segment.extent_count * extent_size
            seg_stream = segment.open(**kw) if kw and isinstance(segment, StripedSegment) else segment.open()
            stream.add(offset, size, seg_stream)
        return stream

    def _from_dict(self, obj: dict, name: str | None = None, parent: MetaBase | None = None) -> None:
        super()._from_dict(obj, name=name, parent=parent)
        self._name = name
        self._volume_group = parent
        self._segments = [Segment.from_dict(v, name=k, parent=self) for k, v in obj.items() if isinstance(v, dict)]


@dataclass(init=False)
class HistoricalLogicalVolume(MetaBase):
    id: str
    name: str | None
    creation_time: datetime | None
    removal_time: datetime | None
    origin: str | None
    descendants: list[str] | None

    # Internal fields
    _volume_group: VolumeGroup

    def __repr__(self) -> str:
        return f"<HistoricalLogicalVolume name={self.name} id={self.id} removal_time={self.removal_time}>"

    @property
    def vg(self) -> VolumeGroup:
        return self._volume_group

    @property
    def volume_group(self) -> VolumeGroup:
        return self._volume_group

    def _from_dict(self, obj: dict, name: str | None = None, parent: MetaBase | None = None) -> None:
        super()._from_dict(obj, name=name, parent=parent)
        self.name = self.name or name
        self._volume_group = parent

        if self.creation_time:
            self.creation_time = ts.from_unix(self.creation_time)

        if self.removal_time:
            self.removal_time = ts.from_unix(self.removal_time)


@dataclass(init=False)
class Segment(MetaBase):
    start_extent: int
    extent_count: int
    type: str

    reshape_count: int | None
    data_copies: int | None
    tags: list[str] | None

    # Internal fields
    _name: str
    _logical_volume: LogicalVolume
    _flags: list[str]

    def __repr__(self) -> str:
        fields = (
            f"start_extent={self.start_extent} extent_count={self.extent_count} type={self.type} flags={self.flags}"
        )
        return f"<{self.__class__.__name__} {fields}>"

    @property
    def name(self) -> str:
        return self._name

    @property
    def lv(self) -> LogicalVolume:
        return self._logical_volume

    @property
    def logical_volume(self) -> LogicalVolume:
        return self._logical_volume

    @property
    def flags(self) -> list[str]:
        return self._flags

    def open(self) -> BinaryIO:
        raise NotImplementedError(f"{self.__class__.__name__} is not implemented yet")

    @classmethod
    def from_dict(cls, obj: dict, name: str | None = None, parent: MetaBase | None = None) -> Segment:
        SEGMENT_CLASS_MAP = {
            "linear": StripedSegment,
            "striped": StripedSegment,
            "mirror": MirrorSegment,
            "snapshot": SnapshotSegment,
            "thin": ThinSegment,
            "thin-pool": ThinPoolSegment,
            "cache": CacheSegment,
            "cache-pool": CachePoolSegment,
            "writecache": WriteCacheSegment,
            "integrity": IntegritySegment,
            "error": ErrorSegment,
            "free": FreeSegment,
            "zero": ZeroSegment,
            "vdo": VdoSegment,
            "vdo-pool": VdoPoolSegment,
            "raid": RAIDSegment,
            "raid0": RAIDSegment,
            "raid0_meta": RAIDSegment,
            "raid1": RAIDSegment,
            "raid10": RAIDSegment,
            "raid10_near": RAIDSegment,
            "raid4": RAIDSegment,
            "raid5": RAIDSegment,
            "raid5_n": RAIDSegment,
            "raid5_la": RAIDSegment,
            "raid5_ls": RAIDSegment,
            "raid5_ra": RAIDSegment,
            "raid5_rs": RAIDSegment,
            "raid6": RAIDSegment,
            "raid6_nc": RAIDSegment,
            "raid6_nr": RAIDSegment,
            "raid6_zr": RAIDSegment,
            "raid6_la_6": RAIDSegment,
            "raid6_ls_6": RAIDSegment,
            "raid6_ra_6": RAIDSegment,
            "raid6_rs_6": RAIDSegment,
            "raid6_n_6": RAIDSegment,
        }

        type = obj["type"].split("+", 1)[0]
        return super(Segment, SEGMENT_CLASS_MAP.get(type, Segment)).from_dict(obj, name=name, parent=parent)

    def _from_dict(self, obj: dict, name: str | None = None, parent: MetaBase | None = None) -> None:
        super()._from_dict(obj, name=name, parent=parent)
        self.type, *self._flags = self.type.split("+")
        self._name = name
        self._logical_volume = parent


@dataclass(init=False)
class StripedSegment(Segment):
    stripe_count: int
    stripe_size: int | None
    stripes: list[tuple[str, int]]

    def open(self, align: int | None = None) -> BinaryIO:
        stream = MappingStream() if align is None else MappingStream(align=align)
        pv = self._logical_volume._volume_group.physical_volumes
        extent_size = self._logical_volume._volume_group.extent_size * SECTOR_SIZE

        opened_pv = {}

        offset = 0
        for pv_name, extent_offset in self.stripes:
            if pv_name not in opened_pv:
                pv_fh = pv[pv_name].open()
                opened_pv[pv_name] = pv_fh
            else:
                pv_fh = opened_pv[pv_name]

            stripe_size = (self.stripe_size or self.extent_count) * extent_size
            stream.add(offset, stripe_size, pv_fh, extent_offset * extent_size)
            offset += stripe_size

        return stream

    def _from_dict(self, obj: dict, name: str | None = None, parent: MetaBase | None = None) -> None:
        super()._from_dict(obj, name=name, parent=parent)
        self.stripes = [tuple(self.stripes[i : i + 2]) for i in range(0, len(self.stripes), 2)]


@dataclass(init=False)
class MirrorSegment(Segment):
    mirror_count: int

    extents_moved: int | None
    region_size: int | None
    mirror_log: str | None
    mirrors: list[tuple[str, int]] | None

    def open(self) -> BinaryIO:
        # Just open the first mirror we can
        for lv_name, _ in self.mirrors:
            try:
                lv = self._logical_volume._volume_group.logical_volumes[lv_name]
                return lv.open()
            except Exception:  # noqa: PERF203
                pass
        else:
            raise LVM2Error("No mirrors available")

    def _from_dict(self, obj: dict, name: str | None = None, parent: MetaBase | None = None) -> None:
        super()._from_dict(obj, name=name, parent=parent)

        if self.mirrors:
            self.mirrors = [tuple(self.mirrors[i : i + 2]) for i in range(0, len(self.mirrors), 2)]


@dataclass(init=False)
class SnapshotSegment(Segment):
    chunk_size: int

    merging_store: str | None
    cow_store: str | None
    origin: str | None


@dataclass(init=False)
class ThinSegment(Segment):
    thin_pool: str
    transaction_id: int

    origin: str | None
    merge: str | None
    device_id: int | None
    external_origin: str | None

    def open(self) -> BinaryIO:
        extent_size = self._logical_volume._volume_group.extent_size * SECTOR_SIZE

        thin_pool_lv = self._logical_volume._volume_group.logical_volumes[self.thin_pool]
        thin_pool_segment: ThinPoolSegment = thin_pool_lv.segments[0]
        thin_pool = thin_pool_segment.open_pool()
        return thin_pool.open(self.device_id, self.extent_count * extent_size)


@dataclass(init=False)
class ThinPoolSegment(Segment):
    metadata: str
    pool: str
    transaction_id: int
    chunk_size: int

    discards: str | None
    zero_new_blocks: int | None
    crop_metadata: int | None

    def __init__(self):
        self.open_pool = cache(self.open_pool)

    def open(self) -> BinaryIO:
        raise RuntimeError("Opening a thin-pool for reading is not possible, use open_pool() instead")

    def open_pool(self) -> ThinPool:
        lvs = self._logical_volume._volume_group.logical_volumes
        return ThinPool(lvs[self.metadata].open(), lvs[self.pool].open())


@dataclass(init=False)
class CacheSegment(Segment):
    cache_pool: str
    origin: str

    cleaner: int | None
    chunk_size: int | None
    cache_mode: str | None
    policy: str | None
    policy_settings: dict[str, int] | None
    metadata_format: int | None
    metadata_start: int | None
    metadata_len: int | None
    data_start: int | None
    data_len: int | None
    metadata_id: str | None
    data_id: str | None


@dataclass(init=False)
class CachePoolSegment(Segment):
    data: str
    metadata: str

    metadata_format: int | None
    chunk_size: int | None
    cache_mode: str | None
    policy: str | None
    policy_settings: dict[str, int] | None


@dataclass(init=False)
class WriteCacheSegment(Segment):
    origin: str
    writecache: str
    writecache_block_size: int

    high_watermark: int | None
    low_watermark: int | None
    writeback_jobs: int | None
    autocommit_blocks: int | None
    autocommit_time: int | None
    fua: int | None
    nofua: int | None
    cleaner: int | None
    max_age: int | None
    metadata_only: int | None
    pause_writeback: int | None
    writecache_setting_key: str | None
    writecache_setting_val: str | None


@dataclass(init=False)
class IntegritySegment(Segment):
    origin: str
    data_sectors: int
    mode: str
    tag_size: int
    block_size: int
    internal_hash: str

    meta_dev: str | None
    recalculate: int | None
    journal_sectors: int | None
    interleave_sectors: int | None
    buffer_sectors: int | None
    journal_watermark: int | None
    commit_time: int | None
    bitmap_flush_interval: int | None
    sectors_per_bit: int | None


@dataclass(init=False)
class ErrorSegment(Segment):
    pass


@dataclass(init=False)
class FreeSegment(Segment):
    pass


@dataclass(init=False)
class ZeroSegment(Segment):
    pass


@dataclass(init=False)
class VdoSegment(Segment):
    vdo_pool: str
    vdo_offset: int


@dataclass(init=False)
class VdoPoolSegment(Segment):
    data: str
    header_size: int
    virtual_extents: int
    use_compression: bool
    use_deduplication: bool
    use_metadata_hints: bool
    minimum_io_size: int
    block_map_cache_size_mb: int
    block_map_era_length: int
    use_sparse_index: int
    index_memory_size_mb: int
    max_discard: int
    slab_size_mb: int
    ack_threads: int
    bio_threads: int
    bio_rotation: int
    cpu_threads: int
    hash_zone_threads: int
    logical_threads: int
    physical_threads: int

    write_policy: str | None


#: Maps an LVM RAID segment's ``type`` (already split from any ``+``-suffixed flags, see
#: ``Segment._from_dict``) to the ``(Level, Layout)`` pair the existing RAID stream classes expect.
#: Confidence varies -- see the entries marked "verified" vs "inferred" below.
_LVM_RAID_TYPE_MAP: dict[str, tuple[Level, Layout | None]] = {
    # Verified live against the real c3_lvm_raid5 corpus: bare "raid5" (LVM's default, written by
    # this LVM2 version with no explicit rotation suffix) decodes byte-exact as left-symmetric --
    # dm-raid's raid4/5/6 targets reuse the same personality/rotation code as Linux md, so this
    # tracks with md's own default.
    "raid5": (Level.RAID5, Layout.LEFT_SYMMETRIC),
    "raid5_ls": (Level.RAID5, Layout.LEFT_SYMMETRIC),
    # Inferred, NOT independently verified against a real corpus (only bare "raid5" exists in the
    # current fixture) -- same rotation semantics as the equivalent md layout, per dm-raid reusing
    # md's own raid5/6 personality code, but flagged here rather than silently claimed proven.
    "raid4": (Level.RAID4, Layout.PARITY_N),
    "raid5_la": (Level.RAID5, Layout.LEFT_ASYMMETRIC),
    "raid5_ra": (Level.RAID5, Layout.RIGHT_ASYMMETRIC),
    "raid5_rs": (Level.RAID5, Layout.RIGHT_SYMMETRIC),
    "raid5_n": (Level.RAID5, Layout.PARITY_N),
    "raid6_zr": (Level.RAID6, Layout.LEFT_SYMMETRIC_6),
    "raid6_nr": (Level.RAID6, Layout.RIGHT_SYMMETRIC_6),
    "raid6_nc": (Level.RAID6, Layout.LEFT_ASYMMETRIC_6),
    "raid6_la_6": (Level.RAID6, Layout.LEFT_ASYMMETRIC_6),
    "raid6_ls_6": (Level.RAID6, Layout.LEFT_SYMMETRIC_6),
    "raid6_ra_6": (Level.RAID6, Layout.RIGHT_ASYMMETRIC_6),
    "raid6_rs_6": (Level.RAID6, Layout.RIGHT_SYMMETRIC_6),
    "raid6_n_6": (Level.RAID6, Layout.PARITY_N_6),
    "raid0": (Level.RAID0, None),
    "raid0_meta": (Level.RAID0, None),
    # raid1 is handled specially in open() (opens the first available leg directly, mirroring
    # VirtualDisk.open()'s own Level.RAID1 handling) -- never routed through this map's Layout.
    "raid1": (Level.RAID1, None),
}


@dataclass(init=False)
class RAIDSegment(Segment):
    device_count: int
    region_size: int
    stripe_size: int

    # Real on-disk metadata only ever populates these for the RAID variants they're actually
    # relevant to (stripe_count never appears on a real "raid"-type segment at all -- that field is
    # only meaningful on plain "striped" segments; writebehind/min_recovery_rate/max_recovery_rate
    # are raid1/10-specific dm-raid options; data_copies/data_offset are raid10-specific;
    # raid0_lvs is raid0-specific) -- confirmed directly against the real c3_lvm_raid5 corpus, whose
    # raid5 segment has none of these. Declaring them non-optional made _from_dict's `obj[field_name]`
    # (MetaBase._from_dict) crash with KeyError on every real raid4/5/6 segment before RAIDSegment.open()
    # was ever reached.
    stripe_count: int | None
    writebehind: int | None
    min_recovery_rate: int | None
    max_recovery_rate: int | None

    data_copies: int | None
    data_offset: int | None
    raids: list[str] | None
    raid0_lvs: list[str] | None

    def _from_dict(self, obj: dict, name: str | None = None, parent: MetaBase | None = None) -> None:
        super()._from_dict(obj, name=name, parent=parent)

        if self.raids:
            # (rmeta_name, rimage_name) pairs, one per RAID leg -- NOT (name, offset) pairs.
            # rmeta_N is dm-raid's own superblock/bitmap area for that leg (irrelevant for reading
            # data bytes); rimage_N is an ordinary hidden LogicalVolume holding the leg's actual
            # data, already readable via its own (typically single-PV) StripedSegment. Confirmed
            # directly against the real corpus's raw parsed metadata dict, not assumed from naming
            # convention alone.
            self.raids = [tuple(self.raids[i : i + 2]) for i in range(0, len(self.raids), 2)]

    def open(self) -> BinaryIO:
        """Resolve this segment's RAID legs to their own already-working ``LogicalVolume.open()``
        streams, build a :class:`VirtualDisk`, and hand off to the existing
        :class:`~dissect.volume.raid.stream.RAID456Stream`/:class:`~dissect.volume.raid.stream.RAID10Stream`
        dispatch in :meth:`VirtualDisk.open` -- reusing that dispatch's degraded-read/``read_partial``
        support unchanged, rather than reimplementing any RAID math here.
        """
        if not self.raids:
            raise LVM2Error(f"RAID segment '{self.name}' has no 'raids' sub-LV list to resolve")

        mapped = _LVM_RAID_TYPE_MAP.get(self.type)
        if mapped is None:
            raise NotImplementedError(f"LVM RAID type '{self.type}' is not supported")
        level, layout = mapped

        if level == Level.RAID10:
            if self.data_copies != 2:
                raise NotImplementedError(
                    f"LVM RAID10 with data_copies={self.data_copies} is not supported "
                    "(only the 2-copy 'near' case is implemented and verified)"
                )
            # near_copies=data_copies, far_copies=1, far_offset=0 -- RAID10Stream's bit-packed
            # layout encoding (stream.py: near_copies | far_copies<<8 | far_offset<<16).
            layout = self.data_copies

        layout = layout if layout is not None else 0  # RAID0/RAID1 streams never read .layout

        vg = self._logical_volume._volume_group
        extent_size = vg.extent_size * SECTOR_SIZE

        disk_map = {}
        # A leg whose rimage cannot be opened because its PV is not among the devices handed to
        # LVM2 is left OUT of disk_map rather than aborting the whole LV: the RAID stream treats an
        # absent disk_map entry as a missing member (reconstructing within tolerance, and listing
        # the unrecoverable ranges in read_partial()'s .failures past it) -- which is exactly what a
        # missing PV is. Which legs were dropped, and why, is kept in `missing_legs`.
        self.missing_legs: list[tuple[int, str]] = []
        for i, (_rmeta_name, rimage_name) in enumerate(self.raids):
            try:
                # sector-aligned leg streams: the RAID stream retries a failed span per 512-byte
                # sub-block (RAID456Stream.partial_subblock_sizes); through the default 8 KiB-aligned
                # MappingStream every such read touched the whole 8 KiB block around it, so a bad sector on
                # one leg made its neighbouring readable sectors unavailable too, and two legs with bad
                # sectors in one 8 KiB block failed bytes that were recoverable.
                leg_stream = vg.logical_volumes[rimage_name].open(align=SECTOR_SIZE)
            except LVM2Error as e:
                self.missing_legs.append((i, str(e)))
                continue
            disk_map[i] = (0, PhysicalDisk(leg_stream, 0, leg_stream.size))

        virtual_disk = VirtualDisk(
            name=self.name,
            uuid=self.lv.id,
            size=self.extent_count * extent_size,
            level=level,
            layout=layout,
            stripe_size=(self.stripe_size or 0) * SECTOR_SIZE,
            num_disks=self.device_count,
            disk_map=disk_map,
        )
        try:
            return virtual_disk.open()
        except NotImplementedError as e:
            raise RAIDError(f"RAID segment '{self.name}' (type={self.type!r}): {e}") from e
