from __future__ import annotations

import warnings
from enum import IntEnum
from typing import TYPE_CHECKING, NamedTuple

from dissect.util.stream import AlignedStream, MappingStream

from dissect.volume.exceptions import RAIDError

if TYPE_CHECKING:
    from dissect.volume.raid.raid import DiskMap, PhysicalDisk, VirtualDisk


# --- GF(2^8) arithmetic for RAID6 dual-disk-loss (Reed-Solomon "Q" syndrome) reconstruction --------
#
# Reference: H. Peter Anvin, "The mathematics of RAID-6" (https://www.kernel.org/pub/linux/kernel/
# people/hpa/raid6.pdf), which is also the basis for the Linux kernel's own RAID6 implementation
# (lib/raid6/). Field: GF(2^8) with the irreducible polynomial x^8 + x^4 + x^3 + x^2 + 1 (0x11d),
# using generator g = {02} (0x02) -- exactly as specified in that paper (section 1, item 5/13 and
# section 2, equation 2). This specific field/generator choice matters: a different (even if also
# "valid") irreducible polynomial or generator would produce numerically different, incompatible
# results, so these are deliberately not derived from scratch but taken directly from that reference.
_GF_POLY = 0x11D
_GF_EXP = [0] * 512  # extended past 255 so `_GF_EXP[a_log + b_log]` never needs an extra modulo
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
    """Multiply two GF(2^8) elements."""
    if a == 0 or b == 0:
        return 0
    return _GF_EXP[_GF_LOG[a] + _GF_LOG[b]]


def _gf_pow_g(exponent: int) -> int:
    """Compute g**exponent (g = {02}, the generator used throughout this field), for any integer exponent.

    Exponents are taken modulo 255 (the order of the multiplicative group), so negative exponents
    (used for the "divide by g**x" steps in the reference paper) work directly.
    """
    return _GF_EXP[exponent % 255]


def _gf_inv(a: int) -> int:
    """Multiplicative inverse of a nonzero GF(2^8) element."""
    return _GF_EXP[255 - _GF_LOG[a]]


def _gf_mul_bytes(scalar: int, data: bytes) -> bytes:
    """Multiply every byte of `data` (each treated as an independent GF(2^8) element) by `scalar`."""
    if scalar == 0:
        return bytes(len(data))
    return bytes(data).translate(_gf_mul_table(scalar))


_GF_MUL_TABLES: dict[int, bytes] = {}


def _gf_mul_table(scalar: int) -> bytes:
    """256-byte translation table ``t[b] = scalar * b`` (cached), so a buffer is multiplied in C."""
    table = _GF_MUL_TABLES.get(scalar)
    if table is None:
        log_s = _GF_LOG[scalar]
        table = bytes(_GF_EXP[log_s + _GF_LOG[b]] if b else 0 for b in range(256))
        _GF_MUL_TABLES[scalar] = table
    return table


def _xor_bytes(a: bytes, b: bytes) -> bytes:
    if len(a) != len(b):
        raise ValueError(f"_xor_bytes: length mismatch ({len(a)} != {len(b)})")
    return (int.from_bytes(a, "little") ^ int.from_bytes(b, "little")).to_bytes(len(a), "little")


class Level(IntEnum):
    """RAID level identifiers."""

    LINEAR = -1
    # The rest is really just the RAID number
    RAID0 = 0
    RAID1 = 1
    RAID3 = 3
    RAID4 = 4
    RAID5 = 5
    RAID6 = 6
    RAID10 = 10


class Layout(IntEnum):
    """RAID layout identifiers.

    "Coincidentally" these align with Linux MD.
    """

    LEFT_ASYMMETRIC = 0  # Rotating Parity N with Data Restart
    RIGHT_ASYMMETRIC = 1  # Rotating Parity 0 with Data Restart
    LEFT_SYMMETRIC = 2  # Rotating Parity N with Data Continuation
    RIGHT_SYMMETRIC = 3  # Rotating Parity 0 with Data Continuation
    PARITY_0 = 4  # P or P,Q are initial devices
    PARITY_N = 5  # P or P,Q are final devices
    ROTATING_ZERO_RESTART = 8  # DDF PRL=6 RLQ=1
    ROTATING_N_RESTART = 9  # DDF PRL=6 RLQ=2
    ROTATING_N_CONTINUE = 10  # DDF PRL=6 RLQ=3
    LEFT_ASYMMETRIC_6 = 16
    RIGHT_ASYMMETRIC_6 = 17
    LEFT_SYMMETRIC_6 = 18
    RIGHT_SYMMETRIC_6 = 19
    PARITY_0_6 = 20
    PARITY_N_6 = PARITY_N


class LinearStream(MappingStream):
    """Implements a stream on a linear RAID set."""

    def __init__(self, virtual_disk: VirtualDisk):
        super().__init__()
        self.virtual_disk = virtual_disk
        self.disk_map: DiskMap = dict(sorted(virtual_disk.disk_map.items()))

        if len(self.disk_map) != virtual_disk.num_disks:
            raise RAIDError(f"Missing disks in linear RAID set {virtual_disk.uuid} ({virtual_disk.name})")

        offset = 0
        for disk_offset, disk in self.disk_map.values():
            self.add(offset, disk.size, disk.open(), disk_offset)
            offset += disk.size


class Zone(NamedTuple):
    zone_end: int
    dev_start: int
    devices: DiskMap


class UnrecoverableRange(NamedTuple):
    """A byte range within a :meth:`RAID456Stream.read_partial` request that could not be reconstructed.

    ``offset``/``length`` are absolute stream offsets (i.e. directly comparable to the ``offset``
    passed to ``read_partial``, not relative to it). ``reason`` is the stringified exception
    (``RAIDError`` or ``OSError``) that caused this specific sub-range to fail.
    """

    offset: int
    length: int
    reason: str


# Closed vocabulary of the check verdict every :class:`RecoveredRange` carries: how far the served
# bytes could be checked. Other packages of this release use the same four strings.
VERDICT_CHECKSUM_VERIFIED = "block checksum verified"  # matched a format checksum/hash
VERDICT_CROSS_CHECK_AGREES = "parity cross-check agrees"  # independent rebuilds agree (RAID6 P == Q)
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
    """A byte range within a :meth:`RAID456Stream.read_partial` request that came back correct but
    required parity reconstruction, either because ``dd_idx`` was missing from ``disk_map``, or
    because a present disk's own read failed and reconstruction was used as a fallback.

    ``offset``/``length`` are absolute stream offsets, same convention as :class:`UnrecoverableRange`.
    A range NOT recorded here (and not in ``.failures``) was a plain direct read off a healthy disk --
    the common "normal" case is deliberately not enumerated, to avoid this list growing as large as
    the read itself for the fully-healthy path.

    ``verdict`` says how far the served bytes could be checked and is never empty: one of
    :data:`VERDICTS` (``"block checksum verified"``, ``"parity cross-check agrees"``,
    ``"unverifiable rebuild"``, ``"unverified copy"``). ``detail`` is the free-text provenance.
    Constructing a range with any other verdict raises ``ValueError``.
    """

    __slots__ = ()

    def __new__(cls, offset: int, length: int, detail: str, verdict: str) -> RecoveredRange:
        if verdict not in VERDICTS:
            raise ValueError(f"RecoveredRange verdict must be one of {sorted(VERDICTS)}, got {verdict!r}")
        return super().__new__(cls, offset, length, detail, verdict)


class PartialRead(NamedTuple):
    """Result of :meth:`RAID456Stream.read_partial`.

    ``data`` is always exactly the requested ``length`` bytes: real, byte-exact content wherever
    recoverable, zero-fill placeholder wherever not. ``failures`` lists every unrecoverable
    sub-range, so a caller can tell which parts of ``data`` are real and which are placeholder.
    ``recovered`` lists every sub-range that required parity reconstruction to come back correct.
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


def _append_coalesced(ranges: list, item: NamedTuple) -> None:
    """Append ``item`` (an :class:`UnrecoverableRange` or :class:`RecoveredRange`) to ``ranges``, extending
    the last entry instead when it ends exactly where ``item`` starts. The first entry's reason/detail is
    kept (the convention of ``RAID456Stream._read_span_partial``), so a sector-by-sector retry does not
    turn one bad run into hundreds of 512-byte entries. Two recovered ranges with different verdicts are
    never merged."""
    if (
        ranges
        and ranges[-1].offset + ranges[-1].length == item.offset
        and type(ranges[-1]) is type(item)
        and getattr(ranges[-1], "verdict", None) == getattr(item, "verdict", None)
    ):
        ranges[-1] = ranges[-1]._replace(length=ranges[-1].length + item.length)
    else:
        ranges.append(item)


def _merge_ranges(ranges: list[UnrecoverableRange]) -> list[UnrecoverableRange]:
    """Coalesce adjacent/overlapping :class:`UnrecoverableRange` entries into maximal runs.

    Reasons of merged neighbours are joined (deduplicated, in first-seen order), so nothing a
    per-stripe entry said is lost. Input need not be sorted.
    """
    out: list[list] = []
    for r in sorted(ranges, key=lambda r: r.offset):
        if out and r.offset <= out[-1][0] + out[-1][1]:
            end = max(out[-1][0] + out[-1][1], r.offset + r.length)
            out[-1][1] = end - out[-1][0]
            if r.reason not in out[-1][2]:
                out[-1][2].append(r.reason)
        else:
            out.append([r.offset, r.length, [r.reason]])
    return [UnrecoverableRange(off, length, "; ".join(reasons)) for off, length, reasons in out]


class RAID0Stream(AlignedStream):
    """Implements a stream on a RAID0 set.

    .. important:: **Degraded (missing-member) construction.**

        RAID0 has no redundancy, so a missing member makes every stripe that lives on it
        unrecoverable -- but it does not make the stripes on the members that ARE present any less
        readable. ``__init__`` used to refuse outright whenever ``disk_map`` was short of
        ``num_disks``; it now constructs a *degraded* stream instead, so that :meth:`read_partial`
        can hand back the present members' stripes and list every missing member's stripe in
        ``.failures``. ``.read()`` keeps its all-or-nothing contract: any byte range touching a
        missing member raises :class:`RAIDError`.

        The degraded path carries one disclosed assumption. The strip-zone layout of a RAID0 set
        depends on every member's size, and a missing member's size is recorded only in that
        member's own superblock (mdadm writes ``sb.size = 0`` for RAID0). The degraded path therefore
        requires every PRESENT member to have the same chunk-rounded size, assumes the missing ones
        match, and builds a single strip zone of ``num_disks`` members. If the present members
        differ in size the zone layout cannot be inferred and construction raises
        :class:`RAIDError` rather than guess. ``degraded_member_size`` records the size assumed.
    """

    def __init__(self, virtual_disk: VirtualDisk):
        self.virtual_disk = virtual_disk
        self.disk_map = dict(sorted(self.virtual_disk.disk_map.items()))
        self.missing: list[int] = sorted(set(range(virtual_disk.num_disks)) - set(self.disk_map))
        self.degraded_member_size: int | None = None

        stripe_size = virtual_disk.stripe_size

        if self.missing:
            if not self.disk_map:
                raise RAIDError(f"No disks present in RAID0 set {virtual_disk.uuid} ({virtual_disk.name})")
            present_sizes = {(dev.size // stripe_size) * stripe_size for _, dev in self.disk_map.values()}
            if len(present_sizes) != 1:
                raise RAIDError(
                    f"RAID0 set {virtual_disk.uuid} ({virtual_disk.name}) is missing disks {self.missing} and its "
                    f"present members differ in size ({sorted(present_sizes)}): the strip-zone layout cannot be "
                    "inferred without the missing members' own sizes"
                )
            member = present_sizes.pop()
            self.degraded_member_size = member
            self.zones = [Zone(member * virtual_disk.num_disks, 0, self.disk_map)]
            super().__init__(self.virtual_disk.size)
            return

        # Determine how many strip zones we need to construct
        # If a RAID0 set consists of devices with different sizes, additional strip zones
        # may exist on the larger devices but not on the smaller ones
        # Reference: create_strip_zones
        rounded_sizes: dict[PhysicalDisk, int] = {}
        num_strip_zones = 0
        for idx1, (_, dev1) in self.disk_map.items():
            rounded_sizes[dev1] = (dev1.size // stripe_size) * stripe_size

            has_same_size = False
            # Check if dev1 is unequal in size to the sizes of any of the previous devices
            # If so, this means an extra strip zone is present
            for idx2, (_, dev2) in self.disk_map.items():
                if idx1 == idx2:
                    break

                if rounded_sizes[dev1] == dev2.size:
                    has_same_size = True
                    break

            if not has_same_size:
                num_strip_zones += 1

        # Determine the smallest device
        smallest = None
        for _, dev in self.disk_map.values():
            if not smallest or rounded_sizes[dev] < rounded_sizes[smallest]:
                smallest = dev

        # Construct the strip zones
        zones = [Zone(rounded_sizes[smallest] * len(self.disk_map), 0, self.disk_map)]

        cur_zone_end = zones[0].zone_end
        for _ in range(1, num_strip_zones):
            zone_devices = {}
            dev_start = rounded_sizes[smallest]
            smallest = None

            # Look for the next smallest device, that is: the smallest device that is larger than the "dev_start" device
            for disk_idx, (data_offset, dev) in self.disk_map.items():
                if rounded_sizes[dev] <= dev_start:
                    continue

                zone_devices[disk_idx] = (data_offset, dev)
                if not smallest or rounded_sizes[dev] < rounded_sizes[smallest]:
                    smallest = dev

            num_dev = len(zone_devices)
            cur_size = (rounded_sizes[smallest] - dev_start) * num_dev

            cur_zone_end += cur_size

            zones.append(Zone(cur_zone_end, dev_start, zone_devices))

        self.zones = zones

        super().__init__(self.virtual_disk.size)

    def _find_zone(self, offset: int) -> tuple[Zone, int] | None:
        """Return the zone and the offset within that zone a given ``offset`` is in."""
        for i, zone in enumerate(self.zones):
            if offset < zone.zone_end:
                if i:
                    offset = offset - self.zones[i - 1].zone_end
                return zone, offset
        return None, None

    def _map(self, offset: int) -> tuple[int, Zone, int, int] | None:
        """Map an array ``offset`` to ``(disk_idx, zone, offset_in_device, stripe_remaining)``.

        The arithmetic is exactly ``_read``'s historical inline arithmetic, factored out so that
        ``_read``, :meth:`read_partial` and :meth:`failure_ranges` cannot drift apart. The member
        entry is ``zone.devices[disk_idx]``; on a degraded stream ``disk_idx`` may name a member
        that is absent (the width of the single strip zone is then ``num_disks``, not the number
        of members present). ``offset_in_device`` is relative to that member's data area. Returns
        ``None`` past the last strip zone.
        """
        stripe_size = self.virtual_disk.stripe_size
        zone, offset_in_zone = self._find_zone(offset)
        if zone is None:
            return None

        read_offset = offset_in_zone
        if len(self.zones) == 1 or len(self.zones[1].devices) == 1:
            read_offset = offset

        width = self.virtual_disk.num_disks if self.missing else len(zone.devices)
        stripe, offset_in_stripe = divmod(read_offset, stripe_size)
        chunk = offset_in_zone // (stripe_size * width)

        offset_in_device = (chunk * stripe_size) + offset_in_stripe
        return stripe % width, zone, offset_in_device, stripe_size - offset_in_stripe

    def _read(self, offset: int, length: int) -> bytes:
        result = []

        while length:
            mapped = self._map(offset)
            if mapped is None:
                break
            disk_idx, zone, offset_in_device, stripe_remaining = mapped
            if self.missing and disk_idx not in zone.devices:
                raise RAIDError(
                    f"RAID0 set {self.virtual_disk.uuid}: offset {offset:#x} lives on missing disk {disk_idx} "
                    "(RAID0 has no redundancy; use read_partial() for a best-effort read)"
                )
            device_start, device = zone.devices[disk_idx]

            read_length = min(length, stripe_remaining)

            offset_on_disk = device.offset + device_start + offset_in_device
            device.fh.seek(offset_on_disk)
            result.append(device.fh.read(read_length))

            length -= read_length
            offset += read_length

        return b"".join(result)

    def read_partial(self, offset: int, length: int) -> PartialRead:
        """Best-effort read of ``[offset, offset + length)``, one stripe at a time.

        Same contract as :meth:`RAID456Stream.read_partial`: ``data`` is always exactly ``length``
        bytes, byte-exact wherever the stripe's member was present and readable and zero-filled
        wherever not, and every zero-filled sub-range is listed in ``.failures`` (absolute stream
        offsets). RAID0 has no redundancy, so ``.recovered`` is always empty: a stripe is either
        read directly or it is a failure. Three failure causes are distinguished in ``reason``:
        the member is absent from ``disk_map``; reading the member raised ``OSError``; the member
        returned a short read. Bytes past the end of the last strip zone are a failure too.

        A present member whose read of the stripe span fails (``OSError`` or a short read) is re-read
        sector by sector (:attr:`SECTOR`, aligned to the member), so only the sectors that do not read
        become failures and every other byte of the span is served (one bad sector used to
        fail its whole chunk span). This also localizes a failure of a stacked member, e.g. a RAID1 leg
        of a nested RAID10 whose ``RAID1NoCopyError`` is an ``OSError``.
        """
        if length <= 0:
            return PartialRead(b"", [], [])

        buf = bytearray(length)
        failures: list[UnrecoverableRange] = []

        pos = offset
        remaining = length
        while remaining:
            buf_offset = pos - offset
            mapped = self._map(pos)
            if mapped is None:
                failures.append(UnrecoverableRange(pos, remaining, "beyond the end of the RAID0 set"))
                break
            disk_idx, zone, offset_in_device, stripe_remaining = mapped
            read_length = min(remaining, stripe_remaining)

            if disk_idx not in zone.devices:
                reason = f"disk {disk_idx} missing from disk_map (RAID0: no redundancy)"
                failures.append(UnrecoverableRange(pos, read_length, reason))
            else:
                device_start, device = zone.devices[disk_idx]
                self._read_member_partial(
                    disk_idx, device, device.offset + device_start + offset_in_device, pos, read_length, buf,
                    buf_offset, failures, split=True,
                )

            remaining -= read_length
            pos += read_length

        return PartialRead(bytes(buf), failures, [])

    #: Granularity of :meth:`read_partial`'s retry of a member read that failed as a whole.
    SECTOR = 512

    def _read_member_partial(
        self,
        disk_idx: int,
        device: PhysicalDisk,
        dev_pos: int,
        pos: int,
        length: int,
        buf: bytearray,
        buf_offset: int,
        failures: list[UnrecoverableRange],
        split: bool,
    ) -> None:
        """Read ``length`` bytes of member ``disk_idx`` at absolute member offset ``dev_pos`` (stream
        offset ``pos``) into ``buf``; on ``OSError`` or a short read, retry per member-aligned sector
        when ``split``, else record the span as failed (coalesced with an adjacent failure)."""
        try:
            device.fh.seek(dev_pos)
            data = device.fh.read(length)
        except OSError as e:
            reason = f"read of disk {disk_idx} failed ({e}) (RAID0: no redundancy)"
        else:
            if len(data) == length:
                buf[buf_offset : buf_offset + length] = data
                return
            reason = f"short read on disk {disk_idx}: wanted {length}, got {len(data)}"
        if split and length > self.SECTOR:
            # sector failures coalesce among themselves only, never into a neighbouring stripe's entry
            local: list[UnrecoverableRange] = []
            done = 0
            while done < length:
                step = min(length - done, self.SECTOR - (dev_pos + done) % self.SECTOR)
                self._read_member_partial(
                    disk_idx, device, dev_pos + done, pos + done, step, buf, buf_offset + done, local, split=False
                )
                done += step
            failures.extend(local)
            return
        if split:  # a whole stripe span (no retry possible): one entry per stripe, as before
            failures.append(UnrecoverableRange(pos, length, reason))
        else:
            _append_coalesced(failures, UnrecoverableRange(pos, length, reason))

    def failure_ranges(self, offset: int = 0, length: int | None = None) -> list[UnrecoverableRange]:
        """Predict, from ``disk_map`` membership ALONE (no member is read), which byte ranges of
        ``[offset, offset + length)`` cannot be served: every stripe on a missing member.

        Returned as maximal merged runs. This is the geometry-only gap list; :meth:`read_partial`'s
        ``.failures`` can only be a superset of it (a present member may still fail to read).
        ``length=None`` means "to the end of the stream".
        """
        if length is None:
            length = self.size - offset
        predicted: list[UnrecoverableRange] = []
        pos = offset
        remaining = length
        while remaining > 0:
            mapped = self._map(pos)
            if mapped is None:
                predicted.append(UnrecoverableRange(pos, remaining, "beyond the end of the RAID0 set"))
                break
            disk_idx, zone, _, stripe_remaining = mapped
            step = min(remaining, stripe_remaining)
            if disk_idx not in zone.devices:
                predicted.append(UnrecoverableRange(pos, step, f"disk {disk_idx} missing from disk_map"))
            pos += step
            remaining -= step
        return _merge_ranges(predicted)


class _XorSourceReadFailed(Exception):
    """Internal signal, never raised past ``_reconstruct_block``: a disk that ``_reconstruct_via_p``
    needed (and that static ``disk_map`` membership said was present) raised ``OSError`` when
    actually read.

    Exists purely to carry ``disk_idx`` (which specific disk failed) back to ``_reconstruct_block``,
    so it can decide whether an alternate RAID6 strategy is still solvable *without* re-deriving
    which disk failed from scratch or re-reading everything speculatively. ``original`` is the real
    ``OSError``, preserved so it can be the one actually surfaced (via ``raise ... from``) if no
    fallback applies.
    """

    def __init__(self, disk_idx: int, original: OSError):
        super().__init__(str(original))
        self.disk_idx = disk_idx
        self.original = original


#: Prefix of the ``UnrecoverableRange.reason`` for a span whose P and Q rebuilds disagree.
PARITY_INCONSISTENT = "parity_inconsistent"


class ParityInconsistentError(RAIDError):
    """RAID6: one data position unreadable, P and Q both readable, and the rebuild from P differs
    from the rebuild from Q. At least one parity (or a data member) is stale or corrupt -- e.g. a
    write hole -- so neither rebuild can be served as good. Raised by
    :meth:`RAID456Stream._reconstruct_checked`; :meth:`RAID456Stream.read_partial` turns it into an
    :class:`UnrecoverableRange` whose reason starts with :data:`PARITY_INCONSISTENT`.
    """


_NO_FALLBACK = object()
"""Sentinel returned by ``RAID456Stream._retry_after_xor_source_failure`` when no alternate RAID6
strategy is solvable -- distinct from ``None``, since a reconstructed block is real ``bytes`` and
could theoretically be empty (``length == 0``), which ``None`` would be ambiguous with."""


class RAID456Stream(AlignedStream):
    """Implements a stream on a RAID5 set.

    .. important:: **Known structural limitation: a "present" disk is trusted completely.**

        A disk is considered "missing" purely based on its absence from ``disk_map`` (see
        ``VirtualDisk.disk_map``). Once a disk *is* present in ``disk_map``, its content is
        trusted unconditionally: RAID4/5/6 have no per-block checksum of their own to validate
        against, so there is no way for this layer (or any layer built only on parity/XOR math)
        to tell "present and correct" apart from "present but silently corrupted".

        Two different failure shapes are possible for a corrupted-but-present disk, and they are
        **not** equally detectable:

        - **Wrong size** (e.g. a disk recovered from an evidence image with some of its front
          sectors missing entirely, so the file itself is now shorter than the array's geometry
          says it should be): this *is* checked for, at construction time (see
          ``_validate_disk_sizes``), and raises :class:`RAIDError` cleanly, mirroring how mdadm's
          own tooling rejects a wrong-sized member outright rather than reading garbage from it.
        - **Wrong content, same size** (e.g. a disk recovered from an evidence image with some of
          its front sectors zeroed/overwritten rather than removed, so the file is still the
          expected length): this is **not** detectable here, and is not fixable without adding a
          per-block checksum this format simply does not have. Depending on where the corruption
          falls, a read against such a disk will silently return wrong bytes -- either directly
          (if the corrupted disk holds the requested data block) or via a wrong XOR reconstruction
          (if the corrupted disk is used as a parity source for a different disk's data). This is
          a structural property of RAID4/5/6's own design, not a bug in this implementation, and
          is intentionally left as-is rather than "fixed" -- see ``tests/raid/test_stream.py`` for
          a test that documents (rather than chases) this behavior.

    .. important:: **Construction never gates on how many disks are missing -- only reads do, and
        the two read paths disagree on purpose.**

        ``__init__`` used to hard-refuse to construct at all once more than ``max_degraded`` disks
        were absent from ``disk_map`` (mirroring mdadm's own refusal to assemble such an array).
        That check is gone: this class now constructs unconditionally, for any ``disk_map``, no
        matter how many disks it's missing -- exactly like the sibling ``ChunkStream``
        (dissect.btrfs) and ``RaidzStream`` (dissect.zfs) readers, which never gate at construction
        time either. The two *read* paths still disagree deliberately about what to do with a
        beyond-tolerance ``disk_map``, and that split is intentional, not an oversight:

        - :meth:`read_partial` is a best-effort reader: it services whatever a caller's specific
          byte range actually needs, stripe by stripe, and only the individual stripes that
          genuinely fall past reconstruction tolerance come back as an :class:`UnrecoverableRange`
          (via ``_reconstruct_block`` raising :class:`RAIDError`/``OSError``, caught at its own
          per-stripe ``try``). A read spanning mixed in-tolerance and beyond-tolerance regions gets
          the in-tolerance bytes back regardless.
        - ``.read()``/``._read()`` keeps its existing all-or-nothing contract: any stripe
          ``_reconstruct_block`` can't solve still raises :class:`RAIDError` straight out of
          ``.read()``, discarding the whole call's bytes -- this is unchanged, and deliberately so.
          A caller using the plain ``.read()`` API is asking for "fully trustworthy or nothing"; it
          would be wrong to silently start handing back zero-filled placeholder bytes under an API
          that has always promised real content or an exception. Only :meth:`read_partial` -- whose
          whole contract is "tell me exactly which parts you can't get" -- is meant to service the
          past-tolerance degraded case.

        In short: constructing a stream is no longer a proxy for "this array is readable at all";
        only actually reading from it (via either path) answers that question, and the two paths
        answer it under different contracts.
    """

    def __init__(self, virtual_disk: VirtualDisk):
        self.virtual_disk = virtual_disk
        self.level = self.virtual_disk.level
        self.algorithm = self.virtual_disk.layout
        self.max_degraded = 2 if self.level == 6 else 1

        self.disk_map = self.virtual_disk.disk_map

        self._validate_disk_sizes()

        super().__init__(self.virtual_disk.size, self.virtual_disk.stripe_size)

    @staticmethod
    def _try_get_length(dev: PhysicalDisk) -> int | None:
        """Best-effort length of `dev`'s underlying file-like object, or ``None`` if it can't be determined.

        Not every file-like object supports seeking to determine its length; callers should skip
        the cross-check for those rather than fail spuriously.
        """
        try:
            current_pos = dev.fh.tell()
            length = dev.fh.seek(0, 2)
            dev.fh.seek(current_pos)
        except (OSError, ValueError):
            return None
        return length

    def _validate_disk_sizes(self) -> None:
        """Refuse a set whose present disks differ in size when one of them is too short for the array.

        Catches the "disk recovered from an evidence image with its front truncated" case cleanly
        and early (at construction time, before any read is attempted). Every member of a RAID4/5/6
        set holds the same number of stripe rows, so each present disk must provide
        ``rows * stripe_size`` bytes from its start in the array. Two checks:

        - **Claimed size**: the present disks claim different sizes (``dev.size``) and at least one
          of them claims less than its start plus those rows.
        - **Actual length**: the disks' underlying file-like objects differ in length and at least
          one of them does not reach ``dev.offset`` plus that end. A disk recovered from an evidence
          image with some of its front sectors missing still claims its original geometry, but its
          file is now physically too short.

        Disks of different sizes, or images of different lengths, are fine as long as each one covers
        what the array needs: members of different sizes are normal (md and DDF use the smallest
        member), and images often carry trailing space. File-like objects whose length cannot be
        determined are not checked. A set whose disks all have the same size is never refused here;
        reads past their end are reported as unavailable instead.

        This is deliberately *not* a content check: a same-size disk with corrupted-but-present
        content is not detectable here (see the class docstring).

        Raises:
            RAIDError: If the disks' claimed sizes, or their underlying file-like objects' actual
                lengths, differ and one of them is too short for this array.
        """
        stripe_size = self.virtual_disk.stripe_size
        data_disks = self.virtual_disk.num_disks - self.max_degraded
        if not stripe_size or data_disks <= 0:
            return
        rows = -(-self.virtual_disk.size // (data_disks * stripe_size))
        needed = rows * stripe_size

        sizes = {idx: dev.size for idx, (_, dev) in self.disk_map.items()}
        if len(set(sizes.values())) > 1 and any(
            dev.size < start + needed for start, dev in self.disk_map.values()
        ):
            raise RAIDError(
                f"Disks in RAID{self.level} set {self.virtual_disk.uuid} ({self.virtual_disk.name}) have "
                f"inconsistent claimed sizes: {sizes}. This usually means one of the disk images is "
                "truncated or otherwise the wrong size for this array (e.g. a front-truncated evidence image)."
            )

        actual_lengths = {}
        too_short = False
        for idx, (start, dev) in self.disk_map.items():
            actual_length = self._try_get_length(dev)
            if actual_length is not None:
                actual_lengths[idx] = actual_length
                too_short = too_short or actual_length < dev.offset + start + needed

        if len(set(actual_lengths.values())) > 1 and too_short:
            raise RAIDError(
                f"Disks in RAID{self.level} set {self.virtual_disk.uuid} ({self.virtual_disk.name}) have "
                f"inconsistent underlying file lengths: {actual_lengths}. This usually means one of the "
                "disk images is truncated (e.g. a front-truncated evidence image)."
            )

    def _get_stripe_read_info(self, offset: int) -> tuple[int, int, int, int, int | None]:
        """Calculate the stripe, offset in the stripe, data disk, parity disk and "Q" parity disk for a given sector."""
        # Reference: raid5_compute_sector
        stripe_size = self.virtual_disk.stripe_size
        raid_disks = self.virtual_disk.num_disks
        data_disks = raid_disks - self.max_degraded

        stripe_number, offset_in_stripe = divmod(offset, stripe_size)
        stripe, dd_idx = divmod(stripe_number, data_disks)

        pd_idx = None
        qd_idx = None
        ddf_layout = False

        if self.level == 4:
            pd_idx = data_disks

        elif self.level == 5:
            if self.algorithm == Layout.LEFT_ASYMMETRIC:
                pd_idx = data_disks - (stripe % raid_disks)
                if dd_idx >= pd_idx:
                    dd_idx += 1

            elif self.algorithm == Layout.RIGHT_ASYMMETRIC:
                pd_idx = stripe % raid_disks
                if dd_idx >= pd_idx:
                    dd_idx += 1

            elif self.algorithm == Layout.LEFT_SYMMETRIC:
                pd_idx = data_disks - (stripe % raid_disks)
                dd_idx = (pd_idx + 1 + dd_idx) % raid_disks

            elif self.algorithm == Layout.RIGHT_SYMMETRIC:
                pd_idx = stripe % raid_disks
                dd_idx = (pd_idx + 1 + dd_idx) % raid_disks

            elif self.algorithm == Layout.PARITY_0:
                pd_idx = 0
                dd_idx += 1

            elif self.algorithm == Layout.PARITY_N:
                pd_idx = data_disks

            else:
                raise RAIDError(f"Invalid RAID algorithm: {self.algorithm}")

        elif self.level == 6:
            if self.algorithm == Layout.LEFT_ASYMMETRIC:
                pd_idx = raid_disks - 1 - (stripe % raid_disks)
                qd_idx = pd_idx + 1
                if pd_idx == raid_disks - 1:
                    # Q D D D P
                    dd_idx += 1
                    qd_idx = 0
                elif dd_idx >= pd_idx:
                    # D D P Q D
                    dd_idx += 2

            elif self.algorithm == Layout.RIGHT_ASYMMETRIC:
                pd_idx = stripe % raid_disks
                qd_idx = pd_idx + 1
                if pd_idx == raid_disks - 1:
                    # Q D D D P
                    dd_idx += 1
                    qd_idx = 0
                elif dd_idx >= pd_idx:
                    # D D P Q D
                    dd_idx += 2

            elif self.algorithm == Layout.LEFT_SYMMETRIC:
                pd_idx = raid_disks - 1 - (stripe % raid_disks)
                qd_idx = (pd_idx + 1) % raid_disks
                dd_idx = (pd_idx + 2 + dd_idx) % raid_disks

            elif self.algorithm == Layout.RIGHT_SYMMETRIC:
                pd_idx = stripe % raid_disks
                qd_idx = (pd_idx + 1) % raid_disks
                dd_idx = (pd_idx + 2 + dd_idx) % raid_disks

            elif self.algorithm == Layout.PARITY_0:
                pd_idx = 0
                qd_idx = 1
                dd_idx += 2

            elif self.algorithm == Layout.PARITY_N:
                pd_idx = data_disks
                qd_idx = data_disks + 1

            elif self.algorithm == Layout.ROTATING_ZERO_RESTART:
                # Exactly the same as RIGHT_ASYMMETRIC, but or of blocks for computing Q is different
                pd_idx = stripe % raid_disks
                qd_idx = pd_idx + 1
                if pd_idx == raid_disks - 1:
                    dd_idx += 1
                    qd_idx = 0
                elif dd_idx >= pd_idx:
                    # D D P Q D
                    dd_idx += 2
                ddf_layout = True

            elif self.algorithm == Layout.ROTATING_N_RESTART:
                # Same as left_asymmetric, but first stripe is
                # D D D P Q  rather than
                # Q D D D P
                pd_idx = raid_disks - 1 - ((stripe + 1) % raid_disks)
                qd_idx = pd_idx + 1
                if pd_idx == raid_disks - 1:
                    # Q D D D P
                    dd_idx += 1
                    qd_idx = 0
                elif dd_idx >= pd_idx:
                    # D D P Q D
                    dd_idx += 2
                ddf_layout = True

            elif self.algorithm == Layout.ROTATING_N_CONTINUE:
                # Same as left_symmetric but Q is before P
                pd_idx = raid_disks - 1 - (stripe % raid_disks)
                qd_idx = (pd_idx + raid_disks - 1) % raid_disks
                dd_idx = (pd_idx + 1 + dd_idx) % raid_disks
                ddf_layout = True

            elif self.algorithm == Layout.LEFT_ASYMMETRIC_6:
                # RAID5 left_asymmetric, with Q on last device
                pd_idx = data_disks - (stripe % (raid_disks - 1))
                if dd_idx >= pd_idx:
                    dd_idx += 1
                qd_idx = raid_disks - 1

            elif self.algorithm == Layout.RIGHT_ASYMMETRIC_6:
                pd_idx = stripe % (raid_disks - 1)
                if dd_idx >= pd_idx:
                    dd_idx += 1
                    qd_idx = raid_disks - 1

            elif self.algorithm == Layout.LEFT_SYMMETRIC_6:
                pd_idx = data_disks - (stripe % (raid_disks - 1))
                dd_idx = (pd_idx + 1 + dd_idx) % (raid_disks - 1)
                qd_idx = raid_disks - 1

            elif self.algorithm == Layout.RIGHT_SYMMETRIC_6:
                pd_idx = stripe % (raid_disks - 1)
                dd_idx = (pd_idx + 1 + dd_idx) % (raid_disks - 1)
                qd_idx = raid_disks - 1

            elif self.algorithm == Layout.PARITY_0_6:
                pd_idx = 0
                dd_idx += 1
                qd_idx = raid_disks - 1
            else:
                raise RAIDError(f"Invalid RAID algorithm: {self.algorithm}")
        else:
            raise RAIDError(f"Invalid RAID level: {self.level}")

        return stripe, offset_in_stripe, dd_idx, pd_idx, qd_idx, ddf_layout

    def _get_row_layout(self, stripe: int) -> tuple[dict[int, int], int | None, int | None]:
        """For a given physical stripe row, return ``({data_slot: physical_disk_idx, ...}, pd_idx, qd_idx)``.

        The "data slot" is a data disk's 0-based ordinal position within this row (0..data_disks-1),
        i.e. the ``i`` used in the Reed-Solomon Q syndrome definition
        ``Q = g**0*D_0 + g**1*D_1 + ... + g**(data_disks-1)*D_(data_disks-1)`` (Anvin, equation 2).
        This is *not* generally the same as the physical disk index: which physical disk holds
        data slot ``i`` depends on the array's layout/algorithm and rotates per stripe row, exactly
        like ``pd_idx``/``qd_idx`` do.

        Reuses ``_get_stripe_read_info`` (one call per data slot, all landing on this same row) so
        every RAID4/5/6 layout variant it already implements gets this mapping for free, rather
        than re-deriving (and risking getting subtly wrong) the disk-index rotation per layout.

        DDF layouts (``ROTATING_*``) number the Q coefficients differently: the syndrome runs over
        all physical disks in order, with the P and Q positions counted as zero blocks, so a data
        disk's coefficient is its physical disk index (Linux md, ``raid6_idx_to_slot`` with
        ``ddf_layout``). For those layouts the returned "slot" is therefore the physical disk index.
        """
        stripe_size = self.virtual_disk.stripe_size
        data_disks = self.virtual_disk.num_disks - self.max_degraded

        slot_to_disk = {}
        pd_idx = qd_idx = None
        for slot in range(data_disks):
            offset = (stripe * data_disks + slot) * stripe_size
            _, _, disk_idx, pd_idx, qd_idx, ddf_layout = self._get_stripe_read_info(offset)
            slot_to_disk[disk_idx if ddf_layout else slot] = disk_idx

        return slot_to_disk, pd_idx, qd_idx

    def _reconstruct_block(
        self,
        dd_idx: int,
        pd_idx: int | None,
        qd_idx: int | None,
        offset_in_device: int,
        length: int,
    ) -> bytes:
        """Reconstruct the block for a missing data disk (``dd_idx``), dispatching to the right strategy.

        Handles every combination of up to ``max_degraded`` missing disks that still leaves this
        data disk recoverable:

        - **RAID4/5, or RAID6 with "P" surviving** (regardless of whether "Q" is also missing --
          it's simply not needed): reconstructed via plain XOR parity against "P" and the
          remaining data disks (see ``_reconstruct_via_p``). This is the original, pre-RAID6-dual-
          loss reconstruction path.
        - **RAID6, single data disk + "P" both missing, "Q" surviving**: reconstructed via
          Reed-Solomon math on "Q" alone (see ``_reconstruct_via_q``).
        - **RAID6, two data disks missing, "P" and "Q" both surviving**: reconstructed via
          Reed-Solomon math on "P" and "Q" together (see ``_reconstruct_dual_data``).
        - **RAID6, "P" and "Q" both missing, all data disks present**: needs no reconstruction at
          all -- ``_read`` never calls this method in that case, since ``dd_idx`` is present.

        .. important:: Every disk read here (whether a data disk or a parity disk) is assumed to hold correct
            content. There is no per-block checksum to verify this against, so a disk that is *present* in
            ``disk_map`` but silently corrupted (as opposed to absent) will produce a silently wrong
            reconstruction with no error raised. See the class docstring for details; this is a structural
            limitation of RAID4/5/6, not something this method can detect or fix.

        .. important:: **Dispatch is chosen from static ``disk_map`` membership, but retried against a
            real read-time failure of the chosen strategy's own inputs.** Which of the three strategies
            above gets picked is decided purely from ``disk_map`` membership (a disk is either formally
            "present" or not) -- but a formally-present disk can still fail to actually read (e.g. one
            real bad sector on an otherwise-intact disk). When that happens to a disk the chosen
            "XOR-via-P" strategy needed, this method retries once, in place, via whichever alternate
            RAID6 strategy is still solvable given that specific disk is now known-bad too (mirroring
            the same P-missing-so-use-Q / two-data-disks-missing-so-use-P-and-Q logic below, just keyed
            off a read failure instead of ``disk_map`` absence) -- see ``_XorSourceReadFailed``. This is
            a single, narrowly-scoped retry, not a general search: if the alternate strategy's own reads
            *also* fail, that failure propagates normally (surfacing as an :class:`UnrecoverableRange`
            from :meth:`read_partial`, same as any other unrecoverable stripe), rather than cascading
            through further alternates.

        Raises:
            RAIDError: If the disks needed for any of the above strategies are also missing (e.g.
                two data disks missing plus "P" or "Q" also missing -- more loss than
                ``max_degraded`` allows, which should already be rejected in ``__init__``).
            OSError: If "XOR-via-P" is chosen but one of its inputs fails to read, and no alternate
                RAID6 strategy is solvable given that additional failure (RAID4/5 never has an
                alternate to retry via, since there is no "Q").
        """
        num_disks = self.virtual_disk.num_disks
        required_for_xor = [idx for idx in range(num_disks) if idx not in (dd_idx, qd_idx)]
        xor_missing = [idx for idx in required_for_xor if idx not in self.disk_map]

        if not xor_missing:
            # dd_idx is the only disk missing from what plain XOR-via-P needs (P itself, and every
            # other data disk); this covers RAID4/5 always, and RAID6 whenever P survives.
            try:
                return self._reconstruct_via_p(dd_idx, pd_idx, qd_idx, offset_in_device, length)
            except _XorSourceReadFailed as e:
                fallback = self._retry_after_xor_source_failure(
                    dd_idx, pd_idx, qd_idx, e.disk_idx, offset_in_device, length
                )
                if fallback is _NO_FALLBACK:
                    raise e.original from e
                return fallback

        if len(xor_missing) > 1:
            raise RAIDError(
                f"Unable to reconstruct disk {dd_idx} of RAID{self.level} set "
                f"{self.virtual_disk.uuid} ({self.virtual_disk.name}): "
                f"disk(s) {xor_missing} required for XOR reconstruction are also missing"
            )

        other_missing_idx = xor_missing[0]

        if other_missing_idx == pd_idx:
            # Single data disk (dd_idx) + P missing; Q must survive (only max_degraded=2 total
            # missing is possible, and both of those are already accounted for).
            if qd_idx is None or qd_idx not in self.disk_map:
                raise RAIDError(
                    f"Unable to reconstruct disk {dd_idx} of RAID{self.level} set "
                    f"{self.virtual_disk.uuid} ({self.virtual_disk.name}): P is missing and Q is not "
                    "available either"
                )
            return self._reconstruct_via_q(dd_idx, pd_idx, qd_idx, offset_in_device, length)

        # Two data disks (dd_idx and other_missing_idx) missing; P and Q must both survive.
        if pd_idx not in self.disk_map or qd_idx is None or qd_idx not in self.disk_map:
            raise RAIDError(
                f"Unable to reconstruct disk {dd_idx} of RAID{self.level} set "
                f"{self.virtual_disk.uuid} ({self.virtual_disk.name}): data disk {other_missing_idx} is "
                "also missing, and P and/or Q are not both available to reconstruct via Reed-Solomon"
            )
        return self._reconstruct_dual_data(dd_idx, other_missing_idx, pd_idx, qd_idx, offset_in_device, length)

    def _retry_after_xor_source_failure(
        self,
        dd_idx: int,
        pd_idx: int | None,
        qd_idx: int | None,
        failed_idx: int,
        offset_in_device: int,
        length: int,
    ) -> bytes | object:
        """Attempt one alternate RAID6 strategy after ``_reconstruct_via_p`` picked "XOR-via-P" (from
        static ``disk_map`` membership) but then failed reading ``failed_idx`` at read time.

        Treats ``failed_idx`` exactly like a disk that was *structurally* missing from ``disk_map``
        all along -- i.e. re-runs the same P-missing-so-use-Q / two-data-disks-missing-so-use-P-and-Q
        decision ``_reconstruct_block`` already makes for the static case, just keyed off this
        read-time failure instead. Only defined for RAID6 (RAID4/5 has no "Q" to fall back to at all).

        Returns:
            The reconstructed block, or the ``_NO_FALLBACK`` sentinel if no alternate strategy is
            solvable (RAID4/5, ``failed_idx`` also being ``qd_idx``, or the surviving parity
            disk(s) this alternate needs aren't themselves present in ``disk_map``). Deliberately
            does NOT itself retry reading whatever this alternate strategy needs -- if that read
            *also* raises, it propagates as a plain, unhandled exception, exactly like any other
            unrecoverable stripe (see the "narrowly-scoped retry" note on ``_reconstruct_block``).
        """
        if self.level != 6 or qd_idx is None or qd_idx not in self.disk_map or qd_idx == failed_idx:
            return _NO_FALLBACK

        if failed_idx == pd_idx:
            # P itself is the one that just failed to read; Q survives -- same as the static
            # "P missing" branch above, just discovered at read time instead of via disk_map.
            return self._reconstruct_via_q(dd_idx, pd_idx, qd_idx, offset_in_device, length)

        # `failed_idx` is some other data disk (not P, not Q) -- effectively a second missing data
        # disk alongside `dd_idx`, same as the static "two data disks missing" branch above. Only
        # solvable if P is itself present in disk_map (its own read is retried fresh here; if P
        # was actually the earlier failure, that's the branch just above, not this one).
        if pd_idx is not None and pd_idx in self.disk_map:
            return self._reconstruct_dual_data(dd_idx, failed_idx, pd_idx, qd_idx, offset_in_device, length)

        return _NO_FALLBACK

    def _read_disk_block(self, disk_idx: int, offset_in_device: int, length: int) -> bytes:
        """Read a raw block directly from a present disk in ``disk_map`` (no reconstruction).

        A short read (a truncated member image) raises ``OSError`` like an unreadable sector, so
        the partial-read and reconstruction paths treat the missing tail as unavailable instead of
        splicing fewer bytes than asked into their buffers (which shrank the ``read_partial``
        result and made ``_xor_bytes`` raise an uncaught ``ValueError``)."""
        dev_start, dev = self.disk_map[disk_idx]
        dev.fh.seek(dev.offset + dev_start + offset_in_device)
        data = dev.fh.read(length)
        if len(data) != length:
            raise OSError(f"short read on disk {disk_idx}: wanted {length} bytes at {offset_in_device}, got {len(data)}")
        return data

    def _reconstruct_via_p(
        self,
        dd_idx: int,
        pd_idx: int | None,
        qd_idx: int | None,
        offset_in_device: int,
        length: int,
    ) -> bytes:
        """Reconstruct a single missing data disk by XOR-ing "P" parity and the remaining data disks.

        This is the original (pre-dual-loss) reconstruction path: RAID4/5 always, and RAID6 as long
        as "P" survives (whether or not "Q" also survives -- it's excluded from this calculation
        either way, since plain XOR parity doesn't need it).

        Raises:
            _XorSourceReadFailed: If one of ``required_idx`` is formally present in ``disk_map``
                (that's why this strategy was picked at all) but its read raises ``OSError``
                anyway -- e.g. a real disk with a localized bad sector rather than a disk that's
                formally absent. Wrapped (rather than left as a bare ``OSError``) so the caller
                (``_reconstruct_block``) knows *which* disk failed, to decide whether an alternate
                RAID6 strategy can still route around it.
        """
        num_disks = self.virtual_disk.num_disks
        required_idx = [idx for idx in range(num_disks) if idx not in (dd_idx, qd_idx)]

        block = None
        for idx in required_idx:
            try:
                data = self._read_disk_block(idx, offset_in_device, length)
            except OSError as e:
                raise _XorSourceReadFailed(idx, e) from e
            block = data if block is None else _xor_bytes(block, data)

        return block

    def _reconstruct_via_q(
        self,
        dd_idx: int,
        pd_idx: int,
        qd_idx: int,
        offset_in_device: int,
        length: int,
    ) -> bytes:
        """Reconstruct a single missing data disk from "Q" alone (used when "P" is also missing).

        Reference: Anvin, "The mathematics of RAID-6", section 2, equations 3-5:
        recompute ``Qx`` (the Q syndrome as if the missing disk ``Dx`` were all-zero) from the
        surviving data disks, then ``Dx = (Q + Qx) * g**(-x)``, where ``x`` is ``dd_idx``'s
        data-slot index (see ``_get_row_layout``) and ``+`` is XOR.
        """
        stripe = offset_in_device // self.virtual_disk.stripe_size
        slot_to_disk, _, _ = self._get_row_layout(stripe)
        disk_to_slot = {disk: slot for slot, disk in slot_to_disk.items()}
        x = disk_to_slot[dd_idx]

        q_x = bytes(length)
        for slot, disk_idx in slot_to_disk.items():
            if disk_idx == dd_idx:
                continue  # this is the missing disk; treat it as {00}, i.e. it contributes nothing
            data = self._read_disk_block(disk_idx, offset_in_device, length)
            q_x = _xor_bytes(q_x, _gf_mul_bytes(_gf_pow_g(slot), data))

        q = self._read_disk_block(qd_idx, offset_in_device, length)
        q_plus_q_x = _xor_bytes(q, q_x)

        return _gf_mul_bytes(_gf_pow_g(-x), q_plus_q_x)

    def _reconstruct_dual_data(
        self,
        dd_idx: int,
        other_missing_idx: int,
        pd_idx: int,
        qd_idx: int,
        offset_in_device: int,
        length: int,
    ) -> bytes:
        """Reconstruct one of two simultaneously missing data disks, given "P" and "Q" both survive.

        Reference: Anvin, "The mathematics of RAID-6", section 2, equations 6-20. Using the paper's
        notation with ``x`` = ``dd_idx``'s data slot (the one being solved for here) and ``y`` =
        ``other_missing_idx``'s data slot:

        - ``Pxy``/``Qxy``: P/Q recomputed from the surviving data disks only (i.e. as if both
          missing disks were all-zero).
        - ``A = g**(y-x) / (g**(y-x) + {01})``, ``B = g**(-x) / (g**(y-x) + {01})`` (equations 17-18).
        - ``Dx = A * (P + Pxy) + B * (Q + Qxy)`` (equation 19).

        This is symmetric in ``x``/``y`` (solving for whichever of the two missing disks is being
        requested this call, using the other one's slot as "y"), so the same code handles both
        halves of a two-data-disk loss -- each is reconstructed independently by whichever ``_read``
        call actually asks for it.
        """
        stripe = offset_in_device // self.virtual_disk.stripe_size
        slot_to_disk, _, _ = self._get_row_layout(stripe)
        disk_to_slot = {disk: slot for slot, disk in slot_to_disk.items()}
        x = disk_to_slot[dd_idx]
        y = disk_to_slot[other_missing_idx]

        p_xy = bytes(length)
        q_xy = bytes(length)
        for slot, disk_idx in slot_to_disk.items():
            if disk_idx in (dd_idx, other_missing_idx):
                continue  # both missing disks are treated as {00}
            data = self._read_disk_block(disk_idx, offset_in_device, length)
            p_xy = _xor_bytes(p_xy, data)
            q_xy = _xor_bytes(q_xy, _gf_mul_bytes(_gf_pow_g(slot), data))

        p = self._read_disk_block(pd_idx, offset_in_device, length)
        q = self._read_disk_block(qd_idx, offset_in_device, length)
        p_plus_pxy = _xor_bytes(p, p_xy)
        q_plus_qxy = _xor_bytes(q, q_xy)

        g_y_minus_x = _gf_pow_g(y - x)
        denom = g_y_minus_x ^ 1  # g**(y-x) + {01}, and "+" is XOR in GF(2^8)
        inv_denom = _gf_inv(denom)
        a = _gf_mul(g_y_minus_x, inv_denom)
        b = _gf_mul(_gf_pow_g(-x), inv_denom)

        term_p = _gf_mul_bytes(a, p_plus_pxy)
        term_q = _gf_mul_bytes(b, q_plus_qxy)
        return _xor_bytes(term_p, term_q)

    def _read(self, offset: int, length: int) -> bytes:
        result = []

        stripe_size = self.virtual_disk.stripe_size
        while length:
            stripe, offset_in_stripe, dd_idx, pd_idx, qd_idx, _ = self._get_stripe_read_info(offset)
            offset_in_device = stripe * stripe_size + offset_in_stripe

            stripe_remaining = stripe_size - offset_in_stripe
            read_length = min(length, stripe_remaining)

            if dd_idx not in self.disk_map:
                result.append(self._reconstruct_block(dd_idx, pd_idx, qd_idx, offset_in_device, read_length))
            else:
                dd_start, dd_dev = self.disk_map[dd_idx]

                offset_on_disk = dd_dev.offset + dd_start + offset_in_device
                dd_dev.fh.seek(offset_on_disk)
                result.append(dd_dev.fh.read(read_length))

            length -= read_length
            offset += read_length

        return b"".join(result)

    def read_partial(self, offset: int, length: int) -> PartialRead:
        """Best-effort read of ``[offset, offset + length)``, tolerating per-stripe reconstruction failures.

        Closes two related gaps that ``.read()`` (via ``_read`` above) has:

        1. **All-or-nothing failure.** ``_read`` calls ``_reconstruct_block`` once per stripe inside a
           single loop and lets any :class:`RAIDError` propagate straight out of it. Because the loop's
           accumulated ``result`` list is a local variable only ever joined and returned *after* the loop
           finishes, an exception on, say, the *last* stripe of a large multi-stripe read discards every
           byte already decoded for every *earlier* stripe of that same call. There is no way to ask for
           "give me what you can recover, and tell me precisely which parts you can't" -- only
           all-or-nothing. (This is often exactly what's wanted -- a caller that can't tell "fully
           trustworthy" from "partly missing" should probably fail loudly -- so this is a deliberately
           *new*, separate method rather than a change to ``.read()``'s existing all-or-nothing contract.)
        2. **No fallback for a present-but-unreadable disk.** ``_read`` only ever calls
           ``_reconstruct_block`` for ``dd_idx`` when ``dd_idx`` is formally *absent* from ``disk_map`` --
           a disk that *is* in ``disk_map`` (e.g. a real disk with a localized bad sector, still present
           and otherwise healthy) but whose read raises ``OSError`` for one specific block is never retried
           via parity, even though the data is just as reconstructable as if it were formally missing.
           This method retries via ``_reconstruct_block`` in that case too, rather than only when
           ``disk_map`` itself says the disk is gone.

        This method always returns exactly ``length`` bytes: real, byte-exact reconstructed content
        wherever a stripe was recoverable (directly, or via either fallback above), and zero-fill
        placeholder wherever it was not -- with every unrecoverable sub-range separately and precisely
        localized in ``.failures`` (as absolute offsets into the *stream*, i.e. directly comparable to
        ``offset``), so a caller can tell exactly which bytes of the result are real and which are
        placeholder, instead of only ever getting a single pass/fail verdict for the entire range.

        **Heterogeneous bad sectors on several members.** A stripe unit that fails as a whole is
        re-read in sub-blocks (:attr:`partial_subblock_sizes`), and every sub-block is solved from
        what is readable at THAT position (see :meth:`_reconstruct_probed`). So bad sectors on more
        members than the level tolerates are recovered as long as no single position is unreadable
        on more than ``max_degraded`` members, and ``.failures`` then lists exactly the positions
        that are, at the finest sub-block size.

        **Stale parity (write hole).** Only the sub-blocks that do not read are rebuilt; every byte
        readable on its own member is returned as read (see :meth:`_read_span_partial`). On RAID6,
        a rebuild of one unreadable data position with P and Q both readable is made from P and
        from Q independently; if they disagree, the span is not served: it is zero-filled and
        listed in ``.failures`` with a reason starting ``parity_inconsistent``. Every
        :class:`RecoveredRange` detail ends with how far its rebuild was checked ("P and Q rebuilds
        agree", or "unverified: ..."). RAID4/5 has one parity and cannot detect a stale one.
        """
        stripe_size = self.virtual_disk.stripe_size
        buf = bytearray(length)
        failures: list[UnrecoverableRange] = []
        recovered: list[RecoveredRange] = []

        # Past the limit by disk_map membership alone, a stripe unit whose own member is absent cannot
        # be solved at ANY position (see failure_ranges), so its sub-block retry is pure cost.
        n_missing = sum(1 for i in range(self.virtual_disk.num_disks) if i not in self.disk_map)
        skip_split = self.partial_skip_unsolvable_split and n_missing > self.max_degraded

        pos = offset
        remaining = length
        while remaining:
            _, offset_in_stripe, dd_idx, _, _, _ = self._get_stripe_read_info(pos)
            read_length = min(remaining, stripe_size - offset_in_stripe)
            if not (
                skip_split
                and dd_idx not in self.disk_map
                and self._fail_unsolvable_span(pos, read_length, failures)
            ):
                self._read_span_partial(pos, read_length, offset, buf, failures, recovered, 0)
            remaining -= read_length
            pos += read_length

        return PartialRead(bytes(buf), failures, recovered)

    def failure_ranges(self, offset: int = 0, length: int | None = None) -> list[UnrecoverableRange]:
        """Predict, from ``disk_map`` membership ALONE (no member is read), which byte ranges of
        ``[offset, offset + length)`` cannot be served by :meth:`read_partial`.

        Every RAID4/5/6 row spans all ``num_disks`` members, so a data block is unrecoverable
        exactly when its own member ``dd_idx`` is absent AND more members are absent in total than
        ``max_degraded`` (1 for RAID4/5, 2 for RAID6). Returned as maximal merged runs; this is the
        geometry-only gap list, of which ``read_partial``'s ``.failures`` can only be a superset (a
        present member may still fail to read). ``length=None`` means "to the end of the stream".
        """
        if length is None:
            length = self.size - offset
        n_missing = sum(1 for i in range(self.virtual_disk.num_disks) if i not in self.disk_map)
        stripe_size = self.virtual_disk.stripe_size
        predicted: list[UnrecoverableRange] = []
        pos = offset
        remaining = length
        while remaining > 0:
            _stripe, offset_in_stripe, dd_idx, _pd, _qd, _ = self._get_stripe_read_info(pos)
            step = min(remaining, stripe_size - offset_in_stripe)
            if dd_idx not in self.disk_map and n_missing > self.max_degraded:
                predicted.append(
                    UnrecoverableRange(
                        pos, step, f"disk {dd_idx} missing and {n_missing} > max_degraded={self.max_degraded} missing"
                    )
                )
            pos += step
            remaining -= step
        return _merge_ranges(predicted)

    #: Sub-block sizes (bytes) a failed stripe unit is re-read at, coarsest first. A stripe unit
    #: (one chunk-column of one row, clipped to the request) is the natural dispatch unit, but it is
    #: far coarser than the unit a disk actually fails in: a bad sector on member A at one end of a
    #: 512 KiB chunk and another on member B at the other end make the WHOLE unit "2 missing" for
    #: RAID5 at chunk granularity, although no single byte position is missing on more than one
    #: member and every byte is recoverable. Parity is computed position-wise, so re-reading the
    #: failed unit in sub-blocks and solving each one from what is readable at THAT position
    #: recovers everything that is recoverable, down to the finest size here. Only a unit that has
    #: already failed as a whole is ever split, so the healthy path costs nothing extra.
    partial_subblock_sizes: tuple[int, ...] = (4096, 512)

    #: Fast path for :meth:`read_partial` past the limit. When more members are absent from
    #: ``disk_map`` than ``max_degraded`` and a stripe unit's own member is one of them, no position
    #: of that unit can be solved (``failure_ranges`` predicts exactly these units), so the unit is
    #: recorded as failed without the sub-block retry. The result is identical to the retry's: the
    #: same zero-fill bytes, the same failure range and the same reason text (that of the first
    #: finest sub-block, which is still solved once to obtain it). Every other unit, including one
    #: whose member is present but fails to read, still takes the whole-unit read and, on failure,
    #: the sub-block retry. Set to ``False`` to force the retry everywhere (tests compare the two).
    partial_skip_unsolvable_split: bool = True

    def _fail_unsolvable_span(self, pos: int, length: int, failures: list[UnrecoverableRange]) -> bool:
        """Record ``[pos, pos + length)`` (ONE stripe unit whose member is absent, past the limit) as
        failed exactly as :meth:`_read_span_partial` would after splitting it down to the finest
        sub-block size, but without the split.

        The split fails every sub-block and coalesces them into one range that carries the reason of
        the first finest sub-block (or extends an adjacent preceding failure, whose reason is kept).
        That first sub-block is found with the same granule rule and solved once via
        :meth:`_read_unit` to obtain its exact error text. Returns ``False`` (nothing recorded) if it
        unexpectedly succeeds, so the caller falls back to the general path.
        """
        if failures and failures[-1].offset + failures[-1].length == pos:
            prev = failures[-1]
            failures[-1] = UnrecoverableRange(prev.offset, prev.length + length, prev.reason)
            return True
        end = pos + length
        sizes = self.partial_subblock_sizes
        level = 0
        while level < len(sizes) and end - pos > sizes[level]:
            end = min(end, (pos // sizes[level] + 1) * sizes[level])
            level += 1
        try:
            self._read_unit(pos, end - pos)
        except (RAIDError, OSError) as e:
            failures.append(UnrecoverableRange(pos, length, str(e)))
            return True
        return False

    def _read_span_partial(
        self,
        pos: int,
        length: int,
        base: int,
        buf: bytearray,
        failures: list[UnrecoverableRange],
        recovered: list[RecoveredRange],
        level: int,
    ) -> None:
        """Serve ``[pos, pos + length)`` (within ONE stripe unit) into ``buf``, splitting on failure.

        **Directly readable bytes are never replaced by rebuilt ones.** A span whose data member is
        present is read directly first. If that read fails, the span is re-read in sub-blocks
        (:attr:`partial_subblock_sizes`) BEFORE any parity is used, so every sub-block that reads
        is served as read from its own member, and only the sub-blocks that do not read are
        rebuilt, at the finest sub-block size. (Rebuilding the whole unit around one bad sector
        costs nothing while parity is right, but with stale parity -- a write hole -- it replaces
        readable, correct bytes by wrong ones: measured in write_hole.csv, 512 KiB served wrong per
        16 KiB bad window.) A span whose data member is absent from ``disk_map`` has no directly
        readable bytes; it is rebuilt as a whole and split only if that fails.

        Records one :class:`UnrecoverableRange` per maximal run of sub-blocks that no strategy
        could solve (or whose RAID6 P and Q rebuilds disagree) at the finest sub-block size,
        coalesced with an adjacent preceding failure of the same kind.
        """
        sizes = self.partial_subblock_sizes
        can_split = level < len(sizes) and length > sizes[level]

        stripe_size = self.virtual_disk.stripe_size
        stripe, offset_in_stripe, dd_idx, pd_idx, qd_idx, _ = self._get_stripe_read_info(pos)
        offset_in_device = stripe * stripe_size + offset_in_stripe

        if dd_idx in self.disk_map:
            try:
                block = self._read_disk_block(dd_idx, offset_in_device, length)
            except OSError as ose:
                if can_split:
                    self._split_span(pos, length, base, buf, failures, recovered, level)
                    return
                detail = f"read of disk {dd_idx} failed ({ose}), reconstructed"
            else:
                buf[pos - base : pos - base + length] = block
                return
        else:
            detail = f"disk {dd_idx} missing from disk_map"

        try:
            block, check, verdict = self._reconstruct_checked(dd_idx, pd_idx, qd_idx, offset_in_device, length)
        except (RAIDError, OSError) as e:
            if can_split:
                self._split_span(pos, length, base, buf, failures, recovered, level)
                return
            self._add_failure(failures, pos, length, e)
            return

        buf[pos - base : pos - base + length] = block
        recovered.append(RecoveredRange(pos, length, f"{detail}; {check}", verdict))

    def _split_span(
        self,
        pos: int,
        length: int,
        base: int,
        buf: bytearray,
        failures: list[UnrecoverableRange],
        recovered: list[RecoveredRange],
        level: int,
    ) -> None:
        granule = self.partial_subblock_sizes[level]
        p = pos
        end = pos + length
        while p < end:
            nxt = min(end, (p // granule + 1) * granule)
            self._read_span_partial(p, nxt - p, base, buf, failures, recovered, level + 1)
            p = nxt

    @staticmethod
    def _add_failure(failures: list[UnrecoverableRange], pos: int, length: int, exc: Exception) -> None:
        reason = str(exc)
        if failures and failures[-1].offset + failures[-1].length == pos:
            prev = failures[-1]
            if prev.reason.startswith(PARITY_INCONSISTENT) == reason.startswith(PARITY_INCONSISTENT):
                failures[-1] = UnrecoverableRange(prev.offset, prev.length + length, prev.reason)
                return
        failures.append(UnrecoverableRange(pos, length, reason))

    def _read_unit(self, pos: int, length: int) -> tuple[bytes, str | None]:
        """Read ``[pos, pos + length)`` of one stripe unit: directly, or via parity reconstruction.

        Returns ``(bytes, detail)`` where ``detail`` is ``None`` for a plain direct read and a
        provenance string when parity reconstruction was needed. Raises ``RAIDError``/``OSError``
        when no strategy solves this span, and :class:`ParityInconsistentError` when a RAID6 span's
        P and Q rebuilds disagree.

        This is the whole-span primitive (no sub-block splitting): if the direct read of a present
        member fails, the WHOLE span is rebuilt. :meth:`read_partial` does not use it for that
        reason (see :meth:`_read_span_partial`).
        """
        stripe_size = self.virtual_disk.stripe_size
        stripe, offset_in_stripe, dd_idx, pd_idx, qd_idx, _ = self._get_stripe_read_info(pos)
        offset_in_device = stripe * stripe_size + offset_in_stripe

        if dd_idx not in self.disk_map:
            block, check, _ = self._reconstruct_checked(dd_idx, pd_idx, qd_idx, offset_in_device, length)
            return block, f"disk {dd_idx} missing from disk_map; {check}"

        try:
            return self._read_disk_block(dd_idx, offset_in_device, length), None
        except OSError as ose:
            block, check, _ = self._reconstruct_checked(dd_idx, pd_idx, qd_idx, offset_in_device, length)
            return block, f"read of disk {dd_idx} failed ({ose}), reconstructed; {check}"

    def _reconstruct_checked(
        self,
        dd_idx: int,
        pd_idx: int | None,
        qd_idx: int | None,
        offset_in_device: int,
        length: int,
    ) -> tuple[bytes, str, str]:
        """Rebuild ``dd_idx`` at this span and say how far the rebuild could be checked.

        Returns ``(bytes, check, verdict)``: ``check`` is the free-text note appended to the range's
        detail, ``verdict`` the matching member of :data:`VERDICTS`.

        RAID6 with every other member readable here (so P and Q are both available for ONE unknown):
        the span is rebuilt from P and, independently, from Q. Equal -> served, check "P and Q
        rebuilds agree". Different -> :class:`ParityInconsistentError`; nothing is served, because
        without a checksum there is no way to tell which parity (if either) is current.

        Otherwise (RAID4/5, or RAID6 with a second member unavailable here, so the one remaining
        route is consumed by the rebuild itself): the existing strategies, and the check string
        says the rebuild is unverified. On RAID4/5 a stale P is therefore served silently, exactly
        as native md does -- the level carries no redundancy to detect it.
        """
        if self.level == 6 and pd_idx is not None and qd_idx is not None:
            pq = self._pq_rebuilds(dd_idx, pd_idx, qd_idx, offset_in_device, length)
            if pq is not None:
                via_p, via_q = pq
                if via_p != via_q:
                    n_diff = sum(1 for a, b in zip(via_p, via_q) if a != b)
                    raise ParityInconsistentError(
                        f"{PARITY_INCONSISTENT}: P and Q rebuilds disagree (disk {dd_idx}, device offset "
                        f"{offset_in_device} +{length}: {n_diff} of {length} bytes differ)"
                    )
                return via_p, "P and Q rebuilds agree", VERDICT_CROSS_CHECK_AGREES

        try:
            block = self._reconstruct_block(dd_idx, pd_idx, qd_idx, offset_in_device, length)
        except (RAIDError, OSError):
            block = self._reconstruct_probed(dd_idx, pd_idx, qd_idx, offset_in_device, length)
        if self.level == 6:
            return (
                block,
                "unverified: a second member is unavailable here, no independent parity to cross-check",
                VERDICT_UNVERIFIABLE_REBUILD,
            )
        return block, "unverified: single parity, a stale P cannot be detected", VERDICT_UNVERIFIABLE_REBUILD

    def _pq_rebuilds(
        self, dd_idx: int, pd_idx: int, qd_idx: int, offset_in_device: int, length: int
    ) -> tuple[bytes, bytes] | None:
        """``(rebuild via P, rebuild via Q)`` of ``dd_idx``, or ``None`` if any other member (data, P
        or Q) is absent, fails or short-reads at this span (then no independent cross-check exists)."""
        stripe = offset_in_device // self.virtual_disk.stripe_size
        slot_to_disk, _, _ = self._get_row_layout(stripe)
        blocks: dict[int, bytes] = {}
        for idx in [*slot_to_disk.values(), pd_idx, qd_idx]:
            if idx == dd_idx:
                continue
            if idx not in self.disk_map:
                return None
            try:
                data = self._read_disk_block(idx, offset_in_device, length)
            except OSError:
                return None
            if len(data) != length:
                return None
            blocks[idx] = data

        via_p = blocks[pd_idx]
        q_x = bytes(length)
        x = None
        for slot, disk in slot_to_disk.items():
            if disk == dd_idx:
                x = slot
                continue
            via_p = _xor_bytes(via_p, blocks[disk])
            q_x = _xor_bytes(q_x, _gf_mul_bytes(_gf_pow_g(slot), blocks[disk]))
        via_q = _gf_mul_bytes(_gf_pow_g(-x), _xor_bytes(blocks[qd_idx], q_x))
        return via_p, via_q

    def _reconstruct_probed(
        self,
        dd_idx: int,
        pd_idx: int | None,
        qd_idx: int | None,
        offset_in_device: int,
        length: int,
    ) -> bytes:
        """Reconstruct ``dd_idx`` at this span from whatever every other member actually returns.

        Unlike ``_reconstruct_block`` (strategy chosen from ``disk_map`` membership, one retry), this
        reads every other member once, treats a member as unavailable if it is absent from
        ``disk_map``, raises ``OSError`` or returns a short read, and then solves with whichever of
        XOR-via-P, Q-only or dual-data (P+Q) the observed unavailable set permits. ``dd_idx`` itself
        is always unavailable here (that is why it is being reconstructed).

        Raises:
            RAIDError: If more members are unavailable at this span than the level tolerates, or no
                strategy applies.
        """
        num_disks = self.virtual_disk.num_disks
        blocks: dict[int, bytes] = {}
        unavailable = {dd_idx}
        for idx in range(num_disks):
            if idx == dd_idx:
                continue
            if idx not in self.disk_map:
                unavailable.add(idx)
                continue
            try:
                data = self._read_disk_block(idx, offset_in_device, length)
            except OSError:
                unavailable.add(idx)
                continue
            if len(data) != length:
                unavailable.add(idx)
                continue
            blocks[idx] = data

        if len(unavailable) > self.max_degraded:
            raise RAIDError(
                f"Unable to reconstruct disk {dd_idx} of RAID{self.level} set {self.virtual_disk.uuid} "
                f"({self.virtual_disk.name}) at device offset {offset_in_device} (+{length}): "
                f"{len(unavailable)} members unavailable at this position ({sorted(unavailable)}), "
                f"tolerance is {self.max_degraded}"
            )

        data_disks = [idx for idx in range(num_disks) if idx not in (pd_idx, qd_idx)]
        if pd_idx is not None and pd_idx not in unavailable and all(
            idx in blocks for idx in data_disks if idx != dd_idx
        ):
            acc = blocks[pd_idx]
            for idx in data_disks:
                if idx != dd_idx:
                    acc = _xor_bytes(acc, blocks[idx])
            return acc

        if self.level == 6 and qd_idx is not None and qd_idx in blocks:
            stripe = offset_in_device // self.virtual_disk.stripe_size
            slot_to_disk, _, _ = self._get_row_layout(stripe)
            disk_to_slot = {disk: slot for slot, disk in slot_to_disk.items()}
            missing_data = [disk for disk in slot_to_disk.values() if disk in unavailable]
            x = disk_to_slot[dd_idx]

            if missing_data == [dd_idx]:
                # P unavailable, Q available: Dx = (Q + Qx) * g**(-x)
                q_x = bytes(length)
                for slot, disk in slot_to_disk.items():
                    if disk != dd_idx:
                        q_x = _xor_bytes(q_x, _gf_mul_bytes(_gf_pow_g(slot), blocks[disk]))
                return _gf_mul_bytes(_gf_pow_g(-x), _xor_bytes(blocks[qd_idx], q_x))

            if len(missing_data) == 2 and pd_idx in blocks:
                other = missing_data[0] if missing_data[1] == dd_idx else missing_data[1]
                y = disk_to_slot[other]
                p_xy = bytes(length)
                q_xy = bytes(length)
                for slot, disk in slot_to_disk.items():
                    if disk in (dd_idx, other):
                        continue
                    p_xy = _xor_bytes(p_xy, blocks[disk])
                    q_xy = _xor_bytes(q_xy, _gf_mul_bytes(_gf_pow_g(slot), blocks[disk]))
                g_y_minus_x = _gf_pow_g(y - x)
                inv_denom = _gf_inv(g_y_minus_x ^ 1)
                a = _gf_mul(g_y_minus_x, inv_denom)
                b = _gf_mul(_gf_pow_g(-x), inv_denom)
                return _xor_bytes(
                    _gf_mul_bytes(a, _xor_bytes(blocks[pd_idx], p_xy)),
                    _gf_mul_bytes(b, _xor_bytes(blocks[qd_idx], q_xy)),
                )

        raise RAIDError(
            f"Unable to reconstruct disk {dd_idx} of RAID{self.level} set {self.virtual_disk.uuid} "
            f"({self.virtual_disk.name}) at device offset {offset_in_device} (+{length}): no strategy "
            f"solves unavailable members {sorted(unavailable)} (P={pd_idx}, Q={qd_idx})"
        )


class RAID1NoCopyError(RAIDError, OSError):
    """No copy of a RAID1 range could be read. Also an ``OSError``, so a stream stacked on a RAID1
    leg (e.g. md RAID0 over md RAID1, whose ``read_partial`` treats a member's ``OSError`` as a
    failed range) keeps listing it as a failure instead of propagating it."""


class RAID1Stream(AlignedStream):
    """Implements a stream on a RAID1 (mirror) set: every member role holds a full copy of the volume.

    Exposes the same gap-list contract as the other levels (:meth:`read_partial`,
    :meth:`failure_ranges`): any present copy serves a byte; a byte is a failure only when no copy
    can serve it (no member present, or every present copy's read failing on it). Copies are tried
    in role order; role ``0`` is the primary copy, and a range served by any other role is reported
    as a :class:`RecoveredRange` (mirror-copy service), exactly as :class:`RAID10Stream` reports a
    non-primary near-copy replica.

    ``disk_map`` entries are ``(device_start, PhysicalDisk)``; a role's copy of volume byte ``x``
    lives at ``device.offset + device_start + x`` (the same convention :class:`RAID10Stream` uses).
    """

    UNIT = 64 * 1024  # read_partial granularity; a unit no single copy can serve is retried per sector
    SECTOR = 512

    def __init__(self, virtual_disk: VirtualDisk):
        self.virtual_disk = virtual_disk
        self.raid_disks = virtual_disk.num_disks
        self.disk_map = virtual_disk.disk_map
        self.roles = sorted(self.disk_map)
        super().__init__(virtual_disk.size, self.SECTOR)

    def _read_copy(self, role: int, pos: int, length: int) -> bytes:
        device_start, device = self.disk_map[role]
        device.fh.seek(device.offset + device_start + pos)
        data = device.fh.read(length)
        if len(data) != length:
            raise OSError(f"short read on role {role}: wanted {length}, got {len(data)}")
        return data

    def _read_any_copy(self, pos: int, length: int) -> tuple[bytes, int]:
        """Return ``(data, role)`` from the first role (in role order) whose read of the whole range succeeds."""
        errors = []
        for role in self.roles:
            try:
                return self._read_copy(role, pos, length), role
            except OSError as e:
                errors.append(f"role {role}: {e}")
        missing = sorted(set(range(self.raid_disks)) - set(self.disk_map))
        if missing:
            errors.append(f"roles {missing} missing")
        raise RAIDError(f"No surviving copy for range {pos:#x}+{length:#x}: " + "; ".join(errors))

    def _read(self, offset: int, length: int) -> bytes:
        length = max(0, min(length, self.size - offset))
        try:
            # fast path: one copy serves the whole range (no per-unit copying)
            return self._read_any_copy(offset, length)[0]
        except RAIDError:
            pass
        result = []
        pos, end = offset, offset + length
        while pos < end:
            step = min(end - pos, self.UNIT - pos % self.UNIT)
            try:
                data, _ = self._read_any_copy(pos, step)
            except RAIDError:
                # every copy failed somewhere in this unit: assemble it sector by sector, raising only
                # if some sector has no readable copy at all
                try:
                    data = b"".join(
                        self._read_any_copy(p, min(self.SECTOR, pos + step - p))[0]
                        for p in range(pos, pos + step, self.SECTOR)
                    )
                except RAIDError as e:
                    raise RAID1NoCopyError(str(e)) from e
            result.append(data)
            pos += step
        return b"".join(result)

    def read_partial(self, offset: int, length: int) -> PartialRead:
        """Best-effort read of ``[offset, offset + length)``: see the class docstring for the contract.

        ``data`` is always exactly ``length`` bytes (zero-fill wherever ``failures`` says so).
        """
        if length <= 0:
            return PartialRead(b"", [], [])

        primary = 0
        if offset + length <= self.size and primary in self.disk_map:
            # fast path: the primary copy serves the whole range
            try:
                return PartialRead(self._read_copy(primary, offset, length), [], [])
            except OSError:
                pass

        buf = bytearray(length)
        failures: list[UnrecoverableRange] = []
        recovered: list[RecoveredRange] = []

        def _serve(pos: int, step: int) -> bool:
            try:
                data, role = self._read_any_copy(pos, step)
            except RAIDError as e:
                if step <= self.SECTOR:
                    failures.append(UnrecoverableRange(pos, step, str(e)))
                return False
            buf[pos - offset : pos - offset + step] = data
            if role != primary:
                recovered.append(
                    RecoveredRange(
                        pos,
                        step,
                        f"primary role {primary} unavailable/unreadable, used mirror copy on role {role}",
                        VERDICT_UNVERIFIED_COPY,
                    )
                )
            return True

        pos, end = offset, offset + length
        if end > self.size:
            failures.append(UnrecoverableRange(max(self.size, offset), end - max(self.size, offset), "beyond volume end"))
            end = max(offset, self.size)
        while pos < end:
            step = min(end - pos, self.UNIT - pos % self.UNIT)
            if not _serve(pos, step) and step > self.SECTOR:
                for p in range(pos, pos + step, self.SECTOR):
                    _serve(p, min(self.SECTOR, pos + step - p))
            pos += step

        return PartialRead(bytes(buf), _merge_ranges(failures), recovered)

    def failure_ranges(self, offset: int = 0, length: int | None = None) -> list[UnrecoverableRange]:
        """Predict, from ``disk_map`` membership ALONE (no member is read), which byte ranges of
        ``[offset, offset + length)`` cannot be served by :meth:`read_partial`: all of it when no
        role is present, none of it otherwise (``read_partial``'s ``.failures`` can only be a
        superset: a present copy may still fail to read). ``length=None`` means "to the end".
        """
        if length is None:
            length = self.size - offset
        if length <= 0 or self.disk_map:
            return []
        return [UnrecoverableRange(offset, length, f"no copy present (roles {list(range(self.raid_disks))} missing)")]


class RAID10Stream(AlignedStream):
    """Implements a stream on a RAID10 set."""

    def __init__(self, virtual_disk: VirtualDisk):
        self.virtual_disk = virtual_disk
        self.raid_disks = self.virtual_disk.num_disks
        self.disk_map = virtual_disk.disk_map

        # Reference: setup_geo
        layout = virtual_disk.layout
        self.near_copies = layout & 0xFF
        self.far_copies = (layout >> 8) & 0xFF
        self.far_offset = layout & (1 << 16)

        use_far_sets = layout >> 17
        if use_far_sets == 0:
            # Original layout
            self.far_set_size = self.raid_disks
        elif use_far_sets == 1:
            # "Improved" but bugged layout
            self.far_set_size = self.raid_disks // self.far_copies
        elif use_far_sets == 2:
            # "Improved" and fixed layout
            self.far_set_size = self.far_copies * self.near_copies
        else:
            raise ValueError("Invalid RAID10 layout: {layout:#x}")

        self.last_far_set_start = ((self.raid_disks / self.far_set_size) - 1) * self.far_set_size
        self.last_far_set_size = self.far_set_size + (self.raid_disks % self.far_set_size)

        super().__init__(self.virtual_disk.size, self.virtual_disk.stripe_size)

    def _read(self, offset: int, length: int) -> bytes:
        result = []

        stripe_size = self.virtual_disk.stripe_size
        while length:
            # Reference: __raid10_find_phys
            stripe_number, offset_in_stripe = divmod(offset, stripe_size)
            stripe, dev = divmod(stripe_number * self.near_copies, self.raid_disks)

            if self.far_offset:
                stripe *= self.far_copies

            read_length = min(length, stripe_size - offset_in_stripe)
            offset_on_disk_stripe = (stripe * stripe_size) + offset_in_stripe

            try:
                data, _ = self._read_stripe_copy(dev, offset_on_disk_stripe, read_length)
            except RAIDError:
                # no single replica reads the whole span: assemble it sector by sector, raising only
                # if some sector has no readable replica at all
                data = b"".join(
                    self._read_stripe_copy(dev, offset_on_disk_stripe + p, step)[0]
                    for p, step in self._sectors(offset_on_disk_stripe, read_length)
                )
            result.append(data)

            length -= read_length
            offset += read_length

        return b"".join(result)

    def _read_stripe_copy(self, dev: int, offset_on_disk_stripe: int, read_length: int) -> tuple[bytes, int]:
        """Read one stripe's worth of bytes, trying every near-copy mirror replica of ``dev`` in
        turn, returning the data plus which device index actually served it (equal to ``dev``
        itself when the primary replica was used and no fallback was needed -- used by
        :meth:`read_partial` to distinguish a plain read from a mirror-fallback one).

        Scoped to near-copies-only layouts (``far_copies == 1``): for a given data block, every
        near-copy replica devices at ``(dev + k) % raid_disks`` for ``k`` in ``range(near_copies)``
        live at the exact same on-device stripe offset -- confirmed directly against
        ``c1_mdadm_raid10_native``'s real near-layout n2 geometry (4 disks, near_copies=2). For
        far/offset layouts, replica devices are not simply this rotation (see the far-copy
        stride-stepping in the kernel's own ``__raid10_find_phys``); faithfully reimplementing that
        is out of scope here, so far-layout arrays get no fallback at all (matching today's
        existing behavior for that case) rather than risk a confidently-wrong replica selection.
        """
        candidates = range(self.near_copies) if self.far_copies == 1 else (0,)
        last_error: Exception | None = None
        for k in candidates:
            candidate_dev = (dev + k) % self.raid_disks if self.far_copies == 1 else dev
            if candidate_dev not in self.disk_map:
                last_error = KeyError(candidate_dev)
                continue
            device_start, device = self.disk_map[candidate_dev]
            offset_on_disk = device.offset + device_start + offset_on_disk_stripe
            try:
                device.fh.seek(offset_on_disk)
                data = device.fh.read(read_length)
            except OSError as e:
                last_error = e
                continue
            if len(data) != read_length:
                last_error = OSError(f"short read on device {candidate_dev}: wanted {read_length}, got {len(data)}")
                continue
            return data, candidate_dev

        raise RAIDError(f"No surviving copy for stripe (primary device {dev}): {last_error}")

    def read_partial(self, offset: int, length: int) -> PartialRead:
        """Best-effort read of ``[offset, offset + length)``, tolerating per-stripe missing/failed
        mirror copies.

        Mirrors ``RAID456Stream.read_partial`` (same bug class, same sibling-package pattern):
        ``_read`` above lets any exception (no surviving mirror copy) propagate straight out,
        discarding every byte already decoded for earlier, good stripes in the same call. This
        method walks one stripe at a time via the same :meth:`_read_stripe_copy` fallback ``_read``
        itself now uses, recording a :class:`RecoveredRange` whenever a non-primary mirror replica
        had to be used, and an :class:`UnrecoverableRange` only when every replica for that stripe
        is gone or unreadable.

        Reuses ``PartialRead``/``UnrecoverableRange``/``RecoveredRange`` directly rather than
        defining local equivalents -- they're already module-level in this same file.

        Same near-copies-only scope as :meth:`_read_stripe_copy`: far/offset layouts get no
        fallback (see that method's docstring), so a missing/unreadable primary replica there is
        unconditionally recorded as an :class:`UnrecoverableRange`, never a :class:`RecoveredRange`.

        A stripe span that no single replica can serve whole (each replica fails somewhere in it) is
        re-read sector by sector (:attr:`SECTOR`), each sector from any replica that reads it, so only
        the sectors no replica can serve become failures (bad sectors on both copies of a
        near-copy pair, at different places, used to fail the whole chunk span).
        """
        if length <= 0:
            return PartialRead(b"", [], [])

        stripe_size = self.virtual_disk.stripe_size
        buf = bytearray(length)
        failures: list[UnrecoverableRange] = []
        recovered: list[RecoveredRange] = []

        pos = offset
        remaining = length
        while remaining:
            stripe_number, offset_in_stripe = divmod(pos, stripe_size)
            stripe, dev = divmod(stripe_number * self.near_copies, self.raid_disks)
            if self.far_offset:
                stripe *= self.far_copies

            read_length = min(remaining, stripe_size - offset_in_stripe)
            offset_on_disk_stripe = (stripe * stripe_size) + offset_in_stripe
            buf_offset = pos - offset

            try:
                data, used_dev = self._read_stripe_copy(dev, offset_on_disk_stripe, read_length)
            except RAIDError as e:
                if read_length <= self.SECTOR:
                    failures.append(UnrecoverableRange(pos, read_length, str(e)))
                else:
                    # sector results coalesce among themselves only, never into a neighbouring stripe's entry
                    sfail: list[UnrecoverableRange] = []
                    srec: list[RecoveredRange] = []
                    for p, step in self._sectors(offset_on_disk_stripe, read_length):
                        try:
                            sdata, sdev = self._read_stripe_copy(dev, offset_on_disk_stripe + p, step)
                        except RAIDError as se:
                            _append_coalesced(sfail, UnrecoverableRange(pos + p, step, str(se)))
                            continue
                        buf[buf_offset + p : buf_offset + p + step] = sdata
                        if sdev != dev:
                            _append_coalesced(
                                srec,
                                RecoveredRange(
                                    pos + p,
                                    step,
                                    f"primary device {dev} unavailable/unreadable, used mirror copy on device {sdev}",
                                    VERDICT_UNVERIFIED_COPY,
                                ),
                            )
                    failures.extend(sfail)
                    recovered.extend(srec)
            else:
                buf[buf_offset : buf_offset + read_length] = data
                if used_dev != dev:
                    recovered.append(
                        RecoveredRange(
                            pos,
                            read_length,
                            f"primary device {dev} unavailable/unreadable, used mirror copy on device {used_dev}",
                            VERDICT_UNVERIFIED_COPY,
                        )
                    )

            remaining -= read_length
            pos += read_length

        return PartialRead(bytes(buf), failures, recovered)

    #: Granularity of the retry of a stripe span no single replica could serve whole.
    SECTOR = 512

    def _sectors(self, offset_on_disk_stripe: int, length: int):
        """``(relative offset, length)`` steps over ``length`` bytes at ``offset_on_disk_stripe``,
        split at member sector boundaries."""
        done = 0
        while done < length:
            step = min(length - done, self.SECTOR - (offset_on_disk_stripe + done) % self.SECTOR)
            yield done, step
            done += step

    def failure_ranges(self, offset: int = 0, length: int | None = None) -> list[UnrecoverableRange]:
        """Predict, from ``disk_map`` membership ALONE (no member is read), which byte ranges of
        ``[offset, offset + length)`` cannot be served by :meth:`read_partial`: every stripe none of
        whose replica devices (the same candidate set :meth:`_read_stripe_copy` tries -- all
        ``near_copies`` rotations for near-only layouts, the primary alone for far/offset layouts)
        is present in ``disk_map``.

        Returned as maximal merged runs; ``read_partial``'s ``.failures`` can only be a superset
        (a present replica may still fail to read). ``length=None`` means "to the end of the stream".
        """
        if length is None:
            length = self.size - offset
        stripe_size = self.virtual_disk.stripe_size
        predicted: list[UnrecoverableRange] = []
        pos = offset
        remaining = length
        while remaining > 0:
            stripe_number, offset_in_stripe = divmod(pos, stripe_size)
            _stripe, dev = divmod(stripe_number * self.near_copies, self.raid_disks)
            step = min(remaining, stripe_size - offset_in_stripe)
            if self.far_copies == 1:
                candidates = [(dev + k) % self.raid_disks for k in range(self.near_copies)]
            else:
                candidates = [dev]
            if not any(c in self.disk_map for c in candidates):
                predicted.append(UnrecoverableRange(pos, step, f"no replica present (devices {candidates})"))
            pos += step
            remaining -= step
        return _merge_ranges(predicted)
