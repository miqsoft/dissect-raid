"""dRAID (declustered parity) geometry: the permutation map, and column-to-child placement.

WHY THIS IS A SEPARATE MODULE FROM ``raidz``. A dRAID vdev looks like a RAID-Z vdev in the label
-- same ``nparity``, same children list -- and the resemblance is misleading in the one place it
matters. RAID-Z rows are as wide as each block's own ``psize`` demands and columns rotate by the
plain rule ``devidx = (f + c) % dcols``; ``dissect.zfs.raidz.compute_row_map`` implements exactly
that and it is **not applicable** to dRAID. dRAID rows are FIXED width (``ndata + nparity``), and
which child a column lands on comes from a *base permutation table* with the group's reserved
distributed-spare slots skipped. Applying RAID-Z's rotation to a dRAID vdev produces plausible
offsets that address the wrong disks.

WHERE THE PERMUTATION TABLE COMES FROM, AND WHY IT IS NOT A TRANSCRIPTION. The table is not stored
on the media. The vdev label carries ``draid_ndata``, ``draid_nspares`` and ``draid_ngroups`` and
nothing about placement, so a reader has to reconstruct the table -- and a table pasted in from
somebody's reading of the source would be an assertion nothing could falsify. It is not pasted in.
OpenZFS's ``draid_maps[]`` stores, per child count, a 64-bit **seed** and a 64-bit **fletcher-4
checksum**; ``vdev_draid_generate_perms()`` derives the permutations from the seed with a
Fisher-Yates shuffle and then *verifies its own output* against that checksum before using it. So
this module generates the table the same way and inherits the same self-check:

    1. ``draid_rand`` is xoroshiro128++, and the exact operation sequence below was read out of the
       installed ``libzpool``'s own disassembly of ``vdev_draid_rand`` rather than from source
       prose. 20,000 consecutive calls agree with the C function on the return value *and* on both
       state words (see ``tests/test_draid.py``).
    2. ``generate_perms`` reproduces ``vdev_draid_generate_perms``' output byte for byte.
    3. ``verify_perms`` re-runs OpenZFS's own two checks: every row must be a permutation of
       ``0..children-1``, and the fletcher-4 ``zc_word[0]`` over the flattened table must equal the
       checksum ``draid_maps[]`` records. That constant is the one thing here taken from upstream
       source text, and it is the thing being checked *against* -- a mis-derived table cannot pass
       it.

Only the seeds and checksums for the child counts this package has verified are carried, in
``DRAID_MAPS``. An unlisted child count raises rather than guesses: dRAID supports 2..255 children
and the wrong seed silently yields a wrong table, which is the failure mode this module exists to
avoid.

WHAT IS NOT HERE. Nothing about *reconstruction*. ``draid1`` means ``nparity == 1``, so recovering
a missing column is the same XOR ``dissect.zfs.raidz`` already does; no new Reed-Solomon arithmetic
is introduced. Rebuild-into-spare (a resilvered pool moves columns onto the distributed spare) is
also out of scope: this module describes where a *healthy* dRAID vdev puts its columns.
"""

from __future__ import annotations

import struct
from dataclasses import dataclass

from dissect.zfs.exceptions import RAIDZError

#: ``VDEV_DRAID_SEED`` from ``include/sys/vdev_draid.h``. Mixed with each map's own ``dm_seed`` to
#: form the two-word xoroshiro128++ state.
VDEV_DRAID_SEED = 0xD7A1D5EED

#: ``VDEV_DRAID_ROWHEIGHT`` = ``1 << SPA_MAXBLOCKSHIFT`` = 16 MiB. The amount of data written to
#: each disk of each group within one permutation -- NOT a stripe unit, and not ashift-derived.
VDEV_DRAID_ROWHEIGHT = 1 << 24

#: ``draid_maps[]`` entries: children -> (nperms, dm_seed, dm_checksum), from OpenZFS
#: ``module/zfs/vdev_draid.c``. The checksum is what makes the seed safe to carry: a wrong seed, or
#: a wrong shuffle, fails ``verify_perms`` instead of returning a plausible table.
DRAID_MAPS: dict[int, tuple[int, int, int]] = {
    5: (256, 0xF46733B7F4D47DFD, 0x00000002A1648D74),
    # children=6: read out of the installed OpenZFS 2.2.2 libzpool (Ubuntu libzpool5linux
    # 2.2.2-0ubuntu9.5, /usr/lib/x86_64-linux-gnu/libzpool.so.5.0.0, sha256 f28baf46...ba28), where
    # draid_maps[] (module/zfs/vdev_draid.c) is a .rodata array of 40-byte draid_map_t
    # {dm_children, dm_nperms, dm_seed, dm_checksum, dm_perms=NULL}; its children=5 entry there is
    # byte-identical to the one above, and the children=6 entry follows it at file offset 0x3302e0.
    # Checked, not trusted: generate_perms() verifies the table against dm_checksum, and
    # c5_zfs_draid3 (draid3:2d:6c:1s) reassembles bigfile.bin byte-exactly from its members.
    6: (256, 0x88C3C62D8585B362, 0x00000003D3B0C2C4),
}

_MASK64 = (1 << 64) - 1


def _rotl(x: int, k: int) -> int:
    return ((x << k) | (x >> (64 - k))) & _MASK64


def draid_rand(state: list[int]) -> int:
    """``vdev_draid_rand()`` -- xoroshiro128++ over a two-word state, mutated in place.

    The operation sequence is the installed ``libzpool``'s, read from its disassembly:
    ``rotl(s0, 49)`` is the ``ror $0xf`` there, and the return is ``rotl(s0 + s1, 17) + s0``.
    """
    s0, s1 = state
    result = (_rotl((s0 + s1) & _MASK64, 17) + s0) & _MASK64
    s1 ^= s0
    state[0] = _rotl(s0, 49) ^ s1 ^ ((s1 << 21) & _MASK64)
    state[1] = _rotl(s1, 28)
    return result


def fletcher4_word0(data: bytes) -> int:
    """``fletcher_4_native_varsize()``'s ``zc_word[0]``: the first accumulator over 32-bit words.

    Only word 0 is needed, because that is the single word ``verify_perms()`` compares against
    ``dm_checksum``. Native byte order, and the input length must be a multiple of 4 -- which a
    ``children * nperms`` byte table is whenever ``children * nperms`` is, and both are here.
    """
    if len(data) % 4:
        raise RAIDZError(f"fletcher-4 input must be a multiple of 4 bytes, got {len(data)}")
    a = 0
    for (word,) in struct.iter_unpack("<I", data):
        a = (a + word) & _MASK64
    return a


def verify_perms(perms: list[list[int]], children: int, checksum: int | None) -> None:
    """OpenZFS's own two checks on a generated table, in the same order it applies them.

    Raises rather than returning a verdict: a table that fails either check cannot be used to
    address anything, and returning False would invite a caller to carry on with it.
    """
    for i, row in enumerate(perms):
        if sorted(row) != list(range(children)):
            raise RAIDZError(
                f"dRAID permutation row {i} is not a permutation of 0..{children - 1}: {row}"
            )
    if checksum:
        flat = bytes(v for row in perms for v in row)
        got = fletcher4_word0(flat)
        if got != checksum:
            raise RAIDZError(
                f"dRAID permutation table failed its own fletcher-4 check: got "
                f"0x{got:016x}, draid_maps[] records 0x{checksum:016x}. The table is wrong, and "
                f"any placement derived from it would address the wrong disks."
            )


def generate_perms(children: int, nperms: int, dm_seed: int,
                   checksum: int | None = None) -> list[list[int]]:
    """``vdev_draid_generate_perms()``: ``nperms`` rows of a Fisher-Yates shuffle.

    Each row starts from the PREVIOUS row rather than from the identity -- that detail is what
    makes the table's rows correlated, and getting it wrong yields a table whose rows are all
    valid permutations but whose checksum does not match.
    """
    state = [VDEV_DRAID_SEED, dm_seed]
    previous = list(range(children))
    perms = []
    for _ in range(nperms):
        current = list(previous)
        for j in range(children - 1, 0, -1):
            k = draid_rand(state) % (j + 1)
            current[j], current[k] = current[k], current[j]
        perms.append(current)
        previous = current
    verify_perms(perms, children, checksum)
    return perms


@dataclass(frozen=True)
class DraidColumn:
    """One column's participation in a single dRAID row. Mirrors ``raidz.RaidzColumn``."""

    map_index: int  #: Position in the row (0..nparity-1 are parity, as in RAID-Z).
    devidx: int  #: Which child vdev (0-based) this column lands on, AFTER permutation.
    offset: int  #: Byte offset within that child vdev.
    size: int  #: Byte length of this column's contribution.


@dataclass(frozen=True)
class DraidMap:
    """The column map for one dRAID row, plus the permutation state that produced it.

    ``perm`` and ``iter`` are kept because they are the two numbers a reader needs to redo the
    placement by hand, and because a row map that cannot be re-derived from its own fields is not
    checkable.
    """

    children: int
    nparity: int
    perm: int
    iter: int
    groupstart: int
    columns: list[DraidColumn]

    @property
    def data_columns(self) -> list[DraidColumn]:
        return [c for c in self.columns if c.map_index >= self.nparity]

    @property
    def parity_columns(self) -> list[DraidColumn]:
        return [c for c in self.columns if c.map_index < self.nparity]


@dataclass(frozen=True)
class DraidConfig:
    """A dRAID vdev's geometry, as the label states it plus OpenZFS's derived constants.

    Every field of the first group is read from the member's own vdev label
    (``nparity``/``draid_ndata``/``draid_nspares``/``draid_ngroups`` and the children list); the
    derived group is ``vdev_draid_init()``'s own four lines, not this package's invention.
    """

    children: int
    nparity: int
    ndata: int
    nspares: int
    ngroups: int
    ashift: int

    def __post_init__(self):
        if self.nparity < 1 or self.nparity > 3:
            raise RAIDZError(f"Unsupported dRAID nparity: {self.nparity} (must be 1, 2 or 3)")
        if self.ndata < 1:
            raise RAIDZError(f"dRAID ndata must be >= 1, got {self.ndata}")
        if self.nspares < 0:
            raise RAIDZError(f"dRAID nspares must be >= 0, got {self.nspares}")
        if self.groupwidth > self.ndisks:
            raise RAIDZError(
                f"dRAID group width {self.groupwidth} (ndata {self.ndata} + nparity "
                f"{self.nparity}) exceeds the {self.ndisks} non-spare children "
                f"({self.children} - {self.nspares} spares)"
            )
        if self.children not in DRAID_MAPS:
            raise RAIDZError(
                f"no verified dRAID permutation map for {self.children} children. dRAID supports "
                f"2..255; this package carries seeds only for {sorted(DRAID_MAPS)}, because a "
                f"wrong seed yields a wrong table silently. Add the children={self.children} "
                f"entry of OpenZFS draid_maps[] (seed AND checksum) to DRAID_MAPS."
            )

    # ---- vdev_draid_init()'s derived constants, one property each so each is attributable
    @property
    def groupwidth(self) -> int:
        """``vdc_groupwidth = vdc_ndata + vdc_nparity`` -- the FIXED row width."""
        return self.ndata + self.nparity

    @property
    def ndisks(self) -> int:
        """``vdc_ndisks = vdc_children - vdc_nspares``.

        This is the count the column index is taken modulo, and it is why the distributed spares
        are "skipped": the permutation row spans all ``children`` entries, but only its first
        ``ndisks`` are ever used for data or parity, so which child sits out rotates with the
        permutation instead of being one fixed spare disk.
        """
        return self.children - self.nspares

    @property
    def groupsz(self) -> int:
        """``vdc_groupsz = vdc_groupwidth * VDEV_DRAID_ROWHEIGHT``."""
        return self.groupwidth * VDEV_DRAID_ROWHEIGHT

    @property
    def devslicesz(self) -> int:
        """``vdc_devslicesz = (vdc_groupsz * vdc_ngroups) / vdc_ndisks``."""
        return (self.groupsz * self.ngroups) // self.ndisks

    @property
    def nperms(self) -> int:
        return DRAID_MAPS[self.children][0]

    def perms(self) -> list[list[int]]:
        """The verified permutation table for this child count. Generated, then self-checked."""
        nperms, seed, checksum = DRAID_MAPS[self.children]
        return generate_perms(self.children, nperms, seed, checksum)


def get_perm(config: DraidConfig, perms: list[list[int]], pindex: int) -> tuple[list[int], int]:
    """``vdev_draid_get_perm()``: which permutation row, and what rotation on top of it.

    The rotation (``iter``) is the reason the table is only ``nperms`` rows deep rather than
    ``nperms * children``: each row is reused ``children`` times, shifted.
    """
    ncols = config.children
    poff = pindex % (config.nperms * ncols)
    return perms[poff // ncols], poff % ncols


def permute_id(config: DraidConfig, base: list[int], iteration: int, index: int) -> int:
    """``vdev_draid_permute_id()``: ``(base[index] + iter) % children``."""
    return (base[index] + iteration) % config.children


def logical_to_physical(config: DraidConfig, logical_offset: int) -> tuple[int, int, int]:
    """``vdev_draid_logical_to_physical()`` -> (physical_offset, perm, groupstart).

    ``logical_offset`` is in the dRAID vdev's own address space, i.e. what a blkptr DVA carries.
    The returned ``physical_offset`` is the byte offset *within each child* at which this row's
    columns begin -- the same offset on every child of the row, exactly as in RAID-Z.
    """
    sector = 1 << config.ashift
    if logical_offset % sector:
        raise RAIDZError(
            f"logical offset {logical_offset} is not a multiple of the sector size {sector}"
        )
    b_offset = logical_offset >> config.ashift
    rowheight_sectors = VDEV_DRAID_ROWHEIGHT >> config.ashift
    groupwidth, ngroups, ndisks = config.groupwidth, config.ngroups, config.ndisks

    group = logical_offset // config.groupsz
    groupstart = (group * groupwidth) % ndisks

    b_offset = b_offset % (rowheight_sectors * groupwidth)
    perm = group // ngroups
    row = (perm * ((groupwidth * ngroups) // ndisks)) + (((group % ngroups) * groupwidth) // ndisks)
    physical = ((rowheight_sectors * row) + (b_offset // groupwidth)) << config.ashift
    return physical, perm, groupstart


def compute_row_map(config: DraidConfig, logical_offset: int, size: int,
                    perms: list[list[int]] | None = None) -> DraidMap:
    """The column map for one dRAID row starting at ``logical_offset``.

    ``size`` is the row's DATA length in bytes and must be ``ndata`` sectors -- dRAID rows are
    fixed width, so unlike ``raidz.compute_row_map`` there is no short-row case to handle and a
    size that does not fit the row is an error rather than a narrower map.

    THE LOGICAL ADDRESS SPACE INCLUDES PARITY, which is the thing a caller gets wrong first. A row
    carries ``ndata`` sectors of data but consumes ``groupwidth`` sectors of the vdev's logical
    space, so consecutive rows start ``groupwidth << ashift`` apart and NOT ``ndata << ashift``.
    OpenZFS asserts that alignment (``ASSERT0(b_offset % groupwidth)``) and so does this, because
    an unaligned offset yields a physical offset that is silently one row short rather than an
    error.
    """
    sector = 1 << config.ashift
    if size != config.ndata * sector:
        raise RAIDZError(
            f"dRAID rows are fixed width: a row carries exactly ndata ({config.ndata}) sectors of "
            f"{sector} bytes = {config.ndata * sector}, got size={size}. Split the block into "
            f"whole rows before mapping it."
        )
    row_stride = config.groupwidth * sector
    if logical_offset % row_stride:
        raise RAIDZError(
            f"logical offset {logical_offset} does not start a dRAID row: rows begin every "
            f"{row_stride} bytes (groupwidth {config.groupwidth} x sector {sector}), because the "
            f"vdev's logical space counts parity sectors too"
        )
    if perms is None:
        perms = config.perms()
    physical, perm, groupstart = logical_to_physical(config, logical_offset)
    base, iteration = get_perm(config, perms, perm)

    columns = []
    for i in range(config.groupwidth):
        c = (groupstart + i) % config.ndisks
        columns.append(
            DraidColumn(
                map_index=i,
                devidx=permute_id(config, base, iteration, c),
                offset=physical,
                size=sector,
            )
        )
    return DraidMap(
        children=config.children,
        nparity=config.nparity,
        perm=perm,
        iter=iteration,
        groupstart=groupstart,
        columns=columns,
    )
