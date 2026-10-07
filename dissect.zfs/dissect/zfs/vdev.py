# References:
# - include/sys/fs/zfs.h (vdev_type strings: VDEV_TYPE_RAIDZ = "raidz", VDEV_TYPE_DRAID =
#   "draid", VDEV_TYPE_DISK = "disk", VDEV_TYPE_MIRROR = "mirror", VDEV_TYPE_ROOT = "root", ...)
# - module/zfs/vdev_draid.c (dRAID geometry: the vdev_tree node's type is the single string
#   "draid" for every parity level, with nparity, draid_ndata, draid_nspares and draid_ngroups
#   as co-located integers. The declustering PERMUTATION is not on the label at all -- see
#   dissect/zfs/draid.py.)
# - module/zfs/vdev_raidz.c (nparity semantics: the vdev_tree node's own "type" is always the
#   single string "raidz" regardless of parity level -- RAIDZ1 vs RAIDZ2 vs RAIDZ3 is
#   distinguished purely by the co-located "nparity" integer, there is no "raidz2" type string
#   on disk).
# - Empirically confirmed against a real RAIDZ2 pool's label config nvlist (see
#   tests/test_vdev.py): vdev_tree.type == "raidz", nparity == 2, 4 "disk"-type children, each
#   with ashift 12 inherited from the top vdev.
"""Vdev/pool topology detection from an already-decoded label config nvlist (see label.py).

Scope: enough structure to answer "what kind of vdev is this, and how many/which
children does it have" from label data alone -- e.g. "this is a 5-disk RAIDZ2 vdev". This does
NOT walk into ZPL/DMU/dataset objects; it only interprets the vdev_tree sub-nvlist that's
already present in every vdev label's config.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from dissect.zfs.exceptions import VdevError

VDEV_TYPE_ROOT = "root"
VDEV_TYPE_MIRROR = "mirror"
VDEV_TYPE_RAIDZ = "raidz"
VDEV_TYPE_DRAID = "draid"
VDEV_TYPE_DISK = "disk"
VDEV_TYPE_FILE = "file"
VDEV_TYPE_REPLACING = "replacing"
VDEV_TYPE_SPARE = "spare"

#: vdev_tree node "type" strings dissect.zfs can currently describe in any structured way.
#: Anything else (indirect, hole, log, ...) is still returned as a generic VdevNode with
#: raidz_info=None and draid_info=None -- callers can inspect .vdev_type directly for those.
KNOWN_TYPES = {VDEV_TYPE_ROOT, VDEV_TYPE_MIRROR, VDEV_TYPE_RAIDZ, VDEV_TYPE_DRAID,
               VDEV_TYPE_DISK, VDEV_TYPE_FILE}


@dataclass(frozen=True)
class RaidzInfo:
    """RAIDZ-specific geometry, present only on a vdev_tree node whose type is "raidz"."""

    nparity: int
    ndisks: int

    @property
    def level_name(self) -> str:
        """E.g. "raidz2" for nparity=2 -- this string never appears on disk (see module
        header), it's purely a convenience label dissect.zfs constructs for humans/logging.
        """
        return f"raidz{self.nparity}"

    def __post_init__(self):
        if self.nparity not in (1, 2, 3):
            raise VdevError(f"Unsupported/invalid RAIDZ nparity: {self.nparity} (must be 1, 2 or 3)")
        if self.ndisks < self.nparity + 1:
            raise VdevError(
                f"RAIDZ{self.nparity} vdev has only {self.ndisks} children "
                f"(need at least {self.nparity + 1}: {self.nparity} parity + >=1 data)"
            )


@dataclass(frozen=True)
class MirrorInfo:
    """Mirror geometry, present only on a vdev_tree node whose type is "mirror".

    A mirror vdev_tree node carries no ``nparity``: every child holds every block at the same
    offset (see :mod:`dissect.zfs.mirror`), so ``n`` children tolerate ``n - 1`` missing ones.
    """

    nchildren: int

    @property
    def level_name(self) -> str:
        return f"mirror{self.nchildren}"

    @property
    def tolerance(self) -> int:
        return self.nchildren - 1


@dataclass(frozen=True)
class DraidInfo:
    """dRAID-specific geometry, present only on a vdev_tree node whose type is "draid".

    A SIBLING OF RaidzInfo RATHER THAN A SUBCLASS, and deliberately. The two share `nparity` and a
    children list and nothing else that matters: RaidzInfo describes a layout whose row width
    follows each block's own psize and whose columns rotate arithmetically, and dRAID's rows are
    fixed width with a permuted, spare-skipping child map. RaidzInfo.__post_init__ would happily
    accept these numbers and level_name would report "raidz1", which is precisely the confusion
    worth preventing -- so the label's `draid_*` fields get their own type.

    The three `draid_*` fields are read off the vdev label; the placement map is NOT on the label
    and lives in dissect.zfs.draid (see that module on why it is generated and self-checked rather
    than transcribed).
    """

    nparity: int
    ndata: int
    nspares: int
    ngroups: int
    nchildren: int  #: len(children) -- ALL children, spares included.

    @property
    def level_name(self) -> str:
        """E.g. "draid1:3d:5c:1s" -- reconstructed for humans; no such string is on disk."""
        return (f"draid{self.nparity}:{self.ndata}d:{self.nchildren}c:{self.nspares}s")

    @property
    def ndisks(self) -> int:
        """Children that carry data or parity: total minus the distributed spares."""
        return self.nchildren - self.nspares

    @property
    def groupwidth(self) -> int:
        return self.ndata + self.nparity

    def __post_init__(self):
        if self.nparity not in (1, 2, 3):
            raise VdevError(f"Unsupported/invalid dRAID nparity: {self.nparity} (must be 1, 2 or 3)")
        if self.ndata < 1:
            raise VdevError(f"dRAID vdev reports ndata={self.ndata} (must be >= 1)")
        if self.nspares < 0:
            raise VdevError(f"dRAID vdev reports nspares={self.nspares} (must be >= 0)")
        if self.ngroups < 1:
            raise VdevError(f"dRAID vdev reports ngroups={self.ngroups} (must be >= 1)")
        if self.groupwidth > self.ndisks:
            raise VdevError(
                f"dRAID group width {self.groupwidth} (ndata {self.ndata} + nparity "
                f"{self.nparity}) exceeds the {self.ndisks} non-spare children of "
                f"{self.nchildren} ({self.nspares} spares)"
            )


@dataclass
class VdevNode:
    """One node of a parsed vdev tree (recursively mirrors the on-disk vdev_tree nvlist's
    shape: a "disk"/"file" leaf has no children; "raidz"/"mirror"/"root" are interior nodes).
    """

    vdev_type: str
    id: int | None
    guid: int | None
    ashift: int | None
    path: str | None
    children: list[VdevNode] = field(default_factory=list)
    offline: bool = False
    faulted: bool = False
    removed: bool = False
    raw: dict = field(default_factory=dict)

    @property
    def raidz_info(self) -> RaidzInfo | None:
        if self.vdev_type != VDEV_TYPE_RAIDZ:
            return None
        nparity = self.raw.get("nparity")
        if nparity is None:
            raise VdevError("vdev_tree node has type='raidz' but no 'nparity' field")
        return RaidzInfo(nparity=nparity, ndisks=len(self.children))

    @property
    def mirror_info(self) -> MirrorInfo | None:
        if self.vdev_type != VDEV_TYPE_MIRROR:
            return None
        if not self.children:
            raise VdevError("vdev_tree node has type='mirror' but no children")
        return MirrorInfo(nchildren=len(self.children))

    @property
    def draid_info(self) -> DraidInfo | None:
        """dRAID geometry from this node's own label fields, or None if it is not a dRAID vdev.

        Every field is required: OpenZFS writes all four on any draid vdev_tree node, so a missing
        one means the label is not what it claims and guessing a default would silently produce a
        wrong placement map downstream.
        """
        if self.vdev_type != VDEV_TYPE_DRAID:
            return None
        missing = [k for k in ("nparity", "draid_ndata", "draid_nspares", "draid_ngroups")
                   if self.raw.get(k) is None]
        if missing:
            raise VdevError(
                f"vdev_tree node has type='draid' but no {', '.join(missing)} field(s); its "
                f"geometry is not readable from this label"
            )
        return DraidInfo(
            nparity=self.raw["nparity"],
            ndata=self.raw["draid_ndata"],
            nspares=self.raw["draid_nspares"],
            ngroups=self.raw["draid_ngroups"],
            nchildren=len(self.children),
        )

    @property
    def is_leaf(self) -> bool:
        return not self.children

    def iter_leaves(self) -> list[VdevNode]:
        if self.is_leaf:
            return [self]
        leaves = []
        for child in self.children:
            leaves.extend(child.iter_leaves())
        return leaves

    def __repr__(self) -> str:
        extra = f" ashift={self.ashift}" if self.ashift is not None else ""
        info = self.raidz_info
        if info is not None:
            extra += f" {info.level_name} ({info.ndisks} disks, nparity={info.nparity})"
        dinfo = self.draid_info
        if dinfo is not None:
            extra += (f" {dinfo.level_name} ({dinfo.ndisks} data/parity disks, "
                      f"{dinfo.nspares} distributed spare(s), {dinfo.ngroups} group(s))")
        flag_states = (("offline", self.offline), ("faulted", self.faulted), ("removed", self.removed))
        flags = "".join(f" {name}" for name, val in flag_states if val)
        return f"<VdevNode type={self.vdev_type!r} id={self.id}{extra}{flags}>"


def parse_vdev_tree(vdev_tree: dict) -> VdevNode:
    """Recursively parse a label config's "vdev_tree" nvlist (or any of its "children" entries,
    which have the exact same shape) into a VdevNode tree.

    Args:
        vdev_tree: The dict at config["vdev_tree"] (see label.Label.config), or one of its
            "children" list entries.
    """
    vdev_type = vdev_tree.get("type")
    if vdev_type is None:
        raise VdevError("vdev_tree node has no 'type' field")

    children_raw = vdev_tree.get("children", [])
    children = [parse_vdev_tree(child) for child in children_raw]

    return VdevNode(
        vdev_type=vdev_type,
        id=vdev_tree.get("id"),
        guid=vdev_tree.get("guid"),
        ashift=vdev_tree.get("ashift"),
        path=vdev_tree.get("path"),
        children=children,
        offline=bool(vdev_tree.get("offline", 0)),
        faulted=bool(vdev_tree.get("faulted", 0)),
        removed=bool(vdev_tree.get("removed", 0)),
        raw=vdev_tree,
    )


@dataclass
class PoolInfo:
    """Pool-level facts pulled straight out of a single label's config nvlist (see label.py) --
    everything needed to identify "what pool is this, and what does its top vdev look like"
    without touching any ZPL/dataset object.
    """

    name: str | None
    pool_guid: int | None
    txg: int | None
    state: int | None
    top_vdev: VdevNode

    @classmethod
    def from_config(cls, config: dict) -> PoolInfo:
        """Build a PoolInfo from one label's already-decoded config dict (``Label.config``,
        see label.py). Every real vdev label carries a full copy of the pool's config, so any
        one label (of any member disk) is enough.
        """
        vdev_tree = config.get("vdev_tree")
        if vdev_tree is None:
            raise VdevError("Label config has no 'vdev_tree' -- not a valid pool config")

        return cls(
            name=config.get("name"),
            pool_guid=config.get("pool_guid"),
            txg=config.get("txg"),
            state=config.get("state"),
            top_vdev=parse_vdev_tree(vdev_tree),
        )

    def describe(self) -> str:
        """A short one-line human-readable summary, e.g. "tank: raidz2 (4 disks, nparity=2,
        ashift=12)" -- mainly for tests/CLI debugging, not a stable machine-readable format.
        """
        top = self.top_vdev
        info = top.raidz_info
        if info is not None:
            body = f"{info.level_name} ({info.ndisks} disks, nparity={info.nparity}, ashift={top.ashift})"
        else:
            body = f"{top.vdev_type} ({len(top.children)} children)"
        return f"{self.name}: {body}"
