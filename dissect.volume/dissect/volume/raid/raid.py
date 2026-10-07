from __future__ import annotations

from typing import BinaryIO

from dissect.util.stream import RangeStream

from dissect.volume.raid.stream import (
    Level,
    LinearStream,
    RAID0Stream,
    RAID10Stream,
    RAID456Stream,
)

DiskMap = dict[int, tuple[int, "PhysicalDisk"]]
"""A dict of the structure: {disk_idx: {data_offset: PhysicalDisk}}"""


#: the excluded_inputs reason of an input whose OWN member metadata could not be read (a read
#: error inside it, e.g. an unreadable sector of an imaged member). The input is treated as an ABSENT member:
#: its role is rebuilt from the redundancy where the level allows and reported as failure ranges where not.
#: Its metadata is never guessed; the read error text is kept in ``metadata_unreadable_inputs``.
UNREADABLE_REASON = "member_metadata_unreadable"


def is_member_metadata_read_error(exc: BaseException) -> bool:
    """A read error inside a member's own metadata (``OSError``), as opposed to a member whose metadata is
    readable but absent or invalid (``ValueError`` / ``EOFError`` / the format's own error: unlabeled)."""
    return isinstance(exc, OSError) and not isinstance(exc, (FileNotFoundError, PermissionError))


class RAID:
    """A set of RAID configurations, grouped from the member inputs by each member's own metadata.

    Member-set identity: a format reader that supports it fills :attr:`member_identity` with one
    entry per input it was handed (``{"input", "configuration_id", "slot", "member_id",
    "generation"}``; ``input`` is the position in the caller's list) and gives every
    :class:`Configuration` its ``configuration_id``. The constructor never refuses a mixed set.
    That keeps :attr:`configurations` as it was, so existing callers see no change.
    :meth:`select_configuration` is the fail-closed way to get one array: it refuses when the
    inputs hold several configurations and none was named, or when the chosen configuration has a
    slot claimed by two inputs. It also lists every input it did not use, with the reason.
    """

    def __init__(self, configurations: list[Configuration]):
        self.configurations = configurations
        if not hasattr(self, "member_identity"):
            self.member_identity: list[dict] = []
        self.selected_configuration_id: str | None = None
        self.configuration_selected_by: str | None = None
        self.excluded_inputs: list[list] = []
        if not hasattr(self, "metadata_unreadable_inputs"):
            #: {input: "<type>: <message>"} of inputs whose own member metadata raised a read error
            self.metadata_unreadable_inputs: dict[int, str] = {}

    @property
    def configuration_ids(self) -> list[str]:
        """The distinct, non-null configuration IDs of the inputs, sorted."""
        ids = {c.configuration_id for c in self.configurations if getattr(c, "configuration_id", None) is not None}
        ids.update(m["configuration_id"] for m in self.member_identity if m.get("configuration_id") is not None)
        return sorted(ids)

    @property
    def n_configurations(self) -> int:
        return len(self.configuration_ids)

    def disclosure(self) -> dict:
        """The member-set keys as they stand now (after :meth:`select_configuration` if it ran)."""
        return {
            "n_configurations": self.n_configurations,
            "configuration_ids": self.configuration_ids,
            "selected_configuration_id": self.selected_configuration_id,
            "configuration_selected_by": self.configuration_selected_by,
            "member_identity": [dict(m) for m in self.member_identity],
            "excluded_inputs": [list(e) for e in self.excluded_inputs],
        }

    def select_configuration(self, configuration_id: str | None = None) -> Configuration:
        """Return the one configuration to read, or raise :class:`MemberSetError`.

        - ``configuration_id=None``: exactly one configuration ID must be present
          (``configuration_selected_by = "only_one"``). With several, refuse with
          ``multiple_configurations(n=<n>: <id1>, <id2>, ...)``.
        - ``configuration_id=<id>``: that configuration (``"caller"``). An ID that is not present is
          refused with ``configuration_not_found(<id>; present: ...)``.

        The inputs of other configurations are listed in :attr:`excluded_inputs` as
        ``[i, "other_configuration(<their id>)"]``. Inputs without parseable metadata are listed as
        ``[i, "unlabeled_unplaced"]``; inputs whose own metadata could not be READ
        (``metadata_unreadable_inputs``) as ``[i, "member_metadata_unreadable"]``. The chosen configuration's own exclusions (for example md's
        stale or superseded copies) are listed too. None of these inputs is read. A slot that two
        inputs claim refuses with that configuration's ``member_set_error``.
        """
        from dissect.volume.exceptions import MemberSetError

        ids = self.configuration_ids
        if configuration_id is None:
            if len(ids) != 1:
                reason = (
                    f"multiple_configurations(n={len(ids)}: {', '.join(ids)})"
                    if ids
                    else "no_configuration(no input carries parseable metadata)"
                )
                raise MemberSetError(reason, **self._refusal_disclosure())
            chosen, by = ids[0], "only_one"
        else:
            if configuration_id not in ids:
                raise MemberSetError(
                    f"configuration_not_found({configuration_id}; present: {', '.join(ids)})",
                    **self._refusal_disclosure(),
                )
            chosen, by = configuration_id, "caller"

        conf = next(c for c in self.configurations if getattr(c, "configuration_id", None) == chosen)
        excluded = {}
        unreadable = getattr(self, "metadata_unreadable_inputs", {})
        for m in self.member_identity:
            cid = m.get("configuration_id")
            if cid is None:
                excluded[m["input"]] = UNREADABLE_REASON if m["input"] in unreadable else "unlabeled_unplaced"
            elif cid != chosen:
                excluded[m["input"]] = f"other_configuration({cid})"
        for i, reason in getattr(conf, "excluded_inputs", []):
            excluded.setdefault(i, reason)
        self.selected_configuration_id = chosen
        self.configuration_selected_by = by
        self.excluded_inputs = [[i, excluded[i]] for i in sorted(excluded)]

        if getattr(conf, "member_set_error", None):
            raise MemberSetError(conf.member_set_error, **self._refusal_disclosure())
        return conf

    def _refusal_disclosure(self) -> dict:
        d = self.disclosure()
        return {
            "configuration_ids": d["configuration_ids"],
            "member_identity": d["member_identity"],
            "excluded_inputs": d["excluded_inputs"],
            "selected_configuration_id": d["selected_configuration_id"],
            "configuration_selected_by": d["configuration_selected_by"],
        }


class Configuration:
    def __init__(self, physical_disks: list[PhysicalDisk], virtual_disks: list[VirtualDisk]):
        self.physical_disks = physical_disks
        self.virtual_disks = virtual_disks
        # Member-set identity (filled by the format readers that support it, see RAID).
        if not hasattr(self, "configuration_id"):
            self.configuration_id: str | None = None
        if not hasattr(self, "member_set_error"):
            #: reason string when two inputs claim one slot of this configuration, else None
            self.member_set_error: str | None = None
        if not hasattr(self, "excluded_inputs"):
            #: [[input, reason]] for inputs of this configuration the reader leaves out
            self.excluded_inputs: list[list] = []


class PhysicalDisk:
    def __init__(self, fh: BinaryIO, offset: int, size: int):
        self.fh = fh
        self.offset = offset
        self.size = size

    def open(self) -> BinaryIO:
        """Return a file-like object of the data section of the disk."""
        return RangeStream(self.fh, self.offset, self.size)


class VirtualDisk:
    def __init__(
        self,
        name: str,
        uuid: str,
        size: int,
        level: int,
        layout: int,
        stripe_size: int,
        num_disks: int,
        disk_map: DiskMap,
    ):
        self.name = name
        self.uuid = uuid
        self.size = size
        self.level = level
        self.layout = layout
        self.stripe_size = stripe_size
        self.num_disks = num_disks
        self.disk_map = disk_map

    def open(self) -> BinaryIO:
        """Return a file-like object of the RAID volume in this set."""
        if self.level == Level.LINEAR:
            return LinearStream(self)
        if self.level == Level.RAID0:
            return RAID0Stream(self)
        if self.level == Level.RAID1:
            # Don't really care which mirror to read from, so just open the first disk we have.
            # We don't know if we have the first disk or the n-th disk so we select the first
            # available disk using an iterable.
            _, (_, disk) = next(iter(self.disk_map.items()))
            return disk.open()
        if self.level in (Level.RAID4, Level.RAID5, Level.RAID6):
            return RAID456Stream(self)
        if self.level == Level.RAID10:
            return RAID10Stream(self)
        raise NotImplementedError(f"Unsupported RAID level: {self.level}")
