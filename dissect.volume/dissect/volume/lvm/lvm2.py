from __future__ import annotations

import logging
import os
from typing import TYPE_CHECKING, BinaryIO

from dissect.util import ts

from dissect.volume.exceptions import LVM2Error, MemberSetError
from dissect.volume.lvm.metadata import VolumeGroup
from dissect.volume.lvm.physical import LVM2Device
from dissect.volume.raid.raid import UNREADABLE_REASON, is_member_metadata_read_error

if TYPE_CHECKING:
    from datetime import datetime

log = logging.getLogger(__name__)
log.setLevel(os.getenv("DISSECT_LOG_LVM", "CRITICAL"))


class LVM2:
    """Logical Volume Manager.

    Member-set identity. Each input is grouped by the VG id in its OWN metadata area. The
    configuration ID is ``lvm:<vg id>``. PV uuids alone cannot place a PV, because two volume
    groups can carry the same PV uuids. One configuration is read:

    - several VG ids and ``configuration=None``: :class:`~dissect.volume.exceptions.MemberSetError`
      ``multiple_configurations(n=<n>: <id1>, ...)``. Name one with ``configuration="lvm:<vg id>"``.
      The inputs of the other VGs are ``excluded_inputs`` (``other_configuration(<id>)``) and are
      never attached.
    - the anchor is the input with the highest ``seqno`` in the chosen VG (the first one on a tie).
      Its metadata is the volume group that is read.
    - a PV of the chosen VG whose uuid is not among the anchor VG's physical volumes is excluded
      ``foreign_member(input <i>: pv_uuid <u> not in anchor vg <id>)``.
    - two inputs with the same PV uuid: refuse
      ``slot_claimed_twice(slot <s>: inputs <i>, <j>)`` (``s`` is the PV's index in the anchor VG).
    - an input with no parseable VG metadata of its own is unlabeled: ``excluded_inputs``
      ``unlabeled_unplaced``, never attached by PV uuid. An input with no LVM label at all is
      unlabeled too, if ``tolerate_unlabeled=True``; otherwise it raises, as before.
    - Absent member metadata: with ``tolerate_unlabeled=True``, an input whose label, pv_header or mda header cannot
      be READ (an ``OSError``) is excluded ``member_metadata_unreadable``: an absent PV, whose legs the
      RAID segment rebuilds from the redundancy where it can.

    Disclosure attributes: ``n_configurations``, ``configuration_ids``, ``selected_configuration_id``,
    ``configuration_selected_by``, ``member_identity``, ``excluded_inputs``. Every refusal carries
    them too.
    """

    def __init__(
        self,
        fh: list[BinaryIO | LVM2Device] | BinaryIO | LVM2Device,
        configuration: str | None = None,
        tolerate_unlabeled: bool = False,
    ):
        self.fh = [fh] if not isinstance(fh, list) else fh
        if not self.fh:
            raise ValueError("At least one file-like object is required")

        devices: list[tuple[int, LVM2Device]] = []
        identity: dict[int, dict] = {}
        first_error = None
        first_error_input = None
        unreadable: dict[int, str] = {}
        #: {input: "<type>: <message>"} of inputs whose own label / mda header could not be read
        self.metadata_unreadable_inputs = unreadable
        for i, f in enumerate(self.fh):
            if isinstance(f, LVM2Device):
                dev = f
            else:
                try:
                    dev = LVM2Device(f)
                except (LVM2Error, EOFError, OSError) as e:
                    if not tolerate_unlabeled or (isinstance(e, OSError) and not is_member_metadata_read_error(e)):
                        raise
                    if first_error is None:
                        first_error, first_error_input = e, i
                    if is_member_metadata_read_error(e):
                        # PV label / pv_header / mda header unreadable: an ABSENT member
                        unreadable[i] = f"{type(e).__name__}: {e}"
                    identity[i] = _identity(i, None, None, None, None)
                    continue
            devices.append((i, dev))
        if not devices:
            # no input carries an LVM label: raise what the first one raised, exactly as without tolerate_unlabeled
            raise first_error

        # each PV's own VG (id, seqno, the parsed VolumeGroup) -- never inherited from another input
        own: dict[int, tuple[str, int, dict]] = {}
        for i, dev in devices:
            try:
                metadata = dev.metadata
            except Exception as e:  # noqa: BLE001 -- unparseable metadata makes the input unlabeled
                log.warning("LVM input %d: metadata not parseable (%s)", i, e)
                metadata = None
            vgs = [(k, v) for k, v in (metadata or {}).items() if isinstance(v, dict)]
            if len(vgs) > 1:
                raise LVM2Error(f"Found multiple volume groups, expected only one: {[k for k, _ in vgs]}")
            if len(vgs) == 1 and isinstance(vgs[0][1].get("id"), str):
                own[i] = (vgs[0][1]["id"], int(vgs[0][1].get("seqno", 0)), metadata)
            identity[i] = _identity(i, f"lvm:{own[i][0]}" if i in own else None, None, dev.id,
                                    own[i][1] if i in own else None)

        self.metadata_scanned_inputs: dict[int, dict] = {}
        self._check_scanned_texts(devices, own, identity, unreadable)
        devices = [(i, dev) for i, dev in devices if i not in unreadable]
        if not devices:
            # every input was dropped: the first input's own error, exactly as without the scan
            errors = dict(self._scan_errors)
            if first_error is not None:
                errors[first_error_input] = first_error
            raise errors[min(errors)]

        self.configuration_ids = sorted({f"lvm:{vg_id}" for vg_id, _, _ in own.values()})
        self.n_configurations = len(self.configuration_ids)
        self.selected_configuration_id = None
        self.configuration_selected_by = None
        self.excluded_inputs: list[list] = []
        self.member_identity = [identity[i] for i in sorted(identity)]

        if configuration is None:
            if self.n_configurations != 1:
                reason = (
                    f"multiple_configurations(n={self.n_configurations}: {', '.join(self.configuration_ids)})"
                    if self.configuration_ids
                    else "no_configuration(no input carries parseable volume group metadata)"
                )
                raise MemberSetError(reason, **self._disclosure())
            chosen, by = self.configuration_ids[0], "only_one"
        else:
            if configuration not in self.configuration_ids:
                raise MemberSetError(
                    f"configuration_not_found({configuration}; present: {', '.join(self.configuration_ids)})",
                    **self._disclosure(),
                )
            chosen, by = configuration, "caller"
        self.selected_configuration_id = chosen
        self.configuration_selected_by = by

        excluded: dict[int, str] = {}
        for m in self.member_identity:
            if m["configuration_id"] is None:
                excluded[m["input"]] = UNREADABLE_REASON if m["input"] in unreadable else "unlabeled_unplaced"
            elif m["configuration_id"] != chosen:
                excluded[m["input"]] = f"other_configuration({m['configuration_id']})"

        members = [(i, dev) for i, dev in devices if i in own and f"lvm:{own[i][0]}" == chosen]
        anchor_i = max(members, key=lambda m: (own[m[0]][1], -m[0]))[0]
        anchor_vg_id, _, self.metadata = own[anchor_i]
        self.anchor_input = anchor_i

        self.contents: str = self.metadata["contents"]
        self.version: int = self.metadata["version"]
        self.description: str | None = self.metadata.get("description")
        self.creation_host: str | None = self.metadata.get("creation_host")
        self.creation_time: datetime | None = None
        if creation_time := self.metadata.get("creation_time"):
            self.creation_time: datetime | None = ts.from_unix(creation_time)

        vg = [VolumeGroup.from_dict(value, name=key) for key, value in self.metadata.items() if isinstance(value, dict)]
        if len(vg) != 1:
            raise LVM2Error(f"Found multiple volume groups, expected only one: {vg}")
        self.volume_group = vg[0]

        slot_of_pv = {pv.id.replace("-", ""): s for s, pv in enumerate(self.volume_group.physical_volumes.values())}
        claimed: dict[str, int] = {}
        conflicts: list[tuple[int, int, int]] = []
        self.devices = {}
        for i, dev in members:
            if own[i][0] != anchor_vg_id:  # cannot happen after grouping by VG id; kept as the stated check
                excluded[i] = f"foreign_member(input {i}: vg_id {own[i][0]} != anchor {anchor_vg_id})"
                continue
            slot = slot_of_pv.get(dev.id)
            if slot is None:
                excluded[i] = f"foreign_member(input {i}: pv_uuid {dev.id} not in anchor vg {anchor_vg_id})"
                continue
            identity[i]["slot"] = slot
            if dev.id in claimed:
                conflicts.append((slot, claimed[dev.id], i))
                continue
            claimed[dev.id] = i
            self.devices[dev.id] = dev
        self.member_identity = [identity[i] for i in sorted(identity)]
        self.excluded_inputs = [[i, excluded[i]] for i in sorted(excluded)]

        if conflicts:
            slot, a, b = min(conflicts)
            raise MemberSetError(f"slot_claimed_twice(slot {slot}: inputs {a}, {b})", **self._disclosure())

        self.volume_group.attach(self.devices)

    def _check_scanned_texts(
        self,
        devices: list[tuple[int, LVM2Device]],
        own: dict[int, tuple[str, int, dict]],
        identity: dict[int, dict],
        unreadable: dict[int, str],
    ) -> None:
        """A PV whose mda header could not be read carries the VG text its own metadata-area scan
        found (LVM2Device.mda_scan). That text is used only where it agrees with the other PVs of its VG: equal,
        byte for byte, to the newest text a header-read PV of the same VG id holds, or -- when no PV of that VG read
        its header -- to the text every other scanned PV of that VG found. A scanned PV that disagrees is dropped
        as before the scan (``member_metadata_unreadable``, with the reason), never read."""
        self._scan_errors: dict[int, OSError] = {}
        scanned = [(i, dev) for i, dev in devices if getattr(dev, "mda_scan", None)]
        for i, dev in scanned:
            self._scan_errors[i] = dev.mda_scan_error
        by_vg: dict[str, list[int]] = {}
        for i, _dev in devices:
            if i in own:
                by_vg.setdefault(own[i][0], []).append(i)
        devmap = dict(devices)
        decisions = []
        for i, dev in scanned:
            info = {"seqno": dev.mda_scan["seqno"], "offset": dev.mda_scan["offset"], "size": dev.mda_scan["size"],
                    "copies": dev.mda_scan["copies"], "mda_header_read_error": dev.mda_scan_reason}
            if i not in own:
                agree, why = False, "the scanned text names no volume group"
            else:
                peers = by_vg[own[i][0]]
                read = [j for j in peers if not getattr(devmap[j], "mda_scan", None)]
                if read:
                    ref = max(read, key=lambda j: (own[j][1], -j))
                    agree = own[ref][2]["_raw"] == own[i][2]["_raw"]
                    why = f"agrees with input {ref} (header read)" if agree else (
                        f"differs from the text input {ref} reads through its header (seqno {own[ref][1]})")
                else:
                    others = [j for j in peers if j != i]
                    agree = all(own[j][2]["_raw"] == own[i][2]["_raw"] for j in others)
                    why = (f"agrees with every other scanned PV of the VG ({len(others)})" if agree else
                           "differs from another scanned PV of the VG")
            info["check"] = why
            decisions.append((i, dev, agree, why, info))
        for i, dev, agree, why, info in decisions:  # applied after every comparison, so none sees a dropped text
            if agree:
                self.metadata_scanned_inputs[i] = info
            else:
                unreadable[i] = f"{dev.mda_scan_reason}; mda scan seqno {dev.mda_scan['seqno']} not used: {why}"
                own.pop(i, None)
                identity[i] = _identity(i, None, None, None, None)

    def _disclosure(self) -> dict:
        return {
            "configuration_ids": list(self.configuration_ids),
            "member_identity": [dict(m) for m in self.member_identity],
            "excluded_inputs": [list(e) for e in self.excluded_inputs],
            "selected_configuration_id": self.selected_configuration_id,
            "configuration_selected_by": self.configuration_selected_by,
        }

    def disclosure(self) -> dict:
        """The member-set keys (see the class docstring)."""
        return {"n_configurations": self.n_configurations, **self._disclosure()}

    def __repr__(self) -> str:
        return f"<LVM2 vg={self.vg}>"

    @property
    def vg(self) -> VolumeGroup:
        return self.volume_group


def _identity(i: int, configuration_id: str | None, slot: int | None, member_id: str | None, generation) -> dict:
    return {"input": i, "configuration_id": configuration_id, "slot": slot, "member_id": member_id,
            "generation": generation}
