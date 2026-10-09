"""V7-MIX member-set identity for the ZFS / dRAID shims (stdlib only; imported by the shims that place
members from their own vdev labels: _shim_zfs_survivor_walk.py and, through it, the E3/E3b/E4/E4z/Z4
shims; _shim_e1b_draid_read_partial.py).

The contract is MIX_SPEC.md (scratch V7/MIX). In short, fail closed and disclose:

* configuration ID per input = ``zfs:<pool_guid>/<top_guid>``, each a 16-digit zero-padded lowercase
  hex number, read from that input's own label. An input with no readable label is unlabeled (ID null).
  An input whose label lacks pool_guid or top_guid also has ID null, but it is NOT unlabeled: it is
  excluded as ``foreign_member(input <i>: <field> missing != anchor <hex>)`` (a missing field is a
  mismatch, the check is never skipped) and never placed by elimination.
* more than one non-null ID and no ``configuration`` -> refuse
  ``multiple_configurations(n=<n>: <id1>, <id2>, ...)`` (sorted). A named ID that is absent -> refuse
  ``configuration_not_found(<id>; present: <id1>, ...)``. Inputs of another ID are excluded
  ``other_configuration(<their id>)``.
* anchor = the selected input with the highest label txg (ties: lowest input index).
* every selected input (the anchor too) claims the slot where its own ``guid`` sits in its own
  ``vdev_tree.children`` (index, or the child's ``id`` with ``slot_field="id"``). It must match
  pool_guid and top_guid of the anchor, and its guid must be the anchor's ``children[slot].guid``.
  Mismatch -> excluded ``foreign_member(input <i>: <field> <value> != anchor <value>)``. A member
  whose own guid is absent from its own children is placed only if the anchor's children carry its
  guid, else ``foreign_member(input <i>: guid <g> not in anchor children)``.
* labels readable but none carries both pool_guid and top_guid -> refuse
  ``no_configuration(<k> labeled inputs, none with pool_guid and top_guid)`` (not in MIX_SPEC; edge case).
* two inputs claiming one slot -> refuse ``slot_claimed_twice(slot <s>: inputs <i>, <j>)``.
* elimination fires only when exactly one input is unlabeled and exactly one slot is free; it is
  disclosed as ``placed_by_elimination = [[slot, input]]``. Otherwise every unlabeled input is
  excluded ``unlabeled_unplaced``.
* FD2D-ELIMCHK (``apply_elimination_check``): a placement by elimination is a guess until the block
  checksums confirm it. The reader checks every complete block the eliminated member carries data for
  against its block pointer's checksum; only ``verified`` keeps the member. ``failed`` (any block
  mismatches) or ``unverifiable`` (no block could be checked) treats the member as ABSENT: it leaves
  ``placed_by_elimination`` and is excluded ``eliminated_member_checksum_failed(...)`` /
  ``eliminated_member_unverifiable(...)``; the evidence is in ``elimination_check``. Without an
  elimination nothing here runs and no key is added.
"""
from __future__ import annotations

REFUSAL_EXIT = 3


class ZfsMemberSetError(ValueError):
    """A member-set refusal. ``reason`` is the refusal_reason; ``meta`` carries the §Meta keys."""

    def __init__(self, reason: str, meta: dict):
        super().__init__(reason)
        self.reason = reason
        self.meta = meta


def _hex(v) -> str:
    return format(int(v), "016x")


def configuration_id(config: dict | None) -> str | None:
    if not config or config.get("pool_guid") is None or config.get("top_guid") is None:
        return None
    return f"zfs:{_hex(config['pool_guid'])}/{_hex(config['top_guid'])}"


def null_meta() -> dict:
    """The §Meta keys for a reader that did not run the selection (all null)."""
    return {
        "n_configurations": None, "configuration_ids": None, "selected_configuration_id": None,
        "configuration_selected_by": None, "member_identity": None, "excluded_inputs": None,
        "placed_by_elimination": None, "parity_sample": None, "refused": False, "refusal_reason": None,
    }


def _claimed_slot(config: dict, slot_field: str | None):
    children = config.get("vdev_tree", {}).get("children") or []
    own = config.get("guid")
    for i, c in enumerate(children):
        if own is not None and c.get("guid") == own:
            return int(c["id"]) if slot_field == "id" else i
    return None


def select_members(configs: list, configuration: str | None = None, slot_field: str | None = None,
                   input_ids: list | None = None) -> dict:
    """Select one member set from per-input label configs.

    ``configs[i]`` is input i's parsed label config (dict) or ``None`` if no label was readable.
    Returns ``{"roles": {slot: input}, "anchor": input, "eliminated": {input: slot},
    "placed_by_label": {input: slot}, "meta": §Meta keys}``. Raises :class:`ZfsMemberSetError` on a
    refusal and ``ValueError`` (pre-existing text) when no input carries a readable label at all.
    ``input_ids[i]`` is how input i is named in the meta and in reason strings (default: i); the
    returned ``roles``/``anchor``/``eliminated``/``placed_by_label`` always use positions.
    """
    n = len(configs)
    ids_of = list(input_ids) if input_ids is not None else list(range(n))

    def L(i):
        return ids_of[i]

    cids = [configuration_id(c) for c in configs]
    identity = []
    for i, c in enumerate(configs):
        identity.append({
            "input": L(i),
            "configuration_id": cids[i],
            "slot": _claimed_slot(c, slot_field) if c else None,
            "member_id": _hex(c["guid"]) if c and c.get("guid") is not None else None,
            "generation": int(c["txg"]) if c and c.get("txg") is not None else None,
        })
    ids = sorted({c for c in cids if c is not None})
    meta = {
        "n_configurations": len(ids), "configuration_ids": ids, "selected_configuration_id": None,
        "configuration_selected_by": None, "member_identity": identity, "excluded_inputs": [],
        "placed_by_elimination": [], "parity_sample": None, "refused": False, "refusal_reason": None,
    }

    def refuse(reason: str, excluded=None) -> ZfsMemberSetError:
        m = dict(meta, refused=True, refusal_reason=reason)
        if excluded is not None:
            m["excluded_inputs"] = [[L(i), excluded[i]] for i in sorted(excluded)]
        return ZfsMemberSetError(reason, m)

    if all(c is None for c in configs):
        raise ValueError("no member carried a readable vdev label; the pool geometry is unknown")
    if not ids:
        # Labels were read but none names a pool and a top-level vdev: nothing to select or check against.
        k = sum(1 for c in configs if c is not None)
        raise refuse(f"no_configuration({k} labeled inputs, none with pool_guid and top_guid)")
    if configuration is not None:
        if configuration not in ids:
            raise refuse(f"configuration_not_found({configuration}; present: {', '.join(ids)})")
        sel, by = configuration, "caller"
    elif len(ids) > 1:
        raise refuse(f"multiple_configurations(n={len(ids)}: {', '.join(ids)})")
    else:
        sel, by = ids[0], "only_one"
    meta["selected_configuration_id"] = sel
    meta["configuration_selected_by"] = by

    excluded: dict[int, str] = {}
    selected, unlabeled, incomplete = [], [], []
    for i, c in enumerate(configs):
        if c is None:
            unlabeled.append(i)
        elif cids[i] is None:
            incomplete.append(i)
        elif cids[i] != sel:
            excluded[i] = f"other_configuration({cids[i]})"
        else:
            selected.append(i)

    anchor = min(selected, key=lambda i: (-(identity[i]["generation"] or 0), i))
    acfg = configs[anchor]
    a_children = acfg["vdev_tree"]["children"]

    for i in incomplete:
        c = configs[i]
        field = "pool_guid" if c.get("pool_guid") is None else "top_guid"
        excluded[i] = f"foreign_member(input {L(i)}: {field} missing != anchor {_hex(acfg[field])})"

    roles: dict[int, int] = {}
    placed_by_label: dict[int, int] = {}
    for i in selected:
        c = configs[i]
        bad = None
        for field in ("pool_guid", "top_guid"):
            if c.get(field) is None:
                bad = f"foreign_member(input {L(i)}: {field} missing != anchor {_hex(acfg[field])})"
            elif int(c[field]) != int(acfg[field]):
                bad = f"foreign_member(input {L(i)}: {field} {_hex(c[field])} != anchor {_hex(acfg[field])})"
            if bad:
                break
        own = c.get("guid")
        slot = identity[i]["slot"]
        if bad is None and own is None:
            bad = f"foreign_member(input {L(i)}: guid missing != anchor children)"
        if bad is None and slot is None:
            # Own guid absent from its own children list: placeable only where the anchor lists it.
            hit = [s for s, ch in enumerate(a_children) if ch.get("guid") == own]
            if hit:
                slot = int(a_children[hit[0]]["id"]) if slot_field == "id" else hit[0]
            else:
                bad = f"foreign_member(input {L(i)}: guid {_hex(own)} not in anchor children)"
        if bad is None:
            pos = slot
            if slot_field == "id":
                pos = next((k for k, ch in enumerate(a_children) if int(ch.get("id", -1)) == slot), None)
            if pos is None or not 0 <= pos < len(a_children):
                bad = f"foreign_member(input {L(i)}: slot {slot} not in anchor children (n={len(a_children)}))"
            elif a_children[pos].get("guid") is None or int(a_children[pos]["guid"]) != int(own):
                ag = a_children[pos].get("guid")
                bad = f"foreign_member(input {L(i)}: guid {_hex(own)} != anchor {_hex(ag) if ag is not None else 'missing'})"
        if bad is not None:
            excluded[i] = bad
            continue
        if slot in roles:
            raise refuse(f"slot_claimed_twice(slot {slot}: inputs {L(roles[slot])}, {L(i)})", excluded)
        roles[slot] = i
        placed_by_label[i] = slot

    all_slots = [int(ch["id"]) for ch in a_children] if slot_field == "id" else list(range(len(a_children)))
    free = [s for s in all_slots if s not in roles]
    eliminated: dict[int, int] = {}
    if len(unlabeled) == 1 and len(free) == 1:
        roles[free[0]] = unlabeled[0]
        eliminated[unlabeled[0]] = free[0]
        meta["placed_by_elimination"] = [[free[0], L(unlabeled[0])]]
    else:
        for i in unlabeled:
            excluded[i] = "unlabeled_unplaced"
    meta["excluded_inputs"] = [[L(i), excluded[i]] for i in sorted(excluded)]
    assert len(roles) + len(excluded) == n, (roles, excluded, n)
    return {"roles": roles, "anchor": anchor, "eliminated": eliminated, "placed_by_label": placed_by_label,
            "meta": meta, "unlabeled": unlabeled, "free": free}


def elimination_exclusion_reason(slot, check: dict) -> str | None:
    """None if ``check`` keeps the eliminated member, else the excluded_inputs reason (FD2D-ELIMCHK)."""
    v = check.get("verdict")
    if v == "verified":
        return None
    if v == "failed":
        return (f"eliminated_member_checksum_failed(slot {slot}: {check.get('failed')} of {check.get('checked')} "
                f"checked blocks it carries data for fail their block checksum)")
    return (f"eliminated_member_unverifiable(slot {slot}: {check.get('contributed')} blocks carry its data, "
            f"{check.get('checked')} checkable)")


def apply_elimination_check(meta: dict, slot, input_id, check: dict) -> bool:
    """Record the block-checksum check of the input placed by elimination; True = keep it placed.

    ``check`` carries at least ``verdict`` (verified | failed | unverifiable), ``contributed``,
    ``checked``, ``verified``, ``failed``. On anything but ``verified`` the input is moved from
    ``placed_by_elimination`` to ``excluded_inputs`` (the caller then reads without it, as absent).
    """
    reason = elimination_exclusion_reason(slot, check)
    keep = reason is None
    meta["elimination_check"] = dict(check, slot=slot, input=input_id, attempted=True,
                                      action="kept" if keep else "treated_absent")
    if not keep:
        meta["placed_by_elimination"] = [p for p in (meta.get("placed_by_elimination") or [])
                                         if list(p) != [slot, input_id]]
        ex = list(meta.get("excluded_inputs") or []) + [[input_id, reason]]
        meta["excluded_inputs"] = sorted(ex, key=lambda e: (str(type(e[0])), e[0]))
    return keep


def elimination_check_not_run(meta: dict, slot, input_id, why: str) -> None:
    """The reader did not run the check (switched off, or an older dissect.zfs tree): the placement stands,
    as before FD2D-ELIMCHK, and the row says so."""
    meta["elimination_check"] = {"attempted": False, "skip_reason": why, "slot": slot, "input": input_id,
                                 "action": "kept_unchecked"}
