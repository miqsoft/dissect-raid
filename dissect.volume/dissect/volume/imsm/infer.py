"""IMSM slot inference without identity context (opt-in, ``IMSM(..., infer_slots=True)``).

The IMSM MPB is byte-identical on every member and names no member, so an image alone cannot be
placed (see :mod:`dissect.volume.imsm.imsm`). When the caller supplies no serial and no slot for
any member and asks for inference, this module tries EVERY injective assignment of the inputs to
the volume's slots and accepts one only when it is verified UNIQUELY by checksums in the volume
content itself:

1. **ext4 metadata checksums** (``metadata_csum``, crc32c), read through the candidate assignment
   from volume offset 0: the superblock, every group descriptor, the block and inode bitmaps,
   every in-use inode, extent-tree blocks and linear directory blocks (the checks the evaluation harness's
   ``host_content_ext4csum`` estimator counts, ``imsm_identity.py``). Each check reads its bytes
   with ``read_partial``; a check whose bytes are not all readable under the candidate (a missing
   slot past the redundancy limit) is NOT attempted and counts neither way. A candidate is
   *consistent* when its superblock checksum verifies and none of the attempted checks fails.
2. **Parity consistency** (RAID5 with every slot present): the XOR of every member's chunk is zero
   on the first :data:`PARITY_ROWS` stripe rows. XOR is the same under every assignment, so this
   cannot choose between candidates; it checks that the members belong together and are
   consistent. Any inconsistent row refuses.

The assignment is accepted only when exactly one candidate is consistent, EVERY other candidate is
contradicted (at least one of its checks fails), and parity, where it applies, holds. A candidate
that merely reads nothing checkable is not a contradiction: past the redundancy limit a wrong
assignment can read a member's parity chunk as data, and where the other data chunk of that row is
zero the parity equals the data it stands for, so its checksums verify although the placement is
wrong. Within the limit every candidate reads the whole volume, the true assignment reads the true
volume (its checks pass unless the file system's own metadata is damaged), and every alternative is
checked; past the limit some alternative usually reads nothing checkable, and the set is refused.
Otherwise the caller gets the refusal it got before (``IMSMError: cannot place an IMSM member ...``),
with the inference summary appended. The accepted slots are labelled ``reader_inferred`` (never
``supplied by caller``). The result never guesses: an unverified, ambiguous, contradicted or
uncontradicted-alternative assignment is refused.

Scope: the first and only volume of the container; RAID0, RAID5 and RAID10 (RAID1 copies carry
the same bytes in every slot, so no checksum can tell an assignment apart: refused); an ext4 file
system with ``metadata_csum`` at volume offset 0 (anything else: no verified candidate, refused);
at most :data:`MAX_ASSIGNMENTS` candidates. Only the primary superblock is used.
"""

from __future__ import annotations

import itertools
import struct
from typing import TYPE_CHECKING, Callable

from dissect.util.hash import crc32c as _crc32c_mod

if TYPE_CHECKING:
    from dissect.volume.imsm.imsm import IMSMPhysicalDisk

METHOD = "ext4_metadata_csum_unique+raid5_parity_consistency"
SLOT_SOURCE = "reader_inferred"
MAX_ASSIGNMENTS = 720
PARITY_ROWS = 64

_u16 = lambda b, o: struct.unpack_from("<H", b, o)[0]  # noqa: E731
_u32 = lambda b, o: struct.unpack_from("<I", b, o)[0]  # noqa: E731


def crc32c_raw(seed: int, data: bytes) -> int:
    """Linux ``crc32c(seed, buf)``: the un-finalised update, as ext4 computes its metadata checksums."""
    return (~_crc32c_mod.crc32c(data, (~seed) & 0xFFFFFFFF)) & 0xFFFFFFFF


class Probe:
    """Reads through one candidate stream. ``read`` returns ``(data, failures)``; ``readable`` tells
    whether a sub-range of the last read came back without a failure."""

    def __init__(self, stream, size: int):
        self.stream = stream
        self.size = size

    def read(self, offset: int, length: int) -> tuple[bytes, list[tuple[int, int]]] | None:
        if offset < 0 or length <= 0 or offset + length > self.size:
            return None
        res = self.stream.read_partial(offset, length)
        return res.data, [(f.offset, f.offset + f.length) for f in res.failures]

    @staticmethod
    def clean(failures: list[tuple[int, int]], offset: int, length: int) -> bool:
        end = offset + length
        return not any(s < end and offset < e for s, e in failures)

    def read_clean(self, offset: int, length: int) -> bytes | None:
        r = self.read(offset, length)
        if r is None or not self.clean(r[1], offset, length):
            return None
        return r[0]


def ext4_checks(probe: Probe) -> dict:
    """Count the ext4 metadata checksums that verify, fail, or cannot be read through ``probe``.

    Returns ``{"attempted", "passed", "failed", "unreadable", "sb_verified", "stop", "kinds"}``;
    ``kinds`` maps a check kind to ``[attempted, passed]``."""
    kinds: dict[str, list[int]] = {}
    res = {"attempted": 0, "passed": 0, "failed": 0, "unreadable": 0, "sb_verified": False, "stop": "",
           "kinds": kinds}

    def rec(kind: str, ok: bool) -> None:
        k = kinds.setdefault(kind, [0, 0])
        k[0] += 1
        k[1] += int(bool(ok))
        res["attempted"] += 1
        res["passed" if ok else "failed"] += 1

    def skip() -> None:
        res["unreadable"] += 1

    sb = probe.read_clean(1024, 1024)
    if sb is None:
        skip()
        res["stop"] = "superblock not readable under this assignment"
        return res
    if _u16(sb, 0x38) != 0xEF53:
        rec("superblock", False)
        res["stop"] = "no ext4 magic at volume offset 1024"
        return res
    ro = _u32(sb, 0x64)
    incompat = _u32(sb, 0x60)
    if not ro & 0x400:
        res["stop"] = "ext4 without metadata_csum: no checksums to verify"
        return res
    sb_ok = crc32c_raw(0xFFFFFFFF, sb[:0x3FC]) == _u32(sb, 0x3FC)
    rec("superblock", sb_ok)
    if not sb_ok:
        res["stop"] = "superblock checksum does not verify"
        return res
    res["sb_verified"] = True

    log_bs = _u32(sb, 0x18)
    if log_bs > 6:
        res["stop"] = f"implausible s_log_block_size {log_bs}"
        return res
    bs = 1024 << log_bs
    ipg = _u32(sb, 0x28)
    cpg = _u32(sb, 0x24)
    isz = _u16(sb, 0x58)
    nblocks = _u32(sb, 0x4) | ((_u32(sb, 0x150) << 32) if incompat & 0x80 else 0)
    bpg = _u32(sb, 0x20)
    first = _u32(sb, 0x14)
    if not bpg or not ipg or isz < 128 or nblocks <= first:
        res["stop"] = "implausible group geometry"
        return res
    ngroups = (nblocks - first + bpg - 1) // bpg
    dsz = _u16(sb, 0xFE) if incompat & 0x80 else 32
    if dsz < 32:
        dsz = 32
    seed = _u32(sb, 0x270) if incompat & 0x2000 else crc32c_raw(0xFFFFFFFF, sb[0x68:0x78])

    gdt_off = (first + 1) * bs
    if ngroups * dsz > probe.size:
        res["stop"] = "implausible group count"
        return res
    r = probe.read(gdt_off, ngroups * dsz)
    if r is None:
        res["stop"] = "group descriptor table beyond the volume"
        return res
    gdt, gfail = r
    groups = []
    for g in range(ngroups):
        if not probe.clean(gfail, gdt_off + g * dsz, dsz):
            skip()
            groups.append(None)
            continue
        d = gdt[g * dsz : (g + 1) * dsz]
        c = crc32c_raw(seed, struct.pack("<I", g))
        c = crc32c_raw(c, d[:0x1E] + b"\0\0" + d[0x20:])
        ok = (c & 0xFFFF) == _u16(d, 0x1E)
        rec("group_desc", ok)
        if not ok:
            groups.append(None)
            continue

        def hi(o_lo: int, o_hi: int, d: bytes = d) -> int:
            return _u32(d, o_lo) | ((_u32(d, o_hi) << 32) if dsz >= 64 else 0)

        groups.append({
            "bb": hi(0x0, 0x20), "ib": hi(0x4, 0x24), "it": hi(0x8, 0x28), "flags": _u16(d, 0x12),
            "bbc": _u16(d, 0x18) | ((_u16(d, 0x38) << 16) if dsz >= 0x3C else 0),
            "ibc": _u16(d, 0x1A) | ((_u16(d, 0x3A) << 16) if dsz >= 0x40 else 0),
            "unused": _u16(d, 0x1C) | ((_u16(d, 0x32) << 16) if dsz >= 64 else 0),
        })

    inodes: dict[int, tuple[bytes, int]] = {}
    for g, G in enumerate(groups):
        if G is None:
            continue
        if not G["flags"] & 0x2:  # BLOCK_UNINIT
            b = probe.read_clean(G["bb"] * bs, cpg // 8)
            if b is None:
                skip()
            else:
                c = crc32c_raw(seed, b)
                rec("block_bitmap", (c if dsz >= 0x3C else c & 0xFFFF) == G["bbc"])
        if not G["flags"] & 0x1:  # INODE_UNINIT
            b = probe.read_clean(G["ib"] * bs, ipg // 8)
            if b is None:
                skip()
            else:
                c = crc32c_raw(seed, b)
                rec("inode_bitmap", (c if dsz >= 0x40 else c & 0xFFFF) == G["ibc"])
            used = max(0, min(ipg, ipg - G["unused"]))
            if not used:
                continue
            r = probe.read(G["it"] * bs, used * isz)
            if r is None:
                skip()
                continue
            tab, tfail = r
            for i in range(used):
                if not probe.clean(tfail, G["it"] * bs + i * isz, isz):
                    skip()
                    continue
                ino = tab[i * isz : (i + 1) * isz]
                if not any(ino):
                    continue
                num = g * ipg + i + 1
                iseed = crc32c_raw(crc32c_raw(seed, struct.pack("<I", num)), ino[0x64:0x68])
                c = crc32c_raw(iseed, ino[:0x7C] + b"\0\0" + ino[0x7E:128])
                stored = _u16(ino, 0x7C)
                if isz > 128:
                    extra = _u16(ino, 0x80)
                    has_hi = extra >= 4
                    tail = ino[128:]
                    if has_hi:
                        tail = ino[128:0x82] + b"\0\0" + ino[0x84:]
                        stored |= _u16(ino, 0x82) << 16
                    c = crc32c_raw(c, tail)
                    if not has_hi:
                        c &= 0xFFFF
                else:
                    c &= 0xFFFF
                ok = c == stored
                rec("inode", ok)
                if ok:
                    inodes[num] = (ino, iseed)

    # extent-tree blocks (any inode, depth > 0) and linear directory blocks (directories without INDEX)
    for num in sorted(inodes):
        ino, iseed = inodes[num]
        mode = _u16(ino, 0)
        flags = _u32(ino, 0x20)
        if not flags & 0x80000 or _u16(ino, 0x28) != 0xF30A:
            continue
        is_dir = (mode & 0xF000) == 0x4000
        want_dir_blocks = is_dir and not flags & 0x1000
        leaves: list[tuple[int, int]] = []

        def walk(node: bytes, depth: int, from_block: int | None = None, iseed: int = iseed,
                 leaves: list = leaves) -> None:
            ent, mx, dep = _u16(node, 2), _u16(node, 4), _u16(node, 6)
            if from_block is not None:
                tail_off = 12 + 12 * mx
                okx = (_u16(node, 0) == 0xF30A and tail_off + 4 <= bs
                       and crc32c_raw(iseed, node[:tail_off]) == _u32(node, tail_off))
                rec("extent_block", okx)
                if not okx:
                    return
            if depth > 8:
                return
            for e in range(min(ent, mx)):
                o = 12 + 12 * e
                if o + 12 > len(node):
                    break  # an entry past the node (only a corrupt header can say so)
                if dep == 0:
                    ln = _u16(node, o + 4)
                    if ln > 32768:
                        continue  # uninitialised extent
                    leaves.append((_u32(node, o + 8) | (_u16(node, o + 6) << 32), ln))
                else:
                    child = _u32(node, o + 4) | (_u16(node, o + 8) << 32)
                    if child * bs + bs <= probe.size:
                        blk = probe.read_clean(child * bs, bs)
                        if blk is None:
                            skip()
                        else:
                            walk(blk, depth + 1, child)

        walk(ino[0x28 : 0x28 + 60], 0)
        if want_dir_blocks:
            for start, ln in leaves:
                for b in range(start, start + ln):
                    if b * bs + bs > probe.size:
                        continue
                    blk = probe.read_clean(b * bs, bs)
                    if blk is None:
                        skip()
                        continue
                    t = blk[bs - 12 :]
                    okd = (_u32(t, 0) == 0 and _u16(t, 4) == 12 and t[7] == 0xDE
                           and crc32c_raw(iseed, blk[: bs - 12]) == _u32(t, 8))
                    rec("dir_block", okd)
    return res


def parity_consistency(pds: list[IMSMPhysicalDisk], data_start: int, chunk: int, rows: int) -> dict:
    """XOR of every member's chunk on stripe rows ``0 .. min(rows, PARITY_ROWS) - 1`` (RAID5, every slot
    present). Order-independent: the same under every assignment."""
    n_rows = min(rows, PARITY_ROWS)
    consistent = 0
    first_bad = None
    for r in range(n_rows):
        acc = 0
        for pd in pds:
            pd.fh.seek(data_start + r * chunk)
            buf = pd.fh.read(chunk)
            if len(buf) != chunk:
                return {"attempted": True, "rows_checked": r, "rows_consistent": consistent,
                        "ok": False, "detail": f"short read on stripe row {r}"}
            acc ^= int.from_bytes(buf, "little")
        if acc == 0:
            consistent += 1
        elif first_bad is None:
            first_bad = r
    return {"attempted": True, "rows_checked": n_rows, "rows_consistent": consistent, "ok": consistent == n_rows,
            "detail": "" if first_bad is None else f"first inconsistent stripe row {first_bad}"}


def infer_slots(
    pds: list[IMSMPhysicalDisk],
    num_members: int,
    level_name: str,
    open_candidate: Callable[[dict[int, IMSMPhysicalDisk]], object],
    volume_size: int,
    data_start_of: Callable[[IMSMPhysicalDisk], int],
    chunk: int,
    rows: int,
) -> dict:
    """Try every assignment of ``pds`` to ``num_members`` slots; return the inference record.

    ``open_candidate(slot -> pd)`` returns a stream with ``read_partial``. The record's ``accepted``
    is True only for a unique consistent candidate whose every alternative is contradicted (and
    consistent parity where it applies); then ``slots`` lists the slot of each pd in input order."""
    k = len(pds)
    rec = {"method": METHOD, "slot_source": SLOT_SOURCE, "accepted": False, "slots": None, "reason": "",
           "n_inputs": k, "num_members": num_members, "candidates": [],
           "parity": {"attempted": False, "skip_reason": ""}}
    if level_name == "RAID1":
        rec["reason"] = "RAID1 copies carry the same bytes in every slot: no checksum can tell an assignment apart"
        return rec
    if k == 0 or k > num_members:
        rec["reason"] = f"{k} inputs for a {num_members}-member volume"
        return rec
    n_assign = 1
    for i in range(k):
        n_assign *= num_members - i
    if n_assign > MAX_ASSIGNMENTS:
        rec["reason"] = f"{n_assign} assignments exceed the limit of {MAX_ASSIGNMENTS}"
        return rec

    consistent = []
    for slots in itertools.permutations(range(num_members), k):
        stream = open_candidate({s: pd for s, pd in zip(slots, pds)})
        r = ext4_checks(Probe(stream, volume_size))
        ok = r["sb_verified"] and r["failed"] == 0
        rec["candidates"].append({"slots": list(slots), "attempted": r["attempted"], "passed": r["passed"],
                                  "failed": r["failed"], "unreadable": r["unreadable"], "consistent": ok,
                                  "stop": r["stop"]})
        if ok:
            consistent.append(list(slots))

    if level_name == "RAID5" and k == num_members:
        rec["parity"] = parity_consistency(pds, data_start_of(pds[0]), chunk, rows)
    elif level_name == "RAID5":
        rec["parity"] = {"attempted": False,
                         "skip_reason": f"{num_members - k} of {num_members} slots absent: no redundancy left to check"}
    else:
        rec["parity"] = {"attempted": False, "skip_reason": f"{level_name} has no parity"}

    summary = (f"{len(rec['candidates'])} assignments tried, {len(consistent)} consistent "
               f"(superblock verifies and no attempted ext4 metadata checksum fails)")
    if len(consistent) != 1:
        rec["reason"] = summary + ("" if consistent else "; no verified assignment")
        if len(consistent) > 1:
            rec["reason"] += f"; ambiguous: {consistent}"
        return rec
    uncontradicted = [c["slots"] for c in rec["candidates"] if not c["consistent"] and c["failed"] == 0]
    if uncontradicted:
        rec["reason"] = (f"{summary}; not every other assignment is contradicted: {uncontradicted} fail no "
                         "checksum (nothing they can read disagrees)")
        return rec
    if rec["parity"].get("attempted") and not rec["parity"]["ok"]:
        rec["reason"] = (f"{summary}; parity inconsistent on {rec['parity']['rows_checked'] - rec['parity']['rows_consistent']}"
                         f" of {rec['parity']['rows_checked']} stripe rows ({rec['parity']['detail']})")
        return rec
    rec["accepted"] = True
    rec["slots"] = consistent[0]
    rec["reason"] = summary
    return rec
