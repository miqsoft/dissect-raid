#!/usr/bin/env python3
"""Subprocess shim (E3b): the E3 ZFS survivor-set reader, plus two capabilities the E3 zero on the
8-wide RAID-Z2 past tolerance was missing.

Runs in a dissect.zfs venv with PYTHONPATH = the fork worktree of `feat/E3b-raidz-wide-past-limit`
(which adds raidz.read_row_ditto on top of the e4713e1 base E3 used). raidcorpusgen never imports
dissect; the orchestrator is experiments/large_array_zfs_wide_fix.py.

THIS IS THE ESTIMATOR, with exactly the E3 shim's inputs: the paths of the member images that
survived, and nothing else. No member count, no ashift, no block map, no zdb, no file list, no
sizes, no ground truth, no object numbers. Every open is "rb".

WHAT IS ADDED (each is opt-out by flag, so the E3 behaviour stays reproducible from this shim):

1. DITTO-COPY UNION (--no-ditto-union to disable). E3's `SurvivorReader.read()`
   (_shim_zfs_survivor_walk.py, the per-DVA loop) judges each ditto copy of a block on its own:
   a copy whose row has more than nparity columns on missing members is skipped, and when every
   copy is skipped the block is refused. On an 8-wide RAID-Z2 with 3 members gone every copy of a
   block >= 6 sectors is 3 columns short, so every such block is refused -- including the
   filesystem objset's meta-dnode L1 on the path to every file. But the copies are ONE codeword
   at different rotations; this shim, when the per-copy read fails, calls the fork's
   `raidz.read_row_ditto` over all copies' column maps and accepts the result only if the block's
   own fletcher4 matches (then decompresses, as E3 does).

2. NAME-FREE FILE ENUMERATION (--no-orphans to disable). E3 reaches files only through the
   directory tree (object directory -> DSL dir -> dataset -> master node -> ROOT -> ZAPs). When a
   hop on that tree is unreadable while the dnode array is not, the files are still there. This
   shim additionally scans the dataset's dnode array for plain-file dnodes that the named walk did
   not reach and reads them as `<orphan>/ds<dsobj>/obj<N>`; if the named walk stops before the
   dataset, it finds DSL datasets by scanning the MOS dnode array (bonustype DSL_DATASET) and
   follows each one's ds_bp to a ZPL objset. Object numbers are the reader's own; the SCORER maps
   (dsobj, object) to a path through the validated all-members run, after the estimate is frozen.

Everything else -- output layout (--out-data blob, --out-meta), --column-partial, --block-map,
route names -- is the E3 shim's, so the E3 module's scoring applies unchanged.
"""
from __future__ import annotations

import argparse
import json
import os
import struct
import sys
import time
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import _shim_zfs_survivor_walk as zw  # noqa: E402
from dissect.util.stream import RelativeStream  # noqa: E402
from dissect.zfs import blockptr as zbp  # noqa: E402
from dissect.zfs import label as zfs_label  # noqa: E402
from dissect.zfs import raidz as zraidz  # noqa: E402
from dissect.zfs.blockptr import BlockPointer  # noqa: E402
from dissect.zfs.c_zfs import c_zfs  # noqa: E402
from dissect.zfs.uberblock import iter_uberblocks, read_uberblock_ring  # noqa: E402

from _shim_zfs_identity import apply_elimination_check, elimination_check_not_run  # noqa: E402
from _shim_e4_zfs_parse import file_size_from_bonus  # noqa: E402

DMU_OT_PLAIN_FILE_CONTENTS = 19
DMU_OT_DSL_DATASET = 16
DMU_OST_ZFS = 2
OBJSET_TYPE_OFFSET = 704  # objset_phys_t: meta dnode (512) + zil header (192) -> os_type


class DittoReader(zw.SurvivorReader):
    """E3's SurvivorReader (+ E3's metadata cache), with the ditto-copy union as a fallback."""

    def __init__(self, *a, union: bool = True, **kw):
        super().__init__(*a, **kw)
        self.union = union
        self._cache: dict = {}
        self.cache_hits = 0
        self.union_rescues: dict = {}  # "L<level>/type<type>" -> count
        #: union could not be decoded (read_row_ditto raised: > nparity symbols unknown in every copy, or
        #: shapes differ). Checksum rejections are counted SEPARATELY below, never folded in here.
        self.union_failed: dict = {}
        #: union decoded, but its fletcher4 did not match the blkptr's (or the blkptr carries no
        #: fletcher4 to check against): REJECTED, the block stays refused.
        self.union_checksum_rejected: dict = {}
        self.union_decompress_failed: dict = {}
        self.first_rescue: dict | None = None

    def read(self, bp):
        if bp.embedded or bp.is_hole or (bp.level == 0 and bp.type == DMU_OT_PLAIN_FILE_CONTENTS):
            return self._read(bp)
        key = bp.words
        hit = self._cache.get(key)
        if hit is not None:
            self.cache_hits += 1
            return hit
        res = self._read(bp)
        self._cache[key] = res
        return res

    def _read(self, bp):
        res = zw.SurvivorReader.read(self, bp)
        if res.data is not None or not self.union or bp.embedded or bp.is_hole or len(bp.dvas) < 2:
            return res
        kind = f"L{bp.level}/type{bp.type}"
        rmaps = [bp.columns(d, self.ashift, self.dcols, self.nparity) for d in bp.dvas]
        children = {i: zw._VdevFile(fh, base + c_zfs.VDEV_LABEL_START_SIZE) for i, (base, fh) in self.handles.items()}
        try:
            srcs = zraidz.ditto_symbol_sources(rmaps, children)
            raw = zraidz.read_row_ditto(rmaps, children)[: bp.psize]
        except zraidz.RAIDZError as e:
            self.union_failed[kind] = self.union_failed.get(kind, 0) + 1
            res.reason = f"{res.reason} || ditto union over {len(bp.dvas)} copies: {e}"
            return res
        unknown = [m for m, s in enumerate(srcs) if s is None]
        if bp.checksum != zw.ZIO_CHECKSUM_FLETCHER_4 or bp.cksum is None or zw.fletcher4(raw) != bp.cksum:
            self.union_checksum_rejected[kind] = self.union_checksum_rejected.get(kind, 0) + 1
            res.reason = (f"{res.reason} || ditto union over {len(bp.dvas)} copies decoded but its fletcher4 "
                          "does NOT match the blkptr's -- REJECTED")
            return res
        try:
            data = zw.decompress(bp, raw)
        except (ValueError, NotImplementedError, struct.error) as e:
            self.union_decompress_failed[kind] = self.union_decompress_failed.get(kind, 0) + 1
            res.reason = f"{res.reason} || ditto union passed its checksum but did not decompress: {e}"
            return res
        self.union_rescues[kind] = self.union_rescues.get(kind, 0) + 1
        if self.first_rescue is None:
            self.first_rescue = {"block": kind, "lsize": bp.lsize, "psize": bp.psize, "ndva": len(bp.dvas),
                                 "unknown_symbols": unknown, "per_copy_refusal": (res.reason or "")[:600]}
        via = (f"ditto_union(copies={len(bp.dvas)},unknown_symbols={unknown},"
               f"sources={[s[0] if s else None for s in srcs]})")
        return zw.ReadResult(data=data, dva_index=None, read_via=via, checksum_ok=True, per_dva=res.per_dva)


class ElimEvidenceReader(DittoReader):
    """FD2D-ELIMCHK: DittoReader that also checks the member placed BY ELIMINATION (devidx ``elim_dev``).

    Every distinct block pointer the walk reads is inspected once, BEFORE the normal read: for each ditto
    copy whose data columns include ``elim_dev`` (with a non-empty column), and whose data columns are all
    held, the data columns are read literally and compared with the block pointer's fletcher4. A block is
    ``contributed`` if any copy carries data on ``elim_dev``; ``checked`` if at least one such copy was
    literally readable with a fletcher4 to compare; ``failed`` if any checked copy mismatches, else
    ``verified``. Reads only; what the walk returns is DittoReader's, unchanged.
    """

    def __init__(self, *a, elim_dev: int, **kw):
        super().__init__(*a, **kw)
        self.elim_dev = elim_dev
        self._seen: set = set()
        self.n_blocks = self.contributed = self.checked = self.verified = self.failed = 0
        self.failed_blocks: list[str] = []

    def read(self, bp):
        self._observe(bp)
        return super().read(bp)

    def _observe(self, bp) -> None:
        if bp.embedded or bp.is_hole or bp.words in self._seen:
            return
        self._seen.add(bp.words)
        self.n_blocks += 1
        carries = checkable = bad = False
        for dva in bp.dvas:
            dcols = bp.columns(dva, self.ashift, self.dcols, self.nparity).data_columns
            if not any(c.devidx == self.elim_dev and c.size > 0 for c in dcols):
                continue
            carries = True
            if bp.checksum != zw.ZIO_CHECKSUM_FLETCHER_4 or bp.cksum is None:
                continue
            if not all(c.devidx in self.allowed for c in dcols):
                continue
            raw = b"".join(self._read_column(c) for c in dcols)[: bp.psize]
            checkable = True
            if zw.fletcher4(raw) != bp.cksum:
                bad = True
        if not carries:
            return
        self.contributed += 1
        if not checkable:
            return
        self.checked += 1
        if bad:
            self.failed += 1
            if len(self.failed_blocks) < 64:
                self.failed_blocks.append(f"L{bp.level}/type{bp.type}@dva0=0x{bp.dvas[0].offset:x}")
        else:
            self.verified += 1

    def evidence(self) -> dict:
        verdict = "failed" if self.failed else "verified" if self.verified else "unverifiable"
        return {"child": self.elim_dev, "n_blocks": self.n_blocks, "contributed": self.contributed,
                "checked": self.checked, "verified": self.verified, "failed": self.failed,
                "unchecked": self.contributed - self.checked, "verdict": verdict,
                "failed_blocks_first": self.failed_blocks,
                "checksum_source": "the block pointers' fletcher4, as the walk reads them (no oracle input)"}


def open_filesystem_h(ub, reader):
    """zw.open_filesystem, also returning the head dataset's MOS object number (for the orphans'
    dsobj). Same hops, same reasons."""
    root = BlockPointer.parse(ub.raw[zw.UB_ROOTBP_OFFSET: zw.UB_ROOTBP_OFFSET + zw.BLKPTR_SIZE])
    res = reader.read(root)
    if res.data is None:
        return None, None, f"MOS root block unreadable: {res.reason}", None, None
    mos = zw.parse_dnode(res.data, 0)
    obj_dir, d = zw.get_object(mos, zw.MOS_OBJECT_DIRECTORY, reader)
    if obj_dir is None or obj_dir.nblkptr == 0:
        return None, None, f"MOS object directory unreadable: {d}", None, mos
    ents, z = zw.read_zap(obj_dir, reader)
    if not ents or "root_dataset" not in ents:
        return None, None, f"MOS object directory has no root_dataset: {z}", None, mos
    dsl_dir, d = zw.get_object(mos, ents["root_dataset"], reader)
    if dsl_dir is None or len(dsl_dir.bonus) < zw.DSL_DIR_HEAD_DATASET_OBJ + 8:
        return None, None, f"DSL directory unreadable: {d}", None, mos
    head = struct.unpack_from("<Q", dsl_dir.bonus, zw.DSL_DIR_HEAD_DATASET_OBJ)[0]
    ds, d = zw.get_object(mos, head, reader)
    if ds is None or len(ds.bonus) < zw.DSL_DATASET_BP + zw.BLKPTR_SIZE:
        return None, None, f"head dataset {head} unreadable: {d}", head, mos
    fs = reader.read(BlockPointer.parse(ds.bonus[zw.DSL_DATASET_BP: zw.DSL_DATASET_BP + zw.BLKPTR_SIZE]))
    if fs.data is None:
        return None, None, f"filesystem objset unreadable: {fs.reason}", head, mos
    fs_meta = zw.parse_dnode(fs.data, 0)
    master, d = zw.get_object(fs_meta, zw.ZPL_MASTER_NODE, reader)
    if master is None or master.nblkptr == 0:
        return fs_meta, None, f"ZPL master node unreadable: {d}", head, mos
    ment, z = zw.read_zap(master, reader)
    if not ment or "ROOT" not in ment:
        return fs_meta, None, f"ZPL master node has no ROOT: {z}", head, mos
    return fs_meta, ment["ROOT"], "", head, mos


def scan_plain_files(fs_meta, reader, skip: set):
    """(objnum, dnode) of every plain-file dnode in the objset's dnode array that is readable and
    not in `skip`; plus the count of dnode blocks that could not be read."""
    per_blk = fs_meta.datablksz // zw.DNODE_SIZE
    out, bad = [], 0
    for blkid, bp, _reason in zw.iter_l0_blkptrs(fs_meta, reader):
        if bp is None:
            bad += 1
            continue
        if bp.is_hole and not bp.embedded:
            continue
        r = reader.read(bp)
        if r.data is None:
            bad += 1
            continue
        for s in range(len(r.data) // zw.DNODE_SIZE):
            obj = blkid * per_blk + s
            if obj in skip or obj == 0:
                continue
            try:
                dn = zw.parse_dnode(r.data, s * zw.DNODE_SIZE)
            except Exception:  # noqa: BLE001
                continue
            if dn.type == DMU_OT_PLAIN_FILE_CONTENTS and dn.nblkptr:
                out.append((obj, dn))
    return out, bad


def scan_mos_datasets(mos, reader):
    """[(dsobj, fs_meta)] for every DSL dataset in the MOS dnode array whose ds_bp leads to a
    readable ZPL objset -- the route that does not need the MOS object directory."""
    per_blk = mos.datablksz // zw.DNODE_SIZE
    found = []
    for blkid, bp, _reason in zw.iter_l0_blkptrs(mos, reader):
        if bp is None or (bp.is_hole and not bp.embedded):
            continue
        r = reader.read(bp)
        if r.data is None:
            continue
        for s in range(len(r.data) // zw.DNODE_SIZE):
            try:
                dn = zw.parse_dnode(r.data, s * zw.DNODE_SIZE)
            except Exception:  # noqa: BLE001
                continue
            if dn.bonustype != DMU_OT_DSL_DATASET or len(dn.bonus) < zw.DSL_DATASET_BP + zw.BLKPTR_SIZE:
                continue
            dsbp = BlockPointer.parse(dn.bonus[zw.DSL_DATASET_BP: zw.DSL_DATASET_BP + zw.BLKPTR_SIZE])
            if dsbp.is_hole and not dsbp.embedded:
                continue
            fs = reader.read(dsbp)
            if fs.data is None or len(fs.data) < OBJSET_TYPE_OFFSET + 8:
                continue
            if struct.unpack_from("<Q", fs.data, OBJSET_TYPE_OFFSET)[0] != DMU_OST_ZFS:
                continue
            found.append((blkid * per_blk + s, zw.parse_dnode(fs.data, 0)))
    return found


def _route(read_via: str) -> str:
    if read_via.startswith("parity_mirror"):
        return "parity_mirror"
    if read_via.startswith("pq_reconstructed"):
        return "pq_reconstructed"
    if read_via.startswith("ditto_union"):
        return "ditto_union"
    return read_via or "unknown"


def read_file(out, pos, path, objnum, fdn, reader, geo, args, dsobj, orphan):
    n_blocks = fdn.maxblkid + 1
    bs = fdn.datablksz
    rec = {"path": path, "object": objnum, "dsobj": dsobj, "orphan": orphan, "datablksz": bs, "n_l0": n_blocks,
           "nlevels": fdn.nlevels, "blob_offset": pos, "failed": [], "routes": {}}
    survpad = zw.survpad_on() and getattr(reader, "elim_dev", None) is None
    if survpad:
        size, rec["size_source"] = file_size_from_bonus(fdn)
    # FD2F-PERPOS (fd2f trees only): a refused uncompressed L0 block is returned per position in the primary output:
    # its bytes go to the blob, its unrecoverable ranges to rec["gaps"] ([file offset, length, reason]), its rebuilt
    # ranges to rec["rebuilt"] ([file offset, length]); it is not listed in rec["failed"]. The file size from the
    # dnode bonus is recorded (rec["size"], None if unparsed) so the output can be read without the scorer's size.
    perpos = survpad and zw.perpos_on()
    if perpos:
        rec.update(size=size, gaps=[], rebuilt=[])
    if args.block_map:
        rec["block_map"] = []
    for blkid, bp, reason in zw.iter_l0_blkptrs(fdn, reader):
        if blkid >= n_blocks:
            break
        if bp is None:
            rec["failed"].append([blkid, "address: " + reason[:240]])
            rec["routes"]["address_unreadable"] = rec["routes"].get("address_unreadable", 0) + 1
            continue
        if bp.is_hole and not bp.embedded:
            rec["routes"]["hole"] = rec["routes"].get("hole", 0) + 1
            continue
        if args.block_map and not bp.embedded and bp.dvas:
            rmap = bp.columns(bp.dvas[0], geo["ashift"], geo["dcols"], geo["nparity"])
            rec["block_map"].append([blkid, bp.lsize, bp.psize, [c.devidx for c in rmap.data_columns],
                                     [c.devidx for c in rmap.parity_columns], len(bp.dvas),
                                     [c.size for c in rmap.data_columns], bp.compress_name])
        res = reader.read(bp)
        if res.data is None and survpad:
            pdata, note = zw.eof_padding_read(reader, bp, blkid, bs, size, geo)
            if pdata is not None:
                rec["routes"]["eof_known_zero"] = rec["routes"].get("eof_known_zero", 0) + 1
                data = pdata[:bs]
                if data.count(0) != len(data):
                    out.seek(pos + blkid * bs)
                    out.write(data)
                continue
            if note:
                rec.setdefault("eof_known_zero_not_served", []).append([blkid, note])
        if res.data is None and perpos:
            pdata, gaps, rebuilt, note = zw.per_position_read(reader, bp, blkid, bs, size, geo)
            if pdata is not None:
                rec["routes"]["per_position"] = rec["routes"].get("per_position", 0) + 1
                if pdata.count(0) != len(pdata):
                    out.seek(pos + blkid * bs)
                    out.write(pdata)
                a0 = blkid * bs
                n = len(pdata)
                rec["gaps"] += [[a0 + o, ln, "data: " + w[:200]] for o, ln, w in gaps]
                if n < bs:  # past the block's psize inside the datablksz span: nothing was returned there
                    rec["gaps"].append([a0 + n, bs - n, "data: past the block's psize"])
                rec["rebuilt"] += [[a0 + o, ln] for o, ln in rebuilt]
                rec.setdefault("per_position", []).append([blkid, note])
                continue
            if note:
                rec.setdefault("per_position_not_served", []).append([blkid, note])
        if res.data is None:
            rec["failed"].append([blkid, "data: " + (res.reason or "")[:240]])
            rec["routes"]["unrecovered"] = rec["routes"].get("unrecovered", 0) + 1
            if args.column_partial and not bp.embedded and bp.dvas and bp.psize == bp.lsize \
                    and bp.compress in (zw.ZIO_COMPRESS_OFF,) and len(bp.dvas) == 1:
                # E3's column-granular partial (opt-in, UNVERIFIED), unchanged.
                rmap = bp.columns(bp.dvas[0], geo["ashift"], geo["dcols"], geo["nparity"])
                off = 0
                held_b = 0
                missing = []
                for c in rmap.data_columns:
                    a, b = off, min(off + c.size, bp.lsize, bs)
                    if a < b:
                        if c.devidx in reader.allowed:
                            raw = reader._read_column(c)[: b - a]
                            if raw.count(0) != len(raw):
                                out.seek(pos + blkid * bs + a)
                                out.write(raw)
                            held_b += b - a
                        else:
                            missing.append([a, b])
                    off += c.size
                rec.setdefault("column_partial", []).append([blkid, held_b, missing])
                rec["routes"]["column_partial_unverified"] = rec["routes"].get("column_partial_unverified", 0) + 1
            continue
        r = "embedded" if bp.embedded else _route(res.read_via)
        if not bp.embedded and res.checksum_ok is not True:
            r += "_checksum_not_verified"
        rec["routes"][r] = rec["routes"].get(r, 0) + 1
        data = res.data[:bs]
        if data.count(0) != len(data):
            out.seek(pos + blkid * bs)
            out.write(data)
    return rec, pos + n_blocks * bs


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--disk", action="append", required=True, help="survivor member image (repeat)")
    ap.add_argument("--out-data", required=True)
    ap.add_argument("--out-meta", required=True)
    ap.add_argument("--configuration", default=None,
                    help="V7-MIX: configuration ID zfs:<pool_guid>/<top_guid> to select when the "
                         "--disk images hold more than one")
    ap.add_argument("--column-partial", action="store_true")
    ap.add_argument("--block-map", action="store_true")
    ap.add_argument("--no-ditto-union", action="store_true")
    ap.add_argument("--no-orphans", action="store_true")
    ap.add_argument("--no-elimination-check", action="store_true",
                    help="FD2D-ELIMCHK off: keep a member placed by elimination without checking it against the "
                         "block pointers' checksums (the int/fd2 behaviour)")
    args = ap.parse_args(argv)
    t0 = time.time()
    disks = [Path(d) for d in args.disk]
    meta: dict = {
        "inputs": [str(d) for d in disks],
        "imports": {m.__name__: m.__file__ for m in (zw.raidz, zbp, zfs_label, zraidz)},
        "ditto_union": not args.no_ditto_union, "orphans": not args.no_orphans,
    }
    mix: dict = {}  # V7-MIX §Meta keys, filled by _tolerant_roles
    try:
        roles, geo, entries, prov = zw._tolerant_roles(disks, args.configuration, mix)
    except Exception as e:  # noqa: BLE001
        mix_refusal = isinstance(e, zw.ZfsMemberSetError)
        meta.update(e.meta if mix_refusal else {k: v for k, v in zw.null_mix_meta().items() if k != "refused"})
        meta.update(refused=True, refusal_stage="vdev_label_roles", error=f"{type(e).__name__}: {e}")
        Path(args.out_meta).write_text(json.dumps(meta))
        return zw.REFUSAL_EXIT if mix_refusal else 0
    meta.update(refused=False, geometry=geo, roles={str(k): str(v) for k, v in roles.items()}, provenance=prov)
    meta.update(mix)
    elim = mix.get("placed_by_elimination") or []
    if not elim or not zw.fixarm_on():  # FD2-FIXARM: the elimination check runs on fd2d trees only
        return _walk(roles, geo, entries, args, args.out_data, meta, t0)
    # FD2D-ELIMCHK: a member placed by elimination is a guess. Pass 1 walks with it and checks every block it
    # carries data for against the block pointer's fletcher4; only "verified" keeps pass 1's output. Otherwise
    # the member is read as ABSENT: pass 2 is the walk over the labelled members alone.
    slot_e, input_e = int(elim[0][0]), elim[0][1]
    if args.no_elimination_check:
        elimination_check_not_run(mix, slot_e, input_e, "--no-elimination-check")
        meta.update(mix)
        return _walk(roles, geo, entries, args, args.out_data, meta, t0)
    tmp = args.out_data + ".elimcheck_pass1"
    m1 = dict(meta)
    ev = _walk(roles, geo, entries, args, tmp, m1, t0, elim_dev=slot_e)
    if apply_elimination_check(mix, slot_e, input_e, ev):
        os.replace(tmp, args.out_data)
        m1.update(mix)
        Path(args.out_meta).write_text(json.dumps(m1))
        return 0
    os.remove(tmp)
    roles2 = {k: v for k, v in roles.items() if k != slot_e}
    meta.update(mix, roles={str(k): str(v) for k, v in roles2.items()},
                elimination_pass1={k: m1.get(k) for k in ("walk_reached", "n_named_files", "n_orphan_files",
                                                            "route_totals", "blob_bytes")})
    return _walk(roles2, geo, entries, args, args.out_data, meta, t0)


def _walk(roles, geo, entries, args, out_data, meta, t0, elim_dev=None):
    """The E3b walk over ``roles`` into ``out_data``; writes ``meta`` to --out-meta. With ``elim_dev`` it is
    FD2D-ELIMCHK's pass 1: it returns the block-checksum evidence for that member and writes no meta."""
    handles = {i: (entries[roles[i]].offset, roles[i].open("rb")) for i in sorted(roles)}
    if elim_dev is None:
        reader = DittoReader(min(roles), handles, geo["ashift"], geo["dcols"], geo["nparity"],
                             union=not args.no_ditto_union)
    else:
        reader = ElimEvidenceReader(min(roles), handles, geo["ashift"], geo["dcols"], geo["nparity"],
                                    union=not args.no_ditto_union, elim_dev=elim_dev)
    by_txg = {}
    for m in sorted(roles):
        entry_m = entries[roles[m]]
        base_m, fh_m = handles[m]
        stream = RelativeStream(fh_m, base_m, entry_m.size)
        for label_offset in zfs_label.label_offsets(entry_m.size).values():
            try:
                for u in iter_uberblocks(read_uberblock_ring(stream, label_offset), geo["ashift"]):
                    by_txg.setdefault(u.txg, u)
            except Exception:  # noqa: BLE001
                continue
    meta["uberblock_txgs"] = sorted(by_txg)
    if not by_txg:
        meta.update(walk_reached="no_uberblock", stop_reason="no valid uberblock on any survivor", files=[])
        if elim_dev is not None:
            Path(out_data).write_bytes(b"")
            return reader.evidence()
        Path(args.out_meta).write_text(json.dumps(meta))
        return 0
    txg = max(by_txg)
    meta["txg"] = txg
    fs_meta, root_obj, why, head, mos = open_filesystem_h(by_txg[txg], reader)
    meta["head_dsobj"] = head
    named = []
    problems = []
    if fs_meta is not None and root_obj is not None:
        named, problems = zw.enumerate_files(fs_meta, root_obj, reader, max_depth=32)
        meta["walk_reached"] = "files"
        meta["stop_reason"] = ""
    else:
        meta["walk_reached"] = "pool_metadata"
        meta["stop_reason"] = why
    meta["directory_problems"] = problems[:2000]
    meta["n_directory_problems"] = len(problems)
    meta["n_named_files"] = len(named)
    # ---- name-free enumeration
    orphan_sets = []  # (dsobj, [(objnum, dnode)])
    if not args.no_orphans:
        if fs_meta is not None:
            orf, bad = scan_plain_files(fs_meta, reader, {o for _p, o, _d in named})
            orphan_sets.append((head, orf))
            meta["orphan_route"] = "dataset dnode array (named walk reached the objset)"
            meta["orphan_dnode_blocks_unreadable"] = bad
        elif mos is not None:
            ds = scan_mos_datasets(mos, reader)
            meta["orphan_route"] = f"MOS dnode scan: {len(ds)} ZPL objsets via DSL datasets (bonustype 16)"
            bad = 0
            for dsobj, fm in ds:
                orf, b = scan_plain_files(fm, reader, set())
                bad += b
                orphan_sets.append((dsobj, orf))
            meta["orphan_dnode_blocks_unreadable"] = bad
        else:
            meta["orphan_route"] = "none: the MOS itself is unreadable"
    meta["n_orphan_files"] = sum(len(x) for _d, x in orphan_sets)
    if meta["walk_reached"] != "files" and meta["n_orphan_files"]:
        meta["walk_reached"] = "files_by_dnode_scan"

    out_files = []
    totals: dict = {}
    pos = 0
    with open(out_data, "wb") as out:
        for path, objnum, fdn in named:
            rec, pos = read_file(out, pos, path, objnum, fdn, reader, geo, args, head, False)
            out_files.append(rec)
        for dsobj, orf in orphan_sets:
            for objnum, fdn in orf:
                rec, pos = read_file(out, pos, f"<orphan>/ds{dsobj}/obj{objnum}", objnum, fdn, reader, geo, args,
                                     dsobj, True)
                out_files.append(rec)
        out.truncate(pos)
    for rec in out_files:
        for k, v in rec["routes"].items():
            totals[k] = totals.get(k, 0) + v
    meta["files"] = out_files
    meta["route_totals"] = totals
    meta["blob_bytes"] = pos
    meta["metadata_cache_hits"] = reader.cache_hits
    meta["union_rescues"] = reader.union_rescues
    meta["union_failed"] = reader.union_failed
    meta["union_checksum_rejected"] = reader.union_checksum_rejected
    meta["union_decompress_failed"] = reader.union_decompress_failed
    meta["first_union_rescue"] = reader.first_rescue
    meta["elapsed_s"] = round(time.time() - t0, 1)
    for _b, fh in handles.values():
        fh.close()
    if elim_dev is not None:
        return reader.evidence()
    Path(args.out_meta).write_text(json.dumps(meta))
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as e:  # noqa: BLE001
        print(f"[_shim_e3b_zfs_survivor_read] FAILED: {e}\n{traceback.format_exc()[-3000:]}", file=sys.stderr)
        raise
