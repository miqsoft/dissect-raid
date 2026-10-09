#!/usr/bin/env python3
"""E4 READER+PARSER shim for ZFS: our survivor reader + a ZPL walk over every file.

On ZFS the redundancy lives inside the pool, so there is no separate "recovered stream" that a
parser could be pointed at: the parser IS a walk over blocks our reader supplies. This shim is
E3's _shim_e3_zfs_survivor_read.py loop (highest-txg uberblock -> MOS -> head dataset -> ZPL
master node -> directory ZAPs -> every file dnode -> every L0 block pointer; the DMU layer is
_shim_zfs_survivor_walk.py's) with three additions:

  * each file's SIZE is parsed from its own dnode bonus buffer (the SA header's first two
    attributes, ZPL_MODE and ZPL_SIZE, in the order zfs_mknode writes them; accepted only where the
    mode decodes to a regular file, otherwise the file is reported with size_source "unparsed" and
    the whole-block length). E3's shim did not parse the size and let the scorer trim to the
    ground-truth size; here the scorer never supplies a size.
  * the block reader is selectable:
      raidz      E3's CachingReader (literal columns / parity mirror / P+Q reconstruction, every
                 block accepted only if its own fletcher4 matches), survivors only;
      raidz_e2   every member present, each ddrescued image wrapped by its ddrescue mapfile
                 (raidcorpusgen/badrange.py), each row read by E2's raidz.read_row_tolerant
                 (loaded by path from the E2 worktree, as E2's own shim did) and then checksummed;
      draid      E1b's DraidStream (loaded by path from the E1b worktree) per block, survivors
                 only (optionally with mapfiles: then each row goes through E2's read_row_tolerant,
                 as E2's --e2-raidz dRAID arm did). The dRAID geometry comes from the survivors'
                 own vdev labels.
  * a PROBE mode for the scorer (--probe): given L0 block pointers from the REFERENCE walk (all
    members, no damage) for files this scenario's walk did not reach, read each block with the
    same reader and report how many bytes verify against the block's own checksum. This runs only
    after the scenario's walk output has been frozen; its input is ground-truth-side and the
    scorer declares it.

OUTPUT (walk mode): --out-data is a blob, file after file (each file's blocks at blob_offset +
blkid * datablksz, unrecovered blocks left zero); --out JSON lines, one per file:
  {"p": path, "s": size, "ss": size source, "h": sha256 of the first s bytes of that file's blob
   span, "segs": [[0, blob_offset, s]], "gaps": [[blob_offset + a, n], ...] (the blocks our reader
   could not obtain, clipped to s), "bs": datablksz, "nl0": n L0 blocks, "routes": {...}}
and --meta with the walk's own account (geometry, txg, how far the walk got, directory problems).
--dump-blkptrs writes the raw 128-byte L0 block pointers per file (reference runs only).
Every open is "rb".
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import stat
import struct
import sys
import time
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import _shim_zfs_survivor_walk as zw  # noqa: E402
from _shim_e3_zfs_survivor_read import CachingReader  # noqa: E402
from dissect.util.stream import RelativeStream  # noqa: E402
from dissect.zfs import label as zfs_label  # noqa: E402
from dissect.zfs.blockptr import BlockPointer  # noqa: E402
from dissect.zfs.uberblock import iter_uberblocks, read_uberblock_ring  # noqa: E402

DMU_OT_ZNODE = 17
DMU_OT_SA = 44
SA_MAGIC = 0x2F505A
VDEV_LABEL_START_SIZE = 4 * 1024 * 1024


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _load_badrange():
    return _load("_e4_badrange", HERE.parent / "badrange.py")


class _Off:
    """Zero-buffering view shifted by base (same role as _shim_e2_common.OffsetFile)."""

    def __init__(self, fh, base):
        self.fh, self.base = fh, base

    def seek(self, pos, whence=0):
        if whence == 0:
            return self.fh.seek(self.base + pos) - self.base
        return self.fh.seek(pos, whence) - self.base

    def tell(self):
        return self.fh.tell() - self.base

    def read(self, n=-1):
        return self.fh.read(n)


def file_size_from_bonus(dn) -> tuple[int | None, str]:
    b = dn.bonus
    if dn.bonustype == DMU_OT_SA and len(b) >= 8:
        magic, layout_info = struct.unpack_from("<IH", b, 0)
        if magic != SA_MAGIC:
            return None, f"unparsed: SA bonus magic {magic:#x}"
        hdrsz = ((layout_info >> 10) & 0x3F) << 3
        if len(b) < hdrsz + 16:
            return None, "unparsed: SA bonus shorter than header + 2 attributes"
        mode, size = struct.unpack_from("<QQ", b, hdrsz)
        if not stat.S_ISREG(mode):
            return None, f"unparsed: SA first attribute {mode:#o} is not a regular-file mode"
        return size, "sa_bonus(ZPL_MODE,ZPL_SIZE)"
    if dn.bonustype == DMU_OT_ZNODE and len(b) >= 88:
        mode, size = struct.unpack_from("<QQ", b, 72)
        if stat.S_ISREG(mode):
            return size, "znode_phys(zp_mode,zp_size)"
        return None, "unparsed: znode_phys mode is not a regular file"
    return None, f"unparsed: bonus type {dn.bonustype}"


class E2RaidzReader(zw.SurvivorReader):
    """Every member present; each column read through its mapfile-wrapped image; rows by E2's
    raidz.read_row_tolerant; a block accepted only if its fletcher4 matches."""

    def __init__(self, survivor, handles, ashift, dcols, nparity, children, e2raidz):
        super().__init__(survivor, handles, ashift, dcols, nparity)
        self.children = children
        self.rz = e2raidz
        self._cache = {}

    def read(self, bp):
        if bp.embedded or bp.is_hole:
            return super().read(bp)
        key = bp.words
        if bp.level > 0 or bp.type != 19:
            hit = self._cache.get(key)
            if hit is not None:
                return hit
        res = self._read(bp)
        if bp.level > 0 or bp.type != 19:
            self._cache[key] = res
        return res

    def _read_row_base(self, rmap):
        """E2's ours_base arm (fork main, no read_row_tolerant): exactly _shim_e2_read._read_zfs's
        main-branch path -- read_row, and on failure the column-level literal fallback read_row_partial."""
        rz = self.rz
        try:
            data = rz.read_row(rmap, self.children)
            missing = [c for c in rmap.data_columns if self.children.get(c.devidx) is None]
            return data, [], ("reconstructed" if missing else None)
        except (rz.RAIDZError, OSError) as exc:
            present, _missing = rz.read_row_partial(rmap, self.children)
            buf = bytearray(sum(c.size for c in rmap.data_columns))
            row_fail, pos = [], 0
            for col in rmap.data_columns:
                if col.devidx in present:
                    buf[pos: pos + col.size] = present[col.devidx]
                else:
                    row_fail.append((pos, col.size, f"data column devidx {col.devidx} unrecoverable ({exc})"))
                pos += col.size
            return bytes(buf), row_fail, None

    def _read(self, bp):
        rejected = []
        for dva in bp.dvas:
            sec = 1 << self.ashift
            asz = -(-bp.psize // sec) * sec  # the row is laid out in whole sectors; checksum covers psize
            rmap = self.rz.compute_row_map(dva.offset, asz, self.ashift, self.dcols, self.nparity)
            if hasattr(self.rz, "read_row_tolerant"):
                data, row_fail, detail = self.rz.read_row_tolerant(rmap, self.children, 1 << self.ashift)
            else:
                data, row_fail, detail = self._read_row_base(rmap)
            if row_fail:
                rejected.append(f"dva{dva.index}: {len(row_fail)} unrecoverable span(s): {row_fail[0][2][:160]}")
                continue
            raw = data[: bp.psize]
            ck = None
            if bp.checksum == zw.ZIO_CHECKSUM_FLETCHER_4 and bp.cksum is not None:
                ck = zw.fletcher4(raw) == bp.cksum
                if not ck:
                    rejected.append(f"dva{dva.index}: read via {'read_row_tolerant' if hasattr(self.rz, 'read_row_tolerant') else 'read_row (base)'} but fletcher4 mismatch")
                    continue
            try:
                out = zw.decompress(bp, raw)
            except Exception as e:  # noqa: BLE001
                rejected.append(f"dva{dva.index}: checksum ok but did not decompress: {e}")
                continue
            return zw.ReadResult(data=out, dva_index=dva.index, read_via=("tolerant:" + detail) if detail else "data_columns",
                                 checksum_ok=ck)
        return zw.ReadResult(data=None, reason="; ".join(rejected) or "no DVA", checksum_ok=False if rejected else None)


class DraidReader(zw.SurvivorReader):
    """dRAID: E1b's DraidStream per DVA over the held children (optionally E2's tolerant rows)."""

    def __init__(self, survivor, handles, ashift, dcols, nparity, cfg, children, ds_mod, perms, e2raidz=None):
        super().__init__(survivor, handles, ashift, dcols, nparity)
        self.cfg, self.dchildren, self.ds, self.perms, self.rz = cfg, children, ds_mod, perms, e2raidz
        self._cache = {}

    def read(self, bp):
        if bp.embedded or bp.is_hole:
            return super().read(bp)
        meta = bp.level > 0 or bp.type != 19
        if meta and bp.words in self._cache:
            return self._cache[bp.words]
        res = self._read(bp)
        if meta:
            self._cache[bp.words] = res
        return res

    def _read(self, bp):
        rejected = []
        for dva in bp.dvas:
            try:
                sec = 1 << self.ashift
                asz = -(-bp.psize // sec) * sec  # whole sectors on the media; checksum covers psize
                s = self.ds.DraidStream(self.cfg, self.dchildren, [self.ds.DraidBlock(dva.offset, asz)], self.perms)
            except Exception as e:  # noqa: BLE001
                rejected.append(f"dva{dva.index}: row map failed: {e}")
                continue
            if self.rz is None:
                r = s.read_partial(0, asz)
                if r.failures:
                    rejected.append(f"dva{dva.index}: {len(r.failures)} unrecoverable span(s): {r.failures[0].reason[:160]}")
                    continue
                raw, via = r.data[: bp.psize], ("draid_reconstructed" if r.recovered else "draid_direct")
            else:
                buf = bytearray(asz)
                bad = []
                for row in s.block_rows(0):
                    data, row_fail, detail = self.rz.read_row_tolerant(row.rmap, s.children, 1 << self.ashift)
                    buf[row.abd_offset: row.abd_offset + row.data_size] = data[: row.data_size]
                    bad += row_fail
                if bad:
                    rejected.append(f"dva{dva.index}: {len(bad)} unrecoverable span(s): {bad[0][2][:160]}")
                    continue
                raw, via = bytes(buf[: bp.psize]), "draid_tolerant"
            ck = None
            if bp.checksum == zw.ZIO_CHECKSUM_FLETCHER_4 and bp.cksum is not None:
                ck = zw.fletcher4(raw) == bp.cksum
                if not ck:
                    rejected.append(f"dva{dva.index}: fletcher4 mismatch")
                    continue
            try:
                out = zw.decompress(bp, raw)
            except Exception as e:  # noqa: BLE001
                rejected.append(f"dva{dva.index}: checksum ok but did not decompress: {e}")
                continue
            return zw.ReadResult(data=out, dva_index=dva.index, read_via=via, checksum_ok=ck)
        return zw.ReadResult(data=None, reason="; ".join(rejected) or "no DVA", checksum_ok=False if rejected else None)


def build_reader(args, disks):
    mix: dict = {}  # V7-MIX §Meta keys
    roles, geo, entries, prov = zw._tolerant_roles(disks, getattr(args, "configuration", None), mix)
    mapfiles = dict(zip([str(d) for d in disks], args.mapfile or ["-"] * len(disks)))
    raw_handles = {i: (entries[roles[i]].offset, roles[i].open("rb")) for i in sorted(roles)}
    info = {"geometry": geo, "roles": {str(k): str(v) for k, v in roles.items()}, "provenance": prov}
    info.update({k: v for k, v in mix.items() if k != "refused"})
    if args.reader == "raidz":
        reader = CachingReader(min(roles), raw_handles, geo["ashift"], geo["dcols"], geo["nparity"])
        return reader, roles, geo, entries, raw_handles, info
    br = _load_badrange()
    e2rz = _load("_e2_raidz", Path(args.e2_raidz)) if args.e2_raidz else None

    def child(i):
        base, fh = raw_handles[i]
        mf = mapfiles[str(roles[i])]
        wrapped = fh if mf in ("-", "") else br.flaky_from_mapfile(fh, mf)
        return wrapped, base

    if args.reader == "raidz_e2":
        children = {}
        for i in sorted(roles):
            w, base = child(i)
            children[i] = _Off(w, base + VDEV_LABEL_START_SIZE)
        reader = E2RaidzReader(min(roles), raw_handles, geo["ashift"], geo["dcols"], geo["nparity"], children, e2rz)
        return reader, roles, geo, entries, raw_handles, info
    # draid
    ds_dir = Path(args.draid_tree) / "dissect" / "zfs"
    _load("dissect.zfs.draid", ds_dir / "draid.py")
    ds_mod = _load("dissect.zfs.draid_stream", ds_dir / "draid_stream.py")
    dmod = sys.modules["dissect.zfs.draid"]
    # dRAID geometry from each survivor's own label (all must agree). FIXARM ZFSFALL: a placed member with NO
    # readable label (placed by elimination) has no geometry of its own; it was a TypeError here. The geometry
    # is then the agreeing geometry of the members whose labels read, and the row says which those were.
    geos = set()
    no_label = []
    for i in sorted(roles):
        p = roles[i]
        e = entries[p]
        with p.open("rb") as fh:
            st = RelativeStream(fh, e.offset, e.size)
            cfg = None
            for _n, off in sorted(zfs_label.label_offsets(e.size).items()):
                try:
                    cfg = zfs_label.read_label_config(st, off)
                    break
                except Exception:  # noqa: BLE001
                    continue
        if cfg is None and zw.fixarm_on():  # FD2-FIXARM: fd2d trees only; elsewhere the pre-fix TypeError below
            no_label.append(i)
            continue
        vt = cfg["vdev_tree"]
        geos.add((len(vt["children"]), vt["nparity"], vt["draid_ndata"], vt["draid_nspares"], vt["draid_ngroups"],
                  vt["ashift"]))
    if not geos:  # unreachable (_tolerant_roles needs an anchor label); the pre-fix failure, by name
        raise TypeError("'NoneType' object is not subscriptable")
    if len(geos) != 1:
        raise RuntimeError(f"survivors disagree on dRAID geometry: {geos}")
    nch, npar, ndata, nspares, ngroups, ashift = geos.pop()
    cfg = dmod.DraidConfig(children=nch, nparity=npar, ndata=ndata, nspares=nspares, ngroups=ngroups, ashift=ashift)
    perms = cfg.perms()
    children = {}
    for i in sorted(roles):
        w, base = child(i)
        e = entries[roles[i]]
        children[i] = RelativeStream(w, base + VDEV_LABEL_START_SIZE, e.size - VDEV_LABEL_START_SIZE) \
            if w is raw_handles[i][1] else _Off(w, base + VDEV_LABEL_START_SIZE)
    for i in range(nch):
        children.setdefault(i, None)
    reader = DraidReader(min(roles), raw_handles, ashift, nch, npar, cfg, children, ds_mod, perms,
                         e2raidz=e2rz if args.mapfile else None)
    info["draid"] = {"children": nch, "nparity": npar, "ndata": ndata, "nspares": nspares, "ngroups": ngroups}
    if no_label:  # FIXARM ZFSFALL (only then: the key is absent on every pre-fix path)
        info["draid_geometry_source"] = (
            f"the agreeing labels of devidx {[i for i in sorted(roles) if i not in no_label]}; devidx {no_label} "
            "carried no readable label (placed by elimination), so its geometry is theirs")
    return reader, roles, geo, entries, raw_handles, info


def open_fs(reader, roles, geo, entries, handles, meta):
    by_txg = {}
    for m in sorted(roles):
        e = entries[roles[m]]
        base, fh = handles[m]
        st = RelativeStream(fh, base, e.size)
        for off in zfs_label.label_offsets(e.size).values():
            try:
                for u in iter_uberblocks(read_uberblock_ring(st, off), geo["ashift"]):
                    by_txg.setdefault(u.txg, u)
            except Exception:  # noqa: BLE001
                continue
    meta["uberblock_txgs"] = sorted(by_txg)[-8:]
    if not by_txg:
        meta.update(walk_reached="no_uberblock", stop_reason="no valid uberblock on any member")
        return None, None
    txg = max(by_txg)
    meta["txg"] = txg
    fs_meta, root_obj, why = zw.open_filesystem(by_txg[txg], reader)
    if fs_meta is None:
        meta.update(walk_reached="pool_metadata", stop_reason=why)
        return None, None
    return fs_meta, root_obj


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--disk", action="append", required=True)
    ap.add_argument("--mapfile", action="append", help="one per --disk, '-' for none (raidz_e2 / draid)")
    ap.add_argument("--reader", choices=["raidz", "raidz_e2", "draid"], default="raidz")
    ap.add_argument("--e2-raidz", help="path of E2's raidz.py (read_row_tolerant)")
    ap.add_argument("--draid-tree", help="E1b dissect.zfs worktree (draid.py, draid_stream.py)")
    ap.add_argument("--out-data")
    ap.add_argument("--out")
    ap.add_argument("--meta", required=True)
    ap.add_argument("--configuration", default=None,
                    help="V7-MIX: configuration ID zfs:<pool_guid>/<top_guid> to select when the "
                         "--disk images hold more than one")
    ap.add_argument("--dump-blkptrs")
    ap.add_argument("--probe", help="scorer-side: JSON {path: [[blkid, bs, hex blkptr], ...]} to read and verify")
    ap.add_argument("--probe-out")
    args = ap.parse_args(argv)
    t0 = time.time()
    disks = [Path(d) for d in args.disk]
    meta = {"inputs": [str(d) for d in disks], "reader": args.reader, "mapfiles": args.mapfile or [],
            "imports": {"walk": zw.__file__, "blockptr": sys.modules["dissect.zfs.blockptr"].__file__}}
    try:
        reader, roles, geo, entries, handles, info = build_reader(args, disks)
    except Exception as e:  # noqa: BLE001
        mix_refusal = isinstance(e, zw.ZfsMemberSetError)
        meta.update(e.meta if mix_refusal else {k: v for k, v in zw.null_mix_meta().items() if k != "refused"})
        meta.update(refused=True, refusal_stage="vdev_label_roles_or_geometry", error=f"{type(e).__name__}: {e}"[:600])
        Path(args.meta).write_text(json.dumps(meta))
        if args.out:
            Path(args.out).write_text("")
        return zw.REFUSAL_EXIT if mix_refusal else 0
    meta.update(refused=False, **info)

    if args.probe:
        todo = json.loads(Path(args.probe).read_text())
        res = {}
        for path, blks in todo.items():
            ok, bad = [], []
            for blkid, bs, lsize, hexbp in blks:
                bp = BlockPointer.parse(bytes.fromhex(hexbp))
                r = reader.read(bp)
                (ok if r.data is not None else bad).append(blkid)
            res[path] = {"verified": ok, "unverified": bad}
        Path(args.probe_out).write_text(json.dumps(res))
        meta["probe_elapsed_s"] = round(time.time() - t0, 1)
        Path(args.meta).write_text(json.dumps(meta))
        return 0

    fs_meta, root_obj = open_fs(reader, roles, geo, entries, handles, meta)
    if fs_meta is None and info["provenance"].get("partition_fallback") == "label_probe":
        # FIXARM ZFSFALL: a label-probed partition is kept only if the walk's own blocks verify as well (the
        # uberblock's MOS root first); otherwise the pre-fix refusal stands, with what the probe found
        meta.update(refused=True, refusal_stage="vdev_label_roles_or_geometry",
                    error=(f"ValueError: no member of {[str(d) for d in disks]} has a readable GPT; the vdev-label "
                           f"probe placed the partitions but the walk's blocks did not verify "
                           f"({meta.get('walk_reached')}: {meta.get('stop_reason')})")[:600])
        Path(args.meta).write_text(json.dumps(meta))
        if args.out:
            Path(args.out).write_text("")
        return 0
    out = open(args.out, "w")
    if fs_meta is None:
        out.close()
        meta["n_files"] = 0
        meta["elapsed_s"] = round(time.time() - t0, 1)
        Path(args.meta).write_text(json.dumps(meta))
        Path(args.out_data).write_bytes(b"")
        return 0
    files, problems = zw.enumerate_files(fs_meta, root_obj, reader, max_depth=64)
    meta.update(walk_reached="files", stop_reason="", n_directory_problems=len(problems),
                directory_problems=problems[:2000])
    dump = {} if args.dump_blkptrs else None
    pos = 0
    totals = {}
    # FD2E-SURVPAD: known zeros past EOF, RAID-Z survivor reads only (fd2e trees; not raidz_e2 / dRAID / mirror)
    survpad = zw.survpad_on() and args.reader == "raidz" and geo.get("type") == "raidz" \
        and getattr(reader, "elim_dev", None) is None
    if survpad:
        meta["eof_known"] = True
    # FD2F-PERPOS (fd2f trees only, same scope as SURVPAD): a refused uncompressed L0 block is returned per position
    # in the primary output (its bytes in the blob; its unrecoverable ranges in "gaps", with their reasons in
    # "gap_reasons" [[blob offset, length, reason]]; its rebuilt ranges in "rebuilt" [[blob offset, length]]).
    perpos = survpad and zw.perpos_on()
    if perpos:
        meta["per_position"] = True
    with open(args.out_data, "wb") as blob:
        for path, objnum, fdn in files:
            n_blocks = fdn.maxblkid + 1
            bs = fdn.datablksz
            size, ss = file_size_from_bonus(fdn)
            parsed_size = size
            span = n_blocks * bs
            if size is None:
                size = span
            size = min(size, span) if n_blocks > 0 else 0
            buf = bytearray(span)
            fails = []
            routes = {}
            rebuilt = []
            pp_notes = []
            bps = [] if dump is not None else None
            for blkid, bp, reason in zw.iter_l0_blkptrs(fdn, reader):
                if blkid >= n_blocks:
                    break
                if bp is None:
                    fails.append([blkid * bs, bs, "address: " + reason[:160]])
                    routes["address_unreadable"] = routes.get("address_unreadable", 0) + 1
                    continue
                if bp.is_hole and not bp.embedded:
                    routes["hole"] = routes.get("hole", 0) + 1
                    continue
                if bps is not None:
                    bps.append([blkid, bs, bp.lsize, struct.pack("<16Q", *bp.words).hex()])
                r = reader.read(bp)
                if r.data is None and survpad:
                    pdata, note = zw.eof_padding_read(reader, bp, blkid, bs, parsed_size, geo)
                    if pdata is not None:
                        routes["eof_known_zero"] = routes.get("eof_known_zero", 0) + 1
                        d = pdata[:bs]
                        buf[blkid * bs: blkid * bs + len(d)] = d
                        continue
                    if note:
                        r.reason = f"{r.reason or ''} [{note}]"
                if r.data is None and perpos:
                    pdata, pgaps, prebuilt, note = zw.per_position_read(reader, bp, blkid, bs, parsed_size, geo)
                    if pdata is not None:
                        routes["per_position"] = routes.get("per_position", 0) + 1
                        buf[blkid * bs: blkid * bs + len(pdata)] = pdata
                        fails += [[blkid * bs + o, ln, "data: " + w[:160]] for o, ln, w in pgaps]
                        if len(pdata) < bs:
                            fails.append([blkid * bs + len(pdata), bs - len(pdata), "data: past the block's psize"])
                        rebuilt += [[blkid * bs + o, ln] for o, ln in prebuilt]
                        pp_notes.append([blkid, note])
                        continue
                    if note:
                        r.reason = f"{r.reason or ''} [{note}]"
                if r.data is None:
                    fails.append([blkid * bs, bs, "data: " + (r.reason or "")[:160]])
                    routes["unrecovered"] = routes.get("unrecovered", 0) + 1
                    continue
                key = "embedded" if bp.embedded else (r.read_via.split("(")[0] or "unknown")
                routes[key] = routes.get(key, 0) + 1
                d = r.data[:bs]
                buf[blkid * bs: blkid * bs + len(d)] = d
            content = bytes(buf[:size])
            if content.count(0) != len(content):
                blob.seek(pos)
                blob.write(content)
            gaps = []
            gap_reasons = []
            for a, n, _why in fails:
                a2, b2 = a, min(a + n, size)
                if b2 > a2:
                    gaps.append([pos + a2, b2 - a2])
                    gap_reasons.append([pos + a2, b2 - a2, _why])
            rec = {"p": path, "s": size, "ss": ss, "h": hashlib.sha256(content).hexdigest(),
                   "segs": [[0, pos, size]], "gaps": gaps, "bs": bs, "nl0": n_blocks, "routes": routes,
                   "fail_reasons": [f[2] for f in fails[:2]]}
            if perpos:
                rec.update(gap_reasons=gap_reasons,
                           rebuilt=[[pos + a, min(a + n, size) - a] for a, n in rebuilt if a < size],
                           per_position=pp_notes[:64])
            out.write(json.dumps(rec, separators=(",", ":")) + "\n")
            for k, v in routes.items():
                totals[k] = totals.get(k, 0) + v
            if dump is not None:
                dump[path] = bps
            pos += size
        blob.truncate(pos)
    out.close()
    if dump is not None:
        Path(args.dump_blkptrs).write_text(json.dumps(dump))
    meta.update(n_files=len(files), route_totals=totals, blob_bytes=pos, elapsed_s=round(time.time() - t0, 1))
    Path(args.meta).write_text(json.dumps(meta))
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as e:  # noqa: BLE001
        print(f"[_shim_e4_zfs_parse] FAILED: {e}\n{traceback.format_exc()[-3000:]}", file=sys.stderr)
        raise
