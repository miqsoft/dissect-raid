#!/usr/bin/env python3
"""Subprocess shim (E3): our ZFS reader over a SURVIVOR SET of RAID-Z member images, every file.

Runs in a dissect.zfs venv with PYTHONPATH = a detached worktree of `feat/zfs-blockptr` e4713e1
(blkptr decode, compute_row_map, read_row P/Q reconstruction). raidcorpusgen never imports dissect
(see badrange.py); the orchestrator is experiments/large_array_k_sweep.py.

THIS IS THE ESTIMATOR. It receives the paths of the member images that survived and nothing else:
no member count, no ashift, no block map, no zdb output, no file list, no file sizes, no ground
truth. Geometry (ashift, nparity, dcols) and each image's position in the vdev come from the
survivors' own vdev labels; the pool is entered at the highest-txg uberblock the survivors carry;
the directory tree, every file's dnode and every L0 block pointer are read from blocks that the
survivors can supply.

The DMU walk is borrowed, not re-written: `_shim_zfs_survivor_walk.py` (Z1/Z2 of this repo)
already implements the dnode / objset / ZAP / indirect-tree layer, LZ4/ZLE and fletcher4 on top of
the fork's blkptr decode. Its `SurvivorReader.read()` obtains a block from the held members only:
  * every data column held            -> literal read            (read_via data_columns)
  * one data column, a parity col held -> parity mirror           (P = Q = D for a 1-column row)
  * otherwise, if the row's missing columns fit in nparity -> raidz.read_row P/Q reconstruction
and accepts the bytes only if the block's own stored fletcher4 matches, trying the next ditto copy
otherwise. This shim adds a read cache for metadata blocks (the meta-dnode's indirect blocks are
on the path to every object) and the per-file loop over EVERY L0 block of EVERY file.

OUTPUT. --out-data is a blob: for each file, (maxblkid+1) * datablksz bytes, block b at
file_offset + b * datablksz; unrecovered blocks are left as zeros (sparse). --out-meta lists, per
file, its blob offset, block size, and every block that failed with the reader's own reason, plus
counts by read route. The shim does not know file sizes (it never parses the znode SA bonus), so
the last block runs to datablksz; the SCORER trims each file to its ground-truth size after the
estimate is frozen, and the row's oracle_inputs says so. Every open is "rb".
"""
from __future__ import annotations

import argparse
import json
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
from dissect.zfs.uberblock import iter_uberblocks, read_uberblock_ring  # noqa: E402

DMU_OT_PLAIN_FILE_CONTENTS = 19


class CachingReader(zw.SurvivorReader):
    """SurvivorReader with a cache for everything that is not file data (L0 of type 19)."""

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self._cache: dict = {}
        self.cache_hits = 0

    def read(self, bp):
        if bp.embedded or bp.is_hole or (bp.level == 0 and bp.type == DMU_OT_PLAIN_FILE_CONTENTS):
            return super().read(bp)
        key = bp.words
        hit = self._cache.get(key)
        if hit is not None:
            self.cache_hits += 1
            return hit
        res = super().read(bp)
        self._cache[key] = res
        return res


def _route(read_via: str) -> str:
    if read_via.startswith("parity_mirror"):
        return "parity_mirror"
    if read_via.startswith("pq_reconstructed"):
        return "pq_reconstructed"
    return read_via or "unknown"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--disk", action="append", required=True, help="survivor member image (repeat)")
    ap.add_argument("--out-data", required=True)
    ap.add_argument("--out-meta", required=True)
    ap.add_argument("--configuration", default=None,
                    help="V7-MIX: configuration ID zfs:<pool_guid>/<top_guid> to select when the "
                         "--disk images hold more than one")
    ap.add_argument("--column-partial", action="store_true",
                    help="for an UNCOMPRESSED single-DVA L0 block that cannot be obtained whole, also return "
                         "its held data columns' bytes (unverified: the checksum covers the whole block) and "
                         "list the missing columns' spans")
    ap.add_argument("--block-map", action="store_true",
                    help="also record, per L0 block, the data/parity devidx of its first DVA (for the "
                         "scorer-side verifier; the estimate itself never uses it)")
    args = ap.parse_args(argv)
    t0 = time.time()
    disks = [Path(d) for d in args.disk]
    meta: dict = {
        "inputs": [str(d) for d in disks],
        "imports": {m.__name__: m.__file__ for m in (zw.raidz, zbp, zfs_label, zraidz)},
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
    handles = {i: (entries[roles[i]].offset, roles[i].open("rb")) for i in sorted(roles)}
    reader = CachingReader(min(roles), handles, geo["ashift"], geo["dcols"], geo["nparity"])

    by_txg = {}
    for m in sorted(roles):
        entry_m = entries[roles[m]]
        base_m, fh_m = handles[m]
        stream = RelativeStream(fh_m, base_m, entry_m.size)
        for label_offset in zfs_label.label_offsets(entry_m.size).values():
            try:
                for u in iter_uberblocks(read_uberblock_ring(stream, label_offset), geo["ashift"]):
                    by_txg.setdefault(u.txg, u)
            except Exception:  # noqa: BLE001 - a label that does not parse contributes nothing
                continue
    meta["uberblock_txgs"] = sorted(by_txg)
    if not by_txg:
        meta.update(walk_reached="no_uberblock", stop_reason="no valid uberblock on any survivor", files=[])
        Path(args.out_meta).write_text(json.dumps(meta))
        return 0
    txg = max(by_txg)
    meta["txg"] = txg
    fs_meta, root_obj, why = zw.open_filesystem(by_txg[txg], reader)
    if fs_meta is None:
        meta.update(walk_reached="pool_metadata", stop_reason=why, files=[])
        Path(args.out_meta).write_text(json.dumps(meta))
        return 0
    files, problems = zw.enumerate_files(fs_meta, root_obj, reader, max_depth=32)
    meta["directory_problems"] = problems[:2000]
    meta["n_directory_problems"] = len(problems)
    meta["walk_reached"] = "files"
    meta["stop_reason"] = ""

    out_files = []
    totals: dict = {}
    pos = 0
    with open(args.out_data, "wb") as out:
        for path, objnum, fdn in files:
            n_blocks = fdn.maxblkid + 1
            bs = fdn.datablksz
            rec = {"path": path, "object": objnum, "datablksz": bs, "n_l0": n_blocks, "nlevels": fdn.nlevels,
                   "blob_offset": pos, "failed": [], "routes": {}}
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
                if res.data is None:
                    rec["failed"].append([blkid, "data: " + (res.reason or "")[:240]])
                    rec["routes"]["unrecovered"] = rec["routes"].get("unrecovered", 0) + 1
                    if args.column_partial and not bp.embedded and bp.dvas and bp.psize == bp.lsize \
                            and bp.compress in (zw.ZIO_COMPRESS_OFF,) and len(bp.dvas) == 1:
                        # COLUMN-GRANULAR PARTIAL (opt-in, UNVERIFIED): an uncompressed block's data
                        # columns are its bytes in order, so a held data column's bytes are file bytes
                        # at a computable offset -- but with a column missing the block's checksum
                        # cannot be checked, so these bytes are returned as UNVERIFIED and every
                        # missing column's span is listed. Compressed blocks are never split.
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
            for k, v in rec["routes"].items():
                totals[k] = totals.get(k, 0) + v
            out_files.append(rec)
            pos += n_blocks * bs
        out.truncate(pos)
    meta["files"] = out_files
    meta["route_totals"] = totals
    meta["blob_bytes"] = pos
    meta["metadata_cache_hits"] = reader.cache_hits
    meta["elapsed_s"] = round(time.time() - t0, 1)
    for _b, fh in handles.values():
        fh.close()
    Path(args.out_meta).write_text(json.dumps(meta))
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as e:  # noqa: BLE001
        print(f"[_shim_e3_zfs_survivor_read] FAILED: {e}\n{traceback.format_exc()[-3000:]}", file=sys.stderr)
        raise
