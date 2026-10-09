#!/usr/bin/env python3
"""FD2F-PERPOS: E4Z READER+PARSER shim for ZFS: E4's ZPL walk (_shim_e4_zfs_parse.py), unchanged, over the
E3b block reader instead of E3's.

WHAT CHANGES AGAINST E4, AND NOTHING ELSE: the block reader. E4's `--reader raidz` builds E3's
CachingReader (_shim_e3_zfs_survivor_read.py): per ditto copy, literal data columns / parity
mirror / P+Q reconstruction, a copy accepted only if its fletcher4 matches. Here `build_reader` is
replaced by one that builds E3b's DittoReader (_shim_e3b_zfs_survivor_read.py): the same per-copy
read first (it subclasses the same SurvivorReader with the same metadata cache), and ONLY when
every copy is refused, the fork's raidz.read_row_ditto over the union of all copies' column maps,
accepted only if the block's own fletcher4 matches (then decompressed).

Run with PYTHONPATH = the dissect.zfs worktree of feat/E3b-raidz-wide-past-limit (f02197f =
e4713e1, the tree E4 used, + raidz.read_row_ditto / ditto_symbol_sources).

NOT TAKEN FROM E3b: its name-free (orphan) dnode-array enumeration. E4's parser names a file only
through the directory tree; a file reached only by object number is, by E4's class definitions,
not reachable by name. Its bytes are still counted -- by E4's scorer-side presence probe, which
re-reads the reference walk's L0 block pointers with THIS reader.

The walk, the size parse from the SA bonus, the output format (--out-data blob, --out JSON lines,
--meta), --dump-blkptrs and --probe are all E4's, by calling _shim_e4_zfs_parse.main. The only
addition to --meta is the reader's own account of the ditto union (rescues / failures by block
kind). Evidence: the member image paths given with --disk, nothing else; --mapfile is REFUSED
(the E3b reader has no input for a ddrescue mapfile). Every open is "rb".
"""
from __future__ import annotations

import json
import subprocess
import sys
import traceback
import types
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
REPO = HERE.parents[2]

#: FD2F-PERPOS copy of _shim_e4z_zfs_parse_e3b_fd2e.py: the two borrowed shims carry zw.per_position_read (the rule
#: runs on fd2f-marked trees only; on an fd2e tree they read as the fd2e pins). Scratch evaluation: no fd2f commit
#: exists yet, so they are read from this working tree ("working-tree"); a committed copy pins them to the commit.
PINS = {"_shim_e3b_zfs_survivor_read": "working-tree", "_shim_e4_zfs_parse": "working-tree"}


def _load_pinned(name: str) -> types.ModuleType:
    rel = f"testbed/raidcorpusgen/experiments/{name}.py"
    if PINS[name] == "working-tree":
        src = (HERE / f"{name}.py").read_text()
    else:
        src = subprocess.run(["git", "-C", str(REPO), "show", f"{PINS[name]}:{rel}"], capture_output=True,
                             text=True, check=True).stdout
    mod = types.ModuleType(name)
    mod.__file__ = str(REPO / rel)
    sys.modules[name] = mod
    exec(compile(src, f"{PINS[name]}:{rel}", "exec"), mod.__dict__)
    return mod


import _shim_zfs_survivor_walk as zw  # noqa: E402
from dissect.zfs import raidz as zraidz  # noqa: E402

DittoReader = _load_pinned("_shim_e3b_zfs_survivor_read").DittoReader
e4 = _load_pinned("_shim_e4_zfs_parse")

_READER: list = []


def build_reader_e3b(args, disks):
    if args.reader != "raidz" or args.mapfile:
        raise SystemExit("E4Z shim: only --reader raidz without --mapfile (the E3b reader takes member images only)")
    mix: dict = {}  # V7-MIX §Meta keys (refusals propagate to e4.main, which writes them and exits 3)
    roles, geo, entries, prov = zw._tolerant_roles(disks, getattr(args, "configuration", None), mix)
    handles = {i: (entries[roles[i]].offset, roles[i].open("rb")) for i in sorted(roles)}
    reader = DittoReader(min(roles), handles, geo["ashift"], geo["dcols"], geo["nparity"], union=True)
    _READER.append(reader)
    info = {"geometry": geo, "roles": {str(k): str(v) for k, v in roles.items()}, "provenance": prov,
            "block_reader": "E3b DittoReader (_shim_e3b_zfs_survivor_read.py): per-copy read, then ditto union",
            "raidz_module": zraidz.__file__, "read_row_ditto_present": hasattr(zraidz, "read_row_ditto"),
            "shim_pins": PINS}
    info.update({k: v for k, v in mix.items() if k != "refused"})
    return reader, roles, geo, entries, handles, info


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    e4.build_reader = build_reader_e3b
    rc = e4.main(argv)
    meta_p = Path(argv[argv.index("--meta") + 1])
    if _READER and meta_p.exists():
        r = _READER[0]
        meta = json.loads(meta_p.read_text())
        meta.update(union_rescues=r.union_rescues, union_failed=r.union_failed, first_union_rescue=r.first_rescue,
                    metadata_cache_hits=r.cache_hits)
        meta_p.write_text(json.dumps(meta))
    return rc


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as e:  # noqa: BLE001
        print(f"[_shim_e4z_zfs_parse_e3b] FAILED: {e}\n{traceback.format_exc()[-3000:]}", file=sys.stderr)
        raise
