# dissect.snapraid

An independent, unofficial `dissect`-style parser for SnapRAID's on-disk metadata: the binary
**content file** (`.snapraid.content`, format tags `SNAPCNT1`..`SNAPCNT4`) and the flat
**parity file** it protects.

## Why this exists

SnapRAID is a periodic-sync parity scheme: unlike mdadm (parity always live-consistent) or
un-snapshotted ZFS (no built-in undelete), SnapRAID's content/parity files are only ever as
fresh as the last explicit `snapraid sync`. That creates a real forensic window: a file deleted
from a live data disk *before* the next sync is still fully described -- path, size, per-block
hash, per-block parity-row position -- by the content file, even though it is gone from the
filesystem. `snapraid fix` can exploit that window (observed on the evaluation corpus's
`c5_snapraid` deletion states), but no existing tool -- not SnapRAID's
own CLI outside of a live `fix`/`sync` run, not `rfrb`, not any other Dissect package --
*parses the content file offline* to (a) detect that staleness window without running
SnapRAID itself, or (b) reconstruct the missing bytes directly from the parity file.

This package's headline, novel capability is exactly that: **parse the content file well
enough to name files it records that are missing from their live data disk, and recover their
bytes by XOR-reconstructing from the parity file and the other data disks' blocks at the same
recorded parity-row positions** -- entirely offline, without booting a VM or running
`snapraid` at all.

## Scope and real limits

- Single-parity (RAID4/5-style XOR) only. SnapRAID supports up to 6 parity levels via
  Reed-Solomon for level >= 2 (`Q`/`R`/... splits) the same way RAID6 does for a second parity
  disk -- this package's reconstruction only implements the single-XOR case (`level == 0`,
  i.e. the evaluation corpus's `c5_snapraid` variant, which is single-parity). Multi-parity GF
  arithmetic is unimplemented, the same theory-scope gap that applies to `rfrb` on RAID6
  Q-parity.
- Reads live block bytes off the *other* data disks via `dissect.extfs` (a separate, mature
  Dissect package for ext2/3/4) rather than reimplementing an ext4 parser here -- consistent
  with the rest of the Dissect ecosystem building on shared filesystem parsers instead of each
  package reinventing one.
- Verifies a block rebuilt from parity against SnapRAID's own per-block hash for `spooky2`
  (SnapRAID's default on 64-bit hosts; see `dissect/snapraid/hash.py`). `murmur3` and `metro`
  are not implemented: a block rebuilt under those algorithms is marked *unverified* instead.
  The tests also compare each recovered file's SHA-256 against the corpus's ground-truth
  manifest.
- Does not use the content file's anonymous `hole` (`h`) entries -- blocks retained after a
  file's name-association is dropped (e.g. after a forced empty-disk sync) -- as a recovery
  path. Those are parsed (to keep the tag stream position correct) but not exploited; recovery
  here is scoped to still-named `f` (file) entries, matching exactly the pre-sync staleness
  window this package targets. Post-sync deletions (`c5_snapraid/deleted_synced`) are correctly
  detected as *not* recoverable through this path -- see `tests/test_array_real_corpus.py`.

## Check verdict of recovered blocks

Every rebuilt `RecoveredBlock` (and `FileSpan`) has a `verdict` property from the same four strings as the other packages (`dissect.snapraid.array.VERDICTS`): `"block checksum verified"` where the rebuilt bytes match the content file's block hash, `"unverifiable rebuild"` for any other rebuild (single parity with no matching hash, or a partial block that cannot be hashed). A `"direct"` read is not a recovery and has `verdict` `None`; `PartialRecovery.rebuilds` lists the blocks that were rebuilt.

The whole `PartialRecovery` result has a different, read-level value, `outcome` (`"normal"`, `"recovered"` or `"partial"`). Its old name `PartialRecovery.verdict` still works as a deprecated alias that emits a `DeprecationWarning`; it is not the per-block `verdict`.

## Layout

- `dissect/snapraid/stream.py` -- SnapRAID's inverted-continuation-bit varint encoding
  (`sgetb32`/`sgetb64`/`sgetbs` in upstream's `stream.c`) plus its CRC32C variant (`CRC_IV`
  init, no final XOR-out -- not the same as textbook CRC-32C/ISCSI).
- `dissect/snapraid/content.py` -- the content-file tag parser (`ContentFile.parse`), covering
  every tag `state_read_content()` handles in the real source: `f` (file), `i` (block info),
  `h` (hole/deleted-block), `d` (dealloc), `s`/`a` (symlink/hardlink), `r` (empty dir), `c`/`C`
  (hash algo + seed), `z`/`y`/`x` (block size/hash size/blockmax), `m`/`M` (disk mapping),
  `P`/`Q` (parity mapping), `N` (trailing CRC32C).
- `dissect/snapraid/parity.py` -- the parity file: a flat, headerless array of `block_size`
  blocks indexed by parity-row position (`parity_write`/`parity_read` in upstream's
  `parity.c`).
- `dissect/snapraid/array.py` -- `SnapraidArray`: ties a set of `(disk name -> raw image path)`
  and content/parity files together; `stale_files()` (staleness detection) and
  `recover_file()` (parity-based reconstruction).
- `tests/test_content.py`, `tests/test_parity.py` -- format-level unit tests.
- `tests/test_array_real_corpus.py` -- end-to-end validation against the real
  `c5_snapraid` corpus states captured by the evaluation corpus's deletion scenarios (`clean`,
  `deleted_unsynced`, `deleted_synced`).
