# Dissect RAID-recovery extension

Release of the Dissect extension from the paper *Recover What You Can, Report What You Can't: Forensic Data Recovery from Damaged Software RAID Arrays* (DFRWS EU 2027). The Sleuth Kit extension from the same paper is at https://github.com/miqsoft/sleuthkit-raid. It reads degraded RAID arrays and pools (missing members, unreadable sectors, or both) and returns the recoverable bytes plus a list of gaps (offset, length, reason) and parity-rebuilt ranges.

## Test it (about 2 minutes)

Requires Python 3.10 to 3.14 (dissect.cstruct 4 does not import on 3.15).

```
python3 -m venv .venv && . .venv/bin/activate
SETUPTOOLS_SCM_PRETEND_VERSION=0.0.0 pip install pytest "backports.zstd; python_version<'3.14'" \
  -e ./dissect.volume -e ./dissect.btrfs -e ./dissect.extfs -e ./dissect.zfs -e ./dissect.snapraid
for p in dissect.volume dissect.btrfs dissect.extfs dissect.zfs dissect.snapraid; do (cd $p && python -m pytest -q); done
```

Expected:

| Package | Passed | Skipped |
|---|---|---|
| dissect.volume | 377 | 53 |
| dissect.btrfs | 140 | 24 |
| dissect.extfs | 28 | 0 |
| dissect.zfs | 311 | 70 |
| dissect.snapraid | 61 | 15 |

The skipped tests need the multi-GiB evaluation corpus, which is not included. If you have it, set `RAID_CORPUS=<corpus root>` and they run as well: volume 430 passed, btrfs 164, extfs 28, zfs 373 (8 skipped: 3 need libzpool, 2 compare against a commit from the removed history, 3 are parameter cases where a RAID-Z geometry cannot exist), snapraid 76.

## What is in here

| Directory | Paper pin | What the extension adds | Diff |
|---|---|---|---|
| `dissect.volume/` | `69e63f0` | md RAID 0/1/4/5/6/10 and nested md, DDF, LVM2 RAID, new Intel IMSM reader: partial reads with gap lists | `CHANGES/dissect.volume.patch` |
| `dissect.btrfs/` | `34ecf68` | Btrfs RAID1/10/5/6: degraded and partial reads, checksum-checked rebuilds | `CHANGES/dissect.btrfs.patch` |
| `dissect.extfs/` | `66fb4f3` | ext4: fallback to verified backup superblocks and group descriptors | `CHANGES/dissect.extfs.patch` |
| `dissect.zfs/` | `3f0d0a0` | New package: ZFS RAID-Z1/2/3, dRAID and mirror pools with partial reads | whole package |
| `dissect.snapraid/` | `26499d1` | New package: SnapRAID content and parity files, parity rebuild | whole package |
| `zfs-file-walk/` | `fd2f` | ZFS file walk from the surviving members: per-position read of RAID-Z data blocks past the redundancy limit | `zfs-file-walk/FD2F_PERPOS.patch` |

The patches show our changes against upstream fox-it Dissect (`dissect.volume` d2da189, `dissect.btrfs` 0549eb0, `dissect.extfs` 3.15).

Per-position read in the ZFS file walk (RAID-Z survivor reads): an uncompressed file data block that cannot be rebuilt whole is read per sector position instead of being dropped as one gap. Surviving data columns are returned as read, positions with at most p unknown columns are rebuilt from parity and tagged as rebuilt, every other byte is a gap with its reason. Metadata blocks are still used only whole and with a matching checksum. It is on when the `dissect.zfs` tree on `PYTHONPATH` carries the marker file named in `zfs-file-walk/_fixarm.py` (`MARKER`) with a variant listed in `PERPOS_HEADS`; `zfs-file-walk/README.md` has the details. With it, the walk reproduces the paper's RAID-Z per-position row: 224 of 491 survivor sets exact, 0 wrong bytes.

Mapping ddrescue mapfiles to read errors and volume gaps to file offsets was done by the evaluation scripts. They are published with the dataset and the per-run results on Zenodo: https://doi.org/10.5281/zenodo.25126541

## Upstream

We are submitting these changes to fox-it Dissect one at a time, small fixes first. New interfaces and new packages start as an issue, so that the maintainers can decide on the design before we send code. This table links each issue or pull request once it is open.

| Change | Package | Route | Status |
|---|---|---|---|
| Reads longer than one chunk return data of other chunks (RAID 4/5/6/10, also DDF) | dissect.volume | fix | found independently by another contributor, open as fox-it/dissect.volume#82 |
| LVM RAID logical volumes | dissect.volume | feature | another contributor's fox-it/dissect.volume#84 reads intact volumes; our degraded reads with gap lists to follow once it is merged |
| Intel IMSM metadata reader | dissect.volume | feature | planned |
| Partial reads that return the readable bytes and a gap list (md, DDF, LVM) | dissect.volume | issue first: new read interface | planned |
| Btrfs RAID1/10/5/6 degraded and partial reads, checksum-checked rebuilds | dissect.btrfs | issue first, then feature | planned |
| ext4 fallback to verified backup superblocks and group descriptors | dissect.extfs | feature | planned |
| ZFS RAID-Z, dRAID and mirror pools | dissect.zfs | issue first: fox-it/dissect.zfs exists but holds no code yet | planned |
| SnapRAID | dissect.snapraid | issue first: new package | planned |
| ZFS file walk from the surviving members | `zfs-file-walk/` | moves into dissect.zfs before it is submitted | not yet |

## Note

The first commit (`59d09da`, Release snapshot) is the pinned code that produced the paper's results, together with the ZFS file walk (`c405fe3`); the random-suite results come from dissect.zfs at `3f0d0a0`. It was prepared for double-blind review: history removed, and identifying paths, project names and internal labels removed from comments, messages and test names (some test files renamed). That preparation changed no code path. Later commits change code: fixes for bugs found after the paper, a check verdict on every rebuilt range, and the served EOF-padding rebuild that the block checksum cannot decide (see the package READMEs). To reproduce the paper's numbers, check out the pinned commits.
