# Dissect RAID-recovery extension

Release of the Dissect extension from the paper *Recover What You Can, Report What You Can't: Forensic Data Recovery from Damaged Software RAID Arrays* (DFRWS EU 2027). The Sleuth Kit extension from the same paper is at https://github.com/miqsoft/sleuthkit-raid. It reads degraded RAID arrays and pools (missing members, unreadable sectors, or both) and returns the recoverable bytes plus a list of gaps (offset, length, reason) and parity-rebuilt ranges.

## Test it (about 2 minutes)

Requires Python 3.10 to 3.14 (run on 3.10, 3.12 and 3.14). Python 3.15 is not supported yet: the released `dissect.cstruct` 4.x builds its parser on `re.Scanner` with capturing groups, which Python 3.15 rejects (`ValueError: Cannot use capturing groups in re.Scanner`), so every package except dissect.snapraid fails on import; only the unreleased `dissect.cstruct` 5.0 development builds load on 3.15, and they are outside the `<5` range these packages declare. The `[full]` extra on dissect.btrfs installs `backports.zstd`, which the zstandard test needs on Python below 3.14.

```
python3 -m venv .venv && . .venv/bin/activate
SETUPTOOLS_SCM_PRETEND_VERSION=0.0.0 pip install pytest \
  -e ./dissect.volume -e "./dissect.btrfs[full]" -e ./dissect.extfs -e ./dissect.zfs -e ./dissect.snapraid
for p in dissect.volume dissect.btrfs dissect.extfs dissect.zfs dissect.snapraid; do (cd $p && python -m pytest -q); done
```

Expected:

| Package | Passed | Skipped |
|---|---|---|
| dissect.volume | 370 | 53 |
| dissect.btrfs | 118 | 24 |
| dissect.extfs | 28 | 0 |
| dissect.zfs | 282 | 70 |
| dissect.snapraid | 61 | 15 |

The skipped tests need the multi-GiB evaluation corpus, which is not included. If you have it, set `RAID_CORPUS=<corpus root>` and they run as well.

## What is in here

| Directory | Paper pin | What the extension adds | Diff |
|---|---|---|---|
| `dissect.volume/` | `69e63f0` | md RAID 0/1/4/5/6/10 and nested md, DDF, LVM2 RAID, new Intel IMSM reader: partial reads with gap lists | `CHANGES/dissect.volume.patch` |
| `dissect.btrfs/` | `34ecf68` | Btrfs RAID1/10/5/6: degraded and partial reads, checksum-checked rebuilds | `CHANGES/dissect.btrfs.patch` |
| `dissect.extfs/` | `66fb4f3` | ext4: fallback to verified backup superblocks and group descriptors | `CHANGES/dissect.extfs.patch` |
| `dissect.zfs/` | `6045634` | New package: ZFS RAID-Z1/2/3, dRAID and mirror pools with partial reads | whole package |
| `dissect.snapraid/` | `26499d1` | New package: SnapRAID content and parity files, parity rebuild | whole package |

The patches show our changes against upstream fox-it Dissect (`dissect.volume` d2da189, `dissect.btrfs` 0549eb0, `dissect.extfs` 3.15).

Mapping ddrescue mapfiles to read errors and volume gaps to file offsets was done by the evaluation scripts. They are published with the dataset and the per-run results on Zenodo: https://zenodo.org/records/23224458

## Note

This is the pinned release that produced the paper's results. It was prepared for double-blind review: history removed, and identifying paths, project names and internal labels removed from comments, messages and test names (some test files renamed). No code path was changed.
