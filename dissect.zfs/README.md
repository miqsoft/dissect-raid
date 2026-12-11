# dissect.zfs

An independent, unofficial `dissect`-style package for ZFS pools: vdev labels and uberblocks, pool and vdev topology, and block reads from RAID-Z1/2/3, dRAID and mirror vdevs, including degraded and partial reads that return the readable bytes plus a list of gaps and parity-rebuilt ranges. See `COPYRIGHT` for its status and the repository README for how to install and test it.

## Mirror copy tags

`dissect.zfs.mirror.read_block()` and `read_block_tolerant()` try DVA 0 on child 0 first. `MirrorRead.recovered` lists the bytes of the block served from any other copy (child 0 missing, its read failed, or its copy failed the block checksum) as `(block-relative offset, length, detail, verdict)`, with verdict `"block checksum verified"` when the blkptr's checksum verified the served block and `"unverified copy"` otherwise (the strings of `dissect.zfs.raidz.VERDICTS`). Bytes from the first copy get no entry, and the tags change neither the bytes nor the gaps.
