# dissect.zfs

An independent, unofficial `dissect`-style package for ZFS pools: vdev labels and uberblocks, pool and vdev topology, and block reads from RAID-Z1/2/3, dRAID and mirror vdevs, including degraded and partial reads that return the readable bytes plus a list of gaps and parity-rebuilt ranges. See `COPYRIGHT` for its status and the repository README for how to install and test it.

## Mirror copy tags

`dissect.zfs.mirror.read_block()` and `read_block_tolerant()` try DVA 0 on child 0 first. `MirrorRead.recovered` lists the bytes of the block served from any other copy (child 0 missing, its read failed, or its copy failed the block checksum) as `(block-relative offset, length, detail, verdict)`, with verdict `"block checksum verified"` when the blkptr's checksum verified the served block and `"unverified copy"` otherwise (the strings of `dissect.zfs.raidz.VERDICTS`). Bytes from the first copy get no entry, and the tags change neither the bytes nor the gaps.

## Zero padding past the end of a file

A file's last record is written whole and zero-padded past the file's end. Given the file size (`raidz.eof_known_sectors`), `raidz.read_row_tolerant(known_zero=...)` and `DraidStream(eof_known_zero=...)` take the unreadable 512-byte pieces wholly past the end, in an uncompressed block, as known zeros, so that parity can rebuild other unreadable bytes of the block. Such a rebuild is served if it leaves no gap and the block checksum verifies it (verdict `"block checksum verified"`). If other bytes of the block stay lost, the block checksum cannot decide. The rebuild is then served only when the caller says the block is not encrypted (`known_zero_unverified=True`, or a third field `True` in the dRAID entry), no spare parity disagrees and every readable padding piece of the block reads as zero. Each rebuilt range then keeps the row's own verdict, `"parity cross-check agrees"` or `"unverifiable rebuild"`, never `"block checksum verified"`, and the remaining bytes stay gaps. `raidz.SERVE_UNVERIFIED_EOF_PADDING = False` turns this case off.
