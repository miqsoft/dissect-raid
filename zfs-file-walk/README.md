# ZFS file walk from the surviving members (fd2f)

On ZFS, the file walk of the Dissect extension (from the pool's root through the dnodes and indirect blocks to each file's data blocks) runs in these scripts on top of `dissect.zfs`. The paper calls them the evaluation scripts that walk a file's block pointers.

`fd2f` changes how the walk reads a RAID-Z data block that lost more than p columns when members are missing. Before (`fd2e`), such a block was left in a gap as a whole, because its checksum cannot confirm a partial block. With `fd2f`, an uncompressed file data block is read per position, as on the unreadable-sector path (`dissect.zfs.raidz.read_row_tolerant`):

- bytes of surviving data columns are returned as read,
- positions with at most p unknown columns are rebuilt from parity and tagged as rebuilt,
- every other byte is a gap with a reason (unknown columns against p),
- 512-byte sectors wholly past the file's end and alignment padding past the block's physical size count as known zeros,
- a block rebuilt in full must still match its checksum.

Metadata blocks (dnodes, indirect blocks, ZAPs, object sets) are unchanged: the walk uses them only whole and with a matching checksum.

`fd2f` is switched on by the head-set marker in `_fixarm.py` (`PERPOS_HEADS`). With it off, the output is byte-identical to `fd2e` (checked on 493 survivor sets). `FD2F_PERPOS.patch` is the diff against `fd2e`.

Result on the RAID-Z survivor sets past the limit (RAID-Z1, RAID-Z3, 4- and 8-member RAID-Z2, 493 sets): no wrong byte and no unmarked loss in any set. Two of the 493 sets have a per-position bound of zero, so the paper counts 491: 224 of them are exact (2 with `fd2e`), and 63 % of the recoverable bytes (the per-position bound) are returned (63.1 %; 7.4 % with `fd2e`). On the 480 of these sets whose bound comes from the per-position rescore alone, that is without the 11 four-member RAID-Z2 sets, whose bound comes from a separate ceiling score, the share is 63.7 % (7.5 % with `fd2e`). The remaining shortfall comes from metadata or indirect blocks lost with the members.

The scripts import only one another, `dissect.zfs`, `numpy` and `lz4`; they need no other folder. The path `testbed/raidcorpusgen/experiments/` in `_load_pinned` of the entry shim (the `_shim_e4z_*` file) is only the file name recorded for the two modules it reads from this folder; it would be read (with `git show`) only if an entry of `PINS` named a commit, and none does.
