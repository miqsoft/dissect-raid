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

Result on the RAID-Z survivor sets past the limit (RAID-Z1, RAID-Z3, 4- and 8-member RAID-Z2, 493 sets): no wrong byte and no unmarked loss in any set. Against the per-position bound, 224 of the 491 sets with a non-zero bound are exact (2 with `fd2e`), and 63.7 % of the bound is returned (7.5 % with `fd2e`). The remaining shortfall comes from metadata or indirect blocks lost with the members.
