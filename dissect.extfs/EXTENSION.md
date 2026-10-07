# dissect.extfs — RAID-recovery extension

Base: upstream fox-it/dissect.extfs tag `3.15` (b6d907c).

Changes:

- Backup superblock / group-descriptor fallback: when the primary superblock or a primary group-descriptor read raises `OSError`, use a backup copy from the sparse_super / sparse_super2 groups, but only a verified one: with `metadata_csum` its own crc32c checksum must verify; without it, at least two readable copies must agree. Otherwise the primary's `OSError` is raised again (the refusal is unchanged). No unreadable primary = byte-identical to 3.15. Code: `dissect/extfs/backup.py`, two `try/except OSError` in `dissect/extfs/extfs.py`; `ExtFS.backup_used` lists every copy used. Tests: `tests/test_backup.py` (images `tests/data/ext4_csum_1k`, `ext4_csum_4k`, `ext2_nocsum_1k`). TSK counterpart: `tsk/fs/ext2fs.cpp` in the TSK extension.
