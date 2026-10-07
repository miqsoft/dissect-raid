"""Minimal, standalone GPT partition-table reader used ONLY by the test suite.

dissect.zfs's current scope explicitly excludes partition-table parsing (label.py's module
docstring: callers are expected to hand it a stream over the ZFS partition/vdev only, e.g. via
dissect.volume). But this project's real corpus fixtures (testbed/corpus/c4_zfs_raidz2/*) are
raw *whole-disk* images, and ZFS on Linux auto-partitions whole-disk vdevs it's given (a GPT
with one big data partition, plus a small ~8MiB reserved partition at the end) -- so real-corpus
tests need *something* to locate the actual vdev's byte range before they can hand a stream to
dissect.zfs.label.

This intentionally does NOT depend on dissect.volume's GPT parser: cross-checking against it
during development surfaced a suspected off-by-one in that package's reported partition size
(reported partition size was exactly 512 bytes -- one sector -- short of `(last_lba - first_lba
+ 1) * 512`, which is what the GPT spec's inclusive LBA range means and what the on-disk ZFS
label offsets in this corpus actually require to parse correctly). Rather than depend on that
possibly-buggy value, this reads the GPT header/entries directly, by hand, per the plain GPT
spec.
"""

from __future__ import annotations

import struct
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO

SECTOR_SIZE = 512
GPT_SIGNATURE = b"EFI PART"


@dataclass
class GptEntry:
    type_guid: bytes
    part_guid: bytes
    first_lba: int
    last_lba: int
    name: str

    @property
    def offset(self) -> int:
        return self.first_lba * SECTOR_SIZE

    @property
    def size(self) -> int:
        """Size in bytes, per the GPT spec's *inclusive* last_lba."""
        return (self.last_lba - self.first_lba + 1) * SECTOR_SIZE


def read_gpt_entries(fh: BinaryIO) -> list[GptEntry]:
    fh.seek(1 * SECTOR_SIZE)
    hdr = fh.read(SECTOR_SIZE)
    if hdr[:8] != GPT_SIGNATURE:
        raise ValueError(f"Not a GPT header at LBA1 (got {hdr[:8]!r})")

    entry_lba, entry_count, entry_size = struct.unpack_from("<QII", hdr, 72)

    fh.seek(entry_lba * SECTOR_SIZE)
    raw = fh.read(entry_count * entry_size)

    entries = []
    for i in range(entry_count):
        e = raw[i * entry_size : (i + 1) * entry_size]
        type_guid = e[0:16]
        if type_guid == b"\x00" * 16:
            continue
        part_guid = e[16:32]
        first_lba, last_lba = struct.unpack_from("<QQ", e, 32)
        name = e[56:128].decode("utf-16-le", errors="ignore").rstrip("\x00")
        entries.append(GptEntry(type_guid, part_guid, first_lba, last_lba, name))
    return entries


def find_zfs_partition(path: Path) -> GptEntry:
    """Return the GPT entry for the largest partition on ``path`` (the ZFS data partition --
    the other one ZFS creates for a whole-disk vdev is a small ~8MiB reserved partition).
    """
    with path.open("rb") as fh:
        entries = read_gpt_entries(fh)
    if not entries:
        raise ValueError(f"No GPT partitions found on {path}")
    return max(entries, key=lambda e: e.size)
