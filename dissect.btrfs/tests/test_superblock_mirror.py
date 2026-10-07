"""A device whose primary superblock (64 KiB) cannot be read is opened from its mirror copy.

Earlier versions of dissect.btrfs refused the whole filesystem when one device's primary superblock held an
unreadable sector (and when the primary on every device did), although each device carries a second copy
at 64 MiB. The reader now does what btrfs-progs does when it recovers a device's superblock: it reads the
mirror copies inside the device and takes the valid one with the highest generation. A primary that reads
is used as before. A device with no readable copy is an absent device (excluded member_metadata_unreadable,
read degraded within the profile's tolerance); with no device left the reader raises SuperblockUnreadableError,
a MetadataError (a refusal of the reader), instead of a bare OSError.
"""

from __future__ import annotations

import gzip
import io
from functools import cache
from pathlib import Path

import pytest

from dissect.btrfs.btrfs import Btrfs
from dissect.btrfs.exceptions import MetadataError, SuperblockUnreadableError
from tests.test_btrfs import assert_test_data

RAID1 = ["btrfs-raid1-1.bin.gz", "btrfs-raid1-2.bin.gz"]
PRIMARY = (0x10000, 0x10000 + 4096)
MIRROR = (64 << 20, (64 << 20) + 4096)


@cache
def _fixture(name: str) -> bytes:
    with gzip.open(Path(__file__).parent / "_data" / name, "rb") as f:
        return f.read()


class Unreadable(io.RawIOBase):
    """``data`` whose reads overlapping any ``[start, end)`` of ``bad`` raise OSError (an unreadable sector)."""

    def __init__(self, data: bytes, bad: list[tuple[int, int]]):
        self._b = io.BytesIO(data)
        self._bad = bad

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def seek(self, off: int, whence: int = io.SEEK_SET) -> int:
        return self._b.seek(off, whence)

    def tell(self) -> int:
        return self._b.tell()

    def read(self, size: int = -1) -> bytes:
        start = self._b.tell()
        end = start + (size if size is not None and size >= 0 else len(self._b.getbuffer()) - start)
        for s, e in self._bad:
            if start < e and end > s:
                raise OSError(f"simulated bad sector: read [{start}:{end}) overlaps [{s}:{e})")
        return self._b.read(size)

    def readinto(self, b) -> int:
        data = self.read(len(b))
        b[: len(data)] = data
        return len(data)


def test_primary_unreadable_on_one_device_uses_mirror() -> None:
    fs = Btrfs([Unreadable(_fixture(RAID1[0]), [PRIMARY]), io.BytesIO(_fixture(RAID1[1]))])
    assert list(fs.superblock_fallback) == [0]
    assert fs.superblock_fallback[0].startswith("superblock copy at 0x4000000 used; primary superblock at 0x10000")
    assert "simulated bad sector" in fs.superblock_fallback[0]
    assert fs.excluded_inputs == []
    assert_test_data(fs)


def test_primary_unreadable_on_every_device_uses_mirrors() -> None:
    fs = Btrfs([Unreadable(_fixture(n), [PRIMARY]) for n in RAID1])
    assert sorted(fs.superblock_fallback) == [0, 1]
    assert_test_data(fs)


def test_every_copy_unreadable_on_one_device_drops_it() -> None:
    fs = Btrfs([Unreadable(_fixture(RAID1[0]), [PRIMARY, MIRROR]), io.BytesIO(_fixture(RAID1[1]))])
    assert fs.excluded_inputs == [[0, "member_metadata_unreadable"]]
    assert list(fs.superblock_unreadable) == [0]
    assert fs.member_identity[0] == {"input": 0, "configuration_id": None, "slot": None, "member_id": None,
                                     "generation": None}
    assert sorted(fs.devices) == [2]
    assert_test_data(fs)  # RAID1: the other device holds every byte


def test_every_copy_unreadable_everywhere_is_a_metadata_refusal() -> None:
    with pytest.raises(SuperblockUnreadableError) as exc:
        Btrfs([Unreadable(_fixture(n), [PRIMARY, MIRROR]) for n in RAID1])
    assert isinstance(exc.value, MetadataError)
    assert isinstance(exc.value, OSError)  # as the bare read error before
    assert (exc.value.offset, exc.value.length) == (0x10000, 4096)
    assert str(exc.value).startswith("superblock unreadable on every copy: OSError: simulated bad sector")


def test_readable_primary_unchanged() -> None:
    fs = Btrfs([io.BytesIO(_fixture(n)) for n in RAID1])
    assert fs.superblock_fallback == {}
    assert_test_data(fs)
