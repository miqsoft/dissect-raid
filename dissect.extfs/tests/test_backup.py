"""The backup superblock / group-descriptor fallback.

Images (tests/data, built with mke2fs 1.47.0 -d, no mount; recipe: an image script in the evaluation
repository), each holding /hello.txt and /dir/payload.bin:
  ext4_csum_1k  48 MiB, 1 KiB blocks, 6 groups (backups 1, 3, 5), metadata_csum
  ext4_csum_4k  160 MiB, 4 KiB blocks, 2 groups (backup 1), metadata_csum
  ext2_nocsum_1k 48 MiB, 1 KiB blocks, 6 groups (backups 1, 3, 5), no metadata_csum, no gdt_csum
"""

from __future__ import annotations

import gzip
import hashlib
import io
import struct

import pytest

from dissect.extfs import ExtFS, backup
from dissect.extfs.exceptions import Error
from tests.conftest import absolute_path

PAYLOAD_SHA256 = "20a67d3352e15495dbbe5e355327b5f7245cf88445f7912eceec331f9a14e019"
HELLO = b"hello backup superblock\n"


def _img(name: str) -> bytearray:
    with gzip.open(absolute_path(f"data/{name}.bin.gz"), "rb") as fh:
        return bytearray(fh.read())


class Flaky(io.RawIOBase):
    """A seekable view of `data` whose reads raise OSError when they touch a bad range (like a ddrescue gap)."""

    def __init__(self, data: bytes, bad: list[tuple[int, int]]):
        self.data = bytes(data)
        self.bad = bad
        self.pos = 0
        self.failures = []

    def seekable(self) -> bool:
        return True

    def readable(self) -> bool:
        return True

    def seek(self, pos: int, whence: int = 0) -> int:
        self.pos = pos if whence == 0 else (self.pos + pos if whence == 1 else len(self.data) + pos)
        return self.pos

    def tell(self) -> int:
        return self.pos

    def read(self, n: int = -1) -> bytes:
        if n is None or n < 0:
            n = len(self.data) - self.pos
        n = max(0, min(n, len(self.data) - self.pos))
        for b, ln in self.bad:
            if self.pos < b + ln and b < self.pos + n:
                self.failures.append((self.pos, n))
                raise OSError(f"simulated bad sector [{self.pos}:{self.pos + n})")
        out = self.data[self.pos : self.pos + n]
        self.pos += n
        return out


def _check_files(fs: ExtFS) -> None:
    assert fs.get("/hello.txt").open().read() == HELLO
    assert hashlib.sha256(fs.get("/dir/payload.bin").open().read()).hexdigest() == PAYLOAD_SHA256


def _geometry(data: bytes) -> tuple[int, int, int]:
    sb = data[1024:2048]
    bs = 1024 << struct.unpack_from("<I", sb, 0x18)[0]
    return bs, struct.unpack_from("<I", sb, 0x20)[0], struct.unpack_from("<I", sb, 0x14)[0]


def _sb_off(data: bytes, g: int) -> int:
    bs, bpg, fdb = _geometry(data)
    return 1024 if g == 0 else (g * bpg + fdb) * bs


def _gdt_off(data: bytes, g: int) -> int:
    bs, bpg, fdb = _geometry(data)
    return (g * bpg + fdb + 1) * bs


@pytest.mark.parametrize("name", ["ext4_csum_1k", "ext4_csum_4k", "ext2_nocsum_1k"])
def test_no_trigger_unchanged(name: str) -> None:
    data = _img(name)
    fs = ExtFS(io.BytesIO(bytes(data)))
    _check_files(fs)
    assert fs.backup_used == []


@pytest.mark.parametrize("name", ["ext4_csum_1k", "ext4_csum_4k", "ext2_nocsum_1k"])
def test_primary_superblock_unreadable(name: str) -> None:
    data = _img(name)
    ref = ExtFS(io.BytesIO(bytes(data)))
    fh = Flaky(data, [(1024, 1024)])
    fs = ExtFS(fh)
    _check_files(fs)
    (info,) = fs.backup_used
    assert info["structure"] == "superblock"
    assert info["backup_group"] == 1
    assert info["block_size"] == ref.block_size
    assert info["verified_by"] == (
        "metadata_csum crc32c" if "csum" in name and "nocsum" not in name else "3 agreeing copies (no metadata_csum)"
    )
    # geometry equals the primary's; only the counters / group number / checksum may differ
    for field in ("s_blocks_count_lo", "s_inodes_count", "s_blocks_per_group", "s_inodes_per_group", "s_uuid",
                  "s_feature_compat", "s_feature_incompat", "s_feature_ro_compat", "s_inode_size", "s_desc_size"):
        assert getattr(fs.sb, field) == getattr(ref.sb, field)
    assert fs.sb.s_block_group_nr == 1
    # seed probes: found at group 1 of the image's own block size; 5 probes at every other block size
    assert info["seed_probes"] == 1 + 5 * 6


def test_csum_skips_a_copy_whose_checksum_fails() -> None:
    data = _img("ext4_csum_1k")
    o = _sb_off(data, 1)
    data[o + 0x100] ^= 0xFF  # inside the copy, checksum no longer verifies
    fs = ExtFS(Flaky(data, [(1024, 1024)]))
    _check_files(fs)
    assert fs.backup_used[0]["backup_group"] == 3
    assert fs.backup_used[0]["copies_used"] == 2


def test_csum_all_copies_bad_refuses() -> None:
    data = _img("ext4_csum_1k")
    for g in (1, 3, 5):
        data[_sb_off(data, g) + 0x100] ^= 0xFF
    with pytest.raises(OSError, match="simulated bad sector"):
        ExtFS(Flaky(data, [(1024, 1024)]))


def test_csum_verified_copies_disagree_refuses() -> None:
    data = _img("ext4_csum_1k")
    o = _sb_off(data, 3)
    # a different, but self-consistent copy: change a field and re-seal its checksum
    data[o + 0x78] ^= 0x01  # s_volume_name[0]
    data[o + 0x3FC : o + 0x400] = struct.pack("<I", backup.crc32c_raw(0xFFFFFFFF, bytes(data[o : o + 0x3FC])))
    with pytest.raises(OSError, match="simulated bad sector"):
        ExtFS(Flaky(data, [(1024, 1024)]))


def test_nocsum_needs_two_agreeing_copies() -> None:
    data = _img("ext2_nocsum_1k")
    bad = [(1024, 1024), (_sb_off(data, 3), 1024), (_sb_off(data, 5), 1024)]
    with pytest.raises(OSError, match="simulated bad sector"):
        ExtFS(Flaky(data, bad))  # only group 1's copy is readable
    fs = ExtFS(Flaky(data, bad[:2]))  # groups 1 and 5 readable and agreeing
    _check_files(fs)
    assert fs.backup_used[0]["verified_by"] == "2 agreeing copies (no metadata_csum)"


def test_nocsum_disagreeing_copies_refuse() -> None:
    data = _img("ext2_nocsum_1k")
    data[_sb_off(data, 5) + 0x78] ^= 0x01
    with pytest.raises(OSError, match="simulated bad sector"):
        ExtFS(Flaky(data, [(1024, 1024)]))


def test_bad_magic_is_not_a_trigger() -> None:
    data = _img("ext4_csum_1k")
    data[1024 + 0x38] ^= 0xFF
    with pytest.raises(Error, match="magic mismatch"):
        ExtFS(io.BytesIO(bytes(data)))


def test_no_backup_on_a_one_group_fs_refuses() -> None:
    with gzip.open(absolute_path("data/ext4.bin.gz"), "rb") as fh:
        data = fh.read()
    with pytest.raises(OSError, match="simulated bad sector"):
        ExtFS(Flaky(data, [(1024, 1024)]))


@pytest.mark.parametrize("name", ["ext4_csum_1k", "ext4_csum_4k", "ext2_nocsum_1k"])
def test_primary_gdt_unreadable(name: str) -> None:
    data = _img(name)
    bs, _, fdb = _geometry(data)
    fh = Flaky(data, [((fdb + 1) * bs, bs)])
    fs = ExtFS(fh)
    assert fs.backup_used == []
    _check_files(fs)
    assert fs.backup_used
    assert {i["structure"] for i in fs.backup_used} == {"group_descriptor"}
    assert all(i["backup_group"] == 1 for i in fs.backup_used)
    ref = ExtFS(io.BytesIO(bytes(data)))
    for i in fs.backup_used:
        a, b = fs._read_group_desc(i["group"]), ref._read_group_desc(i["group"])
        assert (a.bg_inode_table_lo, a.bg_block_bitmap_lo, a.bg_inode_bitmap_lo) == (
            b.bg_inode_table_lo, b.bg_block_bitmap_lo, b.bg_inode_bitmap_lo)


def test_gdt_csum_all_copies_bad_refuses() -> None:
    data = _img("ext4_csum_1k")
    bs, _, fdb = _geometry(data)
    for g in (1, 3, 5):
        data[_gdt_off(data, g) + 0x0] ^= 0x01  # group 0's descriptor in every backup table
    fs = ExtFS(Flaky(data, [((fdb + 1) * bs, bs)]))
    with pytest.raises(OSError, match="simulated bad sector"):
        fs.get("/hello.txt").open().read()


def test_gdt_nocsum_needs_two_agreeing_copies() -> None:
    data = _img("ext2_nocsum_1k")
    bs, _, fdb = _geometry(data)
    primary = ((fdb + 1) * bs, bs)
    bad = [primary, (_gdt_off(data, 3), bs), (_gdt_off(data, 5), bs)]
    fs = ExtFS(Flaky(data, bad))
    with pytest.raises(OSError, match="simulated bad sector"):
        fs.get("/hello.txt").open().read()
    data[_gdt_off(data, 5)] ^= 0x01
    fs = ExtFS(Flaky(data, [primary]))
    with pytest.raises(OSError, match="simulated bad sector"):
        fs.get("/hello.txt").open().read()


def test_superblock_and_gdt_both_unreadable() -> None:
    data = _img("ext4_csum_4k")
    fs = ExtFS(Flaky(data, [(0, 8192)]))
    _check_files(fs)
    assert [i["structure"] for i in fs.backup_used][0] == "superblock"
    assert {i["structure"] for i in fs.backup_used[1:]} == {"group_descriptor"}


def test_short_read_is_not_a_trigger() -> None:
    with pytest.raises(EOFError):
        ExtFS(io.BytesIO(b"\x00" * 1500))
