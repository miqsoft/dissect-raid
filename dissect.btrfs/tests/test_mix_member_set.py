"""Member-set identity of ``Btrfs(fhs, configuration=None)``.

Synthetic mixed member sets built from the RAID1 test fixture by patching only the 4096-byte primary
superblock of in-memory copies (an overlay; the fixture is never written):

* "array B" = the fixture with every dev_uuid in its superblocks replaced (dev_item.uuid and the
  sys_chunk_array stripes), so A and B share the fsid but name different device sets;
* duplicate devid at an older generation (newest must win), equal generation with different bytes
  (refused), the same image twice, a foreign dev_uuid, an unparsable sys_chunk_array.

The chunk-tree DEV_ITEM path (a device holding no SYSTEM chunk) needs a real array with
``-m raid1`` on three devices; it uses the evaluation corpus ``c4_btrfs_raid5_m1/clean_realistic``
(opened "rb", patched only in an overlay) and is skipped when that corpus is absent.
"""

from __future__ import annotations

import gzip
import hashlib
import io
import os
import re
from functools import cache
from pathlib import Path

import pytest

from dissect.btrfs import Btrfs, MemberSetError
from dissect.btrfs.c_btrfs import c_btrfs
from dissect.btrfs.exceptions import Error
from tests.test_btrfs import assert_test_data

SB = c_btrfs.BTRFS_SUPER_INFO_OFFSET
SB_SIZE = 4096
GEN_OFF = 0x48
DEV_ITEM_OFF = 0xC9
DEV_UUID_OFF = DEV_ITEM_OFF + 0x42
LABEL_OFF = 0x12B
SYS_CHUNK_ARRAY_OFF = 0x32B

CID_RE = re.compile(r"^btrfs:[0-9a-f]{32}/devset:[0-9a-f]{16}$")


class Overlay(io.RawIOBase):
    """Read-only view of ``base`` with byte ``patches`` ({offset: bytes}) laid over it."""

    def __init__(self, base, patches: dict[int, bytes] | None = None):
        self._base = base
        self._patches = sorted((patches or {}).items())
        base.seek(0, io.SEEK_END)
        self._size = base.tell()
        self._pos = 0

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        if whence == io.SEEK_SET:
            self._pos = offset
        elif whence == io.SEEK_CUR:
            self._pos += offset
        else:
            self._pos = self._size + offset
        return self._pos

    def tell(self) -> int:
        return self._pos

    def read(self, n: int = -1) -> bytes:
        if n is None or n < 0:
            n = self._size - self._pos
        n = max(0, min(n, self._size - self._pos))
        self._base.seek(self._pos)
        buf = bytearray(self._base.read(n))
        for off, data in self._patches:
            lo, hi = max(off, self._pos), min(off + len(data), self._pos + len(buf))
            if lo < hi:
                buf[lo - self._pos : hi - self._pos] = data[lo - off : hi - off]
        self._pos += len(buf)
        return bytes(buf)


@cache
def _fixture(name: str) -> bytes:
    with gzip.open(Path(__file__).parent / "_data" / name, "rb") as f:
        return f.read()


def _sb(raw: bytes) -> bytearray:
    return bytearray(raw[SB : SB + SB_SIZE])


def _member(name: str, edit=None) -> Overlay:
    raw = _fixture(name)
    sb = _sb(raw)
    if edit is not None:
        edit(sb)
    return Overlay(io.BytesIO(raw), {SB: bytes(sb)})


def _uuids(raw_sb: bytes) -> set[bytes]:
    parsed = c_btrfs.btrfs_super_block(bytes(raw_sb))
    out = {bytes(parsed.dev_item.uuid)}
    buf = io.BytesIO(bytes(parsed.sys_chunk_array)[: parsed.sys_chunk_array_size])
    while buf.tell() < parsed.sys_chunk_array_size:
        c_btrfs.btrfs_disk_key(buf)
        for stripe in c_btrfs.btrfs_chunk(buf).stripe:
            out.add(bytes(stripe.dev_uuid))
    return out


RAID1 = ["btrfs-raid1-1.bin.gz", "btrfs-raid1-2.bin.gz"]


def _all_uuids() -> set[bytes]:
    out = set()
    for name in RAID1:
        out |= _uuids(_sb(_fixture(name)))
    return out


def _array_b_edit(sb: bytearray) -> None:
    """Replace every dev_uuid of the array (in this superblock) by a derived one: a second array, same fsid."""
    for old in _all_uuids():
        new = hashlib.sha256(b"array-B" + old).digest()[:16]
        start = 0
        while (i := sb.find(old, start)) >= 0:
            sb[i : i + 16] = new
            start = i + 16


def _set_generation(gen: int):
    def edit(sb: bytearray) -> None:
        sb[GEN_OFF : GEN_OFF + 8] = gen.to_bytes(8, "little")

    return edit


def _generation(name: str) -> int:
    return int.from_bytes(_sb(_fixture(name))[GEN_OFF : GEN_OFF + 8], "little")


def _dev_uuid(name: str) -> str:
    return bytes(_sb(_fixture(name))[DEV_UUID_OFF : DEV_UUID_OFF + 16]).hex()


def test_single_array_only_one() -> None:
    fs = Btrfs([_member(n) for n in RAID1])
    assert fs.configuration_selected_by == "only_one"
    assert len(fs.configuration_ids) == 1
    assert CID_RE.match(fs.selected_configuration_id)
    assert fs.excluded_inputs == []
    assert [m["input"] for m in fs.member_identity] == [0, 1]
    assert [m["slot"] for m in fs.member_identity] == [1, 2]
    assert all(m["configuration_id"] == fs.selected_configuration_id for m in fs.member_identity)
    assert fs.member_verification == {0: "sys_chunk_array", 1: "sys_chunk_array"}
    assert_test_data(fs)


def test_configuration_id_definition() -> None:
    fs = Btrfs([_member(n) for n in RAID1])
    sb = c_btrfs.btrfs_super_block(bytes(_sb(_fixture(RAID1[0]))))
    pairs = set()
    buf = io.BytesIO(bytes(sb.sys_chunk_array)[: sb.sys_chunk_array_size])
    while buf.tell() < sb.sys_chunk_array_size:
        c_btrfs.btrfs_disk_key(buf)
        for s in c_btrfs.btrfs_chunk(buf).stripe:
            pairs.add(f"{s.devid}:{bytes(s.dev_uuid).hex()}")
    digest = hashlib.sha256("\n".join(sorted(pairs)).encode()).hexdigest()[:16]
    assert fs.selected_configuration_id == f"btrfs:{bytes(sb.fsid).hex()}/devset:{digest}"


def test_same_fsid_two_devsets_refused() -> None:
    fhs = [_member(n) for n in RAID1] + [_member(n, _array_b_edit) for n in RAID1]
    with pytest.raises(MemberSetError) as exc:
        Btrfs(fhs)
    e = exc.value
    assert isinstance(e, ValueError)
    assert isinstance(e, Error)
    ids = sorted({m["configuration_id"] for m in e.member_identity})
    assert len(ids) == 2
    assert ids[0].split("/")[0] == ids[1].split("/")[0]  # same fsid
    assert e.reason == f"multiple_configurations(n=2: {ids[0]}, {ids[1]})"
    assert str(e) == e.reason
    assert e.configuration_ids == ids


def test_caller_selects_configuration() -> None:
    a = Btrfs([_member(n) for n in RAID1]).selected_configuration_id
    fhs = [_member(n, _array_b_edit) for n in RAID1] + [_member(n) for n in RAID1]
    fs = Btrfs(fhs, configuration=a)
    assert fs.configuration_selected_by == "caller"
    assert fs.selected_configuration_id == a
    b = next(i for i in fs.configuration_ids if i != a)
    assert fs.excluded_inputs == [[0, f"other_configuration({b})"], [1, f"other_configuration({b})"]]
    assert fs.devices == {1: fhs[2], 2: fhs[3]}
    assert_test_data(fs)


def test_configuration_not_found() -> None:
    fhs = [_member(n) for n in RAID1]
    cid = Btrfs(fhs).selected_configuration_id
    missing = "btrfs:" + "0" * 32 + "/devset:" + "0" * 16
    with pytest.raises(MemberSetError) as exc:
        Btrfs(fhs, configuration=missing)
    assert exc.value.reason == f"configuration_not_found({missing}; present: {cid})"


def test_substitute_member_from_other_array_refused() -> None:
    # A minus member 2, plus B's member 2: B's member names B's device set -> two configurations.
    fhs = [_member(RAID1[0]), _member(RAID1[1], _array_b_edit)]
    with pytest.raises(MemberSetError, match=r"^multiple_configurations\(n=2: "):
        Btrfs(fhs)


@pytest.mark.parametrize("older_first", [True, False])
def test_duplicate_devid_newest_generation_wins(older_first: bool) -> None:
    gen = _generation(RAID1[1])
    newer = _member(RAID1[1])
    older = _member(RAID1[1], _set_generation(gen - 1))
    fhs = [_member(RAID1[0]), older, newer] if older_first else [_member(RAID1[0]), newer, older]
    fs = Btrfs(fhs)
    old_i = 1 if older_first else 2
    assert fs.excluded_inputs == [[old_i, f"superseded_duplicate(devid 2 generation {gen - 1} < {gen})"]]
    assert fs.devices[2] is newer
    assert fs.sb.generation == gen
    assert_test_data(fs)


def test_duplicate_devid_equal_generation_different_bytes_refused() -> None:
    def relabel(sb: bytearray) -> None:
        sb[LABEL_OFF] ^= 0x01

    fhs = [_member(RAID1[0]), _member(RAID1[1]), _member(RAID1[1], relabel)]
    with pytest.raises(MemberSetError) as exc:
        Btrfs(fhs)
    assert exc.value.reason == "slot_claimed_twice(devid 2: inputs 1, 2)"


def test_same_image_twice_is_identical_duplicate() -> None:
    fhs = [_member(RAID1[0]), _member(RAID1[1]), _member(RAID1[1])]
    fs = Btrfs(fhs)
    assert fs.excluded_inputs == [[2, "identical_duplicate(devid 2: input 2 == input 1)"]]
    assert fs.devices[2] is fhs[1]


def test_foreign_dev_uuid_excluded() -> None:
    foreign = hashlib.sha256(b"foreign").digest()[:16]

    def edit(sb: bytearray) -> None:
        sb[DEV_UUID_OFF : DEV_UUID_OFF + 16] = foreign

    fhs = [_member(RAID1[0]), _member(RAID1[1], edit)]
    fs = Btrfs(fhs)  # RAID1 survives on member 1 alone
    assert fs.excluded_inputs == [
        [1, f"foreign_member(input 1: dev_uuid {foreign.hex()} != anchor {_dev_uuid(RAID1[1])})"]
    ]
    assert sorted(fs.devices) == [1]
    assert_test_data(fs)


def test_unparsable_sys_chunk_array_is_unlabeled() -> None:
    def edit(sb: bytearray) -> None:
        sb[SYS_CHUNK_ARRAY_OFF + 8] = 0x01  # first disk key's type byte: no longer CHUNK_ITEM

    fhs = [_member(RAID1[0]), _member(RAID1[1], edit)]
    fs = Btrfs(fhs)
    assert fs.member_identity[1]["configuration_id"] is None
    assert fs.excluded_inputs == [[1, "unlabeled_unplaced"]]
    assert sorted(fs.devices) == [1]


def test_invalid_magic_keeps_pre_existing_error() -> None:
    def edit(sb: bytearray) -> None:
        sb[0x40:0x48] = b"\x00" * 8

    with pytest.raises(Error, match="Invalid btrfs superblock"):
        Btrfs([_member(RAID1[0]), _member(RAID1[1], edit)])


# --- chunk-tree DEV_ITEM path: a device that holds no SYSTEM chunk (real corpus, -m raid1 on 3 devices)

CORPUS = Path(os.environ.get("RAID_CORPUS", "corpus"))
M1 = CORPUS / "c4_btrfs_raid5_m1" / "clean_realistic"


@pytest.fixture
def m1_files():
    paths = [M1 / f"disk{i}.raw" for i in range(3)]
    if not all(p.exists() for p in paths):
        pytest.skip(f"corpus not present: {M1}")
    fhs = [p.open("rb") for p in paths]  # never writable
    yield fhs
    for f in fhs:
        f.close()


def test_member_without_system_chunk_verified_by_chunk_tree(m1_files) -> None:
    fs = Btrfs(m1_files)
    assert fs.excluded_inputs == []
    assert fs.member_verification[0] == "chunk_tree_dev_item"
    assert fs.member_verification[1] == fs.member_verification[2] == "sys_chunk_array"
    assert sorted(fs.devices) == [1, 2, 3]


def test_member_without_system_chunk_foreign_uuid_excluded(m1_files) -> None:
    f0 = m1_files[0]
    f0.seek(SB)
    sb = bytearray(f0.read(SB_SIZE))
    genuine = bytes(sb[DEV_UUID_OFF : DEV_UUID_OFF + 16]).hex()
    foreign = hashlib.sha256(b"foreign-m1").digest()[:16]
    sb[DEV_UUID_OFF : DEV_UUID_OFF + 16] = foreign
    fhs = [Overlay(f0, {SB: bytes(sb)}), m1_files[1], m1_files[2]]
    fs = Btrfs(fhs)
    assert fs.excluded_inputs == [[0, f"foreign_member(input 0: dev_uuid {foreign.hex()} != anchor {genuine})"]]
    assert sorted(fs.devices) == [2, 3]
    assert not any(s.fh is fhs[0] for c in fs._logical_fh.chunks for s in c.stripes)
