"""Tests for dissect.zfs.draid_stream.

Two kinds, and they falsify different things:

  * SYNTHETIC (always run). A writer lays blocks down with ``compute_block_rows``' own column map
    and XOR parity, then the reader is asked for them back with children removed. This cannot catch
    a wrong LAYOUT (writer and reader share it); it pins the degraded-read logic: reconstruction
    within nparity, column-granular partial credit beyond it, failures localised exactly, and no
    wrong byte ever returned outside a reported failure.
  * REAL CORPUS (skipped when absent). The evaluation corpus's ``c5_zfs_draid/clean_bigfile`` -- a real
    draid1:3d:5c:1s pool written by OpenZFS 2.2 -- read through the block list ``zdb`` printed for
    the 64 MiB file (tests/_data/draid_bigfile_blockmap.json). Here the LAYOUT is what is being
    tested, against two oracles the reader does not share: every block's fletcher-4 must equal the
    checksum in its own block pointer, and the whole file's sha256 must equal the fixture's
    pre-RAID ground truth. Block 369 straddles the group-48/49 boundary, so the two-row split is
    exercised on real media.
"""

from __future__ import annotations

import os
import hashlib
import itertools
import json
from pathlib import Path

import pytest
from dissect.util.stream import RelativeStream

from dissect.zfs.draid import VDEV_DRAID_ROWHEIGHT, DraidConfig
from dissect.zfs.draid_stream import (
    DraidBlock,
    DraidStream,
    compute_block_rows,
    draid_asize,
    draid_asize_to_psize,
    fletcher4,
)
from dissect.zfs.exceptions import RAIDZError

SECTOR = 4096
CFG = DraidConfig(children=5, nparity=1, ndata=3, nspares=1, ngroups=1, ashift=12)


# ------------------------------------------------------------------------------ arithmetic

def test_asize_of_a_128k_block_is_what_zdb_prints():
    # zdb on the real pool: every 128K L0 of bigfile.bin is "0:<off>:2c000 20000L/20000P".
    assert draid_asize(CFG, 0x20000) == 0x2C000
    assert draid_asize_to_psize(CFG, 0x2C000) == 11 * 3 * SECTOR


def test_fletcher4_known_vector():
    # two little-endian words of 1: a=1,2  b=1,3  c=1,4  d=1,5
    assert fletcher4(b"\x01\x00\x00\x00" * 2) == (2, 3, 4, 5)
    with pytest.raises(RAIDZError):
        fletcher4(b"\x00" * 3)


def test_a_128k_block_is_one_column_major_row():
    (row,) = compute_block_rows(CFG, 0, 0x20000)
    sizes = [c.size // SECTOR for c in row.rmap.columns]
    # q = 32 // 3 = 10, r = 2, bc = r + nparity = 3: columns 0..2 carry 11 sectors, column 3 carries 10.
    assert sizes == [11, 11, 11, 10]
    assert sum(c.size for c in row.rmap.data_columns) == 0x20000
    assert row.rmap.columns[0].map_index == 0  # parity first
    assert len({c.devidx for c in row.rmap.columns}) == CFG.groupwidth
    assert {c.offset for c in row.rmap.columns} == {0}


def test_misaligned_dva_is_rejected():
    with pytest.raises(RAIDZError):
        compute_block_rows(CFG, SECTOR, 0x20000)


def test_block_straddling_a_group_boundary_is_two_rows():
    stride = CFG.groupwidth * SECTOR
    off = CFG.groupsz - 5 * stride  # 5 rows = 15 data sectors fit before the boundary
    first, second = compute_block_rows(CFG, off, 0x20000)
    assert first.data_size == 15 * SECTOR
    assert second.abd_offset == 15 * SECTOR and second.data_size == 17 * SECTOR
    assert second.io_offset == CFG.groupsz
    assert second.perm == first.perm + 1  # ngroups == 1: the next group is the next permutation
    assert {c.offset for c in second.rmap.columns} == {VDEV_DRAID_ROWHEIGHT}


def test_wrap_moves_the_tail_columns_one_rowheight_down():
    """Groupwidth 3 over ndisks 4: group 1 starts at disk 3, so its columns 1 and 2 wrap.

    Transcribes vdev_draid_map_alloc_row()'s ``if (i == wrap) physical_offset += ROWHEIGHT``. No
    corpus fixture has groupwidth < ndisks, so this is checked against the source's statement only.
    """
    cfg = DraidConfig(children=5, nparity=1, ndata=2, nspares=1, ngroups=1, ashift=12)
    group1 = cfg.groupsz
    (row,) = compute_block_rows(cfg, group1, 2 * SECTOR)
    assert row.groupstart == 3
    base = row.rmap.columns[0].offset
    assert [c.offset - base for c in row.rmap.columns] == [0, VDEV_DRAID_ROWHEIGHT, VDEV_DRAID_ROWHEIGHT]


# ------------------------------------------------------------------------------ synthetic

class _Sparse:
    """A sector-sparse read/write file, so a synthetic child can span two groups cheaply."""

    def __init__(self):
        self.sectors: dict[int, bytes] = {}
        self.pos = 0

    def write_at(self, offset: int, data: bytes) -> None:
        assert offset % SECTOR == 0 and len(data) % SECTOR == 0
        for i in range(0, len(data), SECTOR):
            self.sectors[(offset + i) // SECTOR] = data[i: i + SECTOR]

    def seek(self, pos: int, whence: int = 0) -> int:
        self.pos = pos
        return pos

    def read(self, n: int) -> bytes:
        out = bytearray()
        pos = self.pos
        while len(out) < n:
            idx, within = divmod(pos, SECTOR)
            chunk = self.sectors.get(idx, bytes(SECTOR))[within:]
            chunk = chunk[: n - len(out)]
            out += chunk
            pos += len(chunk)
        self.pos = pos
        return bytes(out)


def _xor(chunks: list[bytes], size: int) -> bytes:
    acc = 0
    for c in chunks:
        acc ^= int.from_bytes(c.ljust(size, b"\x00"), "little")
    return acc.to_bytes(size, "little")


def _write_block(children: dict[int, _Sparse], cfg: DraidConfig, dva: int, data: bytes) -> None:
    for row in compute_block_rows(cfg, dva, len(data)):
        pos = row.abd_offset
        cols = []
        for col in row.rmap.data_columns:
            cols.append(data[pos: pos + col.size])
            pos += col.size
        psz = row.rmap.columns[0].size
        children[row.rmap.columns[0].devidx].write_at(row.rmap.columns[0].offset, _xor(cols, psz))
        for col, chunk in zip(row.rmap.data_columns, cols, strict=False):
            children[col.devidx].write_at(col.offset, chunk)


@pytest.fixture(scope="module")
def synthetic():
    stride = CFG.groupwidth * SECTOR
    dvas = [0, draid_asize(CFG, 0x20000), CFG.groupsz - 5 * stride]  # the third one straddles
    sizes = [0x20000, 0x8000, 0x20000]
    payload = [hashlib.sha256(str(i).encode()).digest() * (s // 32) for i, s in enumerate(sizes)]
    payload = [bytes((b + i) & 0xFF for i, b in enumerate(p)) for p in payload]
    children = {i: _Sparse() for i in range(CFG.children)}
    for dva, p in zip(dvas, payload, strict=False):
        _write_block(children, CFG, dva, p)
    blocks = [DraidBlock(d, s) for d, s in zip(dvas, sizes, strict=False)]
    return children, blocks, b"".join(payload)


def _assert_honest(result, truth: bytes) -> None:
    """No wrong byte outside a reported failure, and the failures are disjoint."""
    assert len(result.data) == len(truth)
    pos = 0
    for f in sorted(result.failures):
        assert f.offset >= pos, "overlapping failure ranges"
        assert result.data[pos: f.offset] == truth[pos: f.offset], f"wrong byte in [{pos}, {f.offset})"
        pos = f.offset + f.length
    assert result.data[pos:] == truth[pos:], f"wrong byte after {pos}"


def test_all_children_read_back_exactly(synthetic):
    children, blocks, truth = synthetic
    res = DraidStream(CFG, children, blocks).read_partial(0, len(truth))
    assert res.data == truth and res.failures == [] and res.recovered == []


@pytest.mark.parametrize("gone", range(CFG.children))
def test_one_child_missing_is_fully_reconstructed(synthetic, gone):
    children, blocks, truth = synthetic
    kids = {i: fh for i, fh in children.items() if i != gone}
    res = DraidStream(CFG, kids, blocks).read_partial(0, len(truth))
    assert res.failures == []
    assert res.data == truth


@pytest.mark.parametrize("gone", range(CFG.children))
def test_recovered_is_exactly_the_missing_childs_data_columns(synthetic, gone):
    children, blocks, truth = synthetic
    kids = {i: fh for i, fh in children.items() if i != gone}
    s = DraidStream(CFG, kids, blocks)
    res = s.read_partial(0, len(truth))
    on_gone = sum(c.size for i in range(len(blocks)) for row in s.block_rows(i)
                  for c in row.rmap.data_columns if c.devidx == gone)
    assert sum(r.length for r in res.recovered) == on_gone


@pytest.mark.parametrize("gone", list(itertools.combinations(range(CFG.children), 2)))
def test_two_children_missing_is_partial_and_honest(synthetic, gone):
    children, blocks, truth = synthetic
    kids = {i: fh for i, fh in children.items() if i not in gone}
    res = DraidStream(CFG, kids, blocks).read_partial(0, len(truth))
    _assert_honest(res, truth)
    failed = sum(f.length for f in res.failures)
    # A row whose spare slot is one of the two gone children loses only one column and must come
    # back whole; the others lose some data. Either way no row loses everything unless both gone
    # children carried data in it.
    for index in range(len(blocks)):
        for row in DraidStream(CFG, kids, blocks).block_rows(index):
            used = {c.devidx for c in row.rmap.columns}
            if len(used & set(gone)) <= 1:
                start = sum(b.psize for b in blocks[:index]) + row.abd_offset
                assert not any(f.offset < start + row.data_size and f.offset + f.length > start
                               for f in res.failures)
    assert failed < len(truth)


def test_one_survivor_returns_only_its_own_data_columns(synthetic):
    children, blocks, truth = synthetic
    keep = 2
    res = DraidStream(CFG, {keep: children[keep]}, blocks).read_partial(0, len(truth))
    _assert_honest(res, truth)
    direct = 0
    for index in range(len(blocks)):
        for row in DraidStream(CFG, {}, blocks).block_rows(index):
            direct += sum(c.size for c in row.rmap.data_columns if c.devidx == keep)
    assert len(truth) - sum(f.length for f in res.failures) == direct


def test_read_partial_subrange_offsets_are_absolute(synthetic):
    children, blocks, truth = synthetic
    kids = {i: fh for i, fh in children.items() if i not in (0, 1)}
    s = DraidStream(CFG, kids, blocks)
    lo, hi = 1000, len(truth) - 777
    res = s.read_partial(lo, hi - lo)
    assert len(res.data) == hi - lo
    for f in res.failures:
        assert lo <= f.offset and f.offset + f.length <= hi
    full = s.read_partial(0, len(truth))
    assert res.data == full.data[lo:hi]


# ------------------------------------------------------------------------------ real corpus

CORPUS = Path(os.environ.get("RAID_CORPUS", "corpus"), "c5_zfs_draid/clean_bigfile")
BLOCKMAP = Path(__file__).parent / "_data" / "draid_bigfile_blockmap.json"
GROUNDTRUTH_SHA256 = "e1402fcdd29c662c8943e87e6e4313c64ab0a37dd424f482855510fa565e3579"
VDEV_LABEL_START_SIZE = 4 << 20


@pytest.fixture(scope="module")
def real():
    if not all((CORPUS / f"disk{i}.raw").is_file() for i in range(5)):
        pytest.skip(f"c5_zfs_draid/clean_bigfile corpus not available at {CORPUS}")
    from tests._util.gpt import find_zfs_partition

    doc = json.loads(BLOCKMAP.read_text())
    fhs, children = [], {}
    for i in range(5):
        path = CORPUS / f"disk{i}.raw"
        part = find_zfs_partition(path)
        fh = path.open("rb")  # READ-ONLY; the corpus is never opened writable
        fhs.append(fh)
        children[i] = RelativeStream(fh, part.offset + VDEV_LABEL_START_SIZE,
                                     part.size - VDEV_LABEL_START_SIZE)
    blocks = [DraidBlock(b["dva_offset"], b["psize"]) for b in doc["blocks"]]
    perms = CFG.perms()
    yield children, blocks, doc, perms
    for fh in fhs:
        fh.close()


def test_real_bigfile_every_block_matches_its_own_blkptr_checksum(real):
    children, blocks, doc, perms = real
    s = DraidStream(CFG, children, blocks, perms)
    whole = hashlib.sha256()
    straddlers = 0
    for i, b in enumerate(doc["blocks"]):
        straddlers += len(s.block_rows(i)) == 2
        res = s.read_block_partial(i)
        assert res.failures == []
        assert list(fletcher4(res.data)) == b["fletcher4"], f"block {i} fails its own checksum"
        whole.update(res.data)
    assert straddlers >= 1  # the group-boundary split is exercised on real media
    assert whole.hexdigest() == GROUNDTRUTH_SHA256


@pytest.mark.parametrize("gone", [0, 4])
def test_real_bigfile_one_child_missing_is_exact(real, gone):
    children, blocks, _doc, perms = real
    kids = {i: fh for i, fh in children.items() if i != gone}
    res = DraidStream(CFG, kids, blocks, perms).read_partial(0, 64 << 20)
    assert res.failures == []
    assert res.recovered  # something had to be reconstructed
    assert hashlib.sha256(res.data).hexdigest() == GROUNDTRUTH_SHA256


def test_real_bigfile_spares_decide_what_survives_two_missing_children(real):
    """Past the limit, WHICH two children are gone decides the outcome -- not how many.

    bigfile.bin's blocks live in permutation rows 48 and 49 only. Row 48 puts parity on child 2 and
    data on 3, 4, 1, leaving child 0 as its (empty) distributed spare; row 49 puts parity on 3 and
    data on 4, 0, 2, leaving child 1 as its spare. So losing children {0, 1} -- two members of a
    draid1 -- costs every row exactly one column and the file comes back whole, while losing
    {2, 3} costs every row two columns and only the surviving data columns come back.
    """
    children, blocks, _doc, perms = real
    s = DraidStream(CFG, {}, blocks, perms)
    spares = set()
    for i in range(len(blocks)):
        for row in s.block_rows(i):
            spares.add((row.perm, frozenset(range(5)) - {c.devidx for c in row.rmap.columns}))
    assert spares == {(48, frozenset({0})), (49, frozenset({1}))}

    kids = {i: fh for i, fh in children.items() if i not in (0, 1)}
    res = DraidStream(CFG, kids, blocks, perms).read_partial(0, 64 << 20)
    assert res.failures == []
    assert hashlib.sha256(res.data).hexdigest() == GROUNDTRUTH_SHA256

    gt = CORPUS / "bigfile.bin.groundtruth.bin"
    if not gt.is_file():
        pytest.skip("no ground-truth bytes to score the {2, 3} case against")
    kids = {i: fh for i, fh in children.items() if i not in (2, 3)}
    res = DraidStream(CFG, kids, blocks, perms).read_partial(0, 64 << 20)
    assert res.failures and not res.recovered
    _assert_honest(res, gt.read_bytes())


def test_real_bigfile_l1_indirect_block_matches_its_checksum(real):
    """The file's one L1 indirect block (lz4-compressed, psize 0x6000) reads back through the same
    path and matches the checksum its parent pointer (in the dnode) records."""
    children, _blocks, doc, perms = real
    (ind,) = doc["indirect"]
    s = DraidStream(CFG, children, [DraidBlock(ind["dva_offset"], ind["psize"])], perms)
    assert draid_asize(CFG, ind["psize"]) == ind["asize"]
    res = s.read_partial(0, ind["psize"])
    assert res.failures == []
    assert list(fletcher4(res.data)) == ind["fletcher4"]
