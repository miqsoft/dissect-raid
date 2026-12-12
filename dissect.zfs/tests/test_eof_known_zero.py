"""EOF known zeros: the zero padding after a file's EOF, taken as known when rebuilding (read_row_tolerant's
``known_zero``; DraidStream's ``eof_known_zero``).

A file's last ZFS record is written whole; with compression off, the bytes after EOF are stored zeros
and the block checksum covers them. Where an unreadable data sector lies wholly past EOF next to an
unreadable in-file sector, the reader without the mask counts more than nparity unknown columns at
that position and reports the in-file sector lost, although the padding is known. These tests pin:

- synthetic RAID-Z1/2/3 rows and dRAID rows that are solvable ONLY with the mask: served exactly,
  with the block checksum verified;
- the checksum-mismatch case (the "padding" holds non-zero bytes): the old gap stays, marked;
- no checksum: the old gap stays, marked;
- a piece that straddles EOF is never used; the mask never changes a row that has no gap;
- no mask: byte-identical to the reader before the mask was added (a pinned git revision), over random damage;
- the committed RAID-Z3 case (bad-sector sweep, c4_zfs_raidz3 / clean_realistic / overlap_control), in its
  real geometry (block psize, EOF, damage windows) with synthetic content.
"""

from __future__ import annotations

import hashlib
import importlib.util
import random
import subprocess
import sys
from pathlib import Path

import pytest

from dissect.zfs import draid_stream as ds
from dissect.zfs import raidz
from dissect.zfs.draid import DraidConfig
from dissect.zfs.draid_stream import DraidBlock, DraidStream, compute_block_rows

SECTOR = 4096
ASHIFT = 12


class _Mem:
    """A sparse in-memory child: unwritten bytes read as zeros; ``bad`` byte ranges raise OSError."""

    def __init__(self):
        self.pieces: dict[int, bytes] = {}  # 512-byte pieces, sparse (child offsets reach GiBs)
        self.bad: list[tuple[int, int]] = []
        self.pos = 0

    def write_at(self, off: int, data: bytes) -> None:
        assert off % 512 == 0 and len(data) % 512 == 0
        for i in range(0, len(data), 512):
            self.pieces[(off + i) // 512] = bytes(data[i: i + 512])

    def seek(self, pos: int, whence: int = 0) -> int:
        self.pos = pos
        return pos

    def read(self, n: int) -> bytes:
        a, b = self.pos, self.pos + n
        for s, e in self.bad:
            if s < b and e > a:
                raise OSError(f"simulated bad sector [{s}:{e})")
        out = bytearray()
        pos = a
        while pos < b:
            idx, within = divmod(pos, 512)
            chunk = self.pieces.get(idx, bytes(512))[within: within + (b - pos)]
            out += chunk
            pos += len(chunk)
        self.pos = b
        return bytes(out)


def _write_row(children: dict[int, _Mem], rmap: raidz.RaidzMap, data: bytes) -> None:
    """Write a row's data columns and its P/Q/R, computed with the reader's own syndromes."""
    pos, views = 0, {}
    for col in rmap.data_columns:
        chunk = data[pos: pos + col.size]
        children[col.devidx].write_at(col.offset, chunk)
        views[col.devidx] = raidz._StaticReader(chunk, col.offset)
        pos += col.size
    for p in range(rmap.nparity):
        pc = rmap.columns[p]
        children[pc.devidx].write_at(pc.offset, raidz._syndrome_present_power(rmap, views, pc.size, p))


def _payload(n: int, seed: int) -> bytes:
    h = hashlib.sha256(str(seed).encode()).digest()
    return bytes((h[i % 32] + i * 7 + (i >> 9)) & 0xFF for i in range(n))


def _cksum(data: bytes) -> tuple[int, int, int, int]:
    return raidz.fletcher4(data)


def _raidz_case(nparity: int, ndata: int = 3, q: int = 4, eof: int | None = None, pad: bytes | None = None):
    """One RAID-Z block (psize = ndata * q sectors) whose file ends at ``eof`` (row-relative); the
    bytes after EOF are zeros (or ``pad`` repeated, for the mismatch case)."""
    dcols = nparity + ndata
    psize = ndata * q * SECTOR
    rmap = raidz.compute_row_map(0, psize, ASHIFT, dcols, nparity)
    if eof is None:
        eof = psize - SECTOR - 1000  # the last data column's last sector is wholly past EOF
    data = bytearray(_payload(eof, nparity) + bytes(psize - eof))
    if pad is not None:
        for i in range(eof, psize):
            data[i] = pad[i % len(pad)]
    children = {i: _Mem() for i in range(dcols)}
    _write_row(children, rmap, bytes(data))
    return rmap, children, bytes(data), eof


def _bad(children, col, lo, hi):
    children[col.devidx].bad.append((col.offset + lo, col.offset + hi))


def _damage_last_position(rmap, children):
    """At the last sector position: the last data column (wholly past EOF), the first data column
    (in the file) and nparity - 1 parity columns unreadable: nparity + 1 unknown without the mask."""
    k = rmap.columns[-1].size - SECTOR
    dcols = rmap.data_columns
    _bad(children, dcols[-1], k, k + SECTOR)
    _bad(children, dcols[0], k, k + SECTOR)
    for p in range(1, rmap.nparity):
        _bad(children, rmap.columns[p], k, k + SECTOR)
    return k


def _in_file(failures, eof):
    return sorted((o, min(o + n, eof) - o) for o, n, _ in failures if o < eof)


@pytest.mark.parametrize("nparity", [1, 2, 3])
def test_raidz_solvable_only_with_the_mask_is_served_exact(nparity):
    rmap, children, truth, eof = _raidz_case(nparity)
    k = _damage_last_position(rmap, children)
    verify = raidz.make_blkptr_verifier(_cksum(truth))
    data0, fail0, _ = raidz.read_row_tolerant(rmap, children, SECTOR, verify)
    assert _in_file(fail0, eof) == [(k, SECTOR)]  # column 0's last sector: lost without the mask
    known = raidz.eof_known_sectors(rmap, eof)
    assert known and all(mi >= nparity for mi, _ in known)
    out: list = []
    data, fail, detail = raidz.read_row_tolerant(rmap, children, SECTOR, verify, out, known_zero=known)
    assert fail == []
    assert data == truth
    assert "EOF zero padding" in detail and detail.endswith("block checksum verified")
    assert "block checksum verified (reconstruction from" in detail
    assert (k, SECTOR) in out  # column 0's sector is labelled rebuilt
    # the known pieces themselves are not "rebuilt": nothing past EOF is in rebuilt_out
    assert all(o + n <= eof or o >= eof for o, n in out)
    assert not any(o >= eof for o, n in out)


@pytest.mark.parametrize("nparity", [1, 2, 3])
def test_raidz_checksum_mismatch_keeps_the_old_gap(nparity):
    # the bytes after EOF are NOT zero: taking them as zeros rebuilds column 0 wrongly
    rmap, children, truth, eof = _raidz_case(nparity, pad=b"\x5a\xa5")
    _damage_last_position(rmap, children)
    verify = raidz.make_blkptr_verifier(_cksum(truth))
    old = raidz.read_row_tolerant(rmap, children, SECTOR, verify)
    new = raidz.read_row_tolerant(rmap, children, SECTOR, verify, [], known_zero=raidz.eof_known_sectors(rmap, eof))
    assert new[0] == old[0]
    assert new[2] == old[2]
    assert [(o, n) for o, n, _ in new[1]] == [(o, n) for o, n, _ in old[1]]
    marked = [r for _o, _n, r in new[1] if raidz.EOF_KNOWN_ZERO_NOT_SERVED in r]
    assert marked and all("rejected (the block checksum matches no reconstruction)" in r for r in marked)
    assert all(r.startswith(o) for (_a, _b, r), (_c, _d, o) in zip(new[1], old[1], strict=True))
    # the marker never reads as a rebuild-rejection class (the evaluation harness's write-hole reason classes)
    assert not any(raidz.REBUILD_CKSUM_MISMATCH in r or raidz.PARITY_INCONSISTENT in r for r in marked)


def test_raidz_no_checksum_keeps_the_old_gap():
    rmap, children, truth, eof = _raidz_case(2)
    _damage_last_position(rmap, children)
    old = raidz.read_row_tolerant(rmap, children, SECTOR, None)
    new = raidz.read_row_tolerant(rmap, children, SECTOR, None, known_zero=raidz.eof_known_sectors(rmap, eof))
    assert new[0] == old[0] and new[2] == old[2]
    assert [(o, n) for o, n, _ in new[1]] == [(o, n) for o, n, _ in old[1]]
    assert any("no block checksum" in r and raidz.EOF_KNOWN_ZERO_NOT_SERVED in r for _o, _n, r in new[1])


def test_raidz_unknown_checksum_algorithm_keeps_the_old_gap():
    rmap, children, truth, eof = _raidz_case(1)
    _damage_last_position(rmap, children)
    verify = raidz.make_blkptr_verifier(_cksum(truth), ())  # calibrated to nothing: cannot decide
    old = raidz.read_row_tolerant(rmap, children, SECTOR, verify)
    new = raidz.read_row_tolerant(rmap, children, SECTOR, verify, known_zero=raidz.eof_known_sectors(rmap, eof))
    assert new[0] == old[0]
    assert [(o, n) for o, n, _ in new[1]] == [(o, n) for o, n, _ in old[1]]
    assert any("cannot decide" in r for _o, _n, r in new[1])


def test_eof_known_sectors_never_includes_a_straddling_piece():
    rmap = raidz.compute_row_map(0, 3 * 4 * SECTOR, ASHIFT, 5, 2)
    eof = 3 * 4 * SECTOR - SECTOR - 1000
    known = raidz.eof_known_sectors(rmap, eof)
    pos = {c.map_index: sum(d.size for d in rmap.data_columns if d.map_index < c.map_index)
           for c in rmap.data_columns}
    starts = sorted(pos[mi] + lo for mi, lo in known)
    assert starts[0] == (eof // 512 + 1) * 512  # the piece holding EOF (eof % 512 != 0) is left out
    assert all(s >= eof for s in starts)
    assert raidz.eof_known_sectors(rmap, 3 * 4 * SECTOR) == frozenset()
    # data_size bounds it (a dRAID row's data)
    assert all(pos[mi] + lo + 512 <= eof + 2048 for mi, lo in raidz.eof_known_sectors(rmap, eof, eof + 2048))


@pytest.mark.parametrize("nparity", [1, 2, 3])
def test_a_straddling_piece_is_never_taken_as_known(nparity):
    rmap, children, truth, eof = _raidz_case(nparity, eof=3 * 4 * SECTOR - SECTOR - 1000)
    # only the 512-byte piece that holds EOF is bad, on nparity + 1 columns (incl. the EOF column)
    col_eof = rmap.data_columns[-1]
    lo = (eof - (rmap.data_columns[-1].size * 0 + sum(c.size for c in rmap.data_columns[:-1]))) // 512 * 512
    _bad(children, col_eof, lo, lo + 512)
    _bad(children, rmap.data_columns[0], lo, lo + 512)
    for p in range(1, nparity):
        _bad(children, rmap.columns[p], lo, lo + 512)
    verify = raidz.make_blkptr_verifier(_cksum(truth))
    old = raidz.read_row_tolerant(rmap, children, SECTOR, verify)
    new = raidz.read_row_tolerant(rmap, children, SECTOR, verify, known_zero=raidz.eof_known_sectors(rmap, eof))
    assert old[1]  # past nparity at that piece
    assert new == old  # nothing known was unreadable: the result without the mask, byte for byte


def test_mask_does_not_touch_a_row_without_gaps():
    rmap, children, truth, eof = _raidz_case(2)
    k = rmap.columns[-1].size - SECTOR
    _bad(children, rmap.data_columns[-1], k, k + SECTOR)  # one unreadable, past EOF: within nparity
    verify = raidz.make_blkptr_verifier(_cksum(truth))
    out_a, out_b = [], []
    a = raidz.read_row_tolerant(rmap, children, SECTOR, verify, out_a)
    b = raidz.read_row_tolerant(rmap, children, SECTOR, verify, out_b, known_zero=raidz.eof_known_sectors(rmap, eof))
    assert a == b and out_a == out_b and a[1] == []


def test_absent_child_with_known_pieces():
    # the column wholly past EOF sits on an ABSENT child; plus nparity bad columns at the last position
    rmap, children, truth, eof = _raidz_case(2)
    k = rmap.columns[-1].size - SECTOR
    kids = dict(children)
    kids[rmap.data_columns[-1].devidx] = None
    # the absent column also holds in-file bytes in sectors 0..k-1: unknown there
    _bad(children, rmap.data_columns[0], k, k + SECTOR)
    _bad(children, rmap.columns[1], k, k + SECTOR)
    verify = raidz.make_blkptr_verifier(_cksum(truth))
    old = raidz.read_row_tolerant(rmap, kids, SECTOR, verify)
    assert _in_file(old[1], eof)
    new = raidz.read_row_tolerant(rmap, kids, SECTOR, verify, [], known_zero=raidz.eof_known_sectors(rmap, eof))
    assert new[1] == [] and new[0] == truth


# ------------------------------------------------------------------------------ dRAID

def _draid_case(cfg: DraidConfig, psize: int, eof: int, pad: bytes | None = None):
    rows = compute_block_rows(cfg, 0, psize)
    data = bytearray(_payload(eof, 99) + bytes(psize - eof))
    if pad is not None:
        for i in range(eof, psize):
            data[i] = pad[i % len(pad)]
    children = {i: _Mem() for i in range(cfg.children)}
    for row in rows:
        _write_row(children, row.rmap, bytes(data[row.abd_offset: row.abd_offset + row.data_size]))
    return rows, children, bytes(data)


DRAID1 = DraidConfig(children=5, nparity=1, ndata=3, nspares=1, ngroups=1, ashift=12)
DRAID2 = DraidConfig(children=6, nparity=2, ndata=3, nspares=1, ngroups=1, ashift=12)


def _draid_damage(rows, children):
    rmap = rows[-1].rmap
    k = rmap.columns[-1].size - SECTOR
    _bad(children, rmap.data_columns[-1], k, k + SECTOR)
    _bad(children, rmap.data_columns[0], k, k + SECTOR)
    for p in range(1, rmap.nparity):
        _bad(children, rmap.columns[p], k, k + SECTOR)
    return rows[-1].abd_offset + k


@pytest.mark.parametrize("cfg", [DRAID1, DRAID2], ids=["draid1", "draid2"])
def test_draid_solvable_only_with_the_mask_is_served_exact(cfg):
    psize = cfg.ndata * 4 * SECTOR
    eof = psize - SECTOR - 1000
    rows, children, truth = _draid_case(cfg, psize, eof)
    lost = _draid_damage(rows, children)
    blocks = [DraidBlock(0, psize)]
    old = DraidStream(cfg, children, blocks).read_partial(0, psize)
    assert [(f.offset, f.length) for f in old.failures if f.offset < eof] == [(lost, SECTOR)]
    verify = raidz.make_blkptr_verifier(_cksum(truth))
    new = DraidStream(cfg, children, blocks, eof_known_zero=[(eof, verify)]).read_partial(0, psize)
    assert new.failures == []
    assert new.data == truth
    assert any(r.offset <= lost < r.offset + r.length for r in new.recovered)
    assert all(r.detail.endswith("; block checksum verified") for r in new.recovered)


@pytest.mark.parametrize("cfg", [DRAID1, DRAID2], ids=["draid1", "draid2"])
def test_draid_checksum_mismatch_keeps_the_old_gap(cfg):
    psize = cfg.ndata * 4 * SECTOR
    eof = psize - SECTOR - 1000
    rows, children, truth = _draid_case(cfg, psize, eof, pad=b"\x01\x02\x03")
    _draid_damage(rows, children)
    blocks = [DraidBlock(0, psize)]
    old = DraidStream(cfg, children, blocks).read_partial(0, psize)
    verify = raidz.make_blkptr_verifier(_cksum(truth))
    new = DraidStream(cfg, children, blocks, eof_known_zero=[(eof, verify)]).read_partial(0, psize)
    assert new.data == old.data and new.recovered == old.recovered
    assert [(f.offset, f.length) for f in new.failures] == [(f.offset, f.length) for f in old.failures]
    marked = [f for f in new.failures if raidz.EOF_KNOWN_ZERO_NOT_SERVED in f.reason]
    assert marked and all("the block checksum rejects the rebuild" in f.reason for f in marked)
    assert any(f.offset < eof for f in marked)  # the in-file gap carries the marker


def test_draid_none_entry_and_no_mask_are_the_old_stream():
    cfg = DRAID1
    psize = cfg.ndata * 4 * SECTOR
    eof = psize - SECTOR - 1000
    rows, children, truth = _draid_case(cfg, psize, eof)
    _draid_damage(rows, children)
    blocks = [DraidBlock(0, psize)]
    a = DraidStream(cfg, children, blocks).read_partial(0, psize)
    b = DraidStream(cfg, children, blocks, eof_known_zero=[None]).read_partial(0, psize)
    assert a == b
    with pytest.raises(ValueError):
        DraidStream(cfg, children, blocks, eof_known_zero=[])


# ------------------------------------------------------------------------------ no mask == baseline reader

BASELINE_REV = "2e6c629"


def _load_old(rel: str, name: str):
    root = Path(__file__).resolve().parents[1]
    try:
        src = subprocess.run(["git", "-C", str(root), "show", f"{BASELINE_REV}:{rel}"], capture_output=True, text=True,
                             check=True).stdout
    except (OSError, subprocess.CalledProcessError):
        pytest.skip(f"git show {BASELINE_REV}:{rel} not available")
    path = Path(__file__).resolve().parent / "_data" / f"_baseline_old_{name}.py"
    path.write_text(src)
    try:
        spec = importlib.util.spec_from_file_location(f"_baseline_old_{name}", path)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = mod
        spec.loader.exec_module(mod)
    finally:
        path.unlink()
    return mod


def _random_damage(rng, rmap, children, n_windows):
    for _ in range(n_windows):
        col = rng.choice(rmap.columns)
        if col.size == 0:
            continue
        lo = rng.randrange(0, col.size // 512) * 512
        n = rng.choice([512, 1024, SECTOR, 2 * SECTOR])
        _bad(children, col, lo, min(col.size, lo + n))


def test_no_mask_is_byte_identical_to_baseline_raidz():
    old = _load_old("dissect/zfs/raidz.py", "raidz")
    rng = random.Random(20261006)
    n_diff_mask = 0
    for trial in range(240):
        nparity = 1 + trial % 3
        rmap, children, truth, eof = _raidz_case(nparity, ndata=2 + trial % 4, q=1 + trial % 5,
                                                 eof=None)
        _random_damage(rng, rmap, children, 1 + trial % 6)
        verify = raidz.make_blkptr_verifier(_cksum(truth)) if trial % 2 else None
        for absent in (None, rng.choice(rmap.columns).devidx):
            kids = dict(children)
            if absent is not None:
                kids[absent] = None
            out_old, out_new, out_empty = [], [], []
            r_old = old.read_row_tolerant(rmap, kids, SECTOR, verify, out_old)
            r_new = raidz.read_row_tolerant(rmap, kids, SECTOR, verify, out_new)
            r_empty = raidz.read_row_tolerant(rmap, kids, SECTOR, verify, out_empty, known_zero=frozenset())
            assert r_new == r_old and out_new == out_old, trial
            assert r_empty == r_old and out_empty == out_old, trial
            # with the mask: never a wrong byte outside the gaps, and gap-free only if exact
            out_m = []
            r_m = raidz.read_row_tolerant(rmap, kids, SECTOR, verify, out_m,
                                          known_zero=raidz.eof_known_sectors(rmap, eof))
            if r_m[1] == [] and r_old[1] != []:
                n_diff_mask += 1
                assert r_m[0] == truth
            if r_m[0] != r_old[0]:
                # changed only where gaps closed; never a wrong byte outside the gaps (a rebuild the block
                # checksum cannot decide is served with its parity verdict: SERVE_UNVERIFIED_EOF_PADDING)
                gap = bytearray(len(truth))
                for o, n, _r in r_m[1]:
                    gap[o: o + n] = b"\x01" * n
                assert all(gap[i] or r_m[0][i] == truth[i] for i in range(len(truth)))
                assert r_m[1] == [] or raidz.SERVE_UNVERIFIED_EOF_PADDING
    assert n_diff_mask > 0  # the random damage did exercise the mask


def test_no_mask_is_byte_identical_to_baseline_draid():
    old = _load_old("dissect/zfs/draid_stream.py", "draid_stream")
    rng = random.Random(7)
    for trial in range(60):
        cfg = (DRAID1, DRAID2)[trial % 2]
        psize = cfg.ndata * (1 + trial % 4) * SECTOR
        eof = psize - rng.randrange(1, psize // 2)
        rows, children, truth = _draid_case(cfg, psize, eof)
        for row in rows:
            _random_damage(rng, row.rmap, children, 1 + trial % 4)
        blocks = [DraidBlock(0, psize)]
        a = old.DraidStream(cfg, children, blocks).read_partial(0, psize)
        b = DraidStream(cfg, children, blocks).read_partial(0, psize)
        assert (a.data, a.failures, a.recovered) == (b.data, b.failures, b.recovered), trial


# ------------------------------------------------------------------------------ committed RAID-Z3 case

def test_committed_raidz3_padding_case_geometry():
    """Bad-sector sweep, c4_zfs_raidz3 / clean_realistic / overlap_control (16 KiB over-reported by
    the readers without the mask). Its real geometry -- filled in from the committed layout and damage
    spec in the evaluation repository -- with synthetic content."""
    case = _COMMITTED_RAIDZ3
    rmap = raidz.compute_row_map(case["dva_offset"], case["psize"], case["ashift"], case["dcols"], 3)
    sector = 1 << case["ashift"]
    eof = case["eof"]
    data = _payload(eof, 3) + bytes(case["psize"] - eof)
    children = {i: _Mem() for i in range(case["dcols"])}
    _write_row(children, rmap, data)
    for devidx, lo, hi in case["bad"]:  # child-relative byte ranges
        children[devidx].bad.append((lo, hi))
    verify = raidz.make_blkptr_verifier(_cksum(data))
    old = raidz.read_row_tolerant(rmap, children, sector, verify)
    lost = [(o, min(o + n, eof) - o) for o, n, _ in old[1] if o < eof]
    assert sum(n for _o, n in lost) == case["over_reported_bytes"]
    assert [(31850496 + o, n) for o, n in lost] == [(31887360, 16384)]  # the file range cell_truth removed
    new = raidz.read_row_tolerant(rmap, children, sector, verify, [], known_zero=raidz.eof_known_sectors(rmap, eof))
    assert new[1] == [] and new[0] == data


#: The committed bad-sector cell: the evaluation repository's artifacts for c4_zfs_raidz3/clean_realistic/
#: overlap_control -- zfs_blocks_evidence.json block 243 (the file's last block: file_off 31850496, DVA
#: 7102660608, psize = lsize = 131072, fletcher4), file size 31945032 (EOF 94536 bytes into the block), and
#: the unfinished ranges of disk0..3.map that meet the block's columns (child offsets = image offset - 1 MiB
#: GPT partition - 4 MiB label reserve). Scorer truth (cell_truth.json): the 16 KiB at file
#: [31887360:31903744) are recoverable; the readers without the mask report them lost.
_COMMITTED_RAIDZ3 = {
    "dva_offset": 7102660608, "psize": 131072, "ashift": 12, "dcols": 5, "eof": 94536,
    "bad": [(0, 1420570624, 1420587008), (1, 1420570624, 1420587008), (2, 1420570624, 1420587008),
            (3, 1420558336, 1420562432), (3, 1420566528, 1420582912)],
    "over_reported_bytes": 16384,
}


# ------------------------------------------------------------------------------ uncalibrated checksum

def test_uncalibrated_known_zero_verifier_serves_on_a_match_only():
    # every block of a small file damaged: the caller could not calibrate the algorithm (verify -> None),
    # but a match of the rebuilt data with the block pointer's checksum words under a supported
    # algorithm proves it
    rmap, children, truth, eof = _raidz_case(2)
    _damage_last_position(rmap, children)
    verify = raidz.make_blkptr_verifier(_cksum(truth), ())
    kz = raidz.make_known_zero_verifier(_cksum(truth), ())
    out = []
    data, fail, detail = raidz.read_row_tolerant(rmap, children, SECTOR, verify, out,
                                                 known_zero=raidz.eof_known_sectors(rmap, eof), known_zero_verify=kz)
    assert fail == [] and data == truth and detail.endswith("block checksum verified")
    assert kz.matched == "fletcher4"
    # a non-match decides nothing: not served
    rmap, children, truth, eof = _raidz_case(2, pad=b"\x77")
    _damage_last_position(rmap, children)
    kz = raidz.make_known_zero_verifier(_cksum(truth), ())
    old = raidz.read_row_tolerant(rmap, children, SECTOR, verify)
    new = raidz.read_row_tolerant(rmap, children, SECTOR, verify, known_zero=raidz.eof_known_sectors(rmap, eof),
                                  known_zero_verify=kz)
    assert new[0] == old[0] and [f[:2] for f in new[1]] == [f[:2] for f in old[1]]
    assert any("cannot decide" in f[2] for f in new[1])
    # calibrated: the plain blkptr verifier
    assert raidz.make_known_zero_verifier(_cksum(truth), ("fletcher4",))(truth) is True


def test_uncalibrated_known_zero_verifier_on_draid():
    cfg = DRAID1
    psize = cfg.ndata * 4 * SECTOR
    eof = psize - SECTOR - 1000
    rows, children, truth = _draid_case(cfg, psize, eof)
    _draid_damage(rows, children)
    kz = raidz.make_known_zero_verifier(_cksum(truth), ())
    new = DraidStream(cfg, children, [DraidBlock(0, psize)], eof_known_zero=[(eof, kz)]).read_partial(0, psize)
    assert new.failures == [] and new.data == truth
