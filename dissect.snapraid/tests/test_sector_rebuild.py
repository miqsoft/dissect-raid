"""recover_file_partial per SECTOR: an unreadable sector is not an unknown
block. Measured in the bad-sector sweep on c5_snapraid/clean_realistic: with one bad 4 KiB window on the target's
disk and another on the parity file (or on a co-owner's file) in the SAME 256 KiB block but at a
different offset, the whole-block reader failed the whole block although every byte was recoverable (one
unknown per byte position under single parity).

Synthetic arrays (as test_parity_past_limit.py): BS = 64-byte blocks, 8-byte "sectors" (granule=8).
"""

from __future__ import annotations

import io

from dissect.snapraid.array import DiskSource, SnapraidArray
from dissect.snapraid.parity import ParityFile
from tests.test_parity_past_limit import _build, _FakeDisk, _pattern

BS = 64
G = 8


def _overlaps(ranges, a, b):
    return any(s < b and e > a for s, e in ranges)


class _FlakyIO:
    """A BytesIO whose reads overlapping a bad range raise OSError (a disk with unreadable sectors)."""

    def __init__(self, data: bytes, bad: list[tuple[int, int]]):
        self._b = io.BytesIO(data)
        self.bad = bad

    def seek(self, pos, whence=0):
        return self._b.seek(pos, whence)

    def tell(self):
        return self._b.tell()

    def read(self, n=-1):
        here = self._b.tell()
        end = here + (n if n is not None and n >= 0 else len(self._b.getbuffer()) - here)
        if _overlaps(self.bad, here, end):
            raise OSError(f"bad sector in [{here}:{end})")
        return self._b.read(n)


class _RangedDisk(_FakeDisk):
    """_FakeDisk with unreadable FILE byte ranges: read_block fails on any of them in the block;
    read_block_ranges reports them per granule (what DiskSource does over a real image)."""

    def __init__(self, files: dict[str, bytes], bad: dict[str, list[tuple[int, int]]]):
        super().__init__(files)
        self.bad = bad

    def read_block(self, path, block_idx, block_size, file_size):
        s = block_idx * block_size
        e = s + min(block_size, max(0, file_size - s))
        if _overlaps(self.bad.get(path, []), s, e):
            raise OSError(f"bad sector in {path} [{s}:{e})")
        return super().read_block(path, block_idx, block_size, file_size)

    def read_block_ranges(self, path, block_idx, block_size, file_size, granule=512):
        data = bytearray(super().read_block(path, block_idx, block_size, file_size))
        s = block_idx * block_size
        want = min(block_size, max(0, file_size - s))
        bad = []
        for g in range(0, want, granule):
            ge = min(g + granule, want)
            if _overlaps(self.bad.get(path, []), s + g, s + ge):
                data[g:ge] = bytes(ge - g)
                if bad and bad[-1][1] == g:
                    bad[-1] = (bad[-1][0], ge)
                else:
                    bad.append((g, ge))
        return bytes(data), bad


def _files():
    # one block each at parity position 0: d0 16 B, d1 64 B (the target), d2 64 B
    return {"d0": ("a", _pattern(16, 0), [0]), "d1": ("b", _pattern(64, 1), [0]), "d2": ("c", _pattern(64, 2), [0])}


def _array(files, bad_files=None, bad_parity=None, live=None):
    arr = _build(files, set(files), live=live)
    for name, (path, data, _) in files.items():
        arr._sources[name] = _RangedDisk({path: (live or {}).get(name, data)}, {path: (bad_files or {}).get(name, [])})
    raw = arr._parity.fh.getvalue()
    arr._parity = ParityFile(_FlakyIO(raw, bad_parity or []), BS)
    return arr


def test_target_and_parity_bad_at_different_sectors_recover_whole_and_verified():
    files = _files()
    truth = files["d1"][1]
    with _array(files, bad_files={"d1": [(0, 8)]}, bad_parity=[(32, 40)]) as arr:
        old = arr.recover_file_partial("d1", "b", granule=None)
        assert old.outcome == "partial" and [(f.start, f.end) for f in old.failures] == [(0, None)]  # whole-block path
        res = arr.recover_file_partial("d1", "b", granule=G)
        assert res.failures == []
        assert res.data == truth
        assert res.outcome == "recovered"
        got = [(r.source, r.start, r.end, r.verified) for r in res.recovered]
        assert got == [("reconstructed", 0, 8, True), ("direct", 8, 64, None)]


def test_target_and_coowner_bad_at_different_sectors_recover_whole():
    files = _files()
    with _array(files, bad_files={"d1": [(0, 8)], "d2": [(16, 24)]}) as arr:
        old = arr.recover_file_partial("d1", "b", granule=None)
        assert old.data[:8] == bytes(8) and old.failures  # whole-block path: d2 unknown over 64 B -> whole block
        res = arr.recover_file_partial("d1", "b", granule=G)
        assert res.failures == []
        assert res.data == files["d1"][1]
        assert res.recovered[0].verified is True


def test_two_unknowns_at_one_sector_lose_exactly_that_sector():
    files = _files()
    truth = files["d1"][1]
    with _array(files, bad_files={"d1": [(0, 16)], "d2": [(8, 16)]}) as arr:
        res = arr.recover_file_partial("d1", "b", granule=G)
        assert [(f.start, f.end) for f in res.failures] == [(8, 16)]
        assert "d2:c" in res.failures[0].reason
        assert [(r.source, r.start, r.end, r.verified) for r in res.recovered] == [
            ("reconstructed_partial", 0, 8, None), ("direct", 16, 64, None)]
        assert res.data[:8] == truth[:8] and res.data[16:] == truth[16:] and res.data[8:16] == bytes(8)
        assert "hash-verified: 1 of 1" in res.recovered[0].detail  # d0 reaches [0:8) and passed its hash
        assert "d2:c" in res.recovered[0].detail  # used where readable, unverified (only partly readable)


def test_a_stale_coowner_is_still_rejected_in_a_sector_rebuild():
    files = _files()
    stale = bytearray(files["d0"][1])
    stale[2] ^= 0x41
    with _array(files, bad_files={"d1": [(0, 16)], "d2": [(8, 16)]}, live={"d0": bytes(stale)}) as arr:
        res = arr.recover_file_partial("d1", "b", granule=G)
        assert [(f.start, f.end) for f in res.failures] == [(0, 16)]
        assert "rejected by their own hash" in res.failures[0].reason
        assert [(r.source, r.start, r.end) for r in res.recovered] == [("direct", 16, 64)]
        assert res.data[:16] == bytes(16)


def test_parity_and_target_bad_at_one_sector_lose_exactly_that_sector():
    files = _files()
    truth = files["d1"][1]
    with _array(files, bad_files={"d1": [(24, 40)]}, bad_parity=[(32, 48)]) as arr:
        res = arr.recover_file_partial("d1", "b", granule=G)
        assert [(f.start, f.end) for f in res.failures] == [(32, 40)]
        assert "parity" in res.failures[0].reason
        assert res.data[:32] == truth[:32] and res.data[40:] == truth[40:]


class _FakeInode:
    def __init__(self, runs):
        self.runs = runs

    def dataruns(self):
        return self.runs


class _FakeFS:
    block_size = 16

    def __init__(self, inode):
        self.inode = inode

    def get(self, path):
        return self.inode


def test_disksource_read_block_ranges_is_exact_to_the_granule_and_follows_extents():
    img = bytes(range(256))
    # file bytes [0:48) live at fs blocks 2, then 5-6 (16-B fs blocks): image [32:48) + [80:112)
    ds = DiskSource.__new__(DiskSource)
    ds._fs = _FakeFS(_FakeInode([(2, 1), (5, 2)]))
    ds._fh = _FlakyIO(img, [(88, 92)])  # one bad 4-byte "sector" inside the second extent
    data, bad = ds.read_block_ranges("f", 0, 64, 48, granule=4)
    assert bad == [(24, 28)]  # file offset 16 + (88 - 80)
    assert data[:24] == img[32:48] + img[80:88]
    assert data[24:28] == bytes(4)
    assert data[28:48] == img[92:112]
    assert data[48:] == bytes(16)  # zero padding past the file's end, as read_block pads
    clean = DiskSource.__new__(DiskSource)
    clean._fs, clean._fh = ds._fs, io.BytesIO(img)
    assert clean.read_block_ranges("f", 0, 64, 48, granule=4) == (img[32:48] + img[80:112] + bytes(16), [])
