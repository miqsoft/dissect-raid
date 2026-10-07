"""read_survivor_files: no content file on the survivors -> the surviving data disks' own files.
Real c5_snapraid/clean members (skipped where the corpus is absent; see
conftest.CORPUS_ROOT), plus a synthetic non-ext4 member and an injected unreadable sector.
Images are opened "rb" only.
"""

from __future__ import annotations

import hashlib
import io
from pathlib import Path

import pytest

from dissect.snapraid import survivors as surv
from tests.conftest import FIXTURE_SHA256, corpus_state_dir

FIXTURE2_SHA256 = "f097363ec2269dda307557341ee7da9fd987e429a7b94a17a972e544cf3ef478"  # fixture_hashes.txt
TRUTH = {**FIXTURE_SHA256, "fixture_2.txt": FIXTURE2_SHA256}


def _members(*idx: int) -> dict[str, Path]:
    d = corpus_state_dir("clean")
    return {str(i): d / f"disk{i}.raw" for i in idx}


def test_set_2_3_reads_d2s_own_file_only() -> None:
    r = surv.read_survivor_files(_members(2, 3))
    assert [(m.key, m.role) for m in r.members] == [("2", "data"), ("3", "parity")]
    assert [(f.member, f.path, f.size, f.failures) for f in r.files] == [("2", "fixture_2.txt", 4096, [])]
    assert hashlib.sha256(r.files[0].data).hexdigest() == FIXTURE2_SHA256
    assert r.files[0].direct_bytes == 4096
    assert r.errors == [] and r.skipped == []
    assert "unknown" in r.absent and "not checked" in r.membership


def test_parity_only_reads_nothing() -> None:
    r = surv.read_survivor_files(_members(3))
    assert [(m.key, m.role) for m in r.members] == [("3", "parity")]
    assert r.files == []


def test_all_members_every_fixture_byte_exact_and_snapraid_files_skipped() -> None:
    r = surv.read_survivor_files(_members(0, 1, 2, 3))
    got = {f.path: hashlib.sha256(f.data).hexdigest() for f in r.files}
    assert got == TRUTH
    assert sorted(p for _k, p, _w in r.skipped) == [".snapraid.content", ".snapraid.content", ".snapraid.content.lock"]


def test_member_that_is_not_ext4_is_unreadable_not_a_crash(tmp_path: Path) -> None:
    junk = tmp_path / "junk.raw"
    junk.write_bytes(bytes(1 << 20))
    r = surv.read_survivor_files({**_members(2), "9": junk})
    assert [(m.key, m.role) for m in r.members] == [("2", "data"), ("9", "unreadable")]
    assert [f.path for f in r.files] == ["fixture_2.txt"]


class _BadRangeFH(io.RawIOBase):
    """A read-only handle over an image whose bytes [lo, hi) raise OSError (an unreadable sector)."""

    def __init__(self, path: Path, lo: int, hi: int):
        self._fh = path.open("rb")
        self.lo, self.hi = lo, hi

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def seek(self, off: int, whence: int = 0) -> int:
        return self._fh.seek(off, whence)

    def tell(self) -> int:
        return self._fh.tell()

    def read(self, n: int = -1) -> bytes:
        pos = self._fh.tell()
        end = pos + (n if n >= 0 else 1 << 40)
        if pos < self.hi and end > self.lo:
            raise OSError(5, "Input/output error (injected)")
        return self._fh.read(n)

    def close(self) -> None:
        self._fh.close()


def test_unreadable_sector_is_a_file_range_not_a_lost_file(monkeypatch: pytest.MonkeyPatch) -> None:
    img = _members(2)["2"]
    probe = surv.DiskSource(img)
    fs = probe._open()
    (blk, _count), *_ = list(fs.get("/fixture_2.txt").dataruns())
    lo = blk * fs.block_size + 1024  # the file's bytes [1024, 1536)
    probe.close()

    class _Src(surv.DiskSource):
        def _open(self):
            if self._fs is None:
                from dissect.extfs import ExtFS

                self._fh = _BadRangeFH(self.image_path, lo, lo + 512)
                self._fs = ExtFS(self._fh)
            return self._fs

    monkeypatch.setattr(surv, "DiskSource", _Src)
    r = surv.read_survivor_files({"2": img})
    (f,) = r.files
    assert f.failures == [(1024, 512, "unreadable sector(s) on this member")]
    assert f.data[1024:1536] == bytes(512)
    assert f.direct_bytes == 4096 - 512
