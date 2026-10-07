"""Fixtures for validating dissect.zfs against this project's real RAIDZ2 corpus.

READ-ONLY. These fixtures only ever open the corpus's .raw disk images for reading and only
ever seek()+read() small, specific regions (never a whole-file slurp) -- see
tests/_util/gpt.py's docstring and dissect.zfs.label's module docstring for why a partition
locator is needed at all here (the corpus images are raw *whole-disk* captures; ZFS
auto-partitions whole-disk vdevs on Linux, so the vdev's actual label geometry starts ~1MiB
into the file, not at offset 0).

Real corpus root: testbed/corpus/c4_zfs_raidz2/ in the evaluation repository (built by
testbed/raidcorpusgen/variants/c4_zfs_raidz2.py: a 4-disk RAIDZ2 pool, ashift=12, 2GiB member
disks). This suite treats that project as an external, read-only fixture source -- it is never
written to, and this package's own repo/tests never live inside it.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest
from dissect.util.stream import RelativeStream

from dissect.zfs.c_zfs import c_zfs
from tests._util.gpt import find_zfs_partition

CORPUS_ROOT = Path(os.environ.get("RAID_CORPUS", "corpus"), "c4_zfs_raidz2")


def _require_corpus() -> None:
    if not CORPUS_ROOT.is_dir():
        pytest.skip(f"real corpus not available (set RAID_CORPUS) at {CORPUS_ROOT}")


def corpus_disk_paths(state: str, n_disks: int = 4) -> list[Path]:
    _require_corpus()
    state_dir = CORPUS_ROOT / state
    paths = [state_dir / f"disk{i}.raw" for i in range(n_disks)]
    for p in paths:
        if not p.is_file():
            pytest.skip(f"Missing expected corpus fixture: {p}")
    return paths


def open_vdev_stream(disk_path: Path) -> tuple[RelativeStream, int]:
    """Locate the ZFS data partition on a raw whole-disk corpus image (via GPT, see
    tests/_util/gpt.py) and return a (stream, size) pair over just that partition's bytes --
    i.e. exactly the vdev-relative address space dissect.zfs.label expects.
    """
    entry = find_zfs_partition(disk_path)
    fh = disk_path.open("rb")
    return RelativeStream(fh, entry.offset, entry.size), entry.size


@pytest.fixture(scope="session")
def clean_disk_paths() -> list[Path]:
    return corpus_disk_paths("clean")


@pytest.fixture(scope="session")
def metadata_corrupt_disk_paths() -> list[Path]:
    return corpus_disk_paths("metadata_corrupt")


@pytest.fixture(scope="session")
def degraded_disk_paths() -> list[Path]:
    return corpus_disk_paths("degraded")


@pytest.fixture(scope="session")
def clean_bigfile_disk_paths() -> list[Path]:
    """The c4_zfs_raidz2 'clean_bigfile' lifecycle state: same 4-disk RAIDZ2 pool geometry as
    'clean', plus one large (~64MiB) genuinely-varied real-content file (see
    testbed/raidcorpusgen/provision/zfs_raidz2_bigfile.sh.j2 in the evaluation repository) spanning
    many real records -- used by tests/test_raidz_real_bigfile.py for multi-row validation that
    the small 'clean' fixtures can't exercise (they're too small to span more than 1-3 rows).
    """
    return corpus_disk_paths("clean_bigfile")


@pytest.fixture(scope="session")
def clean_bigfile_groundtruth_path() -> Path:
    """Plain, byte-sliceable copy of clean_bigfile's on-array file, captured to the guest's
    system disk (outside the array) before pool export -- see
    testbed/raidcorpusgen/provision/_bigfile_fill.sh.j2's module docstring in the evaluation repository for why
    a whole-file hash alone isn't enough for this and a real byte-range reference is needed.
    """
    path = CORPUS_ROOT / "clean_bigfile" / "bigfile.bin.groundtruth.bin"
    if not path.is_file():
        pytest.skip(f"Missing expected corpus ground-truth file: {path}")
    return path


@pytest.fixture
def clean_disk0_label0_bytes(clean_disk_paths: list[Path]) -> bytes:
    """Just the ~112KiB config-nvlist region of clean/disk0.raw's first label (L0) -- a small,
    real, known-good extract used as a base for in-memory corruption tests (see
    test_label.py::test_read_label_config_survives_corruption), so we don't need an
    actually-corrupted real label fixture (see NOTES on the metadata_corrupt fixture's actual
    fault location in test_label.py).
    """
    stream, _size = open_vdev_stream(clean_disk_paths[0])
    stream.seek(c_zfs.VDEV_LABEL_VDEV_PHYS_OFFSET)
    return stream.read(c_zfs.VDEV_PHYS_SIZE)
