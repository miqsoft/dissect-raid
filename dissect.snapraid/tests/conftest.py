"""Fixtures for validating dissect.snapraid against the evaluation corpus's real c5_snapraid variant.

READ-ONLY. These fixtures only ever open the corpus's .raw disk images for reading, through
dissect.extfs (which itself only seeks+reads the specific inodes/extents it needs -- never a
whole-file slurp of a multi-hundred-MB member disk).

Real corpus root: testbed/corpus/c5_snapraid/ in the evaluation repository. Built by
testbed/raidcorpusgen/variants/c5_snapraid.py (provisioning) and
testbed/raidcorpusgen/variants/deletion_scenarios.py (the deleted_synced/deleted_unsynced
states this package's own tests target). Member disk layout, per
provision/snapraid.sh.j2 + deletion_scenarios.py's SNAPRAID_MOUNT_ALL/SNAPRAID_CONF_CMD:
disk0=d0 (fixture_0.bin), disk1=d1 (fixture_1.bin), disk2=d2 (fixture_2.txt), disk3=parity
(snapraid.parity). Content file copies live inside d0's and d1's own ext4 filesystems
(``content /mnt/data0/.snapraid.content`` / ``.../data1/...``), per the same config.
"""

from __future__ import annotations

import io
import os
from pathlib import Path

import pytest

# RAID_CORPUS sets the corpus root (e.g. a verified local copy); unset, it defaults to ./corpus.
CORPUS_ROOT = Path(
    os.environ.get("RAID_CORPUS", "corpus"), "c5_snapraid")

#: disk name (as recorded in the content file's 'm'/'M' mapping) -> which diskN.raw it is.
DISK_IMAGE_INDEX = {"d0": 0, "d1": 1, "d2": 2}
PARITY_IMAGE_INDEX = 3

#: Ground-truth fixture hashes, from the manifest at provisioning time (same values
#: deletion_scenarios.py's SNAPRAID_FIXTURE0_SHA256/SNAPRAID_FIXTURE1_SHA256 use).
FIXTURE_SHA256 = {
    "fixture_0.bin": "4bc76c4e45e5339d37b5364844f9e73fb68419f33e864b386f2d7922f4d50791",
    "fixture_1.bin": "8ac02ba0dcfb16108f9de2f9cf2a46ddf5d898037b26342a60c6645f4c0f80d5",
}


def _require_corpus() -> None:
    if not CORPUS_ROOT.is_dir():
        pytest.skip(f"real corpus not available (set RAID_CORPUS) at {CORPUS_ROOT}")


def corpus_state_dir(state: str) -> Path:
    _require_corpus()
    state_dir = CORPUS_ROOT / state
    if not state_dir.is_dir():
        pytest.skip(f"Missing corpus state: {state_dir}")
    for idx in (0, 1, 2, 3):
        if not (state_dir / f"disk{idx}.raw").is_file():
            pytest.skip(f"Missing disk image in corpus state: {state_dir}/disk{idx}.raw")
    return state_dir


def disk_images_for(state: str) -> dict[str, Path]:
    state_dir = corpus_state_dir(state)
    return {name: state_dir / f"disk{idx}.raw" for name, idx in DISK_IMAGE_INDEX.items()}


def parity_image_for(state: str) -> Path:
    state_dir = corpus_state_dir(state)
    return state_dir / f"disk{PARITY_IMAGE_INDEX}.raw"


def read_content_bytes(disk_image: Path, inner_path: str = "/.snapraid.content") -> bytes:
    """Extract the raw bytes of a content-file copy from inside a data disk's own ext4
    filesystem, via dissect.extfs -- not this package's job to parse ext4 itself.
    """
    from dissect.extfs import ExtFS

    with disk_image.open("rb") as fh:
        fs = ExtFS(fh)
        entry = fs.get(inner_path)
        return entry.open().read()


def parse_content(disk_image: Path, inner_path: str = "/.snapraid.content"):
    from dissect.snapraid import content as content_mod

    data = read_content_bytes(disk_image, inner_path)
    return content_mod.parse(io.BytesIO(data))


def build_array(state: str, content_source_disk: str = "d0"):
    from dissect.snapraid.array import SnapraidArray

    images = disk_images_for(state)
    cf = parse_content(images[content_source_disk])
    return SnapraidArray(content=cf, disk_images=images, parity_image=parity_image_for(state))
