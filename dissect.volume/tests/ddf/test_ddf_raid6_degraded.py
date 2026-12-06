from __future__ import annotations

import gzip
import itertools
from io import BytesIO

import pytest

from dissect.volume.ddf.ddf import DDF
from tests.conftest import absolute_path

NAMES = [f"_data/ddf/ddf-raid6-{i}.bin.gz" for i in (1, 2, 3, 4)]


def _members() -> list[bytes]:
    out = []
    for name in NAMES:
        with gzip.open(absolute_path(name), "rb") as fh:
            out.append(fh.read())
    return out


def _read_volume(members: list[bytes]) -> bytes:
    vd = DDF([BytesIO(m) for m in members]).configurations[0].virtual_disks[0]
    return vd.open().read(vd.size)


@pytest.mark.parametrize("missing", list(itertools.combinations(range(4), 2)))
def test_ddf_raid6_two_members_missing(missing: tuple[int, int]) -> None:
    """DDF RAID 6 rebuilds two missing members exactly, for every pair.

    DDF layouts number the Q coefficients by physical disk position, unlike the md layouts.
    """
    members = _members()
    expected = _read_volume(members)
    for i in range(1, 512 + 1):
        assert expected[(i - 1) * 4096 : i * 4096] == i.to_bytes(2, "little") * 2048

    survivors = [m for idx, m in enumerate(members) if idx not in missing]
    assert _read_volume(survivors) == expected
