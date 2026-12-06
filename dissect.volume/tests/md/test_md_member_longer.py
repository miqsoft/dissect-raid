from __future__ import annotations

import gzip
from io import BytesIO

from dissect.volume.md.md import MD
from tests.conftest import absolute_path

NAMES = [f"_data/md/md-raid5-{i}.bin.gz" for i in (1, 2, 3)]


def _read_volume(members: list[bytes]) -> bytes:
    vd = MD([BytesIO(m) for m in members]).configurations[0].virtual_disks[0]
    return vd.open().read(vd.size)


def test_md_raid5_member_image_longer_than_the_others() -> None:
    """A member image with trailing space (e.g. a larger disk) opens and reads like the others."""
    members = []
    for name in NAMES:
        with gzip.open(absolute_path(name), "rb") as fh:
            members.append(fh.read())

    expected = _read_volume(members)
    longer = [members[0], members[1], members[2] + bytes(1024 * 1024)]
    assert _read_volume(longer) == expected
