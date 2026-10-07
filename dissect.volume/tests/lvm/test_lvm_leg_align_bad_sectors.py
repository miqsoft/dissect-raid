"""An LVM RAID leg is read at sector granularity.

``RAIDSegment.open`` builds its RAID stream over the rimage LVs' own streams. Those were
``MappingStream`` objects with dissect.util's default 8 KiB alignment, so every 512-byte sub-block
that ``RAID456Stream.read_partial`` retries after a failure read the whole 8 KiB block around it from
the leg. A bad sector on one leg then also made its readable neighbours unavailable, and two legs
with bad sectors at different places inside one 8 KiB block failed bytes parity could rebuild
(measured on c3_lvm_raid5 with bad sectors on every member: over-reported gaps beside every damage
window shared by two members). Legs are now opened sector-aligned.

Against the evaluation corpus's real c3_lvm_raid5 clean fixture (skipped where absent).
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import BinaryIO

import pytest

from dissect.volume.lvm.lvm2 import LVM2

LVM_RAID5_DIR = Path(os.environ.get("RAID_CORPUS", "corpus"), "c3_lvm_raid5/clean")


class _Flaky:
    def __init__(self, fh: BinaryIO):
        self.fh = fh
        self.bad: list[tuple[int, int]] = []

    def seek(self, *args) -> int:
        return self.fh.seek(*args)

    def tell(self) -> int:
        return self.fh.tell()

    def read(self, n: int = -1) -> bytes:
        pos = self.fh.tell()
        end = pos + (n if n is not None and n >= 0 else 1 << 62)
        if any(s < end and pos < e for s, e in self.bad):
            raise OSError(f"bad range at {pos:#x}")
        return self.fh.read(n)

    def close(self) -> None:
        self.fh.close()


def _leg_image_offset(vg, rimage_name: str, leg_pos: int) -> tuple[int, int]:
    """(member index, image offset) of byte ``leg_pos`` of a rimage leg, from its own segment table."""
    lv = vg.logical_volumes[rimage_name]
    ext = vg.extent_size * 512
    for seg in lv.segments:
        start, size = seg.start_extent * ext, seg.extent_count * ext
        if start <= leg_pos < start + size:
            pv_name, pe_off = seg.stripes[0]
            pv = vg.physical_volumes[pv_name]
            return pv.dev.fh, pv.dev._data_area_descriptors[0].offset + pe_off * ext + (leg_pos - start)
    raise AssertionError("leg position outside the rimage segments")


def test_raid5_bad_sectors_on_two_legs_in_one_8k_block_are_recoverable() -> None:
    if not LVM_RAID5_DIR.exists():
        pytest.skip(f"real fixture not present on this machine: {LVM_RAID5_DIR}")
    fhs = [_Flaky((LVM_RAID5_DIR / f"disk{i}.raw").open("rb")) for i in range(3)]
    try:
        vg = LVM2(fhs).volume_group
        seg = vg.logical_volumes["lv0"].segments[0]
        stream = seg.open()
        ss = stream.virtual_disk.stripe_size
        pos = 200 * ss  # one chunk well inside the LV
        clean = stream.read_partial(pos, ss)
        assert clean.failures == []

        stripe, offset_in_stripe, dd_idx, pd_idx, _, _ = stream._get_stripe_read_info(pos)
        assert offset_in_stripe == 0
        leg_pos = stripe * ss
        # data leg unreadable over [4 KiB, 6 KiB) of the chunk, parity leg over [6 KiB, 8 KiB): no position
        # is unreadable on two legs, both runs share the 8 KiB block [0, 8 KiB)
        for idx, (a, b) in ((dd_idx, (0x1000, 0x1800)), (pd_idx, (0x1800, 0x2000))):
            fh, off = _leg_image_offset(vg, seg.raids[idx][1], leg_pos)
            fh.bad = [(off + a, off + b)]

        res = stream.read_partial(pos, ss)
        assert res.failures == []
        assert res.data == clean.data
        assert sum(r.length for r in res.recovered) == 0x800  # the data leg's run, rebuilt via parity
    finally:
        for fh in fhs:
            fh.close()
