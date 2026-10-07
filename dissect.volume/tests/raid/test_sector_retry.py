"""A member read that fails over part of a span must cost only the sectors that do not read.

Unreadable sectors on every corpus variant (every redundancy family) showed two stream classes that
failed a WHOLE chunk span for one bad sector:

* ``RAID10Stream.read_partial`` (and ``_read``): ``_read_stripe_copy`` tries each near-copy replica
  for the whole span. With a bad sector on BOTH replicas, at different places, every replica fails
  and the whole chunk span was reported unrecoverable, although every byte had a readable copy.
* ``RAID0Stream.read_partial``: an ``OSError`` from the member failed the whole chunk span. RAID0 has
  no redundancy, but only the unreadable sectors are lost. The same path is the outer array of a
  nested RAID0-over-RAID1: a leg's ``RAID1NoCopyError`` (an ``OSError``) for one sector failed the
  outer chunk span.

Both now retry a failed span per member-aligned 512-byte sector.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import BinaryIO

import pytest

from dissect.volume.exceptions import RAIDError
from dissect.volume.md.md import MD
from dissect.volume.raid.stream import RAID0Stream, RAID10Stream

NESTED_DIR = Path(os.environ.get("RAID_CORPUS", "corpus"), "c3_mdadm_nested_raid10/clean")


class _Flaky:
    """File wrapper whose reads raise OSError when they overlap any physical range in ``bad``."""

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


def test_raid0_read_partial_fails_only_the_bad_sector(md_raid0: list[BinaryIO]) -> None:
    fhs = [_Flaky(fh) for fh in md_raid0]
    vd = MD(fhs).configurations[0].virtual_disks[0]
    stream = vd.open()
    assert isinstance(stream, RAID0Stream)
    # the first strip zone only: this fixture's members differ in size, and the second zone's mapping is
    # not what this test is about
    size = stream.zones[0].zone_end
    clean = stream.read_partial(0, size)
    assert clean.failures == []

    q = max(512, (vd.stripe_size // 4) // 512 * 512)
    pos = vd.stripe_size + q  # inside the second chunk
    disk_idx, zone, offset_in_device, _ = stream._map(pos)
    start, dev = zone.devices[disk_idx]
    phys = dev.offset + start + offset_in_device
    dev.fh.bad = [(phys, phys + 512)]

    res = stream.read_partial(0, size)
    assert [(f.offset, f.length) for f in res.failures] == [(pos, 512)]
    assert "read of disk" in res.failures[0].reason
    assert res.data[:pos] == clean.data[:pos]
    assert res.data[pos : pos + 512] == b"\x00" * 512
    assert res.data[pos + 512 :] == clean.data[pos + 512 :]
    assert res.recovered == []

    # two adjacent bad sectors coalesce into one failure range
    dev.fh.bad = [(phys, phys + 1024)]
    res = stream.read_partial(0, size)
    assert [(f.offset, f.length) for f in res.failures] == [(pos, 1024)]


def _raid10_replicas(stream: RAID10Stream, pos: int) -> tuple[int, list[tuple[int, int]]]:
    """(primary device, [(device, physical offset of pos)] for every near-copy replica)."""
    ss = stream.virtual_disk.stripe_size
    stripe_number, ois = divmod(pos, ss)
    stripe, dev = divmod(stripe_number * stream.near_copies, stream.raid_disks)
    out = []
    for k in range(stream.near_copies):
        d = (dev + k) % stream.raid_disks
        start, disk = stream.disk_map[d]
        out.append((d, disk.offset + start + stripe * ss + ois))
    return dev, out


def test_raid10_bad_sectors_on_both_replicas_at_different_places(md_raid10: list[BinaryIO]) -> None:
    fhs = [_Flaky(fh) for fh in md_raid10]
    vd = MD(fhs).configurations[0].virtual_disks[0]
    stream = vd.open()
    assert isinstance(stream, RAID10Stream)
    ss = vd.stripe_size
    q = max(512, (ss // 8) // 512 * 512)
    chunk = 2 * ss  # the third chunk
    clean = stream.read_partial(chunk, ss)
    assert clean.failures == []

    primary, reps = _raid10_replicas(stream, chunk)
    (d0, p0), (d1, p1) = reps[:2]
    assert d0 == primary
    stream.disk_map[d0][1].fh.bad = [(p0 + q, p0 + 2 * q)]
    stream.disk_map[d1][1].fh.bad = [(p1 + 3 * q, p1 + 4 * q)]

    # every byte has a readable replica: nothing fails, and only the primary's bad run is mirror service
    res = stream.read_partial(chunk, ss)
    assert res.failures == []
    assert res.data == clean.data
    assert [(r.offset, r.length) for r in res.recovered] == [(chunk + q, q)]
    stream.seek(chunk)
    assert stream.read(ss) == clean.data

    # the same sector unreadable on both replicas: exactly that sector fails, the rest is served
    stream.disk_map[d0][1].fh.bad.append((p0 + 5 * q, p0 + 5 * q + 512))
    stream.disk_map[d1][1].fh.bad.append((p1 + 5 * q, p1 + 5 * q + 512))
    res = stream.read_partial(chunk, ss)
    assert [(f.offset, f.length) for f in res.failures] == [(chunk + 5 * q, 512)]
    assert res.data[: 5 * q] == clean.data[: 5 * q]
    assert res.data[5 * q : 5 * q + 512] == b"\x00" * 512
    assert res.data[5 * q + 512 :] == clean.data[5 * q + 512 :]
    stream.seek(chunk)
    with pytest.raises(RAIDError):
        stream.read(ss)


def test_nested_raid10_outer_chunk_fails_only_where_both_leg_copies_fail() -> None:
    if not NESTED_DIR.exists():
        pytest.skip(f"real fixture not present on this machine: {NESTED_DIR}")
    fhs = [_Flaky((NESTED_DIR / f"disk{i}.raw").open("rb")) for i in range(4)]
    try:
        inner = MD(fhs)
        legs = [c.virtual_disks[0].open() for c in inner.configurations]
        outer = MD(legs).configurations[0].virtual_disks[0]
        stream = outer.open()
        assert isinstance(stream, RAID0Stream)
        ss = outer.stripe_size
        pos = 64 * ss  # some chunk well inside the array
        clean = stream.read_partial(pos, ss)
        assert clean.failures == []

        q = 16 * 1024
        disk_idx, zone, offset_in_device, _ = stream._map(pos + q)
        start, leg_dev = zone.devices[disk_idx]
        leg_pos = leg_dev.offset + start + offset_in_device
        leg = leg_dev.fh
        for _, (lstart, ldisk) in leg.disk_map.items():
            p = ldisk.offset + lstart + leg_pos
            ldisk.fh.bad = [(p, p + 4096)]

        res = stream.read_partial(pos, ss)
        assert [(f.offset, f.length) for f in res.failures] == [(pos + q, 4096)]
        assert res.data[:q] == clean.data[:q]
        assert res.data[q + 4096 :] == clean.data[q + 4096 :]
    finally:
        for fh in fhs:
            fh.fh.close()
