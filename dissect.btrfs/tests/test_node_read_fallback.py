"""Tree nodes are read through ``read_partial`` (a port of the TSK reader's ``ChunkStream::read_strict``).

Before, ``Btrfs._read_node`` used the all-or-nothing ``ChunkStream.read()``: a bad sector inside a
tree node on a present RAID5/6 stripe raised ``OSError`` (no parity fallback), so the filesystem
could not even be opened although the node was rebuildable. Now the node's bytes are served with
the same per-stripe/per-sub-block fallbacks as file data, and a node with any unrecoverable byte
raises ``MetadataError`` (also an ``OSError``) and is recorded in ``Btrfs.metadata_failures``:
metadata is right or absent, never zero-filled.
"""

from __future__ import annotations

import gzip
import io
from bisect import bisect_right

import pytest

from dissect.btrfs.btrfs import Btrfs
from dissect.btrfs.exceptions import MetadataError
from dissect.btrfs.stream import _get_stripe_read_info
from tests.conftest import absolute_path


class _Flaky(io.BytesIO):
    """BytesIO whose reads overlapping any bad [start, end) raise OSError; ``bad`` may be changed later."""

    def __init__(self, data: bytes):
        super().__init__(data)
        self.bad: list[tuple[int, int]] = []

    def read(self, n: int = -1) -> bytes:
        start = self.tell()
        end = start + (n if n >= 0 else len(self.getbuffer()) - start)
        for s, e in self.bad:
            if s < end and e > start:
                raise OSError(f"bad sector [{s}:{e})")
        return super().read(n)


def _images(name: str, n: int) -> list[bytes]:
    return [gzip.open(absolute_path(f"_data/btrfs-{name}-{i + 1}.bin.gz")).read() for i in range(n)]


def _walk(fs: Btrfs) -> dict[str, bytes]:
    out = {}
    for name, inode in fs.root.iterdir():
        if inode.is_file():
            out[name] = inode.open().read()
    return out


def _node_positions(fs: Btrfs, address: int) -> list[tuple[int, int]]:
    """(devid, device offset) of the node's data stripe and of the same row on every other stripe."""
    lfh = fs._logical_fh
    chunk = lfh.chunks[bisect_right(lfh._chunk_offsets, address) - 1]
    stripe_num, stripe_idx, stripe_offset, remaining = _get_stripe_read_info(chunk, address - chunk.offset)
    assert remaining >= fs.node_size  # the node lies in one stripe unit
    return [(s.devid, s.offset + stripe_offset + stripe_num * chunk.stripe_length) for s in chunk.stripes], (
        chunk.stripes[stripe_idx % chunk.num_stripes].devid
    )


@pytest.mark.parametrize(("name", "n"), [("raid5", 2), ("raid6", 3)])
def test_bad_sector_in_root_node_is_rebuilt_from_parity(name: str, n: int) -> None:
    imgs = _images(name, n)
    clean = Btrfs([io.BytesIO(b) for b in imgs])
    expected = _walk(clean)
    positions, data_devid = _node_positions(clean, clean.sb.root)

    fhs = [_Flaky(b) for b in imgs]
    devid_of = {i + 1: fhs[i] for i in range(n)}  # fixture member i carries devid i + 1
    for devid, off in positions:
        if devid == data_devid:
            devid_of[devid].bad = [(off + 512, off + 1024)]  # one sector inside the root tree node
    fs = Btrfs(fhs)  # earlier versions: OSError while opening (root tree read in __init__)
    assert _walk(fs) == expected
    assert fs.metadata_failures == []


def test_unrecoverable_node_raises_metadata_error_and_is_recorded() -> None:
    imgs = _images("raid5", 2)
    fhs = [_Flaky(b) for b in imgs]
    fs = Btrfs(fhs)
    addr = fs.sb.root
    positions, _ = _node_positions(fs, addr)
    for devid, off in positions:  # the same sector on the data stripe AND on parity: not rebuildable
        fhs[devid - 1].bad = [(off + 512, off + 1024)]
    with pytest.raises(MetadataError) as exc:
        fs._read_node(addr)
    assert isinstance(exc.value, OSError)
    assert exc.value.offset == addr and exc.value.length == fs.node_size
    assert fs.metadata_failures == [(addr, fs.node_size, exc.value.reason)]


def test_undamaged_node_bytes_equal_plain_read() -> None:
    imgs = _images("raid6", 3)
    fs = Btrfs([io.BytesIO(b) for b in imgs])
    for addr in (fs.sb.root, fs.sb.chunk_root):
        fs._logical_fh.seek(addr)
        plain = fs._logical_fh.read(fs.node_size)
        assert fs._read_node(addr) == plain
