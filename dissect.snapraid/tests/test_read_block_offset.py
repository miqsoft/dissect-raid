"""read_block must return the block_idx-th block of the file, not always its first block."""
import io

from dissect.snapraid.array import DiskSource


def _source_over(payload: bytes) -> DiskSource:
    src = DiskSource.__new__(DiskSource)
    src.open_file = lambda path: io.BytesIO(payload)  # a fresh stream at position 0, like entry.open()
    return src


def test_read_block_seeks_to_the_block():
    bs = 16
    payload = bytes(range(40))  # 2.5 blocks
    src = _source_over(payload)
    assert src.read_block("f", 0, bs, len(payload)) == payload[0:16]
    assert src.read_block("f", 1, bs, len(payload)) == payload[16:32]
    # short final block is zero-padded, as SnapRAID pads it into parity
    assert src.read_block("f", 2, bs, len(payload)) == payload[32:40] + b"\0" * 8


def test_read_block_past_eof_is_all_zero():
    src = _source_over(b"abc")
    assert src.read_block("f", 3, 4, 3) == b"\0" * 4
