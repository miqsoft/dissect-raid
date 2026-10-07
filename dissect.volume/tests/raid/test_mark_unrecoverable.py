"""Unit tests for RAID456Stream's mark_unrecoverable() -- pure post-processing over a PartialRead
result buffer, no real disk/corpus needed."""

from dissect.volume.raid.stream import UnrecoverableRange, mark_unrecoverable


def test_marks_bytes_inside_failure_range():
    data = b"\x00" * 32
    failures = [UnrecoverableRange(offset=8, length=8, reason="test")]
    marked = mark_unrecoverable(data, failures, data_start_offset=0)
    assert marked[8:16] == (b"BADSECT!" * 1)
    assert len(marked) == len(data)


def test_leaves_bytes_outside_failure_range_untouched():
    data = bytes(range(32))
    failures = [UnrecoverableRange(offset=8, length=8, reason="test")]
    marked = mark_unrecoverable(data, failures, data_start_offset=0)
    assert marked[:8] == data[:8]
    assert marked[16:] == data[16:]


def test_respects_data_start_offset_for_absolute_failure_offsets():
    """failures[i].offset is an ABSOLUTE stream offset -- if `data` itself starts at some nonzero
    stream offset (as it does whenever read_partial(N, length) is called with N != 0), the
    marker must land at the correct 0-relative position within `data`, not at `f.offset` directly."""
    data_start_offset = 1_000_000
    data = bytes(range(32)) * 2  # 64 bytes
    failures = [UnrecoverableRange(offset=data_start_offset + 16, length=8, reason="test")]
    marked = mark_unrecoverable(data, failures, data_start_offset=data_start_offset)
    assert marked[16:24] == (b"BADSECT!")
    assert marked[:16] == data[:16]
    assert marked[24:] == data[24:]


def test_tiled_pattern_covers_lengths_not_a_multiple_of_pattern_size():
    data = b"\x00" * 20
    failures = [UnrecoverableRange(offset=0, length=10, reason="test")]
    marked = mark_unrecoverable(data, failures, data_start_offset=0)
    assert marked[:10] == (b"BADSECT!" * 2)[:10]
    assert marked[10:] == data[10:]


def test_multiple_failure_ranges_all_marked_independently():
    data = b"\x00" * 40
    failures = [
        UnrecoverableRange(offset=0, length=8, reason="a"),
        UnrecoverableRange(offset=24, length=8, reason="b"),
    ]
    marked = mark_unrecoverable(data, failures, data_start_offset=0)
    assert marked[0:8] == b"BADSECT!"
    assert marked[8:24] == data[8:24]
    assert marked[24:32] == b"BADSECT!"
    assert marked[32:] == data[32:]
