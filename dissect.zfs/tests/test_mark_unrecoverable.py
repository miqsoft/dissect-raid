"""Unit tests for RaidzStream's mark_unrecoverable() -- pure post-processing over a PartialRead
result buffer, no real disk/corpus needed."""

from dissect.zfs.stream import UnrecoverableRange, mark_unrecoverable


def test_marks_bytes_inside_failure_range():
    data = b"\x00" * 32
    failures = [UnrecoverableRange(offset=8, length=8, reason="test")]
    marked = mark_unrecoverable(data, failures, data_start_offset=0)
    assert marked[8:16] == b"BADSECT!"
    assert len(marked) == len(data)


def test_leaves_bytes_outside_failure_range_untouched():
    data = bytes(range(32))
    failures = [UnrecoverableRange(offset=8, length=8, reason="test")]
    marked = mark_unrecoverable(data, failures, data_start_offset=0)
    assert marked[:8] == data[:8]
    assert marked[16:] == data[16:]


def test_respects_data_start_offset_for_absolute_failure_offsets():
    data_start_offset = 1_000_000
    data = bytes(range(32)) * 2
    failures = [UnrecoverableRange(offset=data_start_offset + 16, length=8, reason="test")]
    marked = mark_unrecoverable(data, failures, data_start_offset=data_start_offset)
    assert marked[16:24] == b"BADSECT!"
    assert marked[:16] == data[:16]
    assert marked[24:] == data[24:]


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
