from __future__ import annotations

import io

import pytest

from dissect.snapraid.exceptions import ParityError
from dissect.snapraid.parity import ParityFile


def test_read_block_at_position() -> None:
    block_size = 8
    blocks = [bytes([i] * block_size) for i in range(4)]
    fh = io.BytesIO(b"".join(blocks))
    pf = ParityFile(fh, block_size)

    assert pf.block_count == 4
    for i, expected in enumerate(blocks):
        assert pf.read_block(i) == expected


def test_read_block_past_end_returns_zeros() -> None:
    block_size = 8
    fh = io.BytesIO(b"\xff" * block_size)
    pf = ParityFile(fh, block_size)

    assert pf.read_block(5) == b"\x00" * block_size


def test_read_block_short_trailing_block_is_zero_padded() -> None:
    block_size = 8
    fh = io.BytesIO(b"\xaa" * 5)  # shorter than one full block
    pf = ParityFile(fh, block_size)

    result = pf.read_block(0)
    assert result == b"\xaa" * 5 + b"\x00" * 3


def test_invalid_block_size_rejected() -> None:
    with pytest.raises(ParityError):
        ParityFile(io.BytesIO(b""), 0)
