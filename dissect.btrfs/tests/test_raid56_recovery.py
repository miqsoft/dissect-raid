"""Synthetic, hand-built tests for degraded (missing-device) RAID5/RAID6 reads on Btrfs chunks.

These tests build small in-memory chunks with a known physical stripe layout and known
P/Q parity (computed with a Galois-field implementation that is intentionally independent
from ``dissect.btrfs.stream``'s own tables, to avoid the test validating the implementation
against itself), then simulate 1 or 2 "missing" devices and confirm the exact reconstructed
bytes match the original data.

Reference for the RAID6 P/Q syndrome definitions and dual-erasure recovery formula:
H. Peter Anvin, "The mathematics of RAID-6" (https://www.kernel.org/pub/linux/kernel/people/hpa/raid6.pdf)
"""

from __future__ import annotations

import io
import random
from uuid import uuid4

import pytest

from dissect.btrfs.c_btrfs import BTRFS_BLOCK_GROUP
from dissect.btrfs.exceptions import Error
from dissect.btrfs.stream import Chunk, ChunkStream, Stripe

STRIPE_LENGTH = 64


# --- Independent GF(2^8) reference implementation, used only to build test fixtures --- #


def _build_gf_tables() -> tuple[list[int], list[int]]:
    poly = 0x11D  # x^8 + x^4 + x^3 + x^2 + 1, per Anvin section 1
    exp = [0] * 512
    log = [0] * 256
    x = 1
    for i in range(255):
        exp[i] = x
        log[x] = i
        x <<= 1
        if x & 0x100:
            x ^= poly
    for i in range(255, 512):
        exp[i] = exp[i - 255]
    return exp, log


_EXP, _LOG = _build_gf_tables()


def _ref_gf_mul(a: int, b: int) -> int:
    if a == 0 or b == 0:
        return 0
    return _EXP[_LOG[a] + _LOG[b]]


def _ref_xor_blocks(blocks: list[bytes]) -> bytes:
    result = bytearray(len(blocks[0]))
    for block in blocks:
        for i, byte in enumerate(block):
            result[i] ^= byte
    return bytes(result)


def _ref_compute_p(data_blocks: list[bytes]) -> bytes:
    return _ref_xor_blocks(data_blocks)


def _ref_compute_q(data_blocks: list[bytes]) -> bytes:
    # Q = sum(g^c * D_c), per Anvin equation (2), g = {02}
    result = bytearray(len(data_blocks[0]))
    for c, block in enumerate(data_blocks):
        g = _EXP[c]
        for i, byte in enumerate(block):
            result[i] ^= _ref_gf_mul(byte, g)
    return bytes(result)


def _make_stripe(fh: io.BytesIO | None, devid: int) -> Stripe:
    return Stripe(fh=fh, offset=0, devid=devid, dev_uuid=uuid4())


def _build_raid_chunk(
    data_stripes: int, nparity: int, num_rows: int, seed: int
) -> tuple[Chunk, list[io.BytesIO], list[list[bytes]]]:
    """Build a chunk with ``data_stripes`` data columns, ``nparity`` parity columns (1 = RAID5-style
    XOR only, 2 = RAID6-style P+Q), spread over ``num_rows`` rows, with the parity rotating across
    physical devices per-row exactly like real Btrfs chunks (see ``_get_stripe_read_info``).

    Returns the chunk, the list of backing device buffers (indexed by physical stripe position), and
    the ground-truth data blocks as ``original[row][column]``.
    """
    rng = random.Random(seed)
    num_stripes = data_stripes + nparity
    chunk_type = BTRFS_BLOCK_GROUP.RAID6 if nparity == 2 else BTRFS_BLOCK_GROUP.RAID5

    device_buffers = [bytearray(num_rows * STRIPE_LENGTH) for _ in range(num_stripes)]
    original: list[list[bytes]] = []

    for row in range(num_rows):
        data_blocks = [bytes(rng.randrange(256) for _ in range(STRIPE_LENGTH)) for _ in range(data_stripes)]
        original.append(data_blocks)

        p_block = _ref_compute_p(data_blocks)
        q_block = _ref_compute_q(data_blocks) if nparity == 2 else None

        for c, block in enumerate(data_blocks):
            phys = (row + c) % num_stripes
            device_buffers[phys][row * STRIPE_LENGTH : (row + 1) * STRIPE_LENGTH] = block

        p_phys = (row + data_stripes) % num_stripes
        device_buffers[p_phys][row * STRIPE_LENGTH : (row + 1) * STRIPE_LENGTH] = p_block

        if nparity == 2:
            q_phys = (row + data_stripes + 1) % num_stripes
            device_buffers[q_phys][row * STRIPE_LENGTH : (row + 1) * STRIPE_LENGTH] = q_block

    fhs = [io.BytesIO(bytes(buf)) for buf in device_buffers]
    stripes = [_make_stripe(fh, devid=i) for i, fh in enumerate(fhs)]

    chunk = Chunk(
        offset=0,
        length=data_stripes * STRIPE_LENGTH * num_rows,
        stripe_length=STRIPE_LENGTH,
        type=chunk_type,
        num_stripes=num_stripes,
        sub_stripes=0,
        data_stripes=data_stripes,
        stripes=stripes,
    )
    return chunk, fhs, original


def _make_stream(chunk: Chunk) -> ChunkStream:
    stream = ChunkStream.__new__(ChunkStream)
    stream.chunks = [chunk]
    stream._chunk_offsets = [chunk.offset]
    return stream


def _drop_devices(chunk: Chunk, physical_indices: list[int]) -> Chunk:
    """Return a copy of ``chunk`` with the given physical stripe indices marked as missing (fh=None)."""
    new_stripes = list(chunk.stripes)
    for p in physical_indices:
        s = new_stripes[p]
        new_stripes[p] = Stripe(fh=None, offset=s.offset, devid=s.devid, dev_uuid=s.dev_uuid)
    return chunk._replace(stripes=new_stripes)


def _flatten(original: list[list[bytes]]) -> bytes:
    return b"".join(b"".join(row) for row in original)


# --- RAID5: single missing device, XOR reconstruction --- #


def test_raid5_single_missing_device_every_slot() -> None:
    data_stripes = 4
    num_rows = 6
    chunk, _, original = _build_raid_chunk(data_stripes=data_stripes, nparity=1, num_rows=num_rows, seed=1)
    expected = _flatten(original)

    num_stripes = chunk.num_stripes
    # Try every possible physical device as the missing one; across `num_rows` >= num_stripes rows this
    # exercises the missing device holding data columns *and* the parity column at different rows.
    for missing_phys in range(num_stripes):
        degraded = _drop_devices(chunk, [missing_phys])
        stream = _make_stream(degraded)
        result = stream._read(0, degraded.length)
        assert result == expected, f"mismatch with physical device {missing_phys} missing"


def test_raid5_missing_parity_device_is_a_noop() -> None:
    # If the *parity* device happens to be missing for a row, data reads for that row don't need
    # reconstruction at all (no data column is affected).
    data_stripes = 3
    num_rows = 3
    chunk, _, original = _build_raid_chunk(data_stripes=data_stripes, nparity=1, num_rows=num_rows, seed=2)
    expected = _flatten(original)

    # Row 0's parity lives at physical index `data_stripes` (since (0 + data_stripes) % num_stripes).
    degraded = _drop_devices(chunk, [data_stripes])
    stream = _make_stream(degraded)
    result = stream._read(0, degraded.length)
    assert result == expected


# --- RAID6: single missing device (via P, and via Q), and dual missing devices --- #


def test_raid6_single_missing_device_every_slot() -> None:
    data_stripes = 5
    num_rows = 7
    chunk, _, original = _build_raid_chunk(data_stripes=data_stripes, nparity=2, num_rows=num_rows, seed=3)
    expected = _flatten(original)

    num_stripes = chunk.num_stripes
    for missing_phys in range(num_stripes):
        degraded = _drop_devices(chunk, [missing_phys])
        stream = _make_stream(degraded)
        result = stream._read(0, degraded.length)
        assert result == expected, f"mismatch with physical device {missing_phys} missing"


def test_raid6_dual_missing_data_devices() -> None:
    # Two data columns missing simultaneously (both P and Q survive): exercises the full
    # Reed-Solomon dual-erasure recovery path.
    data_stripes = 5
    num_rows = 7
    chunk, _, original = _build_raid_chunk(data_stripes=data_stripes, nparity=2, num_rows=num_rows, seed=4)
    expected = _flatten(original)
    num_stripes = chunk.num_stripes

    # Row 0: data columns live at physical indices 0..data_stripes-1 directly (row=0 => phys==col).
    degraded = _drop_devices(chunk, [1, 3])
    stream = _make_stream(degraded)
    result = stream._read(0, degraded.length)
    assert result == expected

    # Also test with a non-trivial row rotation: pick two physical devices and confirm correctness
    # across every row of the chunk (so at some rows both missing devices are data columns).
    for pair in [(0, 1), (2, 5), (num_stripes - 1, 0)]:
        degraded = _drop_devices(chunk, list(pair))
        stream = _make_stream(degraded)
        result = stream._read(0, degraded.length)
        assert result == expected, f"mismatch with physical devices {pair} missing"


def test_raid6_one_data_one_parity_missing() -> None:
    data_stripes = 4
    num_rows = 5
    chunk, _, original = _build_raid_chunk(data_stripes=data_stripes, nparity=2, num_rows=num_rows, seed=5)
    expected = _flatten(original)

    # Row 0: data column 0 is physical 0, P is physical data_stripes, Q is physical data_stripes+1.
    # Missing data col 0 + P (Q survives) at row 0.
    degraded = _drop_devices(chunk, [0, data_stripes])
    stream = _make_stream(degraded)
    result = stream._read(0, degraded.length)
    assert result == expected

    # Missing data col 0 + Q (P survives) at row 0.
    degraded = _drop_devices(chunk, [0, data_stripes + 1])
    stream = _make_stream(degraded)
    result = stream._read(0, degraded.length)
    assert result == expected


def test_raid6_too_many_missing_raises() -> None:
    data_stripes = 3
    chunk, _, _ = _build_raid_chunk(data_stripes=data_stripes, nparity=2, num_rows=1, seed=6)
    # Drop all 3 data columns simultaneously - unrecoverable, must not silently return wrong data.
    degraded = _drop_devices(chunk, [0, 1, 2])
    stream = _make_stream(degraded)
    with pytest.raises(Error):
        stream._read(0, degraded.length)


def test_partial_reads_within_reconstructed_stripe() -> None:
    # Reads that don't start at a stripe boundary, or that span multiple rows, should still
    # reconstruct correctly.
    data_stripes = 4
    num_rows = 4
    chunk, _, original = _build_raid_chunk(data_stripes=data_stripes, nparity=1, num_rows=num_rows, seed=7)
    expected = _flatten(original)

    degraded = _drop_devices(chunk, [1])
    stream = _make_stream(degraded)

    # Read a sub-range that starts mid-stripe and spans a row boundary.
    start = STRIPE_LENGTH // 2
    length = STRIPE_LENGTH * 2
    result = stream._read(start, length)
    assert result == expected[start : start + length]
