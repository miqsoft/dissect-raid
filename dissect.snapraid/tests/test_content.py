from __future__ import annotations

import hashlib
import io

import pytest

from dissect.snapraid import content
from dissect.snapraid.exceptions import ContentFileCrcMismatchError, InvalidContentFileError
from tests._util.content_builder import ContentFileBuilder


def _fake_hash(seed: str) -> bytes:
    return hashlib.sha256(seed.encode()).digest()[:16]


def test_parse_synthetic_content_file_round_trip() -> None:
    """Encode a small content file with an independent encoder (tests/_util/content_builder.py,
    not the parser's own machinery) and verify the parser decodes it back correctly -- two
    independent implementations of the same wire format agreeing, not a function checking
    itself.
    """
    h0 = _fake_hash("block0")
    h1 = _fake_hash("block1")
    data = (
        ContentFileBuilder(block_size=4096, hash_size=16)
        .header()
        .block_size_tag()
        .hash_size_tag()
        .hash_algo("u")
        .mapping("d0", "uuid-d0", total_blocks=10, free_blocks=9)
        .mapping("d1", "uuid-d1", total_blocks=10, free_blocks=10)
        .file(0, "example.bin", 4096, [(0, "blk")], [h0])
        .file(1, "other.bin", 4096, [(0, "blk")], [h1])
        .parity(0, 10, 9, "uuid-parity")
        .build()
    )

    cf = content.parse(io.BytesIO(data))

    assert cf.version == "SNAPCNT2"
    assert cf.block_size == 4096
    assert cf.hash_size == 16
    assert cf.hash_algo == "murmur3"
    assert cf.crc_ok is True
    assert [d.name for d in cf.disks] == ["d0", "d1"]

    example = cf.get_file("d0", "example.bin")
    assert example is not None
    assert example.size == 4096
    assert example.blocks == [content.Block(position=0, state="blk", hash=h0)]

    other = cf.get_file("d1", "other.bin")
    assert other is not None
    assert other.blocks[0].hash == h1

    assert 0 in cf.parity_levels
    assert cf.parity_levels[0].total_blocks == 10


def test_block_owners_at_finds_every_disk_sharing_a_position() -> None:
    h0, h1 = _fake_hash("a"), _fake_hash("b")
    data = (
        ContentFileBuilder()
        .header()
        .block_size_tag()
        .hash_size_tag()
        .mapping("d0", "u0")
        .mapping("d1", "u1")
        .file(0, "a.bin", 262144, [(0, "blk")], [h0])
        .file(1, "b.bin", 262144, [(0, "blk")], [h1])
        .parity(0, 1, 0, "up")
        .build()
    )
    cf = content.parse(io.BytesIO(data))

    owners = cf.block_owners_at(0)
    assert {(o[0], o[1].path) for o in owners} == {(0, "a.bin"), (1, "b.bin")}


def test_invalid_header_raises() -> None:
    with pytest.raises(InvalidContentFileError):
        content.parse(io.BytesIO(b"NOTASNAPFILE"))


def test_truncated_file_raises_invalid_content_file() -> None:
    data = ContentFileBuilder().header().block_size_tag().hash_size_tag().build()
    # Chop off the trailing CRC to simulate a truncated/torn write.
    truncated = data[:-4]
    with pytest.raises(InvalidContentFileError):
        content.parse(io.BytesIO(truncated))


def test_corrupted_body_fails_crc_check() -> None:
    h0 = _fake_hash("a")
    data = bytearray(
        ContentFileBuilder()
        .header()
        .block_size_tag()
        .hash_size_tag()
        .mapping("d0", "u0")
        .file(0, "a.bin", 4096, [(0, "blk")], [h0])
        .parity(0, 1, 0, "up")
        .build()
    )
    # Flip a bit deep in the body (well before the trailing CRC) -- the parser should still
    # decode the tag structure fine (it's not corrupted in a structural sense) but must catch
    # the CRC mismatch, exactly like a real SnapRAID would refuse a bit-flipped content file.
    data[20] ^= 0x01
    with pytest.raises(ContentFileCrcMismatchError):
        content.parse(io.BytesIO(bytes(data)))
