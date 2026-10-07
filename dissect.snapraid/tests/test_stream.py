from __future__ import annotations

import io

from dissect.snapraid.stream import CRC_IV, ContentStream, crc32c_update


def test_varint_round_trip_matches_upstream_encoding() -> None:
    """SnapRAID's varint continuation bit is inverted (high bit marks the LAST byte, not a
    continuation byte) -- verify a couple of hand-encoded values decode correctly.
    """
    # 0 -> single byte with high bit set: 0x80
    assert ContentStream(io.BytesIO(b"\x80")).read_u32() == 0
    # 5 -> 0x85 (5 | 0x80, single byte, since 5 < 128)
    assert ContentStream(io.BytesIO(b"\x85")).read_u32() == 5
    # 128 -> low 7 bits (0) in a non-final byte (0x00), then high 7 bits (1) in the final byte
    # (0x81): value = 0 | (1 << 7) = 128.
    assert ContentStream(io.BytesIO(b"\x00\x81")).read_u32() == 128
    # 300 = 0b1_0010_1100 -> low 7 bits 0b0101100=44 (non-final, 0x2c), remaining 0b10=2 (final,
    # 0x82): value = 44 | (2 << 7) = 300.
    assert ContentStream(io.BytesIO(b"\x2c\x82")).read_u32() == 300


def test_read_string_length_prefixed() -> None:
    # "hi" -> u64 length 2 (0x82) + raw bytes.
    stream = ContentStream(io.BytesIO(b"\x82hi"))
    assert stream.read_string() == "hi"


def test_read_string_empty() -> None:
    stream = ContentStream(io.BytesIO(b"\x80"))
    assert stream.read_string() == ""


def test_crc32c_matches_standard_check_value() -> None:
    """Cross-check against the well-known CRC-32C/ISCSI check value for the ASCII string
    "123456789" (0xE3069283) -- confirms the table/polynomial itself, independent of anything
    SnapRAID-specific.
    """
    result = crc32c_update(CRC_IV, b"123456789") ^ CRC_IV
    assert result == 0xE3069283


def test_content_stream_tracks_crc_incrementally() -> None:
    stream = ContentStream(io.BytesIO(b"123456789"))
    stream.read(9)
    assert stream.crc_before_trailer() == 0xE3069283


def test_peek_byte_does_not_consume() -> None:
    stream = ContentStream(io.BytesIO(b"\x01\x02"))
    assert stream.peek_byte() == 1
    assert stream.read_byte() == 1
    assert stream.peek_byte() == 2


def test_peek_byte_at_eof_returns_none() -> None:
    stream = ContentStream(io.BytesIO(b""))
    assert stream.peek_byte() is None
