# References (fetched directly from the real, current upstream source, not reconstructed
# from memory):
# - https://github.com/amadvance/snapraid/blob/master/cmdline/stream.c
#   -- sgetc/sgetb32/sgetb64/sgetbs/sgetble32 (the varint + length-prefixed-string wire format)
# - https://github.com/amadvance/snapraid/blob/master/cmdline/util.h
#   -- CRC_IV and the CRC32C table-based update (crc32c_plain_char/crc32c_gen_plain)
"""Low-level binary readers for SnapRAID's content-file wire format.

Two things about this format are easy to get wrong if you assume "the usual" varint/CRC
conventions instead of checking the real source:

1. **The varint continuation bit is inverted.** Most LEB128-style varints (protobuf, DWARF,
   ...) set the high bit on every byte *except* the last one ("more bytes follow"). SnapRAID's
   ``sgetb32``/``sgetb64`` do the opposite: the high bit marks the byte that *ends* the varint.
   Every non-final byte has its high bit clear and contributes 7 low bits; the final byte has
   its high bit set and contributes its low 7 bits as the most-significant chunk. Confirmed
   byte-for-byte against ``cmdline/stream.c``'s ``sgetb32``/``sgetb64``/``sputb32``/``sputb64``.

2. **The trailing CRC32C is the textbook "CRC-32C/ISCSI" convention: init and xorout both
   ``CRC_IV = 0xFFFFFFFF``.** A first read of ``stream.c`` (``sinit()`` sets
   ``s->crc_stream = CRC_IV``, and ``scrc()`` -- what ``state_read_content()``'s ``'N'`` tag
   compares against -- appears to return ``crc_stream`` with no further transform, while a
   *different* function, ``scrc_stream()``, is the one that XORs with ``CRC_IV`` again) reads
   as if the final XOR-out is skipped. That reading does not survive contact with a real
   captured content file: the 4-byte trailer of ``c5_snapraid/clean/disk0.raw``'s
   ``.snapraid.content`` only matches ``crc32c(body, init=CRC_IV) ^ CRC_IV`` over the *entire*
   preceding byte stream (header included) -- i.e. the ordinary, fully-inverted CRC-32C
   checksum most libraries (including the ``crc32c`` PyPI package used to cross-check this)
   compute by default. This module implements that empirically-confirmed form, not the
   no-final-XOR reading a source-only pass would produce -- a good reminder that this format
   has no public spec, and a plausible-looking source reading can still be wrong until checked
   against real bytes. Re-verify against a real captured file before trusting this on a future
   SnapRAID version.
"""

from __future__ import annotations

from typing import BinaryIO

from dissect.snapraid.exceptions import InvalidContentFileError

#: SnapRAID's CRC seed AND (empirically, see module docstring point 2) its final XOR-out value
#: (``cmdline/util.h``: ``#define CRC_IV 0xffffffffU``) -- the ordinary CRC-32C/ISCSI
#: convention.
CRC_IV = 0xFFFFFFFF

#: Reflected CRC32C (Castagnoli) polynomial, bit-reversed representation -- same constant the
#: real source's table (``CRC32C_0``) is built from.
_CRC32C_POLY = 0x82F63B78


def _build_crc32c_table() -> tuple[int, ...]:
    table = []
    for byte in range(256):
        crc = byte
        for _ in range(8):
            crc = (crc >> 1) ^ _CRC32C_POLY if crc & 1 else crc >> 1
        table.append(crc)
    return tuple(table)


#: Equivalent to upstream's ``CRC32C_0[256]`` table.
CRC32C_TABLE = _build_crc32c_table()


def crc32c_update(crc: int, data: bytes) -> int:
    """Feed ``data`` through the running CRC32C accumulator ``crc``, byte at a time -- the
    same table update ``crc32c_plain_char``/``crc32c_gen_plain`` perform. This is the "plain"
    (non-inverting) building block: callers seed with ``CRC_IV`` and XOR the final result with
    ``CRC_IV`` again to get the standard CRC-32C/ISCSI value (see ``ContentStream``).
    """
    for byte in data:
        crc = CRC32C_TABLE[(crc ^ byte) & 0xFF] ^ (crc >> 8)
    return crc


class ContentStream:
    """Wraps a binary file-like object open on a SnapRAID content file, tracking a running
    CRC32C the same way upstream's ``STREAM`` does, so the trailing ``'N'`` tag's stored CRC
    can be verified against what was actually decoded.
    """

    def __init__(self, fh: BinaryIO):
        self.fh = fh
        self.crc = CRC_IV

    def read(self, size: int) -> bytes:
        data = self.fh.read(size)
        if len(data) != size:
            raise InvalidContentFileError(f"Unexpected EOF: wanted {size} bytes, got {len(data)}")
        self.crc = crc32c_update(self.crc, data)
        return data

    def peek_byte(self) -> int | None:
        """Return the next byte without consuming it, or ``None`` at EOF -- used to detect the
        tag-loop's natural end (``sgetc() == EOF`` in the real source).
        """
        pos = self.fh.tell()
        data = self.fh.read(1)
        self.fh.seek(pos)
        return data[0] if data else None

    def read_byte(self) -> int:
        return self.read(1)[0]

    def read_varint(self, max_bits: int) -> int:
        """Read one SnapRAID varint (``sgetb32``/``sgetb64``): 7 bits per byte, little-endian
        chunk order, high bit of a byte set means "this is the last byte" (inverted from the
        usual convention -- see module docstring).
        """
        value = 0
        shift = 0
        while True:
            b = self.read_byte()
            if b & 0x80 == 0:
                value |= b << shift
                shift += 7
                if shift >= max_bits:
                    raise InvalidContentFileError(f"Varint exceeds {max_bits} bits")
                continue
            value |= (b & 0x7F) << shift
            return value

    def read_u32(self) -> int:
        return self.read_varint(32)

    def read_u64(self) -> int:
        return self.read_varint(64)

    def read_le32(self) -> int:
        """Raw little-endian 4-byte read (``sgetble32``) -- used only for the trailing CRC
        itself, which is NOT varint-encoded.
        """
        data = self.read(4)
        return data[0] | (data[1] << 8) | (data[2] << 16) | (data[3] << 24)

    def read_string(self, max_size: int = 65536) -> str:
        """Read a length-prefixed string (``sgetbs``): a ``u64`` byte length followed by that
        many raw bytes (no NUL terminator on disk).
        """
        length = self.read_u64()
        if length >= max_size:
            raise InvalidContentFileError(f"String length {length} exceeds max {max_size}")
        data = self.read(length) if length else b""
        return data.decode("utf-8", errors="surrogateescape")

    def crc_before_trailer(self) -> int:
        """The final CRC-32C/ISCSI value of everything read so far -- call this immediately
        before reading the trailing 'N' tag's stored CRC (before the 4 CRC bytes themselves
        are consumed, so they don't feed into their own checksum).
        """
        return self.crc ^ CRC_IV
