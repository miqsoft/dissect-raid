"""A tiny, independent SnapRAID content-file *encoder* -- used only by this package's own
tests, to build small, deterministic content files without needing a real SnapRAID
installation or the evaluation corpus. Deliberately written independently from
``dissect.snapraid.content``'s decoder (rather than sharing code with it) so a round-trip test
that encodes then decodes is actually exercising two independent implementations of the same
wire format, not just checking a function against itself.
"""

from __future__ import annotations

from dissect.snapraid.stream import CRC_IV, crc32c_update


def write_varint(value: int) -> bytes:
    """The inverse of ``ContentStream.read_varint``: 7 bits per byte, high bit set on the
    final byte.
    """
    out = bytearray()
    while True:
        b = value & 0x7F
        value >>= 7
        if value:
            out.append(b)
        else:
            out.append(b | 0x80)
            return bytes(out)


def write_string(s: str) -> bytes:
    data = s.encode("utf-8")
    return write_varint(len(data)) + data


class ContentFileBuilder:
    """Accumulates tag bytes for a minimal, valid ``SNAPCNT2``-style content file."""

    def __init__(self, block_size: int = 262144, hash_size: int = 16):
        self.block_size = block_size
        self.hash_size = hash_size
        self._body = bytearray()
        self._n_mappings = 0

    def _tag(self, tag: str, payload: bytes = b"") -> None:
        self._body.append(ord(tag))
        self._body.extend(payload)

    def header(self) -> ContentFileBuilder:
        self._tag_raw(b"SNAPCNT2\n\x03\x00\x00")
        return self

    def _tag_raw(self, data: bytes) -> None:
        self._body.extend(data)

    def block_size_tag(self) -> ContentFileBuilder:
        self._tag("z", write_varint(self.block_size))
        return self

    def hash_size_tag(self) -> ContentFileBuilder:
        self._tag("y", write_varint(self.hash_size))
        return self

    def hash_algo(self, tag: str = "u", seed: bytes = b"\x00" * 16) -> ContentFileBuilder:
        """``'c'``: hash-algorithm tag byte (``u``/``k``/``m``) + the 16-byte hash seed."""
        self._tag("c", tag.encode("ascii") + bytes(seed[:16]).ljust(16, b"\x00"))
        return self

    def hole(self, mapping_idx: int, runs: list[tuple[int, list[bytes] | None]]) -> ContentFileBuilder:
        """``'h'``: one disk's hole record over ``blockmax`` positions, as runs of ``(count, hashes)``
        -- ``hashes`` given = DELETED blocks (``'o'``, one hash each), ``None`` = EMPTY (``'O'``).
        """
        payload = bytearray(write_varint(mapping_idx))
        for count, hashes in runs:
            payload += write_varint(count)
            if hashes is None:
                payload += b"O"
            else:
                payload += b"o"
                for h in hashes:
                    payload += h
        self._tag("h", bytes(payload))
        return self

    def blockmax_tag(self, blockmax: int) -> ContentFileBuilder:
        self._tag("x", write_varint(blockmax))
        return self

    def mapping(self, name: str, uuid: str, total_blocks: int = 0, free_blocks: int = 0) -> ContentFileBuilder:
        idx = self._n_mappings
        self._n_mappings += 1
        payload = write_string(name) + write_varint(idx) + write_varint(total_blocks) + write_varint(
            free_blocks) + write_string(uuid)
        self._tag("M", payload)
        return self

    def file(
        self,
        mapping_idx: int,
        path: str,
        size: int,
        block_positions_and_states: list[tuple[int, str]],
        block_hashes: list[bytes],
        mtime_sec: int = 0,
        inode: int = 1,
    ) -> ContentFileBuilder:
        payload = write_varint(mapping_idx) + write_varint(size) + write_varint(mtime_sec) + write_varint(
            0) + write_varint(inode) + write_string(path)
        self._tag("f", payload)
        for (pos, state), h in zip(block_positions_and_states, block_hashes, strict=False):
            state_tag = {"blk": "b", "chg": "g", "rep": "p", "new": "n"}[state]
            self._body.extend(state_tag.encode("ascii"))
            self._body.extend(write_varint(pos))
            self._body.extend(write_varint(1))
            if state != "new":
                self._body.extend(h)
        return self

    def parity(self, level: int, total_blocks: int, free_blocks: int, uuid: str) -> ContentFileBuilder:
        payload = write_varint(level) + write_varint(total_blocks) + write_varint(free_blocks) + write_string(uuid)
        self._tag("P", payload)
        return self

    def build(self) -> bytes:
        # The trailing 'N' tag byte itself is included in the CRC32C it certifies (confirmed
        # against a real content file -- see dissect.snapraid.stream's module docstring): the
        # checksum covers everything up to and including the 'N' byte, only the 4 raw CRC
        # bytes that follow it are excluded.
        body = bytes(self._body) + b"N"
        crc = crc32c_update(CRC_IV, body) ^ CRC_IV
        return body + crc.to_bytes(4, "little")
