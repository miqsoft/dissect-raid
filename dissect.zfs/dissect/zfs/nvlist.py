# References:
# - module/nvpair/nvpair.c in openzfs/zfs (nvs_xdr_* functions implement the on-disk XDR encoding)
# - include/sys/nvpair.h (data_type_t enum)
# - Empirically reverse-verified against the vdev label config nvlist of a real RAIDZ2 pool
#   member disk (see tests/test_nvlist.py::test_real_label_nvlist and the evaluation corpus
#   referenced in tests/conftest.py). In particular the exact byte layout of nested
#   DATA_TYPE_NVLIST and DATA_TYPE_NVLIST_ARRAY values (no separate "pointer table", each
#   element is simply encoded back-to-back inline) was confirmed against real on-disk bytes,
#   since some secondary sources describe an in-memory-only pointer table that does not
#   appear to exist in the on-disk XDR encoding.
"""Parser for ZFS's "packed nvlist" format (external representation, XDR-ish encoding).

ZFS uses nvlists (name-value lists) pervasively for self-describing (semi-)structured data,
most importantly the vdev label's pool/vdev configuration. On disk, nvlists are always stored
using the "native"/XDR packed encoding (``NV_ENCODE_XDR``), not the in-memory native C struct
layout. This module only implements decoding of that on-disk encoding; there is no encoder,
since this is a read-only forensic parser.

Only the data types actually observed (or plausible) in ZFS vdev label configs have been
exercised against real data: ``BOOLEAN``, ``BOOLEAN_VALUE``, the signed/unsigned integer
scalars, ``STRING``, ``NVLIST`` and ``NVLIST_ARRAY``. The array encodings for the other
scalar types are implemented per the documented XDR encoding rules but have only been
tested via synthetic round-trip vectors, not against a real ZFS on-disk fixture -- treat
those with a bit more suspicion if they ever produce something that looks wrong.
"""

from __future__ import annotations

from typing import Any

from dissect.zfs.exceptions import InvalidNVListError

#: nvlist stream encoding methods (``nvs_header_t.nvh_encoding``).
NV_ENCODE_NATIVE = 0
NV_ENCODE_XDR = 1

# data_type_t (include/sys/nvpair.h)
DATA_TYPE_UNKNOWN = 0
DATA_TYPE_BOOLEAN = 1
DATA_TYPE_BYTE = 2
DATA_TYPE_INT16 = 3
DATA_TYPE_UINT16 = 4
DATA_TYPE_INT32 = 5
DATA_TYPE_UINT32 = 6
DATA_TYPE_INT64 = 7
DATA_TYPE_UINT64 = 8
DATA_TYPE_STRING = 9
DATA_TYPE_BYTE_ARRAY = 10
DATA_TYPE_INT16_ARRAY = 11
DATA_TYPE_UINT16_ARRAY = 12
DATA_TYPE_INT32_ARRAY = 13
DATA_TYPE_UINT32_ARRAY = 14
DATA_TYPE_INT64_ARRAY = 15
DATA_TYPE_UINT64_ARRAY = 16
DATA_TYPE_STRING_ARRAY = 17
DATA_TYPE_HRTIME = 18
DATA_TYPE_NVLIST = 19
DATA_TYPE_NVLIST_ARRAY = 20
DATA_TYPE_BOOLEAN_VALUE = 21
DATA_TYPE_INT8 = 22
DATA_TYPE_UINT8 = 23
DATA_TYPE_BOOLEAN_ARRAY = 24
DATA_TYPE_INT8_ARRAY = 25
DATA_TYPE_UINT8_ARRAY = 26

# Single-value (non-array, non-string, non-nvlist) types that are encoded as one 4-byte XDR
# unit, keyed to (signed, size_hint) purely for documentation; all are unpacked as 4 bytes on
# the wire regardless of their "natural" C size.
_XDR_INT4_TYPES = {
    DATA_TYPE_BOOLEAN_VALUE,
    DATA_TYPE_BYTE,
    DATA_TYPE_INT8,
    DATA_TYPE_UINT8,
    DATA_TYPE_INT16,
    DATA_TYPE_UINT16,
    DATA_TYPE_INT32,
    DATA_TYPE_UINT32,
}
_SIGNED_INT4_TYPES = {DATA_TYPE_INT8, DATA_TYPE_INT16, DATA_TYPE_INT32}

_XDR_INT8_TYPES = {DATA_TYPE_INT64, DATA_TYPE_UINT64, DATA_TYPE_HRTIME}
_SIGNED_INT8_TYPES = {DATA_TYPE_INT64}

# Array element types that use xdr_array() with a fixed-per-element 4-byte encoded unit
# (as opposed to DATA_TYPE_BYTE_ARRAY, which uses a tightly packed xdr_bytes() encoding).
_ARRAY_INT4_ELEMENT_TYPES = {
    DATA_TYPE_INT8_ARRAY,
    DATA_TYPE_UINT8_ARRAY,
    DATA_TYPE_INT16_ARRAY,
    DATA_TYPE_UINT16_ARRAY,
    DATA_TYPE_INT32_ARRAY,
    DATA_TYPE_UINT32_ARRAY,
    DATA_TYPE_BOOLEAN_ARRAY,
}
_ARRAY_INT8_ELEMENT_TYPES = {DATA_TYPE_INT64_ARRAY, DATA_TYPE_UINT64_ARRAY}


def _align4(n: int) -> int:
    return (n + 3) & ~3


class _Cursor:
    """Tiny bounds-checked cursor over a ``bytes``-like buffer, advancing as it decodes."""

    __slots__ = ("buf", "pos")

    def __init__(self, buf: bytes, pos: int = 0):
        self.buf = buf
        self.pos = pos

    def take(self, n: int) -> bytes:
        end = self.pos + n
        if end > len(self.buf):
            raise InvalidNVListError(f"Unexpected end of nvlist data (wanted {n} bytes at offset {self.pos})")
        data = self.buf[self.pos : end]
        self.pos = end
        return data

    def u32(self) -> int:
        return int.from_bytes(self.take(4), "big", signed=False)

    def i32(self) -> int:
        return int.from_bytes(self.take(4), "big", signed=True)

    def u64(self) -> int:
        return int.from_bytes(self.take(8), "big", signed=False)

    def i64(self) -> int:
        return int.from_bytes(self.take(8), "big", signed=True)

    def xdr_string(self) -> str:
        length = self.u32()
        raw = self.take(length)
        pad = _align4(length) - length
        if pad:
            self.take(pad)
        return raw.decode("utf-8", errors="surrogateescape")

    def xdr_bytes(self) -> bytes:
        length = self.u32()
        raw = self.take(length)
        pad = _align4(length) - length
        if pad:
            self.take(pad)
        return raw


def loads(buf: bytes) -> dict[str, Any]:
    """Decode a top-level, self-describing packed nvlist buffer (as found on disk).

    This expects the full stream including the 4-byte ``nvs_header_t`` (encoding, endian,
    2 reserved bytes) that only appears once, at the very start of a top-level nvlist -- not
    on nested nvlists, which start directly at their ``nvl_version``/``nvl_nvflag`` fields.

    Args:
        buf: The raw bytes of a packed nvlist, e.g. a vdev label's config region.

    Returns:
        The decoded nvlist as a plain ``dict``. Nested nvlists become nested ``dict``s,
        ``NVLIST_ARRAY``/array values become ``list``s.
    """
    if len(buf) < 4:
        raise InvalidNVListError("Buffer too short to contain an nvlist header")

    encoding, endian, _reserved1, _reserved2 = buf[0], buf[1], buf[2], buf[3]
    if encoding != NV_ENCODE_XDR:
        raise InvalidNVListError(f"Unsupported nvlist encoding {encoding} (only NV_ENCODE_XDR is implemented)")
    if endian not in (0, 1):
        raise InvalidNVListError(f"Unexpected nvlist endian byte: {endian}")

    cursor = _Cursor(buf, 4)
    nvlist, _ = _decode_list_body(cursor)
    return nvlist


def _decode_list_body(cursor: _Cursor) -> tuple[dict[str, Any], int]:
    """Decode a single nvlist's body: ``nvl_version``, ``nvl_nvflag``, then a run of nvpairs
    terminated by an nvpair with ``encoded_size == 0``.

    Used both for the top-level list (after its 4-byte stream header) and recursively for
    every nested ``DATA_TYPE_NVLIST``/``DATA_TYPE_NVLIST_ARRAY`` element, which do *not* repeat
    the stream header.
    """
    start = cursor.pos
    _version = cursor.i32()
    _nvflag = cursor.u32()

    result: dict[str, Any] = {}
    while True:
        encoded_size = cursor.u32()
        if encoded_size == 0:
            # Terminator is two zero 4-byte ints: encoded_size and decoded_size.
            _decoded_size_zero = cursor.u32()
            break

        pair_start = cursor.pos - 4
        _decoded_size = cursor.u32()
        name = cursor.xdr_string()
        data_type = cursor.u32()
        nelem = cursor.u32()

        value = _decode_value(cursor, data_type, nelem)
        result[name] = value

        # Defensive resync: trust our own structural decode, but if it disagrees with the
        # nvpair's self-reported encoded_size, something is wrong with our understanding of
        # this particular type's encoding -- fail loudly rather than silently desyncing.
        consumed = cursor.pos - pair_start
        if consumed != encoded_size:
            raise InvalidNVListError(
                f"nvpair {name!r} (type {data_type}): decoded {consumed} bytes but "
                f"encoded_size says {encoded_size}"
            )

    return result, cursor.pos - start


def _decode_value(cursor: _Cursor, data_type: int, nelem: int) -> Any:
    if data_type == DATA_TYPE_BOOLEAN:
        # No value at all -- presence of the nvpair itself is the boolean "true".
        return True

    if data_type in _XDR_INT4_TYPES:
        v = cursor.i32() if data_type in _SIGNED_INT4_TYPES else cursor.u32()
        return bool(v) if data_type == DATA_TYPE_BOOLEAN_VALUE else v

    if data_type in _XDR_INT8_TYPES:
        return cursor.i64() if data_type in _SIGNED_INT8_TYPES else cursor.u64()

    if data_type == DATA_TYPE_STRING:
        return cursor.xdr_string()

    if data_type == DATA_TYPE_BYTE_ARRAY:
        return cursor.xdr_bytes()

    if data_type == DATA_TYPE_STRING_ARRAY:
        return [cursor.xdr_string() for _ in range(nelem)]

    if data_type in _ARRAY_INT4_ELEMENT_TYPES:
        signed = data_type in (DATA_TYPE_INT8_ARRAY, DATA_TYPE_INT16_ARRAY)
        if data_type == DATA_TYPE_BOOLEAN_ARRAY:
            return [bool(cursor.i32() if signed else cursor.u32()) for _ in range(nelem)]
        return [(cursor.i32() if signed else cursor.u32()) for _ in range(nelem)]

    if data_type in _ARRAY_INT8_ELEMENT_TYPES:
        signed = data_type == DATA_TYPE_INT64_ARRAY
        return [(cursor.i64() if signed else cursor.u64()) for _ in range(nelem)]

    if data_type == DATA_TYPE_NVLIST:
        nested, _ = _decode_list_body(cursor)
        return nested

    if data_type == DATA_TYPE_NVLIST_ARRAY:
        items = []
        for _ in range(nelem):
            nested, _ = _decode_list_body(cursor)
            items.append(nested)
        return items

    raise InvalidNVListError(f"Unsupported/unknown nvlist data type: {data_type}")
