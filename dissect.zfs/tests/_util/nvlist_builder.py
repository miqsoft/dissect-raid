"""A tiny, independent, hand-rolled encoder for ZFS's on-disk packed-nvlist (XDR) format.

This is deliberately NOT implemented by importing/reusing anything from ``dissect.zfs.nvlist``
-- the whole point is to build known-good byte streams from first principles (per the on-disk
format described in ``nvpair.c``'s ``nvs_xdr_*`` functions) so that ``dissect.zfs.nvlist.loads``
can be exercised against inputs whose "expected" decoded value is knowable independently of the
parser under test, before we ever trust it against real disk images.

Only the encoder direction is implemented (and only for the subset of data types exercised by
the test suite) -- this is not a general nvlist library.
"""

from __future__ import annotations

# data_type_t values, duplicated here (not imported) on purpose -- see module docstring.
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
DATA_TYPE_STRING_ARRAY = 17
DATA_TYPE_NVLIST = 19
DATA_TYPE_NVLIST_ARRAY = 20
DATA_TYPE_BOOLEAN_VALUE = 21
DATA_TYPE_UINT8_ARRAY = 26


def _u32(n: int) -> bytes:
    return int(n).to_bytes(4, "big", signed=False)


def _i32(n: int) -> bytes:
    return int(n).to_bytes(4, "big", signed=True)


def _u64(n: int) -> bytes:
    return int(n).to_bytes(8, "big", signed=False)


def _pad4(b: bytes) -> bytes:
    rem = (-len(b)) % 4
    return b + b"\x00" * rem


def _xdr_string(s: str) -> bytes:
    raw = s.encode("utf-8")
    return _u32(len(raw)) + _pad4(raw)


def _xdr_bytes(raw: bytes) -> bytes:
    return _u32(len(raw)) + _pad4(raw)


def pair(name: str, data_type: int, nelem: int, value: bytes) -> bytes:
    """Build one complete nvpair (encoded_size + decoded_size + name + type + nelem + value)."""
    body = _xdr_string(name) + _u32(data_type) + _u32(nelem) + value
    total = 4 + 4 + len(body)  # encoded_size field covers itself + decoded_size + body
    return _u32(total) + _u32(total) + body


def boolean_pair(name: str) -> bytes:
    return pair(name, DATA_TYPE_BOOLEAN, 1, b"")


def boolean_value_pair(name: str, value: bool) -> bytes:
    return pair(name, DATA_TYPE_BOOLEAN_VALUE, 1, _u32(1 if value else 0))


def uint32_pair(name: str, value: int) -> bytes:
    return pair(name, DATA_TYPE_UINT32, 1, _u32(value))


def int32_pair(name: str, value: int) -> bytes:
    return pair(name, DATA_TYPE_INT32, 1, _i32(value))


def uint64_pair(name: str, value: int) -> bytes:
    return pair(name, DATA_TYPE_UINT64, 1, _u64(value))


def string_pair(name: str, value: str) -> bytes:
    return pair(name, DATA_TYPE_STRING, 1, _xdr_string(value))


def string_array_pair(name: str, values: list[str]) -> bytes:
    return pair(name, DATA_TYPE_STRING_ARRAY, len(values), b"".join(_xdr_string(v) for v in values))


def byte_array_pair(name: str, raw: bytes) -> bytes:
    return pair(name, DATA_TYPE_BYTE_ARRAY, len(raw), _xdr_bytes(raw))


def uint8_array_pair(name: str, values: list[int]) -> bytes:
    return pair(name, DATA_TYPE_UINT8_ARRAY, len(values), b"".join(_u32(v) for v in values))


def nvlist_body(pairs: list[bytes], version: int = 0, nvflag: int = 1) -> bytes:
    """Build a nested-or-top-level nvlist *body* (nvl_version, nvl_nvflag, pairs, terminator).

    This is what a ``DATA_TYPE_NVLIST``/``DATA_TYPE_NVLIST_ARRAY`` element's value consists of,
    and it's also what follows the 4-byte stream header for a top-level nvlist.
    """
    return _i32(version) + _u32(nvflag) + b"".join(pairs) + _u32(0) + _u32(0)


def nvlist_pair(name: str, pairs: list[bytes], version: int = 0, nvflag: int = 1) -> bytes:
    return pair(name, DATA_TYPE_NVLIST, 1, nvlist_body(pairs, version, nvflag))


def nvlist_array_pair(name: str, items: list[list[bytes]], version: int = 0, nvflag: int = 1) -> bytes:
    value = b"".join(nvlist_body(item_pairs, version, nvflag) for item_pairs in items)
    return pair(name, DATA_TYPE_NVLIST_ARRAY, len(items), value)


def top_level(pairs: list[bytes], version: int = 0, nvflag: int = 1, endian: int = 1) -> bytes:
    """Build a complete top-level packed nvlist stream: the 4-byte ``nvs_header_t`` plus body."""
    header = bytes([1, endian, 0, 0])  # encoding=NV_ENCODE_XDR(1), endian, 2 reserved bytes
    return header + nvlist_body(pairs, version, nvflag)
