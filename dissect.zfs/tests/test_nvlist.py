"""Synthetic/hand-built nvlist decode tests.

These do NOT depend on any real ZFS disk image -- every input buffer is constructed from
scratch by ``tests/_util/nvlist_builder.py``, an independent encoder, so the "expected" value
is known by construction rather than by trusting the parser under test. This is deliberately
step (a) of this project's validation order: prove the decoder against known-good synthetic
vectors *before* trusting it against real corpus fixtures (see tests/test_label.py).
"""

from __future__ import annotations

import pytest

from dissect.zfs import nvlist
from dissect.zfs.exceptions import InvalidNVListError
from tests._util import nvlist_builder as b


def test_empty_toplevel():
    buf = b.top_level([])
    assert nvlist.loads(buf) == {}


def test_scalar_types():
    buf = b.top_level(
        [
            b.boolean_pair("is_flag"),
            b.boolean_value_pair("is_true", True),
            b.boolean_value_pair("is_false", False),
            b.uint32_pair("a_uint32", 0xDEADBEEF),
            b.int32_pair("a_negative_int32", -42),
            b.uint64_pair("a_uint64", 0x0123456789ABCDEF),
            b.string_pair("a_string", "tank"),
        ]
    )
    result = nvlist.loads(buf)
    assert result == {
        "is_flag": True,
        "is_true": True,
        "is_false": False,
        "a_uint32": 0xDEADBEEF,
        "a_negative_int32": -42,
        "a_uint64": 0x0123456789ABCDEF,
        "a_string": "tank",
    }


def test_string_needing_padding():
    # "tank" is 4 bytes (no padding needed); "tank1" is 5 bytes (needs 3 bytes of padding) --
    # exercise the xdr_string alignment path explicitly, and confirm nothing after it desyncs.
    buf = b.top_level(
        [
            b.string_pair("name", "tank1"),
            b.uint32_pair("after", 7),
        ]
    )
    result = nvlist.loads(buf)
    assert result == {"name": "tank1", "after": 7}


def test_byte_array_and_uint8_array():
    buf = b.top_level(
        [
            b.byte_array_pair("raw", b"\x00\x01\x02\xff"),
            b.uint8_array_pair("nums", [1, 2, 3]),
        ]
    )
    result = nvlist.loads(buf)
    assert result["raw"] == b"\x00\x01\x02\xff"
    assert result["nums"] == [1, 2, 3]


def test_string_array():
    buf = b.top_level([b.string_array_pair("names", ["a", "bb", "ccc"])])
    assert nvlist.loads(buf) == {"names": ["a", "bb", "ccc"]}


def test_nested_nvlist():
    inner = [b.uint64_pair("guid", 12345), b.string_pair("type", "disk")]
    buf = b.top_level([b.nvlist_pair("vdev_tree", inner)])
    result = nvlist.loads(buf)
    assert result == {"vdev_tree": {"guid": 12345, "type": "disk"}}


def test_nvlist_array_no_pointer_table():
    """Regression guard for the specific claim in label.py's header comment: nested
    NVLIST_ARRAY elements are encoded back-to-back inline, with no separate pointer table.
    A builder that inserted one (or got the count wrong) would desync the decoder immediately
    since nvlist.loads has no tolerance for extra/missing bytes (the encoded_size resync check
    in _decode_list_body would fire).
    """
    children = [
        [b.string_pair("type", "disk"), b.uint64_pair("guid", 1)],
        [b.string_pair("type", "disk"), b.uint64_pair("guid", 2)],
        [b.string_pair("type", "disk"), b.uint64_pair("guid", 3)],
    ]
    buf = b.top_level([b.nvlist_array_pair("children", children)])
    result = nvlist.loads(buf)
    assert result == {
        "children": [
            {"type": "disk", "guid": 1},
            {"type": "disk", "guid": 2},
            {"type": "disk", "guid": 3},
        ]
    }


def test_realistic_raidz_vdev_tree_shape():
    """A cut-down but structurally realistic vdev_tree, shaped like what a real RAIDZ2 label's
    config nvlist contains (see test_label.py for the real-corpus version of this assertion) --
    proves the decoder handles the actual nesting depth/type mix (string + uint64 + nested
    NVLIST_ARRAY of NVLISTs, each themselves containing scalars) this project cares about,
    entirely synthetically.
    """
    children = [
        [
            b.string_pair("type", "disk"),
            b.uint64_pair("id", i),
            b.uint64_pair("guid", 1000 + i),
            b.string_pair("path", f"/dev/disk/by-id/virtio-RAIDDISK{i}"),
        ]
        for i in range(4)
    ]
    vdev_tree = [
        b.string_pair("type", "raidz"),
        b.uint64_pair("nparity", 2),
        b.uint64_pair("ashift", 12),
        b.uint64_pair("guid", 99999),
        b.nvlist_array_pair("children", children),
    ]
    buf = b.top_level(
        [
            b.string_pair("name", "tank"),
            b.uint64_pair("version", 5000),
            b.nvlist_pair("vdev_tree", vdev_tree),
        ]
    )
    result = nvlist.loads(buf)
    assert result["name"] == "tank"
    tree = result["vdev_tree"]
    assert tree["type"] == "raidz"
    assert tree["nparity"] == 2
    assert tree["ashift"] == 12
    assert len(tree["children"]) == 4
    assert [c["id"] for c in tree["children"]] == [0, 1, 2, 3]


def test_truncated_buffer_raises():
    buf = b.top_level([b.uint32_pair("a", 1)])
    with pytest.raises(InvalidNVListError):
        nvlist.loads(buf[:-2])


def test_bad_encoding_byte_raises():
    buf = bytearray(b.top_level([]))
    buf[0] = 0  # NV_ENCODE_NATIVE, not implemented
    with pytest.raises(InvalidNVListError):
        nvlist.loads(bytes(buf))


def test_unknown_data_type_raises():
    buf = b.top_level([b.pair("weird", 0xFF, 1, b"\x00\x00\x00\x00")])
    with pytest.raises(InvalidNVListError):
        nvlist.loads(buf)


def test_tampered_encoded_size_raises():
    """If a pair's self-reported encoded_size disagrees with what our own structural decode
    consumed, that's exactly the "something is wrong, fail loudly" case _decode_list_body
    guards against -- construct a valid buffer, then corrupt just the first pair's
    encoded_size field (the 4 bytes immediately after the 4-byte stream header + the 4-byte
    nvl_version + 4-byte nvl_nvflag fields, i.e. byte offset 12).
    """
    buf = bytearray(b.top_level([b.uint32_pair("a", 42)]))
    encoded_size_offset = 4 + 4 + 4  # stream header + nvl_version + nvl_nvflag
    original = int.from_bytes(buf[encoded_size_offset : encoded_size_offset + 4], "big")
    lied = (original + 4).to_bytes(4, "big")  # claim 4 bytes more than the pair actually is
    buf[encoded_size_offset : encoded_size_offset + 4] = lied
    with pytest.raises(InvalidNVListError):
        nvlist.loads(bytes(buf))
