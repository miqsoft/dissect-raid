"""SnapRAID's spooky2 block hash, against hashes a real SnapRAID wrote into the corpus's content
files (the evaluation corpus's c5_snapraid, clean and clean_realistic). The vectors are copied
here, so this test does not need the corpus.
"""

from __future__ import annotations

import pytest

from dissect.snapraid.hash import block_hash, hash_unavailable_reason, spooky2_128

CLEAN_SEED = bytes.fromhex("394ab4ff57f6b9c5be8511036b41cc37")
REALISTIC_SEED = bytes.fromhex("804de40b23a63ffd8c1de7559d3165df")

VECTORS = [
    # clean d2:fixture_2.txt, 4096 B = one 32-B pattern tiled 128 times (long path)
    (CLEAN_SEED, bytes.fromhex("c5ed27e9ddb53800d4e31f794bd6c84073623cd0c4caae5b7ab42ec967763fdd") * 128,
     "139bbae890b238b4ea1d4d05915bacd4"),
    # clean_realistic requests-2.28.1.egg-info/not-zip-safe, 1 B (under 192 B: SnapRAID has no short path)
    (REALISTIC_SEED, b"\n", "18bda2af2152078c7ca30372959e6bcd"),
    # clean_realistic python3.11/__phello__/__init__.py, 97 B
    (REALISTIC_SEED, bytes.fromhex(
        "696e697469616c697a6564203d20547275650a0a646566206d61696e28293a0a202020207072696e7428224865"
        "6c6c6f20776f726c642122290a0a6966205f5f6e616d655f5f203d3d20275f5f6d61696e5f5f273a0a20202020"
        "6d61696e28290a"), "fe066f70512eae370d4f864564075312"),
]


@pytest.mark.parametrize(("seed", "data", "expected"), VECTORS)
def test_spooky2_matches_snapraid_content_file_hashes(seed: bytes, data: bytes, expected: str) -> None:
    assert spooky2_128(data, seed).hex() == expected
    assert block_hash("spooky2", seed, data, 16).hex() == expected


def test_unimplemented_algorithms_give_none_with_a_reason() -> None:
    assert block_hash("murmur3", CLEAN_SEED, b"x") is None
    assert block_hash("metro", CLEAN_SEED, b"x") is None
    assert block_hash("spooky2", None, b"x") is None
    assert "not implemented" in hash_unavailable_reason("metro", CLEAN_SEED)
    assert "seed" in hash_unavailable_reason("spooky2", None)
    assert hash_unavailable_reason("spooky2", CLEAN_SEED) == ""
