"""Child identity check: ``check_child_by_checksums`` -- does the block-checksum evidence confirm that a child
nothing identifies (placed by elimination) belongs to this vdev?

SYNTHETIC (always run): the writer of test_draid_stream lays three blocks down; the true child must
come back ``verified``, a child replaced by another disk's bytes ``failed``, a child with no
checksums given ``unverifiable``, and a child that carries no data in any block contributes nothing.
REAL CORPUS (skipped when absent): c5_zfs_draid/clean_bigfile with the blockmap's fletcher-4 words;
child 4 is verified on the intact pool, and fails when its stream is another member's bytes.
"""

from __future__ import annotations

import hashlib

import pytest

from dissect.zfs.draid_stream import (
    ChildChecksumCheck,
    DraidStream,
    check_child_by_checksums,
    fletcher4,
)
from tests.test_draid_stream import CFG, _Sparse, real, synthetic  # noqa: F401 - fixtures


def _cks(blocks, payload: bytes):
    out, pos = [], 0
    for b in blocks:
        out.append(fletcher4(payload[pos: pos + b.psize]))
        pos += b.psize
    return out


def _foreign(seed: str, like: _Sparse) -> _Sparse:
    f = _Sparse()
    for idx in like.sectors:
        f.sectors[idx] = hashlib.sha256(f"{seed}{idx}".encode()).digest() * 128
    return f


def test_true_child_is_verified(synthetic):
    children, blocks, payload = synthetic
    s = DraidStream(CFG, children, blocks)
    ck = _cks(blocks, payload)
    for child in range(CFG.children):
        r = check_child_by_checksums(s, child, ck)
        assert r.failed == 0 and r.failed_blocks == []
        assert r.verdict in ("verified", "unverifiable")
        assert r.verified == r.checked == r.contributed  # nothing missing, every checksum given
    # at least the data-carrying children are positively verified
    assert sum(check_child_by_checksums(s, c, ck).verdict == "verified" for c in range(CFG.children)) >= 3


@pytest.mark.parametrize("child", range(CFG.children))
def test_a_foreign_disk_in_a_slot_fails_wherever_it_carries_data(synthetic, child):
    children, blocks, payload = synthetic
    ck = _cks(blocks, payload)
    true = check_child_by_checksums(DraidStream(CFG, children, blocks), child, ck)
    kids = dict(children)
    kids[child] = _foreign("other-pool", children[child])
    r = check_child_by_checksums(DraidStream(CFG, kids, blocks), child, ck)
    assert r.contributed == true.contributed
    if true.contributed:
        assert r.verdict == "failed"
        assert r.failed == r.checked == r.contributed
    else:
        assert r.verdict == "unverifiable" and r.checked == 0


def test_no_checksums_is_unverifiable_never_verified(synthetic):
    children, blocks, _payload = synthetic
    s = DraidStream(CFG, children, blocks)
    for child in range(CFG.children):
        r = check_child_by_checksums(s, child, [None] * len(blocks))
        assert r.verdict == "unverifiable" and r.checked == 0 and r.verified == 0


def test_blocks_with_a_failure_are_not_checked(synthetic):
    """Two children gone on a draid1: blocks that lose data are not 'checked', so a hole is never
    counted against (or for) the child under test."""
    children, blocks, payload = synthetic
    ck = _cks(blocks, payload)
    kids = {i: fh for i, fh in children.items() if i not in (0, 1)}
    s = DraidStream(CFG, kids, blocks)
    for child in kids:
        r = check_child_by_checksums(s, child, ck)
        assert r.failed == 0
        n_fail = sum(1 for i in range(len(blocks)) if s.read_block_partial(i).failures)
        assert r.checked <= len(blocks) - n_fail


def test_checksum_count_must_match_blocks(synthetic):
    children, blocks, _payload = synthetic
    with pytest.raises(ValueError):
        check_child_by_checksums(DraidStream(CFG, children, blocks), 0, [None])


def test_verdict_and_dict():
    r = ChildChecksumCheck(child=4, n_blocks=3, contributed=3, checked=2, verified=1, failed=1, failed_blocks=[2])
    assert r.verdict == "failed" and r.unchecked == 1
    d = r.as_dict()
    assert d["verdict"] == "failed" and d["failed_blocks_first"] == [2] and d["unchecked"] == 1
    assert ChildChecksumCheck(0, 1, 1, 1, 1, 0, []).verdict == "verified"
    assert ChildChecksumCheck(0, 1, 0, 0, 0, 0, []).verdict == "unverifiable"


def test_real_bigfile_child4_verified_and_a_wrong_disk_fails(real):  # noqa: F811
    children, blocks, doc, perms = real
    ck = [tuple(b["fletcher4"]) for b in doc["blocks"]]
    r = check_child_by_checksums(DraidStream(CFG, children, blocks, perms), 4, ck)
    # child 4 carries data in both permutation rows of bigfile.bin (48: data 3,4,1; 49: data 4,0,2)
    assert (r.verdict, r.contributed, r.checked, r.verified, r.failed) == ("verified", 512, 512, 512, 0)
    kids = dict(children)
    kids[4] = children[0]  # another member's bytes in slot 4: a wrong disk, read-only
    w = check_child_by_checksums(DraidStream(CFG, kids, blocks, perms), 4, ck)
    assert w.verdict == "failed" and w.failed == w.checked == 512
