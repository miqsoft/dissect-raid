"""EOF zero padding when the block checksum cannot decide (``raidz.SERVE_UNVERIFIED_EOF_PADDING``).

When the padding past a file's EOF, taken as known zeros, lets parity rebuild unreadable bytes of the
file but other bytes of the same block stay lost, the block checksum cannot check the rebuild. The
rebuild is then served with its own parity verdict, never "block checksum verified", if nothing was
rejected and every readable padding piece of the block reads as zero. Pins: switch off = the old gap;
on = exact on true zero padding, verdict "unverifiable rebuild"; a spare parity rejects a false zero
assumption (and agrees on a true one: "parity cross-check agrees"); a readable non-zero padding piece
refuses; the residual case (no spare parity, no readable padding) where a non-zero tail would be served
wrong; random damage never serves a wrong byte; the dRAID stream follows the same rule.
"""
from __future__ import annotations

import importlib.util
import random
import sys
from pathlib import Path

import pytest

from dissect.zfs import raidz
from dissect.zfs.draid_stream import DraidBlock, DraidStream

_spec = importlib.util.spec_from_file_location("_t_eof_known_zero", Path(__file__).with_name("test_eof_known_zero.py"))
T = importlib.util.module_from_spec(_spec)
sys.modules["_t_eof_known_zero"] = T
_spec.loader.exec_module(T)
SECTOR = T.SECTOR


@pytest.fixture
def switch(monkeypatch):
    def set_(on: bool) -> None:
        monkeypatch.setattr(raidz, "SERVE_UNVERIFIED_EOF_PADDING", on)
    return set_


def _case(nparity, ndata, eof_from_end, n_pad_cols_bad, pad=None, n_parity_bad=None):
    """One block. At its last position: the last ``n_pad_cols_bad`` data columns (padding) and the first
    data column (in the file) unreadable, plus ``n_parity_bad`` parity columns (default nparity - 1).
    At position 0: nparity + 1 data columns unreadable (in the file: lost for good, so the block
    checksum cannot decide)."""
    q = 4
    dcols = nparity + ndata
    psize = ndata * q * SECTOR
    rmap = raidz.compute_row_map(0, psize, T.ASHIFT, dcols, nparity)
    eof = psize - eof_from_end
    data = bytearray(T._payload(eof, 7) + bytes(psize - eof))
    if pad is not None:
        for i in range(eof, psize):
            data[i] = pad[i % len(pad)]
    ch = {i: T._Mem() for i in range(dcols)}
    T._write_row(ch, rmap, bytes(data))
    k = rmap.columns[-1].size - SECTOR
    dc = rmap.data_columns
    for c in dc[len(dc) - n_pad_cols_bad:]:
        T._bad(ch, c, k, k + SECTOR)
    T._bad(ch, dc[0], k, k + SECTOR)
    for p in range(1, 1 + (nparity - 1 if n_parity_bad is None else n_parity_bad)):
        T._bad(ch, rmap.columns[p], k, k + SECTOR)
    for c in dc[: nparity + 1]:
        T._bad(ch, c, 0, SECTOR)
    return rmap, ch, bytes(data), eof, k


def _read(rmap, ch, data, eof):
    verify = raidz.make_blkptr_verifier(T._cksum(data))
    return raidz.read_row_tolerant(rmap, ch, SECTOR, verify, known_zero=raidz.eof_known_sectors(rmap, eof),
                                   known_zero_unverified=True)


def _wrong_served(out, fails, truth, n):
    gap = bytearray(len(out))
    for o, ln, _r in fails:
        gap[o: o + ln] = b"\x01" * ln
    return sum(1 for i in range(n) if not gap[i] and out[i] != truth[i])


def _gap_at(fails, k):
    return any(o <= k < o + n for o, n, _r in fails)


@pytest.mark.parametrize("nparity,ndata", [(1, 3), (2, 3), (3, 4)])
def test_switch_off_keeps_the_gap_on_serves_exact(nparity, ndata, switch):
    rmap, ch, truth, eof, k = _case(nparity, ndata, SECTOR, 1)  # padding: the last column's last sector only
    switch(False)
    _o0, f0, _d0 = _read(rmap, ch, truth, eof)
    assert _gap_at(f0, k) and any(raidz.EOF_KNOWN_ZERO_NOT_SERVED in r for _o, _n, r in f0)
    switch(True)
    out, f1, d1 = _read(rmap, ch, truth, eof)
    assert not _gap_at(f1, k) and out[k: k + SECTOR] == truth[k: k + SECTOR]
    assert _wrong_served(out, f1, truth, eof) == 0
    assert raidz.EOF_PADDING_UNVERIFIED in d1 and raidz.VERDICT_CHECKSUM_VERIFIED not in d1
    assert raidz.rebuild_verdict(d1) == raidz.VERDICT_UNVERIFIABLE_REBUILD
    assert _gap_at(f1, 0)  # the bytes lost for good stay gaps


def test_spare_parity_rejects_a_false_zero_assumption_and_agrees_on_a_true_one(switch):
    switch(True)
    # RAID-Z2, 4 data columns, two padding columns + column 0 unreadable at the last position, both parities
    # readable: 3 unknowns without the mask, 1 with it -> two independent rebuilds of that column
    rmap, ch, truth, eof, k = _case(2, 4, 2 * SECTOR, 2, pad=b"\xa5", n_parity_bad=0)
    out, f, _d = _read(rmap, ch, truth, eof)
    assert _gap_at(f, k) and _wrong_served(out, f, truth, eof) == 0
    rmap, ch, truth, eof, k = _case(2, 4, 2 * SECTOR, 2, n_parity_bad=0)
    out, f, d = _read(rmap, ch, truth, eof)
    assert not _gap_at(f, k) and _wrong_served(out, f, truth, eof) == 0
    assert raidz.rebuild_verdict(d) in (raidz.VERDICT_CROSS_CHECK_AGREES, raidz.VERDICT_UNVERIFIABLE_REBUILD)
    assert raidz.rebuild_verdict(d) != raidz.VERDICT_CHECKSUM_VERIFIED


def test_rebuild_verdict_reads_the_check_phrase_before_the_padding_note():
    d = "rebuilt ...; every rebuilt sector cross-checked between parities, all agree; " + raidz.eof_unverified_note(1, 4096)
    assert raidz.rebuild_verdict(d) == raidz.VERDICT_CROSS_CHECK_AGREES
    d = "rebuilt ...; unverified: 1 of 1 rebuilt sector positions had a single reconstruction; " + raidz.eof_unverified_note(1, 4096)
    assert raidz.rebuild_verdict(d) == raidz.VERDICT_UNVERIFIABLE_REBUILD


def test_a_readable_nonzero_padding_piece_refuses(switch):
    switch(True)
    # RAID-Z1: padding = the last column's last sector (unreadable) + 1000 bytes before it (one whole readable
    # 512-byte piece); the "padding" is not zero -> refused
    rmap, ch, truth, eof, k = _case(1, 3, SECTOR + 1000, 1, pad=b"\x5a")
    out, f, _d = _read(rmap, ch, truth, eof)
    assert _gap_at(f, k) and _wrong_served(out, f, truth, eof) == 0
    assert any("readable padding pieces of the block are not zero" in r for _o, _n, r in f)


def test_residual_case_no_spare_parity_no_readable_padding(switch):
    # RAID-Z1, padding = exactly the unreadable last sector: nothing on the evidence checks the assumption.
    # A non-zero tail (which OpenZFS does not write in an uncompressed, unencrypted block) is served wrong,
    # with the verdict "unverifiable rebuild".
    switch(True)
    rmap, ch, truth, eof, k = _case(1, 3, SECTOR, 1, pad=b"\x5a")
    out, f, d = _read(rmap, ch, truth, eof)
    assert not _gap_at(f, k) and _wrong_served(out, f, truth, eof) == SECTOR
    assert raidz.rebuild_verdict(d) == raidz.VERDICT_UNVERIFIABLE_REBUILD


def test_random_damage_never_serves_a_wrong_byte(switch):
    rng = random.Random(20261006)
    closed = 0
    for trial in range(2000):
        nparity = 1 + trial % 3
        rmap, children, truth, eof = T._raidz_case(nparity, ndata=2 + trial % 4, q=1 + trial % 5, eof=None)
        T._random_damage(rng, rmap, children, 1 + trial % 6)
        verify = raidz.make_blkptr_verifier(T._cksum(truth)) if trial % 2 else None
        known = raidz.eof_known_sectors(rmap, eof)
        switch(False)
        _d0, f0, _x = raidz.read_row_tolerant(rmap, children, SECTOR, verify, known_zero=known)
        switch(True)
        d1, f1, x1 = raidz.read_row_tolerant(rmap, children, SECTOR, verify, known_zero=known, known_zero_unverified=True)
        assert _wrong_served(d1, f1, truth, len(truth)) == 0, trial
        g0, g1 = sum(n for _o, n, _r in f0), sum(n for _o, n, _r in f1)
        assert g1 <= g0, trial
        if g1 < g0 and f1:
            assert raidz.rebuild_verdict(x1) != raidz.VERDICT_CHECKSUM_VERIFIED, trial
        closed += g1 < g0
    assert closed > 0


@pytest.mark.parametrize("cfg", [T.DRAID1, T.DRAID2], ids=["draid1", "draid2"])
def test_draid_stream_serves_with_other_bytes_lost(cfg, switch):
    psize = cfg.ndata * 4 * SECTOR
    eof = psize - SECTOR
    rows, children, truth = T._draid_case(cfg, psize, eof)
    lost = T._draid_damage(rows, children)
    r0 = rows[0].rmap  # bytes lost for good in the first row
    for c in r0.data_columns[: r0.nparity + 1]:
        T._bad(children, c, 0, SECTOR)
    blocks = [DraidBlock(0, psize)]
    verify = raidz.make_blkptr_verifier(T._cksum(truth))
    switch(False)
    old = DraidStream(cfg, children, blocks, eof_known_zero=[(eof, verify)]).read_partial(0, psize)
    assert any(f.offset <= lost < f.offset + f.length and raidz.EOF_KNOWN_ZERO_NOT_SERVED in f.reason
               for f in old.failures)
    switch(True)
    new = DraidStream(cfg, children, blocks, eof_known_zero=[(eof, verify, True)]).read_partial(0, psize)
    assert not any(f.offset <= lost < f.offset + f.length for f in new.failures)
    assert new.data[lost: lost + SECTOR] == truth[lost: lost + SECTOR]
    assert new.failures and any(f.offset == 0 for f in new.failures)
    gaps = bytearray(psize)
    for f in new.failures:
        gaps[f.offset: f.offset + f.length] = b"\x01" * f.length
    assert all(gaps[i] or new.data[i] == truth[i] for i in range(eof))
    hit = [r for r in new.recovered if r.offset <= lost < r.offset + r.length]
    assert hit and all(r.verdict != raidz.VERDICT_CHECKSUM_VERIFIED for r in hit)
    assert all(raidz.EOF_PADDING_UNVERIFIED in r.detail for r in hit)


def test_caller_flag_not_known_unencrypted_keeps_the_gap(switch):
    switch(True)
    rmap, ch, truth, eof, k = _case(1, 3, SECTOR, 1)
    verify = raidz.make_blkptr_verifier(T._cksum(truth))
    known = raidz.eof_known_sectors(rmap, eof)
    _o, f, _d = raidz.read_row_tolerant(rmap, ch, SECTOR, verify, known_zero=known, known_zero_unverified=False)
    assert _gap_at(f, k) and any(raidz.EOF_KNOWN_ZERO_NOT_SERVED in r for _o2, _n, r in f)
    _o, f, _d = raidz.read_row_tolerant(rmap, ch, SECTOR, verify, known_zero=known)  # default: not known
    assert _gap_at(f, k)
    out, f, _d = raidz.read_row_tolerant(rmap, ch, SECTOR, verify, known_zero=known, known_zero_unverified=True)
    assert not _gap_at(f, k) and out[k: k + SECTOR] == truth[k: k + SECTOR]


def test_draid_entry_flag_not_known_unencrypted_keeps_the_gap(switch):
    switch(True)
    cfg = T.DRAID1
    psize = cfg.ndata * 4 * SECTOR
    eof = psize - SECTOR
    rows, children, truth = T._draid_case(cfg, psize, eof)
    lost = T._draid_damage(rows, children)
    r0 = rows[0].rmap
    for c in r0.data_columns[: r0.nparity + 1]:
        T._bad(children, c, 0, SECTOR)
    verify = raidz.make_blkptr_verifier(T._cksum(truth))
    for entry in ((eof, verify, False), (eof, verify)):  # the two-field form: not known unencrypted
        new = DraidStream(cfg, children, [DraidBlock(0, psize)], eof_known_zero=[entry]).read_partial(0, psize)
        assert any(f.offset <= lost < f.offset + f.length for f in new.failures)
