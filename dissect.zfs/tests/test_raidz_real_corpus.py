"""Real-corpus validation of raidz.py's PQ (2-column) and Q-only (single-column) Reed-Solomon
reconstruction, against testbed/corpus/c4_zfs_raidz2/clean/ (READ-ONLY -- only ever seeks+reads
small, specific per-row byte ranges; never a whole-file read of the 2GiB images).

Strategy (see raidz.py's header comment for the full story, including a genuinely-important
dead end this hit): rather than trying to locate a "known" fixture file's bytes (fragile/
ambiguous -- this project's fixtures are built from a periodically-tiled 32-byte block, which
is a known source of false-positive-looking matches, and a first attempt at this validation hit
exactly that trap), this scans DVA offsets for
rows where the real, on-disk P *and* Q both genuinely equal what raidz.py's own P/Q syndrome
helpers compute from the row's real data columns -- i.e. rows ZFS actually wrote as real RAIDZ2
stripes, as opposed to unwritten/reserved space or leftover bytes that can coincidentally satisfy
just the (cheaper, order-independent) P relationship alone. Once genuine rows are found, this
simulates columns being "missing" in-process (simply not reading them) and confirms
raidz.read_row() reconstructs EXACTLY the real bytes.

IMPORTANT CAVEAT (found during this validation, kept here rather than silently dropped): every
genuine row found in this corpus happens to have identical bytes in both of its data columns
(D0 == D1), which the periodically-tiled fixture-generation scheme makes unsurprising (any two
4096-byte-aligned windows within one contiguous 32-byte-tiled fixture are byte-identical, since
4096 is an exact multiple of 32). That degeneracy means this corpus, by itself, cannot
distinguish "Q correctly weights the first data column higher than the last" from the reverse
convention -- both would look identical when D0 == D1. That specific ambiguity was resolved
independently (NOT against this corpus) by creating a small local, throwaway ZFS pool (file
vdevs, non-periodic hand-chosen data, immediately destroyed afterwards) purely to observe real
Q bytes for genuinely-distinct data -- see raidz.py's header comment for that result. What THIS
test file validates is different and still real: that raidz.read_row()'s reconstruction
math reproduces the exact real bytes of this project's own corpus once a genuine row is located,
which is a meaningful end-to-end check even though it can't independently pin down the fold
direction.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from dissect.zfs import raidz
from tests._util.gpt import find_zfs_partition
from tests.conftest import CORPUS_ROOT

ASHIFT = 12
SECTOR = 1 << ASHIFT
DCOLS = 4
NPARITY = 2

# c_zfs.VDEV_LABEL_START_SIZE (2*VDEV_LABEL_SIZE + (7<<19)) -- how far into the *vdev's own*
# address space (i.e. right after the GPT partition start) the DVA-addressable region begins.
VDEV_LABEL_START_SIZE = 4194304

# Bounded scan range, kept small for a fast, always-run (not opt-in/slow-marked) test -- large
# enough to reliably find several genuine rows near the start of the pool's data area (the first
# one in this corpus was at sector_idx=57; scanning a further ~50x that gives
# headroom against the corpus being regenerated slightly differently) without re-scanning
# gigabytes on every test run.
MAX_SECTORS_TO_SCAN = 5000
MIN_GENUINE_ROWS_WANTED = 3


def _child_paths_and_partition_info(clean_disk_paths: list[Path]):
    entries = [find_zfs_partition(p) for p in clean_disk_paths]
    fhs = [p.open("rb") for p in clean_disk_paths]
    return fhs, entries


def _read_child(fhs, entries, devidx, vdev_relative_offset, size):
    fh = fhs[devidx]
    fh.seek(entries[devidx].offset + VDEV_LABEL_START_SIZE + vdev_relative_offset)
    return fh.read(size)


def _find_genuine_rows(fhs, entries, max_rows):
    """Scan ascending DVA offsets for rows whose real, on-disk P *and* Q both match what
    raidz.py's own present-column syndrome helpers compute -- see module docstring for why this
    (rather than a fixed byte-pattern search) is the robust way to find a genuine row in this
    particular (periodically-tiled-content) corpus.
    """
    genuine = []
    for sector_idx in range(MAX_SECTORS_TO_SCAN):
        dva_offset = sector_idx * SECTOR
        rmap = raidz.compute_row_map(offset=dva_offset, size=2 * SECTOR, ashift=ASHIFT, dcols=DCOLS, nparity=NPARITY)
        real = {col.map_index: _read_child(fhs, entries, col.devidx, col.offset, col.size) for col in rmap.columns}
        d_first, d_last = real[2], real[3]
        if not (any(d_first)) or not any(d_last):
            continue  # skip trivially-all-zero (almost certainly unwritten) candidates

        p_col = next(c for c in rmap.columns if c.map_index == 0)
        q_col = next(c for c in rmap.columns if c.map_index == 1)
        data_children = {
            col.devidx: raidz._StaticReader(real[col.map_index], col.offset) for col in rmap.data_columns
        }
        p_check = raidz._p_syndrome_present(rmap, data_children, p_col.size)
        if p_check != real[0]:
            continue
        q_check = raidz._q_syndrome_present(rmap, data_children, q_col.size)
        if q_check != real[1]:
            continue

        genuine.append((rmap, real))
        if len(genuine) >= max_rows:
            break
    return genuine


@pytest.fixture(scope="module")
def genuine_real_rows(clean_disk_paths: list[Path]):
    if not CORPUS_ROOT.is_dir():
        pytest.skip(f"real corpus not available (set RAID_CORPUS) at {CORPUS_ROOT}")
    fhs, entries = _child_paths_and_partition_info(clean_disk_paths)
    rows = _find_genuine_rows(fhs, entries, MIN_GENUINE_ROWS_WANTED)
    if len(rows) < MIN_GENUINE_ROWS_WANTED:
        pytest.skip(
            f"Only found {len(rows)} genuine real RAIDZ2 rows in the first {MAX_SECTORS_TO_SCAN} "
            "sectors of the real corpus -- corpus may have been rebuilt/changed; not failing the "
            "suite over this, but this validation didn't run meaningfully this time."
        )
    return rows


def test_real_corpus_has_genuine_rows(genuine_real_rows):
    # Just confirms the fixture above actually found something -- the interesting assertions are
    # in the tests below, which reuse this same fixture (module-scoped, so the scan runs once).
    assert len(genuine_real_rows) >= MIN_GENUINE_ROWS_WANTED


def test_pq_two_column_reconstruction_matches_real_corpus(genuine_real_rows):
    """Both real data columns "missing" simultaneously -> PQ reconstruction must reproduce the
    exact real on-disk bytes, for every genuine row found.
    """
    for rmap, real in genuine_real_rows:
        p_col, q_col, d0_col, d1_col = rmap.columns
        expected = real[2] + real[3]
        children = {
            p_col.devidx: raidz._StaticReader(real[0], p_col.offset),
            q_col.devidx: raidz._StaticReader(real[1], q_col.offset),
            d0_col.devidx: None,
            d1_col.devidx: None,
        }
        assert raidz.read_row(rmap, children) == expected


def test_q_only_single_column_reconstruction_matches_real_corpus(genuine_real_rows):
    """P + first data column "missing" -> Q-only single-column reconstruction must reproduce the
    exact real bytes, for every genuine row found.
    """
    for rmap, real in genuine_real_rows:
        p_col, q_col, d0_col, d1_col = rmap.columns
        expected = real[2] + real[3]
        children = {
            q_col.devidx: raidz._StaticReader(real[1], q_col.offset),
            d1_col.devidx: raidz._StaticReader(real[3], d1_col.offset),
            p_col.devidx: None,
            d0_col.devidx: None,
        }
        assert raidz.read_row(rmap, children) == expected


def test_p_only_single_column_reconstruction_matches_real_corpus(genuine_real_rows):
    """Q + second data column "missing" -> the existing P-XOR single-column path must still
    reproduce the exact real bytes for every genuine row found (regression check: this path
    predates the PQ/Q work).
    """
    for rmap, real in genuine_real_rows:
        p_col, q_col, d0_col, d1_col = rmap.columns
        expected = real[2] + real[3]
        children = {
            p_col.devidx: raidz._StaticReader(real[0], p_col.offset),
            d0_col.devidx: raidz._StaticReader(real[2], d0_col.offset),
            q_col.devidx: None,
            d1_col.devidx: None,
        }
        assert raidz.read_row(rmap, children) == expected
