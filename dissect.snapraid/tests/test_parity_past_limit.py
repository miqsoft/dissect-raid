"""recover_file_partial past the single-parity limit: SnapRAID zero-pads every file's last block
into parity, so where every OTHER unknown block at a parity position ends before byte j, byte j of
the target is parity XOR the known blocks -- even with a second data disk of that position missing.
Rebuilt blocks are checked against the content file's per-block hash where that is possible.

Synthetic arrays only (no corpus): a content file built by the independent test encoder, an
in-memory parity file, and in-memory "disks". A disk left out of the array is missing.
"""

from __future__ import annotations

import io
from pathlib import Path

import pytest

from dissect.snapraid import content as content_mod
from dissect.snapraid.array import RecoveredBlock, SnapraidArray, UnrecoverableBlock
from dissect.snapraid.hash import spooky2_128
from dissect.snapraid.parity import ParityFile
from tests._util.content_builder import ContentFileBuilder

BS = 64
SEED = bytes(range(16))


def _pattern(n: int, salt: int) -> bytes:
    return bytes(((i * 7 + salt * 31) % 251) + 1 for i in range(n))  # never 0: zero-fill is visible


class _FakeDisk:
    """The subset of DiskSource that recover_file_partial uses, over in-memory file contents."""

    def __init__(self, files: dict[str, bytes]):
        self.files = files

    def read_block(self, path: str, block_idx: int, block_size: int, file_size: int) -> bytes:
        if path not in self.files:
            raise FileNotFoundError(path)
        data = self.files[path][block_idx * block_size : block_idx * block_size + min(block_size, max(
            0, file_size - block_idx * block_size))]
        return data + b"\x00" * (block_size - len(data))

    def close(self) -> None:
        pass


def _build(files: dict[str, tuple[str, bytes, list[int]]], present: set[str], live: dict | None = None,
           deleted: dict[str, list[tuple[int, bytes]]] | None = None, algo: str = "k") -> SnapraidArray:
    """``files``: disk -> (path, synced bytes, parity positions). ``live`` overrides what a present
    disk holds NOW (a change after the last sync). ``deleted``: disk -> [(position, old bytes)] --
    deleted blocks whose old data parity still holds.
    """
    disks = ["d0", "d1", "d2"]
    blockmax = 1 + max([max(p) for _, _, p in files.values()]
                       + [pos for v in (deleted or {}).values() for pos, _ in v])
    parity = bytearray(BS * blockmax)
    b = ContentFileBuilder(block_size=BS).header().block_size_tag().hash_algo(algo, SEED).blockmax_tag(blockmax)
    for name in disks:
        b.mapping(name, f"uuid-{name}")
    for di, name in enumerate(disks):
        if name not in files:
            continue
        path, data, positions = files[name]
        hashes = []
        for i, pos in enumerate(positions):
            chunk = data[i * BS : (i + 1) * BS]
            hashes.append(spooky2_128(chunk, SEED))
            for j, x in enumerate(chunk):
                parity[pos * BS + j] ^= x
        b.file(di, path, len(data), [(p, "blk") for p in positions], hashes)
    for name, blocks in (deleted or {}).items():
        di = disks.index(name)
        runs = []
        cur = 0
        for pos, old in sorted(blocks):
            if pos > cur:
                runs.append((pos - cur, None))
            runs.append((1, [spooky2_128(old, SEED)]))
            for j, x in enumerate(old):
                parity[pos * BS + j] ^= x
            cur = pos + 1
        if cur < blockmax:
            runs.append((blockmax - cur, None))
        b.hole(di, runs)
    b.parity(0, blockmax, 0, "uuid-parity")
    cf = content_mod.parse(io.BytesIO(b.build()))
    arr = SnapraidArray(content=cf, disk_images={}, parity_image=Path("/nonexistent/parity.raw"))
    for name in present:
        path, data, _ = files[name]
        arr._sources[name] = _FakeDisk({path: (live or {}).get(name, data)})
    arr._parity = ParityFile(io.BytesIO(bytes(parity)), BS)
    return arr


def _e1b_shaped() -> dict:
    """c5_snapraid/clean at 1/4096 scale: three one-block files at parity position 0, sizes
    65536, 131072 and 4096 B in a 262144-B block -> 16, 32 and 1 B in a 64-B block.
    """
    return {"d0": ("fixture_0.bin", _pattern(16, 0), [0]),
            "d1": ("fixture_1.bin", _pattern(32, 1), [0]),
            "d2": ("fixture_2.txt", _pattern(1, 2), [0])}


# The four rebuildable spans of the evaluation harness's SnapRAID parity-tail check, scaled:
# survivors (data disks present; parity always present) -> {target disk: (lo, end)}
TAIL_CHECK = {
    ("d2",): {"d0": None, "d1": (16, 32)},
    ("d1",): {"d0": (1, 16), "d2": None},
    ("d0",): {"d1": (1, 32), "d2": None},
    (): {"d0": None, "d1": (16, 32), "d2": None},
}


@pytest.mark.parametrize("survivors", list(TAIL_CHECK))
def test_tail_check_spans_are_rebuilt_byte_exact(survivors: tuple) -> None:
    files = _e1b_shaped()
    with _build(files, set(survivors)) as arr:
        for disk, span in TAIL_CHECK[survivors].items():
            path, truth, _ = files[disk]
            res = arr.recover_file_partial(disk, path)
            assert len(res.data) == len(truth)
            assert res.verdict == "partial"
            if span is None:  # a longer file on another missing disk covers every byte: nothing to rebuild
                assert res.recovered == []
                assert [(f.position, f.start, f.end) for f in res.failures] == [(0, 0, None)]
                assert res.data == b"\x00" * len(truth)
                continue
            lo, end = span
            assert res.data[lo:end] == truth[lo:end]
            assert res.data[:lo] == b"\x00" * lo
            assert [(f.position, f.start, f.end) for f in res.failures] == [(0, 0, lo)]
            (rec,) = res.recovered
            assert (rec.position, rec.source, rec.start, rec.end, rec.verified) == (
                0, "reconstructed_partial", lo, end, None)
            assert "UNVERIFIED" in rec.detail
            assert res.unverified == [rec]


def test_tail_check_total_matches_the_measured_319488_bytes_at_scale() -> None:
    files = _e1b_shaped()
    total = 0
    for survivors, targets in TAIL_CHECK.items():
        with _build(files, set(survivors)) as arr:
            for disk in targets:
                res = arr.recover_file_partial(disk, files[disk][0])
                total += sum(r.end - r.start for r in res.recovered if r.source == "reconstructed_partial")
    assert total * 4096 == 319488


def test_within_limit_rebuild_is_hash_verified() -> None:
    files = _e1b_shaped()
    with _build(files, {"d0", "d2"}) as arr:
        res = arr.recover_file_partial("d1", "fixture_1.bin")
        assert res.failures == []
        assert res.verdict == "recovered"
        assert res.data == files["d1"][1]
        (rec,) = res.recovered
        assert (rec.source, rec.verified, rec.start, rec.end) == ("reconstructed", True, 0, None)
        assert "hash-verified" in rec.detail
        assert res.unverified == []


def test_within_limit_rebuild_from_a_changed_coowner_is_rejected_not_returned() -> None:
    """d0 was modified after the last sync: parity XOR its live bytes is NOT d1's data. The block
    hash exposes that; the wrong bytes must not be handed back as a reconstruction.
    """
    files = _e1b_shaped()
    changed = bytearray(files["d0"][1])
    changed[3] ^= 0xFF
    with _build(files, {"d0", "d2"}, live={"d0": bytes(changed)}) as arr:
        res = arr.recover_file_partial("d1", "fixture_1.bin")
        assert res.recovered == []
        (f,) = res.failures
        assert (f.position, f.start, f.end) == (0, 0, None)
        assert "does NOT match" in f.reason
        assert res.data == b"\x00" * 32


def test_partial_rebuild_treats_a_coowner_failing_its_own_hash_as_unknown() -> None:
    """d0 (16 B) and d1 (32 B) missing; d2 (24 B) present but changed after sync at byte 20. d2
    reaches into d1's candidate range [16:32), fails its own hash, and so becomes an unknown: only
    [24:32) -- past every unknown's end -- is determined.
    """
    files = {"d0": ("a", _pattern(16, 0), [0]), "d1": ("b", _pattern(32, 1), [0]), "d2": ("c", _pattern(24, 2), [0])}
    changed = bytearray(files["d2"][1])
    changed[20] ^= 0x55
    with _build(files, {"d2"}, live={"d2": bytes(changed)}) as arr:
        res = arr.recover_file_partial("d1", "b")
        truth = files["d1"][1]
        (rec,) = res.recovered
        assert (rec.source, rec.start, rec.end) == ("reconstructed_partial", 24, 32)
        assert res.data[24:32] == truth[24:32]
        assert res.data[:24] == b"\x00" * 24
        (f,) = res.failures
        assert (f.start, f.end) == (0, 24)
        assert "rejected by their own hash" in f.reason
    # control: unchanged d2 passes its hash, and [16:32) comes back
    with _build(files, {"d2"}) as arr:
        res = arr.recover_file_partial("d1", "b")
        (rec,) = res.recovered
        assert (rec.start, rec.end) == (16, 32)
        assert res.data[16:32] == files["d1"][1][16:32]
        assert "hash-verified: 1 of 1" in rec.detail


def test_multi_block_target_is_decided_per_block() -> None:
    """d1: 160 B at positions 0,1,2. d0: 100 B at positions 0,1 (64 + 36 B). Both missing:
    block 0 has d0 covering all of it (nothing), block 1 has d0 ending at 36 (rebuild [36:64)),
    block 2 has no other owner (whole block, hash-verified).
    """
    files = {"d0": ("a", _pattern(100, 0), [0, 1]), "d1": ("b", _pattern(160, 1), [0, 1, 2]),
             "d2": ("c", _pattern(10, 2), [5])}
    truth = files["d1"][1]
    with _build(files, {"d2"}) as arr:
        res = arr.recover_file_partial("d1", "b")
        assert [(f.position, f.start, f.end) for f in res.failures] == [(0, 0, None), (1, 0, 36)]
        assert [(r.position, r.source, r.start, r.end, r.verified) for r in res.recovered] == [
            (1, "reconstructed_partial", 36, 64, None), (2, "reconstructed", 0, None, True)]
        assert res.data[:64 + 36] == b"\x00" * 100
        assert res.data[64 + 36 :] == truth[64 + 36 :]


def test_deleted_block_still_in_parity_is_an_unknown() -> None:
    """d0 has no file at position 0 but a DELETED block there whose old data parity still holds.
    Assuming d0 contributes zero would return wrong bytes for d1.
    """
    files = {"d1": ("b", _pattern(32, 1), [0]), "d2": ("c", _pattern(8, 2), [0])}
    with _build(files, {"d2"}, deleted={"d0": [(0, _pattern(40, 9))]}) as arr:
        res = arr.recover_file_partial("d1", "b")
        assert res.recovered == []
        (f,) = res.failures
        assert "deleted block" in f.reason
        assert res.data == b"\x00" * 32
    with _build(files, {"d2"}) as arr:  # control: without the deleted block, d1 is rebuilt whole
        res = arr.recover_file_partial("d1", "b")
        assert res.data == files["d1"][1]
        assert res.recovered[0].verified is True


def test_rebuild_with_an_unimplemented_hash_algorithm_is_marked_unverified() -> None:
    files = _e1b_shaped()
    with _build(files, {"d0", "d2"}, algo="m") as arr:  # metro: not implemented
        res = arr.recover_file_partial("d1", "fixture_1.bin")
        assert res.data == files["d1"][1]
        (rec,) = res.recovered
        assert rec.verified is None
        assert "UNVERIFIED" in rec.detail
        assert "metro" in rec.detail
        assert res.unverified == [rec]


def test_deleted_blocks_are_parsed_from_hole_records() -> None:
    files = {"d1": ("b", _pattern(32, 1), [0])}
    with _build(files, set(), deleted={"d0": [(2, _pattern(4, 3)), (3, _pattern(4, 4))]}) as arr:
        assert arr.content.deleted_blocks == [(0, 2), (0, 3)]


def test_result_tuples_keep_their_old_positional_form() -> None:
    assert UnrecoverableBlock(3, "why") == (3, "why", 0, None)
    assert RecoveredBlock(3, "direct", "d") == (3, "direct", "d", 0, None, None)
