from __future__ import annotations

from functools import reduce
from io import BytesIO
from operator import xor

import pytest

from dissect.volume.exceptions import RAIDError
from dissect.volume.raid.raid import PhysicalDisk, VirtualDisk
from dissect.volume.raid.stream import Layout, Level, RAID456Stream

STRIPE_SIZE = 16


def _xor_blocks(*blocks: bytes) -> bytes:
    return bytes(reduce(xor, byte_tuple) for byte_tuple in zip(*blocks, strict=True))


def _disk(data: bytes) -> PhysicalDisk:
    """Wrap an in-memory buffer as a PhysicalDisk with no extra offset/header."""
    return PhysicalDisk(BytesIO(data), offset=0, size=len(data))


def _make_raid5(missing: set[int]) -> tuple[RAID456Stream, list[bytes]]:
    """Build a single-stripe, 4-disk (3 data + 1 parity) RAID5 set using the LEFT_SYMMETRIC algorithm.

    For stripe 0 under LEFT_SYMMETRIC with 4 disks: pd_idx == 3 and dd_idx == disk index, i.e. disk 0/1/2 hold
    data blocks 0/1/2 and disk 3 holds their XOR parity.
    """
    data_blocks = [bytes(range(16)), bytes(range(16, 32)), bytes(range(32, 48))]
    parity_block = _xor_blocks(*data_blocks)
    all_blocks = [*data_blocks, parity_block]

    disks = {idx: (0, _disk(block)) for idx, block in enumerate(all_blocks) if idx not in missing}

    vd = VirtualDisk(
        name="test:raid5",
        uuid="raid5-test",
        size=STRIPE_SIZE * 3,
        level=Level.RAID5,
        layout=Layout.LEFT_SYMMETRIC,
        stripe_size=STRIPE_SIZE,
        num_disks=4,
        disk_map=disks,
    )

    return RAID456Stream(vd), all_blocks


def _gf_mul_by_2(byte_val: int) -> int:
    """Multiply a single GF(2^8) element by {02}, via the bitwise LFSR definition given directly in
    H. Peter Anvin, "The mathematics of RAID-6" (section 1, item 5, and section 3's C example).

    Deliberately independent of ``dissect.volume.raid.stream``'s log/exp-table-based GF
    implementation (``_gf_mul``/``_gf_pow_g``/etc.) even though both ultimately come from the same
    reference: this lets the hand-built test fixtures below serve as real cross-validation (two
    differently-coded implementations of the same well-known algorithm agreeing on the answer is
    meaningful; reusing the implementation under test to build its own "expected" values would not be).
    """
    result = (byte_val << 1) & 0xFF
    if byte_val & 0x80:
        result ^= 0x1D
    return result


def _gf_pow2_bytes(power: int, data: bytes) -> bytes:
    """Multiply every byte of ``data`` by ``g**power`` (``g`` = {02}), via repeated multiply-by-2."""
    result = bytes(data)
    for _ in range(power % 255):
        result = bytes(_gf_mul_by_2(b) for b in result)
    return result


def _compute_q(data_blocks: list[bytes]) -> bytes:
    """Compute the real Reed-Solomon "Q" syndrome for a list of data blocks (Anvin, equation 2),
    using the independent bitwise GF implementation above -- i.e. real, correct Q content, not a
    placeholder.
    """
    q = bytes(len(data_blocks[0]))
    for i, block in enumerate(data_blocks):
        q = _xor_blocks(q, _gf_pow2_bytes(i, block))
    return q


def _make_raid6(missing: set[int]) -> tuple[RAID456Stream, list[bytes]]:
    """Build a single-stripe, 5-disk (3 data + P + Q) RAID6 set using the PARITY_N algorithm.

    Under PARITY_N: disk 0/1/2 hold data blocks 0/1/2 (data slot == disk index, no rotation), disk 3
    holds P (XOR parity), disk 4 holds Q -- a real Reed-Solomon syndrome (see ``_compute_q``), needed
    now that RAID6 dual-disk-loss reconstruction actually reads Q.
    """
    data_blocks = [bytes(range(16)), bytes(range(16, 32)), bytes(range(32, 48))]
    p_block = _xor_blocks(*data_blocks)
    q_block = _compute_q(data_blocks)
    all_blocks = [*data_blocks, p_block, q_block]

    disks = {idx: (0, _disk(block)) for idx, block in enumerate(all_blocks) if idx not in missing}

    vd = VirtualDisk(
        name="test:raid6",
        uuid="raid6-test",
        size=STRIPE_SIZE * 3,
        level=Level.RAID6,
        layout=Layout.PARITY_N,
        stripe_size=STRIPE_SIZE,
        num_disks=5,
        disk_map=disks,
    )

    return RAID456Stream(vd), all_blocks


def _make_raid5_two_stripes(missing: set[int]) -> tuple[RAID456Stream, list[bytes]]:
    """Build a two-stripe, 4-disk (3 data + 1 parity) RAID5 set using the LEFT_SYMMETRIC algorithm.

    Under LEFT_SYMMETRIC with 4 disks, parity rotates one disk to the left each stripe and data
    disks wrap around starting right after the parity disk:

    - Stripe 0: pd_idx == 3; disks 0/1/2 hold data blocks 0/1/2 (same layout as ``_make_raid5``).
    - Stripe 1: pd_idx == 2; disks 3/0/1 hold data blocks 3/4/5 (in that disk order).

    This lets a single ``stream.read()`` call span both stripes in one go, exercising the
    ``_read`` loop's handling of multi-stripe reads (as opposed to the single-stripe-per-``read()``
    calls used elsewhere in this file).
    """
    data_blocks = [bytes([v] * STRIPE_SIZE) for v in range(6)]
    parity0 = _xor_blocks(*data_blocks[0:3])
    parity1 = _xor_blocks(*data_blocks[3:6])

    disk_contents = [
        data_blocks[0] + data_blocks[4],  # disk 0: stripe0 data0, stripe1 data4
        data_blocks[1] + data_blocks[5],  # disk 1: stripe0 data1, stripe1 data5
        data_blocks[2] + parity1,  # disk 2: stripe0 data2, stripe1 parity
        parity0 + data_blocks[3],  # disk 3: stripe0 parity, stripe1 data3
    ]

    disks = {idx: (0, _disk(content)) for idx, content in enumerate(disk_contents) if idx not in missing}

    vd = VirtualDisk(
        name="test:raid5-2stripe",
        uuid="raid5-test-2stripe",
        size=STRIPE_SIZE * 3 * 2,
        level=Level.RAID5,
        layout=Layout.LEFT_SYMMETRIC,
        stripe_size=STRIPE_SIZE,
        num_disks=4,
        disk_map=disks,
    )

    return RAID456Stream(vd), data_blocks


def test_raid5_multi_stripe_read_regression() -> None:
    # Regression test for a bug where `_read` seeked to the correct per-stripe offset but then
    # read the full remaining request `length` instead of the current stripe's clamped
    # `read_length`, over-reading on disk and corrupting/lengthening the result for any single
    # `read()` call spanning more than one stripe (which `AlignedStream.read()` does routinely for
    # reads >= one alignment unit). No disks are missing here, so this isolates that bug from the
    # reconstruction path.
    stream, blocks = _make_raid5_two_stripes(missing=set())

    stream.seek(0)
    got = stream.read(STRIPE_SIZE * 3 * 2)
    assert got == b"".join(blocks)


@pytest.mark.parametrize("missing_disk", [0, 1, 2, 3])
def test_raid5_multi_stripe_reconstruct_missing_data_disk(missing_disk: int) -> None:
    # Same multi-stripe single-`read()` scenario, but now with one physical disk missing throughout
    # (holding a data block in one stripe and either data or parity in the other), to confirm
    # reconstruction and the multi-stripe read fix compose correctly.
    stream, blocks = _make_raid5_two_stripes(missing={missing_disk})

    stream.seek(0)
    got = stream.read(STRIPE_SIZE * 3 * 2)
    assert got == b"".join(blocks)


@pytest.mark.parametrize("missing_disk", [0, 1, 2])
def test_raid5_reconstruct_single_missing_data_disk(missing_disk: int) -> None:
    stream, blocks = _make_raid5(missing={missing_disk})

    for logical_block in range(3):
        stream.seek(logical_block * STRIPE_SIZE)
        assert stream.read(STRIPE_SIZE) == blocks[logical_block]


def test_raid5_reconstruct_missing_parity_disk_is_happy_path() -> None:
    # Losing the parity disk (index 3) doesn't require reconstruction at all: every data disk is
    # still directly readable.
    stream, blocks = _make_raid5(missing={3})

    for logical_block in range(3):
        stream.seek(logical_block * STRIPE_SIZE)
        assert stream.read(STRIPE_SIZE) == blocks[logical_block]


def test_raid5_two_missing_disks_construction_succeeds_but_read_raises() -> None:
    # RAID5's max_degraded is 1; losing 2 of 4 disks no longer fails at construction time (the
    # class constructs unconditionally now, mirroring ChunkStream/RaidzStream in the sibling
    # dissect.btrfs/dissect.zfs packages -- see RAID456Stream's class docstring). The all-or-
    # nothing `.read()` path still raises, though: `_reconstruct_block` can't solve for a data disk
    # when the disks it needs are also gone, and unlike `read_partial`, `.read()` is not meant to
    # tolerate that.
    stream, _ = _make_raid5(missing={0, 1})
    stream.seek(0)
    with pytest.raises(RAIDError):
        stream.read(STRIPE_SIZE)


def test_raid5_construction_succeeds_with_only_one_of_three_disks() -> None:
    # A 3-disk RAID5 set (2 data + 1 parity -- the evaluation corpus's actual c1_mdadm_raid5
    # geometry) with only 1 disk present: 2 missing, beyond RAID5's max_degraded=1 tolerance. This
    # used to raise right here in __init__, before this fix -- construction now succeeds
    # unconditionally, regardless of how many disks are missing (see the class docstring). A
    # subsequent full non-partial `.read()` over the whole array may still legitimately fail (see
    # test_raid5_two_missing_disks_construction_succeeds_but_read_raises above for that half of the
    # behavior) -- construction succeeding on its own is the only thing under test here.
    data_blocks = [bytes(range(16)), bytes(range(16, 32))]
    parity_block = _xor_blocks(*data_blocks)
    all_blocks = [*data_blocks, parity_block]

    disks = {0: (0, _disk(all_blocks[0]))}  # only disk 0 survives

    vd = VirtualDisk(
        name="test:raid5-1of3",
        uuid="raid5-test-1of3",
        size=STRIPE_SIZE * 2,
        level=Level.RAID5,
        layout=Layout.LEFT_SYMMETRIC,
        stripe_size=STRIPE_SIZE,
        num_disks=3,
        disk_map=disks,
    )

    stream = RAID456Stream(vd)  # must not raise
    assert stream.disk_map == disks


def test_raid6_construction_succeeds_with_only_one_of_four_disks() -> None:
    # A 4-disk RAID6 set (2 data + P + Q -- the evaluation corpus's actual c1_mdadm_raid6 geometry)
    # with only 1 disk present: 3 missing, beyond RAID6's max_degraded=2 tolerance. Same as the
    # RAID5 test above, but for RAID6's higher tolerance ceiling -- construction must still succeed
    # unconditionally.
    data_blocks = [bytes(range(16)), bytes(range(16, 32))]
    p_block = _xor_blocks(*data_blocks)
    q_block = _compute_q(data_blocks)
    all_blocks = [*data_blocks, p_block, q_block]

    disks = {0: (0, _disk(all_blocks[0]))}  # only disk 0 survives

    vd = VirtualDisk(
        name="test:raid6-1of4",
        uuid="raid6-test-1of4",
        size=STRIPE_SIZE * 2,
        level=Level.RAID6,
        layout=Layout.PARITY_N,
        stripe_size=STRIPE_SIZE,
        num_disks=4,
        disk_map=disks,
    )

    stream = RAID456Stream(vd)  # must not raise
    assert stream.disk_map == disks


@pytest.mark.parametrize("missing_disk", [0, 1, 2])
def test_raid6_reconstruct_single_missing_data_disk_p_survives(missing_disk: int) -> None:
    # Data disk + Q both missing: P alone must be sufficient to reconstruct the data disk.
    stream, blocks = _make_raid6(missing={missing_disk, 4})

    for logical_block in range(3):
        stream.seek(logical_block * STRIPE_SIZE)
        assert stream.read(STRIPE_SIZE) == blocks[logical_block]


@pytest.mark.parametrize("missing_disk", [0, 1, 2])
def test_raid6_reconstruct_single_missing_data_disk_via_q(missing_disk: int) -> None:
    # A data disk and P (disk 3) are both missing; Q (disk 4) survives. Reconstructing from Q alone
    # requires Galois-field math (Anvin, equations 3-5) -- this used to be unsupported (raised), but
    # is now handled by `_reconstruct_via_q`.
    stream, blocks = _make_raid6(missing={missing_disk, 3})

    for logical_block in range(3):
        stream.seek(logical_block * STRIPE_SIZE)
        assert stream.read(STRIPE_SIZE) == blocks[logical_block]


@pytest.mark.parametrize(("missing_a", "missing_b"), [(0, 1), (0, 2), (1, 2)])
def test_raid6_reconstruct_two_missing_data_disks_via_p_and_q(missing_a: int, missing_b: int) -> None:
    # Two data disks missing, both P and Q survive. Straight XOR reconstruction can only recover a
    # single data disk from P; this now uses the dual-disk-loss Reed-Solomon path
    # (`_reconstruct_dual_data`, Anvin equations 6-20) to recover both missing disks correctly.
    stream, blocks = _make_raid6(missing={missing_a, missing_b})

    for logical_block in range(3):
        stream.seek(logical_block * STRIPE_SIZE)
        assert stream.read(STRIPE_SIZE) == blocks[logical_block]


def test_raid6_both_parity_disks_missing_needs_no_reconstruction() -> None:
    # P and Q both missing, but every data disk is present: no reconstruction is needed at all (the
    # data disks are read directly), and this must simply work without error.
    stream, blocks = _make_raid6(missing={3, 4})

    for logical_block in range(3):
        stream.seek(logical_block * STRIPE_SIZE)
        assert stream.read(STRIPE_SIZE) == blocks[logical_block]


def test_raid6_three_missing_disks_construction_succeeds_but_read_raises() -> None:
    # More loss than RAID6's max_degraded=2 allows no longer fails at construction time (see
    # RAID5's analogous test above), but a full non-partial `.read()` still raises: the disks
    # `_reconstruct_block` needs for any strategy are also gone.
    stream, _ = _make_raid6(missing={0, 1, 3})
    stream.seek(0)
    with pytest.raises(RAIDError):
        stream.read(STRIPE_SIZE)


# --- Front-of-disk-missing robustness -----------------------------------------------------------
#
# A disk that is *present* in disk_map is trusted completely: nothing checks whether its
# underlying size matches expectations, or whether its content is actually valid. This section
# tests that gap directly: a disk recovered from an evidence image with its front sectors gone can
# show up in two different shapes --
#
# - truncated (the image is shorter than expected, e.g. an imaging tool that skipped unreadable
#   sectors without zero-filling them) -- this IS caught, cleanly, at construction time.
# - zeroed-but-same-size (e.g. a ddrescue-style imager that zero-fills unreadable sectors, keeping
#   the file the same total length) -- this is NOT detectable here, and is not fixable without a
#   per-block checksum RAID4/5/6 simply doesn't have. Documented via a test below rather than
#   chased as a bug.
#
# These use the same 4-disk, single-stripe RAID5 fixture as test_raid5_reconstruct_single_missing_data_disk,
# but instead of *removing* a disk from disk_map, they leave it *present* with corrupted content --
# exactly the "disk_map entry that lies about itself" scenario the class docstring describes.


def _make_raid5_with_replaced_disk(
    replace_idx: int,
    replacement: bytes,
    replacement_size: int | None = None,
    also_missing: set[int] = frozenset(),
) -> RAID456Stream:
    """Same 4-disk, single-stripe RAID5 set as ``_make_raid5``, but with disk ``replace_idx``'s
    backing bytes swapped for ``replacement``. Disk ``replace_idx`` stays *present* in disk_map
    (that's the scenario under test); ``also_missing`` can drop other disks entirely, which is
    needed to force ``_reconstruct_block`` to actually read the parity disk (disk 3), since a
    straight read never touches it while every data disk is still present.

    ``replacement_size`` lets the disk's *claimed* size be set independently of the actual length
    of ``replacement`` -- this is what models a disk that still claims its original size even
    though its backing bytes are physically shorter (the truncated-front scenario).
    """
    data_blocks = [bytes(range(16)), bytes(range(16, 32)), bytes(range(32, 48))]
    parity_block = _xor_blocks(*data_blocks)
    all_blocks = [*data_blocks, parity_block]

    disks = {}
    for idx, block in enumerate(all_blocks):
        if idx in also_missing:
            continue
        content = replacement if idx == replace_idx else block
        size = replacement_size if (idx == replace_idx and replacement_size is not None) else len(content)
        disks[idx] = (0, PhysicalDisk(BytesIO(content), offset=0, size=size))

    vd = VirtualDisk(
        name="test:raid5-corrupt",
        uuid="raid5-test-corrupt",
        size=STRIPE_SIZE * 3,
        level=Level.RAID5,
        layout=Layout.LEFT_SYMMETRIC,
        stripe_size=STRIPE_SIZE,
        num_disks=4,
        disk_map=disks,
    )

    return RAID456Stream(vd)


@pytest.mark.parametrize("corrupt_idx", [0, 3])  # 0: a data disk; 3: the parity disk
def test_raid5_present_disk_truncated_front_raises_cleanly(corrupt_idx: int) -> None:
    # Disk `corrupt_idx` is present in disk_map and still *claims* its original size (16 bytes,
    # matching its siblings), but its actual backing bytes are only 10 long -- modeling an evidence
    # image recovered with its front sectors gone entirely (image now physically shorter than the
    # array's geometry says it should be). This must be rejected at construction time, before any
    # read is attempted, rather than silently returning a short/wrong read.
    with pytest.raises(RAIDError, match="inconsistent underlying file lengths"):
        _make_raid5_with_replaced_disk(corrupt_idx, replacement=bytes(range(10)), replacement_size=16)


def test_raid5_present_disk_inconsistent_claimed_size_raises() -> None:
    # Disk 0 claims a different size (8 bytes) than its siblings (16 bytes each), with content that
    # actually matches that (shorter) claim -- so the "underlying file length" cross-check alone
    # wouldn't catch it, but the "claimed size differs from siblings" cross-check does.
    with pytest.raises(RAIDError, match="inconsistent claimed sizes"):
        _make_raid5_with_replaced_disk(0, replacement=bytes(range(8)), replacement_size=8)


@pytest.mark.parametrize(
    ("corrupt_idx", "also_missing"),
    [
        (0, frozenset()),  # disk 0 (a data disk): read directly, no reconstruction involved
        (3, frozenset({1})),  # disk 3 (parity): disk 1 also missing, forcing reconstruction via disk3
    ],
)
def test_raid5_present_disk_zeroed_front_same_size_is_undetectable(
    corrupt_idx: int, also_missing: frozenset[int]
) -> None:
    # Disk `corrupt_idx` is present, claims the correct size (16 bytes, matching its actual backing
    # bytes -- no size mismatch of any kind), but its front bytes have been zeroed rather than
    # removed -- modeling an evidence image recovered via a ddrescue-style imager that zero-fills
    # unreadable sectors instead of shortening the file. This is NOT a bug: RAID4/5/6 has no
    # per-block checksum, so there is nothing in this data that could reveal the corruption, and
    # this test exists to document that structural fact rather than to chase it as fixable.
    #
    # A read straight through this disk (or, for the parity case, a reconstruction that uses it as
    # the parity source for a disk excluded via `also_missing`) succeeds without error and returns
    # bytes that no longer match the true content -- silently wrong, exactly as the class docstring
    # warns. (For the parity case, a second disk has to be dropped from disk_map entirely, since a
    # straight read never touches the parity disk while every data disk is still present.)
    data_blocks = [bytes(range(16)), bytes(range(16, 32)), bytes(range(32, 48))]
    parity_block = _xor_blocks(*data_blocks)
    all_blocks = [*data_blocks, parity_block]

    zeroed_front = bytes(4) + all_blocks[corrupt_idx][4:]  # first 4 bytes zeroed, rest untouched
    assert zeroed_front != all_blocks[corrupt_idx]  # sanity: the corruption actually changes content

    stream = _make_raid5_with_replaced_disk(corrupt_idx, replacement=zeroed_front, also_missing=also_missing)

    stream.seek(0)
    got = stream.read(STRIPE_SIZE * 3)
    assert got != b"".join(all_blocks)  # wrong, silently -- no RAIDError, no other signal
