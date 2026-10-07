# Reference: https://github.com/amadvance/snapraid/blob/master/cmdline/util.c (``memhash``) and
# cmdline/spooky2.c (SnapRAID's port of Bob Jenkins' public-domain SpookyHash V2).
"""SnapRAID's per-block hash, in pure Python, so that a block rebuilt from parity can be checked
against the hash the content file stores for it.

SnapRAID hashes the bytes of a block that belong to the file -- ``block_size`` bytes for every
block but the last, and the file's remaining bytes for the last one (no zero padding) -- with the
array's hash algorithm (``'c'`` tag) and 16-byte seed, and stores the first ``hash_size`` bytes of
the 128-bit digest. :func:`block_hash` reproduces that for ``spooky2`` (SnapRAID's default on 64-bit
hosts). It returns ``None`` for ``murmur3`` and ``metro``, which are not implemented here, so a
caller marks such a block *unverified* instead of guessing.

SnapRAID's SpookyHash differs from Bob Jenkins' reference ``SpookyHash::Hash128`` in one respect:
it has no "short" path. The reference hashes messages under 192 bytes with ``Short()``; SnapRAID
runs every message, however short, through the long path (whole 96-byte blocks through ``Mix``,
then the zero-padded tail block with its length in the last byte through ``End``). For messages of
192 bytes or more the two are identical. This was checked against the stored hashes of every
block of the corpus's two c5_snapraid content files (clean: 3 blocks; clean_realistic: every file
under 192 bytes matched only with the long path, 502 of 502, and every longer block sampled
matched too).
"""

from __future__ import annotations

import struct

_M64 = 0xFFFFFFFFFFFFFFFF

_SC_CONST = 0xDEADBEEFDEADBEEF
_SC_NUMVARS = 12
_SC_BLOCKSIZE = 8 * _SC_NUMVARS  # 96

_MIX_ROT = (11, 32, 43, 31, 17, 28, 39, 57, 55, 54, 22, 46)
_END_ROT = (44, 15, 34, 21, 38, 33, 10, 13, 38, 53, 42, 54)


def _mix(d: tuple, s: list) -> None:
    # SpookyHash::Mix, step i (indices mod 12):
    #   s[i] += d[i]; s[i+2] ^= s[i+10]; s[i+11] ^= s[i]; s[i] = rot(s[i], R[i]); s[i+11] += s[i+1]
    for i in range(12):
        a = (s[i] + d[i]) & _M64
        s[(i + 2) % 12] ^= s[(i + 10) % 12]
        j = (i + 11) % 12
        s[j] ^= a
        r = _MIX_ROT[i]
        s[i] = ((a << r) | (a >> (64 - r))) & _M64
        s[j] = (s[j] + s[(i + 1) % 12]) & _M64


def _end_partial(h: list) -> None:
    # SpookyHash::EndPartial, step i (indices mod 12):
    #   h[i+11] += h[i+1]; h[i+2] ^= h[i+11]; h[i+1] = rot(h[i+1], E[i])
    for i in range(12):
        j, k = (i + 11) % 12, (i + 1) % 12
        h[j] = (h[j] + h[k]) & _M64
        h[(i + 2) % 12] ^= h[j]
        r = _END_ROT[i]
        h[k] = ((h[k] << r) | (h[k] >> (64 - r))) & _M64


def spooky2_128(data: bytes, seed: bytes) -> bytes:
    """SnapRAID's SpookyHash V2 128-bit digest of ``data``: the long path for every length (see the
    module docstring), seeded with the seed's two little-endian 64-bit words; the digest is
    ``hash1 || hash2``, little-endian.
    """
    data = bytes(data)
    h1, h2 = struct.unpack("<2Q", seed[:16])
    s = [h1, h2, _SC_CONST] * 4  # h0=h3=h6=h9=hash1, h1=h4=h7=h10=hash2, h2=h5=h8=h11=const
    length = len(data)
    whole = (length // _SC_BLOCKSIZE) * _SC_BLOCKSIZE
    for words in struct.iter_unpack("<12Q", data[:whole]):
        _mix(words, s)
    remainder = length - whole
    buf = bytearray(data[whole:]) + bytearray(_SC_BLOCKSIZE - remainder)
    buf[_SC_BLOCKSIZE - 1] = remainder
    # SpookyHash V2 End(): add the last block, then EndPartial three times
    for i, w in enumerate(struct.unpack("<12Q", bytes(buf))):
        s[i] = (s[i] + w) & _M64
    _end_partial(s)
    _end_partial(s)
    _end_partial(s)
    return struct.pack("<2Q", s[0], s[1])


_IMPLEMENTED = {"spooky2": spooky2_128}


def block_hash(algo: str | None, seed: bytes | None, data: bytes, hash_size: int = 16) -> bytes | None:
    """The hash SnapRAID stores for a block whose file bytes are ``data`` (NOT zero-padded), or
    ``None`` when it cannot be computed here (no ``'c'`` tag seen, or an algorithm other than
    ``spooky2``).
    """
    fn = _IMPLEMENTED.get(algo or "")
    if fn is None or seed is None or len(seed) < 16:
        return None
    return fn(data, seed)[:hash_size]


def hash_unavailable_reason(algo: str | None, seed: bytes | None) -> str:
    """Why :func:`block_hash` returns ``None`` for this content file ('' if it does not)."""
    if seed is None or len(seed) < 16:
        return "the content file carries no hash seed ('c' tag)"
    if algo not in _IMPLEMENTED:
        return f"hash algorithm {algo!r} is not implemented here (only spooky2)"
    return ""
