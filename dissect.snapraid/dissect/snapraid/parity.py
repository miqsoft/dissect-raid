# Reference: https://github.com/amadvance/snapraid/blob/master/cmdline/parity.c
# (parity_write/parity_read: ``offset = pos * (data_off_t)block_size;`` -- fetched directly
# from the real, current upstream source).
"""The SnapRAID parity file: a flat, headerless array of ``block_size``-byte blocks, indexed
by the same global "parity-row position" space the content file's per-block ``position``
values live in (``parity_allocated_size()`` in the real source computes that shared address
space's extent from every data disk's highest-used position -- this module doesn't need to
reproduce that; a ``ContentFile``'s own ``blockmax`` is the same value, already parsed).

There is no header, no magic, no split/version markers inside the file itself -- correctness
here depends entirely on the caller supplying the right ``block_size`` (from the content
file's ``'z'`` tag) and position (from the content file's per-block ``position`` values).
"""

from __future__ import annotations

from pathlib import Path
from typing import BinaryIO

from dissect.snapraid.exceptions import ParityError


class ParityFile:
    """One parity file (one split of one parity level -- this project's corpus, and this
    package's recovery logic, only ever deals with a single split of level 0).
    """

    def __init__(self, fh: BinaryIO, block_size: int):
        if block_size <= 0:
            raise ParityError(f"Invalid block_size {block_size}")
        self.fh = fh
        self.block_size = block_size
        self.fh.seek(0, 2)
        self.size = self.fh.tell()

    @classmethod
    def open(cls, path: Path, block_size: int) -> ParityFile:
        return cls(open(path, "rb"), block_size)

    def close(self) -> None:
        self.fh.close()

    @property
    def block_count(self) -> int:
        return self.size // self.block_size

    def read_block(self, position: int) -> bytes:
        """Read the raw ``block_size`` bytes stored at parity-row ``position``. A position
        past the end of the (sparse-allocatable, but our corpus's parity files are fully
        materialized) parity file reads back as zero, matching how SnapRAID itself treats an
        unused/never-written parity block.
        """
        offset = position * self.block_size
        if offset >= self.size:
            return b"\x00" * self.block_size
        self.fh.seek(offset)
        data = self.fh.read(self.block_size)
        if len(data) < self.block_size:
            data = data + b"\x00" * (self.block_size - len(data))
        return data
