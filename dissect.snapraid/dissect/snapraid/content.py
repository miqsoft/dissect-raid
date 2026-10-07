# Reference: https://github.com/amadvance/snapraid/blob/master/cmdline/state.c
# (function ``state_read_content``, fetched directly from the real, current upstream source).
# Every tag byte, field order, and varint-vs-raw distinction below was read out of that
# function line by line, not reconstructed from memory or from any secondary description of
# the format -- there is no public spec for this format outside the reference implementation.
"""Parser for SnapRAID's binary content file (usually named ``.snapraid.content``, one or more
copies stored across the array per ``content /path/to/.snapraid.content`` config lines).

File format versions, per the real source's own comment (kept verbatim since it is the closest
thing SnapRAID has to a format changelog):

- ``SNAPCNT1`` / SnapRAID 4.0: first version.
- ``SNAPCNT2`` / SnapRAID 7.0: adds ``M``/``P`` (free-blocks-aware mapping/parity), deprecating
  ``m``/(older ``P``) -- still importable.
- ``SNAPCNT3`` / SnapRAID 11.0: adds ``y`` (hash size) and ``Q`` (multi-parity-file support),
  deprecating the older ``P``.
- ``SNAPCNT4`` / SnapRAID 15.0: adds ``d`` (dealloc, i.e. a file that freed blocks without a
  full rewrite).

This parser accepts all four header magics and dispatches every tag
``state_read_content()`` handles, so it stays byte-position-correct through tags this
package's own recovery logic doesn't use (``i``/``h``/``d``/``s``/``a``/``r``) rather than
silently desyncing on them.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import BinaryIO

from dissect.snapraid.exceptions import ContentFileCrcMismatchError, InvalidContentFileError
from dissect.snapraid.stream import ContentStream

#: The 12-byte header, one of these 4 exact values (magic + "\n\3\0\0").
HEADER_MAGICS = {f"SNAPCNT{n}\n\x03\x00\x00".encode() for n in range(1, 5)}

#: Default block hash size (bytes) absent an explicit ``'y'`` tag -- ``HASH_MAX`` in elem.h.
DEFAULT_HASH_SIZE = 16

#: Content-file hash-algorithm tag -> name (the ``'c'``/``'C'`` sub-command byte).
HASH_ALGO_BY_TAG = {
    ord("u"): "murmur3",
    ord("k"): "spooky2",
    ord("m"): "metro",
}

#: Per-block state tags (inside a file's block-run loop) -> canonical name.
_BLOCK_STATE_BY_TAG = {
    ord("b"): "blk",  # BLOCK_STATE_BLK: normal, hashed, in sync with parity
    ord("n"): "new",  # deprecated NEW -- no hash stored, zero-hash used
    ord("g"): "chg",  # BLOCK_STATE_CHG: changed since last sync, not yet rehashed
    ord("p"): "rep",  # BLOCK_STATE_REP: rewritten/replaced
}


@dataclass
class Block:
    """One block of a file: its global parity-row position, state, and (if present) hash."""

    position: int
    state: str
    hash: bytes | None


@dataclass
class FileEntry:
    """A SnapRAID ``'f'`` (file) record: everything needed to know *where* its bytes live in
    the shared parity-row address space, without touching the live filesystem at all.
    """

    disk_index: int
    path: str
    size: int
    mtime_sec: int
    mtime_nsec: int
    inode: int
    blocks: list[Block] = field(default_factory=list)

    @property
    def block_count(self) -> int:
        return len(self.blocks)


@dataclass
class DiskMapping:
    name: str
    uuid: str
    mapping_index: int
    total_blocks: int = 0
    free_blocks: int = 0


@dataclass
class ParitySplit:
    path: str
    uuid: str
    size: int


@dataclass
class ParityLevel:
    """One parity level (0 = the first/only parity disk for single-parity arrays like this
    project's ``c5_snapraid``; level >= 1 would be additional Reed-Solomon parity disks, e.g.
    RAID6-style -- see the package README for why that path is out of scope here).
    """

    level: int
    total_blocks: int
    free_blocks: int
    splits: list[ParitySplit] = field(default_factory=list)


@dataclass
class SymlinkEntry:
    disk_index: int
    path: str
    target: str


@dataclass
class HardlinkEntry:
    disk_index: int
    path: str
    target: str


@dataclass
class DirEntry:
    disk_index: int
    path: str


@dataclass
class ContentFile:
    """The fully decoded contents of one SnapRAID content-file copy."""

    version: str
    block_size: int
    hash_size: int
    hash_algo: str | None
    blockmax: int
    disks: list[DiskMapping] = field(default_factory=list)
    files: list[FileEntry] = field(default_factory=list)
    dirs: list[DirEntry] = field(default_factory=list)
    symlinks: list[SymlinkEntry] = field(default_factory=list)
    hardlinks: list[HardlinkEntry] = field(default_factory=list)
    parity_levels: dict[int, ParityLevel] = field(default_factory=dict)
    crc_ok: bool = False
    #: The 16-byte seed of the block hash (the c tag), needed to *verify* a block against its
    #: stored hash (memhash(kind, seed, ...) in upstream util.c). None if no c tag was seen.
    hash_seed: bytes | None = None
    #: ``(disk mapping index, position)`` of every DELETED block the ``'h'`` (hole) records keep: a
    #: block whose file is gone but whose old data parity still holds (upstream BLOCK_STATE_DELETED,
    #: written as the ``'o'`` sub-tag). Parity at such a position is NOT the XOR of the live blocks
    #: alone, so a parity rebuild there must treat that disk's contribution as unknown.
    deleted_blocks: list[tuple[int, int]] = field(default_factory=list)

    # -- convenience lookups -------------------------------------------------------------

    def disk_by_name(self, name: str) -> DiskMapping | None:
        return next((d for d in self.disks if d.name == name), None)

    def files_for_disk(self, name: str) -> list[FileEntry]:
        disk = self.disk_by_name(name)
        if disk is None:
            return []
        return [f for f in self.files if f.disk_index == disk.mapping_index]

    def get_file(self, disk_name: str, path: str) -> FileEntry | None:
        disk = self.disk_by_name(disk_name)
        if disk is None:
            return None
        return next((f for f in self.files if f.disk_index == disk.mapping_index and f.path == path), None)

    def block_owners_at(self, position: int) -> list[tuple[int, FileEntry, int]]:
        """Every ``(disk_index, file, block_idx_within_file)`` that claims parity-row
        ``position`` -- i.e. every real data contribution that must be XORed together (along
        with the parity block itself) to reconstruct any *one* of them. Built on demand rather
        than a persistent index since content files in this project's scope are small.
        """
        owners = []
        for f in self.files:
            for idx, block in enumerate(f.blocks):
                if block.position == position:
                    owners.append((f.disk_index, f, idx))
        return owners


def parse(fh: BinaryIO) -> ContentFile:
    """Parse a SnapRAID content file from an open binary stream, mirroring
    ``state_read_content()`` tag-for-tag.
    """
    stream = ContentStream(fh)

    header = stream.read(12)
    if header not in HEADER_MAGICS:
        if header[:7] != b"SNAPCNT":
            raise InvalidContentFileError(f"Invalid content file header: {header!r}")
        raise InvalidContentFileError(f"Unrecognized/newer content file version: {header!r}")
    version = header[:8].decode("ascii")

    content = ContentFile(version=version, block_size=0, hash_size=DEFAULT_HASH_SIZE, hash_algo=None, blockmax=0)
    mapping_disks: list[DiskMapping] = []  # index == on-disk 'mapping' index, in read order

    while True:
        tag = stream.peek_byte()
        if tag is None:
            break
        tag = stream.read_byte()

        if tag == ord("f"):
            _read_file(stream, content, mapping_disks)
        elif tag == ord("i"):
            _read_info(stream, content.blockmax)
        elif tag == ord("h"):
            _read_hole(stream, content.blockmax, content.hash_size, content.deleted_blocks)
        elif tag == ord("d"):
            _read_dealloc(stream, content)
        elif tag == ord("s"):
            content.symlinks.append(_read_link(stream, mapping_disks, SymlinkEntry))
        elif tag == ord("a"):
            content.hardlinks.append(_read_link(stream, mapping_disks, HardlinkEntry))
        elif tag == ord("r"):
            content.dirs.append(_read_dir(stream, mapping_disks))
        elif tag == ord("c"):
            algo_tag = stream.read_byte()
            content.hash_algo = HASH_ALGO_BY_TAG.get(algo_tag)
            content.hash_seed = stream.read(16)  # hash seed, HASH_MAX bytes -- used to verify rebuilt blocks
        elif tag == ord("C"):
            stream.read_byte()  # previous-hash algo tag
            stream.read(16)  # previous-hash seed
        elif tag == ord("z"):
            content.block_size = stream.read_u32()
        elif tag == ord("y"):
            content.hash_size = stream.read_u64()
        elif tag == ord("x"):
            content.blockmax = stream.read_u64()
        elif tag in (ord("m"), ord("M")):
            mapping_disks.append(_read_mapping(stream, tag))
        elif tag == ord("P"):
            _read_parity_p(stream, content)
        elif tag == ord("Q"):
            _read_parity_q(stream, content)
        elif tag == ord("N"):
            computed = stream.crc_before_trailer()
            stored = stream.read_le32()
            if stored != computed:
                raise ContentFileCrcMismatchError(
                    f"Content file CRC32C mismatch: stored={stored:#010x} computed={computed:#010x}"
                )
            content.crc_ok = True
        else:
            raise InvalidContentFileError(f"Unknown content file tag: {chr(tag)!r} ({tag:#x})")

    if not content.crc_ok:
        raise InvalidContentFileError("Reached EOF without finding the trailing 'N' CRC tag -- truncated file")

    content.disks = mapping_disks
    return content


def _read_mapping(stream: ContentStream, tag: int) -> DiskMapping:
    name = stream.read_string()
    mapping_index = stream.read_u32()
    total_blocks = 0
    free_blocks = 0
    if tag == ord("M"):  # 'M' adds free-space accounting over the deprecated 'm'
        total_blocks = stream.read_u64()
        free_blocks = stream.read_u64()
    uuid = stream.read_string()
    return DiskMapping(name=name, uuid=uuid, mapping_index=mapping_index, total_blocks=total_blocks,
                        free_blocks=free_blocks)


def _read_file(stream: ContentStream, content: ContentFile, mapping_disks: list[DiskMapping]) -> None:
    mapping = stream.read_u32()
    if mapping >= len(mapping_disks):
        raise InvalidContentFileError(f"File mapping index {mapping} out of range")
    size = stream.read_u64()
    mtime_sec = stream.read_u64()
    mtime_nsec_raw = stream.read_u32()
    # STAT_NSEC_INVALID is encoded as 0 on disk; a real value v is stored as v+1.
    mtime_nsec = None if mtime_nsec_raw == 0 else mtime_nsec_raw - 1
    inode = stream.read_u64()
    path = stream.read_string()
    if not path:
        raise InvalidContentFileError("Empty file path in content file")

    if content.block_size == 0:
        raise InvalidContentFileError("File entry before block size ('z' tag) was seen")
    blockmax = (size + content.block_size - 1) // content.block_size if size else 0

    entry = FileEntry(disk_index=mapping, path=path, size=size, mtime_sec=mtime_sec,
                       mtime_nsec=mtime_nsec, inode=inode)

    v_idx = 0
    while v_idx < blockmax:
        subtag = stream.read_byte()
        state = _BLOCK_STATE_BY_TAG.get(subtag)
        if state is None:
            raise InvalidContentFileError(f"Invalid block type tag in file '{path}': {chr(subtag)!r}")
        v_pos = stream.read_u64()
        v_count = stream.read_u64()
        if v_count == 0 or v_idx + v_count > blockmax:
            raise InvalidContentFileError(f"Block run out of range in file '{path}'")
        for _ in range(v_count):
            block_hash = None if state == "new" else stream.read(content.hash_size)
            entry.blocks.append(Block(position=v_pos, state=state, hash=block_hash))
            v_idx += 1
            v_pos += 1

    content.files.append(entry)


def _read_info(stream: ContentStream, blockmax: int) -> None:
    """Consume an ``'i'`` (per-block scrub/bad/rehash info) section without materializing it --
    not needed for staleness detection or parity recovery, but must be fully consumed to keep
    the tag stream aligned for whatever tag follows.
    """
    stream.read_u64()  # v_oldest
    v_pos = 0
    while v_pos < blockmax:
        v_count = stream.read_u64()
        flag = stream.read_u32()
        if flag & 1:
            stream.read_u64()  # relative timestamp
        v_pos += v_count


def _read_hole(stream: ContentStream, blockmax: int, hash_size: int,
               deleted: list[tuple[int, int]] | None = None) -> None:
    """Consume an ``'h'`` (hole -- anonymous retained hashes for blocks whose owning file was
    deleted, keyed only by position, no path) section. See the package README for why this
    package's recovery logic deliberately does not use these: by the time a file's name-bearing
    ``'f'`` record is gone, ``snapraid fix`` itself has nothing left to reconstruct either, so
    treating this as a *named*-file recovery path would misrepresent what upstream SnapRAID
    itself can still do. The DELETED positions (``'o'`` runs) are still recorded, in
    ``ContentFile.deleted_blocks``, for one reason only: parity at such a position still folds in
    the deleted block's old data, which a parity rebuild of a *named* file there must not assume
    to be zero.
    """
    mapping = stream.read_u32()  # mapping index
    v_pos = 0
    while v_pos < blockmax:
        v_count = stream.read_u64()
        subtag = stream.read_byte()
        if subtag == ord("o"):  # deleted: parity still holds the old data (hash of it follows)
            for i in range(v_count):
                stream.read(hash_size)
                if deleted is not None:
                    deleted.append((mapping, v_pos + i))
        elif subtag != ord("O"):
            raise InvalidContentFileError(f"Invalid hole type tag: {chr(subtag)!r}")
        v_pos += v_count


def _read_dealloc(stream: ContentStream, content: ContentFile) -> None:
    """Consume a ``'d'`` (dealloc -- SNAPCNT4/15.0+, a file that shrank without a full rewrite)
    section, fully (all per-block hashes), to keep the tag stream aligned. Not used for
    recovery here (same reasoning as ``_read_hole``): dealloc entries describe *freed* blocks
    of a file that still otherwise exists on disk, not a deleted file -- out of this package's
    staleness-window scope, and never produced by this project's own delete-a-whole-file
    ``c5_snapraid`` scenarios in the first place.
    """
    stream.read_u32()  # mapping index
    count = stream.read_u64()
    for _ in range(count):
        sub = stream.read_string()
        if not sub:
            raise InvalidContentFileError("Empty dealloc path")
        size = stream.read_u64()
        stream.read_u64()  # mtime_sec
        stream.read_u32()  # mtime_nsec
        blockmax = (size + content.block_size - 1) // content.block_size if size else 0
        for _ in range(blockmax):
            stream.read(content.hash_size)


def _read_link(stream: ContentStream, mapping_disks: list[DiskMapping], cls: type) -> object:
    mapping = stream.read_u32()
    if mapping >= len(mapping_disks):
        raise InvalidContentFileError(f"Link mapping index {mapping} out of range")
    path = stream.read_string()
    target = stream.read_string()
    if not path:
        raise InvalidContentFileError("Empty link path")
    return cls(disk_index=mapping, path=path, target=target)


def _read_dir(stream: ContentStream, mapping_disks: list[DiskMapping]) -> DirEntry:
    mapping = stream.read_u32()
    if mapping >= len(mapping_disks):
        raise InvalidContentFileError(f"Dir mapping index {mapping} out of range")
    path = stream.read_string()
    if not path:
        raise InvalidContentFileError("Empty dir path")
    return DirEntry(disk_index=mapping, path=path)


def _read_parity_p(stream: ContentStream, content: ContentFile) -> None:
    """Deprecated single-split 'P' parity tag (pre-SnapRAID 11.0). Still emitted/importable;
    normalized into the same ``ParityLevel`` shape as 'Q' so callers don't need to care which
    tag a given content file happened to use.
    """
    level = stream.read_u32()
    total_blocks = stream.read_u64()
    free_blocks = stream.read_u64()
    uuid = stream.read_string()
    content.parity_levels[level] = ParityLevel(
        level=level, total_blocks=total_blocks, free_blocks=free_blocks,
        splits=[ParitySplit(path="", uuid=uuid, size=0)],
    )


def _read_parity_q(stream: ContentStream, content: ContentFile) -> None:
    level = stream.read_u32()
    total_blocks = stream.read_u64()
    free_blocks = stream.read_u64()
    split_count = stream.read_u32()
    splits = []
    for _ in range(split_count):
        path = stream.read_string()
        uuid = stream.read_string()
        size = stream.read_u64()
        splits.append(ParitySplit(path=path, uuid=uuid, size=size))
    content.parity_levels[level] = ParityLevel(level=level, total_blocks=total_blocks, free_blocks=free_blocks,
                                                splits=splits)
