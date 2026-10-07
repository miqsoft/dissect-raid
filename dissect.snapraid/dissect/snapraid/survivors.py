"""No content file on the survivors: read the surviving data disks' OWN files.

Every SnapRAID data disk is an ordinary file system (ext4 in this corpus) holding whole files. The
content file is what maps those files onto parity positions; without it there is no file-to-block
map, :meth:`~dissect.snapraid.array.SnapraidArray.recover_file_partial` cannot be called, and the
parity member is of no use. The files that sit on a SURVIVING data disk are still there, though,
whole, in that disk's own file system. :func:`read_survivor_files` returns exactly those, as plain
direct reads, and nothing else:

- no parity is read and nothing is rebuilt (without the content file there is no block map to
  rebuild with);
- the files of the disks that are NOT among the survivors are unknown -- not even their names -- so
  they are a gap the result states (``SurvivorRead.absent``), never a list this module invents;
- a member whose root holds the parity file (``parity_name``, outside knowledge from snapraid.conf,
  as everywhere in this package) is the parity disk and contributes no files; without a content file
  its identity cannot be checked against the ParitySplit UUID, so the name is all there is, and the
  result says so;
- SnapRAID's own files at a data disk's root (the content file name and its ``.lock`` / ``.tmp``
  companions) are not array data and are skipped by name;
- array membership itself cannot be checked without a content file (the content file is what names
  each data disk's file-system UUID), so every file is labelled with the member it was read from and
  that member's own file-system UUID, and ``SurvivorRead.membership`` says the check was not possible.

A byte range of a file that does not read (an unreadable sector) is zero in ``data`` and listed in
``SurvivorFile.failures`` as a FILE byte range, exact to ``granule`` (default 512), the same
sector-granular reads :meth:`DiskSource.read_block_ranges` gives recover_file_partial. A file whose
inode or extent map does not read fails as a whole (``failures`` = ``[(0, size, reason)]``). Images
are opened ``"rb"`` only.

Walk order: depth first, each directory's entries sorted by their raw name bytes, so the order does
not depend on the directory's on-disk layout (and is the order a byte-wise sort in another reader
gives).
"""

from __future__ import annotations

import stat
from pathlib import Path
from typing import Literal, NamedTuple

from dissect.snapraid.array import DiskSource

DEFAULT_CONTENT_NAME = ".snapraid.content"  # snapraid.conf "content /mnt/dataN/.snapraid.content"
DEFAULT_PARITY_NAME = "snapraid.parity"  # snapraid.conf "parity /mnt/parity/snapraid.parity"
CHUNK = 1 << 20  # file bytes read per ranged read (a multiple of every granule used here)


class SurvivorMember(NamedTuple):
    """One input image: ``role`` ``"data"`` (its files are read), ``"parity"`` (its root holds the
    parity file; no files read) or ``"unreadable"`` (its file system did not open; ``detail`` says why).
    """

    key: str
    role: Literal["data", "parity", "unreadable"]
    fs_uuid: str | None
    detail: str


class SurvivorFile(NamedTuple):
    """One regular file of a surviving data disk, read directly off that disk's own file system.
    ``data`` is exactly ``size`` bytes; every range in ``failures`` (``(offset, length, reason)``, FILE
    offsets) is zero in ``data`` and was NOT read.
    """

    member: str
    path: str
    size: int
    data: bytes
    failures: list[tuple[int, int, str]]

    @property
    def failed_bytes(self) -> int:
        return sum(n for _o, n, _r in self.failures)

    @property
    def direct_bytes(self) -> int:
        return self.size - self.failed_bytes


class SurvivorRead(NamedTuple):
    """Result of :func:`read_survivor_files`. ``skipped``: ``(member, path, why)`` of entries that are
    not regular array files (SnapRAID's own files, symlinks, devices, ...). ``errors``: ``(member, path,
    why)`` of directories that did not list (their subtree is unknown).
    """

    members: list[SurvivorMember]
    files: list[SurvivorFile]
    skipped: list[tuple[str, str, str]]
    errors: list[tuple[str, str, str]]

    absent: str = ("the files of every data disk not among the survivors are unknown: without a content "
                   "file nothing names them, so they are a gap of unknown size, not an empty list")
    membership: str = ("not checked: the content file is what names each data disk's file-system UUID, and "
                       "none is available; every file is labelled with the member it was read from")
    verification: str = ("direct reads, unverified: without a content file there is no SnapRAID block hash "
                         "to check a file against (ext4 keeps no data checksums)")


def _name_key(name: str) -> bytes:
    return name.encode("utf-8", "surrogateescape")


def _walk(src: DiskSource, key: str, inode, prefix: str, skip_root: set[str], granule: int, out: SurvivorRead,
          seen: set[int]) -> None:
    try:
        entries = [n for n in inode.iterdir() if n.filename not in (".", "..")]
    except Exception as e:  # noqa: BLE001 -- a directory that does not list: its subtree is unknown
        out.errors.append((key, prefix or "/", f"directory did not list: {type(e).__name__}: {e}"))
        return
    for node in sorted(entries, key=lambda n: _name_key(n.filename)):
        name = node.filename
        path = f"{prefix}/{name}" if prefix else name
        if not prefix and name in skip_root:
            out.skipped.append((key, path, "SnapRAID's own file (content file / its lock or tmp), not array data"))
            continue
        try:
            ftype = node.filetype
        except Exception as e:  # noqa: BLE001
            out.errors.append((key, path, f"inode did not read: {type(e).__name__}: {e}"))
            continue
        if ftype == stat.S_IFDIR:
            if node.inum in seen:
                out.skipped.append((key, path, "directory already walked (a loop in a damaged tree)"))
                continue
            seen.add(node.inum)
            _walk(src, key, node, path, skip_root, granule, out, seen)
        elif ftype == stat.S_IFREG:
            try:
                size = node.size
            except Exception as e:  # noqa: BLE001
                out.errors.append((key, path, f"inode did not read: {type(e).__name__}: {e}"))
                continue
            out.files.append(_read_file(src, key, path, size, granule))
        else:
            out.skipped.append((key, path, f"not a regular file (mode {stat.filemode(ftype)[0]!r})"))


def _read_file(src: DiskSource, key: str, path: str, size: int, granule: int) -> SurvivorFile:
    data = bytearray(size)
    failures: list[tuple[int, int, str]] = []
    for off in range(0, size, CHUNK):
        n = min(CHUNK, size - off)
        try:
            chunk, bad = src.read_block_ranges(path, off // CHUNK, CHUNK, size, granule)
        except Exception as e:  # noqa: BLE001 -- inode / extent map unreadable: the rest of the file fails
            failures.append((off, size - off, f"file metadata (inode / extent map) did not read: "
                                              f"{type(e).__name__}: {e}"))
            break
        data[off : off + n] = chunk[:n]
        for s, e in bad:
            failures.append((off + s, min(e, n) - s, "unreadable sector(s) on this member"))
    merged: list[tuple[int, int, str]] = []
    for o, n, r in failures:
        if merged and merged[-1][2] == r and merged[-1][0] + merged[-1][1] >= o:
            mo, mn, _ = merged[-1]
            merged[-1] = (mo, max(mo + mn, o + n) - mo, r)
        else:
            merged.append((o, n, r))
    return SurvivorFile(key, path, size, bytes(data), merged)


def read_survivor_files(images: dict[str, Path], parity_name: str = DEFAULT_PARITY_NAME,
                        content_name: str = DEFAULT_CONTENT_NAME, granule: int = 512) -> SurvivorRead:
    """Read every regular file of every surviving DATA disk among ``images`` (key -> member image),
    for the case where no content file is available (see the module docstring for what this does and
    does not claim). Members are taken in the order of ``images`` (the caller's order, e.g. by corpus
    index), and so are their files in the result.
    """
    out = SurvivorRead([], [], [], [])
    skip_root = {content_name, content_name + ".lock", content_name + ".tmp"}
    for key in images:
        src = DiskSource(Path(images[key]))
        try:
            try:
                fs = src._open()
                uuid = str(fs.uuid)
                root = fs.get("/")
                names = {n.filename for n in root.iterdir()}
            except Exception as e:  # noqa: BLE001 -- a member whose file system does not open
                out.members.append(SurvivorMember(key, "unreadable", None,
                                                  f"file system did not open: {type(e).__name__}: {e}"))
                continue
            if parity_name in names:
                out.members.append(SurvivorMember(
                    key, "parity", uuid,
                    f"its root holds {parity_name!r} (the parity file name from snapraid.conf); without a content "
                    "file the ParitySplit UUID cannot confirm it; no files read"))
                continue
            out.members.append(SurvivorMember(key, "data", uuid, "files read directly off its own file system"))
            _walk(src, key, root, "", skip_root, granule, out, {root.inum})
        finally:
            src.close()
    return out
