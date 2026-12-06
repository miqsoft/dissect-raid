"""FD2-FIXARM (post-freeze arm fd2d): is THIS reader process an fd2d read?

Most of the fd2d fixes live in the Dissect forks (int/fd2d), so a process gets them by importing the fd2d
trees. Two live in this repository's shims instead, and must not change what any other head set reads
(the release int/fd2, fd2b and fd2c rows have to stay reproducible with this harness):

  * ELIMCHK: a member placed by elimination is checked against the block checksums before it is used
    (_shim_e3b_zfs_survivor_read.py, _shim_e1b_draid_read_partial.py) and a SnapRAID image with no ext4
    superblock is read as an unlabeled member instead of crashing the probe (_shim_e1b_snapraid_partial.py);
  * ZFSFALL: the backup GPT / checksum-verified vdev-label probe when no member's primary GPT reads
    (_shim_zfs_survivor_walk._tolerant_partition_ex) and the dRAID geometry from the labelled members
    (_shim_e4_zfs_parse.build_reader).

They apply exactly when the process's PYTHONPATH names a tree that carries the marker file MARKER (the
package trees of a FIXARM head set; _reader_heads.prepare_fixarm_trees writes it, check_fixarm_trees
refuses a run without it). The decision is tied to the tree a driver starts the shim on, not to a
driver option or an inherited variable, so it holds in every driver (some pass a minimal environment)
and in a run that reads fd2c and fd2d side by side. Without a marked tree on PYTHONPATH every shim runs
the pre-FIXARM code, byte for byte.

Stdlib only (the shims run in the forks' venvs).
"""
from __future__ import annotations

import os
from pathlib import Path

#: the marker file in the root of each package tree of a FIXARM head set; its first word is the head set name
MARKER = ".raidcorpus_fixarm"


def fixarm_head() -> str:
    """The head-set name of the first marked tree on PYTHONPATH, or '' (no marked tree: the pre-FIXARM shims)."""
    for entry in os.environ.get("PYTHONPATH", "").split(os.pathsep):
        if not entry:
            continue
        try:
            words = (Path(entry) / MARKER).read_text().split()
        except OSError:
            continue
        if words:
            return words[0]
    return ""


def fixarm_on() -> bool:
    """True iff this process runs on the trees of a FIXARM head set (fd2d)."""
    return fixarm_head() != ""


#: FD2E-SURVPAD: the head sets whose survivor walk (_shim_e3b_zfs_survivor_read.py) takes the EOF known-zero padding
#: of an uncompressed tail block (fd2e = fd2d + SURVPAD). Every older head set reads byte for byte as before.
SURVPAD_HEADS = ("fd2e", "fd2f")


def survpad_on() -> bool:
    """True iff this process runs on the trees of a head set with FD2E-SURVPAD."""
    return fixarm_head() in SURVPAD_HEADS


#: FD2F-PERPOS: the head sets whose survivor walk returns an uncompressed L0 file-data block that cannot be rebuilt
#: whole per position (held data columns as read, positions with at most nparity unknown columns rebuilt, the rest
#: gaps with a reason) in the primary output instead of one whole-block gap (fd2f = fd2e + PERPOS). Every older head
#: set reads byte for byte as before.
PERPOS_HEADS = ("fd2f",)


def perpos_on() -> bool:
    """True iff this process runs on the trees of a head set with FD2F-PERPOS."""
    return fixarm_head() in PERPOS_HEADS
