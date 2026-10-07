from __future__ import annotations


class Error(Exception):
    pass


class InvalidNVListError(Error):
    """Raised when an nvlist buffer cannot be parsed (bad header, truncated data, unknown type)."""


class InvalidLabelError(Error):
    """Raised when a vdev label cannot be located or parsed (bad checksum, no valid nvlist config)."""


class InvalidUberblockError(Error):
    """Raised when no valid uberblock can be found in a label's uberblock ring."""


class VdevError(Error):
    """Raised for vdev topology errors (unsupported/unknown vdev type, malformed config)."""


class RAIDZError(Error):
    """Raised for RAIDZ geometry or reconstruction errors (missing too many columns, bad ashift, ...)."""
