from __future__ import annotations


class Error(Exception):
    pass


class InvalidContentFileError(Error):
    """Raised when a content file cannot be parsed (bad header/magic, truncated stream, unknown tag)."""


class ContentFileCrcMismatchError(Error):
    """Raised when a content file's trailing CRC32C does not match the bytes actually decoded --
    i.e. the same integrity check upstream SnapRAID itself performs on every read.
    """


class ParityError(Error):
    """Raised for parity file access errors (short read, position out of range)."""


class RecoveryError(Error):
    """Raised when a file recorded in a content file cannot be recovered from parity (e.g. it
    is protected by a parity level this package does not implement, or a required block's
    position is not covered by any other disk or the parity file).
    """
