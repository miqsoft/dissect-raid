from __future__ import annotations


class Error(Exception):
    pass


class FileNotFoundError(Error, FileNotFoundError):
    pass


class IsADirectoryError(Error, IsADirectoryError):
    pass


class NotADirectoryError(Error, NotADirectoryError):
    pass


class NotASymlinkError(Error):
    pass


class MetadataError(Error, OSError):
    """A tree node could not be read exactly: some of its bytes are on no readable copy and cannot be rebuilt.

    Raised by ``Btrfs._read_node`` (a port of the TSK reader's ``ChunkStream::read_strict``). Also an
    ``OSError``, as the bad-sector read error that escaped the old all-or-nothing node read was.
    ``offset``/``length`` are the node's logical range, ``reason`` the first unrecoverable sub-range's reason.
    """

    def __init__(self, offset: int, length: int, reason: str):
        super().__init__(f"tree node {offset:#x}+{length:#x} unreadable: {reason}")
        self.offset = offset
        self.length = length
        self.reason = reason


class SuperblockUnreadableError(MetadataError):
    """No copy of a device's superblock could be read: the primary at 64 KiB raised a read error and
    no mirror copy (64 MiB, 256 GiB, where inside the device) is readable and valid. A :class:`MetadataError`
    (a refusal of the reader: metadata that cannot be read exactly), ``offset``/``length`` the primary's range."""

    def __init__(self, offset: int, length: int, reason: str):
        Error.__init__(self, f"superblock unreadable on every copy: {reason}")
        self.offset = offset
        self.length = length
        self.reason = reason


class MemberSetError(Error, ValueError):
    """The given images do not form one unambiguous member set. ``reason`` is the refusal reason.

    Also a ``ValueError``, as the legacy mixed-fsid refusal was. The selection state reached before the
    refusal is attached (``configuration_ids``, ``selected_configuration_id``, ``configuration_selected_by``,
    ``member_identity``, ``excluded_inputs``) so that a caller can disclose it.
    """

    def __init__(
        self,
        reason: str,
        configuration_ids: list | None = None,
        selected_configuration_id: str | None = None,
        configuration_selected_by: str | None = None,
        member_identity: list | None = None,
        excluded_inputs: list | None = None,
    ):
        super().__init__(reason)
        self.reason = reason
        self.configuration_ids = configuration_ids or []
        self.selected_configuration_id = selected_configuration_id
        self.configuration_selected_by = configuration_selected_by
        self.member_identity = member_identity or []
        self.excluded_inputs = excluded_inputs or []
