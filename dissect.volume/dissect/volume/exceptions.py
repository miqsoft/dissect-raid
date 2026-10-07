from __future__ import annotations


class Error(Exception):
    pass


class LVM2Error(Error):
    pass


class DiskError(Error):
    pass


class RAIDError(Error):
    pass


class DMError(Error):
    pass


class MDError(Error):
    pass


class DDFError(Error):
    pass


class IMSMError(Error):
    pass


class MemberSetError(Error):
    """The reader refuses a member set: fail closed, and disclose what it saw.

    ``reason`` is the machine-readable refusal reason, for example
    ``"multiple_configurations(n=2: md:..., md:...)"`` or ``"slot_claimed_twice(...)"``. The
    exception text may add an explanation after it. What the reader knew about the inputs when it
    refused is attached so that a caller can disclose it: ``configuration_ids``,
    ``member_identity``, ``excluded_inputs``, ``selected_configuration_id``,
    ``configuration_selected_by`` and ``parity_sample`` (``None`` where not known).
    """

    def __init__(self, reason: str, message: str | None = None, **disclosure):
        super().__init__(message if message is not None else reason)
        self.reason = reason
        self.configuration_ids = disclosure.get("configuration_ids")
        self.member_identity = disclosure.get("member_identity")
        self.excluded_inputs = disclosure.get("excluded_inputs")
        self.selected_configuration_id = disclosure.get("selected_configuration_id")
        self.configuration_selected_by = disclosure.get("configuration_selected_by")
        self.parity_sample = disclosure.get("parity_sample")


class IMSMMemberSetError(MemberSetError, IMSMError):
    """A :class:`MemberSetError` from the IMSM reader. It is also an :class:`IMSMError`, as that reader raised before."""
