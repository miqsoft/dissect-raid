# dissect.btrfs

A Dissect module implementing a parser for the Btrfs file system, a commonly used Linux filesystem. For more
information, please see [the documentation](https://docs.dissect.tools/en/latest/projects/dissect.btrfs/index.html).

## Requirements

This project is part of the Dissect framework and requires Python.

Information on the supported Python versions can be found in the Getting Started section of [the documentation](https://docs.dissect.tools/en/latest/index.html#getting-started).

## Installation

`dissect.btrfs` is available on [PyPI](https://pypi.org/project/dissect.btrfs/).

```bash
pip install dissect.btrfs
```

This project decompresses LZO compressed file systems and can use a faster, native (Rust-based) LZO implementation,
instead of a slower pure Python implementation. Both implementations are provided by `dissect.util`.
Pre-build wheels are available for most common platforms and the native implementation will automatically be used if available.
In the rare case that a pre-build wheel is not available, please refer to `dissect.util` for build instructions.

## Build and test instructions

This project uses `tox` to build source and wheel distributions. Run the following command from the root folder to build
these:

```bash
tox -e build
```

The build artifacts can be found in the `dist/` directory.

`tox` is also used to run linting and unit tests in a self-contained environment. To run both linting and unit tests
using the default installed Python version, run:

```bash
tox
```

For a more elaborate explanation on how to build and test the project, please see [the
documentation](https://docs.dissect.tools/en/latest/contributing/tooling.html).

## Check verdict of recovered ranges

`ChunkStream.read_partial()` lists every parity-rebuilt range, and every range served from a mirror copy other than the first one (stripe 0 of a RAID1/RAID1C3/RAID1C4/DUP chunk, the first stripe of the mirror group on RAID10), as `RecoveredRange(offset, length, detail, verdict)`. `verdict` is never empty and is one of four fixed strings (`dissect.btrfs.stream.VERDICTS`): `"block checksum verified"` where the rebuilt sector matches the csum tree, `"unverifiable rebuild"` where nothing could check it (nodatasum, a csum type that is not implemented, `verify_csum=False`), `"unverified copy"` for bytes served from another mirror copy (the reader serves the first copy that reads and does not check it against the csum tree), and `"parity cross-check agrees"`, which the sibling packages use for cross-checked rebuilds. A rebuild whose checksum mismatches is a gap, not a range. Bytes read from the first copy get no range, and the tags change neither the bytes nor the gaps.

The whole `PartialRead` result has a different, read-level value, `outcome` (`"normal"`, `"recovered"` or `"partial"`). Its old name `PartialRead.verdict` still works as a deprecated alias that emits a `DeprecationWarning`; it is not the per-range `verdict`.

## Contributing

The Dissect project encourages any contribution to the codebase. To make your contribution fit into the project, please
refer to [the development guide](https://docs.dissect.tools/en/latest/contributing/developing.html).

## Copyright and license

Dissect is released as open source by Fox-IT (<https://www.fox-it.com>) part of NCC Group Plc
(<https://www.nccgroup.com>).

Developed by the Dissect Team (<dissect@fox-it.com>) and made available at <https://github.com/fox-it/dissect>.

License terms: AGPL3 (<https://www.gnu.org/licenses/agpl-3.0.html>). For more information, see the LICENSE file.
