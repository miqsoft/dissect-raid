from __future__ import annotations

import ast
import re
from bisect import bisect_right
from functools import cached_property
from typing import TYPE_CHECKING, Any, BinaryIO

from dissect.util.stream import RunlistStream

from dissect.volume.exceptions import LVM2Error
from dissect.volume.lvm.c_lvm2 import LABEL_SCAN_SECTORS, SECTOR_SIZE, c_lvm

if TYPE_CHECKING:
    from collections.abc import Iterator


class LVM2Device:
    def __init__(self, fh: BinaryIO):
        self.fh = fh

        for i in range(LABEL_SCAN_SECTORS):
            fh.seek(i * SECTOR_SIZE)
            lbl = c_lvm.label_header(fh)
            if lbl.id == b"LABELONE":
                self.label = lbl
                self.label_offset = i * SECTOR_SIZE
                break
        else:
            raise LVM2Error("Can't find physical volume label header")

        fh.seek(self.label_offset + self.label.offset)

        self.header = c_lvm.pv_header(fh)
        self.id = self.header.pv_uuid.decode()
        self.size = self.header.device_size

        self._data_area_descriptors = _read_descriptors(fh, c_lvm.disk_locn)

        if len(self._data_area_descriptors) != 1:
            # According to the LVM2 code, there should only be 1 data area descriptor for each Physical Volume
            raise RuntimeError(f"There should be 1 data area descriptor, found {len(self._data_area_descriptors)}")

        self._metadata_area_descriptors = _read_descriptors(fh, c_lvm.disk_locn)

        self._metadata_areas = []
        #: when an mda header cannot be READ, the verified VG text found by scanning that metadata
        #: area (scan_metadata_area: the newest seqno, as pvck finds it); None when every header read
        self.mda_scan: dict | None = None
        self.mda_scan_reason: str | None = None
        self.mda_scan_error: OSError | None = None
        for desc in self._metadata_area_descriptors:
            try:
                self.fh.seek(desc.offset)
                header = c_lvm.mda_header(self.fh)
                raw_location_descriptors = _read_descriptors(self.fh, c_lvm.raw_locn)
            except OSError as e:
                if not _is_read_error(e):
                    raise
                scan = scan_metadata_area(self.fh, desc.offset, desc.size, self.id)
                if scan is None:
                    raise
                if self.mda_scan is None:
                    self.mda_scan = scan
                    self.mda_scan_reason = f"{type(e).__name__}: {e}"
                    self.mda_scan_error = e
                self._metadata_areas.append((None, scan))
                continue
            self._metadata_areas.append((header, raw_location_descriptors))

        self._data_area_offsets = []

        offset = 0
        for area in self._data_area_descriptors:
            if offset != 0:
                self._data_area_offsets.append(offset)
            offset += area.size

    def __repr__(self) -> str:
        return f"<LVMDevice id={self.id}, size={self.size:#x}>"

    @cached_property
    def metadata(self) -> dict | None:
        if not self._metadata_areas:
            return None

        # Only support the first metadata area for now
        # Unsure when a second area is used
        mda_header, raw_locn = self._metadata_areas[0]
        if mda_header is None:
            # the header did not read; the scan's verified text (already parsed once to verify it)
            return parse_metadata(raw_locn["text"].decode())

        self.fh.seek(mda_header.start + raw_locn[0].offset)
        return parse_metadata(self.fh.read(raw_locn[0].size - 1).decode())

    def read_sectors(self, sector: int, count: int) -> bytes:
        r = []
        area_idx = bisect_right(self._data_area_offsets, sector * SECTOR_SIZE)

        while count > 0:
            area = self._data_area_descriptors[area_idx]

            area_size = area.size or self.size
            area_remaining_sectors = (area_size // SECTOR_SIZE) - (sector - area.offset // SECTOR_SIZE)
            read_sectors = min(area_remaining_sectors, count)

            self.fh.seek(area.offset + sector * SECTOR_SIZE)
            r.append(self.fh.read(read_sectors * SECTOR_SIZE))
            sector += read_sectors
            count -= read_sectors

            area_idx += 1

        return b"".join(r)

    def open(self) -> BinaryIO:
        # Only accounts for one data area descriptor
        # When multiple descriptors get allowed in the future, this code should be adjusted to reflect that
        area = self._data_area_descriptors[0]
        runlist = [(area.offset // SECTOR_SIZE, self.size // SECTOR_SIZE)]
        return RunlistStream(self.fh, runlist, self.size, SECTOR_SIZE)


MDA_HEADER_SIZE = 512
_SCAN_CHUNK = 64 * 1024
#: the first line of an LVM2 VG metadata text: "<vg name> {" (LVM2 name characters)
_VG_TEXT_START = re.compile(rb"[A-Za-z0-9+_.-]+ \{\n")
_SEQNO = re.compile(rb"\nseqno = (\d+)\n")


def scan_metadata_area(fh: BinaryIO, mda_offset: int, mda_size: int, pv_id: str) -> dict | None:
    """The newest VG metadata text of one metadata area whose header cannot be read.

    LVM2 writes each new VG text into the area's ring at the next 512-byte boundary after the previous text
    (wrapping to MDA_HEADER_SIZE at the end), and only then points the mda header at it; ``pvck`` finds the
    texts again by scanning. The area is read sector by sector where a sector cannot be read. A text is a
    candidate where a readable sector starts with "<name> {"; it runs to its NUL (wrapping at the area end).
    It is accepted only when it reads in full, parses, holds exactly one VG whose ``seqno`` is the one its own
    text names, and lists this PV's uuid. The text with the highest seqno is taken, and only when

    - every accepted copy of that seqno in the area is byte-identical,
    - no candidate with a higher seqno exists (one that is cut by an unreadable sector refuses the scan),
    - the sector where the NEXT text would start (the 512-byte boundary after it) can be read: a newer text
      cannot hide there.

    Otherwise None (the caller keeps the header's own read error). Returns {"text", "seqno", "offset" (from the
    area start), "size" (with the NUL), "copies", "candidates", "unreadable_sectors"}.
    """
    end = mda_size - mda_size % SECTOR_SIZE
    data = bytearray(end)
    bad = [False] * (end // SECTOR_SIZE)
    pos = 0
    while pos < end:
        n = min(_SCAN_CHUNK, end - pos)
        try:
            fh.seek(mda_offset + pos)
            chunk = fh.read(n)
            if len(chunk) != n:
                raise EOFError
            data[pos : pos + n] = chunk
        except (OSError, EOFError) as e:
            if isinstance(e, OSError) and not _is_read_error(e):
                raise
            for off in range(pos, pos + n, SECTOR_SIZE):
                try:
                    fh.seek(mda_offset + off)
                    raw = fh.read(SECTOR_SIZE)
                except OSError as e2:
                    if not _is_read_error(e2):
                        raise
                    raw = b""
                if len(raw) == SECTOR_SIZE:
                    data[off : off + SECTOR_SIZE] = raw
                else:
                    bad[off // SECTOR_SIZE] = True
        pos += n
    ring = end - MDA_HEADER_SIZE  # the text ring: [MDA_HEADER_SIZE, end)

    def text_at(start: int) -> tuple[bytes | None, int]:
        """(the text without its NUL, or None when an unreadable sector cuts it; its size with the NUL)"""
        out = bytearray()
        off = start
        for _ in range(ring // SECTOR_SIZE + 1):
            if bad[off // SECTOR_SIZE]:
                return None, 0
            sector_end = off - off % SECTOR_SIZE + SECTOR_SIZE
            piece = data[off:sector_end]
            nul = piece.find(b"\0")
            if nul >= 0:
                out += piece[:nul]
                return bytes(out), len(out) + 1
            out += piece
            off = sector_end if sector_end < end else MDA_HEADER_SIZE
        return None, 0  # no NUL in the whole ring

    accepted: list[tuple[int, int, int, bytes]] = []  # (seqno, offset, size, text)
    cut_seqnos: list[int] = []
    candidates = 0
    for off in range(MDA_HEADER_SIZE, end, SECTOR_SIZE):
        if bad[off // SECTOR_SIZE] or not _VG_TEXT_START.match(data, off):
            continue
        candidates += 1
        text, size = text_at(off)
        if text is None:
            m = _SEQNO.search(bytes(data[off : off - off % SECTOR_SIZE + SECTOR_SIZE]))
            # a cut text whose seqno cannot be read could be the newest: it refuses the scan
            cut_seqnos.append(int(m.group(1)) if m else float("inf"))
            continue
        m = _SEQNO.search(text)
        if not m:
            continue
        try:
            md = parse_metadata(text.decode())
        except Exception:  # noqa: BLE001 -- a text that does not parse is not a candidate
            continue
        vgs = [v for v in md.values() if isinstance(v, dict)]
        if len(vgs) != 1 or str(vgs[0].get("seqno")) != m.group(1).decode():
            continue
        pv_ids = {str(pv.get("id", "")).replace("-", "") for pv in (vgs[0].get("physical_volumes") or {}).values()
                  if isinstance(pv, dict)}
        if pv_id.replace("-", "") not in pv_ids:
            continue
        accepted.append((int(m.group(1)), off, size, text))
    if not accepted:
        return None
    seqno = max(a[0] for a in accepted)
    best = [a for a in accepted if a[0] == seqno]
    if any(a[3] != best[0][3] for a in best) or any(c > seqno for c in cut_seqnos):
        return None
    _, off, size, text = best[0]
    # where the next text would start: the 512-byte boundary after this one, in the ring
    nxt = off + size
    while nxt >= end:
        nxt = nxt - end + MDA_HEADER_SIZE
    nxt += -nxt % SECTOR_SIZE
    if nxt >= end:
        nxt = MDA_HEADER_SIZE
    if bad[nxt // SECTOR_SIZE]:
        return None
    return {"text": text, "seqno": seqno, "offset": off, "size": size, "copies": len(best),
            "candidates": candidates, "unreadable_sectors": sum(bad)}


def _is_read_error(e: BaseException) -> bool:
    from dissect.volume.raid.raid import is_member_metadata_read_error

    return is_member_metadata_read_error(e)


def _read_descriptors(
    fh: BinaryIO, ctype: type[c_lvm.disk_locn | c_lvm.raw_locn]
) -> list[c_lvm.disk_locn | c_lvm.raw_locn]:
    # Read an unspecified number of descriptors from the file handle, stopping on all zeros
    return ctype[None](fh)


def parse_metadata(string: str) -> dict:
    root = {}
    current = root
    parents = {}

    s = re.sub(r"(#[^\"]+?)$", "", string, flags=re.MULTILINE)

    it = iter(s.split("\n"))
    for line in it:
        line = line.strip()
        if not line or line[0] == "#":
            continue

        if line[-1] == "{":
            name = line[:-1].strip()

            child = {}
            parent = current
            parents[id(child)] = parent
            parent[name] = child
            current = child
            continue

        if line[-1] == "}":
            current = parents[id(current)]
            continue

        k, v = _parse_key_value(line, it)
        current[k] = v

    root["_raw"] = string
    return root


def _parse_key_value(s: str, it: Iterator[str]) -> tuple[str, Any]:
    key, value = s.strip().split("=", 1)
    key = key.strip()
    value = value.strip()

    if value[0] == "[" and value[-1] != "]":
        lines = [value]
        for line in it:
            lines.append(line)
            if line[-1] == "]":
                break
        value = "".join(lines)

    value = ast.literal_eval(value)

    return key, value
