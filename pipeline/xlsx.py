"""Read the first worksheet of an .xlsx file with the standard library only.

Handles shared strings, inline strings, formula string results, booleans,
numbers (whole numbers lose the trailing .0), dates stored as serial numbers
with a date style, and empty columns. Returns the header and rows as strings.
"""
from __future__ import annotations

import io
import re
import zipfile
import xml.etree.ElementTree as ET
from datetime import date, datetime, timedelta

_NS = {"m": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
_REL = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id"
# Built-in number formats that are dates or times.
_DATE_FORMATS = set(range(14, 23)) | {45, 46, 47}
_EPOCH = datetime(1899, 12, 30)


class XlsxError(ValueError):
    """An .xlsx that cannot be read, with a plain reason."""


def _text(node) -> str:
    """All text inside a string item, joining rich-text runs."""
    return "".join(part.text or "" for part in node.iter(f"{{{_NS['m']}}}t"))


def _column(ref: str) -> int:
    letters = re.match(r"[A-Z]+", ref or "")
    if not letters:
        return -1
    index = 0
    for letter in letters.group():
        index = index * 26 + (ord(letter) - 64)
    return index - 1


def _date_styles(archive: zipfile.ZipFile) -> set[int]:
    """Indexes of cell styles that show a date."""
    try:
        root = ET.fromstring(archive.read("xl/styles.xml"))
    except KeyError:
        return set()
    custom = {}
    for fmt in root.iterfind("m:numFmts/m:numFmt", _NS):
        code = (fmt.get("formatCode") or "").lower()
        code = re.sub(r'"[^"]*"|\[[^\]]*\]', "", code)
        custom[int(fmt.get("numFmtId", "0"))] = bool(re.search(r"[dmy]", code)) and "h" not in code.replace("mm", "")
    styles = set()
    for index, xf in enumerate(root.iterfind("m:cellXfs/m:xf", _NS)):
        fmt_id = int(xf.get("numFmtId", "0"))
        if fmt_id in _DATE_FORMATS or custom.get(fmt_id):
            styles.add(index)
    return styles


def _first_sheet(archive: zipfile.ZipFile) -> str:
    workbook = ET.fromstring(archive.read("xl/workbook.xml"))
    sheet = workbook.find("m:sheets/m:sheet", _NS)
    if sheet is None:
        raise XlsxError("This Excel file has no worksheet.")
    target = "worksheets/sheet1.xml"
    try:
        rels = ET.fromstring(archive.read("xl/_rels/workbook.xml.rels"))
        for rel in rels:
            if rel.get("Id") == sheet.get(_REL):
                target = rel.get("Target") or target
    except KeyError:
        pass
    target = target.lstrip("/")
    return target if target.startswith("xl/") else f"xl/{target}"


def _number(raw: str, is_date: bool) -> str:
    try:
        value = float(raw)
    except ValueError:
        return raw
    if is_date:
        moment = _EPOCH + timedelta(days=value)
        if moment.hour == moment.minute == moment.second == 0:
            return moment.date().isoformat()
        return moment.isoformat(sep=" ", timespec="minutes")
    if value.is_integer():
        return str(int(value))
    return repr(value)


def read(data: bytes) -> tuple[list[str], list[dict[str, str]]]:
    """(header, rows) from the first worksheet; the first row is the header."""
    try:
        archive = zipfile.ZipFile(io.BytesIO(data))
    except zipfile.BadZipFile:
        raise XlsxError("This file is not a readable Excel (.xlsx) workbook.") from None
    with archive:
        try:
            shared_root = ET.fromstring(archive.read("xl/sharedStrings.xml"))
            shared = [_text(item) for item in shared_root.iterfind("m:si", _NS)]
        except KeyError:
            shared = []
        dates = _date_styles(archive)
        try:
            sheet = ET.fromstring(archive.read(_first_sheet(archive)))
        except KeyError:
            raise XlsxError("This Excel file's first worksheet is missing.") from None
        except ET.ParseError:
            raise XlsxError("This Excel file's worksheet could not be read.") from None
    grid: list[dict[int, str]] = []
    for row in sheet.iterfind("m:sheetData/m:row", _NS):
        cells: dict[int, str] = {}
        position = 0
        for cell in row.iterfind("m:c", _NS):
            index = _column(cell.get("r") or "")
            if index < 0:
                index = position
            position = index + 1
            kind = cell.get("t") or "n"
            value_node = cell.find("m:v", _NS)
            raw = value_node.text if value_node is not None and value_node.text is not None else ""
            if kind == "s":
                try:
                    value = shared[int(raw)]
                except (ValueError, IndexError):
                    value = ""
            elif kind == "inlineStr":
                inline = cell.find("m:is", _NS)
                value = _text(inline) if inline is not None else ""
            elif kind == "b":
                value = "TRUE" if raw == "1" else "FALSE"
            elif kind in ("str", "e"):
                value = raw
            else:
                value = _number(raw, int(cell.get("s", "0") or 0) in dates) if raw else ""
            cells[index] = value
        grid.append(cells)
    if not grid:
        raise XlsxError("This Excel file has no rows.")
    header_cells = grid[0]
    width = max((max(cells) + 1 for cells in grid if cells), default=0)
    header = []
    for index in range(width):
        name = (header_cells.get(index) or "").strip() or f"Column {index + 1}"
        while name in header:
            name += " (2)"
        header.append(name)
    rows = []
    for cells in grid[1:]:
        if not any(str(value).strip() for value in cells.values()):
            continue
        rows.append({header[index]: cells.get(index, "") for index in range(width)})
    return header, rows


def serial_to_date(serial: float) -> date:
    return (_EPOCH + timedelta(days=serial)).date()
