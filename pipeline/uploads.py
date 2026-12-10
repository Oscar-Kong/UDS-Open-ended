"""Uploaded survey files (CSV or XLSX): read, check, and store under data/uploads/<id>/.

Errors are plain English for the person uploading. Standard library only.
"""
from __future__ import annotations

import csv
import hashlib
import io
import json
import re
from datetime import datetime, timezone
from pathlib import Path

from pipeline import xlsx

ROOT = Path(__file__).resolve().parents[1]
UPLOADS_DIR = ROOT / "data" / "uploads"
MAX_BYTES = 50 * 1024 * 1024  # 50 MB; tests lower this
EXTENSIONS = (".csv", ".xlsx")


class UploadError(ValueError):
    """An upload that cannot be used, with a plain reason."""


def _limit_text() -> str:
    size = MAX_BYTES / (1024 * 1024)
    return f"{size:g} MB" if size >= 1 else f"{MAX_BYTES:,} bytes"


def check_size(size: int) -> None:
    if size > MAX_BYTES:
        raise UploadError(f"This file is larger than the {_limit_text()} limit. Split it or remove columns you do not need.")


def _decode(data: bytes) -> str:
    """UTF-8 (with or without a byte-order mark), else Windows-1252, else Latin-1."""
    for encoding in ("utf-8-sig", "cp1252", "latin-1"):
        try:
            return data.decode(encoding)
        except UnicodeDecodeError:
            continue
    raise UploadError("This file's text encoding could not be read. Save it as UTF-8 CSV and try again.")


def read_table(filename: str, data: bytes) -> tuple[list[str], list[dict[str, str]]]:
    """(columns, rows) from a CSV or XLSX, all values as trimmed strings."""
    name = Path(filename or "").name
    extension = Path(name).suffix.lower()
    if extension not in EXTENSIONS:
        shown = extension or "no extension"
        raise UploadError(f"“{name or 'This file'}” is a {shown} file. Upload a CSV (.csv) or Excel (.xlsx) file.")
    check_size(len(data))
    if not data or not data.strip():
        raise UploadError(f"“{name}” is empty. Choose a file that has a header row and comments.")
    if extension == ".xlsx":
        try:
            columns, rows = xlsx.read(data)
        except xlsx.XlsxError as exc:
            raise UploadError(str(exc)) from None
    else:
        text = _decode(data)
        header = text.split("\n", 1)[0]
        delimiter = ","
        for other in ("\t", ";"):
            if other in header and "," not in header:
                delimiter = other
        reader = csv.DictReader(io.StringIO(text), delimiter=delimiter)
        columns = [str(name or "").strip() for name in (reader.fieldnames or [])]
        if not columns:
            raise UploadError(f"“{name}” has no header row.")
        rows = []
        for raw in reader:
            row = {column: str(raw.get(original) or "").strip() for column, original in zip(columns, reader.fieldnames or [])}
            if any(row.values()):
                rows.append(row)
    columns = [column for column in columns if column]
    if not rows:
        raise UploadError(f"“{name}” has a header row but no rows of answers.")
    if not text_columns(columns, rows):
        raise UploadError(
            f"“{name}” has no column of written comments. The app needs one column where people wrote "
            "sentences, such as “Comment” or “Please explain”."
        )
    return columns, rows


_WORDS = re.compile(r"[A-Za-zÀ-ÿ]{2,}")


def text_columns(columns: list[str], rows: list[dict[str, str]]) -> list[str]:
    """Columns that hold written comments (most filled cells have three or more words),
    longest answers first, so the comment column leads a short label like "College of Arts"."""
    found = []
    for column in columns:
        values = [row.get(column, "") for row in rows if row.get(column, "").strip()]
        if not values:
            continue
        wordy = sum(1 for value in values if len(_WORDS.findall(value)) >= 3)
        if wordy / len(values) >= 0.5 and wordy >= min(3, len(values)):
            average = sum(len(_WORDS.findall(value)) for value in values) / len(values)
            distinct = len(set(values)) / len(values)
            found.append((average * distinct, column))
    return [column for _, column in sorted(found, key=lambda pair: -pair[0])]


def _safe_id(upload_id: str) -> str:
    if not re.fullmatch(r"[a-f0-9]{12}", upload_id or ""):
        raise UploadError("That upload is not on this machine.")
    return upload_id


def save(filename: str, data: bytes, folder: Path | None = None) -> dict:
    """Check the file, store it under data/uploads/<id>/, and return its summary."""
    columns, rows = read_table(filename, data)
    folder = folder or UPLOADS_DIR
    upload_id = hashlib.sha1(data).hexdigest()[:12]
    target = folder / upload_id
    target.mkdir(parents=True, exist_ok=True)
    extension = Path(filename).suffix.lower()
    (target / f"original{extension}").write_bytes(data)
    meta = {
        "id": upload_id,
        "name": Path(filename).name,
        "extension": extension,
        "rows": len(rows),
        "columns": columns,
        "uploaded": datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
    }
    (target / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return {**meta, "table": (columns, rows)}


def delete(upload_id: str, folder: Path | None = None) -> bool:
    """Remove one upload's folder (its file and meta.json). True if it was there."""
    target = (folder or UPLOADS_DIR) / _safe_id(upload_id)
    if not target.is_dir():
        return False
    for child in target.iterdir():
        if child.is_file():
            child.unlink()
    target.rmdir()
    return True


def prune(keep: set[str], max_age_hours: float = 24, folder: Path | None = None, now: float | None = None) -> list[str]:
    """Delete upload folders older than max_age_hours that no saved survey uses. Returns the ids removed."""
    import time

    root = folder or UPLOADS_DIR
    if not root.is_dir():
        return []
    now = time.time() if now is None else now
    removed = []
    for target in root.iterdir():
        if not target.is_dir() or not re.fullmatch(r"[a-f0-9]{12}", target.name) or target.name in keep:
            continue
        stamp = max((child.stat().st_mtime for child in target.iterdir()), default=target.stat().st_mtime)
        if now - stamp > max_age_hours * 3600:
            delete(target.name, root)
            removed.append(target.name)
    return removed


def open_upload(upload_id: str, folder: Path | None = None) -> tuple[dict, list[str], list[dict[str, str]]]:
    """(meta, columns, rows) for a stored upload."""
    target = (folder or UPLOADS_DIR) / _safe_id(upload_id)
    try:
        meta = json.loads((target / "meta.json").read_text(encoding="utf-8"))
        data = (target / f"original{meta['extension']}").read_bytes()
    except (OSError, ValueError, KeyError):
        raise UploadError("That upload is not on this machine any more. Upload the file again.") from None
    columns, rows = read_table(meta["name"], data)
    return meta, columns, rows
