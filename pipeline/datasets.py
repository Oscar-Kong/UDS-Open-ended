"""Find the comment CSVs the chat can switch between.

A dataset is any CSV in the project folder or in datasets/ whose header has a
comment column (see corpus.text_column). Ids are bare file names from the scan,
so a request can only pick a file that was listed.
"""

from __future__ import annotations

import csv
import threading
from pathlib import Path

from pipeline import profiles
from pipeline.corpus import _blank, text_column

UPLOAD_ID = "upload"


class Datasets:
    def __init__(self, folders: list[Path], upload: Path, upload_name) -> None:
        self.folders = folders
        self.upload = upload
        self.upload_name = upload_name
        self._lock = threading.Lock()
        self._counts: dict[str, tuple[tuple[int, int], int | None]] = {}

    def scan(self) -> list[dict]:
        """List valid CSVs as {id, name, comments, path}. Root files win on a name clash."""
        found: list[dict] = []
        seen: set[str] = set()
        for folder in self.folders:
            if not folder.is_dir():
                continue
            for path in sorted(folder.glob("*.csv"), key=lambda item: item.name.lower()):
                if path.name in seen or not path.is_file():
                    continue
                comments = self._comments(path)
                if comments is None:
                    continue
                seen.add(path.name)
                found.append({"id": path.name, "name": path.name, "comments": comments, "path": path})
        if self.upload.is_file():
            comments = self._comments(self.upload)
            if comments is not None:
                found.append({"id": UPLOAD_ID, "name": self.upload_name(), "comments": comments, "path": self.upload})
        return found

    def find(self, dataset_id: str) -> dict | None:
        for item in self.scan():
            if item["id"] == dataset_id:
                return item
        return None

    def _comments(self, path: Path) -> int | None:
        try:
            stat = path.stat()
        except OSError:
            return None
        stamp = (stat.st_size, stat.st_mtime_ns)
        key = str(path)
        with self._lock:
            cached = self._counts.get(key)
        if cached and cached[0] == stamp:
            return cached[1]
        comments = _count(path)
        with self._lock:
            self._counts[key] = (stamp, comments)
        return comments


def _count(path: Path) -> int | None:
    """Rows with comment text, matching what corpus.load keeps. None if the CSV is not usable."""
    try:
        with path.open(newline="", encoding="utf-8-sig") as handle:
            reader = csv.DictReader(handle)
            # Project CSVs are in the advantage survey's layout, whichever survey is active.
            field = text_column(list(reader.fieldnames or []), profiles.load(profiles.DEFAULT_ID))
            if not field:
                return None
            total = sum(1 for row in reader if _blank(row.get(field)))
    except (OSError, UnicodeDecodeError, csv.Error):
        return None
    return total or None


def public(item: dict) -> dict:
    return {"id": item["id"], "name": item["name"], "comments": item["comments"]}
