"""Saved chat threads.

One JSON file on this machine. The chat view reads it back after a restart.
"""

from __future__ import annotations

import json
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path


class ChatLog:
    def __init__(self, path: Path) -> None:
        self.path = path
        self._lock = threading.Lock()

    def list_public(self) -> list[dict]:
        with self._lock:
            chats = self._read()
        chats.sort(key=lambda item: item.get("updated") or "", reverse=True)
        return [
            {
                "id": chat.get("id"),
                "title": chat.get("title") or "New chat",
                "model": chat.get("model") or "",
                # Who wrote the last answer: "model" for the LLM, else the counted summary.
                "source": next(
                    (m.get("source") or "" for m in reversed(chat.get("messages") or []) if m.get("role") == "assistant"),
                    "",
                ),
                "dataset": chat.get("dataset") or "",
                "updated": chat.get("updated") or "",
                "n": len(chat.get("messages") or []),
            }
            for chat in chats
        ]

    def get(self, chat_id: str) -> dict | None:
        with self._lock:
            for chat in self._read():
                if chat.get("id") == chat_id:
                    return chat
        return None

    def append_turn(self, chat_id: str | None, user_text: str, assistant: dict, model: str, dataset: str = "") -> dict:
        with self._lock:
            chats = self._read()
            chat = None
            if chat_id:
                for item in chats:
                    if item.get("id") == chat_id:
                        chat = item
                        break
            now = _now()
            if chat is None:
                chat = {
                    "id": uuid.uuid4().hex[:12],
                    "title": _title(user_text),
                    "model": model,
                    "created": now,
                    "updated": now,
                    "messages": [],
                }
                chats.append(chat)
            if not chat.get("title") or chat.get("title") == "New chat":
                chat["title"] = _title(user_text)
            chat["model"] = model or chat.get("model") or ""
            chat["dataset"] = dataset or chat.get("dataset") or ""
            chat["updated"] = now
            chat.setdefault("messages", []).extend(_pair(user_text, assistant, model, dataset, now))
            self._write(_trim(chats))
            return chat

    def recent_turns(self, chat_id: str, *, skip_last: bool = False) -> list[dict]:
        """Completed turns, oldest first: the question, quote ids, and dataset. No comment text."""
        chat = self.get(chat_id)
        if not chat:
            return []
        messages = list(chat.get("messages") or [])
        if skip_last and len(messages) >= 2:
            messages = messages[:-2]
        turns = []
        index = 0
        while index + 1 < len(messages):
            user, assistant = messages[index], messages[index + 1]
            if user.get("role") != "user" or assistant.get("role") != "assistant":
                index += 1
                continue
            ids = []
            for quote in assistant.get("quotes") or []:
                if isinstance(quote, dict) and quote.get("id") is not None:
                    ids.append(quote["id"])
            turns.append({
                "question": user.get("content") or "",
                "quote_ids": ids,
                "dataset": assistant.get("dataset") or chat.get("dataset") or "",
            })
            index += 2
        return turns

    def last_turn(self, chat_id: str) -> str | None:
        """Why the last turn of a chat cannot be replaced, or None when it can."""
        chat = self.get(chat_id)
        if chat is None:
            return "missing"
        return None if _ends_in_turn(chat) else "no turn"

    def replace_last(self, chat_id: str, user_text: str, assistant: dict, model: str, dataset: str = "") -> dict:
        """Swap the last question and its answer for a new pair, in one locked step.

        Raises LookupError for a chat that does not exist and ValueError when the chat
        does not end in a question and its answer. Only the last turn can be replaced.
        The title is kept unless it was just the old question's text."""
        with self._lock:
            chats = self._read()
            chat = next((item for item in chats if item.get("id") == chat_id), None)
            if chat is None:
                raise LookupError("That chat no longer exists.")
            if not _ends_in_turn(chat):
                raise ValueError("This chat has no question to edit.")
            messages = chat["messages"]
            old_question = messages[-2].get("content") or ""
            del messages[-2:]
            now = _now()
            if chat.get("title_source") != "model" and chat.get("title") in {_title(old_question), "New chat", ""}:
                chat["title"] = _title(user_text)
            chat["model"] = model or chat.get("model") or ""
            chat["dataset"] = dataset or chat.get("dataset") or ""
            chat["updated"] = now
            messages.extend(_pair(user_text, assistant, model, dataset, now))
            self._write(_trim(chats))
            return chat

    def set_title(self, chat_id: str, title: str, question: str | None = None) -> dict | None:
        """Save a model-written title. With question, only while that is still the chat's
        last question, so a title written for an edited-away question is dropped."""
        clean = " ".join(title.split()).strip()
        if not clean:
            return None
        with self._lock:
            chats = self._read()
            for chat in chats:
                if chat.get("id") == chat_id:
                    users = [m for m in chat.get("messages") or [] if m.get("role") == "user"]
                    if question is not None and (not users or users[-1].get("content") != question):
                        return None
                    chat["title"] = clean
                    chat["title_source"] = "model"
                    self._write(chats)
                    return chat
        return None

    def delete(self, chat_id: str) -> bool:
        with self._lock:
            chats = self._read()
            kept = [chat for chat in chats if chat.get("id") != chat_id]
            if len(kept) == len(chats):
                return False
            self._write(kept)
            return True

    def _read(self) -> list:
        if not self.path.is_file():
            return []
        try:
            payload = json.loads(self.path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            return []
        chats = payload.get("chats") if isinstance(payload, dict) else None
        return list(chats) if isinstance(chats, list) else []

    def _write(self, chats: list) -> None:
        self.path.parent.mkdir(exist_ok=True)
        self.path.write_text(json.dumps({"chats": chats}, ensure_ascii=False, indent=2), encoding="utf-8")


def _pair(user_text: str, assistant: dict, model: str, dataset: str, now: str) -> list[dict]:
    return [
        {"role": "user", "content": user_text, "at": now},
        {
            "role": "assistant",
            "content": assistant.get("text") or "",
            "quotes": assistant.get("quotes") or [],
            "accuracy": assistant.get("accuracy"),
            "findings": assistant.get("findings") or [],
            "dashboard": assistant.get("dashboard"),
            "source": assistant.get("source") or "",
            "model": model,
            "dataset": dataset,
            "at": now,
        },
    ]


def _ends_in_turn(chat: dict) -> bool:
    messages = chat.get("messages") or []
    return len(messages) >= 2 and messages[-2].get("role") == "user" and messages[-1].get("role") == "assistant"


def _trim(chats: list) -> list:
    chats.sort(key=lambda item: item.get("updated") or "", reverse=True)
    return chats[:50]


def _title(text: str) -> str:
    clean = " ".join(text.split())
    if len(clean) <= 72:
        return clean or "New chat"
    return clean[:69].rstrip() + "…"


def _now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()
