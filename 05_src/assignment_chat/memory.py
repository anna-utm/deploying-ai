"""
Minimal persistent JSON-backed memory store for Nova

This module provides a lightweight, file-based memory system designed for:
    - Storing simple long-term key-value pairs (e.g., user profile fields)
    - Appending structured logs per service (semantic, weather, web)
    - Maintaining backward compatibility with old flat JSON schemas
    - Ensuring durability via atomic writes (temp file → replace)

Key design goals:
    - Extremely small footprint: a single JSON file on disk
    - Human-readable and diff-friendly
    - Safe writes (no partial or corrupt data)
    - No external dependencies beyond Python stdlib
    - Schema evolution supported via auto-migration of older versions

The data file schema is:

{
  "user_name": "Anna",
  "some_other_key": "value",
  "logs": {
    "semantic": [
      {
        "ts": "2026-02-25T20:12:05Z",
        "service": "semantic",
        "question": "...",
        "answer": "...",
        "meta": {...}
      }
    ],
    "weather": [...],
    "web": [...]
  }
}

This module is intentionally simple and synchronous. It is *not* designed for:
    - Multi-process concurrency
    - High-frequency writes under load
    - Large historical logs

For a single-user or small application scenario, this implementation is robust,
predictable, and easy to reason about.
"""

from __future__ import annotations
import json
import os
import tempfile
from typing import Any, Dict, List, Optional
from datetime import datetime


def _utc_iso() -> str:
    """
    Return current timestamp in ISO 8601 UTC format with a trailing 'Z'.

    Example:
        2026-02-25T20:12:05Z
    """
    return datetime.utcnow().replace(microsecond=0).isoformat() + "Z"


class PersistentMemory:
    """
    PersistentMemory — A minimal, safe, JSON-backed data store.

    Features:
        - Key-value store (`get`, `set`, `update`, `clear`)
        - Append-only logs stored under `["logs"][service_name]`
        - Atomic writes (tempfile → fsync → atomic replace)
        - Automatic creation of directory and file on first use
        - Backward compatibility migration from older flat-file schemas

    Typical usage:
        mem = PersistentMemory("./storage/memory.json")
        mem.set("user_name", "Anna")
        mem.append_log("semantic", question, answer, meta={...})
        mem.save()

    Args:
        path: Filesystem path to the JSON file.
        auto_save: If True (default), persists changes immediately.
    """

    def __init__(self, path: str, auto_save: bool = True):
        self.path = path
        self.auto_save = auto_save

        # Ensure parent directory exists
        dirpath = os.path.dirname(os.path.abspath(self.path))
        if dirpath and not os.path.exists(dirpath):
            os.makedirs(dirpath, exist_ok=True)

        # Ensure the memory file exists
        if not os.path.exists(self.path):
            self._atomic_write({})

        # Load data (with schema migration as needed)
        self._data = self._load()

        # Ensure new schema root exists: { ..., "logs": {} }
        if "logs" not in self._data or not isinstance(self._data["logs"], dict):
            # This also acts as a migration path from old flat schemas.
            self._data.setdefault("logs", {})
            if self.auto_save:
                self.save()

    # ------------------ Low-level IO ------------------

    def _load(self) -> Dict[str, Any]:
        """
        Load JSON from disk.

        Handles:
            - Missing file
            - Corrupt JSON (auto-reset)
            - Non-dict JSON values (auto-reset)

        Returns:
            A dictionary representing the in-memory state.
        """
        try:
            with open(self.path, "r", encoding="utf-8") as f:
                data = json.load(f)
                return data if isinstance(data, dict) else {}
        except (json.JSONDecodeError, FileNotFoundError):
            # Reset on empty/corrupt/missing file
            self._atomic_write({})
            return {}
        except Exception:
            # Catch-all fallback: do not crash load
            return {}

    def _atomic_write(self, data: Dict[str, Any]) -> None:
        """
        Atomic write to disk.

        Strategy:
            1. Write to a temporary file in the same directory.
            2. fsync to ensure bytes reach disk.
            3. Replace the old file atomically (os.replace).

        This avoids partial writes and corrupted files.
        """
        dirpath = os.path.dirname(os.path.abspath(self.path)) or "."
        fd, tmppath = tempfile.mkstemp(prefix=".mem-", suffix=".json", dir=dirpath)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as tmpf:
                json.dump(data, tmpf, ensure_ascii=False, indent=2)
                tmpf.flush()
                os.fsync(tmpf.fileno())
            os.replace(tmppath, self.path)
        finally:
            # Cleanup temp file if anything failed before replace
            try:
                if os.path.exists(tmppath):
                    os.remove(tmppath)
            except Exception:
                pass

    def save(self) -> None:
        """Persist in-memory state to disk using an atomic write."""
        self._atomic_write(self._data)

    # ------------------ Key-value API ------------------

    def get(self, key: str, default: Optional[Any] = None) -> Any:
        """
        Retrieve a stored value.

        Args:
            key: Key to retrieve.
            default: Fallback if key not found.

        Returns:
            The value associated with the key or the default.
        """
        return self._data.get(key, default)

    def set(self, key: str, value: Any) -> Any:
        """
        Store a simple value under a key.

        Args:
            key: Dictionary key.
            value: Any JSON-serializable value.

        Returns:
            The stored value.
        """
        self._data[key] = value
        if self.auto_save:
            self.save()
        return value

    def update(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        """
        Update multiple key-value pairs at once.

        Args:
            payload: Dict of key-value pairs to merge.

        Returns:
            Updated store dict.
        """
        self._data.update(payload)
        if self.auto_save:
            self.save()
        return self._data

    def clear(self) -> None:
        """
        Clear all data (reset to empty state with an empty logs dict).

        Useful during tests or when resetting user memory entirely.
        """
        self._data.clear()
        self._data["logs"] = {}
        if self.auto_save:
            self.save()

    # ------------------ Append-only logging API ------------------

    """
    Log schema:

    {
      "logs": {
        "semantic": [
          {
            "ts": "2026-02-25T20:12:05Z",
            "service": "semantic",
            "question": "...",
            "answer": "...",
            "meta": {...}
          }
        ],
        "weather": [...],
        "web": [...]
      }
    }

    Logs are append-only and designed for lightweight analytics, debugging,
    summarization, and auditing. They are *not* optimized for high-volume storage.
    """

    def append_log(
        self,
        service: str,
        question: str,
        answer: str,
        meta: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """
        Append a structured log entry for a specific service.

        Args:
            service: Service name ("semantic", "weather", "web").
            question: Raw user query.
            answer: Full or partial assistant answer (your choice).
            meta: Optional metadata (retrieval metrics, chunk info, timings, etc.)

        Returns:
            The newly-added log entry.
        """
        # Ensure logs root exists
        if "logs" not in self._data or not isinstance(self._data["logs"], dict):
            self._data["logs"] = {}

        # Ensure service log array exists
        if service not in self._data["logs"] or not isinstance(self._data["logs"][service], list):
            self._data["logs"][service] = []

        # Construct record
        record = {
            "ts": _utc_iso(),
            "service": service,
            "question": question,
            "answer": answer,
            "meta": meta or {},
        }
        self._data["logs"][service].append(record)

        if self.auto_save:
            self.save()

        return record

    def get_logs(self, service: Optional[str] = None, limit: Optional[int] = None) -> List[Dict[str, Any]]:
        """
        Retrieve logs, optionally filtered by service and limited in count.

        Args:
            service: If None, returns merged logs across all services.
            limit: If set, caps number of returned items (most recent first).

        Returns:
            A list of log entries.
        """
        logs_root = self._data.get("logs", {})
        if not isinstance(logs_root, dict):
            return []

        if service is None:
            # Merge across services; sort by timestamp
            merged: List[Dict[str, Any]] = []
            for arr in logs_root.values():
                if isinstance(arr, list):
                    merged.extend(arr)
            merged.sort(key=lambda r: r.get("ts", ""), reverse=True)
            return merged[:limit] if isinstance(limit, int) else merged

        # Return logs for a single service
        arr = logs_root.get(service, [])
        if not isinstance(arr, list):
            return []
        if isinstance(limit, int):
            return arr[-limit:]  # last N entries
        return arr

    def count_logs(self, service: Optional[str] = None) -> int:
        """
        Count stored log entries.

        Args:
            service: If provided, count entries only for that service.

        Returns:
            Integer count of logs.
        """
        logs_root = self._data.get("logs", {})
        if not isinstance(logs_root, dict):
            return 0

        if service is None:
            # Sum across all services
            return sum(len(v) for v in logs_root.values() if isinstance(v, list))

        arr = logs_root.get(service, [])
        return len(arr) if isinstance(arr, list) else 0