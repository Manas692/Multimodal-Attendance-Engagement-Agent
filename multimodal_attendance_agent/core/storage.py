"""Small local SQLite store for session summaries (no raw media is stored)."""
from __future__ import annotations
import json
import sqlite3
from pathlib import Path
from datetime import datetime

DB_PATH = Path(__file__).resolve().parents[1] / "data" / "sessions.db"


def init_db() -> None:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute("""CREATE TABLE IF NOT EXISTS sessions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            created_at TEXT NOT NULL,
            session_name TEXT NOT NULL,
            attendance_json TEXT NOT NULL,
            analytics_json TEXT NOT NULL,
            suggestions_json TEXT NOT NULL
        )""")


def save_session(name: str, attendance: list[dict], analytics: list[dict], suggestions: list[str]) -> int:
    init_db()
    with sqlite3.connect(DB_PATH) as conn:
        cur = conn.execute(
            "INSERT INTO sessions(created_at, session_name, attendance_json, analytics_json, suggestions_json) VALUES (?, ?, ?, ?, ?)",
            (datetime.now().isoformat(timespec="seconds"), name,
             json.dumps(attendance), json.dumps(analytics), json.dumps(suggestions))
        )
        return int(cur.lastrowid)


def recent_sessions(limit: int = 20) -> list[dict]:
    init_db()
    with sqlite3.connect(DB_PATH) as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute("SELECT id, created_at, session_name FROM sessions ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
    return [dict(row) for row in rows]
