import sqlite3
from pathlib import Path

DEFAULT_PATH = Path("data/memory.db")

SCHEMA = """
-- What happened. Append-only: the source of truth.
CREATE TABLE IF NOT EXISTS events (
    event_id    INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id  TEXT NOT NULL,
    focus_task  TEXT,
    time        TEXT NOT NULL,
    source      TEXT NOT NULL CHECK (source IN ('student', 'tutor')),
    content     TEXT NOT NULL
    reply_to    INTEGER
);

CREATE TRIGGER IF NOT EXISTS events_never_edited
BEFORE UPDATE ON events
BEGIN
    SELECT RAISE(ABORT, 'events are append-only');
END;

-- How far each event has got. The background worker updates this.
CREATE TABLE IF NOT EXISTS events_processing (
    event_id    INTEGER PRIMARY KEY
                REFERENCES events (event_id) ON DELETE CASCADE,
    session_id  TEXT NOT NULL,
    status      TEXT NOT NULL DEFAULT 'pending' CHECK (
        status IN ('pending', 'processing', 'labeled', 'done', 'failed')
    ),
    depth       TEXT CHECK (depth IN ('full', 'log_only')),
    episode_id  TEXT,
    relevance   REAL,
    stakes      REAL,
    emotion     REAL,
    valence     TEXT,
    attempts    INTEGER NOT NULL DEFAULT 0,
    updated_at  TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS events_processing_queue
ON events_processing (status, session_id);
"""


def connect(path: str | Path = DEFAULT_PATH) -> sqlite3.Connection:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(path)
    db.row_factory = sqlite3.Row  
    db.execute("PRAGMA journal_mode = WAL")  
    db.execute("PRAGMA foreign_keys = ON")  
    db.executescript(SCHEMA)
    return db