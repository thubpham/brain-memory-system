import sqlite3
from datetime import UTC, datetime

def capture(
    db: sqlite3.Connection,
    session_id: str,
    source: str,
    content: str,
    focus_task: str | None = None,
    reply_to: int | None = None,
) -> int:
    """Save one message and queue it for the worker.

    Args:
        db: Open connection from connect().
        session_id: The conversation this message belongs to.
        source: Who said it, "student" or "tutor".
        content: The exact message text.
        focus_task: The task the student is working on, if any.

    Returns:
        The new event's event_id.

    Raises:
        sqlite3.IntegrityError: source is not "student" or "tutor".
        sqlite3.OperationalError: the database stayed locked too long.
    """
    now = datetime.now(UTC).isoformat()
    with db:
        event_id = db.execute(
            """
            INSERT INTO events (session_id, focus_task, time, source, content, reply_to)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (session_id, focus_task, now, source, content, reply_to),
        ).lastrowid
        assert event_id is not None
        db.execute(
            """
            INSERT INTO events_processing (event_id, session_id, updated_at)
            VALUES (?, ?, ?)
            """,
            (event_id, session_id, now),
        )
    return event_id