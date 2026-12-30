"""Processes captured messages in the background."""

import logging
import sqlite3
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path

from brain_memory_system.demo.db import connect
from brain_memory_system.demo.gate import (
    Context,
    Depth,
    Gate,
    Scores,
    choose_depth,
)
from brain_memory_system.demo.working_memory import (
    DEFAULT_ROOT,
    load_goals,
    load_policy,
    load_session,
)
from brain_memory_system.demo.decision_gate import DecisionGate

MAX_ATTEMPTS = 3
STUCK_AFTER = timedelta(minutes=5)
POLL_SECONDS = 1.0

log = logging.getLogger(__name__)

def run(db: sqlite3.Connection, gate: Gate, root: Path = DEFAULT_ROOT) -> None:
    """Process pending events forever, pausing when there is nothing to do."""
    while True:
        status = process_next(db, gate, root)
        if status is None:
            recover_stuck(db)
        if status in (None, "pending"):
            time.sleep(POLL_SECONDS)

def process_next(
    db: sqlite3.Connection, gate: Gate, root: Path = DEFAULT_ROOT
) -> str | None:
    """Process the oldest pending event.

    Args:
        db: The worker's own connection from connect().
        gate: What scores the message.
        root: The working memory folder.

    Returns:
        The event's new status, or None if nothing was pending. "pending" means
        it failed and will be tried again.
    """
    event = _claim_next(db)
    if event is None:
        return None
    try:
        depth, scores = _decide(db, event, gate, root)
        status = _finish(db, event["event_id"], depth, scores)
    except Exception:
        log.exception("event %s failed", event["event_id"])
        status = _release(db, event["event_id"])
    log.info("event %s is now %s", event["event_id"], status)
    return status

def recover_stuck(db: sqlite3.Connection) -> int:
    """Release events left in processing by a worker that crashed.

    Returns:
        How many events were released.
    """
    cutoff = (datetime.now(UTC) - STUCK_AFTER).isoformat()
    rows = db.execute(
        """
        SELECT event_id FROM events_processing
        WHERE status = 'processing' AND updated_at < ?
        """,
        (cutoff,),
    ).fetchall()
    for row in rows:
        _release(db, row["event_id"])
    return len(rows)

# Internal helpers

def _claim_next(db: sqlite3.Connection) -> sqlite3.Row | None:
    """Mark the oldest pending event as processing and return it from the log."""
    with db:
        claimed = db.execute(
            """
            UPDATE events_processing
            SET status = 'processing', attempts = attempts + 1, updated_at = ?
            WHERE event_id = (
                SELECT min(event_id) FROM events_processing WHERE status = 'pending'
            )
            RETURNING event_id
            """,
            (_now(),),
        ).fetchall()
    if not claimed:
        return None
    return db.execute(
        "SELECT * FROM events WHERE event_id = ?", (claimed[0]["event_id"],)
    ).fetchone()

def _decide(
    db: sqlite3.Connection, event: sqlite3.Row, gate: Gate, root: Path
) -> tuple[Depth, Scores | None]:
    """Choose an event's depth. Only student messages are scored."""
    if event["source"] == "tutor":
        return _replied_depth(db, event), None
    session = load_session(event["session_id"], root)
    tasks = {task.id: task.text for task in session.tasks}
    context = Context(
        task=tasks.get(event["focus_task"]),
        goals=[goal for goal in load_goals(root) if goal.status == "active"],
        previous=_previous_tutor_message(db, event),
    )
    scores = gate.score(event["content"], context)
    return choose_depth(scores, context, load_policy(root)), scores

def _previous_tutor_message(db: sqlite3.Connection, event: sqlite3.Row) -> str | None:
    """Return the message just before this one, if it came from the tutor."""
    row = db.execute(
        """
        SELECT source, content FROM events
        WHERE session_id = ? AND event_id < ?
        ORDER BY event_id DESC LIMIT 1
        """,
        (event["session_id"], event["event_id"]),
    ).fetchone()
    return row["content"] if row and row["source"] == "tutor" else None

def _replied_depth(db: sqlite3.Connection, event: sqlite3.Row) -> Depth:
    """Return the depth of the message a tutor reply answers, or full if unknown."""
    row = db.execute(
        "SELECT depth FROM events_processing WHERE event_id = ?", (event["reply_to"],)
    ).fetchone()
    return "log_only" if row and row["depth"] == "log_only" else "full"

def _finish(
    db: sqlite3.Connection, event_id: int, depth: Depth, scores: Scores | None
) -> str:
    """Save the gate's decision and return the event's new status."""
    status = "labeled" if depth == "full" else "done"
    with db:
        db.execute(
            """
            UPDATE events_processing
            SET status = ?, depth = ?, relevance = ?, stakes = ?, emotion = ?,
                valence = ?, updated_at = ?
            WHERE event_id = ?
            """,
            (
                status,
                depth,
                scores.relevance if scores else None,
                scores.stakes if scores else None,
                scores.emotion if scores else None,
                scores.valence if scores else None,
                _now(),
                event_id,
            ),
        )
    return status

def _release(db: sqlite3.Connection, event_id: int) -> str:
    """Send an event back to pending, or to failed if it is out of attempts."""
    with db:
        rows = db.execute(
            """
            UPDATE events_processing
            SET status = CASE WHEN attempts < ? THEN 'pending' ELSE 'failed' END,
                updated_at = ?
            WHERE event_id = ?
            RETURNING status
            """,
            (MAX_ATTEMPTS, _now(), event_id),
        ).fetchall()
    return rows[0]["status"]

def _now() -> str:
    """Return the current UTC time as text."""
    return datetime.now(UTC).isoformat()

def main() -> None:
    """Load the decision model and start the worker. Stop it with Ctrl+C."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    log.info("loading the model")
    gate = DecisionGate.load()
    log.info("worker started")
    try:
        run(connect(), gate)
    except KeyboardInterrupt:
        log.info("worker stopped")

if __name__ == "__main__":
    main()
