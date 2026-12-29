import json
import re
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime, date
from pathlib import Path
from typing import Literal, Any, get_args
import yaml

DEFAULT_ROOT = Path("data/working_memory")

@dataclass
class Task:
    """One thing the student is working on in a session."""
    id: str
    text: str
    goal: str | None = None
    status: Literal["active", "paused"] = "paused"

@dataclass
class Session:
    """The current state of one conversation."""
    session_id: str
    status: Literal["open", "closed"] = "open"
    last_active: str | None = None
    focus: str | None = None
    tasks: list[Task] = field(default_factory=list[Task])
    exceptions: list[str] = field(default_factory=list[str])
    recalled: list[str] = field(default_factory=list[str])

def load_session(session_id: str, root: Path = DEFAULT_ROOT) -> Session:
    """Read a session from its file, or start an empty one if there is none.

    Args:
        session_id: The conversation to load.
        root: The working memory folder.

    Returns:
        The session. A new session has no file until something is saved to it.

    Raises:
        ValueError: session_id has characters that are unsafe in a file name.
    """
    path = _session_path(session_id, root)
    if not path.exists():
        return Session(session_id)
    data = json.loads(path.read_text(encoding="utf-8"))
    data["tasks"] = [Task(**task) for task in data["tasks"]]
    return Session(**data)

def add_task(
    session_id: str,
    text: str,
    goal: str | None = None,
    root: Path = DEFAULT_ROOT,
) -> Task:
    """Add a task to a session and save it.

    The session's first task becomes the focus. Later ones start paused.

    Args:
        session_id: The conversation the task belongs to.
        text: What the student is doing, such as "Write factorial".
        goal: The id of the goal this task serves, if any.
        root: The working memory folder.

    Returns:
        The new task, with its id.
    """
    session = load_session(session_id, root)
    task = Task(id=f"task_{len(session.tasks) + 1}", text=text, goal=goal)
    session.tasks.append(task)
    if session.focus is None:
        session.focus = task.id
        task.status = "active"
    _save_session(session, root)
    return task

def set_focus(session_id: str, task_id: str, root: Path = DEFAULT_ROOT) -> Session:
    """Make one task active, pause the others, and save the session.

    Args:
        session_id: The conversation to change.
        task_id: The task to focus on.
        root: The working memory folder.

    Returns:
        The updated session.

    Raises:
        ValueError: the session has no task with this id.
    """
    session = load_session(session_id, root)
    if task_id not in [task.id for task in session.tasks]:
        raise ValueError(f"{session_id} has no task {task_id!r}")
    for task in session.tasks:
        task.status = "active" if task.id == task_id else "paused"
    session.focus = task_id
    _save_session(session, root)
    return session

GoalStatus = Literal["active", "met", "dropped"]

@dataclass
class Goal:
    """Something the student is working towards, across sessions."""
    id: str
    text: str
    since: date
    status: GoalStatus = "active"

def load_goals(root: Path = DEFAULT_ROOT) -> list[Goal]:
    """Read every goal, whatever its status. Return [] if there are none."""
    path = root / "goals.yaml"
    if not path.exists():
        return []
    text = path.read_text(encoding="utf-8")
    data: list[dict[str, Any]] = yaml.safe_load(text) or []
    return [Goal(**goal) for goal in data]

def add_goal(text: str, root: Path = DEFAULT_ROOT) -> Goal:
    """Add an active goal and save it.
    
    Args: 
        text: What the student wants, such as "Understand recursion".
        root: The working memory folder.
    
    Returns:
        The new goal, with its id and today's date.
    """
    goals = load_goals(root)
    goal = Goal(id=f"goal_{len(goals) + 1}", text=text, since=date.today())
    goals.append(goal)
    _save_goals(goals, root)
    return goal

def set_goal_status(goal_id: str, status: GoalStatus, root: Path = DEFAULT_ROOT) -> Goal:
    """Mark a goal as active, met, or dropped, and save it.

    Args:
        goal_id: The goal to change.
        status: New status, one of "active", "met", or "dropped".
        root: The working memory folder.
    
    Returns:
        The updated goal.
    
    Raises:
        ValueError: the goal_id is not found or the status is invalid.
    """
    if status not in get_args(GoalStatus):
        raise ValueError(f"invalid goal status: {status!r}")
    goals = load_goals(root)
    for goal in goals:
        if goal.id == goal_id:
            goal.status = status
            _save_goals(goals, root)
            return goal
    raise ValueError(f"no goal with id {goal_id!r}")

@dataclass
class DefaultRule:
    """A buit-in rule: when something happens, do something."""
    id: str
    when: str
    do: str

@dataclass
class WorkingRule:
    """A rule about how this student should be taught."""
    id: str
    text: str
    origin: Literal["stated", "inferred"]
    status: Literal["proposed", "active", "declined", "retired"]
    since: date

# wait why we return default_1?
def _built_in_rules() -> list[DefaultRule]:
    """Return the rules that are always present, even if the student has none."""
    return [DefaultRule(id="default_1", when="off_goal_event", do="log_only",)]

@dataclass
class Policy:
    """How the system should behave, across sessions."""
    defaults: list[DefaultRule] = field(default_factory=_built_in_rules)
    working_rules: list[WorkingRule] = field(default_factory=list[WorkingRule])

def load_policy(root: Path = DEFAULT_ROOT) -> Policy:
    """Read the policy, or return the built-in defaults if there is no file."""
    path = root / "policy.yaml"
    if not path.exists():
        return Policy()
    data: dict[str, Any] = yaml.safe_load(path.read_text(encoding="utf-8"))
    return Policy(
        defaults=[DefaultRule(**rule) for rule in data["defaults"]],
        working_rules=[WorkingRule(**rule) for rule in data["working_rules"]],
    )

def add_rule(text: str, root: Path = DEFAULT_ROOT) -> WorkingRule:
    """Save a rule the student stated. It is active straight away.

    Args:
        text: The rule in the student's words.
        root: The working memory folder.

    Returns:
        The new rule, with its id.
    """
    return _append_rule(text, "stated", "active", root)


def propose_rule(text: str, root: Path = DEFAULT_ROOT) -> WorkingRule:
    """Save a rule we inferred. It has no effect until the student agrees.

    Args:
        text: The rule we think the student would want.
        root: The working memory folder.

    Returns:
        The new rule, with its id.
    """
    return _append_rule(text, "inferred", "proposed", root)


def answer_proposal(
    rule_id: str, accepted: bool, root: Path = DEFAULT_ROOT
) -> WorkingRule:
    """Record the student's answer to a proposed rule.

    Args:
        rule_id: The proposed rule.
        accepted: True makes the rule active, False makes it declined.
        root: The working memory folder.

    Returns:
        The updated rule.

    Raises:
        ValueError: no rule has this id, or it is not waiting for an answer.
    """
    status = "active" if accepted else "declined"
    return _change_rule_status(rule_id, "proposed", status, root)


def retire_rule(rule_id: str, root: Path = DEFAULT_ROOT) -> WorkingRule:
    """Stop applying an active rule, but keep a record of it.

    Args:
        rule_id: The active rule.
        root: The working memory folder.

    Returns:
        The updated rule.

    Raises:
        ValueError: no rule has this id, or it is not active.
    """
    return _change_rule_status(rule_id, "active", "retired", root)

# Internal helpers

def _session_path(session_id: str, root: Path) -> Path:
    """Return the file path for a session, rejecting unsafe ids."""
    if not re.fullmatch(r"[A-Za-z0-9_-]+", session_id):
        raise ValueError(f"invalid session_id: {session_id!r}")
    return root / "sessions" / f"{session_id}.json"

def _save_session(session: Session, root: Path) -> None:
    """Update last_active and replace the session's file in one move."""
    session.last_active = datetime.now(UTC).isoformat()
    path = _session_path(session.session_id, root)
    text = json.dumps(asdict(session), indent=2, ensure_ascii=False)
    _write_file(path, text)

def _save_goals(goals: list[Goal], root: Path) -> None:
    """Save every goal to goals.yaml."""
    data = [asdict(goal) for goal in goals]
    text = yaml.safe_dump(data, sort_keys=False, allow_unicode=True)
    _write_file(root / "goals.yaml", text)

def _append_rule(
    text: str,
    origin: Literal["stated", "inferred"],
    status: Literal["proposed", "active"],
    root: Path,
) -> WorkingRule:
    """Add a working rule to the policy and save it."""
    policy = load_policy(root)
    rule = WorkingRule(
        id=f"rule_{len(policy.working_rules) + 1}",
        text=text,
        origin=origin,
        status=status,
        since=date.today(),
    )
    policy.working_rules.append(rule)
    _save_policy(policy, root)
    return rule

def _change_rule_status(
    rule_id: str,
    old: Literal["proposed", "active"],
    new: Literal["active", "declined", "retired"],
    root: Path,
) -> WorkingRule:
    """Move a rule from one status to another, or raise if it isn't in the old one."""
    policy = load_policy(root)
    for rule in policy.working_rules:
        if rule.id == rule_id and rule.status == old:
            rule.status = new
            _save_policy(policy, root)
            return rule
    raise ValueError(f"no {old} rule {rule_id!r}")

def _save_policy(policy: Policy, root: Path) -> None:
    """Save the whole policy to policy.yaml."""
    text = yaml.safe_dump(asdict(policy), sort_keys=False, allow_unicode=True)
    _write_file(root / "policy.yaml", text)

def _write_file(path: Path, text: str) -> None:
    """Replace a file content so that it is never left half-written."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(text, encoding="utf-8")
    temporary.replace(path)
