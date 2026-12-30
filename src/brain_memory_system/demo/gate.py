from dataclasses import dataclass
from typing import Literal, Protocol
from brain_memory_system.demo.working_memory import Goal, Policy

Depth = Literal["full", "log_only"]

THRESHOLD = 0.5 # configure threshold

@dataclass
class Scores:
    """What the gate thinks of one message. Numbers run from 0 to 1."""
    relevance: float
    stakes: float
    emotion: float
    valence: Literal["positive", "neutral", "negative"]

@dataclass
class Context:
    """What the student is doing, so the gate can judge relevance."""
    task: str | None
    goals: list[Goal]

class Gate(Protocol):
    """Anything that can score a message, such as a decision model."""

    def score(self, content: str, context: Context) -> Scores:
        """Score one student message."""
        ...

class StandInGate:
    """A gate that gives every message the same scores. For testing only."""

    def __init__(self, scores: Scores | None = None) -> None:
        """Use the given scores, or a set that counts as relevant."""
        self.scores = scores or Scores(0.8, 0.2, 0.4, "neutral")

    def score(self, content: str, context: Context) -> Scores:
        """Return the fixed scores, whatever the message says."""
        return self.scores

def choose_depth(scores: Scores, context: Context, policy: Policy) -> Depth:
    """Turn scores into a decision, using the default rules.

    A message is off-goal when both relevance and stakes are low. With no active goals nothing can be off-goal, so the message is processed in full.

    Args:
        scores: The gate's scores for the message.
        context: What the student is doing.
        policy: The rules, including what to do with an off-goal message.

    Returns:
        "full" to process the message, or "log_only" to leave it in the log.
    """
    off_goal = scores.relevance < THRESHOLD and scores.stakes < THRESHOLD
    skip_off_goal = any(
        rule.when == "off_goal_event" and rule.do == "log_only"
        for rule in policy.defaults
    )
    if context.goals and off_goal and skip_off_goal:
        return "log_only"
    return "full"
