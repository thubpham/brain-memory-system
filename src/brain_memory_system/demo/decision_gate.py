"""Scores messages with a local decision model."""

from typing import Literal, Self, cast

from strands_decider.infer import SystemOneEngine, load_engine
from strands_decider.schema import (
    ChoiceAnswer,
    ChoiceQuestion,
    NoulAnswer,
    NoulQuestion,
    Question,
    SystemOneRequest,
)

from brain_memory_system.demo.gate import Context, Scores

MODEL = "StrandsAgents/strands-decider-2B-qwen3.5-v1-2610"

class DecisionGate:
    """A gate that asks strands-decider about each message."""

    def __init__(self, engine: SystemOneEngine) -> None:
        """Use an engine that is already loaded."""
        self.engine = engine

    @classmethod
    def load(cls, device: str = "mlx") -> Self:
        """Load the model. The first time, this downloads about 4.8 GB.

        Args:
            device: "mlx" on an Apple silicon Mac, or "cpu" anywhere.

        Returns:
            A gate that is ready to score messages.
        """
        return cls(load_engine(MODEL, device=device))

    def score(self, content: str, context: Context) -> Scores:
        """Ask four questions about one student message in a single call.

        Args:
            content: The student's message.
            context: The task, goals and tutor message it should be judged against.

        Returns:
            The probability of "yes" for relevance, stakes and emotion, and the most likely valence.
        """
        state = f"Student: {content}"
        if context.previous:
            state = f"Tutor: {context.previous}\n{state}"
        request = SystemOneRequest(state=state, questions=_questions(context))
        answers = self.engine.evaluate(request).answers
        valence = cast(ChoiceAnswer, answers["valence"]).choice
        return Scores(
            relevance=cast(NoulAnswer, answers["relevance"]).noul,
            stakes=cast(NoulAnswer, answers["stakes"]).noul,
            emotion=cast(NoulAnswer, answers["emotion"]).noul,
            valence=cast(Literal["positive", "neutral", "negative"], valence),
        )

def _questions(context: Context) -> dict[str, Question]:
    """Write the questions, naming the student's goals and task."""
    topics = [goal.text for goal in context.goals]
    if context.task:
        topics.append(context.task)
    subject = "; ".join(topics) or "something they are learning"
    return {
        "relevance": NoulQuestion(
            instructions=f"Is the student's last message about any of these: {subject}? "
            "Or about how their learning is going?"
        ),
        "stakes": NoulQuestion(
            instructions="Does the student's message show that something important "
            "is at stake for them?"
        ),
        "emotion": NoulQuestion(
            instructions="Does the student's message express a strong feeling?"
        ),
        "valence": ChoiceQuestion(
            instructions="What is the feeling in the student's message?",
            criteria={"positive": None, "neutral": None, "negative": None},
        ),
    }
