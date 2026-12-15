"""Decides which user messages go to long-term memory as facts."""

from typing import ClassVar


class FactFilter:
    """A message is a fact if it states something about the user.

    Questions are never facts, also when they hold a trigger phrase:
    "Where did I say I live?" holds "I live" but states nothing new.
    """

    TRIGGERS: ClassVar[tuple[str, ...]] = (
        "i like",
        "i love",
        "my name is",
        "i live in",
        "i am",
        "i'm",
        "my favorite",
        "my favourite",
    )
    QUESTION_WORDS: ClassVar[tuple[str, ...]] = (
        "who",
        "what",
        "where",
        "when",
        "why",
        "how",
        "which",
        "do",
        "does",
        "did",
        "is",
        "are",
        "can",
        "could",
        "would",
        "will",
        "remind",
    )

    @classmethod
    def is_fact(cls, message: str) -> bool:
        text = message.strip().lower()
        if not text or cls.is_question(text):
            return False
        return any(trigger in text for trigger in cls.TRIGGERS)

    @classmethod
    def is_question(cls, text: str) -> bool:
        if "?" in text:
            return True
        first_word = text.split(maxsplit=1)[0].strip(",.!")
        return first_word in cls.QUESTION_WORDS
