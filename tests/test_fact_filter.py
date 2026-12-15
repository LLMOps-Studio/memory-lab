import pytest

from memory_lab.memory.fact_filter import FactFilter


@pytest.mark.parametrize(
    "message",
    ["My name is Elif and I live in Izmir.", "I love playing guitar", "I'm a nurse."],
)
def test_statements_about_the_user_are_facts(message):
    assert FactFilter.is_fact(message)


@pytest.mark.parametrize(
    "message",
    [
        "Where did I say I live?",
        "What is my name",
        "Remind me what I love doing",
        "Do I like coffee",
        "What is a good weekend hobby?",
        "",
    ],
)
def test_questions_and_other_messages_are_not_facts(message):
    assert not FactFilter.is_fact(message)
