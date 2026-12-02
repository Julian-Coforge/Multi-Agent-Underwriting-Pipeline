"""The eval grader's plumbing against a scripted model: no network, no key."""

import json

from tests.eval.grader import PROMPT_VERSION, text_says
from tests.fakes import ScriptedLLM


def _verdict(answer: bool) -> str:
    return json.dumps({"answer": answer, "reason": "scripted"})


def test_text_says_returns_true_when_grader_answers_true() -> None:
    llm = ScriptedLLM([_verdict(True)])

    result = text_says(llm, "Is the sky blue?", "The sky is blue.")

    assert result is True


def test_text_says_returns_false_when_grader_answers_false() -> None:
    llm = ScriptedLLM([_verdict(False)])

    result = text_says(llm, "Is the sky blue?", "The sky is not blue.")

    assert result is False


def test_text_says_sends_question_to_grader() -> None:
    llm = ScriptedLLM([_verdict(True)])

    text_says(llm, "Is the property in a flood zone?", "notes")

    assert "Is the property in a flood zone?" in llm.requests[0].user


def test_text_says_lists_each_statement_as_a_bullet() -> None:
    llm = ScriptedLLM([_verdict(True)])

    text_says(llm, "question", ("first note", "second note"))

    assert "- first note\n- second note" in llm.requests[0].user


def test_text_says_passes_grader_prompt_version() -> None:
    llm = ScriptedLLM([_verdict(True)])

    text_says(llm, "question", "text")

    assert llm.requests[0].prompt_version == PROMPT_VERSION
