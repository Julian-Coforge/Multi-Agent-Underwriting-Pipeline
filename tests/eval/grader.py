"""A model-graded yes/no check for eval assertions about meaning, not wording.

A substring check cannot tell "in_flood_zone is true" from "in_flood_zone is false".
The grader reads the agent's text and answers one factual question about what it
says, so an eval can assert what the text means. It is itself a model call, so the
eval suite includes controls: negative controls contain the right words but say the
opposite, which the grader must reject; positive controls say the right thing in other
words, which it must accept, so a grader that always answers "no" fails.
"""

import json
from typing import Any

from underwriting.ports import LLMClient, LLMRequest

PROMPT_VERSION = "eval_grader_v1"

SYSTEM_PROMPT = """\
You grade the output of another system. You receive a question and some text.
Answer the question strictly from what the text says, not from what would be
true or likely. A statement that mentions a fact while denying it does not say
that fact. If the text does not clearly say it, answer false.
"""

OUTPUT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "answer": {"type": "boolean"},
        "reason": {"type": "string"},
    },
    "required": ["answer", "reason"],
    "additionalProperties": False,
}


def text_says(llm: LLMClient, question: str, texts: tuple[str, ...] | str) -> bool:
    """Ask the grader whether ``texts`` says what ``question`` asks about."""
    body = texts if isinstance(texts, str) else "\n".join(f"- {text}" for text in texts)
    request = LLMRequest(
        system=SYSTEM_PROMPT,
        user=f"<question>\n{question}\n</question>\n<text>\n{body}\n</text>",
        output_schema=OUTPUT_SCHEMA,
        prompt_version=PROMPT_VERSION,
        max_tokens=1024,
    )
    verdict = json.loads(llm.complete(request).content)
    return bool(verdict["answer"])
