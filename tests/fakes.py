"""Deterministic fakes shared by unit and integration tests. No network, no clock."""

from collections.abc import Sequence

from underwriting.ports import LLMRequest, LLMResponse

FAKE_MODEL = "claude-opus-5-5"


class ScriptedLLM:
    """Returns scripted outputs in order and records every request it receives.

    A script entry is either the content string to return or an exception to raise,
    so one fake covers success, malformed output and failure paths.
    """

    def __init__(
        self,
        script: Sequence[str | Exception],
        input_tokens: int = 700,
        output_tokens: int = 200,
    ) -> None:
        self._script = list(script)
        self._input_tokens = input_tokens
        self._output_tokens = output_tokens
        self.requests: list[LLMRequest] = []

    def complete(self, request: LLMRequest) -> LLMResponse:
        self.requests.append(request)
        step = self._script.pop(0)
        if isinstance(step, Exception):
            raise step
        return LLMResponse(
            content=step,
            input_tokens=self._input_tokens,
            output_tokens=self._output_tokens,
            model=FAKE_MODEL,
        )
