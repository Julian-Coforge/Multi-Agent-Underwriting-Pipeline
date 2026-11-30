import contextlib

from tests.fakes import ScriptedLLM
from underwriting.domain.errors import TransientError
from underwriting.observability.usage import UsageRecorder
from underwriting.ports import LLMRequest

REQUEST = LLMRequest(system="s", user="u", output_schema={}, prompt_version="v1")


def test_usage_recorder_returns_inner_response_unchanged() -> None:
    recorder = UsageRecorder(ScriptedLLM(["{}"]))

    assert recorder.complete(REQUEST).content == "{}"


def test_usage_recorder_records_each_response() -> None:
    recorder = UsageRecorder(ScriptedLLM(["{}", "[]"]))
    recorder.complete(REQUEST)
    recorder.complete(REQUEST)

    responses = recorder.responses

    assert [response.content for response in responses] == ["{}", "[]"]


def test_usage_recorder_starts_empty() -> None:
    assert UsageRecorder(ScriptedLLM([])).responses == ()


def test_usage_recorder_records_request_even_when_call_fails() -> None:
    recorder = UsageRecorder(ScriptedLLM([TransientError("APITimeoutError")]))

    with contextlib.suppress(TransientError):
        recorder.complete(REQUEST)

    assert recorder.requests == (REQUEST,)
