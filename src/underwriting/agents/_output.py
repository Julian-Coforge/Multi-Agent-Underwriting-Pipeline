"""Turns a model's JSON text into a validated message, with one error policy for every agent.

Malformed or invalid model output is a ``TransientError``: the next attempt may
produce valid output, so the retry policy (M7) is allowed to try again.
"""

import json
from typing import Any

from pydantic import BaseModel, ValidationError

from underwriting.domain.errors import TransientError


def parse_json_object(content: str, agent: str) -> dict[str, Any]:
    try:
        data = json.loads(content)
    except json.JSONDecodeError as error:
        raise TransientError(f"{agent}: model returned invalid JSON: {error}") from error
    if not isinstance(data, dict):
        raise TransientError(f"{agent}: model returned JSON that is not an object")
    return data


def validate_output[M: BaseModel](model: type[M], data: dict[str, Any], agent: str) -> M:
    try:
        return model.model_validate(data)
    except ValidationError as error:
        # Field locations and messages only: the offending values may be personal
        # data (a national ID, a date of birth) and this message reaches traces.
        problems = "; ".join(
            f"{'.'.join(str(part) for part in issue['loc'])}: {issue['msg']}"
            for issue in error.errors(include_input=False)
        )
        raise TransientError(f"{agent}: model output failed validation: {problems}") from error
