"""Guards the test and coupling standards so they cannot drift.

Rules enforced (aaa-unit-testing and production-code-standards skills):
- every test makes exactly one assertion (an ``assert`` or a ``pytest.raises`` block);
- no ``if`` / ``for`` / ``while`` / ``try`` in a test body;
- every ``pytest.mark.parametrize`` passes ``ids=``;
- the core (``domain``, ``agents``, ``pipeline``) never imports an edge
  (``adapters``, ``cli``) or a vendor SDK (``anthropic``).
"""

import ast
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
TEST_FILES = sorted((ROOT / "tests").rglob("test_*.py"))
CORE_FILES = sorted(
    path
    for package in ("domain", "agents", "pipeline")
    for path in (ROOT / "src" / "underwriting" / package).rglob("*.py")
)
FORBIDDEN_IN_CORE = ("underwriting.adapters", "underwriting.cli", "anthropic")
BRANCHING_NODES = (ast.If, ast.For, ast.While, ast.Try, ast.AsyncFor)


def _file_id(path: Path) -> str:
    return str(path.relative_to(ROOT))


def _test_functions(path: Path) -> list[ast.FunctionDef]:
    tree = ast.parse(path.read_text())
    return [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.FunctionDef) and node.name.startswith("test_")
    ]


def _is_pytest_raises(item: ast.withitem) -> bool:
    call = item.context_expr
    return (
        isinstance(call, ast.Call)
        and isinstance(call.func, ast.Attribute)
        and call.func.attr == "raises"
    )


def _assertion_count(function: ast.FunctionDef) -> int:
    asserts = sum(isinstance(node, ast.Assert) for node in ast.walk(function))
    raises = sum(
        _is_pytest_raises(item)
        for node in ast.walk(function)
        if isinstance(node, ast.With)
        for item in node.items
    )
    return asserts + raises


def _is_exploding_fake_test(source_lines: list[str], function: ast.FunctionDef) -> bool:
    # A test proving "X is never called" asserts through a fake that raises
    # AssertionError. It has no assert of its own and marks the call with a
    # trailing "# raises if ..." comment, which ast drops, so read the source.
    body = source_lines[function.lineno - 1 : function.end_lineno]
    return any("# raises if" in line for line in body)


def _tests_with_wrong_assert_count(path: Path) -> list[str]:
    source_lines = path.read_text().splitlines()
    return [
        f.name
        for f in _test_functions(path)
        if _assertion_count(f) != 1
        and not (_assertion_count(f) == 0 and _is_exploding_fake_test(source_lines, f))
    ]


def _tests_with_branching(path: Path) -> list[str]:
    return [
        f.name
        for f in _test_functions(path)
        if any(isinstance(node, BRANCHING_NODES) for node in ast.walk(f))
    ]


def _is_parametrize(decorator: ast.expr) -> bool:
    return (
        isinstance(decorator, ast.Call)
        and isinstance(decorator.func, ast.Attribute)
        and decorator.func.attr == "parametrize"
    )


def _names_ids(decorator: ast.expr) -> bool:
    return isinstance(decorator, ast.Call) and any(kw.arg == "ids" for kw in decorator.keywords)


def _parametrize_without_ids(path: Path) -> list[str]:
    return [
        function.name
        for function in _test_functions(path)
        for decorator in function.decorator_list
        if _is_parametrize(decorator) and not _names_ids(decorator)
    ]


def _forbidden_imports(path: Path) -> list[str]:
    tree = ast.parse(path.read_text())
    imported: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.append(node.module)
    return [name for name in imported if name.startswith(FORBIDDEN_IN_CORE)]


# ---------- test standard ----------
@pytest.mark.parametrize("path", TEST_FILES, ids=_file_id)
def test_style_every_test_has_exactly_one_assertion(path: Path) -> None:
    assert _tests_with_wrong_assert_count(path) == []


@pytest.mark.parametrize("path", TEST_FILES, ids=_file_id)
def test_style_no_branching_in_test_bodies(path: Path) -> None:
    assert _tests_with_branching(path) == []


@pytest.mark.parametrize("path", TEST_FILES, ids=_file_id)
def test_style_parametrize_always_names_ids(path: Path) -> None:
    assert _parametrize_without_ids(path) == []


# ---------- coupling standard ----------
@pytest.mark.parametrize("path", CORE_FILES, ids=_file_id)
def test_style_core_never_imports_edges_or_vendor_sdk(path: Path) -> None:
    assert _forbidden_imports(path) == []
