"""Milvus filter expressions are built by string interpolation, so escaping must hold.

collection_id and document_id are server-generated UUIDs today, which keeps the practical
risk low, but the expressions are assembled with f-strings and any future path that accepts
a caller-supplied identifier would inherit an injection surface (proces.md D10).
"""

from __future__ import annotations

import pytest

from app.vectorstores.milvus_store import MilvusVectorStoreBackend

escape = MilvusVectorStoreBackend._escape


def test_plain_identifier_is_unchanged() -> None:
    assert escape("6f67f242-f702-4025-bf34-75fe8291cee0") == "6f67f242-f702-4025-bf34-75fe8291cee0"


def test_double_quote_is_escaped_so_it_cannot_close_the_literal() -> None:
    assert escape('a"b') == 'a\\"b'


def test_backslash_is_escaped_before_quotes_so_escapes_cannot_be_neutralised() -> None:
    """A trailing backslash must not escape the closing quote of the literal."""
    assert escape("a\\") == "a\\\\"
    # Without backslash-first ordering this would yield a\\" and break out of the literal.
    assert escape('a\\"') == 'a\\\\\\"'


def test_single_quote_is_escaped() -> None:
    assert escape("a'b") == "a\\'b"


@pytest.mark.parametrize(
    "payload",
    [
        '" or collection_id != "',
        '" or 1 == 1 or "',
        'x" and document_id == "victim',
        "x' or '1' == '1",
        '\\" or "',
    ],
)
def test_injection_payloads_stay_inside_the_string_literal(payload: str) -> None:
    """Every quote in the payload must remain escaped in the built expression."""
    escaped = escape(payload)
    expression = f'collection_id == "{escaped}"'

    # Walk the expression and confirm the only unescaped quotes are the two delimiters.
    unescaped_quote_positions = []
    index = 0
    while index < len(expression):
        char = expression[index]
        if char == "\\":
            index += 2
            continue
        if char in "\"'":
            unescaped_quote_positions.append(index)
        index += 1

    assert len(unescaped_quote_positions) == 2, expression
    assert unescaped_quote_positions[0] == expression.index('"')
    assert unescaped_quote_positions[1] == len(expression) - 1


def test_newline_and_control_characters_are_rejected_rather_than_smuggled() -> None:
    with pytest.raises(ValueError):
        escape("abc\ndef")
    with pytest.raises(ValueError):
        escape("abc\x00def")


def test_non_string_input_is_rejected() -> None:
    with pytest.raises(TypeError):
        escape(None)  # type: ignore[arg-type]
