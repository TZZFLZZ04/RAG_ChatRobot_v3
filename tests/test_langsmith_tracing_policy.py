"""Cloud tracing must be off unless someone deliberately turned it on.

langchain decides to upload traces from ambient environment variables alone, so "we never
wrote code that enables it" is not the same as "it is off". An inherited shell variable or a
CI default would ship user queries, generated answers and retrieved source text to a third
party with no code change and no log line. The corpus in this project is private and §9.7
requires upload to be an authorised decision, so the absence of those variables is asserted
rather than assumed.
"""

from __future__ import annotations

import pytest

from app.core.config import Settings
from app.core.tracing import (
    _LANGSMITH_TRACING_ENV_VARS,
    enforce_langsmith_tracing_policy,
)


@pytest.fixture(autouse=True)
def clean_tracing_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in _LANGSMITH_TRACING_ENV_VARS:
        monkeypatch.delenv(name, raising=False)


def test_tracing_is_disabled_by_default() -> None:
    """The default must be off: a private corpus is not uploaded by omission."""
    assert Settings().langsmith_tracing_enabled is False


@pytest.mark.parametrize("variable", _LANGSMITH_TRACING_ENV_VARS)
@pytest.mark.parametrize("truthy", ["true", "1", "TRUE", "yes", "on", " true "])
def test_an_ambient_variable_is_overridden(
    variable: str, truthy: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """This is the actual risk: nobody in this codebase sets these, the environment does."""
    import os

    monkeypatch.setenv(variable, truthy)

    cleared = enforce_langsmith_tracing_policy(Settings(langsmith_tracing_enabled=False))

    assert cleared == [variable]
    assert os.environ[variable] == "false"


def test_every_known_spelling_is_covered(monkeypatch: pytest.MonkeyPatch) -> None:
    """Checking only LANGCHAIN_TRACING_V2 would leave the newer LANGSMITH_TRACING live."""
    for name in _LANGSMITH_TRACING_ENV_VARS:
        monkeypatch.setenv(name, "true")

    cleared = enforce_langsmith_tracing_policy(Settings(langsmith_tracing_enabled=False))

    assert set(cleared) == set(_LANGSMITH_TRACING_ENV_VARS)


def test_a_falsey_variable_is_left_alone() -> None:
    """Nothing to override, so nothing is reported — the report means "was asked to upload"."""
    import os

    os.environ["LANGCHAIN_TRACING_V2"] = "false"
    try:
        cleared = enforce_langsmith_tracing_policy(Settings(langsmith_tracing_enabled=False))

        assert cleared == []
    finally:
        del os.environ["LANGCHAIN_TRACING_V2"]


def test_explicitly_enabling_tracing_does_not_clear_anything(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The guard enforces the config, it does not forbid the feature."""
    import os

    monkeypatch.setenv("LANGCHAIN_TRACING_V2", "true")

    cleared = enforce_langsmith_tracing_policy(Settings(langsmith_tracing_enabled=True))

    assert cleared == []
    assert os.environ["LANGCHAIN_TRACING_V2"] == "true"


def test_the_override_is_logged_loudly(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """A silent override would hide a real disagreement between environment and config."""
    monkeypatch.setenv("LANGSMITH_TRACING", "true")

    with caplog.at_level("WARNING", logger="app.observability"):
        enforce_langsmith_tracing_policy(Settings(langsmith_tracing_enabled=False))

    assert any("force_disabled" in record.message for record in caplog.records)


def test_initialize_tracing_applies_the_policy_even_with_otel_off(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The two are unrelated: OTel spans stay local, LangSmith uploads leave the machine.

    Turning local tracing off must not leave cloud uploads running.
    """
    import os

    from app.core.tracing import initialize_tracing

    monkeypatch.setenv("LANGCHAIN_TRACING_V2", "true")
    settings = Settings(observability_tracing_enabled=False, langsmith_tracing_enabled=False)

    initialize_tracing(settings=settings)

    assert os.environ["LANGCHAIN_TRACING_V2"] == "false"


def test_the_override_actually_disables_langsmiths_own_check(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The end-to-end property: langsmith itself must report tracing off afterwards.

    Asserting on os.environ alone would not prove this. langsmith gates tracing through an
    `lru_cache`d env read, so a value read before the guard runs stays pinned for the process
    lifetime — the guard would look correct and do nothing. Here the cache is deliberately
    poisoned first, which is what a pre-startup read does.
    """
    langsmith_utils = pytest.importorskip("langsmith.utils")
    from langsmith.utils import tracing_is_enabled

    monkeypatch.setenv("LANGCHAIN_TRACING_V2", "true")
    langsmith_utils.get_env_var.cache_clear()
    assert tracing_is_enabled() is True, "precondition: langsmith should see tracing on"

    enforce_langsmith_tracing_policy(Settings(langsmith_tracing_enabled=False))

    assert tracing_is_enabled() is False


def test_masking_inputs_requires_an_explicit_client(monkeypatch: pytest.MonkeyPatch) -> None:
    """Records why "metadata only" cannot be delivered by configuration alone.

    §9.7 asks whether uploads can be limited to metadata, hashes and truncated text. The
    controls for that (`hide_inputs` / `hide_outputs` / `anonymizer`) exist only as Client
    constructor arguments — there is no environment variable for them. So the env-var route,
    which is the obvious way to switch tracing on, uploads prompts and retrieved source text
    verbatim. Enabling tracing safely therefore requires code that builds a configured Client,
    not just a flag.

    This test pins that fact so the constraint is not rediscovered by leaking a corpus.
    """
    import inspect

    from langsmith import Client

    parameters = inspect.signature(Client.__init__).parameters

    assert {"hide_inputs", "hide_outputs", "anonymizer"} <= set(parameters)

    # The default is unmasked, which is the whole point: switching tracing on without
    # constructing a Client uploads inputs and outputs as they are.
    assert parameters["hide_inputs"].default in (None, False), (
        "if langsmith ever defaults to masking, this assessment can be revisited"
    )
    assert parameters["hide_outputs"].default in (None, False)


def test_no_tracing_variable_is_committed_to_the_env_example() -> None:
    """.env.example is copied verbatim into new environments, so a truthy value there spreads."""
    from pathlib import Path

    example = Path(".env.example")
    if not example.exists():
        pytest.skip(".env.example is not available")
    text = example.read_text(encoding="utf-8")

    for name in _LANGSMITH_TRACING_ENV_VARS:
        for truthy in ("=true", "=1", "=yes", "=on"):
            assert f"{name}{truthy}" not in text.replace(" ", ""), name
