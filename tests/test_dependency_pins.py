"""The declared environment must be the tested one.

This exists because it was not. `requirements.txt` pinned `langsmith==0.7.37` while the
langchain family stayed unpinned, and langchain 0.3.x requires `langsmith<0.2.0` — so pip
could not resolve that pair and would install a *newer langchain* than the one the suite runs
against. The installed version was 0.1.129 the whole time. Nothing failed, because nothing
compared the two.

A passing test suite says nothing about an environment nobody can reproduce, so the pins are
checked against what is actually imported.
"""

from __future__ import annotations

from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
import re

import pytest

REQUIREMENTS = Path("requirements.txt")

# The interlocking set. langchain constrains langsmith, so a drift in any one of them is what
# produced the original defect; they are bumped together or not at all.
CRITICAL_PINS = (
    "langchain",
    "langchain-core",
    "langchain-community",
    "langchain-openai",
    "langchain-text-splitters",
    "langsmith",
    "openai",
    # httpx belongs here because openai's declared constraint (httpx<1,>=0.23.0) is looser
    # than its own code: it passes proxies= to httpx.Client, which httpx 0.28 removed. A
    # constraint check cannot catch that -- only pinning the transitive dependency can, so it
    # is treated as critical rather than left to resolution.
    "httpx",
)


def parse_pins() -> dict[str, str]:
    if not REQUIREMENTS.exists():
        pytest.skip("requirements.txt is not available")
    pins: dict[str, str] = {}
    for line in REQUIREMENTS.read_text(encoding="utf-8").splitlines():
        line = line.split("#", 1)[0].strip()
        match = re.fullmatch(r"([A-Za-z0-9._-]+)(?:\[[^\]]+\])?==([^\s;]+)", line)
        if match:
            pins[match.group(1).lower()] = match.group(2)
    return pins


def test_requirements_is_ascii_only() -> None:
    """pip decodes this file with the system locale codec.

    On a GBK system a non-ASCII comment makes the whole file unreadable to pip, so the build
    fails before any dependency is considered. Found the hard way.
    """
    if not REQUIREMENTS.exists():
        pytest.skip("requirements.txt is not available")

    raw = REQUIREMENTS.read_bytes()

    try:
        raw.decode("ascii")
    except UnicodeDecodeError as exc:
        pytest.fail(f"requirements.txt must stay ASCII-only: {exc}")


@pytest.mark.parametrize("package", CRITICAL_PINS)
def test_critical_packages_are_pinned(package: str) -> None:
    pins = parse_pins()

    assert package in pins, f"{package} must be pinned, not left to resolution"


@pytest.mark.parametrize("package", CRITICAL_PINS)
def test_the_pinned_version_is_the_installed_version(package: str) -> None:
    """The check that was missing. A pin nobody installed is not a pin."""
    pins = parse_pins()
    if package not in pins:
        pytest.fail(f"{package} is not pinned")
    try:
        installed = version(package)
    except PackageNotFoundError:
        pytest.skip(f"{package} is not installed in this environment")

    assert installed == pins[package], (
        f"{package} is pinned to {pins[package]} but {installed} is installed — "
        "the declared environment differs from the tested one"
    )


def test_an_openai_client_can_actually_be_constructed() -> None:
    """Reproduces the real failure rather than inferring it from version numbers.

    A fresh worker build installed httpx 0.28.1 -- permitted by openai's declared
    httpx<1,>=0.23.0 -- and every LLM and embedding call died with
    "Client.__init__() got an unexpected keyword argument 'proxies'", because openai 1.50.2
    passes that argument and httpx 0.28 removed it. The dev environment kept httpx 0.27.2, so
    all 573 tests stayed green while the container was completely broken.

    Version assertions alone would not have caught it: the constraint was satisfied. What
    fails is *construction*, so construction is what this asserts. No network call is made.
    """
    from openai import OpenAI

    client = OpenAI(api_key="test-key-not-used", base_url="https://example.invalid/v1")

    assert client is not None


def test_the_langchain_wrappers_can_be_constructed() -> None:
    """Same guard one layer up, since the app builds these rather than a raw OpenAI client."""
    from langchain_openai import ChatOpenAI, OpenAIEmbeddings

    chat = ChatOpenAI(api_key="test-key-not-used", base_url="https://example.invalid/v1", model="x")
    embeddings = OpenAIEmbeddings(
        api_key="test-key-not-used", base_url="https://example.invalid/v1", model="x"
    )

    assert chat is not None
    assert embeddings is not None


def test_httpx_still_accepts_the_argument_openai_passes() -> None:
    """Names the exact incompatibility, so a future httpx bump fails with a clear reason.

    Without this the next drift reappears as an opaque TypeError from inside a Celery task.
    """
    import inspect

    import httpx

    parameters = inspect.signature(httpx.Client.__init__).parameters

    assert "proxies" in parameters, (
        "httpx removed Client(proxies=...); openai 1.50.2 still passes it, so LLM and "
        "embedding calls will fail at construction. Either pin httpx<0.28 or upgrade openai "
        "to a release that stopped passing it."
    )


def test_langsmith_pin_satisfies_the_langchain_constraint() -> None:
    """Directly asserts the incompatibility that made the file unresolvable.

    Reading both pins is not enough; the constraint langchain itself declares has to be
    honoured, and only langchain knows what it is.
    """
    from importlib.metadata import requires

    pins = parse_pins()
    if "langsmith" not in pins:
        pytest.fail("langsmith is not pinned")
    try:
        declared = requires("langchain") or []
    except PackageNotFoundError:
        pytest.skip("langchain is not installed")

    constraints = [item for item in declared if item.lower().startswith("langsmith")]
    if not constraints:
        pytest.skip("this langchain version declares no langsmith constraint")

    from packaging.requirements import Requirement
    from packaging.version import Version

    pinned = Version(pins["langsmith"])
    for raw in constraints:
        requirement = Requirement(raw)
        assert requirement.specifier.contains(pinned, prereleases=True), (
            f"langsmith=={pinned} violates langchain's own constraint {requirement} — "
            "pip cannot resolve requirements.txt as written"
        )


def test_otel_release_family_is_pinned_together() -> None:
    pins = parse_pins()
    for packages in (("api", "sdk", "exporter-otlp-proto-http"),
                     ("instrumentation-celery", "instrumentation-fastapi", "instrumentation-sqlalchemy")):
        versions = {pins.get("opentelemetry-" + name) for name in packages}
        assert None not in versions and len(versions) == 1
