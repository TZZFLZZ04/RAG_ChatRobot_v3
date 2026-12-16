"""The panel's comparison must agree with the gate that actually blocks releases.

These are duplicated constants across a Python/JavaScript boundary, so they can drift silently.
A panel showing green while CI blocks is worse than no panel comparison: it teaches the reader
to trust a number that is not the one enforced.

Asserted by parsing the JavaScript rather than by executing it, because the alternative is a
browser runtime in the test suite for two constants and a metric list.
"""

from __future__ import annotations

from pathlib import Path
import re

import pytest

from app.rag.regression_gate import (
    COMPARABILITY_KEYS,
    QUALITY_REGRESSION_TOLERANCE,
)

PANEL = Path("app/frontend/static/evaluations.js")


@pytest.fixture(scope="module")
def panel_source() -> str:
    if not PANEL.exists():
        pytest.skip(f"{PANEL} is not available")
    return PANEL.read_text(encoding="utf-8")


def test_panel_tolerance_matches_the_gate(panel_source: str) -> None:
    match = re.search(
        r"const QUALITY_REGRESSION_TOLERANCE\s*=\s*([0-9.]+)", panel_source
    )

    assert match, "panel does not declare QUALITY_REGRESSION_TOLERANCE"
    assert float(match.group(1)) == QUALITY_REGRESSION_TOLERANCE


def test_panel_comparability_keys_match_the_gate(panel_source: str) -> None:
    """A key the panel forgets is a comparison it will make that the gate would refuse."""
    match = re.search(
        r"const COMPARABILITY_KEYS\s*=\s*\[(.*?)\]", panel_source, re.DOTALL
    )

    assert match, "panel does not declare COMPARABILITY_KEYS"
    keys = set(re.findall(r'"([^"]+)"', match.group(1)))

    assert keys == set(COMPARABILITY_KEYS)


def test_panel_refuses_to_compare_before_rendering_deltas(panel_source: str) -> None:
    """Comparability must short-circuit, as it does in the gate and the CLI.

    Rendering deltas beside "these runs are not comparable" invites reading the deltas anyway.
    """
    body = panel_source[panel_source.index("function renderComparison"):]
    body = body[: body.index("\nfunction ")]

    refusal_index = body.index("拒绝比较")
    # The early return that follows the refusal, before any metric row is built.
    return_after_refusal = body.index("return;", refusal_index)
    table_index = body.index("eval-compare-table")

    assert return_after_refusal < table_index


def test_panel_treats_a_missing_metric_as_unmeasurable(panel_source: str) -> None:
    """Not as a pass. Same rule as the gate: a metric nobody computed is not evidence."""
    assert "eval-compare-unmeasurable" in panel_source
    assert "不可测" in panel_source


def test_panel_does_not_claim_a_latency_verdict(panel_source: str) -> None:
    """§8.4 sets the latency bar from the baseline's repeated runs.

    A single report cannot supply that sigma, so the panel shows the latency delta but must not
    label it a regression — that would be the unfalsifiable 20%-style judgement §8.4 replaced.
    """
    assert "isLatency" in panel_source
    assert "2σ" in panel_source


def test_panel_renders_the_config_snapshot(panel_source: str) -> None:
    """Two reports are only comparable when the config matches, so it belongs on screen (§9.6)."""
    for token in ("run_config", "experiment_label", "labels=", "backend="):
        assert token in panel_source, token


def test_evaluations_page_exposes_the_comparison_control() -> None:
    from fastapi.testclient import TestClient

    from app.main import create_app

    client = TestClient(create_app())
    page = client.get("/evaluations").text

    assert 'id="evalCompareSelect"' in page
    assert 'id="evalCompareResult"' in page


def test_comparison_styles_are_defined() -> None:
    """An undefined class renders as unstyled text, so a regression would not stand out."""
    css = Path("app/frontend/static/app.css").read_text(encoding="utf-8")

    for selector in (
        ".eval-compare-result",
        ".eval-compare-table",
        ".eval-compare-row",
        ".eval-compare-regressed",
        ".eval-compare-improved",
        ".eval-compare-unmeasurable",
    ):
        assert selector in css, selector


def test_panel_uses_all_gated_metrics_and_directions(panel_source):
    from app.rag.regression_gate import QUALITY_GATES, LATENCY_GATES

    for gate in (*QUALITY_GATES, *LATENCY_GATES):
        row = next(line for line in panel_source.splitlines() if f'"{gate.name}"]' in line)
        assert row.endswith(f"{str(gate.higher_is_better).lower()}],")
    assert "Number.isFinite" in panel_source
    assert "unmeasurable +=" in panel_source
