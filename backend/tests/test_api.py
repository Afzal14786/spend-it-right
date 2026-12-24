"""
Module Purpose:
    End-to-end FastAPI integration tests verifying health probes, catalog &
    trend endpoints, Phase 3 validation evidence, HiGHS MILP plan generation,
    and grounded Co-Pilot pushback flows (creator explanation & live diffs).

Layer:
    Backend Verification — Automated Pytest Suite (Phase 4.5)

Key Design Decisions / Guardrails:
    1. Zero External API Quota: Disables the live Gemini client inside the
       test fixture so CI and local test runs exercise deterministic parsing,
       all 3 trained ML agents, and the HiGHS MILP solver offline in seconds.
"""

from __future__ import annotations

from collections.abc import Iterator

import pytest
from fastapi.testclient import TestClient

from backend.app.copilot.orchestrator import get_orchestrator
from backend.app.main import app


@pytest.fixture(scope="module")
def client() -> Iterator[TestClient]:
    """Provide a FastAPI TestClient running strictly offline (no Gemini calls)."""
    orchestrator = get_orchestrator()
    original_client = orchestrator.llm._client
    orchestrator.llm._client = None
    try:
        with TestClient(app) as test_client:
            yield test_client
    finally:
        orchestrator.llm._client = original_client


def test_health_endpoints(client: TestClient) -> None:
    """Both /health and /api/v1/health report all 3 ML models loaded."""
    for path in ("/health", "/api/v1/health"):
        resp = client.get(path)
        assert resp.status_code == 200
        body = resp.json()
        assert body["status"] == "ok"
        assert body["catalog_loaded"] is True
        assert body["num_creators"] > 100
        assert body["models_loaded"] == {
            "trend_scout": True,
            "influencer_intel": True,
            "campaign_auditor": True,
        }


def test_trends_and_validation_endpoints(client: TestClient) -> None:
    """Trend forecasts and Phase 3 4-check validation summary are served cleanly."""
    trends_resp = client.get("/api/v1/trends", params={"niche": "skincare_beauty"})
    assert trends_resp.status_code == 200
    trends_body = trends_resp.json()
    assert trends_body["count"] == 4
    assert all(t["niche"] == "skincare_beauty" for t in trends_body["topics"])

    bad_niche = client.get("/api/v1/trends", params={"niche": "nonexistent_niche"})
    assert bad_niche.status_code == 400

    val_resp = client.get("/api/v1/validation/summary")
    assert val_resp.status_code == 200
    val_body = val_resp.json()
    assert val_body["all_checks_passed"] is True
    assert "check4_backtest" in val_body["report"]


def test_creators_catalog_and_spotlight(client: TestClient) -> None:
    """Anonymized creator listing and individual spotlight endpoints work."""
    list_resp = client.get("/api/v1/creators", params={"niche": "tech_gadgets", "limit": 5})
    assert list_resp.status_code == 200
    data = list_resp.json()
    assert data["returned"] == 5
    first_handle = data["creators"][0]["display_handle"]
    assert all(c["is_price_simulated"] is True for c in data["creators"])

    spot_resp = client.get(f"/api/v1/creators/{first_handle}")
    assert spot_resp.status_code == 200
    spot = spot_resp.json()
    assert spot["display_handle"] == first_handle
    assert spot["intel_signal"]["pred_views_low"] <= spot["intel_signal"]["pred_views_med"]
    assert spot["intel_signal"]["pred_views_med"] <= spot["intel_signal"]["pred_views_high"]

    missing_resp = client.get("/api/v1/creators/DefinitelyNotARealCreator_999")
    assert missing_resp.status_code == 404


def test_plan_generation_and_live_pushback_flow(client: TestClient) -> None:
    """Goal -> Plan -> 'Why not Runner-Up?' -> Budget cut + avoid flagged -> Diff."""
    gen_resp = client.post(
        "/api/v1/plans/generate",
        json={
            "goal_prompt": (
                "Launch an affordable sunscreen for Indian college students "
                "with a 10 lakh budget focusing on YouTube Shorts"
            )
        },
    )
    assert gen_resp.status_code == 200
    plan = gen_resp.json()
    plan_id = plan["plan_id"]

    assert plan["summary"]["budget_inr"] == 1_000_000
    assert 0 < plan["summary"]["total_spend_inr"] <= 1_000_000
    assert plan["summary"]["is_pricing_simulated"] is True
    assert len(plan["allocations"]) >= 3
    assert len(plan["runner_ups"]) >= 1
    assert "Campaign Spending Brief" in plan["approval_brief_markdown"]

    # Cached retrieval works
    fetch_resp = client.get(f"/api/v1/plans/{plan_id}")
    assert fetch_resp.status_code == 200
    assert fetch_resp.json()["plan_id"] == plan_id

    # Pushback 1: Ask "Why not Runner-Up #1?"
    runner_up_handle = plan["runner_ups"][0]["display_handle"]
    pb1_resp = client.post(
        "/api/v1/plans/pushback",
        json={
            "plan_id": plan_id,
            "message": f"Why is {runner_up_handle} not in the plan?",
        },
    )
    assert pb1_resp.status_code == 200
    pb1 = pb1_resp.json()
    assert pb1["action"]["action_type"] == "explain_creator"
    assert pb1["creator_spotlight"]["display_handle"] == runner_up_handle
    assert pb1["creator_spotlight"]["is_in_current_plan"] is False

    # Pushback 2: Cut budget to ₹6L and avoid flagged creators
    pb2_resp = client.post(
        "/api/v1/plans/pushback",
        json={
            "plan_id": plan_id,
            "message": "Cut budget to 6 lakh and avoid flagged creators",
        },
    )
    assert pb2_resp.status_code == 200
    pb2 = pb2_resp.json()
    assert pb2["action"]["action_type"] == "reoptimize"
    updated = pb2["updated_plan"]
    assert updated is not None
    assert updated["summary"]["budget_inr"] == 600_000
    assert updated["summary"]["total_spend_inr"] <= 600_000
    assert updated["summary"]["flagged_creators_count"] == 0
    assert updated["diff_from_previous"] is not None
    assert updated["diff_from_previous"]["previous_budget_inr"] == 1_000_000
    assert updated["diff_from_previous"]["new_budget_inr"] == 600_000


def test_missing_plan_returns_404(client: TestClient) -> None:
    """Requesting an unknown plan_id returns HTTP 404."""
    resp = client.get("/api/v1/plans/plan_does_not_exist")
    assert resp.status_code == 404
