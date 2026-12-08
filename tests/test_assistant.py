import pandas as pd
import numpy as np
from src.rag.retriever import FinancialKnowledgeRetriever
from src.utils.compliance import attach_disclaimer
from src.utils.portfolio_math import analyze_holdings, project_goal_growth
from src.workflow.graph import classify_intents


def test_intent_routing_single_and_compound():
    assert classify_intents("What is an index fund?") == ["finance_qa"]
    assert classify_intents("Compare Roth IRA vs 401k taxes") == ["tax_education"]
    compound = classify_intents("Check my portfolio allocation and Roth IRA tax rules")
    assert "portfolio_analysis" in compound
    assert "tax_education" in compound


def test_portfolio_math_diagnostics():
    dates = pd.date_range("2025-01-01", periods=100)
    rng = np.random.default_rng(42)
    prices = pd.DataFrame(
        {
            "VOO": 400 * np.cumprod(1 + rng.normal(0.0005, 0.01, 100)),
            "BND": 75 * np.cumprod(1 + rng.normal(0.0001, 0.003, 100)),
        },
        index=dates,
    )
    res = analyze_holdings({"VOO": 7500, "BND": 2500}, prices)
    assert res["total_value"] == 10000.0
    assert res["weights_pct"] == {"VOO": 75.0, "BND": 25.0}
    assert 0 < res["diversification_score"] <= 100
    assert "sharpe_ratio" in res


def test_goal_projection():
    proj = project_goal_growth(initial_amount=1000, monthly_contribution=500, years=10, risk_tolerance="moderate")
    assert proj["total_contributed"] == 61000.0
    assert proj["final_projected_balance"] > proj["total_contributed"]
    assert len(proj["yearly_schedule"]) == 10


def test_rag_metadata_filtering(tmp_path):
    retriever = FinancialKnowledgeRetriever(persist_dir=str(tmp_path / "chroma_test"))
    results = retriever.search("Roth IRA retirement", category="tax_accounts", k=2)
    assert len(results) >= 1
    assert all(r["category"] == "tax_accounts" for r in results)


def test_compliance_disclaimer_idempotency():
    once = attach_disclaimer("Index funds track benchmarks.")
    twice = attach_disclaimer(once)
    assert once.count("Educational Disclaimer:") == 1
    assert twice.count("Educational Disclaimer:") == 1