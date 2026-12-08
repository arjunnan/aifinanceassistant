from typing import Any, Dict
import numpy as np
import pandas as pd


def analyze_holdings(
    holdings: Dict[str, float],
    price_history: pd.DataFrame,
    risk_free_rate: float = 0.0425,
) -> Dict[str, Any]:
    """Compute portfolio allocation weights, annualized return, volatility, Sharpe ratio, and HHI concentration."""
    clean_holdings = {k.upper(): float(v) for k, v in holdings.items() if v > 0}
    total_value = sum(clean_holdings.values())
    if total_value <= 0:
        raise ValueError("Portfolio total value must be greater than zero.")

    weights = {t: val / total_value for t, val in clean_holdings.items()}
    # Herfindahl-Hirschman Index (1.0 = single-asset concentration, closer to 0 = diversified)
    hhi = sum(w ** 2 for w in weights.values())
    diversification_score = round(max(0.0, (1.0 - hhi) * 100), 1)

    metrics: Dict[str, Any] = {
        "total_value": round(total_value, 2),
        "weights_pct": {t: round(w * 100, 2) for t, w in weights.items()},
        "diversification_score": diversification_score,
        "hhi": round(hhi, 4),
    }

    available = [t for t in clean_holdings if t in price_history.columns]
    if len(available) >= 1 and len(price_history) > 10:
        sub_prices = price_history[available].dropna()
        returns = sub_prices.pct_change().dropna()
        w_vec = np.array([weights[t] for t in available])
        w_vec = w_vec / w_vec.sum()

        port_daily_ret = returns.values @ w_vec
        ann_return = float(np.mean(port_daily_ret) * 252)
        ann_vol = float(np.std(port_daily_ret, ddof=1) * np.sqrt(252))
        sharpe = (ann_return - risk_free_rate) / ann_vol if ann_vol > 0 else 0.0

        metrics.update(
            {
                "annualized_return_pct": round(ann_return * 100, 2),
                "annualized_volatility_pct": round(ann_vol * 100, 2),
                "sharpe_ratio": round(sharpe, 2),
            }
        )

    return metrics


def project_goal_growth(
    initial_amount: float,
    monthly_contribution: float,
    years: int,
    risk_tolerance: str = "moderate",
) -> Dict[str, Any]:
    """Deterministic compound growth projection across conservative, moderate, and aggressive return assumptions."""
    rate_map = {"conservative": 0.05, "moderate": 0.075, "aggressive": 0.095}
    annual_rate = rate_map.get(risk_tolerance.lower(), 0.075)
    monthly_rate = annual_rate / 12
    months = years * 12

    balances = []
    balance = float(initial_amount)
    for m in range(1, months + 1):
        balance = balance * (1 + monthly_rate) + monthly_contribution
        if m % 12 == 0:
            balances.append({"year": m // 12, "projected_balance": round(balance, 2)})

    total_contributed = initial_amount + (monthly_contribution * months)
    return {
        "assumed_annual_return_pct": round(annual_rate * 100, 2),
        "total_contributed": round(total_contributed, 2),
        "final_projected_balance": round(balance, 2),
        "total_investment_growth": round(balance - total_contributed, 2),
        "yearly_schedule": balances,
    }