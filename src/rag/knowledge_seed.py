from typing import Dict, List

SEED_ARTICLES: List[Dict[str, str]] = [
    {
        "id": "KB-001",
        "title": "Index Funds vs. Actively Managed Funds",
        "category": "investing_basics",
        "difficulty": "beginner",
        "source": "SEC Investor.gov - Mutual Funds & ETFs Guide",
        "content": (
            "An index fund tracks a market benchmark such as the S&P 500 by holding the same "
            "securities in matching proportions. Because index funds require minimal portfolio "
            "turnover, they charge significantly lower expense ratios (often 0.03% to 0.10%) "
            "than actively managed funds (0.50% to 1.25%+), allowing investors to keep more "
            "of their compounded returns over long horizons."
        ),
    },
    {
        "id": "KB-002",
        "title": "Asset Allocation and Diversification Principles",
        "category": "portfolio_theory",
        "difficulty": "beginner",
        "source": "FINRA Investing Basics - Asset Allocation",
        "content": (
            "Asset allocation divides an investment portfolio across distinct asset classes—such "
            "as domestic equities, international equities, fixed-income bonds, and cash equivalents. "
            "Diversification reduces unsystematic (company-specific) risk because assets respond "
            "differently to interest rate shifts, inflation, and economic cycles."
        ),
    },
    {
        "id": "KB-003",
        "title": "Understanding Sharpe Ratio and Portfolio Volatility",
        "category": "portfolio_theory",
        "difficulty": "intermediate",
        "source": "CFA Institute - Portfolio Risk Metrics",
        "content": (
            "Annualized volatility measures the standard deviation of portfolio returns. The "
            "Sharpe Ratio evaluates risk-adjusted performance by dividing excess return above the "
            "risk-free Treasury rate by portfolio volatility. A Sharpe ratio above 1.0 generally "
            "indicates strong compensation per unit of risk taken."
        ),
    },
    {
        "id": "KB-004",
        "title": "Roth IRA vs. Traditional 401(k) Tax Treatment",
        "category": "tax_accounts",
        "difficulty": "beginner",
        "source": "IRS Publication 590-A & 590-B Overview",
        "content": (
            "Traditional 401(k) and Traditional IRA contributions are typically made with pre-tax "
            "dollars, lowering taxable income today while taxing withdrawals as ordinary income in "
            "retirement. Roth IRA contributions use after-tax dollars, enabling tax-free growth "
            "and tax-free qualified withdrawals in retirement."
        ),
    },
    {
        "id": "KB-005",
        "title": "Short-Term vs. Long-Term Capital Gains Taxes",
        "category": "tax_accounts",
        "difficulty": "intermediate",
        "source": "IRS Topic No. 409 - Capital Gains and Losses",
        "content": (
            "Profits from selling investments held for one year or less are taxed as short-term "
            "capital gains at ordinary income tax brackets. Investments held for more than one year "
            "qualify for lower long-term capital gains tax rates (0%, 15%, or 20% depending on "
            "taxable income), incentivizing patient buy-and-hold investing."
        ),
    },
    {
        "id": "KB-006",
        "title": "Dollar-Cost Averaging and Compound Interest",
        "category": "goal_planning",
        "difficulty": "beginner",
        "source": "SEC Investor.gov - Saving and Investing",
        "content": (
            "Dollar-cost averaging (DCA) invests a fixed dollar amount on a regular schedule "
            "regardless of market prices, automatically purchasing more shares when prices dip "
            "and fewer when prices peak. Combined with compound returns—earning returns on prior "
            "gains—consistent contributions drive long-term goal attainment."
        ),
    },
    {
        "id": "KB-007",
        "title": "How Interest Rates and Inflation Impact Stock and Bond Prices",
        "category": "market_mechanics",
        "difficulty": "intermediate",
        "source": "Federal Reserve Educational Resources",
        "content": (
            "When central banks raise policy interest rates to curb inflation, existing fixed-rate "
            "bond prices typically fall because newly issued bonds offer higher yields. Growth "
            "stocks can also face valuation compression due to higher discount rates on future earnings."
        ),
    },
]