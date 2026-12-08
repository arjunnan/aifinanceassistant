import logging
from datetime import datetime, timezone
from typing import Any, Dict, List
import pandas as pd
import yfinance as yf
from cachetools import TTLCache
from src.core.config import CONFIG

logger = logging.getLogger(__name__)

_TTL = CONFIG["market_data"].get("cache_ttl_seconds", 300)
_QUOTE_CACHE: TTLCache = TTLCache(maxsize=256, ttl=_TTL)
_HISTORY_CACHE: TTLCache = TTLCache(maxsize=64, ttl=_TTL)


class MarketDataClient:
    """Wrapper around yFinance with TTL caching and graceful degradation."""

    @staticmethod
    def get_quote(ticker: str) -> Dict[str, Any]:
        symbol = ticker.strip().upper()
        if symbol in _QUOTE_CACHE:
            return _QUOTE_CACHE[symbol]

        try:
            tk = yf.Ticker(symbol)
            info = tk.fast_info
            hist = tk.history(period="5d")
            if hist.empty:
                raise ValueError(f"No pricing data found for {symbol}")

            current_price = float(hist["Close"].iloc[-1])
            prev_close = float(hist["Close"].iloc[-2]) if len(hist) > 1 else current_price
            change_pct = ((current_price - prev_close) / prev_close) * 100 if prev_close else 0.0

            payload = {
                "ticker": symbol,
                "price": round(current_price, 2),
                "change_pct": round(change_pct, 2),
                "currency": getattr(info, "currency", "USD"),
                "market_cap": getattr(info, "market_cap", None),
                "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
                "status": "live",
            }
            _QUOTE_CACHE[symbol] = payload
            return payload
        except Exception as exc:
            logger.warning("Market API fallback triggered for %s: %s", symbol, exc)
            return {
                "ticker": symbol,
                "price": None,
                "change_pct": None,
                "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
                "status": "unavailable",
                "error": f"Live quote temporarily unavailable for {symbol}.",
            }

    @staticmethod
    def get_historical_closes(tickers: List[str], period: str = "1y") -> pd.DataFrame:
        clean = sorted({t.strip().upper() for t in tickers if t.strip()})
        cache_key = f"{','.join(clean)}:{period}"
        if cache_key in _HISTORY_CACHE:
            return _HISTORY_CACHE[cache_key]

        try:
            raw = yf.download(clean, period=period, progress=False, auto_adjust=True)
            if raw.empty:
                return pd.DataFrame()
            closes = raw["Close"] if "Close" in raw else raw
            if isinstance(closes, pd.Series):
                closes = closes.to_frame(name=clean[0])
            _HISTORY_CACHE[cache_key] = closes
            return closes
        except Exception as exc:
            logger.error("Failed downloading historical closes: %s", exc)
            return pd.DataFrame()

    @staticmethod
    def get_recent_news(ticker: str = "SPY", limit: int = 5) -> List[Dict[str, str]]:
        try:
            tk = yf.Ticker(ticker.upper())
            items = tk.news or []
            parsed = []
            for item in items[:limit]:
                content = item.get("content", item)
                parsed.append(
                    {
                        "title": content.get("title", "Market Update"),
                        "publisher": content.get("provider", {}).get("displayName", "Financial Wire")
                        if isinstance(content.get("provider"), dict)
                        else item.get("publisher", "Financial Wire"),
                        "summary": content.get("summary", ""),
                    }
                )
            return parsed
        except Exception as exc:
            logger.warning("News fetch fallback for %s: %s", ticker, exc)
            return []