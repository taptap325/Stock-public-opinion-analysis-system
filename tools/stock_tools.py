"""Stock market data collection tools."""

import yfinance as yf
import pandas as pd
from datetime import datetime, timedelta
from typing import Optional

from config import STOCK_HISTORY_DAYS


def get_stock_history(stock_code: str, market: str = "us",
                      days: int = STOCK_HISTORY_DAYS) -> dict:
    """Fetch historical stock data using yfinance.

    Args:
        stock_code: Stock ticker (e.g., 'AAPL' for US, '600519.SS' for A-shares)
        market: 'us' or 'cn'
        days: Number of days of history to fetch

    Returns:
        Dictionary with price history and basic stats
    """
    try:
        ticker = _normalize_ticker(stock_code, market)
        stock = yf.Ticker(ticker)

        end_date = datetime.now()
        start_date = end_date - timedelta(days=days)
        hist = stock.history(start=start_date, end=end_date)

        if hist.empty:
            return {"error": f"No data found for {ticker}", "data": None}

        # Calculate basic statistics
        latest = hist.iloc[-1]
        prev_close = hist.iloc[-2]["Close"] if len(hist) > 1 else latest["Close"]
        change_pct = ((latest["Close"] - prev_close) / prev_close * 100)

        # Convert to serializable format
        history_records = []
        for date, row in hist.tail(30).iterrows():
            history_records.append({
                "date": date.strftime("%Y-%m-%d"),
                "open": round(row["Open"], 2),
                "high": round(row["High"], 2),
                "low": round(row["Low"], 2),
                "close": round(row["Close"], 2),
                "volume": int(row["Volume"]),
            })

        return {
            "ticker": ticker,
            "current_price": round(latest["Close"], 2),
            "open": round(latest["Open"], 2),
            "high": round(latest["High"], 2),
            "low": round(latest["Low"], 2),
            "volume": int(latest["Volume"]),
            "change_pct": round(change_pct, 2),
            "period_high": round(hist["High"].max(), 2),
            "period_low": round(hist["Low"].min(), 2),
            "avg_volume": int(hist["Volume"].mean()),
            "history": history_records,
            "data_start": hist.index[0].strftime("%Y-%m-%d"),
            "data_end": hist.index[-1].strftime("%Y-%m-%d"),
        }
    except Exception as e:
        return {"error": str(e), "data": None}


def get_stock_info(stock_code: str, market: str = "us") -> dict:
    """Fetch stock fundamental information.

    Returns company info, market cap, PE ratio, etc.
    """
    try:
        ticker = _normalize_ticker(stock_code, market)
        stock = yf.Ticker(ticker)
        info = stock.info

        return {
            "name": info.get("longName", info.get("shortName", stock_code)),
            "sector": info.get("sector", "N/A"),
            "industry": info.get("industry", "N/A"),
            "market_cap": info.get("marketCap", 0),
            "market_cap_readable": _format_market_cap(info.get("marketCap", 0)),
            "pe_ratio": info.get("trailingPE", None),
            "forward_pe": info.get("forwardPE", None),
            "pb_ratio": info.get("priceToBook", None),
            "dividend_yield": info.get("dividendYield", None),
            "52w_high": info.get("fiftyTwoWeekHigh", None),
            "52w_low": info.get("fiftyTwoWeekLow", None),
            "50d_avg": info.get("fiftyDayAverage", None),
            "200d_avg": info.get("twoHundredDayAverage", None),
            "beta": info.get("beta", None),
            "description": info.get("longBusinessSummary", "")[:500],
            "currency": info.get("currency", "USD"),
            "exchange": info.get("exchange", ""),
        }
    except Exception as e:
        return {"name": stock_code, "error": str(e)}


def get_realtime_quote(stock_code: str, market: str = "us") -> dict:
    """Get the latest real-time quote for a stock."""
    try:
        ticker = _normalize_ticker(stock_code, market)
        stock = yf.Ticker(ticker)
        # Fast quote via fast_info
        fi = stock.fast_info
        return {
            "ticker": ticker,
            "last_price": round(fi.last_price, 2) if fi.last_price else None,
            "market_cap": fi.market_cap if hasattr(fi, "market_cap") else None,
            "currency": fi.currency if hasattr(fi, "currency") else "USD",
        }
    except Exception as e:
        return {"ticker": stock_code, "error": str(e)}


def _normalize_ticker(stock_code: str, market: str) -> str:
    """Normalize stock code to yfinance format.

    For Chinese A-shares:
        - 6xxxxx -> xxxxxx.SS (Shanghai)
        - 0xxxxx, 3xxxxx -> xxxxxx.SZ (Shenzhen)
    """
    if market == "cn":
        code = stock_code.replace(".SS", "").replace(".SZ", "")
        if code.startswith("6"):
            return f"{code}.SS"
        else:
            return f"{code}.SZ"
    return stock_code


def _format_market_cap(cap: int) -> str:
    """Format market cap to human-readable string."""
    if not cap:
        return "N/A"
    if cap >= 1e12:
        return f"{cap / 1e12:.2f}万亿" if cap >= 1e13 else f"{cap / 1e12:.2f}T"
    if cap >= 1e9:
        return f"{cap / 1e9:.2f}B"
    if cap >= 1e8:
        return f"{cap / 1e8:.2f}亿"
    if cap >= 1e6:
        return f"{cap / 1e6:.2f}M"
    return str(cap)
