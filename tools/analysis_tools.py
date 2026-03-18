"""Technical analysis calculation tools."""

import pandas as pd
import numpy as np
from typing import Optional


def calculate_technical_indicators(history: list[dict]) -> dict:
    """Calculate technical indicators from price history.

    Args:
        history: List of OHLCV dicts with keys: date, open, high, low, close, volume

    Returns:
        Dictionary of technical indicator results and signals
    """
    if not history or len(history) < 5:
        return {"error": "Insufficient data for technical analysis"}

    df = pd.DataFrame(history)
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").reset_index(drop=True)
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    indicators = {}

    # --- Moving Averages ---
    for period in [5, 10, 20]:
        if len(close) >= period:
            ma = close.rolling(window=period).mean()
            indicators[f"MA{period}"] = round(ma.iloc[-1], 2)

    # Current price vs MAs
    current = close.iloc[-1]
    ma_signals = []
    for period in [5, 10, 20]:
        key = f"MA{period}"
        if key in indicators:
            if current > indicators[key]:
                ma_signals.append(f"价格在{key}上方（多头）")
            else:
                ma_signals.append(f"价格在{key}下方（空头）")
    indicators["ma_signals"] = ma_signals

    # --- RSI (Relative Strength Index) ---
    if len(close) >= 14:
        delta = close.diff()
        gain = delta.where(delta > 0, 0.0)
        loss = (-delta.where(delta < 0, 0.0))
        avg_gain = gain.rolling(window=14).mean()
        avg_loss = loss.rolling(window=14).mean()
        rs = avg_gain / avg_loss.replace(0, np.nan)
        rsi = 100 - (100 / (1 + rs))
        rsi_val = round(rsi.iloc[-1], 2)
        indicators["RSI"] = rsi_val
        if rsi_val > 70:
            indicators["rsi_signal"] = "超买区域（可能回调）"
        elif rsi_val < 30:
            indicators["rsi_signal"] = "超卖区域（可能反弹）"
        else:
            indicators["rsi_signal"] = "中性区域"

    # --- MACD ---
    if len(close) >= 26:
        ema12 = close.ewm(span=12, adjust=False).mean()
        ema26 = close.ewm(span=26, adjust=False).mean()
        macd_line = ema12 - ema26
        signal_line = macd_line.ewm(span=9, adjust=False).mean()
        macd_hist = macd_line - signal_line

        indicators["MACD"] = round(macd_line.iloc[-1], 4)
        indicators["MACD_signal"] = round(signal_line.iloc[-1], 4)
        indicators["MACD_hist"] = round(macd_hist.iloc[-1], 4)

        if macd_line.iloc[-1] > signal_line.iloc[-1]:
            indicators["macd_trend"] = "MACD金叉（看多信号）"
        else:
            indicators["macd_trend"] = "MACD死叉（看空信号）"

    # --- Bollinger Bands ---
    if len(close) >= 20:
        ma20 = close.rolling(window=20).mean()
        std20 = close.rolling(window=20).std()
        upper = ma20 + 2 * std20
        lower = ma20 - 2 * std20

        indicators["bollinger_upper"] = round(upper.iloc[-1], 2)
        indicators["bollinger_middle"] = round(ma20.iloc[-1], 2)
        indicators["bollinger_lower"] = round(lower.iloc[-1], 2)

        if current > upper.iloc[-1]:
            indicators["bollinger_signal"] = "价格突破上轨（超买/强势突破）"
        elif current < lower.iloc[-1]:
            indicators["bollinger_signal"] = "价格跌破下轨（超卖/弱势破位）"
        else:
            indicators["bollinger_signal"] = "价格在布林带内运行"

    # --- Volume Analysis ---
    if len(volume) >= 5:
        avg_vol_5 = volume.tail(5).mean()
        avg_vol_20 = volume.tail(min(20, len(volume))).mean()
        indicators["avg_volume_5d"] = int(avg_vol_5)
        indicators["avg_volume_20d"] = int(avg_vol_20)
        vol_ratio = avg_vol_5 / avg_vol_20 if avg_vol_20 > 0 else 1
        indicators["volume_ratio"] = round(vol_ratio, 2)
        if vol_ratio > 1.5:
            indicators["volume_signal"] = "近期成交量显著放大"
        elif vol_ratio < 0.7:
            indicators["volume_signal"] = "近期成交量明显萎缩"
        else:
            indicators["volume_signal"] = "成交量正常"

    # --- Support & Resistance ---
    if len(df) >= 10:
        recent = df.tail(20)
        indicators["support"] = round(recent["low"].min(), 2)
        indicators["resistance"] = round(recent["high"].max(), 2)

    # --- Price Change Statistics ---
    if len(close) >= 5:
        indicators["price_change_5d"] = round(
            (close.iloc[-1] / close.iloc[-5] - 1) * 100, 2
        )
    if len(close) >= 20:
        indicators["price_change_20d"] = round(
            (close.iloc[-1] / close.iloc[-20] - 1) * 100, 2
        )

    # --- Overall Trend Assessment ---
    bullish_count = 0
    bearish_count = 0

    if indicators.get("RSI", 50) > 50:
        bullish_count += 1
    else:
        bearish_count += 1

    if "MACD" in indicators and indicators["MACD"] > indicators.get("MACD_signal", 0):
        bullish_count += 1
    else:
        bearish_count += 1

    for period in [5, 10, 20]:
        key = f"MA{period}"
        if key in indicators and current > indicators[key]:
            bullish_count += 1
        else:
            bearish_count += 1

    total = bullish_count + bearish_count
    indicators["bullish_score"] = bullish_count
    indicators["bearish_score"] = bearish_count
    if bullish_count > bearish_count:
        indicators["overall_trend"] = "偏多（技术面看多信号较强）"
    elif bearish_count > bullish_count:
        indicators["overall_trend"] = "偏空（技术面看空信号较强）"
    else:
        indicators["overall_trend"] = "中性（多空信号均衡）"

    return indicators


def detect_price_patterns(history: list[dict]) -> list[str]:
    """Detect simple price patterns from recent data."""
    if not history or len(history) < 10:
        return ["数据不足，无法识别形态"]

    df = pd.DataFrame(history)
    close = df["close"].values
    patterns = []

    # Consecutive up/down days
    consecutive_up = 0
    consecutive_down = 0
    for i in range(len(close) - 1, 0, -1):
        if close[i] > close[i - 1]:
            if consecutive_down > 0:
                break
            consecutive_up += 1
        elif close[i] < close[i - 1]:
            if consecutive_up > 0:
                break
            consecutive_down += 1
        else:
            break

    if consecutive_up >= 3:
        patterns.append(f"连续{consecutive_up}日上涨")
    if consecutive_down >= 3:
        patterns.append(f"连续{consecutive_down}日下跌")

    # New high/low detection
    if len(close) >= 20:
        recent_max = max(close[-20:])
        recent_min = min(close[-20:])
        if close[-1] >= recent_max * 0.99:
            patterns.append("接近20日新高")
        if close[-1] <= recent_min * 1.01:
            patterns.append("接近20日新低")

    # Volatility check
    if len(close) >= 10:
        returns = pd.Series(close).pct_change().dropna()
        volatility = returns.std() * 100
        if volatility > 3:
            patterns.append(f"高波动率（日波动{volatility:.1f}%）")
        elif volatility < 1:
            patterns.append(f"低波动率（日波动{volatility:.1f}%）")

    if not patterns:
        patterns.append("无明显形态特征")

    return patterns
