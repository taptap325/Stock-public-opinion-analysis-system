"""Technical Analysis Agent - Computes technical indicators and trend analysis."""

from agents.state import AnalysisState
from tools.analysis_tools import calculate_technical_indicators, detect_price_patterns


def technical_agent(state: AnalysisState) -> dict:
    """Perform technical analysis on stock price data.

    Reads market_data.history from state, computes technical indicators
    (MA, RSI, MACD, Bollinger Bands), detects price patterns, and
    returns structured technical analysis results.
    """
    market_data = state.get("market_data", {})
    stock_code = state["stock_code"]

    print(f"  📈 技术分析Agent: 正在对 {stock_code} 进行技术指标分析...")

    history_data = market_data.get("history", {})
    price_history = history_data.get("history", [])

    if not price_history:
        result = {
            "error": "无历史行情数据",
            "indicators": {},
            "patterns": ["无数据"],
            "summary": "未能获取历史行情数据，无法进行技术分析。",
        }
        return {
            "technical_result": result,
            "agent_messages": [{"agent": "technical_agent", "message": "无行情数据，跳过技术分析"}],
            "current_step": "technical_done",
        }

    try:
        # Calculate all technical indicators
        indicators = calculate_technical_indicators(price_history)

        # Detect price patterns
        patterns = detect_price_patterns(price_history)

        # Build summary
        summary_parts = []

        # Overall trend
        if "overall_trend" in indicators:
            summary_parts.append(f"综合趋势: {indicators['overall_trend']}")

        # Key indicators
        if "RSI" in indicators:
            summary_parts.append(f"RSI({indicators['RSI']}): {indicators.get('rsi_signal', '')}")

        if "macd_trend" in indicators:
            summary_parts.append(indicators["macd_trend"])

        if "bollinger_signal" in indicators:
            summary_parts.append(f"布林带: {indicators['bollinger_signal']}")

        if "volume_signal" in indicators:
            summary_parts.append(f"成交量: {indicators['volume_signal']}")

        if "support" in indicators and "resistance" in indicators:
            summary_parts.append(
                f"支撑位: {indicators['support']}, 阻力位: {indicators['resistance']}"
            )

        if patterns:
            summary_parts.append(f"形态特征: {', '.join(patterns)}")

        result = {
            "indicators": indicators,
            "patterns": patterns,
            "current_price": history_data.get("current_price"),
            "period_high": history_data.get("period_high"),
            "period_low": history_data.get("period_low"),
            "summary": "; ".join(summary_parts),
        }

        msg = f"技术分析完成: {indicators.get('overall_trend', '未知趋势')}"
        print(f"  📈 {msg}")

        return {
            "technical_result": result,
            "agent_messages": [{"agent": "technical_agent", "message": msg}],
            "current_step": "technical_done",
        }

    except Exception as e:
        error_msg = f"技术分析出错: {str(e)}"
        print(f"  ❌ {error_msg}")
        return {
            "technical_result": {"error": str(e), "summary": error_msg},
            "errors": [error_msg],
            "agent_messages": [{"agent": "technical_agent", "message": error_msg}],
            "current_step": "technical_error",
        }
