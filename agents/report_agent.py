"""Report Generation Agent - Synthesizes all analyses into a final report."""

from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage

from agents.state import AnalysisState
from config import OPENAI_API_KEY, OPENAI_BASE_URL, DEFAULT_MODEL


def report_agent(state: AnalysisState) -> dict:
    """Generate the final comprehensive stock analysis report.

    Synthesizes all results from news collection, sentiment analysis,
    technical analysis, and risk assessment into a structured Chinese
    report with investment recommendations.
    """
    stock_code = state["stock_code"]
    stock_name = state.get("stock_name", stock_code)
    market = state.get("market", "us")
    sentiment = state.get("sentiment_result", {})
    technical = state.get("technical_result", {})
    risk = state.get("risk_result", {})
    market_data = state.get("market_data", {})
    news_data = state.get("news_data", [])

    print(f"  📝 报告生成Agent: 正在生成 {stock_name} 的综合分析报告...")

    # Build comprehensive context
    info = market_data.get("info", {})
    history = market_data.get("history", {})
    indicators = technical.get("indicators", {})

    context = f"""
=== 股票综合数据汇总 ===

【基本信息】
- 股票名称: {stock_name}
- 股票代码: {stock_code}
- 市场: {"A股" if market == "cn" else "美股"}
- 行业: {info.get('sector', 'N/A')} / {info.get('industry', 'N/A')}
- 市值: {info.get('market_cap_readable', 'N/A')}
- 币种: {info.get('currency', 'N/A')}

【行情数据】
- 当前价格: {history.get('current_price', 'N/A')}
- 今日涨跌: {history.get('change_pct', 'N/A')}%
- 区间最高: {history.get('period_high', 'N/A')}
- 区间最低: {history.get('period_low', 'N/A')}
- 52周最高: {info.get('52w_high', 'N/A')}
- 52周最低: {info.get('52w_low', 'N/A')}
- PE: {info.get('pe_ratio', 'N/A')}, PB: {info.get('pb_ratio', 'N/A')}
- Beta: {info.get('beta', 'N/A')}

【技术分析】
- MA5: {indicators.get('MA5', 'N/A')}, MA10: {indicators.get('MA10', 'N/A')}, MA20: {indicators.get('MA20', 'N/A')}
- RSI: {indicators.get('RSI', 'N/A')} ({indicators.get('rsi_signal', '')})
- MACD: {indicators.get('MACD', 'N/A')}, 信号线: {indicators.get('MACD_signal', 'N/A')}
- MACD趋势: {indicators.get('macd_trend', 'N/A')}
- 布林带: 上轨{indicators.get('bollinger_upper', 'N/A')}, 中轨{indicators.get('bollinger_middle', 'N/A')}, 下轨{indicators.get('bollinger_lower', 'N/A')}
- 布林信号: {indicators.get('bollinger_signal', 'N/A')}
- 支撑位: {indicators.get('support', 'N/A')}, 阻力位: {indicators.get('resistance', 'N/A')}
- 5日涨跌: {indicators.get('price_change_5d', 'N/A')}%, 20日涨跌: {indicators.get('price_change_20d', 'N/A')}%
- 成交量: {indicators.get('volume_signal', 'N/A')} (量比: {indicators.get('volume_ratio', 'N/A')})
- 综合趋势: {indicators.get('overall_trend', 'N/A')}
- 多头得分: {indicators.get('bullish_score', 'N/A')}, 空头得分: {indicators.get('bearish_score', 'N/A')}
- 形态特征: {', '.join(technical.get('patterns', ['无']))}

【舆情分析】
- 情感评分: {sentiment.get('overall_sentiment', 'N/A')} (-100到100)
- 情感标签: {sentiment.get('sentiment_label', 'N/A')}
- 正面新闻: {sentiment.get('positive_count', 0)}条, 负面新闻: {sentiment.get('negative_count', 0)}条, 中性新闻: {sentiment.get('neutral_count', 0)}条
- 关键主题: {', '.join(sentiment.get('key_themes', ['无']))}
- 关键事件: {', '.join(sentiment.get('key_events', ['无']))}
- 市场情绪: {sentiment.get('market_mood', 'N/A')}
- 舆情摘要: {sentiment.get('summary', 'N/A')}

【风险评估】
- 风险等级: {risk.get('risk_level', 'N/A')}
- 风险评分: {risk.get('risk_score', 'N/A')}/10
- 风险摘要: {risk.get('risk_summary', 'N/A')}
- 风险因素: {_format_risk_factors(risk.get('risk_factors', []))}
- 积极因素: {_format_positive_factors(risk.get('positive_factors', []))}
- 风控建议: {'; '.join(risk.get('risk_mitigation', ['无']))}

【新闻标题摘要（最近{len(news_data)}条）】
"""
    for i, news in enumerate(news_data[:10], 1):
        context += f"{i}. [{news.get('source', '')}] {news.get('title', '')}\n"

    try:
        llm = ChatOpenAI(
            model=DEFAULT_MODEL,
            api_key=OPENAI_API_KEY,
            base_url=OPENAI_BASE_URL,
            temperature=0.5,
            max_tokens=4000,
        )

        system_prompt = """你是一位资深的股票投资分析师，擅长撰写专业的股票分析报告。

请根据提供的所有分析数据，生成一份结构化的中文股票综合分析报告。报告需要专业、客观、有深度。

报告格式要求：

# {股票名称}（{代码}）综合分析报告

> 报告日期: {当前日期}

## 一、股票概览
(基本信息、公司简介、所属行业)

## 二、市场行情分析
(当前价格、涨跌情况、成交量分析)

## 三、技术面分析
(各项技术指标解读、趋势判断、支撑阻力位分析)

## 四、舆情与消息面分析
(新闻情感分析、关键事件影响、市场情绪评估)

## 五、风险评估
(风险等级、主要风险因素、积极因素)

## 六、未来走势预测
(短期/中期走势判断，给出具体的预测价格区间)

## 七、投资建议
(明确的操作建议、仓位建议、止盈止损位建议)

## 八、综合评分

| 维度 | 评分(1-10) |
|------|-----------|
| 基本面 | x |
| 技术面 | x |
| 消息面 | x |
| 风险控制 | x |
| 综合评分 | x |

---
*免责声明: 本报告由AI系统自动生成，仅供参考，不构成投资建议。投资有风险，入市需谨慎。*

注意事项:
1. 价格区间要给出具体数字
2. 走势预测要分短期(1-2周)和中期(1-3月)
3. 投资建议要明确（买入/持有/观望/减持/卖出）
4. 分析要有逻辑支撑，不能空泛
5. 全部使用中文
"""

        response = llm.invoke([
            SystemMessage(content=system_prompt),
            HumanMessage(content=context),
        ])

        report = response.content.strip()
        msg = f"分析报告生成完成 (共{len(report)}字)"
        print(f"  📝 {msg}")

        return {
            "report": report,
            "agent_messages": [{"agent": "report_agent", "message": msg}],
            "current_step": "report_done",
        }

    except Exception as e:
        error_msg = f"报告生成出错: {str(e)}"
        print(f"  ❌ {error_msg}")
        fallback_report = _generate_fallback_report(state)
        return {
            "report": fallback_report,
            "errors": [error_msg],
            "agent_messages": [{"agent": "report_agent", "message": error_msg}],
            "current_step": "report_error",
        }


def _format_risk_factors(factors: list) -> str:
    if not factors:
        return "无"
    parts = []
    for f in factors:
        parts.append(f"{f.get('factor', '未知')}({f.get('severity', '')}): {f.get('description', '')}")
    return "; ".join(parts)


def _format_positive_factors(factors: list) -> str:
    if not factors:
        return "无"
    parts = []
    for f in factors:
        parts.append(f"{f.get('factor', '未知')}: {f.get('description', '')}")
    return "; ".join(parts)


def _generate_fallback_report(state: AnalysisState) -> str:
    """Generate a basic report without LLM when it fails."""
    stock_code = state["stock_code"]
    stock_name = state.get("stock_name", stock_code)
    market_data = state.get("market_data", {})
    history = market_data.get("history", {})
    info = market_data.get("info", {})
    sentiment = state.get("sentiment_result", {})
    technical = state.get("technical_result", {})
    risk = state.get("risk_result", {})
    indicators = technical.get("indicators", {})

    return f"""# {stock_name}（{stock_code}）综合分析报告

> 注意：LLM服务不可用，以下为基础数据汇总报告

## 一、股票概览
- 股票: {stock_name} ({stock_code})
- 行业: {info.get('sector', 'N/A')} / {info.get('industry', 'N/A')}
- 市值: {info.get('market_cap_readable', 'N/A')}

## 二、市场行情
- 当前价格: {history.get('current_price', 'N/A')}
- 涨跌幅: {history.get('change_pct', 'N/A')}%
- 区间最高: {history.get('period_high', 'N/A')}
- 区间最低: {history.get('period_low', 'N/A')}

## 三、技术指标
- 综合趋势: {indicators.get('overall_trend', 'N/A')}
- RSI: {indicators.get('RSI', 'N/A')} ({indicators.get('rsi_signal', '')})
- MACD: {indicators.get('macd_trend', 'N/A')}
- 支撑位: {indicators.get('support', 'N/A')}
- 阻力位: {indicators.get('resistance', 'N/A')}

## 四、舆情分析
- 情感评分: {sentiment.get('overall_sentiment', 'N/A')}
- 舆情摘要: {sentiment.get('summary', 'N/A')}

## 五、风险评估
- 风险等级: {risk.get('risk_level', 'N/A')}
- 风险评分: {risk.get('risk_score', 'N/A')}/10

---
*免责声明: 本报告由AI系统自动生成，仅供参考，不构成投资建议。投资有风险，入市需谨慎。*
"""
