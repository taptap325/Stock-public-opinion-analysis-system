"""Risk Assessment Agent - Evaluates investment risks using LLM."""

import json
from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage

from agents.state import AnalysisState
from config import OPENAI_API_KEY, OPENAI_BASE_URL, DEFAULT_MODEL


def risk_agent(state: AnalysisState) -> dict:
    """Assess investment risk by synthesizing sentiment and technical analysis.

    Reads sentiment_result and technical_result from state, uses LLM to
    evaluate risks, and returns risk assessment with risk level, factors,
    and mitigation suggestions.
    """
    stock_code = state["stock_code"]
    stock_name = state.get("stock_name", stock_code)
    sentiment = state.get("sentiment_result", {})
    technical = state.get("technical_result", {})
    market_data = state.get("market_data", {})

    print(f"  ⚠️  风险评估Agent: 正在评估 {stock_name} 的投资风险...")

    # Prepare context for LLM
    info = market_data.get("info", {})
    history = market_data.get("history", {})

    context = f"""
## 股票基本信息
- 股票: {stock_name} ({stock_code})
- 行业: {info.get('sector', 'N/A')} / {info.get('industry', 'N/A')}
- 市值: {info.get('market_cap_readable', 'N/A')}
- PE: {info.get('pe_ratio', 'N/A')}, PB: {info.get('pb_ratio', 'N/A')}
- Beta: {info.get('beta', 'N/A')}
- 当前价格: {history.get('current_price', 'N/A')}
- 近期涨跌幅: {history.get('change_pct', 'N/A')}%

## 舆情分析结果
- 情感评分: {sentiment.get('overall_sentiment', 'N/A')} (-100到100)
- 情感标签: {sentiment.get('sentiment_label', 'N/A')}
- 舆情摘要: {sentiment.get('summary', 'N/A')}
- 关键主题: {', '.join(sentiment.get('key_themes', ['无']))}

## 技术分析结果
- 技术摘要: {technical.get('summary', 'N/A')}
- 综合趋势: {technical.get('indicators', {}).get('overall_trend', 'N/A')}
- 支撑位: {technical.get('indicators', {}).get('support', 'N/A')}
- 阻力位: {technical.get('indicators', {}).get('resistance', 'N/A')}
- RSI: {technical.get('indicators', {}).get('RSI', 'N/A')}
- 形态特征: {', '.join(technical.get('patterns', ['无']))}
"""

    try:
        llm = ChatOpenAI(
            model=DEFAULT_MODEL,
            api_key=OPENAI_API_KEY,
            base_url=OPENAI_BASE_URL,
            temperature=0.3,
        )

        system_prompt = """你是一位专业的投资风险分析师。请根据提供的舆情分析和技术分析数据，对该股票进行全面的风险评估。

请严格按照以下JSON格式输出（不要输出其他内容）：
{
    "risk_level": "<低风险/中低风险/中等风险/中高风险/高风险>",
    "risk_score": <1-10的整数，1最低风险，10最高风险>,
    "risk_factors": [
        {"factor": "<风险因素名称>", "severity": "<高/中/低>", "description": "<简短描述>"},
        ...
    ],
    "positive_factors": [
        {"factor": "<积极因素名称>", "description": "<简短描述>"},
        ...
    ],
    "risk_summary": "<150字以内的风险评估总结>",
    "risk_mitigation": ["<风险应对建议1>", "<风险应对建议2>", ...]
}"""

        response = llm.invoke([
            SystemMessage(content=system_prompt),
            HumanMessage(content=context),
        ])

        content = response.content.strip()
        if content.startswith("```"):
            content = content.split("\n", 1)[1].rsplit("```", 1)[0].strip()

        result = json.loads(content)
        msg = f"风险评估完成: {result.get('risk_level', '未知')} (评分: {result.get('risk_score', 'N/A')}/10)"
        print(f"  ⚠️  {msg}")

        return {
            "risk_result": result,
            "agent_messages": [{"agent": "risk_agent", "message": msg}],
            "current_step": "risk_done",
        }

    except json.JSONDecodeError as e:
        result = {
            "risk_level": "评估异常",
            "risk_score": 5,
            "risk_summary": f"风险评估结果解析失败: {e}",
            "risk_factors": [],
        }
        return {
            "risk_result": result,
            "errors": [f"风险评估JSON解析失败: {e}"],
            "agent_messages": [{"agent": "risk_agent", "message": f"解析失败: {e}"}],
            "current_step": "risk_error",
        }
    except Exception as e:
        error_msg = f"风险评估出错: {str(e)}"
        print(f"  ❌ {error_msg}")
        return {
            "risk_result": {"error": str(e), "risk_summary": error_msg},
            "errors": [error_msg],
            "agent_messages": [{"agent": "risk_agent", "message": error_msg}],
            "current_step": "risk_error",
        }
