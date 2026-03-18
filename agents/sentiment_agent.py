"""Sentiment Analysis Agent - Analyzes news sentiment using LLM."""

import json
from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage

from agents.state import AnalysisState
from config import OPENAI_API_KEY, OPENAI_BASE_URL, DEFAULT_MODEL


def sentiment_agent(state: AnalysisState) -> dict:
    """Analyze sentiment of collected news using LLM.

    Reads news_data from state, sends to LLM for sentiment analysis,
    and returns structured sentiment results including:
    - Overall sentiment score (-100 to +100)
    - Sentiment distribution (positive/neutral/negative counts)
    - Key themes and events
    - Market mood assessment
    """
    news_data = state.get("news_data", [])
    stock_code = state["stock_code"]
    stock_name = state.get("stock_name", stock_code)

    print(f"  🧠 舆情分析Agent: 正在分析 {len(news_data)} 条新闻的情感倾向...")

    if not news_data:
        result = {
            "overall_sentiment": 0,
            "sentiment_label": "中性（无新闻数据）",
            "positive_count": 0,
            "negative_count": 0,
            "neutral_count": 0,
            "key_themes": ["暂无新闻数据"],
            "summary": "未能获取到相关新闻，无法进行舆情分析。",
        }
        return {
            "sentiment_result": result,
            "agent_messages": [{"agent": "sentiment_agent", "message": "无新闻数据，跳过舆情分析"}],
            "current_step": "sentiment_done",
        }

    # Prepare news text for LLM
    news_text = ""
    for i, article in enumerate(news_data[:15], 1):
        news_text += (
            f"\n{i}. [{article.get('source', '')}] {article.get('title', '')}\n"
            f"   摘要: {article.get('summary', '无')[:150]}\n"
            f"   时间: {article.get('time', '未知')}\n"
        )

    try:
        llm = ChatOpenAI(
            model=DEFAULT_MODEL,
            api_key=OPENAI_API_KEY,
            base_url=OPENAI_BASE_URL,
            temperature=0.3,
        )

        system_prompt = """你是一位专业的金融舆情分析师。请分析以下关于某只股票的新闻，给出结构化的舆情分析结果。

请严格按照以下JSON格式输出（不要输出其他内容）：
{
    "overall_sentiment": <-100到100的整数，-100极度负面，0中性，100极度正面>,
    "sentiment_label": "<极度负面/负面/偏负面/中性/偏正面/正面/极度正面>",
    "positive_count": <正面新闻数量>,
    "negative_count": <负面新闻数量>,
    "neutral_count": <中性新闻数量>,
    "key_themes": ["<关键主题1>", "<关键主题2>", ...],
    "key_events": ["<重要事件1>", "<重要事件2>", ...],
    "market_mood": "<对市场情绪的简短描述>",
    "summary": "<200字以内的舆情分析总结>"
}"""

        human_msg = f"股票: {stock_name} ({stock_code})\n\n以下是最近的相关新闻:\n{news_text}"

        response = llm.invoke([
            SystemMessage(content=system_prompt),
            HumanMessage(content=human_msg),
        ])

        # Parse JSON response
        content = response.content.strip()
        # Handle markdown code blocks
        if content.startswith("```"):
            content = content.split("\n", 1)[1].rsplit("```", 1)[0].strip()

        result = json.loads(content)
        msg = f"舆情分析完成: 情感评分 {result.get('overall_sentiment', 0)}, {result.get('sentiment_label', '未知')}"
        print(f"  🧠 {msg}")

        return {
            "sentiment_result": result,
            "agent_messages": [{"agent": "sentiment_agent", "message": msg}],
            "current_step": "sentiment_done",
        }

    except json.JSONDecodeError as e:
        # If JSON parsing fails, create a basic result
        result = {
            "overall_sentiment": 0,
            "sentiment_label": "分析异常",
            "summary": f"LLM返回格式异常，原始回复: {response.content[:300] if 'response' in dir() else 'N/A'}",
            "key_themes": [],
            "error": str(e),
        }
        return {
            "sentiment_result": result,
            "errors": [f"舆情分析JSON解析失败: {e}"],
            "agent_messages": [{"agent": "sentiment_agent", "message": f"JSON解析失败: {e}"}],
            "current_step": "sentiment_error",
        }
    except Exception as e:
        error_msg = f"舆情分析出错: {str(e)}"
        print(f"  ❌ {error_msg}")
        return {
            "sentiment_result": {"error": str(e), "summary": error_msg},
            "errors": [error_msg],
            "agent_messages": [{"agent": "sentiment_agent", "message": error_msg}],
            "current_step": "sentiment_error",
        }
