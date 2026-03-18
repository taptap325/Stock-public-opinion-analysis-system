"""News Collection Agent - Gathers financial news from multiple sources."""

from agents.state import AnalysisState
from tools.news_tools import collect_all_news


def news_agent(state: AnalysisState) -> dict:
    """Collect financial news related to the target stock.

    Fetches news from Sina Finance, EastMoney, CLS (for CN stocks)
    and Yahoo Finance (for US stocks). Returns deduplicated articles.
    """
    stock_code = state["stock_code"]
    stock_name = state.get("stock_name", "")
    market = state.get("market", "us")

    print(f"  📰 新闻采集Agent: 正在收集 {stock_code} 的相关新闻...")

    try:
        news = collect_all_news(stock_code, stock_name, market)
        msg = f"新闻采集完成: 共获取 {len(news)} 篇相关新闻"
        print(f"  📰 {msg}")
        return {
            "news_data": news,
            "agent_messages": [{"agent": "news_agent", "message": msg}],
            "current_step": "news_collected",
        }
    except Exception as e:
        error_msg = f"新闻采集出错: {str(e)}"
        print(f"  ❌ {error_msg}")
        return {
            "news_data": [],
            "errors": [error_msg],
            "agent_messages": [{"agent": "news_agent", "message": error_msg}],
            "current_step": "news_error",
        }
