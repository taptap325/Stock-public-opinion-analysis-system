"""Market Data Agent - Fetches stock price, volume, and fundamental data."""

from agents.state import AnalysisState
from tools.stock_tools import get_stock_history, get_stock_info


def market_agent(state: AnalysisState) -> dict:
    """Fetch comprehensive market data for the target stock.

    Collects historical price data, real-time quotes, and fundamental
    information (PE ratio, market cap, sector, etc.).
    """
    stock_code = state["stock_code"]
    market = state.get("market", "us")

    print(f"  📊 行情数据Agent: 正在获取 {stock_code} 的市场数据...")

    try:
        # Fetch historical price data
        history = get_stock_history(stock_code, market)

        # Fetch fundamental info
        info = get_stock_info(stock_code, market)

        # Update stock name if we got it from the API
        stock_name = info.get("name", stock_code)

        market_data = {
            "history": history,
            "info": info,
            "stock_name_resolved": stock_name,
        }

        msg = (
            f"行情数据获取完成: {stock_name}, "
            f"当前价格 {history.get('current_price', 'N/A')}, "
            f"涨跌幅 {history.get('change_pct', 'N/A')}%"
        )
        print(f"  📊 {msg}")

        return {
            "market_data": market_data,
            "stock_name": stock_name,
            "agent_messages": [{"agent": "market_agent", "message": msg}],
            "current_step": "market_data_collected",
        }
    except Exception as e:
        error_msg = f"行情数据获取出错: {str(e)}"
        print(f"  ❌ {error_msg}")
        return {
            "market_data": {"error": str(e)},
            "errors": [error_msg],
            "agent_messages": [{"agent": "market_agent", "message": error_msg}],
            "current_step": "market_error",
        }
