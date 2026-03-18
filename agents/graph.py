"""LangGraph workflow orchestration for multi-agent stock analysis.

This module builds the StateGraph that coordinates all agents:

    ┌──────────┐     ┌──────────────┐
    │  START   │────▶│  data_gather │ (parallel: news + market)
    └──────────┘     └──────┬───────┘
                            │
                     ┌──────▼───────┐
                     │   analysis   │ (parallel: sentiment + technical)
                     └──────┬───────┘
                            │
                     ┌──────▼───────┐
                     │  risk_assess │
                     └──────┬───────┘
                            │
                     ┌──────▼───────┐
                     │   report     │
                     └──────┬───────┘
                            │
                     ┌──────▼───────┐
                     │     END      │
                     └──────────────┘
"""

from langgraph.graph import StateGraph, START, END

from agents.state import AnalysisState
from agents.news_agent import news_agent
from agents.market_agent import market_agent
from agents.sentiment_agent import sentiment_agent
from agents.technical_agent import technical_agent
from agents.risk_agent import risk_agent
from agents.report_agent import report_agent


def _data_gather(state: AnalysisState) -> dict:
    """Phase 1: Gather data from multiple sources in parallel.

    Runs news collection and market data fetching.
    Since LangGraph processes each node sequentially within a single node,
    we combine both calls here for simplicity.
    """
    print("\n🔄 阶段一: 数据采集")
    print("=" * 50)

    # Run news agent
    news_result = news_agent(state)

    # Run market agent
    market_result = market_agent(state)

    # Merge results
    combined = {}
    for key in news_result:
        if key in combined and isinstance(combined[key], list):
            combined[key].extend(news_result[key])
        else:
            combined[key] = news_result[key]
    for key in market_result:
        if key in combined and isinstance(combined[key], list):
            combined[key].extend(market_result[key])
        elif key in combined and isinstance(combined[key], dict):
            combined[key].update(market_result[key])
        else:
            combined[key] = market_result[key]

    return combined


def _analysis(state: AnalysisState) -> dict:
    """Phase 2: Run sentiment and technical analysis.

    Both analyses read from data collected in Phase 1.
    """
    print("\n🔄 阶段二: 智能分析")
    print("=" * 50)

    # Run sentiment analysis
    sentiment_result = sentiment_agent(state)

    # Run technical analysis
    technical_result = technical_agent(state)

    # Merge results
    combined = {}
    for key in sentiment_result:
        if key in combined and isinstance(combined[key], list):
            combined[key].extend(sentiment_result[key])
        else:
            combined[key] = sentiment_result[key]
    for key in technical_result:
        if key in combined and isinstance(combined[key], list):
            combined[key].extend(technical_result[key])
        elif key in combined and isinstance(combined[key], dict):
            combined[key].update(technical_result[key])
        else:
            combined[key] = technical_result[key]

    return combined


def _risk_assess(state: AnalysisState) -> dict:
    """Phase 3: Risk assessment based on all prior analyses."""
    print("\n🔄 阶段三: 风险评估")
    print("=" * 50)
    return risk_agent(state)


def _report(state: AnalysisState) -> dict:
    """Phase 4: Generate the final comprehensive report."""
    print("\n🔄 阶段四: 生成报告")
    print("=" * 50)
    return report_agent(state)


def build_analysis_graph() -> StateGraph:
    """Build and compile the multi-agent analysis workflow graph.

    Returns:
        Compiled LangGraph StateGraph ready for invocation.
    """
    # Create the state graph
    workflow = StateGraph(AnalysisState)

    # Add nodes (each node is a processing phase)
    workflow.add_node("data_gather", _data_gather)
    workflow.add_node("analysis", _analysis)
    workflow.add_node("risk_assess", _risk_assess)
    workflow.add_node("report", _report)

    # Define edges (sequential pipeline)
    workflow.add_edge(START, "data_gather")
    workflow.add_edge("data_gather", "analysis")
    workflow.add_edge("analysis", "risk_assess")
    workflow.add_edge("risk_assess", "report")
    workflow.add_edge("report", END)

    # Compile the graph
    app = workflow.compile()
    return app


def run_analysis(stock_code: str, market: str = "us") -> dict:
    """Run the complete stock analysis pipeline.

    Args:
        stock_code: Stock ticker/code (e.g., 'AAPL', '600519')
        market: 'us' for US stocks, 'cn' for Chinese A-shares

    Returns:
        Final state dict containing all analysis results and the report.
    """
    app = build_analysis_graph()

    initial_state = {
        "stock_code": stock_code,
        "stock_name": "",
        "market": market,
        "news_data": [],
        "market_data": {},
        "sentiment_result": {},
        "technical_result": {},
        "risk_result": {},
        "report": "",
        "agent_messages": [],
        "errors": [],
        "current_step": "initialized",
    }

    print(f"\n{'='*60}")
    print(f"  股票舆情分析系统 - 多智能体分析引擎")
    print(f"  分析目标: {stock_code} ({'A股' if market == 'cn' else '美股'})")
    print(f"{'='*60}")

    # Run the graph
    final_state = app.invoke(initial_state)

    return final_state
