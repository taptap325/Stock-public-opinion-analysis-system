"""Shared state definition for the multi-agent stock analysis system.

This module defines the TypedDict state that flows through the LangGraph
workflow. Each agent reads from and writes to this shared state.
"""

from typing import Annotated, Any
from typing_extensions import TypedDict


def merge_dict(existing: dict, new: dict) -> dict:
    """Reducer: merge two dicts, new values overwrite existing."""
    merged = existing.copy() if existing else {}
    merged.update(new)
    return merged


def append_list(existing: list, new: list) -> list:
    """Reducer: append new items to existing list."""
    result = existing.copy() if existing else []
    result.extend(new)
    return result


class AnalysisState(TypedDict):
    """Global state shared across all agents in the analysis pipeline.

    Attributes:
        stock_code: Stock ticker/code (e.g., 'AAPL', '600519')
        stock_name: Human-readable stock name
        market: Market identifier ('us' or 'cn')

        news_data: Collected news articles from multiple sources
        market_data: Stock price/volume/fundamental data
        sentiment_result: LLM sentiment analysis output
        technical_result: Technical indicator analysis output
        risk_result: Risk assessment output
        report: Final generated analysis report

        agent_messages: Inter-agent communication log
        errors: Error messages from any agent
        current_step: Current processing step for status tracking
    """
    # Input parameters
    stock_code: str
    stock_name: str
    market: str

    # Data collection results
    news_data: Annotated[list, append_list]
    market_data: Annotated[dict, merge_dict]

    # Analysis results
    sentiment_result: Annotated[dict, merge_dict]
    technical_result: Annotated[dict, merge_dict]
    risk_result: Annotated[dict, merge_dict]

    # Final output
    report: str

    # Metadata
    agent_messages: Annotated[list, append_list]
    errors: Annotated[list, append_list]
    current_step: str
