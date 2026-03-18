"""Utility helper functions."""

from datetime import datetime


def get_timestamp() -> str:
    """Get current timestamp string."""
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def truncate_text(text: str, max_length: int = 200) -> str:
    """Truncate text to max_length with ellipsis."""
    if len(text) <= max_length:
        return text
    return text[:max_length - 3] + "..."


def format_number(num: float, decimals: int = 2) -> str:
    """Format a number with commas and decimals."""
    if num is None:
        return "N/A"
    return f"{num:,.{decimals}f}"
