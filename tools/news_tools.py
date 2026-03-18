"""News collection tools for fetching financial news from multiple sources."""

import requests
from bs4 import BeautifulSoup
from datetime import datetime
from typing import Optional

from config import REQUEST_HEADERS, REQUEST_TIMEOUT, NEWS_MAX_ARTICLES


def fetch_sina_news(stock_code: str) -> list[dict]:
    """Fetch financial news from Sina Finance (新浪财经).

    Works for Chinese A-share stocks (e.g., '600519', '000001').
    """
    articles = []
    try:
        url = f"https://search.sina.com.cn/news?q={stock_code}&c=news&from=channel&ie=utf-8"
        resp = requests.get(url, headers=REQUEST_HEADERS, timeout=REQUEST_TIMEOUT)
        resp.encoding = "utf-8"
        soup = BeautifulSoup(resp.text, "lxml")

        for item in soup.select(".result .box-result")[:NEWS_MAX_ARTICLES]:
            title_tag = item.select_one("h2 a")
            summary_tag = item.select_one(".content")
            time_tag = item.select_one(".fgray_time")
            if title_tag:
                articles.append({
                    "source": "新浪财经",
                    "title": title_tag.get_text(strip=True),
                    "summary": summary_tag.get_text(strip=True) if summary_tag else "",
                    "url": title_tag.get("href", ""),
                    "time": time_tag.get_text(strip=True) if time_tag else "",
                })
    except Exception as e:
        print(f"[Sina News] Error fetching news: {e}")
    return articles


def fetch_eastmoney_news(stock_code: str, market: str = "cn") -> list[dict]:
    """Fetch financial news from EastMoney (东方财富).

    Args:
        stock_code: Stock code (e.g., '600519' for A-shares)
        market: 'cn' for Chinese stocks, 'us' for US stocks
    """
    articles = []
    try:
        if market == "cn":
            # Determine exchange prefix: 6xx -> Shanghai (1.), others -> Shenzhen (0.)
            prefix = "1" if stock_code.startswith("6") else "0"
            em_code = f"{prefix}.{stock_code}"
        else:
            em_code = stock_code

        url = (
            f"https://search.eastmoney.com/search/web"
            f"?keyword={stock_code}&type=title"
        )
        resp = requests.get(url, headers=REQUEST_HEADERS, timeout=REQUEST_TIMEOUT)
        resp.encoding = "utf-8"

        # Try API-based news fetching for A-shares
        if market == "cn":
            api_url = (
                f"https://np-listapi.eastmoney.com/comm/wap/getListInfo"
                f"?cb=&client=wap&type=1&mession=&fc={stock_code}"
                f"&pageSize={NEWS_MAX_ARTICLES}&pageIndex=1"
            )
            api_resp = requests.get(api_url, headers=REQUEST_HEADERS, timeout=REQUEST_TIMEOUT)
            data = api_resp.json()
            if data and data.get("data") and data["data"].get("list"):
                for item in data["data"]["list"][:NEWS_MAX_ARTICLES]:
                    articles.append({
                        "source": "东方财富",
                        "title": item.get("title", "").replace("<b>", "").replace("</b>", ""),
                        "summary": item.get("digest", item.get("content", ""))[:200],
                        "url": item.get("url", ""),
                        "time": item.get("showtime", item.get("date", "")),
                    })
    except Exception as e:
        print(f"[EastMoney News] Error fetching news: {e}")
    return articles


def fetch_yahoo_news(stock_code: str) -> list[dict]:
    """Fetch financial news from Yahoo Finance.

    Works best for US stocks (e.g., 'AAPL', 'GOOGL').
    """
    articles = []
    try:
        url = f"https://finance.yahoo.com/quote/{stock_code}/news/"
        resp = requests.get(url, headers=REQUEST_HEADERS, timeout=REQUEST_TIMEOUT)
        resp.encoding = "utf-8"
        soup = BeautifulSoup(resp.text, "lxml")

        for item in soup.select("section[data-testid='storyitem'] h3, .js-stream-content h3")[:NEWS_MAX_ARTICLES]:
            link = item.find_parent("a") or item.find("a")
            title = item.get_text(strip=True)
            href = ""
            if link:
                href = link.get("href", "")
                if href.startswith("/"):
                    href = f"https://finance.yahoo.com{href}"
            if title:
                articles.append({
                    "source": "Yahoo Finance",
                    "title": title,
                    "summary": "",
                    "url": href,
                    "time": "",
                })
    except Exception as e:
        print(f"[Yahoo News] Error fetching news: {e}")
    return articles


def fetch_cls_news(stock_code: str) -> list[dict]:
    """Fetch financial news from CLS (财联社) via their telegraph API."""
    articles = []
    try:
        url = (
            f"https://www.cls.cn/api/sw?app=CailianpressWeb&os=web&sv=8.4.6"
            f"&keyword={stock_code}"
        )
        resp = requests.get(url, headers=REQUEST_HEADERS, timeout=REQUEST_TIMEOUT)
        data = resp.json()
        if data.get("data") and data["data"].get("telegraph"):
            for item in data["data"]["telegraph"][:NEWS_MAX_ARTICLES]:
                articles.append({
                    "source": "财联社",
                    "title": item.get("title", item.get("content", ""))[:100],
                    "summary": item.get("content", "")[:300],
                    "url": "",
                    "time": datetime.fromtimestamp(
                        item.get("ctime", 0)
                    ).strftime("%Y-%m-%d %H:%M") if item.get("ctime") else "",
                })
    except Exception as e:
        print(f"[CLS News] Error fetching news: {e}")
    return articles


def collect_all_news(stock_code: str, stock_name: str = "",
                     market: str = "us") -> list[dict]:
    """Collect news from all available sources.

    Args:
        stock_code: Stock ticker/code
        stock_name: Stock name for search enhancement
        market: 'us' or 'cn'

    Returns:
        Combined list of news articles, deduplicated by title
    """
    all_news = []
    search_term = stock_name if stock_name else stock_code

    if market == "cn":
        all_news.extend(fetch_sina_news(search_term))
        all_news.extend(fetch_eastmoney_news(stock_code, market="cn"))
        all_news.extend(fetch_cls_news(search_term))
    else:
        all_news.extend(fetch_yahoo_news(stock_code))
        # Also try Sina for well-known US stocks
        all_news.extend(fetch_sina_news(search_term))

    # Deduplicate by title
    seen_titles = set()
    unique_news = []
    for article in all_news:
        title = article["title"].strip()
        if title and title not in seen_titles:
            seen_titles.add(title)
            unique_news.append(article)

    return unique_news[:NEWS_MAX_ARTICLES]
