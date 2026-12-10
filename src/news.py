
import feedparser
from urllib.parse import quote_plus


def get_news(stock):
    """Fetch stock-related news from Google News RSS."""

    stock = stock.strip()

    if not stock:
        return None

    query = quote_plus(f"{stock} stock")

    url = (
        "https://news.google.com/rss/search"
        f"?q={query}&hl=en-IN&gl=IN&ceid=IN:en"
    )

    try:
        feed = feedparser.parse(url)
        return feed

    except Exception as error:
        print(f"News fetching error: {error}")
        return None
