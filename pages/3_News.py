
import streamlit as st
from src.news import get_news
from html.parser import HTMLParser
from email.utils import parsedate_to_datetime


# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Market News",
    page_icon="📰",
    layout="wide"
)


# --------------------------------------------------
# HTML CLEANER
# --------------------------------------------------

class NewsHTMLParser(HTMLParser):

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.text_parts = []

    def handle_data(self, data):
        cleaned = data.strip()

        if cleaned:
            self.text_parts.append(cleaned)


def clean_html(raw_html):

    if not raw_html:
        return ""

    parser = NewsHTMLParser()

    try:
        parser.feed(raw_html)
        return " ".join(parser.text_parts)

    except Exception:
        return ""


# --------------------------------------------------
# DATE FORMATTER
# --------------------------------------------------

def format_date(article):

    published = article.get("published")

    if not published:
        return "Publication date unavailable"

    try:
        date = parsedate_to_datetime(published)

        return date.strftime("%d %b %Y, %I:%M %p %Z")

    except (TypeError, ValueError):
        return published


# --------------------------------------------------
# PAGE HEADER
# --------------------------------------------------

st.title("📰 Market News")

st.caption(
    "Latest stock market news from Google News RSS"
)


# --------------------------------------------------
# STOCK SEARCH
# --------------------------------------------------

with st.form("news_search"):

    stock = st.text_input(
        "Enter Stock Symbol",
        value=st.session_state.get("news_stock", "RELIANCE")
    ).strip()

    search_clicked = st.form_submit_button(
        "Search News",
        use_container_width=True
    )


if search_clicked:

    if stock:
        st.session_state.news_stock = stock.upper()
    else:
        st.warning("Please enter a stock symbol.")


if "news_stock" not in st.session_state:
    st.session_state.news_stock = "RELIANCE"


selected_stock = st.session_state.news_stock


# --------------------------------------------------
# FETCH NEWS
# --------------------------------------------------

st.subheader(f"Latest News: {selected_stock}")

with st.spinner("Fetching latest market news..."):

    feed = get_news(selected_stock)


# --------------------------------------------------
# DISPLAY NEWS
# --------------------------------------------------

if feed is None:

    st.error("Unable to fetch news. Please try again.")

elif getattr(feed, "bozo", False) and not feed.entries:

    st.error("The news feed could not be loaded.")

elif not feed.entries:

    st.info("No news articles found for this stock.")

else:

    articles = feed.entries[:10]

    st.caption(
        f"Showing {len(articles)} latest articles"
    )

    for article in articles:

        with st.container(border=True):

            # Article headline
            title = article.get(
                "title",
                "Untitled article"
            )

            st.markdown(f"### {title}")

            # Publisher
            source = article.get("source", {})

            source_name = (
                source.get("title", "News Source")
                if hasattr(source, "get")
                else "News Source"
            )

            st.caption(f"📰 {source_name}")

            # Publication date
            st.caption(
                f"📅 {format_date(article)}"
            )

            # Clean article summary
            raw_summary = article.get("summary", "")

            summary = clean_html(raw_summary)

            # Avoid displaying duplicate headline/source text
            if summary:

                summary_lower = summary.lower()

                if (
                    summary_lower != title.lower()
                    and summary_lower != source_name.lower()
                ):

                    st.write(summary[:400])

            # Read full article
            link = article.get("link")

            if link:

                st.link_button(
                    "Read Full Article ↗",
                    link
                )
