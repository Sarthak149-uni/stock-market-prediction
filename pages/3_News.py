import streamlit as st

from src.news import get_news

st.set_page_config(
    page_title="Market News",
    page_icon="📰",
    layout="wide"
)

st.title("📰 Market News")
st.caption("Latest stock market news from Google News RSS")

# Stock search
with st.form("news_search"):
    stock = st.text_input(
        "Enter Stock Symbol",
        value="RELIANCE"
    ).strip()

    search_clicked = st.form_submit_button(
        "Search News",
        use_container_width=True
    )

if search_clicked or "news_stock" not in st.session_state:
    st.session_state.news_stock = stock or "RELIANCE"

selected_stock = st.session_state.news_stock

st.subheader(f"Latest News: {selected_stock.upper()}")

with st.spinner("Fetching latest market news..."):

    feed = get_news(selected_stock)

if feed is None:
    st.error("Unable to fetch news. Please try again.")

elif getattr(feed, "bozo", False) and not feed.entries:
    st.error("The news feed could not be loaded.")

elif not feed.entries:
    st.info("No news articles found for this stock.")

else:
    st.caption(f"Showing {min(len(feed.entries), 10)} latest articles")

    for article in feed.entries[:10]:

        with st.container(border=True):

            # Article headline
            st.markdown(f"### {article.get('title', 'Untitled article')}")

            # Publisher
            source = article.get("source", {})
            source_name = source.get("title", "News Source")

            st.caption(f"📰 {source_name}")

            # Publication date
            published = article.get(
                "published",
                "Publication date unavailable"
            )

            st.caption(f"📅 {published}")

            # Article summary
            summary = article.get("summary", "")

            if summary:
                st.write(summary)

            # Article link
            link = article.get("link")

            if link:
                st.link_button(
                    "Read Full Article ↗",
                    link
                )
