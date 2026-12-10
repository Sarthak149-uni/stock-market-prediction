
import plotly.graph_objects as go
from plotly.subplots import make_subplots


def candlestick_chart(df):

    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.04,
        row_heights=[0.75, 0.25]
    )

    # Candlestick chart
    fig.add_trace(
        go.Candlestick(
            x=df.index,
            open=df["Open"],
            high=df["High"],
            low=df["Low"],
            close=df["Close"],
            name="Price"
        ),
        row=1,
        col=1
    )

    # Moving Average 50
    if "MA50" in df.columns:
        fig.add_trace(
            go.Scatter(
                x=df.index,
                y=df["MA50"],
                mode="lines",
                name="MA 50",
                line=dict(width=1.5, color="#f59e0b")
            ),
            row=1,
            col=1
        )

    # Moving Average 100
    if "MA100" in df.columns:
        fig.add_trace(
            go.Scatter(
                x=df.index,
                y=df["MA100"],
                mode="lines",
                name="MA 100",
                line=dict(width=1.5, color="#38bdf8")
            ),
            row=1,
            col=1
        )

    # Volume chart
    if "Volume" in df.columns:
        colors = [
            "#22c55e" if close >= open_price else "#ef4444"
            for open_price, close in zip(df["Open"], df["Close"])
        ]

        fig.add_trace(
            go.Bar(
                x=df.index,
                y=df["Volume"],
                marker_color=colors,
                name="Volume"
            ),
            row=2,
            col=1
        )

    fig.update_layout(
        template="plotly_dark",
        height=750,
        title="Stock Price & Technical Analysis",
        xaxis_rangeslider_visible=False,
        hovermode="x unified",
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="left",
            x=0
        ),
        margin=dict(l=20, r=20, t=80, b=20)
    )

    fig.update_yaxes(title_text="Stock Price", row=1, col=1)
    fig.update_yaxes(title_text="Volume", row=2, col=1)

    return fig

def rsi_chart(df):

    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=df.index,
            y=df["RSI"],
            mode="lines",
            name="RSI",
            line=dict(color="#38bdf8", width=1.8)
        )
    )

    # Overbought level
    fig.add_hline(
        y=70,
        line_dash="dash",
        line_color="#ef4444",
        annotation_text="Overbought (70)"
    )

    # Oversold level
    fig.add_hline(
        y=30,
        line_dash="dash",
        line_color="#22c55e",
        annotation_text="Oversold (30)"
    )

    fig.update_layout(
        template="plotly_dark",
        title="Relative Strength Index (RSI)",
        height=400,
        yaxis=dict(
            title="RSI",
            range=[0, 100]
        ),
        hovermode="x unified"
    )

    return fig
