import streamlit as st
import pandas as pd
import numpy as np
import yfinance as yf

from scipy.stats import norm
import plotly.graph_objects as go

st.set_page_config(
    page_title="Pair Trading - PDF Method",
    layout="wide"
)

st.title("Pair Trading Screener (PDF Methodology)")

# ---------------------------
# Inputs
# ---------------------------

ticker1 = st.text_input(
    "Stock A",
    "AXISBANK.NS"
)

ticker2 = st.text_input(
    "Stock B",
    "ICICIBANK.NS"
)

lookback = st.selectbox(
    "Period",
    ["1y","2y","3y"],
    index=1
)

# ---------------------------
# Download
# ---------------------------

@st.cache_data
def get_data(t1, t2, period):

    data = yf.download(
        [t1, t2],
        period=period,
        auto_adjust=True,
        progress=False
    )

    data = data["Close"]

    return data.dropna()


if st.button("Analyze Pair"):

    df = get_data(
        ticker1,
        ticker2,
        lookback
    )

    if len(df) < 50:
        st.error("Insufficient data")
        st.stop()

    p1 = df.iloc[:,0]
    p2 = df.iloc[:,1]

    # ---------------------------
    # Correlations
    # ---------------------------

    ret1 = p1.pct_change().dropna()
    ret2 = p2.pct_change().dropna()

    close_corr = p1.corr(p2)
    return_corr = ret1.corr(ret2)

    # ---------------------------
    # Variables
    # ---------------------------

    spread = p1 - p2

    differential = p1 - p2

    ratio = p1 / p2

    # ---------------------------
    # Statistics
    # ---------------------------

    mean_ratio = ratio.mean()

    median_ratio = ratio.median()

    mode_ratio = ratio.mode()

    mode_ratio = (
        mode_ratio.iloc[0]
        if len(mode_ratio)
        else np.nan
    )

    std_ratio = ratio.std()

    abs_dev = np.mean(
        np.abs(
            ratio - mean_ratio
        )
    )

    # ---------------------------
    # SD Table
    # ---------------------------

    sd_table = pd.DataFrame({
        "Level":[
            "+3 SD",
            "+2 SD",
            "+1 SD",
            "Mean",
            "-1 SD",
            "-2 SD",
            "-3 SD"
        ],
        "Value":[
            mean_ratio + 3*std_ratio,
            mean_ratio + 2*std_ratio,
            mean_ratio + 1*std_ratio,
            mean_ratio,
            mean_ratio - 1*std_ratio,
            mean_ratio - 2*std_ratio,
            mean_ratio - 3*std_ratio,
        ]
    })

    # ---------------------------
    # Density Curve
    # ---------------------------

    latest_ratio = ratio.iloc[-1]

    density = norm.cdf(
        latest_ratio,
        loc=mean_ratio,
        scale=std_ratio
    )

    # ---------------------------
    # Trade Signal
    # ---------------------------

    signal = "NO TRADE"

    action = ""

    if 0.003 <= density <= 0.025:

        signal = "LONG PAIR"

        action = (
            f"BUY {ticker1} "
            f"& SELL {ticker2}"
        )

    elif 0.975 <= density <= 0.997:

        signal = "SHORT PAIR"

        action = (
            f"SELL {ticker1} "
            f"& BUY {ticker2}"
        )

    # ---------------------------
    # Summary
    # ---------------------------

    c1,c2,c3,c4 = st.columns(4)

    c1.metric(
        "Close Correlation",
        round(close_corr,3)
    )

    c2.metric(
        "Return Correlation",
        round(return_corr,3)
    )

    c3.metric(
        "Latest Ratio",
        round(latest_ratio,3)
    )

    c4.metric(
        "Density Curve",
        round(density,4)
    )

    st.subheader("Signal")

    st.success(signal)

    if action:
        st.info(action)

    # ---------------------------
    # Statistics
    # ---------------------------

    stats_df = pd.DataFrame({
        "Metric":[
            "Mean",
            "Median",
            "Mode",
            "Std Dev",
            "Absolute Deviation"
        ],
        "Value":[
            mean_ratio,
            median_ratio,
            mode_ratio,
            std_ratio,
            abs_dev
        ]
    })

    st.subheader("Ratio Statistics")

    st.dataframe(
        stats_df,
        use_container_width=True
    )

    st.subheader(
        "Standard Deviation Table"
    )

    st.dataframe(
        sd_table,
        use_container_width=True
    )

    # ---------------------------
    # Ratio Chart
    # ---------------------------

    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=ratio.index,
            y=ratio,
            name="Ratio"
        )
    )

    fig.add_hline(
        y=mean_ratio,
        line_dash="dash",
        annotation_text="Mean"
    )

    fig.add_hline(
        y=mean_ratio + 2*std_ratio,
        line_color="red",
        annotation_text="+2 SD"
    )

    fig.add_hline(
        y=mean_ratio - 2*std_ratio,
        line_color="green",
        annotation_text="-2 SD"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    # ---------------------------
    # Latest Data
    # ---------------------------

    output = pd.DataFrame({
        "Price A":p1,
        "Price B":p2,
        "Spread":spread,
        "Differential":differential,
        "Ratio":ratio
    })

    st.subheader("Pair Data")

    st.dataframe(
        output.tail(50),
        use_container_width=True
    )