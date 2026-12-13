import streamlit as st
import pandas as pd
import numpy as np
import yfinance as yf

from itertools import combinations
from scipy.stats import norm

# --------------------------------------------------
# PAGE CONFIG
# --------------------------------------------------

st.set_page_config(
    page_title="Pair Trading Scanner",
    layout="wide"
)

st.title("Pair Trading Scanner (PDF Methodology)")

# --------------------------------------------------
# LOAD MASTER FILE
# --------------------------------------------------

@st.cache_data
def load_master():

    df = pd.read_csv("screener_stocks.csv")

    df = df[["Instrument", "Sector"]]

    df = df.dropna()

    df["Ticker"] = df["Instrument"].astype(str) + ".NS"

    return df


master_df = load_master()

# --------------------------------------------------
# SECTOR SELECTION
# --------------------------------------------------

sector_list = sorted(
    master_df["Sector"].unique()
)

selected_sector = st.selectbox(
    "Select Sector",
    sector_list
)

# --------------------------------------------------
# GET STOCKS OF SELECTED SECTOR
# --------------------------------------------------

sector_df = master_df[
    master_df["Sector"] == selected_sector
]

stocks = sector_df["Ticker"].tolist()

st.info(
    f"{len(stocks)} stocks found in {selected_sector}"
)

# --------------------------------------------------
# DOWNLOAD DATA
# --------------------------------------------------

@st.cache_data(show_spinner=False)
def download_data(symbols):

    data = yf.download(
        symbols,
        period="2y",
        auto_adjust=True,
        progress=False,
        group_by="ticker"
    )

    return data


# --------------------------------------------------
# SCAN BUTTON
# --------------------------------------------------

if st.button("Run Scanner"):

    if len(stocks) < 2:

        st.error(
            "Sector has less than 2 stocks."
        )

        st.stop()

    with st.spinner("Downloading Yahoo Data..."):

        raw_data = download_data(stocks)

    results = []

    pairs = list(
        combinations(stocks, 2)
    )

    progress = st.progress(0)

    total_pairs = len(pairs)

    for idx, (s1, s2) in enumerate(pairs):

        try:

            p1 = raw_data[s1]["Close"]

            p2 = raw_data[s2]["Close"]

            pair_df = pd.concat(
                [p1, p2],
                axis=1
            )

            pair_df.columns = ["A", "B"]

            pair_df.dropna(
                inplace=True
            )

            if len(pair_df) < 100:
                continue

            # ----------------
            # Correlation
            # ----------------

            correlation = (
                pair_df["A"]
                .pct_change()
                .corr(
                    pair_df["B"]
                    .pct_change()
                )
            )

            # ----------------
            # Ratio
            # ----------------

            ratio = (
                pair_df["A"]
                / pair_df["B"]
            )

            mean_ratio = ratio.mean()

            std_ratio = ratio.std()

            latest_ratio = (
                ratio.iloc[-1]
            )

            # ----------------
            # Density Curve
            # ----------------

            density = norm.cdf(
                latest_ratio,
                loc=mean_ratio,
                scale=std_ratio
            )

            signal = "NO TRADE"

            trade = ""

            if (
                density >= 0.003
                and density <= 0.025
            ):

                signal = "LONG"

                trade = (
                    f"BUY {s1} | SELL {s2}"
                )

            elif (
                density >= 0.975
                and density <= 0.997
            ):

                signal = "SHORT"

                trade = (
                    f"SELL {s1} | BUY {s2}"
                )

            results.append({

                "Stock A":
                s1.replace(".NS", ""),

                "Stock B":
                s2.replace(".NS", ""),

                "Correlation":
                round(correlation, 3),

                "Latest Ratio":
                round(latest_ratio, 4),

                "Mean Ratio":
                round(mean_ratio, 4),

                "Std Dev":
                round(std_ratio, 4),

                "Density":
                round(density, 4),

                "Signal":
                signal,

                "Trade":
                trade

            })

        except Exception:
            pass

        progress.progress(
            (idx + 1) / total_pairs
        )

    result_df = pd.DataFrame(
        results
    )

    if result_df.empty:

        st.warning(
            "No valid pairs found."
        )

        st.stop()

    # --------------------------------------------------
    # TRADE SIGNALS
    # --------------------------------------------------

    trade_df = result_df[
        result_df["Signal"] != "NO TRADE"
    ]

    st.subheader(
        "Trade Opportunities"
    )

    if len(trade_df) == 0:

        st.warning(
            "No active LONG/SHORT signals."
        )

    else:

        trade_df = (
            trade_df
            .sort_values(
                "Density"
            )
        )

        st.dataframe(
            trade_df,
            use_container_width=True
        )

    # --------------------------------------------------
    # ALL PAIRS
    # --------------------------------------------------

    st.subheader(
        "All Pairs"
    )

    st.dataframe(
        result_df,
        use_container_width=True
    )

    # --------------------------------------------------
    # SUMMARY
    # --------------------------------------------------

    long_count = len(
        trade_df[
            trade_df["Signal"] == "LONG"
        ]
    )

    short_count = len(
        trade_df[
            trade_df["Signal"] == "SHORT"
        ]
    )

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Pairs Analysed",
        len(result_df)
    )

    c2.metric(
        "Long Signals",
        long_count
    )

    c3.metric(
        "Short Signals",
        short_count
    )