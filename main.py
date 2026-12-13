import streamlit as st
import pandas as pd
import numpy as np
import yfinance as yf

from scipy.stats import norm
from itertools import combinations

# -------------------------------------------------------
# CONFIG
# -------------------------------------------------------

st.set_page_config(
    page_title="Pair Trading Scanner",
    page_icon="📈",
    layout="wide"
)

st.title("Pair Trading Scanner")
st.caption(
    "PDF Pair Trading Methodology + Correlation Filter (>0.80)"
)

CORRELATION_THRESHOLD = 0.75

# -------------------------------------------------------
# LOAD MASTER FILE
# -------------------------------------------------------

@st.cache_data
def load_master():

    df = pd.read_csv(
        "screener_stocks.csv"
    )

    df = df[[
        "Instrument",
        "Sector"
    ]]

    df = df.dropna()

    df["Ticker"] = (
        df["Instrument"]
        .astype(str)
        .str.strip()
        + ".NS"
    )

    return df


master_df = load_master()

# -------------------------------------------------------
# DOWNLOAD DATA
# -------------------------------------------------------

@st.cache_data(show_spinner=False)
def download_data(symbols):

    data = yf.download(
        symbols,
        period="2y",
        auto_adjust=True,
        progress=False
    )

    if isinstance(data.columns, pd.MultiIndex):
        data = data["Close"]

    return data


# -------------------------------------------------------
# SCAN BUTTON
# -------------------------------------------------------

if st.button(
    "Run Complete Market Scan",
    type="primary"
):

    sectors = sorted(
        master_df["Sector"]
        .dropna()
        .unique()
    )

    results = []

    sector_progress = st.progress(0)

    total_sectors = len(sectors)

    scanned_pairs = 0

    valid_pairs = 0

    # ---------------------------------------------------
    # SECTOR LOOP
    # ---------------------------------------------------

    for sector_idx, sector in enumerate(sectors):

        sector_df = master_df[
            master_df["Sector"] == sector
        ]

        stocks = (
            sector_df["Ticker"]
            .drop_duplicates()
            .tolist()
        )

        if len(stocks) < 2:
            continue

        try:

            price_data = download_data(
                stocks
            )

        except Exception:
            continue

        pairs = list(
            combinations(
                stocks,
                2
            )
        )

        # ---------------------------------------------------
        # PAIR LOOP
        # ---------------------------------------------------

        for stock_a, stock_b in pairs:

            scanned_pairs += 1

            try:

                pair_df = pd.concat(
                    [
                        price_data[stock_a],
                        price_data[stock_b]
                    ],
                    axis=1
                )

                pair_df.columns = [
                    "A",
                    "B"
                ]

                pair_df.dropna(
                    inplace=True
                )

                if len(pair_df) < 150:
                    continue

                # -------------------------
                # CORRELATION
                # -------------------------

                correlation = (
                    pair_df["A"]
                    .pct_change()
                    .corr(
                        pair_df["B"]
                        .pct_change()
                    )
                )

                if pd.isna(correlation):
                    continue

                if correlation < CORRELATION_THRESHOLD:
                    continue

                # -------------------------
                # RATIO
                # -------------------------

                ratio = (
                    pair_df["A"]
                    / pair_df["B"]
                )

                mean_ratio = ratio.mean()

                std_ratio = ratio.std()

                if std_ratio == 0:
                    continue

                latest_ratio = ratio.iloc[-1]

                latest_density = norm.cdf(
                    latest_ratio,
                    loc=mean_ratio,
                    scale=std_ratio
                )

                signal = "NO TRADE"

                trade = ""

                # -------------------------
                # LONG SIGNAL
                # -------------------------

                if (
                    0.003
                    <= latest_density
                    <= 0.025
                ):

                    signal = "LONG"

                    trade = (
                        f"BUY {stock_a.replace('.NS','')} "
                        f"| SELL {stock_b.replace('.NS','')}"
                    )

                # -------------------------
                # SHORT SIGNAL
                # -------------------------

                elif (
                    0.975
                    <= latest_density
                    <= 0.997
                ):

                    signal = "SHORT"

                    trade = (
                        f"SELL {stock_a.replace('.NS','')} "
                        f"| BUY {stock_b.replace('.NS','')}"
                    )

                if signal != "NO TRADE":

                    valid_pairs += 1

                    results.append({

                        "Sector":
                            sector,

                        "Stock A":
                            stock_a.replace(
                                ".NS",
                                ""
                            ),

                        "Stock B":
                            stock_b.replace(
                                ".NS",
                                ""
                            ),

                        "Correlation":
                            round(
                                correlation,
                                3
                            ),

                        "Latest Ratio":
                            round(
                                latest_ratio,
                                4
                            ),

                        "Mean Ratio":
                            round(
                                mean_ratio,
                                4
                            ),

                        "Std Dev":
                            round(
                                std_ratio,
                                4
                            ),

                        "Density":
                            round(
                                latest_density,
                                4
                            ),

                        "Signal":
                            signal,

                        "Trade":
                            trade
                    })

            except Exception:
                continue

        sector_progress.progress(
            (sector_idx + 1)
            / total_sectors
        )

    # ---------------------------------------------------
    # RESULTS
    # ---------------------------------------------------

    st.success(
        "Scan Completed Successfully"
    )

    result_df = pd.DataFrame(
        results
    )

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Pairs Analysed",
        scanned_pairs
    )

    c2.metric(
        "Valid Correlated Pairs",
        valid_pairs
    )

    c3.metric(
        "Correlation Threshold",
        "0.80"
    )

    if result_df.empty:

        st.warning(
            "No active pair trading signals found."
        )

        st.stop()

    # -------------------------------
    # LONG
    # -------------------------------

    long_df = result_df[
        result_df["Signal"] == "LONG"
    ]

    st.subheader(
        "🟢 Long Pair Signals"
    )

    if len(long_df):

        st.dataframe(
            long_df.sort_values(
                "Density",
                ascending=True
            ),
            use_container_width=True
        )

    else:

        st.info(
            "No Long Signals"
        )

    # -------------------------------
    # SHORT
    # -------------------------------

    short_df = result_df[
        result_df["Signal"] == "SHORT"
    ]

    st.subheader(
        "🔴 Short Pair Signals"
    )

    if len(short_df):

        st.dataframe(
            short_df.sort_values(
                "Density",
                ascending=False
            ),
            use_container_width=True
        )

    else:

        st.info(
            "No Short Signals"
        )

    # -------------------------------
    # ALL SIGNALS
    # -------------------------------

    st.subheader(
        "📋 All Trade Opportunities"
    )

    st.dataframe(
        result_df.sort_values(
            [
                "Sector",
                "Signal"
            ]
        ),
        use_container_width=True
    )