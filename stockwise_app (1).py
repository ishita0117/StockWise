import streamlit as st
import yfinance as yf
import pandas as pd

st.set_page_config(page_title="StockWise", page_icon="📈", layout="wide")

st.markdown("""
<style>
.stApp {background: linear-gradient(135deg,#f4f7fc,#e8eef8);}
.block-container {padding-top: 2rem; max-width: 1150px;}
.hero {text-align:center; padding:65px 0 20px;}
.hero h1 {font-size:64px; font-weight:750; color:#18243a; margin-bottom:8px;}
.hero h1 span {color:#526dff;}
.hero p {font-size:20px; color:#66758c;}
div[data-testid="stSelectbox"] label {font-weight:600;color:#24324b;}
.stButton>button {border-radius:10px; height:48px; font-weight:600;}
div[data-testid="stMetric"] {background:white;padding:16px;border-radius:12px;border:1px solid #e4eaf4;}
</style>
""", unsafe_allow_html=True)

companies = {
    "Banking": {"HDFC Bank": "HDFCBANK.NS", "ICICI Bank": "ICICIBANK.NS", "SBI": "SBIN.NS"},
    "IT": {"TCS": "TCS.NS", "Infosys": "INFY.NS", "Wipro": "WIPRO.NS"},
    "Energy": {"Reliance": "RELIANCE.NS", "ONGC": "ONGC.NS", "NTPC": "NTPC.NS"},
    "Automobile": {"Maruti Suzuki": "MARUTI.NS", "Mahindra": "M&M.NS"},
    "FMCG": {"ITC": "ITC.NS", "HUL": "HINDUNILVR.NS", "Nestle India": "NESTLEIND.NS"}
}

st.markdown('<div class="hero"><h1>Stock<span>Wise</span> 📈</h1><p>Stock analysis & screening made simple</p></div>', unsafe_allow_html=True)

st.markdown("### Find a company")
c1, c2, c3 = st.columns([1,1,1])
with c1:
    sector = st.selectbox("Choose sector", list(companies))
with c2:
    company = st.selectbox("Choose company", list(companies[sector]))
with c3:
    period = st.selectbox("Historical data", ["1y", "2y", "5y", "10y"])

st.caption("Choose a sector and company, then analyze its historical market data.")
analyze = st.button("🔎  Analyze Stock", type="primary", use_container_width=True)

if analyze:
    ticker = companies[sector][company]
    with st.spinner("Fetching historical stock data..."):
        df = yf.download(ticker, period=period, auto_adjust=False, progress=False)

    if df.empty:
        st.error("Data could not be fetched. Please try again.")
    else:
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        df = df[["Open", "High", "Low", "Close", "Volume"]].copy()
        close = df["Close"]
        df["Daily Return (%)"] = close.pct_change() * 100
        df["SMA 20"] = close.rolling(20).mean()
        df["SMA 50"] = close.rolling(50).mean()
        delta = close.diff()
        avg_gain = delta.clip(lower=0).rolling(14).mean()
        avg_loss = -delta.clip(upper=0).rolling(14).mean()
        df["RSI 14"] = 100 - (100 / (1 + avg_gain / avg_loss))

        price = float(close.iloc[-1])
        sma20, sma50, rsi = df["SMA 20"].iloc[-1], df["SMA 50"].iloc[-1], df["RSI 14"].iloc[-1]
        if pd.isna(sma20) or pd.isna(sma50) or pd.isna(rsi):
            signal = "INSUFFICIENT DATA"
        elif price > sma20 > sma50 and rsi < 70:
            signal = "BUY"
        elif price < sma20 < sma50 or rsi >= 70:
            signal = "WATCH"
        else:
            signal = "HOLD"

        st.divider()
        st.header(f"{company} ({ticker})")
        st.caption(f"Historical period: {period} | Latest available data: {df.index[-1].date()}")
        m1, m2, m3 = st.columns(3)
        m1.metric("Latest Close", f"₹{price:,.2f}")
        m2.metric("RSI (14)", "—" if pd.isna(rsi) else f"{rsi:.2f}")
        m3.metric("Daily Return", "—" if pd.isna(df['Daily Return (%)'].iloc[-1]) else f"{df['Daily Return (%)'].iloc[-1]:.2f}%")

        st.subheader("Price & Moving Averages")
        st.line_chart(df[["Close", "SMA 20", "SMA 50"]].dropna())
        st.subheader("RSI (14)")
        st.line_chart(df["RSI 14"].dropna())
        st.subheader("Historical Dataset")
        st.dataframe(df.tail(30), use_container_width=True)
        st.download_button("⬇ Download full dataset (CSV)", df.to_csv(), file_name=f"{company}_historical_data.csv", mime="text/csv")
        if signal == "BUY":
            st.success(f"Rule-based signal: {signal}")
        elif signal == "WATCH":
            st.warning(f"Rule-based signal: {signal}")
        else:
            st.info(f"Rule-based signal: {signal}")
        st.caption("Educational prototype only. Signals are indicative and are not financial advice.")

else:
    st.markdown("""
    <div style="text-align:center;background:white;border:1px solid #e3e9f4;border-radius:16px;padding:28px;margin-top:28px;">
    <h3 style="color:#25324a;">Explore the market, one stock at a time</h3>
    <p style="color:#68778e;">Historical prices • Technical indicators • Simple rule-based signals</p>
    </div>
    """, unsafe_allow_html=True)
