"""Common backend: company list, market data, settings and session state."""
import os

import pandas as pd
import streamlit as st
import yfinance as yf

COMPANIES = {
    "Banking": {
        "HDFC Bank": "HDFCBANK.NS", "ICICI Bank": "ICICIBANK.NS", "State Bank of India": "SBIN.NS",
        "Axis Bank": "AXISBANK.NS", "Kotak Mahindra Bank": "KOTAKBANK.NS", "IndusInd Bank": "INDUSINDBK.NS",
        "Bank of Baroda": "BANKBARODA.NS", "Punjab National Bank": "PNB.NS", "Canara Bank": "CANBK.NS",
        "Union Bank of India": "UNIONBANK.NS", "IDFC First Bank": "IDFCFIRSTB.NS", "Federal Bank": "FEDERALBNK.NS",
    },
    "Information Technology (IT)": {
        "TCS": "TCS.NS", "Infosys": "INFY.NS", "Wipro": "WIPRO.NS",
        "HCL Technologies": "HCLTECH.NS", "Tech Mahindra": "TECHM.NS", "LTIMindtree": "LTIM.NS",
        "Persistent Systems": "PERSISTENT.NS", "Coforge": "COFORGE.NS", "Mphasis": "MPHASIS.NS",
        "Oracle Financial Services": "OFSS.NS", "KPIT Technologies": "KPITTECH.NS", "Tata Elxsi": "TATAELXSI.NS",
    },
    "Automobile": {
        "Maruti Suzuki": "MARUTI.NS",
        # Tata Motors was demerged in Oct 2025; the original listing (formerly TATAMOTORS)
        # now trades as TMPV. The commercial-vehicle arm trades separately as TMCV.
        "Tata Motors": "TMPV.NS",
        "Mahindra & Mahindra": "M&M.NS", "Hero MotoCorp": "HEROMOTOCO.NS", "Bajaj Auto": "BAJAJ-AUTO.NS",
        "TVS Motor": "TVSMOTOR.NS", "Eicher Motors": "EICHERMOT.NS", "Ashok Leyland": "ASHOKLEY.NS",
        "Bosch": "BOSCHLTD.NS", "Samvardhana Motherson": "MOTHERSON.NS", "Bharat Forge": "BHARATFORG.NS",
        "Hyundai Motor India": "HYUNDAI.NS",
    },
    "Pharmaceuticals": {
        "Sun Pharma": "SUNPHARMA.NS", "Dr. Reddy's Laboratories": "DRREDDY.NS", "Cipla": "CIPLA.NS",
        "Divi's Laboratories": "DIVISLAB.NS", "Lupin": "LUPIN.NS", "Zydus Lifesciences": "ZYDUSLIFE.NS",
        "Torrent Pharmaceuticals": "TORNTPHARM.NS", "Biocon": "BIOCON.NS", "Aurobindo Pharma": "AUROPHARMA.NS",
        "Alkem Laboratories": "ALKEM.NS", "Glenmark Pharmaceuticals": "GLENMARK.NS", "Laurus Labs": "LAURUSLABS.NS",
    },
    "FMCG": {
        "ITC": "ITC.NS", "Hindustan Unilever": "HINDUNILVR.NS", "Nestle India": "NESTLEIND.NS",
        "Britannia Industries": "BRITANNIA.NS", "Dabur": "DABUR.NS", "Godrej Consumer Products": "GODREJCP.NS",
        "Marico": "MARICO.NS", "Tata Consumer Products": "TATACONSUM.NS", "Colgate-Palmolive": "COLPAL.NS",
        "Patanjali Foods": "PATANJALI.NS", "United Spirits": "UNITDSPR.NS", "Varun Beverages": "VBL.NS",
    },
    "Energy": {
        "Reliance Industries": "RELIANCE.NS", "ONGC": "ONGC.NS", "NTPC": "NTPC.NS",
        "Power Grid Corporation": "POWERGRID.NS", "Coal India": "COALINDIA.NS", "BPCL": "BPCL.NS",
        "HPCL": "HINDPETRO.NS", "Indian Oil Corporation": "IOC.NS", "Adani Green Energy": "ADANIGREEN.NS",
        "Adani Power": "ADANIPOWER.NS", "Tata Power": "TATAPOWER.NS", "GAIL": "GAIL.NS",
    },
    "Metals and Mining": {
        "Tata Steel": "TATASTEEL.NS", "JSW Steel": "JSWSTEEL.NS", "Hindalco Industries": "HINDALCO.NS",
        "Vedanta": "VEDL.NS", "Jindal Steel": "JINDALSTEL.NS", "NMDC": "NMDC.NS",
        "NALCO": "NATIONALUM.NS", "Hindustan Zinc": "HINDZINC.NS", "SAIL": "SAIL.NS",
        "APL Apollo Tubes": "APLAPOLLO.NS", "Jindal Stainless": "JSL.NS", "MOIL": "MOIL.NS",
    },
    "Telecommunications": {
        "Bharti Airtel": "BHARTIARTL.NS", "Vodafone Idea": "IDEA.NS", "Tata Communications": "TATACOMM.NS",
        "Indus Towers": "INDUSTOWER.NS", "Tejas Networks": "TEJASNET.NS", "HFCL": "HFCL.NS",
        "RailTel": "RAILTEL.NS", "ITI Limited": "ITI.NS", "Sterlite Technologies": "STLTECH.NS",
        "GTL Infrastructure": "GTLINFRA.NS", "Tata Teleservices": "TTML.NS", "Bharti Hexacom": "BHARTIHEXA.NS",
    },
    "Infrastructure and Construction": {
        "Larsen & Toubro": "LT.NS", "UltraTech Cement": "ULTRACEMCO.NS", "Grasim Industries": "GRASIM.NS",
        "Ambuja Cements": "AMBUJACEM.NS", "Shree Cement": "SHREECEM.NS", "Dalmia Bharat": "DALBHARAT.NS",
        "ACC": "ACC.NS", "IRB Infrastructure": "IRB.NS", "NBCC": "NBCC.NS",
        "NCC Limited": "NCC.NS", "KEC International": "KEC.NS", "PNC Infratech": "PNCINFRA.NS",
    },
    "Insurance and Financial Services": {
        "Bajaj Finance": "BAJFINANCE.NS", "Bajaj Finserv": "BAJAJFINSV.NS", "Shriram Finance": "SHRIRAMFIN.NS",
        "Cholamandalam Investment": "CHOLAFIN.NS", "Muthoot Finance": "MUTHOOTFIN.NS", "SBI Life Insurance": "SBILIFE.NS",
        "HDFC Life Insurance": "HDFCLIFE.NS", "ICICI Prudential Life Insurance": "ICICIPRULI.NS",
        "ICICI Lombard": "ICICIGI.NS", "HDFC AMC": "HDFCAMC.NS", "Nippon Life India AMC": "NAM-INDIA.NS",
        "BSE Limited": "BSE.NS",
    },
}

# Flat {company name: ticker} lookup built from the sector list above.
TICKERS = {name: ticker for group in COMPANIES.values() for name, ticker in group.items()}


def validate_companies(companies=None):
    """Return a list of problems in the sector table (empty list means it is consistent).

    Checks: every sector has 12 companies, no company name or ticker is repeated,
    and every ticker is an NSE symbol ending in ".NS".
    """
    companies = COMPANIES if companies is None else companies
    problems, names, tickers = [], set(), set()
    for sector, group in companies.items():
        if len(group) != 12:
            problems.append(f"{sector} has {len(group)} companies, expected 12.")
        for name, ticker in group.items():
            if not ticker.endswith(".NS"):
                problems.append(f"{name}: ticker {ticker} is not an NSE (.NS) symbol.")
            if name in names:
                problems.append(f"Duplicate company name: {name}.")
            if ticker in tickers:
                problems.append(f"Duplicate ticker: {ticker}.")
            names.add(name)
            tickers.add(ticker)
    return problems


HISTORY_PERIODS = ["1y", "2y", "5y", "10y", "max"]
DEFAULT_MODEL = "gpt-6-luna"


class DataUnavailableError(Exception):
    """Raised when Yahoo Finance returns no usable price data."""


def clean_download(data):
    """Turn a raw yfinance download into a tidy price table."""
    if data is None or data.empty:
        return pd.DataFrame()
    data = data.copy()
    if isinstance(data.columns, pd.MultiIndex):
        data.columns = data.columns.get_level_values(0)
    if "Close" not in data.columns:
        return pd.DataFrame()
    needed = [c for c in ["Open", "High", "Low", "Close", "Volume"] if c in data.columns]
    data = data[needed].dropna(subset=["Close"])
    data = data[data["Close"] > 0]
    index = pd.to_datetime(data.index)
    if index.tz is not None:
        index = index.tz_localize(None)
    data.index = index
    return data[~data.index.duplicated(keep="last")].sort_index()


@st.cache_data(ttl=900, show_spinner=False)
def load_stock_data(ticker, period):
    """Download adjusted daily prices. Cached for 15 minutes.

    Failures raise an exception, so Streamlit does not cache them and the
    next attempt tries Yahoo Finance again.
    """
    try:
        raw = yf.download(ticker, period=period, auto_adjust=True, progress=False, threads=False)
        data = clean_download(raw)
    except Exception as error:
        raise DataUnavailableError(f"Could not download data for {ticker}.") from error
    if data.empty:
        raise DataUnavailableError(
            f"No data received for {ticker}. Check your internet connection, "
            "or wait a few minutes in case Yahoo Finance is limiting requests."
        )
    return data


def get_setting(name, default=""):
    """Read a setting from Streamlit secrets first, then environment variables."""
    try:
        value = st.secrets.get(name, "")
    except Exception:  # No secrets.toml file, or it is not valid TOML.
        value = ""
    value = str(value or os.getenv(name, "")).strip()
    if not value or "your-key-here" in value:
        return default
    return value


def init_state():
    """Create every session_state key once, so reading it never raises KeyError."""
    defaults = {
        "selected": None,       # {"company", "ticker", "period"} after Analyze
        "chat_history": [],     # [{"role", "content", "note"}]
        "ai_calls": 0,          # AI questions asked with the app owner's key
    }
    for key, value in defaults.items():
        st.session_state.setdefault(key, value)


def select_stock(company, ticker, period):
    """Remember the analyzed stock. The chat restarts when the company changes."""
    previous = st.session_state.get("selected")
    if not previous or previous["ticker"] != ticker:
        st.session_state["chat_history"] = []
    st.session_state["selected"] = {"company": company, "ticker": ticker, "period": period}
