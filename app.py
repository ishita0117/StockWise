"""StockWise: Streamlit frontend. Run with:  streamlit run app.py"""
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from ai_assistant import ask_assistant
from backend import (
    COMPANIES, DEFAULT_MODEL, HISTORY_PERIODS, TICKERS, DataUnavailableError,
    get_setting, init_state, load_stock_data, select_stock,
)
from simulator import ASSUMPTIONS, CUSTOM_OPTION, PERIOD_OPTIONS, simulate_investment, start_date_for
from stock_analysis import (
    RISK_NOTE, SIGNAL_NOTE, add_indicators, build_context, get_signal, risk_stats, signal_factors,
)

MAX_SHARED_KEY_QUESTIONS = 30

st.set_page_config(page_title="StockWise", page_icon="📈", layout="wide")
init_state()

st.markdown("""
<style>
.stApp{background:linear-gradient(135deg,#f4f7ff,#eaf0fb)}
.block-container{max-width:1250px;padding-top:1.5rem}
.hero{text-align:center;padding:22px 0}
.hero h1{font-size:56px;font-weight:800;color:#202d4a;margin:0}
.hero h1 span{color:#526dff}
.hero p{font-size:18px;color:#65738c;margin-top:8px}
div[data-testid="stMetric"]{background:white;border:1px solid #e2e8f5;padding:14px;border-radius:14px}
.stButton>button{border-radius:10px;font-weight:650;min-height:42px}
.chat-user{background:#e8edff;padding:12px 15px;border-radius:14px;margin:8px 0}
.chat-bot{background:white;border:1px solid #e2e8f5;padding:12px 15px;border-radius:14px;margin:8px 0}
</style>
""", unsafe_allow_html=True)


def risk_gauge(score):
    figure = go.Figure(go.Indicator(
        mode="gauge+number",
        value=score,
        number={"suffix": " / 100"},
        gauge={
            "axis": {"range": [0, 100]},
            "bar": {"color": "#202d4a", "thickness": 0.3},
            "steps": [
                {"range": [0, 35], "color": "#bfe8c9"},
                {"range": [35, 65], "color": "#ffe3a8"},
                {"range": [65, 100], "color": "#f7b9b9"},
            ],
        },
    ))
    figure.update_layout(height=260, margin=dict(l=30, r=30, t=30, b=10), paper_bgcolor="rgba(0,0,0,0)")
    return figure


def growth_chart(result):
    growth = result["growth"]
    figure = go.Figure()
    figure.add_trace(go.Scatter(x=growth.index, y=growth.values, name="Investment value",
                                line=dict(color="#526dff")))
    figure.add_trace(go.Scatter(x=[growth.index[0], growth.index[-1]], y=[result["invested"]] * 2,
                                name="Amount invested", line=dict(color="#65738c", dash="dash")))
    figure.update_layout(height=360, margin=dict(l=10, r=10, t=30, b=10), yaxis_title="Value (₹)",
                         hovermode="x unified", legend=dict(orientation="h", y=1.1))
    return figure


@st.fragment
def show_simulator(selected_company):
    """Runs as a fragment, so changing its inputs does not redraw the whole page."""
    st.subheader("🧮 What-If Investment Simulator")
    st.write("Explore a hypothetical past investment using historical closing prices. This is not a forecast.")
    names = list(TICKERS)
    col_a, col_b, col_c = st.columns(3)
    with col_a:
        company = st.selectbox("Company to simulate", names, index=names.index(selected_company),
                               key=f"sim_company_{selected_company}")
    with col_b:
        amount = st.number_input("Hypothetical investment amount (₹)", min_value=100,
                                 max_value=10000000, value=5000, step=500)
    with col_c:
        option = st.selectbox("Investment period", list(PERIOD_OPTIONS) + [CUSTOM_OPTION],
                              index=list(PERIOD_OPTIONS).index("5 years"))
    try:
        with st.spinner("Loading price history..."):
            history = load_stock_data(TICKERS[company], "max")
        if len(history) < 2:
            st.info("More historical data is needed for the simulator.")
            return
        latest_day = history.index[-1].date()
        if option == CUSTOM_OPTION:
            first_day, last_start = history.index[0].date(), history.index[-2].date()
            default_day = min(max(first_day, start_date_for("1 year", latest_day)), last_start)
            start_day = st.date_input("Investment start date", value=default_day, min_value=first_day,
                                      max_value=last_start, key=f"sim_date_{company}")
        else:
            start_day = start_date_for(option, latest_day)
        result = simulate_investment(history, amount, start_day)
    except (DataUnavailableError, ValueError) as error:
        st.warning(str(error))
        return

    for warning in result["warnings"]:
        st.warning(warning)
    q1, q2, q3, q4 = st.columns(4)
    q1.metric("Original investment", f"₹{result['invested']:,.2f}")
    q2.metric("Hypothetical current value", f"₹{result['value']:,.2f}")
    q3.metric("Gain / Loss", f"₹{result['profit']:+,.2f}")
    q4.metric("Historical return", f"{result['return_percent']:+.2f}%")
    st.plotly_chart(growth_chart(result), width="stretch")
    st.caption(f"Bought at ₹{result['start_price']:,.2f} on {result['start_date']} "
               f"({result['units']:.4f} shares). Latest price ₹{result['latest_price']:,.2f} "
               f"on {result['end_date']}.")
    st.caption(ASSUMPTIONS)


st.markdown('<div class="hero"><h1>Stock<span>Wise</span> 📈</h1><p>Understand stocks. Explore trends. Make informed decisions.</p></div>', unsafe_allow_html=True)

with st.sidebar:
    st.header("⚙️ Settings")
    st.caption("AI chat is optional. The analysis and simulator work without an API key.")
    typed_key = st.text_input("OpenAI API key", type="password",
                              help="Optional. Used only for AI chat in your current session.").strip()
    shared_key = get_setting("OPENAI_API_KEY")
    configured_model = get_setting("OPENAI_MODEL", DEFAULT_MODEL)
    # Visitors may change the model only when they pay with their own key.
    typed_model = st.text_input("AI model", value=configured_model, disabled=not typed_key,
                                help="Enter your own API key to change the model.").strip()
    api_key = typed_key or shared_key
    model = (typed_model or configured_model) if typed_key else configured_model
    if typed_key:
        st.success("AI chat: using your key")
    elif shared_key:
        st.success("AI chat: ready")
    else:
        st.info("AI chat: built-in answers only")
    st.divider()
    st.caption("For public deployment, store your API key in Streamlit Secrets. Do not upload it to GitHub.")

st.subheader("🔎 Find a company")
a, b, c = st.columns(3)
with a:
    sector = st.selectbox("Sector", list(COMPANIES))
with b:
    company_choice = st.selectbox("Company", list(COMPANIES[sector]))
with c:
    period_choice = st.selectbox("Historical period", HISTORY_PERIODS, index=2)

st.caption("Select a sector and company to explore historical prices, indicators, risk and AI explanations.")
if st.button("Analyze Stock", type="primary", width="stretch"):
    ticker_choice = COMPANIES[sector][company_choice]
    try:
        with st.spinner("Loading historical market data..."):
            load_stock_data(ticker_choice, period_choice)
        select_stock(company_choice, ticker_choice, period_choice)
    except DataUnavailableError as error:
        st.error(str(error))

selected = st.session_state["selected"]
if not selected:
    st.info("Choose a sector and company, then click **Analyze Stock** to load the dashboard.")
    st.stop()

company, ticker, period = selected["company"], selected["ticker"], selected["period"]
try:
    df = add_indicators(load_stock_data(ticker, period))
except DataUnavailableError as error:
    st.error(str(error))
    st.stop()

if (company_choice, period_choice) != (company, period):
    st.warning(f"The dashboard and chat still show **{company}** ({period}). Click **Analyze Stock** to update.")

price = float(df["Close"].iloc[-1])
rsi = df["RSI 14"].iloc[-1]
ret = df["Daily Return (%)"].iloc[-1]
signal, reason = get_signal(df)
risk = risk_stats(df)

st.divider()
st.title(f"{company} · {ticker}")
st.caption(f"Historical period: {period} | Latest available data: {df.index[-1].date()} | Prices adjusted for splits and dividends")

x, y, z, w = st.columns(4)
x.metric("Latest Close", f"₹{price:,.2f}")
y.metric("RSI (14)", f"{rsi:.2f}" if pd.notna(rsi) else "—")
z.metric("Daily Return", f"{ret:+.2f}%" if pd.notna(ret) else "—")
w.metric("Rule-Based Signal", signal)

st.subheader("📊 Rule-Based Analysis")
if signal == "BUY":
    st.success("🟢 BUY — Positive technical trend")
elif signal == "WATCH":
    st.warning("🟠 WATCH — Wait for clearer signals")
else:
    st.info("🔵 HOLD — Mixed or insufficient indicators")
st.write(reason)
st.markdown("\n".join(f"- {factor}" for factor in signal_factors(df)))
st.caption(SIGNAL_NOTE)

st.subheader("🛡️ Historical Risk Meter")
if risk:
    meter, details = st.columns([1, 1])
    with meter:
        st.plotly_chart(risk_gauge(risk["score"]), width="stretch")
    with details:
        r1, r2 = st.columns(2)
        r1.metric("Risk score", f"{risk['score']} / 100")
        r2.metric("Historical risk", risk["level"])
        r3, r4 = st.columns(2)
        r3.metric("Annualized volatility", f"{risk['volatility']:.2f}%")
        r4.metric("Maximum drawdown", f"{risk['drawdown']:.2f}%")
        st.write(f"Average absolute daily price movement: **{risk['avg_move']:.2f}%**")
    st.write("**What contributes to the score**")
    st.dataframe(pd.DataFrame(risk["factors"]), hide_index=True, width="stretch")
    st.caption(f"LOW is 0–34, MODERATE 35–64, HIGH 65–100. Based on the selected {period} period, so changing "
               "the period can change the score. These are simple project thresholds, not market standards.")
    st.caption(RISK_NOTE)
else:
    st.info("Not enough data to calculate historical risk (at least 31 trading days are needed).")

st.subheader("📈 Price & Moving Averages")
st.line_chart(df[["Close", "SMA 20", "SMA 50"]])
st.subheader("RSI (14)")
st.line_chart(df["RSI 14"].dropna())

st.divider()
show_simulator(company)

st.divider()
st.subheader("🤖 StockWise AI Assistant")
st.write(f"Ask questions about **{company}**, its indicators, the current signal or historical risk.")

if st.session_state["chat_history"] and st.button("Clear chat"):
    st.session_state["chat_history"] = []

chat_box = st.container()
prompt = st.chat_input(f"Ask StockWise about {company}...", max_chars=1000)
with chat_box:
    for message in st.session_state["chat_history"]:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if message.get("note"):
                st.caption(message["note"])
    if prompt:
        with st.chat_message("user"):
            st.markdown(prompt)
        with st.chat_message("assistant"):
            uses_shared_key = bool(shared_key) and not typed_key
            limit_reached = uses_shared_key and st.session_state["ai_calls"] >= MAX_SHARED_KEY_QUESTIONS
            with st.spinner("Thinking..."):
                answer, note = ask_assistant(
                    prompt, st.session_state["chat_history"], build_context(df, company, ticker, period),
                    "" if limit_reached else api_key, model,
                )
            if limit_reached:
                note = "AI question limit for this session reached. Showing a built-in answer."
            elif uses_shared_key:
                st.session_state["ai_calls"] += 1
            st.markdown(answer)
            if note:
                st.caption(note)
        st.session_state["chat_history"] += [
            {"role": "user", "content": prompt, "note": ""},
            {"role": "assistant", "content": answer, "note": note},
        ]

with st.expander("💡 Example questions"):
    st.markdown("""
- What does RSI mean?
- Why did I get this BUY, HOLD or WATCH signal?
- What is the difference between SMA 20 and SMA 50?
- Is this stock showing a positive trend?
- What does a high risk score mean?
- Explain the latest stock performance.
- What factors are affecting this stock's signal?
- What if I had invested ₹5,000 in Reliance five years ago? (needs an API key; or use the simulator above)
""")

st.subheader("📋 Historical Dataset (latest 30 rows)")
st.dataframe(df.tail(30), width="stretch")
st.download_button("⬇ Download complete dataset (CSV)", df.to_csv().encode("utf-8"),
                   file_name=f"{company.replace(' ', '_')}_historical.csv", mime="text/csv")

st.divider()
st.caption("StockWise is an educational stock-analysis prototype. Historical data and rule-based signals are not guarantees of future performance. It does not provide personalized financial advice.")
