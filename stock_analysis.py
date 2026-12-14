"""Indicators, BUY/HOLD/WATCH rules, risk score and performance summary."""
import numpy as np
import pandas as pd

TRADING_DAYS = 252
MIN_RETURNS_FOR_SCORE = 30

SIGNAL_NOTE = "Educational indicator-based signal only. It is not personal investment advice or a guarantee."
RISK_NOTE = (
    "This score summarizes how the price behaved in the past. It does not predict "
    "future losses, and a LOW score does not mean the stock is safe."
)


def add_indicators(data):
    d = data.copy()
    close = d["Close"]
    d["Daily Return (%)"] = close.pct_change() * 100
    d["SMA 20"] = close.rolling(20).mean()
    d["SMA 50"] = close.rolling(50).mean()
    delta = close.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / 14, min_periods=14, adjust=False).mean()
    loss = -delta.clip(upper=0).ewm(alpha=1 / 14, min_periods=14, adjust=False).mean()
    rs = gain / loss.replace(0, np.nan)
    d["RSI 14"] = 100 - 100 / (1 + rs)
    d.loc[(loss == 0) & (gain > 0), "RSI 14"] = 100
    d.loc[(gain == 0) & (loss == 0), "RSI 14"] = 50
    return d


def get_signal(d):
    row = d.iloc[-1]
    price, s20, s50, rsi = row["Close"], row["SMA 20"], row["SMA 50"], row["RSI 14"]
    if pd.isna(s20) or pd.isna(s50) or pd.isna(rsi):
        return "HOLD", "There is not enough recent data to calculate all indicators."
    if price > s20 > s50 and 40 <= rsi < 70:
        return "BUY", "Price is above both moving averages, and RSI is between 40 and 70."
    if (price < s20 < s50) or rsi >= 70:
        return "WATCH", "The trend is weak or RSI is high. Monitor the stock for a clearer setup."
    return "HOLD", "The indicators are mixed, so there is no strong trend signal."


def signal_factors(d):
    """Plain-English list of the individual checks behind the signal."""
    row = d.iloc[-1]
    price, s20, s50, rsi = row["Close"], row["SMA 20"], row["SMA 50"], row["RSI 14"]
    factors = []
    if pd.notna(s20):
        side = "above" if price > s20 else "below or equal to"
        factors.append(f"Latest close ₹{price:,.2f} is {side} SMA 20 (₹{s20:,.2f}).")
    else:
        factors.append("SMA 20 is not available (needs 20 trading days).")
    if pd.notna(s20) and pd.notna(s50):
        side = "above" if s20 > s50 else "below or equal to"
        factors.append(f"SMA 20 is {side} SMA 50 (₹{s50:,.2f}).")
    else:
        factors.append("SMA 50 is not available (needs 50 trading days).")
    if pd.notna(rsi):
        if rsi >= 70:
            zone = "70 or higher, often called overbought"
        elif rsi >= 40:
            zone = "inside the 40 to 70 range required for BUY"
        else:
            zone = "below the 40 needed for BUY"
        factors.append(f"RSI 14 is {rsi:.2f}, which is {zone}.")
    else:
        factors.append("RSI 14 is not available.")
    return factors


def _scale(value, low, high):
    """Map value onto 0-100, where low gives 0 and high gives 100."""
    return float(np.clip((value - low) / (high - low) * 100, 0, 100))


def risk_stats(d):
    """Historical risk measures and a weighted 0-100 educational score."""
    close = d["Close"].dropna()
    returns = close.pct_change().dropna()
    if len(returns) < MIN_RETURNS_FOR_SCORE:
        return None

    vol = float(returns.std() * np.sqrt(TRADING_DAYS) * 100)
    recent_vol = float(returns.tail(20).std() * np.sqrt(TRADING_DAYS) * 100)
    drawdown = float((close / close.cummax() - 1).min() * 100)
    avg_return = float(returns.mean() * 100)
    avg_move = float(returns.abs().mean() * 100)
    rsi = d["RSI 14"].iloc[-1]

    # (name, shown value, points 0-100, weight, explanation)
    parts = [
        ("Historical volatility", f"{vol:.2f}% a year", _scale(vol, 10, 50), 35,
         "How widely daily returns varied over the whole period. 10% or less scores 0, 50% or more scores 100."),
        ("Maximum drawdown", f"{drawdown:.2f}%", _scale(abs(drawdown), 10, 60), 25,
         "Largest fall from a peak to a later low. A 10% fall or less scores 0, 60% or more scores 100."),
        ("Recent fluctuations (20 days)", f"{recent_vol:.2f}% a year", _scale(recent_vol, 10, 50), 20,
         "Volatility of the latest 20 trading days, on the same scale as historical volatility."),
        ("Average daily return", f"{avg_return:+.3f}%", _scale(-avg_return, -0.10, 0.10), 10,
         "A falling average adds risk points. +0.10% or better scores 0, -0.10% or worse scores 100."),
    ]
    if pd.notna(rsi):
        parts.append(
            ("RSI extremeness", f"RSI {rsi:.1f}", _scale(abs(rsi - 50), 10, 30), 10,
             "RSI far from 50 shows a stretched recent move. 40 to 60 scores 0, 20 or 80 scores 100."))

    total_weight = sum(p[3] for p in parts)
    factors = [
        {"Factor": name, "Value": value, "Factor score (0-100)": round(points),
         "Weight (%)": round(weight / total_weight * 100),
         "Points added": round(points * weight / total_weight, 1), "How it is scored": note}
        for name, value, points, weight, note in parts
    ]
    score = int(round(sum(p[2] * p[3] for p in parts) / total_weight))
    level = "LOW" if score < 35 else "MODERATE" if score < 65 else "HIGH"
    return {
        "score": score, "level": level, "volatility": vol, "recent_volatility": recent_vol,
        "drawdown": drawdown, "avg_return": avg_return, "avg_move": avg_move, "factors": factors,
    }


def performance_summary(d):
    """Price changes over recent windows plus the 52-week range."""
    close = d["Close"].dropna()
    changes = {}
    for label, offset in [("1 week", pd.DateOffset(weeks=1)), ("1 month", pd.DateOffset(months=1)),
                          ("3 months", pd.DateOffset(months=3)), ("6 months", pd.DateOffset(months=6)),
                          ("1 year", pd.DateOffset(years=1))]:
        target = close.index[-1] - offset
        earlier = close[close.index <= target]
        # A few days of slack covers weekends and holidays at the start of the data.
        if earlier.empty and close.index[0] <= target + pd.Timedelta(days=5):
            earlier = close.iloc[:1]
        if not earlier.empty:
            changes[label] = round(float(close.iloc[-1] / earlier.iloc[-1] - 1) * 100, 2)
    year = close[close.index >= close.index[-1] - pd.DateOffset(years=1)]
    return {
        "price_change_percent": changes,
        "52_week_high_close": round(float(year.max()), 2),
        "52_week_low_close": round(float(year.min()), 2),
    }


def _number(value):
    return round(float(value), 2) if pd.notna(value) else "not available"


def build_context(df, company, ticker, period):
    """Everything the chatbot is allowed to know about the selected stock."""
    signal, reason = get_signal(df)
    risk = risk_stats(df)
    if risk:
        risk = {
            "score_out_of_100": risk["score"], "level": risk["level"],
            "annualized_volatility_percent": round(risk["volatility"], 2),
            "recent_20_day_volatility_percent": round(risk["recent_volatility"], 2),
            "maximum_drawdown_percent": round(risk["drawdown"], 2),
            "average_daily_return_percent": round(risk["avg_return"], 3),
            "factors": [{k: f[k] for k in ("Factor", "Value", "Points added")} for f in risk["factors"]],
        }
    last = df.iloc[-1]
    return {
        "company": company, "ticker": ticker, "history_period": period, "currency": "INR",
        "latest_date": str(df.index[-1].date()), "latest_close": _number(last["Close"]),
        "daily_return_percent": _number(last["Daily Return (%)"]),
        "sma20": _number(last["SMA 20"]), "sma50": _number(last["SMA 50"]), "rsi14": _number(last["RSI 14"]),
        "signal": signal, "signal_reason": reason, "signal_factors": signal_factors(df),
        "performance": performance_summary(df), "risk": risk,
    }
