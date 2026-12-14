"""What-If Investment Simulator: calculations on historical adjusted prices."""
import pandas as pd

PERIOD_OPTIONS = {
    "1 month": pd.DateOffset(months=1),
    "6 months": pd.DateOffset(months=6),
    "1 year": pd.DateOffset(years=1),
    "3 years": pd.DateOffset(years=3),
    "5 years": pd.DateOffset(years=5),
    "10 years": pd.DateOffset(years=10),
}
CUSTOM_OPTION = "Custom date"

ASSUMPTIONS = (
    "Assumptions: one lump-sum purchase at the closing price of the first trading day on or after "
    "the start date; fractional shares are allowed; Yahoo Finance adjusted prices are used, which "
    "reflect splits and dividends (roughly as if dividends were reinvested). Brokerage, taxes and "
    "inflation are ignored, and demergers may not be fully reflected. The latest price may be delayed. "
    "Past performance does not guarantee future results."
)


def simulate_investment(data, amount, start_day):
    """Value a past lump-sum investment.

    data      : DataFrame with a date index and a "Close" column
    amount    : rupees invested
    start_day : date the investor wanted to buy
    Returns a result dictionary, or raises ValueError with a readable message.
    """
    if amount <= 0:
        raise ValueError("The investment amount must be more than zero.")
    close = data["Close"].dropna()
    if len(close) < 2:
        raise ValueError("There is not enough price history for this company.")
    start = pd.Timestamp(start_day)
    prices = close[close.index >= start]
    if len(prices) < 2:
        raise ValueError("Choose an earlier start date. There is no later price to compare with.")

    warnings = []
    gap = (prices.index[0] - start).days
    if start < close.index[0] and gap > 7:
        warnings.append(
            f"Price history only begins on {close.index[0].date()}, so the calculation starts there "
            f"instead of {start.date()}. The result covers a shorter period than you asked for.")
    elif gap > 10:
        warnings.append(f"Data is missing around {start.date()}. The next available price is {prices.index[0].date()}.")

    start_price = float(prices.iloc[0])
    latest_price = float(prices.iloc[-1])
    units = float(amount) / start_price
    growth = (prices * units).rename("Investment value (₹)")
    value = float(growth.iloc[-1])
    return {
        "invested": float(amount),
        "start_date": prices.index[0].date(),
        "end_date": prices.index[-1].date(),
        "start_price": start_price,
        "latest_price": latest_price,
        "units": units,
        "value": value,
        "profit": value - float(amount),
        "return_percent": (value / float(amount) - 1) * 100,
        "growth": growth,
        "warnings": warnings,
    }


def start_date_for(option, latest_day):
    """Convert a period label such as "5 years" into a start date."""
    return (pd.Timestamp(latest_day) - PERIOD_OPTIONS[option]).date()
