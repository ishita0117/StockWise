"""StockWise AI: OpenAI connection, conversation context and offline answers."""
import json
import re

import openai
import pandas as pd

from backend import TICKERS, DataUnavailableError, load_stock_data
from simulator import simulate_investment
from stock_analysis import RISK_NOTE, SIGNAL_NOTE

HISTORY_LIMIT = 10      # previous messages sent with each question
MAX_TOOL_ROUNDS = 3

INSTRUCTIONS = """You are StockWise AI, an educational stock-analysis assistant for beginner investors.
- Answer in simple language, clearly and concisely. Explain any jargon you use.
- For company-specific numbers use ONLY the stock context below or the results of the simulate_investment tool.
  Never invent prices, indicators, news, earnings or other facts. If something is not provided, say so.
- You have no news or company financials. The signal depends only on price, SMA 20, SMA 50 and RSI 14.
- For "what if I had invested" questions, call simulate_investment. If the amount or time span is missing, ask.
- The context describes one selected company. For indicators of another company, tell the user to select it
  and click Analyze Stock.
- BUY/HOLD/WATCH are rule-based educational signals, not recommendations or personalized financial advice.
- Never promise or predict returns. Historical performance does not guarantee future results.

Signal rules: BUY if close > SMA20 > SMA50 and 40 <= RSI < 70. WATCH if close < SMA20 < SMA50 or RSI >= 70.
Otherwise HOLD. Missing indicators also give HOLD.
Risk score: 0-34 LOW, 35-64 MODERATE, 65-100 HIGH. It describes past price behaviour only.
"""

SIMULATION_TOOL = {
    "type": "function",
    "name": "simulate_investment",
    "description": "Calculate today's value of a past lump-sum investment using real historical adjusted prices.",
    "strict": True,
    "parameters": {
        "type": "object",
        "properties": {
            "company": {"type": "string", "enum": list(TICKERS)},
            "amount_inr": {"type": "number", "description": "Rupees invested"},
            "years_ago": {"type": "number", "description": "Years before today, e.g. 5 or 0.5"},
        },
        "required": ["company", "amount_inr", "years_ago"],
        "additionalProperties": False,
    },
}


def run_simulation_tool(arguments):
    """Execute the tool call requested by the model and return JSON text."""
    try:
        args = json.loads(arguments)
        months = int(round(float(args["years_ago"]) * 12))
        if not 1 <= months <= 600:
            raise ValueError("The time span must be between 1 month and 50 years.")
        data = load_stock_data(TICKERS[args["company"]], "max")
        start = data.index[-1] - pd.DateOffset(months=months)
        result = simulate_investment(data, float(args["amount_inr"]), start)
    except (DataUnavailableError, ValueError, KeyError, TypeError) as error:
        return json.dumps({"error": str(error)})
    result.pop("growth")
    summary = {k: round(v, 2) if isinstance(v, float) else v for k, v in result.items()}
    summary["company"] = args["company"]
    summary["assumptions"] = "Adjusted closing prices, fractional shares, no fees or taxes."
    return json.dumps(summary, default=str)


def _call_openai(question, history, context, api_key, model):
    client = openai.OpenAI(api_key=api_key, timeout=60, max_retries=2)
    messages = [{"role": m["role"], "content": m["content"]} for m in history[-HISTORY_LIMIT:]]
    messages.append({"role": "user", "content": question})
    request = {
        "model": model,
        "instructions": f"{INSTRUCTIONS}\nCURRENT STOCK CONTEXT (JSON):\n{json.dumps(context, ensure_ascii=False)}",
        "tools": [SIMULATION_TOOL],
    }
    response = client.responses.create(input=messages, **request)
    for _ in range(MAX_TOOL_ROUNDS):
        calls = [item for item in response.output if item.type == "function_call"]
        if not calls:
            break
        outputs = [
            {"type": "function_call_output", "call_id": c.call_id, "output": run_simulation_tool(c.arguments)}
            for c in calls
        ]
        response = client.responses.create(input=outputs, previous_response_id=response.id, **request)
    return response.output_text


def _error_message(error):
    """Turn an OpenAI exception into advice, without echoing keys or raw details."""
    if isinstance(error, openai.AuthenticationError):
        return "The OpenAI API key was rejected. Check that it is correct and has not been revoked."
    if isinstance(error, openai.PermissionDeniedError):
        return "This API key does not have permission to use the selected model."
    if isinstance(error, openai.NotFoundError):
        return "The AI model is unavailable. Check the model name (OPENAI_MODEL)."
    if isinstance(error, openai.RateLimitError):
        if getattr(error, "code", None) == "insufficient_quota":
            return "Your OpenAI account has no remaining credit. Check billing on platform.openai.com."
        return "The OpenAI rate limit was reached. Wait a minute and try again."
    if isinstance(error, openai.APITimeoutError):
        return "The AI service took too long to respond. Please try again."
    if isinstance(error, openai.APIConnectionError):
        return "Could not connect to OpenAI. Check your internet connection."
    if isinstance(error, openai.BadRequestError):
        return "OpenAI rejected the request. The selected model may not support this app's features."
    return "The AI service had a problem. Please try again shortly."


def fallback_answer(question, context):
    """Data-based answers that work without an API key."""
    q = question.lower()
    words = set(re.findall(r"[a-z]+", q))
    name = context["company"]
    risk = context["risk"]

    if "what if" in q or "invest" in words or "invested" in words or "₹" in q:
        return ("Use the What-If Investment Simulator on this page. Choose a company, amount and period, "
                "and StockWise calculates the result from historical adjusted prices.")
    if "risk" in words or "risky" in words or words & {"volatile", "volatility", "drawdown"}:
        if not risk:
            return "There is not enough historical data to calculate a risk score yet."
        top = max(risk["factors"], key=lambda f: f["Points added"])
        return (f"{name} has a historical risk score of {risk['score_out_of_100']}/100 ({risk['level']}). "
                "A high score means the price has swung or fallen more sharply in the past. "
                f"The biggest contributor now is {top['Factor'].lower()} ({top['Value']}). "
                f"Annualized volatility is {risk['annualized_volatility_percent']}% and the maximum drawdown "
                f"(largest peak-to-low fall) is {risk['maximum_drawdown_percent']}%. {RISK_NOTE}")
    if words & {"sma", "average", "averages"}:
        return ("SMA (Simple Moving Average) is the average closing price over a number of trading days. "
                "SMA 20 covers about one month and reacts quickly. SMA 50 covers about two and a half months "
                f"and moves more slowly. For {name}, SMA 20 is {context['sma20']} and SMA 50 is {context['sma50']}.")
    if words & {"performance", "performing", "latest", "return", "returns"}:
        changes = ", ".join(f"{k}: {v:+.2f}%" for k, v in context["performance"]["price_change_percent"].items())
        daily = context["daily_return_percent"]
        return (f"{name} last closed at ₹{context['latest_close']} on {context['latest_date']} "
                f"(daily return: {daily}%). Price changes: {changes or 'not enough history'}. "
                f"52-week closing range: ₹{context['performance']['52_week_low_close']} to "
                f"₹{context['performance']['52_week_high_close']}. Past performance does not predict future results.")
    if "rsi" in words and not words & {"signal", "buy", "hold", "watch"}:
        return ("RSI (Relative Strength Index) measures the strength of recent price movements from 0 to 100. "
                "Above 70 is often called overbought and below 30 oversold, but neither guarantees a reversal. "
                f"The latest RSI for {name} is {context['rsi14']}.")
    if words & {"why", "signal", "buy", "hold", "watch", "trend", "positive", "factors"}:
        checks = " ".join(context["signal_factors"])
        return (f"The current rule-based signal for {name} is {context['signal']}. {context['signal_reason']} "
                f"{checks} {SIGNAL_NOTE}")
    return (f"Without an API key I can explain {name}'s signal, trend, RSI, moving averages, risk and recent "
            "performance. For open-ended questions and follow-ups, add an OpenAI API key.")


def ask_assistant(question, history, context, api_key, model):
    """Return (answer, note). note is empty when the AI answered normally."""
    if not context:
        return "Stock data is not available. Click Analyze Stock first.", ""
    if not api_key:
        return fallback_answer(question, context), "Built-in answer (no OpenAI API key configured)."
    try:
        answer = _call_openai(question, history, context, api_key, model)
    except openai.OpenAIError as error:
        return fallback_answer(question, context), f"⚠️ {_error_message(error)} Showing a built-in answer."
    except Exception:  # Keep the dashboard running whatever goes wrong.
        return fallback_answer(question, context), "⚠️ The AI request failed unexpectedly. Showing a built-in answer."
    if not answer:
        return fallback_answer(question, context), "⚠️ The AI returned no text. Showing a built-in answer."
    return answer, ""
