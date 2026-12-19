import json
import os
from datetime import datetime, timezone
import yfinance as yf
from google import genai

with open("portfolio.json", "r") as f:
    portfolio = json.load(f)

# 1. Live USD/MYR FX Rate
try:
    fx_hist = yf.Ticker("USDMYR=X").history(period="5d")
    usd_myr = round(float(fx_hist["Close"].iloc[-1]), 4)
    fx_prev = float(fx_hist["Close"].iloc[0])
    fx_chg_pct = round(((usd_myr - fx_prev) / fx_prev) * 100, 2)
except Exception:
    usd_myr, fx_chg_pct = 4.45, 0.0

# 2. Valuation Formulas
def calc_dcf(fcf_per_share, bear_g=0.06, base_g=0.14, bull_g=0.22):
    def dcf_val(g, r, term_g=0.025):
        if fcf_per_share <= 0:
            return 0.0
        pv = sum((fcf_per_share * ((1 + g) ** t)) / ((1 + r) ** t) for t in range(1, 6))
        tv = (fcf_per_share * ((1 + g) ** 5) * (1 + term_g)) / (r - term_g)
        return round(pv + tv / ((1 + r) ** 5), 2)
    return {
        "bear": dcf_val(bear_g, 0.12),
        "base": dcf_val(base_g, 0.10),
        "bull": dcf_val(bull_g, 0.09),
    }

def calc_pb_roe(book_value, roe):
    if book_value <= 0:
        return {"bear": 0.0, "base": 0.0, "bull": 0.0}
    roe_pct = (roe or 0.10) * 100
    base_pb = max(0.8, min(3.5, round(roe_pct / 8.0, 2)))
    return {
        "bear": round(book_value * max(0.7, base_pb * 0.75), 2),
        "base": round(book_value * base_pb, 2),
        "bull": round(book_value * (base_pb * 1.30), 2),
    }

def calc_ddm(annual_div):
    if annual_div <= 0:
        return {"bear": 0.0, "base": 0.0, "bull": 0.0}
    return {
        "bear": round((annual_div * 1.02) / (0.09 - 0.02), 2),
        "base": round((annual_div * 1.04) / (0.08 - 0.04), 2),
        "bull": round((annual_div * 1.055) / (0.075 - 0.055), 2),
    }

# 3. Fetch Stocks & Headlines
stocks_output = []
news_bundle = []

for item in portfolio:
    ticker = item["ticker"].strip().upper()
    model = item.get("model", "DCF")
    market = item.get("market", "MY" if ticker.endswith(".KL") else "US")
    stock_type = item.get("type", "watchlist")

    t = yf.Ticker(ticker)
    info = t.info or {}

    price = info.get("currentPrice") or info.get("regularMarketPrice") or 0.0
    prev_close = info.get("previousClose") or price
    daily_chg_pct = round(((price - prev_close) / prev_close) * 100, 2) if prev_close else 0.0

    shares = info.get("sharesOutstanding") or 1
    fcf = info.get("freeCashflow") or 0
    fcf_per_share = fcf / shares if shares else 0
    book_value = info.get("bookValue") or 0
    roe = info.get("returnOnEquity") or 0.10
    annual_div = info.get("dividendRate") or 0

    if model == "DCF":
        vals = calc_dcf(fcf_per_share)
    elif model == "PB_ROE":
        vals = calc_pb_roe(book_value, roe)
    elif model == "DDM":
        vals = calc_ddm(annual_div)
    else:
        vals = {"bear": 0.0, "base": 0.0, "bull": 0.0}

    if vals["base"] == 0 and info.get("targetMeanPrice"):
        vals = {
            "bear": round(info.get("targetLowPrice", price * 0.8), 2),
            "base": round(info.get("targetMeanPrice", price), 2),
            "bull": round(info.get("targetHighPrice", price * 1.25), 2),
        }

    mos = round(((vals["base"] - price) / price) * 100, 1) if price and vals["base"] else 0.0

    stocks_output.append({
        "ticker": ticker,
        "name": info.get("shortName", ticker),
        "market": market,
        "type": stock_type,
        "model": model,
        "currency": "MYR" if market == "MY" else "USD",
        "price": round(price, 2),
        "dailyChangePct": daily_chg_pct,
        "bear": vals["bear"],
        "base": vals["base"],
        "bull": vals["bull"],
        "marginOfSafetyPct": mos,
    })

    for n in (t.news or [])[:5]:
        title = n.get("title") or n.get("content", {}).get("title", "")
        if title:
            news_bundle.append(f"[{ticker}] {title}")

# 4. Gemini AI Summaries & Catalyst Calendar
gemini_key = os.environ.get("GEMINI_API_KEY")
ai_summary = {
    "todaysBrief": ["Add GEMINI_API_KEY in GitHub Secrets to generate live AI summaries."],
    "lastWeekRecap": [],
    "calendar": [],
}

if gemini_key and stocks_output:
    client = genai.Client(api_key=gemini_key)
    prompt = f"""
You are a concise equity research assistant. Today is {datetime.now(timezone.utc).strftime('%Y-%m-%d')}.
Portfolio & Watchlist tickers: {[s['ticker'] for s in stocks_output]}
Recent headlines:
{chr(10).join(news_bundle)}

Return ONLY valid JSON with this exact structure (no markdown fences):
{{
  "todaysBrief": ["3 to 5 crisp one-sentence bullet points of the most important news today relevant ONLY to these tickers"],
  "lastWeekRecap": [
    {{"ticker": "TICKER", "summary": "1-2 concise sentences summarizing last week's move and key driver"}}
  ],
  "calendar": [
    {{"date": "YYYY-MM-DD", "ticker": "TICKER or MACRO", "event": "Upcoming earnings, ex-dividend, FOMC/Fed meeting, CPI, or regulatory hearing", "impact": "High or Medium"}}
  ]
}}
"""
    try:
        resp = client.models.generate_content(
            model="gemini-3.8-flash",
            contents=prompt,
        )
        raw = resp.text.strip()
        if raw.startswith("```"):
            raw = raw.split("\n", 1)[1].rsplit("```", 1)[0].strip()
        ai_summary = json.loads(raw)
    except Exception as e:
        ai_summary["todaysBrief"] = [f"Gemini summary skipped: {e}"]

# 5. Save Output
output = {
    "updatedAt": datetime.now(timezone.utc).isoformat(),
    "fx": {"pair": "USD/MYR", "rate": usd_myr, "weeklyChangePct": fx_chg_pct},
    "stocks": stocks_output,
    "todaysBrief": ai_summary.get("todaysBrief", []),
    "lastWeekRecap": ai_summary.get("lastWeekRecap", []),
    "calendar": ai_summary.get("calendar", []),
}

with open("data.json", "w") as f:
    json.dump(output, f, indent=2)

print("Updated data.json successfully.")