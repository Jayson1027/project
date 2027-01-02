"""Agent 1 用的市場數值：VIX 恐慌指數、美國十年期公債殖利率、十年期實質殖利率、美元指數與金價。

- VIX、十年期殖利率、美元指數、金價：Yahoo Finance（yfinance）。
- 十年期實質殖利率（TIPS）：美國財政部每日實質殖利率曲線，美國政府公開資料。
"""
import csv
import io
import urllib.error
import urllib.request
from datetime import date, datetime, timedelta

import pandas as pd

from core.clawer import SSL_CONTEXT, USER_AGENT
from core.data_pipeline import ETFDataPipeline

VIX_TICKER = "^VIX"
US10Y_TICKER = "^TNX"      # 數值即殖利率百分比，例如 4.25 代表 4.25%
DOLLAR_TICKER = "DX-Y.NYB"  # 美元指數（ICE DXY）
GOLD_TICKER = "GC=F"        # COMEX 黃金期貨近月合約，美元／盎司

TREASURY_REAL_YIELD_URL = (
    "https://home.treasury.gov/resource-center/data-chart-center/interest-rates/"
    "daily-treasury-rates.csv/{year}/all?type=daily_treasury_real_yield_curve"
    "&field_tdr_date_value={year}&page&_format=csv"
)

VIX_LEVEL_THRESHOLD = 25.0   # VIX 達到此值視為恐慌區
VIX_JUMP_THRESHOLD = 0.20    # VIX 5 個交易日內上漲 20% 以上視為急升


def is_vix_spike(vix_latest: float, vix_change_5d: float) -> bool:
    return vix_latest >= VIX_LEVEL_THRESHOLD or vix_change_5d >= VIX_JUMP_THRESHOLD


def _change(series: pd.Series, periods: int) -> float:
    periods = min(periods, len(series) - 1)
    return float(series.iloc[-1] - series.iloc[-1 - periods]) if periods > 0 else 0.0


def _pct_change(series: pd.Series, periods: int) -> float:
    periods = min(periods, len(series) - 1)
    return _change(series, periods) / float(series.iloc[-1 - periods]) if periods > 0 else 0.0


def fetch_real_yield_10y() -> pd.Series:
    """從財政部抓十年期實質殖利率（%），依日期由舊到新排列。

    一年一個檔案，年初時今年的資料可能還很少，甚至還沒有檔案（404），所以連去年一起抓。
    """
    values = {}
    this_year = date.today().year
    for year in (this_year - 1, this_year):
        request = urllib.request.Request(TREASURY_REAL_YIELD_URL.format(year=year),
                                         headers={"User-Agent": USER_AGENT})
        try:
            with urllib.request.urlopen(request, timeout=30, context=SSL_CONTEXT) as response:
                text = response.read().decode("utf-8-sig", errors="ignore")
        except urllib.error.HTTPError as e:
            if e.code == 404:  # 該年度的檔案還沒產生
                continue
            raise
        for row in csv.DictReader(io.StringIO(text)):
            if row.get("10 YR"):
                values[datetime.strptime(row["Date"], "%m/%d/%Y")] = float(row["10 YR"])
    if len(values) < 2:
        raise RuntimeError("財政部實質殖利率資料不足")
    return pd.Series(values).sort_index()


def fetch_market_snapshot(lookback_days: int = 45) -> dict:
    """抓最近一段時間的市場數值，整理成最新值與 5 日、20 日變化。"""
    end = date.today() + timedelta(days=1)
    start = end - timedelta(days=lookback_days)
    prices = ETFDataPipeline(
        asset=[VIX_TICKER, US10Y_TICKER, DOLLAR_TICKER, GOLD_TICKER],
        start_date=start.isoformat(),
        end_date=end.isoformat(),
    ).fetch_data()
    if prices is None or len(prices) < 2:
        raise RuntimeError("抓不到足夠的 VIX／殖利率／美元指數／金價資料")

    vix, us10y = prices[VIX_TICKER], prices[US10Y_TICKER]
    dollar, gold = prices[DOLLAR_TICKER], prices[GOLD_TICKER]
    vix_latest = float(vix.iloc[-1])
    vix_change_5d = _pct_change(vix, 5)

    snapshot = {
        "as_of": prices.index[-1].strftime("%Y-%m-%d"),
        "vix": {
            "latest": round(vix_latest, 2),
            "change_5d_pct": round(vix_change_5d * 100, 1),
            "change_20d_pct": round(_pct_change(vix, 20) * 100, 1),
        },
        "us10y_yield": {
            "latest_pct": round(float(us10y.iloc[-1]), 3),
            "change_5d_bp": round(_change(us10y, 5) * 100, 1),
            "change_20d_bp": round(_change(us10y, 20) * 100, 1),
        },
        "real_10y_yield": None,
        "dollar_index": {
            "latest": round(float(dollar.iloc[-1]), 2),
            "change_5d_pct": round(_pct_change(dollar, 5) * 100, 1),
            "change_20d_pct": round(_pct_change(dollar, 20) * 100, 1),
        },
        "gold_price": {
            "latest_usd": round(float(gold.iloc[-1]), 1),
            "change_5d_pct": round(_pct_change(gold, 5) * 100, 1),
            "change_20d_pct": round(_pct_change(gold, 20) * 100, 1),
        },
        "vix_spike": is_vix_spike(vix_latest, vix_change_5d),
    }

    # 實質殖利率來自另一個網站，抓不到時不影響其他數值
    try:
        real = fetch_real_yield_10y()
        snapshot["real_10y_yield"] = {
            "as_of": real.index[-1].strftime("%Y-%m-%d"),
            "latest_pct": round(float(real.iloc[-1]), 2),
            "change_5d_bp": round(_change(real, 5) * 100, 1),
            "change_20d_bp": round(_change(real, 20) * 100, 1),
        }
    except Exception as e:
        print(f"[市場數據] 十年期實質殖利率抓取失敗，本次略過: {e}")
    return snapshot


def format_market_data(snapshot: dict) -> str:
    vix, y = snapshot["vix"], snapshot["us10y_yield"]
    lines = [
        f"資料日期：{snapshot['as_of']}",
        f"VIX 恐慌指數：{vix['latest']}（5 日 {vix['change_5d_pct']:+}%，20 日 {vix['change_20d_pct']:+}%）",
        f"美國十年期公債殖利率：{y['latest_pct']}%（5 日 {y['change_5d_bp']:+} bp，20 日 {y['change_20d_bp']:+} bp）",
    ]
    # 舊的存檔沒有以下欄位，有才列出
    if snapshot.get("real_10y_yield"):
        r = snapshot["real_10y_yield"]
        lines.append(f"美國十年期實質殖利率（TIPS，{r['as_of']}）：{r['latest_pct']}%"
                     f"（5 日 {r['change_5d_bp']:+} bp，20 日 {r['change_20d_bp']:+} bp）")
    if snapshot.get("dollar_index"):
        d = snapshot["dollar_index"]
        lines.append(f"美元指數：{d['latest']}（5 日 {d['change_5d_pct']:+}%，20 日 {d['change_20d_pct']:+}%）")
    if snapshot.get("gold_price"):
        g = snapshot["gold_price"]
        lines.append(f"黃金期貨：{g['latest_usd']} 美元／盎司（5 日 {g['change_5d_pct']:+}%，20 日 {g['change_20d_pct']:+}%）")
    return "\n".join(lines)
