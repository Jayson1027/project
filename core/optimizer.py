"""計算執行層：帶約束的 Markowitz 最佳化（最高夏普值、效率前緣、隨機配置、歷史淨值）。"""
import json
from dataclasses import dataclass
from datetime import date, timedelta
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from core.data_pipeline import ETFDataPipeline

TICKERS = ["SPY", "QQQ", "TLT", "GLD"]
SAFE_HAVENS = ("TLT", "GLD")
TRADING_DAYS = 252
DEFAULT_RF = 0.04  # 抓不到 ^IRX 時使用的無風險利率


@dataclass
class MarketStats:
    tickers: list[str]
    mean: np.ndarray       # 年化預期報酬
    cov: np.ndarray        # 年化共變異數矩陣
    rf: float              # 年化無風險利率
    prices: pd.DataFrame   # 歷史收盤價（欄位順序同 tickers）


def load_prices(tickers: list[str] = TICKERS, years: int = 10) -> pd.DataFrame:
    end = date.today() + timedelta(days=1)
    start = end - timedelta(days=int(365.25 * years))
    prices = ETFDataPipeline(asset=tickers, start_date=start.isoformat(), end_date=end.isoformat()).fetch_data()
    if prices is None or len(prices) < 30:
        raise RuntimeError("yfinance 抓不到足夠的價格資料，請稍後再試")
    return prices[tickers]


def load_risk_free_rate() -> float:
    """13 週美國國庫券殖利率（^IRX，數值為百分比），抓不到時回傳 DEFAULT_RF。"""
    try:
        end = date.today() + timedelta(days=1)
        irx = ETFDataPipeline(asset=["^IRX"], start_date=(end - timedelta(days=14)).isoformat(),
                              end_date=end.isoformat()).fetch_data()
        return float(irx.squeeze().iloc[-1]) / 100
    except Exception:
        return DEFAULT_RF


def compute_stats(prices: pd.DataFrame, rf: float) -> MarketStats:
    returns = prices.pct_change().dropna()
    return MarketStats(
        tickers=list(prices.columns),
        mean=returns.mean().to_numpy() * TRADING_DAYS,
        cov=returns.cov().to_numpy() * TRADING_DAYS,
        rf=rf,
        prices=prices,
    )


def performance(w: np.ndarray, stats: MarketStats) -> tuple[float, float, float]:
    """回傳 (年化報酬, 年化波動度, 夏普值)。"""
    ret = float(w @ stats.mean)
    vol = float(np.sqrt(w @ stats.cov @ w))
    return ret, vol, (ret - stats.rf) / vol


def _setup(stats: MarketStats, bounds: dict | None, safe_haven_min: float):
    n = len(stats.tickers)
    b = [tuple(bounds[t]) for t in stats.tickers] if bounds else [(0.0, 1.0)] * n
    cons = [{"type": "eq", "fun": lambda w: w.sum() - 1}]
    if safe_haven_min > 0:
        idx = [stats.tickers.index(t) for t in SAFE_HAVENS]
        cons.append({"type": "ineq", "fun": lambda w: w[idx].sum() - safe_haven_min})
    x0 = np.array([(lo + hi) / 2 for lo, hi in b])
    return b, cons, x0 / x0.sum()


def _solve(objective, stats, bounds, safe_haven_min, extra_cons=()) -> np.ndarray:
    b, cons, x0 = _setup(stats, bounds, safe_haven_min)
    res = minimize(objective, x0, method="SLSQP", bounds=b, constraints=cons + list(extra_cons),
                   options={"maxiter": 500, "ftol": 1e-12})
    if not res.success:
        raise RuntimeError(f"最佳化失敗：{res.message}")
    return np.clip(res.x, 0, 1)


def max_sharpe(stats: MarketStats, bounds: dict | None = None, safe_haven_min: float = 0.0) -> np.ndarray:
    return _solve(lambda w: -performance(w, stats)[2], stats, bounds, safe_haven_min)


def min_variance(stats: MarketStats, bounds: dict | None = None, safe_haven_min: float = 0.0) -> np.ndarray:
    return _solve(lambda w: w @ stats.cov @ w, stats, bounds, safe_haven_min)


def efficient_frontier(stats: MarketStats, bounds: dict | None = None, safe_haven_min: float = 0.0,
                       n_points: int = 40) -> list[np.ndarray]:
    """從最小變異數組合到最高報酬組合之間，每個目標報酬下風險最小的權重。"""
    w_min = min_variance(stats, bounds, safe_haven_min)
    w_max = _solve(lambda w: -(w @ stats.mean), stats, bounds, safe_haven_min)
    lo, hi = float(w_min @ stats.mean), float(w_max @ stats.mean)
    frontier = []
    for target in np.linspace(lo, hi, n_points):
        cons = [{"type": "eq", "fun": lambda w, t=target: w @ stats.mean - t}]
        try:
            frontier.append(_solve(lambda w: w @ stats.cov @ w, stats, bounds, safe_haven_min, cons))
        except RuntimeError:
            continue
    return frontier


def random_portfolios(stats: MarketStats, n: int = 5000, seed: int = 0,
                      bounds: dict | None = None, safe_haven_min: float = 0.0) -> np.ndarray:
    """在不放空、總和 100% 的配置中均勻抽樣；給了上下限時，只保留符合限制的配置。"""
    rng = np.random.default_rng(seed)
    k = len(stats.tickers)
    if not bounds and safe_haven_min <= 0:
        return rng.dirichlet(np.ones(k), size=n)
    lo = np.array([bounds[t][0] for t in stats.tickers]) if bounds else np.zeros(k)
    hi = np.array([bounds[t][1] for t in stats.tickers]) if bounds else np.ones(k)
    idx = [stats.tickers.index(t) for t in SAFE_HAVENS]
    kept, total = [], 0
    for _ in range(200):
        s = rng.dirichlet(np.ones(k), size=50_000)
        s = s[((s >= lo) & (s <= hi)).all(axis=1) & (s[:, idx].sum(axis=1) >= safe_haven_min)]
        kept.append(s)
        total += len(s)
        if total >= n:
            break
    return np.vstack(kept)[:n]


def _inequalities(stats: MarketStats, bounds: dict | None, safe_haven_min: float):
    """把上下限與避險下限寫成 A @ w <= b。"""
    k = len(stats.tickers)
    rows, rhs = [], []
    for i, t in enumerate(stats.tickers):
        lo, hi = bounds[t] if bounds else (0.0, 1.0)
        e = np.eye(k)[i]
        rows += [-e, e]
        rhs += [-lo, hi]
    if safe_haven_min > 0:
        v = np.zeros(k)
        v[[stats.tickers.index(t) for t in SAFE_HAVENS]] = -1
        rows.append(v)
        rhs.append(-safe_haven_min)
    return np.array(rows), np.array(rhs)


def _vertices(A, b, eq_rows, eq_rhs, n_active) -> list[np.ndarray]:
    """列舉「等式 + n_active 條不等式剛好碰到」的所有可行頂點。"""
    points = []
    for combo in combinations(range(len(A)), n_active):
        M = np.vstack([eq_rows, A[list(combo)]])
        if abs(np.linalg.det(M)) < 1e-12:
            continue
        w = np.linalg.solve(M, np.concatenate([eq_rhs, b[list(combo)]]))
        if np.all(A @ w <= b + 1e-9):
            points.append(w)
    return points


def feasible_region(stats: MarketStats, bounds: dict | None = None, safe_haven_min: float = 0.0,
                    n_points: int = 150) -> tuple[list[float], list[float]]:
    """所有可行配置在（波動度, 報酬）平面上的外框，回傳封閉多邊形的 x、y。

    固定一個目標報酬時，可行配置是一塊凸多邊形：
    - 左邊界＝風險最小的配置（凸最佳化，用 SLSQP 求解）
    - 右邊界＝風險最大的配置；最大化凸函數的解一定在頂點上，所以列舉頂點即可得到精確值
    """
    A, b = _inequalities(stats, bounds, safe_haven_min)
    k = len(stats.tickers)
    ones = np.ones((1, k))
    corners = _vertices(A, b, ones, np.array([1.0]), k - 1)
    rets = [float(w @ stats.mean) for w in corners]
    left, right = [], []
    for t in np.linspace(min(rets), max(rets), n_points):
        cut = _vertices(A, b, np.vstack([ones, stats.mean]), np.array([1.0, t]), k - 2)
        if not cut:
            continue
        vols = [float(np.sqrt(w @ stats.cov @ w)) for w in cut]
        right.append((max(vols), t))
        try:
            cons = [{"type": "eq", "fun": lambda w, t=t: w @ stats.mean - t}]
            w = _solve(lambda w: w @ stats.cov @ w, stats, bounds, safe_haven_min, cons)
            left.append((min(float(np.sqrt(w @ stats.cov @ w)), min(vols)), t))
        except RuntimeError:
            left.append((min(vols), t))
    path = left + right[::-1] + left[:1]
    return [p[0] for p in path], [p[1] for p in path]


def nav_history(prices: pd.DataFrame, w: np.ndarray, trading_days: int = 126) -> pd.Series:
    """期初依權重買進後不再平衡，最近 trading_days 個交易日的淨值（期初 = 1）。"""
    recent = prices.iloc[-trading_days:]
    return (recent / recent.iloc[0]) @ w


def max_drawdown(nav: pd.Series) -> float:
    return float((nav / nav.cummax() - 1).min())


def load_bounds(path: str | Path = "data/latest_bounds.json") -> dict:
    """讀取 Agent 2 的輸出：bounds、safe_haven_min、reasons、reasoning、generated_at。"""
    return json.loads(Path(path).read_text(encoding="utf-8"))


if __name__ == "__main__":
    # 不畫圖、只印出結果：python -m core.optimizer
    stats = compute_stats(load_prices(), load_risk_free_rate())
    ai = load_bounds()
    for name, bounds, shm in [("無 AI", None, 0.0), ("AI 上下限", ai["bounds"], ai["safe_haven_min"])]:
        w = max_sharpe(stats, bounds, shm)
        ret, vol, sr = performance(w, stats)
        weights = "、".join(f"{t} {x:.1%}" for t, x in zip(stats.tickers, w))
        print(f"{name}｜報酬 {ret:.2%}、波動 {vol:.2%}、夏普 {sr:.2f}｜{weights}")
