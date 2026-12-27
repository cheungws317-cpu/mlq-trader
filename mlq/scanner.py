"""
掃描模組 [規則 三、選股掃描器]

1. 強勢股掃描（Leading Stocks）
   市值 ≥ 1 億 / 日成交金額 ≥ 5,000 萬 / 近一週波動率 ≥ 3.5% / 股價 > 21 EMA / 依漲幅排序
2. 盤前跳空掃描（Gapper Scan）
   ADR > 5% / 成交金額 > 1 億 / 鎖定快速波動股；≥10% 標為 EP 候選
3. 觀察名單分類：Leading / Mediocre / Lagging（相對強度 + 均線結構）
"""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from .config import AppConfig
from .indicators import add_indicators

log = logging.getLogger(__name__)

LEADING, MEDIOCRE, LAGGING = "Leading", "Mediocre", "Lagging"


class Scanner:
    def __init__(self, cfg: AppConfig):
        self.cfg = cfg

    # ------------------------------------------------------------------
    def compute_metrics(self, data: dict[str, pd.DataFrame]) -> pd.DataFrame:
        """對每檔股票計算掃描所需欄位（取最後一根完成日 K）。"""
        sc = self.cfg.scanner
        rows = []
        for sym, df in data.items():
            if len(df) < 60:
                continue
            d = add_indicators(df, sc.adr_lookback, sc.dollar_volume_lookback)
            last = d.iloc[-1]
            rows.append({
                "symbol": sym,
                "close": last.close,
                "prev_close": d["close"].iloc[-2],
                "ema9": last.ema9, "ema21": last.ema21, "ema50": last.ema50, "ema150": last.ema150,
                "adr_pct": last.adr_pct,
                "dvol": last.dvol,
                "avg_dvol": last.avg_dvol,
                "avg_vol": last.avg_vol,
                "wvol_pct": last.wvol_pct,
                "perf_1w": last.perf_1w, "perf_1m": last.perf_1m,
                "perf_3m": last.perf_3m, "perf_6m": last.perf_6m,
                "pct_from_52w_high": (last.close / last.high_52w - 1) * 100,
                "above_ema21": bool(last.close > last.ema21),
                "ema21_rising": bool(last.ema21 > d["ema21"].iloc[-6]),
                "stacked": bool(last.ema9 > last.ema21 > last.ema50),
            })
        m = pd.DataFrame(rows)
        if m.empty:
            return m
        # 相對強度：多週期漲幅的百分位加權（類 IBD RS 概念）
        ranks = pd.DataFrame({k: m[k].rank(pct=True) for k in ["perf_1w", "perf_1m", "perf_3m", "perf_6m"]})
        m["rs_score"] = (0.4 * ranks["perf_3m"].fillna(0.5) + 0.2 * ranks["perf_1m"].fillna(0.5)
                         + 0.2 * ranks["perf_6m"].fillna(0.5) + 0.2 * ranks["perf_1w"].fillna(0.5)) * 100
        m["category"] = m.apply(self._classify_row, axis=1)
        return m.set_index("symbol")

    @staticmethod
    def _classify_row(r) -> str:
        """Leading / Mediocre / Lagging 分類（參考 Qullamaggie 與 Martin 的做法）。"""
        if r.stacked and r.above_ema21 and r.rs_score >= 70 and r.pct_from_52w_high >= -25:
            return LEADING
        if r.close < r.ema50 or (not r.above_ema21 and not r.ema21_rising) or r.rs_score < 30:
            return LAGGING
        return MEDIOCRE

    # ------------------------------------------------------------------
    def leading_scan(self, metrics: pd.DataFrame, market_caps: dict[str, float] | None = None) -> pd.DataFrame:
        """強勢股掃描 [規則 3.1]。"""
        if metrics.empty:
            return metrics
        lc, sc = self.cfg.scanner.leading, self.cfg.scanner
        m = metrics.copy()
        if market_caps:
            m["market_cap"] = pd.Series(market_caps)
        mask = (
            (m["close"] >= sc.min_price)
            & (m["avg_dvol"] >= lc.min_dollar_volume)
            & (m["wvol_pct"] >= lc.min_weekly_volatility_pct)
            & (m["close"] > m[f"ema{lc.above_ema}"])
        )
        if "market_cap" in m:
            # 取不到市值的股票不排除（以成交金額已足以過濾微型股），但會標記
            mask &= m["market_cap"].isna() | (m["market_cap"] >= lc.min_market_cap)
        out = m[mask].sort_values(lc.sort_by, ascending=False).head(lc.top_n)
        return out

    def gapper_scan(self, metrics: pd.DataFrame, quotes: dict[str, float]) -> pd.DataFrame:
        """盤前跳空掃描 [規則 3.2]。quotes = 盤前最新價。"""
        if metrics.empty or not quotes:
            return pd.DataFrame()
        gc, sc = self.cfg.scanner.gapper, self.cfg.scanner
        m = metrics.copy()
        m["premarket"] = pd.Series(quotes)
        m = m.dropna(subset=["premarket"])
        m["gap_pct"] = (m["premarket"] / m["close"] - 1) * 100
        mask = (
            (m["gap_pct"].abs() >= gc.min_gap_pct)
            & (m["adr_pct"] > gc.min_adr_pct)
            & (m["avg_dvol"] >= gc.min_dollar_volume)
            & (m["premarket"] >= sc.min_price)
        )
        out = m[mask].copy()
        out["ep_candidate"] = out["gap_pct"].abs() >= gc.ep_gap_pct
        return out.reindex(out["gap_pct"].abs().sort_values(ascending=False).index)

    @staticmethod
    def breadth(metrics: pd.DataFrame) -> dict[str, int]:
        if metrics.empty:
            return {LEADING: 0, MEDIOCRE: 0, LAGGING: 0}
        vc = metrics["category"].value_counts()
        return {k: int(vc.get(k, 0)) for k in (LEADING, MEDIOCRE, LAGGING)}

    @staticmethod
    def watchlist_groups(metrics: pd.DataFrame, leading_pass: pd.DataFrame | None = None) -> dict[str, list[str]]:
        """輸出三類觀察名單（供 TradingView 匯入）。"""
        groups: dict[str, list[str]] = {}
        if metrics.empty:
            return groups
        m = metrics.sort_values("rs_score", ascending=False)
        for cat in (LEADING, MEDIOCRE, LAGGING):
            groups[cat] = list(m[m["category"] == cat].index)
        if leading_pass is not None and len(leading_pass):
            groups["SCAN_LEADING"] = list(leading_pass.index)
        return groups

    # ------------------------------------------------------------------
    def tradingview_leading_scan(self, limit: int = 300) -> pd.DataFrame:
        """
        全美股（NYSE / NASDAQ / AMEX）TradingView Screener 初篩 [規則 3.1]：
          - 市值 ≥ min_market_cap（預設 $100M）
          - 日成交金額 ≥ min_dollar_volume（預設 $50M）
          - 近一週波動率 ≥ min_weekly_volatility_pct（預設 3.5%）
          - 收盤價 > EMA20（TradingView 無 EMA21，之後會以日線精確重驗 21 EMA）
        直接使用 requests 呼叫 TradingView 公開掃描端點，免裝額外套件。
        """
        import requests

        lc, sc = self.cfg.scanner.leading, self.cfg.scanner
        cols = ["name", "exchange", "close", "market_cap_basic", "Value.Traded",
                "Volatility.W", "Perf.W", "Perf.1M", "Perf.3M", "Perf.6M"]
        payload = {
            "filter": [
                {"left": "exchange", "operation": "in_range", "right": ["NYSE", "NASDAQ", "AMEX"]},
                {"left": "type", "operation": "in_range", "right": ["stock", "dr"]},
                {"left": "close", "operation": "egreater", "right": sc.min_price},
                {"left": "market_cap_basic", "operation": "egreater", "right": lc.min_market_cap},
                {"left": "Value.Traded", "operation": "egreater", "right": lc.min_dollar_volume},
                {"left": "Volatility.W", "operation": "egreater", "right": lc.min_weekly_volatility_pct},
                {"left": "close", "operation": "greater", "right": "EMA20"},
            ],
            "options": {"lang": "en"},
            "markets": ["america"],
            "symbols": {"query": {"types": []}, "tickers": []},
            "columns": cols,
            "sort": {"sortBy": "Perf.1M", "sortOrder": "desc"},
            "range": [0, int(limit)],
        }
        resp = requests.post("https://scanner.tradingview.com/america/scan", json=payload, timeout=20)
        resp.raise_for_status()
        rows = [item["d"] for item in resp.json().get("data", [])]
        if not rows:
            return pd.DataFrame(columns=cols)
        df = pd.DataFrame(rows, columns=cols)
        df = df.rename(columns={
            "name": "symbol", "market_cap_basic": "market_cap",
            "Value.Traded": "dvol", "Volatility.W": "wvol_pct",
            "Perf.W": "perf_1w", "Perf.1M": "perf_1m", "Perf.3M": "perf_3m", "Perf.6M": "perf_6m",
        })
        return df.drop_duplicates(subset=["symbol"])

    def tradingview_gapper_scan(self, limit: int = 100) -> pd.DataFrame:
        """
        全美股（NYSE / NASDAQ / AMEX）盤前／開盤跳空初篩 [規則 3.2]：
          - 跳空幅度 ≥ min_gap_pct（預設 4%）
          - 成交金額 ≥ min_dollar_volume（預設 $100M）
        之後會再用日線驗證 ADR > 5% 並標記 EP 候選（≥ 10%）。
        """
        import requests

        gc, sc = self.cfg.scanner.gapper, self.cfg.scanner
        cols = ["name", "exchange", "close", "premarket_close", "premarket_change", "gap",
                "Value.Traded", "market_cap_basic"]
        payload = {
            "filter": [
                {"left": "exchange", "operation": "in_range", "right": ["NYSE", "NASDAQ", "AMEX"]},
                {"left": "type", "operation": "in_range", "right": ["stock", "dr"]},
                {"left": "close", "operation": "egreater", "right": sc.min_price},
                {"left": "Value.Traded", "operation": "egreater", "right": gc.min_dollar_volume},
                {"left": "gap", "operation": "egreater", "right": gc.min_gap_pct},
            ],
            "options": {"lang": "en"},
            "markets": ["america"],
            "symbols": {"query": {"types": []}, "tickers": []},
            "columns": cols,
            "sort": {"sortBy": "gap", "sortOrder": "desc"},
            "range": [0, int(limit)],
        }
        resp = requests.post("https://scanner.tradingview.com/america/scan", json=payload, timeout=20)
        resp.raise_for_status()
        rows = [item["d"] for item in resp.json().get("data", [])]
        if not rows:
            return pd.DataFrame(columns=cols)
        df = pd.DataFrame(rows, columns=cols).rename(columns={"name": "symbol"})
        return df.drop_duplicates(subset=["symbol"])


def rs_breadth_series(ind: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """回測用：每日 Leading/Lagging 比例（近似分類，向量化）。"""
    lead, lag = {}, {}
    for s, d in ind.items():
        lead[s] = (d["close"] > d["ema21"]) & (d["ema9"] > d["ema21"]) & (d["ema21"] > d["ema50"])
        lag[s] = d["close"] < d["ema50"]
    L = pd.DataFrame(lead).astype(float)
    G = pd.DataFrame(lag).astype(float)
    tot = L.notna().sum(axis=1).replace(0, np.nan)
    return pd.DataFrame({"leading_ratio": L.sum(axis=1) / tot, "lagging_ratio": G.sum(axis=1) / tot})
