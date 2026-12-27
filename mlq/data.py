"""
資料模組：日線 / 分鐘線 / 市值 / 即時報價。

- YFinanceProvider：免費資料（分鐘線延遲約數秒~分鐘，1m 僅 7 天、5m 僅 60 天歷史）。
  實盤建議改用券商（IBKR）或付費資料源 —— 只需實作 DataProvider 介面即可替換。
- CSVProvider：離線 / 回測用，檔名 {SYMBOL}.csv（日線）與 {SYMBOL}_{interval}.csv。
"""
from __future__ import annotations

import json
import logging
import time
from abc import ABC, abstractmethod
from pathlib import Path

import pandas as pd

from .watchlist import load_symbols_file

log = logging.getLogger(__name__)
NY = "America/New_York"


def normalize_ohlcv(df: pd.DataFrame) -> pd.DataFrame:
    if df is None or df.empty:
        return pd.DataFrame(columns=["open", "high", "low", "close", "volume"])
    df = df.rename(columns={c: str(c).lower().replace("adj close", "adj_close") for c in df.columns})
    keep = [c for c in ["open", "high", "low", "close", "volume"] if c in df.columns]
    df = df[keep].dropna(subset=["open", "high", "low", "close"])
    df = df[(df["high"] > 0) & (df["low"] > 0)]
    return df.sort_index()


def regular_session(df: pd.DataFrame) -> pd.DataFrame:
    """只保留美股正規交易時段 09:30–16:00（紐約時間）。"""
    if df.empty:
        return df
    idx = df.index
    if idx.tz is None:
        idx = idx.tz_localize(NY)
    else:
        idx = idx.tz_convert(NY)
    df = df.copy()
    df.index = idx
    return df.between_time("09:30", "15:59")


class DataProvider(ABC):
    @abstractmethod
    def get_daily(self, symbol: str, period: str = "2y") -> pd.DataFrame: ...

    @abstractmethod
    def get_intraday(self, symbol: str, interval: str = "5m", period: str = "1d",
                     prepost: bool = False) -> pd.DataFrame: ...

    def get_many_daily(self, symbols: list[str], period: str = "2y") -> dict[str, pd.DataFrame]:
        out = {}
        for s in symbols:
            try:
                df = self.get_daily(s, period)
                if len(df):
                    out[s] = df
            except Exception as exc:  # noqa: BLE001
                log.warning("取得 %s 日線失敗：%s", s, exc)
        return out

    def get_market_cap(self, symbol: str) -> float | None:
        return None

    def get_quote(self, symbol: str) -> float | None:
        """最新價（含盤前盤後）。"""
        df = self.get_intraday(symbol, "1m", "1d", prepost=True)
        return float(df["close"].iloc[-1]) if len(df) else None


class YFinanceProvider(DataProvider):
    def __init__(self, cache_dir: str = "data/cache"):
        import yfinance as yf  # 延遲匯入
        self.yf = yf
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self._mcap_file = self.cache_dir / "market_caps.json"
        self._mcap = json.loads(self._mcap_file.read_text()) if self._mcap_file.exists() else {}

    @staticmethod
    def _yf_symbol(symbol: str) -> str:
        # TradingView 格式 "NASDAQ:AAPL" → "AAPL"；"BRK.B" → "BRK-B"
        return symbol.split(":")[-1].replace(".", "-")

    def get_daily(self, symbol: str, period: str = "2y") -> pd.DataFrame:
        t = self.yf.Ticker(self._yf_symbol(symbol))
        df = t.history(period=period, interval="1d", auto_adjust=True)
        df = normalize_ohlcv(df)
        df.index = pd.DatetimeIndex(df.index.tz_localize(None) if df.index.tz else df.index).normalize()
        return df

    def get_many_daily(self, symbols: list[str], period: str = "2y") -> dict[str, pd.DataFrame]:
        out: dict[str, pd.DataFrame] = {}
        syms = [self._yf_symbol(s) for s in symbols]
        back = dict(zip(syms, symbols))
        for i in range(0, len(syms), 80):
            chunk = syms[i:i + 80]
            try:
                raw = self.yf.download(chunk, period=period, interval="1d", auto_adjust=True,
                                       group_by="ticker", threads=True, progress=False)
            except Exception as exc:  # noqa: BLE001
                log.warning("批次下載失敗：%s", exc)
                continue
            for s in chunk:
                try:
                    if isinstance(raw.columns, pd.MultiIndex):
                        if s not in raw.columns.get_level_values(0):
                            continue
                        df = raw[s]
                    else:
                        df = raw
                    df = normalize_ohlcv(df)
                    if len(df):
                        idx = df.index.tz_localize(None) if df.index.tz is not None else df.index
                        df.index = pd.DatetimeIndex(idx).normalize()
                        out[back[s]] = df
                except KeyError:
                    continue
        return out

    def get_intraday(self, symbol: str, interval: str = "5m", period: str = "1d",
                     prepost: bool = False) -> pd.DataFrame:
        t = self.yf.Ticker(self._yf_symbol(symbol))
        df = normalize_ohlcv(t.history(period=period, interval=interval, prepost=prepost,
                                       auto_adjust=False))
        if len(df):
            df.index = df.index.tz_convert(NY) if df.index.tz else df.index.tz_localize(NY)
        return df

    def get_market_cap(self, symbol: str) -> float | None:
        key = self._yf_symbol(symbol)
        cached = self._mcap.get(key)
        if cached and time.time() - cached["ts"] < 86400 * 3:
            return cached["v"]
        try:
            fi = self.yf.Ticker(key).fast_info
            v = float(getattr(fi, "market_cap", None) or fi["marketCap"])
        except Exception:  # noqa: BLE001
            return None
        self._mcap[key] = {"v": v, "ts": time.time()}
        self._mcap_file.write_text(json.dumps(self._mcap))
        return v


class CSVProvider(DataProvider):
    """CSV 欄位：date(或 datetime), open, high, low, close, volume。"""

    def __init__(self, csv_dir: str = "data/csv"):
        self.dir = Path(csv_dir)

    def _read(self, name: str) -> pd.DataFrame:
        p = self.dir / f"{name}.csv"
        if not p.exists():
            return normalize_ohlcv(None)
        df = pd.read_csv(p)
        tcol = next(c for c in df.columns if c.lower() in ("date", "datetime", "time", "timestamp"))
        df.index = pd.to_datetime(df.pop(tcol))
        return normalize_ohlcv(df)

    def get_daily(self, symbol: str, period: str = "2y") -> pd.DataFrame:
        return self._read(symbol.split(":")[-1])

    def get_intraday(self, symbol: str, interval: str = "5m", period: str = "1d",
                     prepost: bool = False) -> pd.DataFrame:
        df = self._read(f"{symbol.split(':')[-1]}_{interval}")
        if len(df) and df.index.tz is None:
            df.index = df.index.tz_localize(NY)
        return df


def make_provider(cfg) -> DataProvider:
    if cfg.data.provider == "csv":
        return CSVProvider(cfg.data.csv_dir)
    return YFinanceProvider(cfg.data.cache_dir)


def load_universe(path: str) -> list[str]:
    """讀取股票池（支援 TradingView 匯出的 watchlist .txt 或一行一檔）。"""
    return load_symbols_file(path)
