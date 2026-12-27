"""
指標模組 [規則 二、圖表指標]

只實作策略允許的指標：
  - 日線 EMA 9 / 21 / 50（後期加入 150）
  - Anchored VWAP（AVWAP）：從重要高點、低點、缺口、催化劑日錨定
  - 成交金額（Dollar Volume）
  - ADR%（Average Daily Range，預設 20 日）
刻意「不」提供 RSI / MACD / KD 等震盪指標。

為與 TradingView 計算方式一致並避免 pandas-ta 與新版 numpy/pandas 的相容性
問題，所有指標以 pandas 原生實作（公式與 TradingView 相同）。
"""
from __future__ import annotations

import numpy as np
import pandas as pd

OHLCV = ["open", "high", "low", "close", "volume"]
EMA_PERIODS = (9, 21, 50, 150)


def ema(series: pd.Series, length: int) -> pd.Series:
    """指數移動平均（與 TradingView ta.ema 相同的 alpha = 2/(n+1)）。"""
    return series.ewm(span=length, adjust=False, min_periods=length).mean()


def adr_pct(df: pd.DataFrame, length: int = 20) -> pd.Series:
    """ADR%（Qullamaggie 定義）：100 × (mean(high/low) over N − 1)。"""
    return ((df["high"] / df["low"]).rolling(length).mean() - 1.0) * 100.0


def dollar_volume(df: pd.DataFrame) -> pd.Series:
    """成交金額 = 收盤價 × 成交量。"""
    return df["close"] * df["volume"]


def weekly_volatility_pct(df: pd.DataFrame, length: int = 5) -> pd.Series:
    """近一週波動率（同 TradingView Screener 的 Volatility.W）：近 5 日 (H-L)/L 平均 %。"""
    return ((df["high"] - df["low"]) / df["low"] * 100.0).rolling(length).mean()


def inside_day(df: pd.DataFrame) -> pd.Series:
    """Inside Day：今日高低點完全落在昨日區間內。[規則 4 方法2]"""
    return (df["high"] <= df["high"].shift(1)) & (df["low"] >= df["low"].shift(1))


def anchored_vwap(df: pd.DataFrame, anchor) -> pd.Series:
    """
    Anchored VWAP：從 anchor（索引標籤或整數位置）開始累積 typical price × volume。
    錨點之前的值為 NaN。[規則 二 AVWAP]
    """
    if isinstance(anchor, (int, np.integer)):
        pos = int(anchor)
    else:
        pos = int(df.index.get_indexer([anchor], method="bfill")[0])
    out = pd.Series(np.nan, index=df.index)
    if pos < 0 or pos >= len(df):
        return out
    sub = df.iloc[pos:]
    tp = (sub["high"] + sub["low"] + sub["close"]) / 3.0
    vol = sub["volume"].replace(0, np.nan).fillna(0.0)
    cum_v = vol.cumsum().replace(0, np.nan)
    out.iloc[pos:] = ((tp * vol).cumsum() / cum_v).values
    return out


def find_avwap_anchors(df: pd.DataFrame, lookback: int = 120,
                       extra_anchors: dict | None = None) -> dict[str, int]:
    """
    自動尋找 AVWAP 錨點（回傳 {名稱: 整數位置}）：
      - high : lookback 內最高點
      - low  : lookback 內最低點
      - gap  : 最近一次放量跳空（≥ max(4%, 1 ADR)，量 ≥ 1.5 倍均量）— 催化劑日代理
      - breakout_vol : 最近一次放量創 20 日新高（突破日）
    extra_anchors 可傳入使用者指定的催化劑日期（如財報日）{名稱: 日期}。
    """
    n = len(df)
    if n < 25:
        return {}
    start = max(0, n - lookback)
    win = df.iloc[start:]
    anchors: dict[str, int] = {
        "high": start + int(np.argmax(win["high"].values)),
        "low": start + int(np.argmin(win["low"].values)),
    }
    prev_close = df["close"].shift(1)
    gap = (df["open"] / prev_close - 1.0) * 100.0
    adr = adr_pct(df, 20)
    avg_vol = df["volume"].rolling(50, min_periods=10).mean().shift(1)
    gap_mask = (gap >= np.maximum(4.0, adr.shift(1).fillna(4.0))) & (df["volume"] >= 1.5 * avg_vol)
    gap_pos = np.flatnonzero(gap_mask.values[start:])
    if len(gap_pos):
        anchors["gap"] = start + int(gap_pos[-1])
    hh20 = df["high"].rolling(20).max().shift(1)
    bo_mask = (df["close"] > hh20) & (df["volume"] >= 1.5 * avg_vol)
    bo_pos = np.flatnonzero(bo_mask.values[start:])
    if len(bo_pos):
        anchors["breakout_vol"] = start + int(bo_pos[-1])
    if extra_anchors:
        for name, date in extra_anchors.items():
            idx = df.index.get_indexer([pd.Timestamp(date)], method="bfill")[0]
            if idx >= 0:
                anchors[name] = int(idx)
    return anchors


def unfilled_gaps(df: pd.DataFrame, lookback: int = 60, min_gap_pct: float = 2.0) -> list[dict]:
    """
    找出尚未回補的向上缺口（gap-up zone = [前一日高點, 跳空日低點]）。
    若之後任一日低點 ≤ 前一日高點，即視為已回補。[規則 4 方法1 未補缺口]
    """
    gaps = []
    n = len(df)
    highs, lows = df["high"].values, df["low"].values
    for i in range(max(1, n - lookback), n):
        if lows[i] > highs[i - 1] * (1 + min_gap_pct / 100.0):
            bottom, top = highs[i - 1], lows[i]
            later = lows[i + 1:] if i + 1 < n else np.array([])
            if len(later) == 0 or later.min() > bottom:
                # 部分回補：缺口上緣下修為之後的最低點
                eff_top = min(top, later.min()) if len(later) else top
                gaps.append({"pos": i, "date": df.index[i], "top": float(eff_top),
                             "bottom": float(bottom)})
    return gaps


def add_indicators(df: pd.DataFrame, adr_len: int = 20, dv_len: int = 20,
                   ema_periods=EMA_PERIODS) -> pd.DataFrame:
    """在日線資料上加入策略所需全部欄位（全部為因果計算，無未來函數）。"""
    out = df[OHLCV].astype(float).copy()
    for p in ema_periods:
        out[f"ema{p}"] = ema(out["close"], p)
    out["adr_pct"] = adr_pct(out, adr_len)
    out["dvol"] = dollar_volume(out)
    out["avg_dvol"] = out["dvol"].rolling(dv_len).mean()
    out["avg_vol"] = out["volume"].rolling(dv_len).mean()
    out["wvol_pct"] = weekly_volatility_pct(out, 5)
    for name, n in (("perf_1w", 5), ("perf_1m", 21), ("perf_3m", 63), ("perf_6m", 126)):
        out[name] = (out["close"] / out["close"].shift(n) - 1.0) * 100.0
    out["high_52w"] = out["high"].rolling(252, min_periods=20).max()
    out["inside_day"] = inside_day(out)
    return out


def resample_ohlcv(df: pd.DataFrame, rule: str) -> pd.DataFrame:
    """分鐘 K 合成（例如 1m → 5m / 15m / 60m）。"""
    agg = {"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"}
    return df.resample(rule, label="left", closed="left", origin="start_day",
                       offset="9h30min").agg(agg).dropna(subset=["open"])
