"""
市場環境模組 [規則 六]

何時減少交易或降低風險：
  1. 自身連續被止損（最重要；由 RiskManager 依連虧筆數處理）
  2. QQQ、IWM 位置與走勢（本模組）
  3. 觀察名單中強勢股明顯轉弱、落後股增多（本模組）
"""
from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

from .indicators import add_indicators


@dataclass
class RegimeState:
    score: int
    multiplier: float
    allow_longs: bool
    allow_shorts: bool
    details: list[str] = field(default_factory=list)

    def summary(self) -> str:
        return (f"市場分數 {self.score:+d} → 風險乘數 ×{self.multiplier} | "
                f"多單{'✓' if self.allow_longs else '✗'} 空單{'✓' if self.allow_shorts else '✗'}\n"
                + "\n".join(self.details))


def index_trend_score(d: pd.DataFrame) -> tuple[int, str]:
    """指數趨勢分數 −2 ~ +2（d 已含 ema 欄位）。"""
    last = d.iloc[-1]
    rising21 = last.ema21 > d["ema21"].iloc[-6]
    if last.close > last.ema9 > last.ema21 and rising21:
        return 2, "強勢（價 > 9 > 21 EMA，21 上升）"
    if last.close > last.ema21:
        return 1, "偏多（價 > 21 EMA）"
    if last.close > last.ema50:
        return 0, "整理（21 與 50 EMA 之間）"
    if not rising21:
        return -2, "空頭（價 < 50 EMA 且 21 下降）"
    return -1, "偏弱（價 < 50 EMA）"


def assess_regime(benchmarks: dict[str, pd.DataFrame], leading_ratio: float | None = None,
                  lagging_ratio: float | None = None, prepared: bool = False) -> RegimeState:
    total, details = 0, []
    for sym, df in benchmarks.items():
        if df is None or len(df) < 60:
            continue
        d = df if prepared else add_indicators(df)
        s, txt = index_trend_score(d)
        total += s
        details.append(f"{sym}: {txt} ({s:+d})")
    if total >= 2:
        mult = 1.0
    elif total >= 0:
        mult = 0.75
    elif total >= -2:
        mult = 0.5
    else:
        mult = 0.25
    if leading_ratio is not None and lagging_ratio is not None:
        details.append(f"名單強弱：Leading {leading_ratio:.0%} / Lagging {lagging_ratio:.0%}")
        if lagging_ratio > 0.5 or leading_ratio < 0.15:
            mult *= 0.75
            details.append("落後股增多 / 強勢股轉弱 → 風險再 ×0.75")
    return RegimeState(score=total, multiplier=round(mult, 3),
                       allow_longs=total > -4, allow_shorts=total < 2, details=details)
