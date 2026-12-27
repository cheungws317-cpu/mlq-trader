"""
出場模組 [規則 五（出場規則）]

1. 至少達到 3R~5R，且 1 小時圖乖離過大時，先賣出約 15%
2. 持倉 2~3 天後，若仍在獲利，將止損移至成本價（Breakeven）
3. 剩餘倉位用「日線 9 EMA」作為主要移動止損（收盤跌破 9 EMA 出場）
4. 大行情中可放寬至 21 EMA
5. 做空時更傾向快速平倉（不硬等 EMA）

硬止損（初始止損 / 成本價）由券商端的 Stop 單執行，本模組不重複處理。
"""
from __future__ import annotations

import math

import pandas as pd

from .config import AppConfig
from .indicators import ema
from .models import ExitAction, Position, Side


class ExitManager:
    def __init__(self, cfg: AppConfig):
        self.cfg = cfg

    # ------------------------------------------------------------------
    def evaluate_daily(self, pos: Position, today: pd.Series, prev: pd.Series,
                       holding_days: int) -> list[ExitAction]:
        """
        每日收盤（或收盤前數分鐘）評估。today 需含 high/low/close/ema9/ema21/adr_pct。
        回傳動作依序執行；exit_all 之後的動作會被忽略。
        """
        if pos.side == Side.SHORT.value:
            return self._evaluate_short(pos, today, prev, holding_days)
        c = self.cfg.exits
        acts: list[ExitAction] = []
        close, high = float(today.close), float(today.high)
        pos.max_r = max(pos.max_r, pos.r_at(high))
        r_close = pos.r_at(close)

        # [5.1] 部分獲利：≥ partial_min_r 且乖離過大（回測以日線近似 1h 乖離）
        if not pos.partial_taken and r_close >= c.partial_min_r:
            adr = float(today.adr_pct) if pd.notna(today.adr_pct) else 0
            ext_adr = (close / float(today.ema9) - 1) * 100 / adr if adr > 0 else 0
            if ext_adr >= c.extension_daily_adr_mult:
                sh = max(1, math.floor(pos.shares * c.partial_sell_pct / 100))
                acts.append(ExitAction("partial", f"{r_close:.1f}R 且乖離 9EMA {ext_adr:.1f}×ADR，賣出 "
                                       f"{c.partial_sell_pct:.0f}%", price=close, shares=sh))

        # [5.2] 持倉 N 天後仍獲利 → 止損移至成本
        if holding_days >= c.breakeven_after_days and close > pos.entry_price and pos.stop < pos.entry_price:
            acts.append(ExitAction("move_stop", f"持倉 {holding_days} 天仍獲利，止損移至成本價",
                                   new_stop=pos.entry_price))

        # [5.3 / 5.4] 日線 EMA 移動止損
        ema_n = c.trail_ema
        if (c.widen_trail_after_r > 0 and pos.max_r >= c.widen_trail_after_r) or pos.trail_ema == c.wide_trail_ema:
            ema_n = c.wide_trail_ema
        level = float(today[f"ema{ema_n}"])
        if close > level:
            pos.trail_armed = True          # 收盤站上 EMA 後才啟動（避免回調買點本就在 9EMA 下方）
        elif pos.trail_armed and close < level:
            acts.append(ExitAction("exit_all", f"收盤 {close:.2f} 跌破日線 {ema_n} EMA {level:.2f}", price=close))
        return acts

    def _evaluate_short(self, pos: Position, today: pd.Series, prev: pd.Series,
                        holding_days: int) -> list[ExitAction]:
        """[5.5] 做空快速平倉：2R 回補一半、4R 全平、收盤站上前日高點立即出場。"""
        c = self.cfg.exits
        acts: list[ExitAction] = []
        low, close = float(today.low), float(today.close)
        rps = pos.risk_per_share
        pos.max_r = max(pos.max_r, pos.r_at(low))
        if pos.r_at(low) >= c.short_final_r:
            return [ExitAction("exit_all", f"空單達 {c.short_final_r}R 全部回補",
                               price=pos.entry_price - c.short_final_r * rps)]
        if not pos.partial_taken and pos.r_at(low) >= c.short_partial_r:
            sh = max(1, math.floor(pos.shares * c.short_partial_pct / 100))
            acts.append(ExitAction("partial", f"空單達 {c.short_partial_r}R 回補 {c.short_partial_pct:.0f}%",
                                   price=pos.entry_price - c.short_partial_r * rps, shares=sh))
        if holding_days >= c.breakeven_after_days and close < pos.entry_price and pos.stop > pos.entry_price:
            acts.append(ExitAction("move_stop", "空單持倉獲利，止損移至成本", new_stop=pos.entry_price))
        if holding_days >= 1 and close > float(prev.high):
            acts.append(ExitAction("exit_all", f"收盤站上前日高點 {float(prev.high):.2f}，快速平倉", price=close))
        elif close > float(today.ema9) and holding_days >= 1:
            acts.append(ExitAction("exit_all", "收盤站上 9 EMA，平倉", price=close))
        return acts

    # ------------------------------------------------------------------
    def evaluate_hourly_extension(self, pos: Position, hourly: pd.DataFrame, adr_pct: float) -> ExitAction | None:
        """[5.1] 即時模式：用 1 小時 K 判斷乖離（收盤距 1h EMA 超過 N × ADR%）。"""
        c = self.cfg.exits
        if pos.partial_taken or pos.side != Side.LONG.value or hourly is None or len(hourly) < c.extension_ema_1h:
            return None
        close = float(hourly["close"].iloc[-1])
        r_now = pos.r_at(close)
        if r_now < c.partial_min_r:
            return None
        e = float(ema(hourly["close"], c.extension_ema_1h).iloc[-1])
        ext = (close / e - 1) * 100
        if adr_pct > 0 and ext >= c.extension_1h_adr_mult * adr_pct:
            sh = max(1, math.floor(pos.shares * c.partial_sell_pct / 100))
            return ExitAction("partial", f"{r_now:.1f}R 且 1h 乖離 {ext:.1f}%（> {c.extension_1h_adr_mult}×ADR），"
                              f"賣出 {c.partial_sell_pct:.0f}%", price=close, shares=sh)
        return None
