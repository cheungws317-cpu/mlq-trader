"""
風險與倉位計算模組 [規則 1.1、五（倉位）、六]

倉位公式（嚴格依規則倒推）：
    Position Size ($) = (帳戶本金 × 單筆風險%) ÷ 止損距離%
    範例：1 萬美元、風險 0.5%（$50）、止損 2.5% → 倉位 $2,000
等價於：股數 = 風險金額 ÷ 每股止損距離。
"""
from __future__ import annotations

import math
from pathlib import Path

from .config import AppConfig
from .models import OrderPlan, Signal
from .signals import max_stop_pct


def position_size_dollars(capital: float, risk_pct: float, stop_pct: float) -> float:
    """[規則 5] 規格書公式原樣實作。"""
    if stop_pct <= 0:
        raise ValueError("止損距離必須 > 0")
    return capital * (risk_pct / 100.0) / (stop_pct / 100.0)


def losing_streak(r_multiples: list[float], scratch_r: float = 0.1) -> int:
    """目前連續虧損筆數（|R| < scratch_r 的打平單略過，不中斷也不累計）。"""
    streak = 0
    for r in reversed(r_multiples):
        if abs(r) < scratch_r:
            continue
        if r < 0:
            streak += 1
        else:
            break
    return streak


class RiskManager:
    def __init__(self, cfg: AppConfig):
        self.cfg = cfg

    # ------------------------------------------------------------------
    def current_risk_pct(self, equity: float, initial_capital: float, streak: int = 0,
                         regime_multiplier: float = 1.0) -> tuple[float, list[str]]:
        """
        動態單筆風險 %：
          - 基準 0.5%（可調 0.2%~1%）
          - [1.1] 帳戶獲利達門檻後降為 late_stage（例如 0.3%）
          - [6] 連虧自動降低風險（最重要訊號）
          - [6] 市場環境（QQQ/IWM、名單強弱）乘數
        """
        r = self.cfg.risk
        notes = []
        base = r.risk_per_trade_pct
        if r.late_stage_after_gain_pct > 0 and equity >= initial_capital * (1 + r.late_stage_after_gain_pct / 100):
            if r.late_stage_risk_pct < base:
                base = r.late_stage_risk_pct
                notes.append(f"帳戶獲利 ≥ {r.late_stage_after_gain_pct:.0f}%，後期風險降至 {base}%")
        mult = 1.0
        for n, m in sorted(r.losing_streak_rules, key=lambda x: x[0]):
            if streak >= n:
                mult = float(m)
        if mult < 1:
            notes.append(f"連虧 {streak} 筆 → 風險 × {mult}")
        if regime_multiplier < 1:
            notes.append(f"市場環境 → 風險 × {regime_multiplier}")
        pct = base * mult * (regime_multiplier if r.use_market_regime else 1.0)
        pct = min(max(pct, r.min_risk_pct), r.max_risk_pct)
        return round(pct, 4), notes

    # ------------------------------------------------------------------
    def portfolio_blocks(self, open_positions: int, daily_pnl_pct: float,
                         orders_today: int = 0) -> list[str]:
        """組合層級的阻擋條件（任何一項成立就不開新倉）。"""
        r, ex = self.cfg.risk, self.cfg.execution
        blocks = []
        if Path(ex.kill_switch_file).exists():
            blocks.append(f"Kill switch 啟用（{ex.kill_switch_file} 存在）")
        if open_positions >= r.max_positions:
            blocks.append(f"已達最大持倉數 {r.max_positions}")
        if daily_pnl_pct <= -abs(r.max_daily_loss_pct):
            blocks.append(f"當日虧損 {daily_pnl_pct:.2f}% 已達上限 {r.max_daily_loss_pct}%")
        if ex.mode == "auto" and orders_today >= ex.auto_max_orders_per_day:
            blocks.append(f"自動模式當日下單已達 {ex.auto_max_orders_per_day} 筆")
        return blocks

    # ------------------------------------------------------------------
    def size_position(self, signal: Signal, equity: float, risk_pct: float,
                      open_exposure: float = 0.0, open_positions: int = 0,
                      daily_pnl_pct: float = 0.0, orders_today: int = 0,
                      buying_power: float | None = None, extra_notes: list[str] | None = None) -> OrderPlan:
        r = self.cfg.risk
        rejections, warnings = [], list(extra_notes or [])

        # 永遠先有止損才進場 [規則 1.2]
        if signal.stop <= 0 or signal.risk_per_share <= 0:
            rejections.append("無有效止損")
        if signal.side == "long" and signal.stop >= signal.entry:
            rejections.append("多單止損必須低於進場價")
        if signal.side == "short" and signal.stop <= signal.entry:
            rejections.append("空單止損必須高於進場價")
        if signal.side == "short" and not r.allow_short:
            rejections.append("設定不允許做空")

        # 止損硬上限 [規則 5]（容許 0.05% tick 誤差）
        limit = max_stop_pct(signal.adr_pct, r) if signal.adr_pct > 0 else r.max_stop_pct
        if signal.stop_pct > limit + 0.05:
            rejections.append(f"止損 {signal.stop_pct:.2f}% 超過上限 {limit:.2f}%"
                              f"（min(3%, 0.5×ADR {signal.adr_pct:.1f}%)）")

        rejections += self.portfolio_blocks(open_positions, daily_pnl_pct, orders_today)

        risk_amount_target = equity * risk_pct / 100.0
        shares = math.floor(risk_amount_target / signal.risk_per_share) if signal.risk_per_share > 0 else 0

        # 單一部位、總曝險、購買力上限
        caps = {
            "單一部位上限": equity * r.max_position_pct / 100.0,
            "總曝險上限": equity * r.max_total_exposure_pct / 100.0 - open_exposure,
        }
        if buying_power is not None:
            caps["購買力"] = buying_power
        for name, cap in caps.items():
            max_sh = math.floor(max(cap, 0) / signal.entry)
            if shares > max_sh:
                warnings.append(f"受「{name}」限制，股數 {shares} → {max_sh}")
                shares = max_sh
        if shares < 1 and not rejections:
            rejections.append("計算股數 < 1（權益或曝險空間不足）")

        value = shares * signal.entry
        risk_amount = shares * signal.risk_per_share
        plan = OrderPlan(
            signal=signal, shares=int(max(shares, 0)), position_value=round(value, 2),
            risk_amount=round(risk_amount, 2), risk_pct_target=risk_pct,
            risk_pct_actual=round(risk_amount / equity * 100, 4) if equity else 0.0,
            equity=equity, approved=not rejections, rejections=rejections, warnings=warnings,
        )
        return plan
