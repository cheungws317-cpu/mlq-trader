"""共用資料結構：每日設置、訊號、下單計畫、持倉、出場動作。"""
from __future__ import annotations

import uuid
from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any

import pandas as pd


class Side(str, Enum):
    LONG = "long"
    SHORT = "short"


class SetupType(str, Enum):
    PULLBACK = "pullback"     # 方法 1（優先）
    BREAKOUT = "breakout"     # 方法 2
    EP = "ep"                 # 方法 3


SETUP_PRIORITY = {SetupType.PULLBACK.value: 0, SetupType.BREAKOUT.value: 1, SetupType.EP.value: 2}


@dataclass
class DailySetup:
    """日線層級的設置（盤前產生），等待盤中觸發。

    levels 中的價位處於「偵測空間」：做多為原始價格；做空時為倒數價格
    （做空邏輯 = 對價格取倒數後套用相同多頭規則，見 signals.invert_ohlc）。
    display_levels 為真實價格，供顯示與通知。
    """
    symbol: str
    setup: str
    side: str
    date: pd.Timestamp
    adr_pct: float
    score: float
    levels: dict[str, float] = field(default_factory=dict)
    display_levels: dict[str, float] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)

    @property
    def key(self) -> str:
        return f"{self.symbol}|{self.setup}|{self.side}"


@dataclass
class Signal:
    """可執行的進場訊號（價格皆為真實價格）。"""
    symbol: str
    setup: str
    side: str
    timestamp: pd.Timestamp
    entry: float
    stop: float
    stop_type: str            # LOD / TRIGGER_BAR / MIN_STOP
    adr_pct: float
    timeframe: str = "5m"
    reason: str = ""
    score: float = 0.0
    source: str = "internal"  # internal / tradingview / backtest
    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def risk_per_share(self) -> float:
        return abs(self.entry - self.stop)

    @property
    def stop_pct(self) -> float:
        return self.risk_per_share / self.entry * 100.0

    def to_dict(self) -> dict:
        d = asdict(self)
        d["timestamp"] = str(self.timestamp)
        d["stop_pct"] = round(self.stop_pct, 3)
        return d


@dataclass
class OrderPlan:
    """風險模組依公式算出的下單計畫。"""
    signal: Signal
    shares: int
    position_value: float
    risk_amount: float          # 實際承擔的 1R 金額
    risk_pct_target: float      # 目標風險 %
    risk_pct_actual: float      # 受倉位上限影響後的實際風險 %
    equity: float
    approved: bool
    rejections: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    id: str = field(default_factory=lambda: uuid.uuid4().hex[:10])

    def summary(self) -> str:
        s = self.signal
        head = "✅ 可下單" if self.approved else "⛔ 拒絕"
        lines = [
            f"{head} {s.symbol} [{s.setup.upper()} / {s.side}]",
            f"進場 {s.entry:.2f} | 止損 {s.stop:.2f} ({s.stop_type}, {s.stop_pct:.2f}%) | ADR {s.adr_pct:.1f}%",
            f"股數 {self.shares} | 部位 ${self.position_value:,.0f} | 1R = ${self.risk_amount:,.2f} "
            f"({self.risk_pct_actual:.2f}% 權益)",
            f"理由：{s.reason}",
        ]
        if self.rejections:
            lines.append("拒絕原因：" + "; ".join(self.rejections))
        if self.warnings:
            lines.append("提醒：" + "; ".join(self.warnings))
        return "\n".join(lines)


@dataclass
class Position:
    symbol: str
    side: str
    setup: str
    entry_date: pd.Timestamp
    entry_price: float
    shares: int
    stop: float
    initial_stop: float
    reason: str = ""
    initial_shares: int = 0
    partial_taken: bool = False
    breakeven_moved: bool = False
    trail_armed: bool = False
    trail_ema: int = 9
    max_r: float = 0.0
    realized_pnl: float = 0.0
    entry_index: int = -1           # 回測用
    id: str = field(default_factory=lambda: uuid.uuid4().hex[:10])
    broker_refs: dict[str, Any] = field(default_factory=dict)
    exits: list[dict] = field(default_factory=list)

    def __post_init__(self):
        if not self.initial_shares:
            self.initial_shares = self.shares

    @property
    def sign(self) -> int:
        return 1 if self.side == Side.LONG.value else -1

    @property
    def risk_per_share(self) -> float:
        return abs(self.entry_price - self.initial_stop)

    @property
    def initial_risk(self) -> float:
        return self.risk_per_share * self.initial_shares

    def r_at(self, price: float) -> float:
        if self.risk_per_share <= 0:
            return 0.0
        return self.sign * (price - self.entry_price) / self.risk_per_share


@dataclass
class ExitAction:
    kind: str                    # partial / move_stop / exit_all
    reason: str
    price: float | None = None
    shares: int = 0
    new_stop: float | None = None
