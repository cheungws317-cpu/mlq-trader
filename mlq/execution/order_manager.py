"""
訂單管理：人工確認（manual）/ 嚴格風控自動（auto）兩種模式，並負責把出場動作同步到券商與日誌。
"""
from __future__ import annotations

import logging
from datetime import datetime

import pandas as pd

from ..config import AppConfig
from ..journal import Journal
from ..models import ExitAction, OrderPlan, Position
from ..notifier import Notifier
from .base import Broker, BrokerFill

log = logging.getLogger(__name__)


class OrderManager:
    def __init__(self, cfg: AppConfig, broker: Broker, journal: Journal, notifier: Notifier):
        self.cfg, self.broker, self.journal, self.notifier = cfg, broker, journal, notifier

    # ---------------- 計數 ----------------
    def orders_today(self) -> int:
        d = self.journal.get_kv("orders_today", {})
        return int(d.get(datetime.now().strftime("%Y-%m-%d"), 0))

    def _inc_orders_today(self) -> None:
        key = datetime.now().strftime("%Y-%m-%d")
        d = self.journal.get_kv("orders_today", {})
        self.journal.set_kv("orders_today", {key: int(d.get(key, 0)) + 1})

    # ---------------- 進場 ----------------
    def submit(self, plan: OrderPlan) -> str:
        """回傳狀態：rejected / pending / executed / error"""
        if not plan.approved:
            self.notifier.send("訊號被風控拒絕", plan.summary())
            return "rejected"
        if self.cfg.execution.mode == "manual":
            pid = self.journal.add_pending(plan, self.cfg.execution.order_expiry_minutes)
            self.notifier.send(
                f"待確認下單 {plan.signal.symbol}",
                plan.summary() + f"\n\n確認：python main.py approve {pid}  或在儀表板「待確認訂單」按下確認"
                f"\n（{self.cfg.execution.order_expiry_minutes} 分鐘後失效）")
            return "pending"
        try:
            self.execute(plan)
            return "executed"
        except Exception as exc:  # noqa: BLE001
            log.exception("自動下單失敗")
            self.notifier.send("下單失敗", f"{plan.signal.symbol}: {exc}")
            return "error"

    def approve(self, pid: str) -> Position | None:
        self.journal.expire_pending()
        got = self.journal.get_pending(pid)
        if not got:
            raise KeyError(f"找不到待確認訂單 {pid}")
        plan, row = got
        if row["status"] != "pending":
            raise ValueError(f"訂單狀態為 {row['status']}，無法確認")
        pos = self.execute(plan)
        self.journal.set_pending_status(pid, "approved")
        return pos

    def reject(self, pid: str, note: str = "") -> None:
        self.journal.set_pending_status(pid, "rejected", note)

    def execute(self, plan: OrderPlan) -> Position:
        s = plan.signal
        refs = self.broker.place_entry_with_stop(s.symbol, s.side, plan.shares, s.entry, s.stop)
        fill = float(refs.get("fill_price", s.entry))
        pos = Position(symbol=s.symbol, side=s.side, setup=s.setup, entry_date=pd.Timestamp.now(),
                       entry_price=fill, shares=plan.shares, stop=s.stop, initial_stop=s.stop,
                       reason=s.reason, trail_ema=self.cfg.exits.trail_ema, broker_refs=refs)
        self.journal.open_position(pos)
        self._inc_orders_today()
        self.notifier.send(f"已下單 {s.symbol}", plan.summary() + f"\n券商單號：{refs}")
        return pos

    # ---------------- 出場 ----------------
    def _record_exit(self, pos: Position, shares: int, price: float, reason: str, action: str) -> None:
        pnl = pos.sign * shares * (price - pos.entry_price)
        pos.realized_pnl += pnl
        pos.shares -= shares
        pos.exits.append({"ts": str(pd.Timestamp.now()), "shares": shares, "price": price,
                          "reason": reason, "r": round(pos.r_at(price), 2)})
        self.journal.add_fill(pos.id, action, shares, price, pnl, reason)

    def apply_exit(self, pos: Position, act: ExitAction, price_hint: float | None = None) -> bool:
        """執行出場動作；回傳部位是否已全部平倉。"""
        if act.kind == "move_stop" and act.new_stop is not None:
            better = act.new_stop > pos.stop if pos.side == "long" else act.new_stop < pos.stop
            if better:
                self.broker.modify_stop(pos.symbol, pos.broker_refs, act.new_stop)
                pos.stop = act.new_stop
                pos.breakeven_moved = abs(act.new_stop - pos.entry_price) < 1e-6 or pos.breakeven_moved
                self.journal.update_position(pos)
                self.notifier.send(f"移動止損 {pos.symbol}", f"{act.reason} → {act.new_stop:.2f}")
            return False
        if act.kind == "partial" and act.shares > 0 and act.shares < pos.shares:
            fill = self.broker.close(pos.symbol, pos.side, act.shares, pos.broker_refs, act.price or price_hint)
            px = fill.price if fill else (act.price or price_hint or pos.entry_price)
            self._record_exit(pos, act.shares, px, act.reason, "partial")
            pos.partial_taken = True
            if self.broker.name == "alpaca":
                self.broker.modify_stop(pos.symbol, pos.broker_refs, pos.stop, pos.shares)
            self.journal.update_position(pos)
            self.notifier.send(f"部分獲利 {pos.symbol}", f"{act.reason}\n賣出 {act.shares} 股 @ {px:.2f}")
            return False
        if act.kind in ("exit_all", "partial"):
            fill = self.broker.close(pos.symbol, pos.side, pos.shares, pos.broker_refs, act.price or price_hint)
            px = fill.price if fill else (act.price or price_hint or pos.entry_price)
            self._record_exit(pos, pos.shares, px, act.reason, "exit")
            self.journal.close_position(pos)
            self.notifier.send(f"平倉 {pos.symbol}",
                               f"{act.reason}\n@ {px:.2f}，本筆 {pos.realized_pnl / pos.initial_risk:+.2f}R"
                               f"（${pos.realized_pnl:,.2f}）")
            return True
        return False

    def sync_fills(self, prices: dict[str, float] | None = None) -> list[Position]:
        """處理券商端被動成交（硬止損觸發）並與日誌對帳。"""
        closed = []
        open_pos = {p.symbol: p for p in self.journal.open_positions()}
        fills: list[BrokerFill] = self.broker.poll_fills(prices)
        for f in fills:
            p = open_pos.get(f.symbol)
            if p and f.action == "stop":
                self._record_exit(p, p.shares, f.price, "觸及硬止損", "stop")
                self.journal.close_position(p)
                closed.append(p)
                self.notifier.send(f"止損出場 {p.symbol}", f"@ {f.price:.2f}，{p.realized_pnl / p.initial_risk:+.2f}R")
        if self.broker.name != "paper":
            try:
                held = self.broker.get_positions()
            except Exception as exc:  # noqa: BLE001
                log.warning("對帳失敗：%s", exc)
                return closed
            for sym, p in open_pos.items():
                if p in closed:
                    continue
                if held.get(sym.split(":")[-1], 0) == 0:
                    self._record_exit(p, p.shares, p.stop, "券商端已無部位（推定止損成交）", "stop")
                    self.journal.close_position(p)
                    closed.append(p)
                    self.notifier.send(f"對帳：{sym} 已平倉", "推定為止損成交，請至券商確認實際成交價")
        return closed
