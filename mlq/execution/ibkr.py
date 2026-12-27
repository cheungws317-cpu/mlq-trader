"""
Interactive Brokers 券商介面（TWS / IB Gateway）。

需安裝：pip install ib_async        （ib_insync 的社群延續版；也相容 ib_insync）
TWS 設定：Edit → Global Configuration → API → Settings
  ☑ Enable ActiveX and Socket Clients、取消 Read-Only API、Socket port 7497（模擬）/7496（實盤）

下單結構（父子單，進場當下立即掛好硬止損 [規則 5]）：
  父單：BUY STP LMT（觸發價 = 訊號進場價，限價 = 進場價 × (1 + offset)）
  子單：SELL STP GTC（止損價），parentId 綁定，父單成交後自動生效
"""
from __future__ import annotations

import logging
from typing import Any

from .base import Broker, BrokerFill

log = logging.getLogger(__name__)

try:  # pragma: no cover - 需安裝第三方套件
    from ib_async import IB, MarketOrder, Stock, StopLimitOrder, StopOrder
except ImportError:  # pragma: no cover
    try:
        from ib_insync import IB, MarketOrder, Stock, StopLimitOrder, StopOrder
    except ImportError:
        IB = None


class IBKRBroker(Broker):  # pragma: no cover - 需連線 TWS 才能測試
    name = "ibkr"

    def __init__(self, cfg, limit_offset_pct: float = 0.3):
        if IB is None:
            raise RuntimeError("請先安裝 ib_async：pip install ib_async")
        self.cfg = cfg
        self.offset = limit_offset_pct / 100.0
        self.ib = IB()

    def connect(self) -> None:
        if not self.ib.isConnected():
            self.ib.connect(self.cfg.host, self.cfg.port, clientId=self.cfg.client_id, timeout=10)
            log.info("已連線 IBKR %s:%s", self.cfg.host, self.cfg.port)

    def disconnect(self) -> None:
        if self.ib.isConnected():
            self.ib.disconnect()

    def _contract(self, symbol: str):
        c = Stock(symbol.split(":")[-1], "SMART", "USD")
        self.ib.qualifyContracts(c)
        return c

    def get_equity(self) -> float:
        self.connect()
        for v in self.ib.accountSummary(self.cfg.account or ""):
            if v.tag == "NetLiquidation" and v.currency == "USD":
                return float(v.value)
        raise RuntimeError("無法取得 NetLiquidation")

    def get_positions(self) -> dict[str, int]:
        self.connect()
        return {p.contract.symbol: int(p.position) for p in self.ib.positions(self.cfg.account or "")
                if p.position}

    def place_entry_with_stop(self, symbol, side, shares, entry, stop) -> dict[str, Any]:
        self.connect()
        c = self._contract(symbol)
        action, reverse = ("BUY", "SELL") if side == "long" else ("SELL", "BUY")
        lmt = entry * (1 + self.offset) if side == "long" else entry * (1 - self.offset)
        parent = StopLimitOrder(action, shares, round(lmt, 2), round(entry, 2),
                                orderId=self.ib.client.getReqId(), transmit=False, tif="DAY")
        child = StopOrder(reverse, shares, round(stop, 2), orderId=self.ib.client.getReqId(),
                          parentId=parent.orderId, transmit=True, tif="GTC")
        if self.cfg.account:
            parent.account = child.account = self.cfg.account
        self.ib.placeOrder(c, parent)
        self.ib.placeOrder(c, child)
        self.ib.sleep(1)
        return {"entry_id": parent.orderId, "stop_id": child.orderId}

    def _find_trade(self, order_id):
        for t in self.ib.openTrades():
            if t.order.orderId == order_id:
                return t
        return None

    def modify_stop(self, symbol, refs, new_stop, new_qty=None) -> None:
        self.connect()
        t = self._find_trade(refs.get("stop_id"))
        if t is None:
            log.warning("%s 找不到止損單 %s", symbol, refs.get("stop_id"))
            return
        t.order.auxPrice = round(new_stop, 2)
        if new_qty:
            t.order.totalQuantity = new_qty
        self.ib.placeOrder(t.contract, t.order)

    def close(self, symbol, side, shares, refs=None, price_hint=None) -> BrokerFill | None:
        self.connect()
        c = self._contract(symbol)
        action = "SELL" if side == "long" else "BUY"
        trade = self.ib.placeOrder(c, MarketOrder(action, shares))
        for _ in range(20):
            self.ib.sleep(0.5)
            if trade.isDone():
                break
        px = trade.orderStatus.avgFillPrice or price_hint or 0.0
        # 部分平倉後同步調整止損單股數；全平則取消止損單
        held = abs(self.get_positions().get(symbol.split(":")[-1], 0))
        if refs and refs.get("stop_id"):
            st = self._find_trade(refs["stop_id"])
            if st is not None:
                if held == 0:
                    self.ib.cancelOrder(st.order)
                else:
                    self.modify_stop(symbol, refs, st.order.auxPrice, held)
        return BrokerFill(symbol, side, "exit", shares, float(px), refs or {})
