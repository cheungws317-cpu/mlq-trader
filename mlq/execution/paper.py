"""
模擬盤券商（Paper Trading）。

- 進場：假設在訊號觸發價成交（訊號即代表價格已漲過觸發價）。
- 止損：每次 poll_fills(prices) 時檢查最新價，觸及即以止損價成交。
- 狀態存於 JSON，重啟後延續。
"""
from __future__ import annotations

import json
import threading
import uuid
from pathlib import Path
from typing import Any

from .base import Broker, BrokerFill


class PaperBroker(Broker):
    name = "paper"

    def __init__(self, state_file: str = "data/paper_state.json", initial_cash: float = 10_000.0):
        self.path = Path(state_file)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        if self.path.exists():
            self.state = json.loads(self.path.read_text())
        else:
            self.state = {"cash": initial_cash, "positions": {}, "last_prices": {}}
            self._save()

    def _save(self):
        self.path.write_text(json.dumps(self.state, indent=2))

    def get_equity(self) -> float:
        eq = self.state["cash"]
        for sym, p in self.state["positions"].items():
            px = self.state["last_prices"].get(sym, p["avg_price"])
            eq += p["qty"] * px
        return round(eq, 2)

    def get_positions(self) -> dict[str, int]:
        return {s: p["qty"] for s, p in self.state["positions"].items() if p["qty"]}

    def place_entry_with_stop(self, symbol, side, shares, entry, stop) -> dict[str, Any]:
        with self._lock:
            sign = 1 if side == "long" else -1
            pos = self.state["positions"].get(symbol, {"qty": 0, "avg_price": entry, "stop": stop, "side": side})
            pos["avg_price"] = entry if pos["qty"] == 0 else \
                (pos["avg_price"] * abs(pos["qty"]) + entry * shares) / (abs(pos["qty"]) + shares)
            pos["qty"] += sign * shares
            pos["stop"] = stop
            pos["side"] = side
            self.state["positions"][symbol] = pos
            self.state["cash"] -= sign * shares * entry
            self.state["last_prices"][symbol] = entry
            self._save()
            return {"entry_id": uuid.uuid4().hex[:8], "stop_id": uuid.uuid4().hex[:8], "fill_price": entry}

    def modify_stop(self, symbol, refs, new_stop, new_qty=None) -> None:
        with self._lock:
            if symbol in self.state["positions"]:
                self.state["positions"][symbol]["stop"] = new_stop
                self._save()

    def close(self, symbol, side, shares, refs=None, price_hint=None) -> BrokerFill | None:
        with self._lock:
            pos = self.state["positions"].get(symbol)
            if not pos or pos["qty"] == 0:
                return None
            px = price_hint or self.state["last_prices"].get(symbol, pos["avg_price"])
            sign = 1 if pos["qty"] > 0 else -1
            shares = min(shares, abs(pos["qty"]))
            pos["qty"] -= sign * shares
            self.state["cash"] += sign * shares * px
            if pos["qty"] == 0:
                del self.state["positions"][symbol]
            self._save()
            return BrokerFill(symbol, side, "exit", shares, px, refs or {})

    def poll_fills(self, prices: dict[str, float] | None = None) -> list[BrokerFill]:
        fills = []
        if not prices:
            return fills
        with self._lock:
            self.state["last_prices"].update(prices)
            for sym, pos in list(self.state["positions"].items()):
                px = prices.get(sym)
                if px is None or pos["qty"] == 0:
                    continue
                hit = (pos["qty"] > 0 and px <= pos["stop"]) or (pos["qty"] < 0 and px >= pos["stop"])
                if hit:
                    sign = 1 if pos["qty"] > 0 else -1
                    qty = abs(pos["qty"])
                    self.state["cash"] += sign * qty * pos["stop"]
                    fills.append(BrokerFill(sym, pos["side"], "stop", qty, pos["stop"]))
                    del self.state["positions"][sym]
            self._save()
        return fills
