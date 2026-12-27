"""
Alpaca 券商介面（REST API，免第三方 SDK）。

環境變數：ALPACA_API_KEY / ALPACA_API_SECRET（名稱可在設定檔修改）
使用 OTO（One-Triggers-Other）訂單：進場 stop_limit 成交後自動掛止損。
"""
from __future__ import annotations

import os
from typing import Any

import requests

from .base import Broker, BrokerFill


class AlpacaBroker(Broker):  # pragma: no cover - 需 API 金鑰
    name = "alpaca"

    def __init__(self, cfg, limit_offset_pct: float = 0.3):
        self.base = cfg.base_url.rstrip("/")
        self.offset = limit_offset_pct / 100.0
        key, secret = os.getenv(cfg.key_env), os.getenv(cfg.secret_env)
        if not key or not secret:
            raise RuntimeError(f"請設定環境變數 {cfg.key_env} / {cfg.secret_env}")
        self.h = {"APCA-API-KEY-ID": key, "APCA-API-SECRET-KEY": secret}

    def _req(self, method, path, **kw):
        r = requests.request(method, f"{self.base}{path}", headers=self.h, timeout=15, **kw)
        r.raise_for_status()
        return r.json() if r.content else {}

    def get_equity(self) -> float:
        return float(self._req("GET", "/v2/account")["equity"])

    def get_positions(self) -> dict[str, int]:
        return {p["symbol"]: int(float(p["qty"])) for p in self._req("GET", "/v2/positions")}

    def place_entry_with_stop(self, symbol, side, shares, entry, stop) -> dict[str, Any]:
        lmt = entry * (1 + self.offset) if side == "long" else entry * (1 - self.offset)
        body = {"symbol": symbol.split(":")[-1], "qty": str(shares),
                "side": "buy" if side == "long" else "sell", "type": "stop_limit",
                "time_in_force": "day", "stop_price": f"{entry:.2f}", "limit_price": f"{lmt:.2f}",
                "order_class": "oto", "stop_loss": {"stop_price": f"{stop:.2f}"}}
        o = self._req("POST", "/v2/orders", json=body)
        stop_id = next((leg["id"] for leg in o.get("legs") or []), None)
        return {"entry_id": o["id"], "stop_id": stop_id}

    def modify_stop(self, symbol, refs, new_stop, new_qty=None) -> None:
        if refs.get("stop_id"):
            body = {"stop_price": f"{new_stop:.2f}"}
            if new_qty:
                body["qty"] = str(new_qty)
            self._req("PATCH", f"/v2/orders/{refs['stop_id']}", json=body)

    def close(self, symbol, side, shares, refs=None, price_hint=None) -> BrokerFill | None:
        o = self._req("DELETE", f"/v2/positions/{symbol.split(':')[-1]}", params={"qty": str(shares)})
        return BrokerFill(symbol, side, "exit", shares, float(o.get("filled_avg_price") or price_hint or 0), refs or {})
