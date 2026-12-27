"""
TradingView Webhook 接收伺服器 [規則 7.2]（FastAPI）

TradingView Alert 訊息範例（JSON）：
{
  "passphrase": "YOUR-SECRET",
  "symbol": "{{ticker}}",
  "setup": "pullback",          // pullback | breakout | ep
  "side": "long",               // long | short
  "entry": {{close}},
  "stop": 123.45,
  "stop_type": "LOD",
  "adr_pct": 6.2,
  "timeframe": "{{interval}}",
  "reason": "TV Pullback Alert"
}

收到後會：
  1. 驗證 passphrase（與可選的 TradingView 官方 IP 白名單）
  2. 轉成 Signal 送進 TradingEngine.handle_signal()
  3. 通過風控後依 execution.mode 寫入待確認清單或自動下單
"""
from __future__ import annotations

import logging
from typing import Literal

import pandas as pd
from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, Field

from . import DISCLAIMER
from .engine import TradingEngine
from .models import Signal

log = logging.getLogger(__name__)


class TVAlertPayload(BaseModel):
    passphrase: str
    symbol: str
    setup: Literal["pullback", "breakout", "ep"]
    side: Literal["long", "short"] = "long"
    entry: float = Field(..., gt=0)
    stop: float = Field(..., gt=0)
    stop_type: str = "LOD"
    adr_pct: float = 0.0
    timeframe: str = "5m"
    reason: str = "TradingView Alert"


def create_app(engine: TradingEngine) -> FastAPI:
    app = FastAPI(title="MLQ Trader Webhook", description=DISCLAIMER)

    @app.get("/health")
    def health():
        return {"status": "ok", "mode": engine.cfg.execution.mode, "broker": engine.broker.name}

    @app.post("/webhook/tradingview")
    async def receive_tv_alert(payload: TVAlertPayload, request: Request):
        wcfg = engine.cfg.webhook
        if wcfg.enforce_ip_allowlist:
            client_ip = request.client.host if request.client else ""
            if client_ip not in wcfg.allowed_ips:
                raise HTTPException(status_code=403, detail=f"IP {client_ip} 不在允許名單內")
        if payload.passphrase != wcfg.passphrase:
            raise HTTPException(status_code=401, detail="passphrase 錯誤")

        sig = Signal(
            symbol=payload.symbol,
            setup=payload.setup,
            side=payload.side,
            timestamp=pd.Timestamp.now(tz="America/New_York"),
            entry=payload.entry,
            stop=payload.stop,
            stop_type=payload.stop_type,
            adr_pct=payload.adr_pct,
            timeframe=payload.timeframe,
            reason=payload.reason,
            source="tradingview",
        )
        plan, status = engine.handle_signal(sig)
        return {
            "status": status,
            "plan_id": plan.id,
            "approved": plan.approved,
            "shares": plan.shares,
            "position_value": plan.position_value,
            "risk_amount": plan.risk_amount,
            "rejections": plan.rejections,
            "warnings": plan.warnings,
        }

    return app
