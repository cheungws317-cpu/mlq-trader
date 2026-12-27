"""
交易日誌模組 [規則 7.3]（SQLite）

記錄：每筆訊號、待確認訂單、持倉（進場理由 / 止損 / 狀態）、每次成交
（進場 / 部分賣出 / 出場與原因）、R 倍數、資金曲線快照。
"""
from __future__ import annotations

import json
import sqlite3
import threading
from dataclasses import asdict
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd

from .models import OrderPlan, Position, Signal

SCHEMA = """
CREATE TABLE IF NOT EXISTS signals (
    id INTEGER PRIMARY KEY AUTOINCREMENT, ts TEXT, symbol TEXT, setup TEXT, side TEXT,
    entry REAL, stop REAL, stop_pct REAL, source TEXT, reason TEXT, status TEXT, payload TEXT);
CREATE TABLE IF NOT EXISTS pending_orders (
    id TEXT PRIMARY KEY, created TEXT, expires TEXT, symbol TEXT, status TEXT, payload TEXT, note TEXT);
CREATE TABLE IF NOT EXISTS positions (
    id TEXT PRIMARY KEY, symbol TEXT, side TEXT, setup TEXT, status TEXT,
    entry_ts TEXT, exit_ts TEXT, payload TEXT);
CREATE TABLE IF NOT EXISTS fills (
    id INTEGER PRIMARY KEY AUTOINCREMENT, position_id TEXT, ts TEXT, action TEXT,
    shares INTEGER, price REAL, pnl REAL, reason TEXT);
CREATE TABLE IF NOT EXISTS equity (ts TEXT PRIMARY KEY, equity REAL, note TEXT);
CREATE TABLE IF NOT EXISTS kv (k TEXT PRIMARY KEY, v TEXT);
"""


def _now() -> str:
    return datetime.now().isoformat(timespec="seconds")


def signal_from_dict(d: dict) -> Signal:
    d = dict(d)
    d.pop("stop_pct", None)
    d["timestamp"] = pd.Timestamp(d["timestamp"])
    return Signal(**d)


def plan_to_dict(p: OrderPlan) -> dict:
    d = asdict(p)
    d["signal"] = p.signal.to_dict()
    return d


def plan_from_dict(d: dict) -> OrderPlan:
    d = dict(d)
    d["signal"] = signal_from_dict(d["signal"])
    return OrderPlan(**d)


def position_to_json(p: Position) -> str:
    d = asdict(p)
    d["entry_date"] = str(p.entry_date)
    return json.dumps(d, default=str, ensure_ascii=False)


def position_from_json(s: str) -> Position:
    d = json.loads(s)
    d["entry_date"] = pd.Timestamp(d["entry_date"])
    return Position(**d)


class Journal:
    def __init__(self, db_path: str = "data/mlq.db"):
        Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(db_path, check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self.lock = threading.Lock()
        with self.lock:
            self.conn.executescript(SCHEMA)
            self.conn.commit()

    def _exec(self, sql: str, args=()):
        with self.lock:
            cur = self.conn.execute(sql, args)
            self.conn.commit()
            return cur

    # ---------------- key-value ----------------
    def get_kv(self, k: str, default=None):
        r = self._exec("SELECT v FROM kv WHERE k=?", (k,)).fetchone()
        return json.loads(r["v"]) if r else default

    def set_kv(self, k: str, v) -> None:
        self._exec("INSERT OR REPLACE INTO kv VALUES (?,?)", (k, json.dumps(v)))

    # ---------------- signals ----------------
    def add_signal(self, s: Signal, status: str = "new") -> int:
        cur = self._exec(
            "INSERT INTO signals (ts,symbol,setup,side,entry,stop,stop_pct,source,reason,status,payload)"
            " VALUES (?,?,?,?,?,?,?,?,?,?,?)",
            (str(s.timestamp), s.symbol, s.setup, s.side, s.entry, s.stop, s.stop_pct, s.source,
             s.reason, status, json.dumps(s.to_dict(), default=str, ensure_ascii=False)))
        return int(cur.lastrowid)

    def signal_exists_today(self, symbol: str, setup: str, side: str) -> bool:
        today = datetime.now().strftime("%Y-%m-%d")
        r = self._exec("SELECT 1 FROM signals WHERE symbol=? AND setup=? AND side=? AND substr(ts,1,10)=?"
                       " LIMIT 1", (symbol, setup, side, today)).fetchone()
        return r is not None

    def signals_df(self, limit: int = 500) -> pd.DataFrame:
        return pd.read_sql_query(f"SELECT id,ts,symbol,setup,side,entry,stop,stop_pct,source,reason,status "
                                 f"FROM signals ORDER BY id DESC LIMIT {int(limit)}", self.conn)

    # ---------------- pending orders（人工確認） ----------------
    def add_pending(self, plan: OrderPlan, expiry_minutes: int) -> str:
        exp = (datetime.now() + timedelta(minutes=expiry_minutes)).isoformat(timespec="seconds")
        self._exec("INSERT OR REPLACE INTO pending_orders VALUES (?,?,?,?,?,?,?)",
                   (plan.id, _now(), exp, plan.signal.symbol, "pending",
                    json.dumps(plan_to_dict(plan), default=str, ensure_ascii=False), ""))
        return plan.id

    def get_pending(self, pid: str) -> tuple[OrderPlan, dict] | None:
        r = self._exec("SELECT * FROM pending_orders WHERE id=?", (pid,)).fetchone()
        if not r:
            return None
        return plan_from_dict(json.loads(r["payload"])), dict(r)

    def list_pending(self, status: str = "pending") -> list[tuple[OrderPlan, dict]]:
        rows = self._exec("SELECT * FROM pending_orders WHERE status=? ORDER BY created DESC", (status,)).fetchall()
        return [(plan_from_dict(json.loads(r["payload"])), dict(r)) for r in rows]

    def set_pending_status(self, pid: str, status: str, note: str = "") -> None:
        self._exec("UPDATE pending_orders SET status=?, note=? WHERE id=?", (status, note, pid))

    def expire_pending(self) -> int:
        cur = self._exec("UPDATE pending_orders SET status='expired' WHERE status='pending' AND expires < ?",
                         (_now(),))
        return cur.rowcount

    # ---------------- positions ----------------
    def open_position(self, p: Position) -> None:
        self._exec("INSERT OR REPLACE INTO positions VALUES (?,?,?,?,?,?,?,?)",
                   (p.id, p.symbol, p.side, p.setup, "open", str(p.entry_date), None, position_to_json(p)))
        self.add_fill(p.id, "entry", p.initial_shares, p.entry_price, 0.0, p.reason)

    def update_position(self, p: Position) -> None:
        self._exec("UPDATE positions SET payload=? WHERE id=?", (position_to_json(p), p.id))

    def close_position(self, p: Position, exit_ts: str | None = None) -> None:
        self._exec("UPDATE positions SET status='closed', exit_ts=?, payload=? WHERE id=?",
                   (exit_ts or _now(), position_to_json(p), p.id))

    def open_positions(self) -> list[Position]:
        rows = self._exec("SELECT payload FROM positions WHERE status='open'").fetchall()
        return [position_from_json(r["payload"]) for r in rows]

    def add_fill(self, position_id: str, action: str, shares: int, price: float, pnl: float, reason: str) -> None:
        self._exec("INSERT INTO fills (position_id,ts,action,shares,price,pnl,reason) VALUES (?,?,?,?,?,?,?)",
                   (position_id, _now(), action, shares, price, pnl, reason))

    def fills_df(self) -> pd.DataFrame:
        return pd.read_sql_query("SELECT * FROM fills ORDER BY id", self.conn)

    def closed_trades_df(self) -> pd.DataFrame:
        rows = self._exec("SELECT payload, exit_ts FROM positions WHERE status='closed' ORDER BY exit_ts").fetchall()
        recs = []
        for r in rows:
            p = position_from_json(r["payload"])
            recs.append(trade_record(p, r["exit_ts"]))
        return pd.DataFrame(recs)

    # ---------------- equity ----------------
    def snapshot_equity(self, equity: float, note: str = "", ts: str | None = None) -> None:
        self._exec("INSERT OR REPLACE INTO equity VALUES (?,?,?)", (ts or _now(), equity, note))

    def equity_series(self) -> pd.Series:
        df = pd.read_sql_query("SELECT ts, equity FROM equity ORDER BY ts", self.conn)
        if df.empty:
            return pd.Series(dtype=float)
        return pd.Series(df["equity"].values, index=pd.to_datetime(df["ts"]))


def trade_record(p: Position, exit_ts) -> dict:
    """單筆交易彙總（含 R 倍數），回測與實盤共用。"""
    exited_shares = sum(e["shares"] for e in p.exits) or 1
    exit_avg = sum(e["shares"] * e["price"] for e in p.exits) / exited_shares if p.exits else float("nan")
    cost = p.entry_price * p.initial_shares
    return {
        "id": p.id, "symbol": p.symbol, "setup": p.setup, "side": p.side,
        "entry_date": str(p.entry_date), "exit_date": str(exit_ts),
        "entry": round(p.entry_price, 4), "exit_avg": round(exit_avg, 4),
        "initial_stop": p.initial_stop, "shares": p.initial_shares,
        "stop_pct": round(p.risk_per_share / p.entry_price * 100, 2),
        "pnl": round(p.realized_pnl, 2),
        "pnl_pct": round(p.realized_pnl / cost * 100, 2) if cost else 0.0,
        "r_multiple": round(p.realized_pnl / p.initial_risk, 2) if p.initial_risk else 0.0,
        "max_r": round(p.max_r, 2),
        "partial": p.partial_taken,
        "exit_reason": p.exits[-1]["reason"] if p.exits else "",
        "entry_reason": p.reason,
    }
