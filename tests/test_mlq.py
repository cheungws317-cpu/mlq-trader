"""MLQ Trader 核心模組單元與整合測試。"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from mlq.backtest import Backtester
from mlq.config import AppConfig
from mlq.data import CSVProvider
from mlq.engine import TradingEngine
from mlq.execution.order_manager import OrderManager
from mlq.execution.paper import PaperBroker
from mlq.exits import ExitManager
from mlq.indicators import add_indicators, anchored_vwap, unfilled_gaps
from mlq.journal import Journal
from mlq.models import DailySetup, Position, SetupType, Side, Signal
from mlq.notifier import Notifier
from mlq.performance import compute_stats, max_drawdown
from mlq.planner import EdgeAssumption, monte_carlo, solve_required_risk
from mlq.regime import assess_regime
from mlq.risk import RiskManager, losing_streak, position_size_dollars
from mlq.scanner import LEADING, Scanner
from mlq.signals import IntradayTrigger, SetupDetector, compute_stop, invert_ohlc
from mlq.watchlist import export_tradingview_watchlist, parse_tradingview_watchlist
from mlq.webhook import create_app


def _make_daily(closes: list[float], vol: float = 2_000_000, spread: float = 0.04,
                start: str = "2024-01-02") -> pd.DataFrame:
    idx = pd.bdate_range(start, periods=len(closes))
    c = np.array(closes, dtype=float)
    o = np.r_[c[0], c[:-1]]
    h = np.maximum(o, c) * (1 + spread / 2)
    l = np.minimum(o, c) * (1 - spread / 2)
    return pd.DataFrame({"open": o, "high": h, "low": l, "close": c,
                         "volume": np.full(len(c), vol)}, index=idx)


def _make_intraday(rows: list[tuple[float, float, float, float, float]],
                   day: str = "2024-06-10", freq: str = "5min") -> pd.DataFrame:
    idx = pd.date_range(f"{day} 09:30", periods=len(rows), freq=freq, tz="America/New_York")
    return pd.DataFrame(rows, columns=["open", "high", "low", "close", "volume"], index=idx)


# ------------------------------------------------------------------
# 1. 倉位公式與風控 [規則 1.1 / 5 / 6]
# ------------------------------------------------------------------
def test_position_sizing_exact_formula():
    # 範例：1 萬美元、風險 0.5% ($50)、止損 2.5% → 倉位 = $2,000
    dollars = position_size_dollars(10_000, 0.5, 2.5)
    assert math.isclose(dollars, 2_000.0, rel_tol=1e-6)

    cfg = AppConfig()
    rm = RiskManager(cfg)
    sig = Signal("NVDA", "pullback", "long", pd.Timestamp("2024-06-10"),
                 entry=100.0, stop=97.5, stop_type="LOD", adr_pct=6.0)
    plan = rm.size_position(sig, equity=10_000, risk_pct=0.5)
    assert plan.approved
    assert plan.shares == 20
    assert math.isclose(plan.position_value, 2_000.0)
    assert math.isclose(plan.risk_amount, 50.0)


def test_stop_hard_caps_and_losing_streak():
    cfg = AppConfig()
    # ADR 4% → 止損上限 min(3%, 0.5×4%) = 2%
    # LOD 距 3%（過遠），改看觸發 K 低點 1.5%（合格）
    st = compute_stop(100.0, lod=97.0, trigger_low=98.5, adr_pct=4.0, risk=cfg.risk)
    assert st is not None and st[1] == "TRIGGER_BAR"
    # 兩者皆超標 → 拒絕
    assert compute_stop(100.0, lod=96.0, trigger_low=97.0, adr_pct=4.0, risk=cfg.risk) is None

    # 連虧降風險
    assert losing_streak([2.0, -1.0, 0.02, -0.8, -1.0]) == 3
    rm = RiskManager(cfg)
    r_pct, notes = rm.current_risk_pct(10_000, 10_000, streak=3, regime_multiplier=1.0)
    assert r_pct == 0.25 and any("連虧" in n for n in notes)


# ------------------------------------------------------------------
# 2. 指標與 AVWAP / 缺口 [規則 二]
# ------------------------------------------------------------------
def test_indicators_and_avwap():
    df = _make_daily(list(np.linspace(50, 100, 80)), spread=0.06)
    d = add_indicators(df)
    assert {"ema9", "ema21", "ema50", "ema150", "adr_pct", "avg_dvol", "wvol_pct"} <= set(d.columns)
    assert d["adr_pct"].iloc[-1] > 5.0
    av = anchored_vwap(df, 40)
    assert av.iloc[:40].isna().all() and av.iloc[40:].notna().all()

    # 製造未補缺口
    df2 = df.copy()
    df2.iloc[60:, df2.columns.get_loc("open")] += 10
    df2.iloc[60:, df2.columns.get_loc("high")] += 10
    df2.iloc[60:, df2.columns.get_loc("low")] += 10
    df2.iloc[60:, df2.columns.get_loc("close")] += 10
    gaps = unfilled_gaps(df2)
    assert len(gaps) >= 1


# ------------------------------------------------------------------
# 3. 掃描器與 Watchlist [規則 三]
# ------------------------------------------------------------------
def test_scanner_and_watchlist():
    cfg = AppConfig()
    sc = Scanner(cfg)
    data = {
        "LEAD1": _make_daily(list(np.linspace(40, 120, 140)), vol=3_000_000, spread=0.06),
        "LAG1": _make_daily(list(np.linspace(120, 60, 140)), vol=3_000_000, spread=0.06),
    }
    m = sc.compute_metrics(data)
    assert m.loc["LEAD1", "category"] == LEADING
    lead = sc.leading_scan(m)
    assert "LEAD1" in lead.index and "LAG1" not in lead.index
    gappers = sc.gapper_scan(m, {"LEAD1": 135.0})
    assert "LEAD1" in gappers.index and bool(gappers.loc["LEAD1", "ep_candidate"])

    txt = export_tradingview_watchlist({"Leading": ["NVDA", "PLTR"], "Lagging": ["INTC"]})
    parsed = parse_tradingview_watchlist(txt)
    assert parsed == {"Leading": ["NVDA", "PLTR"], "Lagging": ["INTC"]}


# ------------------------------------------------------------------
# 4. 三種買法（Pullback / Breakout / EP）與做空鏡像 [規則 四]
# ------------------------------------------------------------------
def test_intraday_triggers_all_three_setups():
    cfg = AppConfig()
    trig = IntradayTrigger(cfg)

    # 方法 1：回調 — 急跌碰支撐 98.5 後拉回，第 3 根漲過前一根高點 99.6
    pb_setup = DailySetup("NVDA", SetupType.PULLBACK.value, Side.LONG.value, pd.Timestamp("2024-06-07"),
                          adr_pct=6.0, score=2.0,
                          levels={"zone_low": 98.0, "zone_high": 98.6, "ref_price": 100.0})
    pb_bars = _make_intraday([
        (100.2, 100.4, 99.2, 99.3, 100_000),
        (99.3, 99.6, 98.3, 99.4, 150_000),   # 碰支撐 98.3
        (99.4, 100.0, 99.3, 99.9, 180_000),  # 漲過前一根高點 99.6
    ])
    sig_pb = trig.check(pb_setup, pb_bars, "5m")
    assert sig_pb is not None and sig_pb.setup == "pullback" and sig_pb.stop < sig_pb.entry

    # 方法 2：突破 — 過 PDH 102.0
    bo_setup = DailySetup("PLTR", SetupType.BREAKOUT.value, Side.LONG.value, pd.Timestamp("2024-06-07"),
                          adr_pct=6.0, score=2.0, levels={"pdh": 102.0, "pdl": 100.0, "ref_price": 101.0})
    bo_bars = _make_intraday([
        (101.2, 101.8, 100.8, 101.6, 100_000),
        (101.6, 102.5, 101.4, 102.3, 200_000),
    ])
    sig_bo = trig.check(bo_setup, bo_bars, "5m")
    assert sig_bo is not None and sig_bo.setup == "breakout"

    # 方法 3：EP — 跳空 +12%、放巨量，開盤砸破 ORL 111.0 後於第 3 根漲過前一根高點
    ep_setup = DailySetup("APP", SetupType.EP.value, Side.LONG.value, pd.Timestamp("2024-06-07"),
                          adr_pct=7.0, score=2.2, levels={"prev_close": 100.0, "avg_vol": 1_000_000, "ref_price": 100.0})
    ep_bars = _make_intraday([
        (112.0, 113.0, 111.0, 111.5, 400_000),  # OR: 111~113
        (111.5, 111.8, 110.2, 111.2, 350_000),  # 假跌破 ORL (110.2 < 111.0)
        (111.2, 112.4, 111.1, 112.2, 300_000),  # 漲過前一根高點 111.8
    ])
    sig_ep = trig.check(ep_setup, ep_bars, "5m")
    assert sig_ep is not None and sig_ep.setup == "ep"

    # 確認倒數轉換可逆
    inv = invert_ohlc(pb_bars)
    assert math.isclose(1.0 / inv["low"].iloc[0], pb_bars["high"].iloc[0])


# ------------------------------------------------------------------
# 5. 出場規則 [規則 五]
# ------------------------------------------------------------------
def test_exits_partial_breakeven_and_ema9_trail():
    cfg = AppConfig()
    em = ExitManager(cfg)
    pos = Position("NVDA", "long", "pullback", pd.Timestamp("2024-06-01"),
                   entry_price=100.0, shares=100, stop=98.0, initial_stop=98.0)
    # 達 5R (110) 且距 9EMA (100) 超過 2×ADR(4%) → 賣 15% + 持倉 3 天移 BE
    today = pd.Series({"open": 108.0, "high": 111.0, "low": 107.0, "close": 110.0,
                       "ema9": 100.0, "ema21": 96.0, "adr_pct": 4.0})
    acts = em.evaluate_daily(pos, today, today, holding_days=3)
    kinds = [a.kind for a in acts]
    assert "partial" in kinds and "move_stop" in kinds
    assert pos.trail_armed

    # 之後收盤跌破 9 EMA → 全部出場
    pos.partial_taken = True
    pos.stop = 100.0
    drop = pd.Series({"open": 105.0, "high": 105.5, "low": 101.5, "close": 102.0,
                      "ema9": 104.0, "ema21": 99.0, "adr_pct": 4.0})
    acts2 = em.evaluate_daily(pos, drop, today, holding_days=6)
    assert any(a.kind == "exit_all" for a in acts2)


# ------------------------------------------------------------------
# 6. 半自動下單 + Webhook + 日誌 + 績效 [規則 七]
# ------------------------------------------------------------------
def test_webhook_and_manual_approval_flow(tmp_path):
    cfg = AppConfig()
    cfg.webhook.passphrase = "SECRET123"
    cfg.execution.mode = "manual"
    cfg.execution.paper_state_file = str(tmp_path / "paper.json")
    cfg.data.db_path = str(tmp_path / "mlq.db")

    broker = PaperBroker(cfg.execution.paper_state_file, 10_000.0)
    journal = Journal(cfg.data.db_path)
    notifier = Notifier(cfg.notify, async_send=False)
    eng = TradingEngine(cfg, provider=CSVProvider(str(tmp_path)), broker=broker,
                        journal=journal, notifier=notifier)
    client = TestClient(create_app(eng))

    # 錯誤密碼 → 401
    bad = client.post("/webhook/tradingview", json={
        "passphrase": "WRONG", "symbol": "NVDA", "setup": "pullback",
        "side": "long", "entry": 100.0, "stop": 98.0, "adr_pct": 6.0,
    })
    assert bad.status_code == 401

    # 正確訊號 → 進入待確認 pending
    ok = client.post("/webhook/tradingview", json={
        "passphrase": "SECRET123", "symbol": "NASDAQ:NVDA", "setup": "pullback",
        "side": "long", "entry": 100.0, "stop": 98.0, "adr_pct": 6.0,
    })
    assert ok.status_code == 200
    body = ok.json()
    assert body["status"] == "pending" and body["approved"] and body["shares"] == 25

    # 人工確認送出 → 建立持倉
    pos = eng.orders.approve(body["plan_id"])
    assert pos.symbol == "NVDA" and pos.shares == 25
    assert len(journal.open_positions()) == 1

    # 模擬觸及止損 → 同步平倉並計算 R 倍數
    closed = eng.orders.sync_fills({"NVDA": 97.5})
    assert len(closed) == 1
    trades = journal.closed_trades_df()
    assert len(trades) == 1 and math.isclose(trades["r_multiple"].iloc[0], -1.0)


# ------------------------------------------------------------------
# 7. 市場環境、目標規劃器與回測
# ------------------------------------------------------------------
def test_regime_planner_and_backtest():
    bull = _make_daily(list(np.linspace(100, 160, 120)), spread=0.02)
    reg = assess_regime({"QQQ": bull, "IWM": bull}, leading_ratio=0.4, lagging_ratio=0.1)
    assert reg.multiplier == 1.0 and reg.allow_longs

    edge = EdgeAssumption(win_rate=0.30, avg_win_r=4.0, avg_loss_r=1.0, trades_per_month=12)
    assert solve_required_risk(100, 12, edge) < 1.0
    mc = monte_carlo(10_000, 0.5, edge, 12, 100, n_sims=300)
    assert 0 <= mc["prob_hit_target_pct"] <= 100

    # 合成含突破與回調的日線資料跑完整回測
    prices = list(np.linspace(40, 60, 85)) + [64, 68, 72, 70, 68, 67.5, 69, 74, 80, 86, 82, 75, 70]
    df = _make_daily(prices, vol=3_000_000, spread=0.05)
    cfg = AppConfig()
    cfg.backtest.warmup_bars = 65
    res = Backtester(cfg, {"SYN": df}, {"QQQ": bull}).run()
    assert len(res.equity) > 0
    assert "目前權益" in res.report()


def test_advisor_ranking_and_comparison():
    from mlq.advisor import build_advice

    cfg = AppConfig()
    metrics = pd.DataFrame([
        {"symbol": "CELH", "close": 34.38, "ema9": 34.69, "ema21": 33.90, "ema50": 32.30,
         "ema150": 32.18, "perf_1m": 20.6, "perf_3m": 22.8, "perf_6m": 15.2, "category": "Leading"},
        {"symbol": "AXON", "close": 440.53, "ema9": 421.20, "ema21": 398.90, "ema50": 395.12,
         "ema150": 438.43, "perf_1m": 38.0, "perf_3m": 2.4, "perf_6m": -5.2, "category": "Mediocre"},
        {"symbol": "NET", "close": 396.92, "ema9": 376.29, "ema21": 354.84, "ema50": 333.63,
         "ema150": 298.74, "perf_1m": 38.2, "perf_3m": 13.7, "perf_6m": 67.3, "category": "Leading"},
        {"symbol": "IONQ", "close": 31.02, "ema9": 32.04, "ema21": 30.98, "ema50": 31.57,
         "ema150": 36.64, "perf_1m": 38.5, "perf_3m": -31.8, "perf_6m": -37.1, "category": "Lagging"},
    ])
    setups = [
        DailySetup("CELH", SetupType.BREAKOUT.value, Side.LONG.value, pd.Timestamp("2026-12-26"),
                   adr_pct=6.0, score=2.5, display_levels={"pdh": 35.54}, notes=["整理 18 天"]),
        DailySetup("AXON", SetupType.PULLBACK.value, Side.LONG.value, pd.Timestamp("2026-12-26"),
                   adr_pct=5.1, score=2.0, display_levels={"zone_low": 437.05, "zone_high": 439.11}, notes=["回調第 4 天"]),
    ]
    adv = build_advice(cfg, metrics, setups, metrics, {"score": 3, "multiplier": 1.0, "allow_longs": True})
    assert adv["ranked"][0].symbol == "CELH"
    assert adv["ranked"][0].stop_price < adv["ranked"][0].entry_ref < adv["ranked"][0].tp_3r < adv["ranked"][0].tp_5r
    assert "NET" in set(adv["wait_pullback"]["symbol"])
    assert "IONQ" in set(adv["skip_list"]["symbol"])

    from mlq.advisor import annotate_leading_levels
    ann = annotate_leading_levels(metrics, cfg, setups)
    assert {"參考進場", "止損價", "止損%", "止盈3R(減碼15%)", "止盈5R", "止盈10R"} <= set(ann.columns)
    assert (ann["止損價"] < ann["參考進場"]).all()
    assert (ann["止盈3R(減碼15%)"] > ann["參考進場"]).all()


def test_options_bs_and_comparison():
    from mlq.options import bs_price_greeks, compare_stock_vs_options

    # Put-Call Parity 驗證：C - P = S - K * exp(-rT)
    s, k, t, iv, r = 100.0, 100.0, 45 / 365.0, 0.50, 0.045
    c = bs_price_greeks(s, k, t, iv, r, "call")
    p = bs_price_greeks(s, k, t, iv, r, "put")
    assert 0.45 < c["delta"] < 0.60
    assert c["theta"] < 0 and c["vega"] > 0
    assert math.isclose(c["price"] - p["price"], s - k * math.exp(-r * t), abs_tol=1e-4)

    # 正股 vs 期權比較表
    chain = pd.DataFrame([
        {"symbol": "NVDA", "type": "CALL", "expiration": "2027-02-19", "dte": 50,
         "strike": 100.0, "bucket": "ATM (平衡型)", "spot": 100.0, "bid": 6.9, "ask": 7.1,
         "mid": 7.0, "contract_cost": 700.0, "spread_pct": 2.86, "oi": 2500, "volume": 400,
         "iv_pct": 48.0, "hv20_pct": 45.0, "iv_hv": 1.07, "delta": 0.54,
         "theta_day": -0.08, "theta_pct_day": 1.14, "vega": 0.14, "leverage": 7.7, "score": 88.0},
    ])
    comp = compare_stock_vs_options(chain, equity=50_000.0, risk_pct=0.5, stop_pct=2.5, side="long")
    assert len(comp["table"]) == 2
    assert "正股 (Stock)" in set(comp["table"]["方案"])
    assert "NVDA" in comp["summary"]


