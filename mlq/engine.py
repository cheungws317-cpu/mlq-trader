"""
核心交易引擎：整合掃描、盤中訊號偵測、風控、下單管理、出場評估與收盤對帳。

支援兩種執行方式：
  - 半自動（預設 execution.mode = "manual"）：掃描 + 訊號提醒 + 自動算好倉位與止損，
    寫入待確認清單，由使用者在 CLI 或 Streamlit 儀表板確認後才送出券商。
  - 嚴格風控自動（execution.mode = "auto"）：通過所有風控與每日單數上限後自動送單。
"""
from __future__ import annotations

import json
import logging
from datetime import datetime
from pathlib import Path

import pandas as pd

from .config import AppConfig
from .data import DataProvider, load_universe, make_provider, regular_session
from .execution import Broker, make_broker
from .execution.order_manager import OrderManager
from .exits import ExitManager
from .indicators import add_indicators
from .journal import Journal
from .models import SETUP_PRIORITY, DailySetup, OrderPlan, Position, Side, Signal
from .notifier import Notifier
from .regime import RegimeState, assess_regime
from .risk import RiskManager, losing_streak
from .scanner import LAGGING, LEADING, Scanner
from .signals import IntradayTrigger, SetupDetector, minutes_from_open, pick_timeframe
from .watchlist import export_tradingview_watchlist, strip_exchange

log = logging.getLogger(__name__)


class TradingEngine:
    def __init__(self, cfg: AppConfig, provider: DataProvider | None = None,
                 broker: Broker | None = None, journal: Journal | None = None,
                 notifier: Notifier | None = None):
        self.cfg = cfg
        self.provider = provider or make_provider(cfg)
        self.broker = broker or make_broker(cfg)
        self.journal = journal or Journal(cfg.data.db_path)
        self.notifier = notifier or Notifier(cfg.notify)
        self.scanner = Scanner(cfg)
        self.detector = SetupDetector(cfg)
        self.trigger = IntradayTrigger(cfg)
        self.risk = RiskManager(cfg)
        self.exits = ExitManager(cfg)
        self.orders = OrderManager(cfg, self.broker, self.journal, self.notifier)

    # ------------------------------------------------------------------
    # 1. 每日選股掃描 + 市場環境 + 日線設置準備 [規則 三、四、六]
    # ------------------------------------------------------------------
    def run_daily_scan(self, symbols: list[str] | None = None,
                       fetch_mcap: bool = False, use_tv_us: bool | None = None,
                       tv_limit: int = 300) -> dict:
        use_tv = self.cfg.scanner.use_tradingview_screener if use_tv_us is None else use_tv_us
        mcaps: dict[str, float] | None = None
        exchanges: dict[str, str] = {}
        if symbols is not None:
            syms = symbols
            scope = f"指定標的 ({len(syms)} 檔)"
        elif use_tv:
            tv_df = self.scanner.tradingview_leading_scan(limit=tv_limit)
            syms = list(tv_df["symbol"].astype(str))
            mcaps = dict(zip(tv_df["symbol"], tv_df["market_cap"]))
            exchanges = dict(zip(tv_df["symbol"], tv_df["exchange"]))
            scope = f"全美股 TradingView Screener（NYSE/NASDAQ/AMEX 初篩 {len(syms)} 檔）"
        else:
            syms = load_universe(self.cfg.scanner.universe_file)
            scope = f"自訂股票池 {self.cfg.scanner.universe_file} ({len(syms)} 檔)"
        if not syms:
            raise ValueError("掃描股票池為空（全美股初篩無符合標的或 universe.txt 為空）")
        daily = self.provider.get_many_daily(syms, period="1y")
        metrics = self.scanner.compute_metrics(daily)
        if mcaps is None and fetch_mcap:
            mcaps = {s: self.provider.get_market_cap(s) for s in metrics.index}
        leading = self.scanner.leading_scan(metrics, mcaps)
        breadth = self.scanner.breadth(metrics)
        total = max(sum(breadth.values()), 1)

        bench_data = self.provider.get_many_daily(self.cfg.data.benchmarks, period="1y")
        regime = assess_regime(bench_data, breadth[LEADING] / total, breadth[LAGGING] / total)

        # 從強勢股名單偵測明日日線設置（Pullback / Breakout）
        setups: list[DailySetup] = []
        scan_syms = list(leading.index) if len(leading) else list(metrics.index)
        for s in scan_syms:
            df = daily.get(s)
            if df is not None:
                setups.extend(self.detector.detect_all(s, df))
        setups.sort(key=lambda x: (SETUP_PRIORITY.get(x.setup, 9), -x.score))

        # 儲存至日誌與匯出 TradingView watchlist
        groups = self.scanner.watchlist_groups(metrics, leading)
        tv_txt = export_tradingview_watchlist(groups, exchanges or None)
        out_dir = Path("data/scans")
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "tradingview_watchlist.txt").write_text(tv_txt, encoding="utf-8")
        if len(metrics):
            metrics.to_csv(out_dir / "metrics.csv")
        if len(leading):
            leading.to_csv(out_dir / "leading.csv")

        self.journal.set_kv("last_regime", {
            "score": regime.score, "multiplier": regime.multiplier,
            "allow_longs": regime.allow_longs, "allow_shorts": regime.allow_shorts,
            "details": regime.details, "ts": datetime.now().isoformat(timespec="seconds"),
        })
        self.journal.set_kv("active_setups", [self._setup_to_dict(s) for s in setups])
        self.journal.set_kv("last_breadth", breadth)
        self.journal.set_kv("last_scan_scope", scope)
        if exchanges:
            self.journal.set_kv("last_exchanges", exchanges)

        self.notifier.send(
            "每日掃描完成",
            f"範圍：{scope}\n掃描 {len(metrics)} 檔 | Leading {breadth[LEADING]} / Mediocre {breadth['Mediocre']} / "
            f"Lagging {breadth[LAGGING]}\n符合強勢條件：{len(leading)} 檔 | 日線設置：{len(setups)} 個\n"
            f"{regime.summary()}",
        )
        return {"metrics": metrics, "leading": leading, "breadth": breadth,
                "regime": regime, "setups": setups, "tv_watchlist": tv_txt, "scope": scope}

    def run_gapper_scan(self, symbols: list[str] | None = None,
                        use_tv_us: bool | None = None) -> pd.DataFrame:
        """盤前跳空掃描 [規則 3.2]，並自動把 EP 候選加入當日觀察設置。"""
        use_tv = self.cfg.scanner.use_tradingview_screener if use_tv_us is None else use_tv_us
        quotes: dict[str, float] = {}
        if symbols is not None:
            syms = symbols
        elif use_tv:
            tv_g = self.scanner.tradingview_gapper_scan(limit=100)
            syms = list(tv_g["symbol"].astype(str))
            for _, r in tv_g.iterrows():
                px = r.get("premarket_close") or r.get("close")
                if pd.notna(px):
                    quotes[str(r["symbol"])] = float(px)
        else:
            syms = load_universe(self.cfg.scanner.universe_file)
        if not syms:
            return pd.DataFrame()
        daily = self.provider.get_many_daily(syms, period="6mo")
        metrics = self.scanner.compute_metrics(daily)
        for s in metrics.index:
            if s not in quotes:
                q = self.provider.get_quote(s)
                if q is not None:
                    quotes[s] = q
        gappers = self.scanner.gapper_scan(metrics, quotes)
        if len(gappers):
            ep_setups = self.load_active_setups()
            existing = {s.key for s in ep_setups}
            for sym, row in gappers[gappers["ep_candidate"]].iterrows():
                side = Side.LONG.value if row["gap_pct"] > 0 else Side.SHORT.value
                if side == Side.SHORT.value and not self.cfg.risk.allow_short:
                    continue
                d = self.detector.prepare(daily[sym], side)
                st = self.detector.make_ep_setup(sym, d, side, float(row["gap_pct"]))
                if st and st.key not in existing:
                    ep_setups.append(st)
                    existing.add(st.key)
            self.journal.set_kv("active_setups", [self._setup_to_dict(s) for s in ep_setups])
            self.notifier.send("盤前跳空掃描",
                               f"找到 {len(gappers)} 檔跳空股（EP 候選 {int(gappers['ep_candidate'].sum())} 檔）："
                               + ", ".join(gappers.index[:10]))
        return gappers

    # ------------------------------------------------------------------
    # 2. 訊號處理 → 風控計算 → 提交待確認或自動下單
    # ------------------------------------------------------------------
    def _current_regime_multiplier(self) -> tuple[float, RegimeState | None]:
        r = self.journal.get_kv("last_regime")
        if not r:
            return 1.0, None
        st = RegimeState(r["score"], r["multiplier"], r["allow_longs"], r["allow_shorts"], r.get("details", []))
        return st.multiplier, st

    def _daily_pnl_pct(self, equity: float) -> float:
        key = datetime.now().strftime("%Y-%m-%d")
        sod = self.journal.get_kv("sod_equity", {})
        base = float(sod.get(key, equity))
        if key not in sod:
            self.journal.set_kv("sod_equity", {key: equity})
        return (equity / base - 1) * 100 if base else 0.0

    def handle_signal(self, sig: Signal, dedupe: bool = True) -> tuple[OrderPlan, str]:
        """內部偵測與 TradingView Webhook 共用的訊號入口。"""
        sig.symbol = strip_exchange(sig.symbol)
        if dedupe and self.journal.signal_exists_today(sig.symbol, sig.setup, sig.side):
            plan = OrderPlan(sig, 0, 0, 0, 0, 0, self.broker.get_equity(), False, ["今日已收過相同訊號"])
            return plan, "duplicate"

        open_pos = self.journal.open_positions()
        if any(p.symbol == sig.symbol for p in open_pos):
            self.journal.add_signal(sig, "ignored_held")
            plan = OrderPlan(sig, 0, 0, 0, 0, 0, self.broker.get_equity(), False, [f"已持有 {sig.symbol}"])
            return plan, "ignored_held"

        # 補齊 ADR%（例如來自 TradingView Webhook 但未帶 adr_pct）
        if sig.adr_pct <= 0:
            try:
                d = add_indicators(self.provider.get_daily(sig.symbol, "3mo"))
                if len(d) and pd.notna(d["adr_pct"].iloc[-1]):
                    sig.adr_pct = float(d["adr_pct"].iloc[-1])
            except Exception as exc:  # noqa: BLE001
                log.warning("補抓 %s ADR 失敗：%s", sig.symbol, exc)

        equity = self.broker.get_equity()
        trades = self.journal.closed_trades_df()
        streak = losing_streak(list(trades["r_multiple"])) if len(trades) else 0
        reg_mult, reg = self._current_regime_multiplier()
        risk_pct, notes = self.risk.current_risk_pct(equity, self.cfg.account.initial_capital, streak, reg_mult)

        open_exposure = sum(p.shares * p.entry_price for p in open_pos)
        daily_pnl = self._daily_pnl_pct(equity)
        plan = self.risk.size_position(
            sig, equity, risk_pct, open_exposure, len(open_pos), daily_pnl,
            orders_today=self.orders.orders_today(), extra_notes=notes,
        )
        if reg and self.cfg.risk.use_market_regime:
            if sig.side == Side.LONG.value and not reg.allow_longs:
                plan.approved = False
                plan.rejections.append("市場環境極弱，暫停新多單")
            if sig.side == Side.SHORT.value and not reg.allow_shorts:
                plan.approved = False
                plan.rejections.append("市場環境偏強，暫停新空單")

        status = self.orders.submit(plan)
        self.journal.add_signal(sig, status)
        return plan, status

    # ------------------------------------------------------------------
    # 3. 盤中輪詢（掃描待觸發設置 + 1h 乖離部分獲利 + 止損同步）
    # ------------------------------------------------------------------
    def poll_intraday_once(self) -> list[tuple[OrderPlan, str]]:
        self.journal.expire_pending()
        results: list[tuple[OrderPlan, str]] = []

        # 檢查待觸發的日線設置
        setups = self.load_active_setups()
        now_ny = pd.Timestamp.now(tz="America/New_York")
        tf = pick_timeframe(max(minutes_from_open(now_ny), 0))
        for st in setups:
            use_tf = self.cfg.signals.ep.timeframe if st.setup == "ep" else tf
            bars = regular_session(self.provider.get_intraday(st.symbol, use_tf, "1d"))
            if bars.empty:
                continue
            sig = self.trigger.check(st, bars, use_tf, only_latest=True)
            if sig:
                results.append(self.handle_signal(sig))

        # 檢查持倉：同步止損 + 1 小時圖乖離部分獲利 [規則 5.1]
        open_pos = self.journal.open_positions()
        prices: dict[str, float] = {}
        for p in open_pos:
            q = self.provider.get_quote(p.symbol)
            if q is not None:
                prices[p.symbol] = q
        self.orders.sync_fills(prices)

        for p in self.journal.open_positions():
            if p.partial_taken or p.side != Side.LONG.value:
                continue
            hourly = regular_session(self.provider.get_intraday(p.symbol, "60m", "10d"))
            daily = add_indicators(self.provider.get_daily(p.symbol, "3mo"))
            adr = float(daily["adr_pct"].iloc[-1]) if len(daily) and pd.notna(daily["adr_pct"].iloc[-1]) else 0
            act = self.exits.evaluate_hourly_extension(p, hourly, adr)
            if act:
                self.orders.apply_exit(p, act, prices.get(p.symbol))
        return results

    # ------------------------------------------------------------------
    # 4. 收盤前 / 收盤後管理 [規則 5.2 / 5.3 / 5.4]
    # ------------------------------------------------------------------
    def run_eod_management(self) -> list[str]:
        """評估所有持倉的 Breakeven 移止損與日線 9/21 EMA 移動止損，並記錄當日權益。"""
        logs: list[str] = []
        open_pos = self.journal.open_positions()
        prices: dict[str, float] = {}
        daily_map: dict[str, pd.DataFrame] = {}
        for p in open_pos:
            df = self.provider.get_daily(p.symbol, "6mo")
            if len(df) >= 25:
                d = add_indicators(df)
                daily_map[p.symbol] = d
                prices[p.symbol] = float(d["close"].iloc[-1])
        self.orders.sync_fills(prices)

        for p in self.journal.open_positions():
            d = daily_map.get(p.symbol)
            if d is None or len(d) < 2:
                continue
            today, prev = d.iloc[-1], d.iloc[-2]
            holding_days = max(0, int((d.index[-1] - pd.Timestamp(p.entry_date).normalize()).days))
            for act in self.exits.evaluate_daily(p, today, prev, holding_days):
                closed = self.orders.apply_exit(p, act, float(today.close))
                logs.append(f"{p.symbol}: {act.kind} — {act.reason}")
                if closed:
                    break

        eq = self.broker.get_equity()
        self.journal.snapshot_equity(eq, "EOD")
        logs.append(f"EOD 權益：${eq:,.2f}")
        return logs

    # ------------------------------------------------------------------
    # 序列化工具
    # ------------------------------------------------------------------
    @staticmethod
    def _setup_to_dict(s: DailySetup) -> dict:
        return {
            "symbol": s.symbol, "setup": s.setup, "side": s.side, "date": str(s.date),
            "adr_pct": s.adr_pct, "score": s.score, "levels": s.levels,
            "display_levels": s.display_levels, "notes": s.notes,
        }

    def load_active_setups(self) -> list[DailySetup]:
        raw = self.journal.get_kv("active_setups", [])
        out = []
        for r in raw:
            out.append(DailySetup(
                symbol=r["symbol"], setup=r["setup"], side=r["side"],
                date=pd.Timestamp(r["date"]), adr_pct=float(r["adr_pct"]),
                score=float(r["score"]), levels=r.get("levels", {}),
                display_levels=r.get("display_levels", {}), notes=r.get("notes", []),
            ))
        return out
