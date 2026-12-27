"""
回測模組 [規則 7.4]

兩種模式：
  - daily（預設）：只用日線，以「日線近似」模擬盤中進場（見下方說明，有偏差）。
  - intraday：若提供 5 分 K（yfinance 最多 60 天），直接以 IntradayTrigger（與實盤同一份程式）
    重播當日盤中觸發；無分鐘資料的日期自動退回日線近似。

日線近似假設（務必理解其限制）：
  * 回調：當日低點觸及支撐區 → 假設 V 型反轉，於 LOD 上方 X%（預設 1%）進場，止損 = LOD。
          這假設「低點先出現、之後反彈」，屬偏樂觀假設。
  * 突破：當日最高價 > 昨日高點(PDH) → 於 PDH 進場；若跳空高於 PDH，以開盤 +0.2% 代替 ORH。
          若 LOD 止損超過上限，改用「上限止損」並保守假設當日低點若低於該止損即當日停損出場。
  * EP（undercut）：跳空 ≥ 10%、量 ≥ 2 倍均量，當日曾跌破開盤價且收盤收回開盤價之上
          → 於開盤價進場（收復開盤）、止損 = LOD。EP 量能使用全日成交量（盤中無法得知，屬近似）。
  * 部分獲利的 1 小時乖離以「日收盤距 9EMA 的 ADR 倍數」近似。
  * 硬止損：當日開盤跳空穿越止損 → 以開盤價成交；否則以止損價成交。
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from .config import AppConfig
from .data import regular_session
from .exits import ExitManager
from .indicators import add_indicators
from .journal import trade_record
from .models import SETUP_PRIORITY, DailySetup, Position, SetupType, Side, Signal
from .performance import compute_stats, format_stats
from .regime import assess_regime
from .risk import RiskManager, losing_streak
from .scanner import rs_breadth_series
from .signals import IntradayTrigger, SetupDetector, max_stop_pct, to_real

log = logging.getLogger(__name__)


@dataclass
class BacktestResult:
    trades: pd.DataFrame
    equity: pd.Series
    stats: dict
    signals: pd.DataFrame = field(default_factory=pd.DataFrame)

    def report(self) -> str:
        return format_stats(self.stats)

    def save(self, out_dir: str = "data/backtest") -> Path:
        p = Path(out_dir)
        p.mkdir(parents=True, exist_ok=True)
        self.trades.to_csv(p / "trades.csv", index=False)
        self.equity.rename("equity").to_csv(p / "equity.csv")
        self.signals.to_csv(p / "signals.csv", index=False)
        (p / "report.txt").write_text(self.report(), encoding="utf-8")
        return p


class Backtester:
    def __init__(self, cfg: AppConfig, daily: dict[str, pd.DataFrame],
                 benchmarks: dict[str, pd.DataFrame] | None = None,
                 intraday: dict[str, pd.DataFrame] | None = None):
        self.cfg = cfg
        self.detector = SetupDetector(cfg)
        self.trigger = IntradayTrigger(cfg)
        self.exits = ExitManager(cfg)
        self.risk = RiskManager(cfg)
        w = cfg.backtest.warmup_bars
        self.ind = {s: self.detector.prepare(df, Side.LONG.value) for s, df in daily.items() if len(df) > w}
        self.ind_inv = ({s: self.detector.prepare(df, Side.SHORT.value) for s, df in daily.items() if len(df) > w}
                        if cfg.risk.allow_short else {})
        self.bench = {s: add_indicators(df) for s, df in (benchmarks or {}).items() if len(df) > 60}
        self.breadth = rs_breadth_series(self.ind) if self.ind else pd.DataFrame()
        self.intraday = {s: regular_session(df) for s, df in (intraday or {}).items()}
        self.pos_index = {s: {dt: i for i, dt in enumerate(d.index)} for s, d in self.ind.items()}
        self.stats_counter = {"intraday": 0, "approx": 0}

    # ------------------------------------------------------------------
    def _fill(self, price: float, side: str, opening: bool) -> float:
        """滑價：對自己不利的方向。"""
        s = self.cfg.backtest.slippage_pct / 100
        buy = (side == Side.LONG.value) == opening
        return price * (1 + s) if buy else price * (1 - s)

    def _exit(self, p: Position, shares: int, price: float, reason: str, dt) -> tuple[float, float]:
        px = self._fill(price, p.side, opening=False)
        comm = shares * self.cfg.backtest.commission_per_share
        pnl = p.sign * shares * (px - p.entry_price) - comm
        p.realized_pnl += pnl
        p.shares -= shares
        p.exits.append({"ts": str(dt), "shares": shares, "price": round(px, 4), "reason": reason,
                        "r": round(p.r_at(px), 2)})
        return p.sign * shares * px - comm, pnl

    # ------------------------------------------------------------------
    def _regime_mult(self, dt) -> float:
        if not self.cfg.risk.use_market_regime:
            return 1.0
        sl = {}
        for s, d in self.bench.items():
            k = d.index.searchsorted(dt)          # 只用 dt 之前的資料
            if k >= 60:
                sl[s] = d.iloc[:k]
        lead = lag = None
        if len(self.breadth):
            k = self.breadth.index.searchsorted(dt)
            if k > 0:
                row = self.breadth.iloc[k - 1]
                lead, lag = float(row.leading_ratio), float(row.lagging_ratio)
        if not sl and lead is None:
            return 1.0
        return assess_regime(sl, lead, lag, prepared=True).multiplier

    def _passes_filters(self, prev: pd.Series) -> bool:
        sc, lc = self.cfg.scanner, self.cfg.scanner.leading
        return bool(prev.close >= sc.min_price and prev.avg_dvol >= max(sc.min_dollar_volume, lc.min_dollar_volume)
                    and prev.wvol_pct >= lc.min_weekly_volatility_pct and prev.adr_pct >= sc.min_adr_pct)

    # ------------------------------------------------------------------
    def _sim_daily(self, setup: DailySetup, row: pd.Series, prev: pd.Series):
        """日線近似進場（偵測空間）。回傳 (entry, stop, kind, same_day_stop, reason) 或 None。"""
        rk, bt = self.cfg.risk, self.cfg.backtest
        adr = setup.adr_pct
        limit = max_stop_pct(adr, rk)
        lv = setup.levels
        if setup.setup == SetupType.PULLBACK.value:
            c = self.cfg.signals.pullback
            ref = lv["ref_price"]
            tol = c.support_tolerance_adr * adr / 100 * ref
            if row.low > lv["zone_high"] + tol or row.low < lv["zone_low"] - c.support_undercut_adr * adr / 100 * ref:
                return None
            entry = row.low * (1 + bt.pullback_entry_above_low_pct / 100)
            if row.high < entry:
                return None
            pct = (entry - row.low) / entry * 100
            if pct > limit:
                return None
            stop = min(row.low, entry * (1 - rk.min_stop_pct / 100))
            return entry, stop, "LOD", False, "回調至支撐後 V 型反轉（日線近似）"
        if setup.setup == SetupType.BREAKOUT.value:
            pdh = lv["pdh"]
            if row.open > pdh:
                entry, why = row.open * 1.002, "跳空過 PDH，ORH 突破（日線近似）"
            elif row.high > pdh:
                entry, why = pdh, f"突破 PDH {to_real(pdh, setup.side):.2f}（日線近似）"
            else:
                return None
            if row.high < entry:
                return None
            pct = (entry - row.low) / entry * 100
            if pct <= limit:
                return entry, min(row.low, entry * (1 - rk.min_stop_pct / 100)), "LOD", False, why
            stop = entry * (1 - limit / 100)
            return entry, stop, "TRIGGER_BAR", bool(row.low <= stop), why
        return None

    def _sim_ep(self, sym: str, d: pd.DataFrame, i: int, side: str):
        c, rk = self.cfg.signals.ep, self.cfg.risk
        row, prev = d.iloc[i], d.iloc[i - 1]
        gap = (row.open / prev.close - 1) * 100
        if gap < c.min_gap_pct or not np.isfinite(prev.avg_vol) or row.volume < c.min_rvol * prev.avg_vol:
            return None
        adr = float(prev.adr_pct)
        limit = max_stop_pct(adr, rk)
        if row.low <= prev.close:                          # 缺口回補
            return None
        if c.mode == "undercut":
            if not (row.low < row.open and row.close > row.open):
                return None
            entry = row.open
            if (entry - row.low) / entry * 100 > limit:
                return None
            return entry, row.low, "LOD", False, f"EP 跳空 {gap:.1f}%，假跌破後收復開盤（日線近似）", adr, gap
        entry = row.open * (1 + 0.25 * adr / 100)
        if row.high < entry:
            return None
        if (entry - row.low) / entry * 100 <= limit:
            return entry, row.low, "LOD", False, f"EP 跳空 {gap:.1f}%，ORH 突破（日線近似）", adr, gap
        stop = entry * (1 - limit / 100)
        return entry, stop, "TRIGGER_BAR", bool(row.low <= stop), f"EP 跳空 {gap:.1f}%，ORH（日線近似）", adr, gap

    def _intraday_bars(self, sym: str, dt) -> pd.DataFrame | None:
        if self.cfg.backtest.mode != "intraday" or sym not in self.intraday:
            return None
        df = self.intraday[sym]
        day = df[df.index.normalize().tz_localize(None) == pd.Timestamp(dt).normalize()]
        return day if len(day) >= 3 else None

    def _make_signal(self, setup: DailySetup, dt, sim) -> Signal:
        entry, stop, kind, same_day, why = sim[:5]
        e, s = to_real(entry, setup.side), to_real(stop, setup.side)
        return Signal(symbol=setup.symbol, setup=setup.setup, side=setup.side, timestamp=pd.Timestamp(dt),
                      entry=float(e), stop=float(s), stop_type=kind, adr_pct=setup.adr_pct, timeframe="1d",
                      reason=why + " | " + " / ".join(setup.notes), score=setup.score, source="backtest",
                      extra={"same_day_stop": same_day, "approx": True})

    def _candidates(self, dt, held: set) -> list[Signal]:
        out = []
        sides = [Side.LONG.value] + ([Side.SHORT.value] if self.cfg.risk.allow_short else [])
        for sym, d in self.ind.items():
            if sym in held:
                continue
            i = self.pos_index[sym].get(dt)
            if i is None or i < self.cfg.backtest.warmup_bars:
                continue
            prev = d.iloc[i - 1]
            for side in sides:
                dd = d if side == Side.LONG.value else self.ind_inv[sym]
                row_det, prev_det = dd.iloc[i], dd.iloc[i - 1]
                bars = self._intraday_bars(sym, dt)
                # 方法 3：EP（全域過濾即可，不要求 leading 條件）
                if self.cfg.signals.ep.enabled and prev.avg_dvol >= self.cfg.scanner.min_dollar_volume:
                    gap = (row_det.open / prev_det.close - 1) * 100
                    if gap >= self.cfg.signals.ep.min_gap_pct:
                        sig = None
                        if bars is not None:
                            st = self.detector.make_ep_setup(sym, dd.iloc[:i], side, gap)
                            sig = self.trigger.check(st, bars, "5m") if st else None
                            if sig:
                                sig = self._post_intraday(sig, bars)
                        if sig is None:
                            sim = self._sim_ep(sym, dd, i, side)
                            if sim:
                                st = DailySetup(sym, SetupType.EP.value, side, dt, sim[5], 1 + sim[6] / 10)
                                sig = self._make_signal(st, dt, sim)
                        if sig:
                            out.append(sig)
                            continue
                if not self._passes_filters(prev):
                    continue
                for setup in self.detector.detect_on_indicators(sym, dd.iloc[:i], side):
                    sig = None
                    if bars is not None:
                        sig = self.trigger.check(setup, bars, "5m")
                        if sig:
                            sig = self._post_intraday(sig, bars)
                    else:
                        sim = self._sim_daily(setup, row_det, prev_det)
                        if sim:
                            sig = self._make_signal(setup, dt, sim)
                    if sig:
                        out.append(sig)
                        break
        return out

    def _post_intraday(self, sig: Signal, bars: pd.DataFrame) -> Signal:
        """盤中重播：檢查進場後當日是否觸及止損。"""
        k = sig.extra.get("bar_index", 0)
        after = bars.iloc[k + 1:] if k + 1 < len(bars) else bars.iloc[0:0]
        if sig.side == Side.LONG.value:
            hit = bool(len(after) and after["low"].min() <= sig.stop)
        else:
            hit = bool(len(after) and after["high"].max() >= sig.stop)
        sig.extra.update({"same_day_stop": hit, "approx": False})
        return sig

    # ------------------------------------------------------------------
    def run(self, start=None, end=None) -> BacktestResult:
        cfg = self.cfg
        initial = cfg.account.initial_capital
        all_dates = sorted(set().union(*[set(d.index) for d in self.ind.values()])) if self.ind else []
        dates = [d for d in all_dates if (start is None or d >= pd.Timestamp(start))
                 and (end is None or d <= pd.Timestamp(end))]
        cash, prev_equity = initial, initial
        positions: list[Position] = []
        closed: list[dict] = []
        curve: dict = {}
        sig_log: list[dict] = []
        last_close: dict[str, float] = {}

        for dt in dates:
            day_realized = 0.0
            # ---------- 1. 管理既有持倉 ----------
            for p in list(positions):
                i = self.pos_index[p.symbol].get(dt)
                if i is None:
                    continue
                d = self.ind[p.symbol]
                row, prev = d.iloc[i], d.iloc[i - 1]
                fill = None
                if p.side == Side.LONG.value:
                    fill = row.open if row.open <= p.stop else (p.stop if row.low <= p.stop else None)
                else:
                    fill = row.open if row.open >= p.stop else (p.stop if row.high >= p.stop else None)
                if fill is not None:
                    why = "觸及止損（成本價）" if p.breakeven_moved else "觸及硬止損"
                    dc, pnl = self._exit(p, p.shares, fill, why, dt)
                    cash += dc
                    day_realized += pnl
                    positions.remove(p)
                    closed.append(trade_record(p, dt))
                    continue
                for act in self.exits.evaluate_daily(p, row, prev, i - p.entry_index):
                    if act.kind == "move_stop":
                        better = act.new_stop > p.stop if p.side == Side.LONG.value else act.new_stop < p.stop
                        if better:
                            p.stop = act.new_stop
                            p.breakeven_moved = True
                    elif act.kind == "partial" and 0 < act.shares < p.shares:
                        dc, pnl = self._exit(p, act.shares, act.price, act.reason, dt)
                        cash += dc
                        day_realized += pnl
                        p.partial_taken = True
                    elif act.kind == "exit_all":
                        dc, pnl = self._exit(p, p.shares, act.price, act.reason, dt)
                        cash += dc
                        day_realized += pnl
                        positions.remove(p)
                        closed.append(trade_record(p, dt))
                        break

            # ---------- 2. 新進場 ----------
            daily_pnl_pct = day_realized / prev_equity * 100 if prev_equity else 0
            streak = losing_streak([t["r_multiple"] for t in closed])
            risk_pct, notes = self.risk.current_risk_pct(prev_equity, initial, streak, self._regime_mult(dt))
            held = {p.symbol for p in positions}
            cands = self._candidates(dt, held)
            cands.sort(key=lambda s: (SETUP_PRIORITY.get(s.setup, 9), -s.score))
            for sig in cands:
                if len(positions) >= cfg.risk.max_positions:
                    break
                if sig.symbol in held:
                    continue
                exposure = sum(p.shares * last_close.get(p.symbol, p.entry_price) for p in positions)
                plan = self.risk.size_position(sig, prev_equity, risk_pct, exposure, len(positions), daily_pnl_pct,
                                               extra_notes=notes)
                sig_log.append({"date": dt, "symbol": sig.symbol, "setup": sig.setup, "side": sig.side,
                                "entry": round(sig.entry, 2), "stop": round(sig.stop, 2),
                                "stop_pct": round(sig.stop_pct, 2), "approved": plan.approved,
                                "shares": plan.shares, "rejections": "; ".join(plan.rejections),
                                "approx": sig.extra.get("approx", True)})
                if not plan.approved:
                    continue
                self.stats_counter["approx" if sig.extra.get("approx", True) else "intraday"] += 1
                px = self._fill(sig.entry, sig.side, opening=True)
                sign = 1 if sig.side == Side.LONG.value else -1
                cash -= sign * plan.shares * px + plan.shares * cfg.backtest.commission_per_share
                p = Position(symbol=sig.symbol, side=sig.side, setup=sig.setup, entry_date=pd.Timestamp(dt),
                             entry_price=px, shares=plan.shares, stop=sig.stop, initial_stop=sig.stop,
                             reason=sig.reason, entry_index=self.pos_index[sig.symbol][dt],
                             trail_ema=cfg.exits.trail_ema)
                positions.append(p)
                held.add(sig.symbol)
                if sig.extra.get("same_day_stop"):
                    dc, pnl = self._exit(p, p.shares, sig.stop, "進場當日觸及止損", dt)
                    cash += dc
                    day_realized += pnl
                    positions.remove(p)
                    closed.append(trade_record(p, dt))

            # ---------- 3. 收盤權益 ----------
            for p in positions:
                i = self.pos_index[p.symbol].get(dt)
                if i is not None:
                    last_close[p.symbol] = float(self.ind[p.symbol]["close"].iloc[i])
            equity = cash + sum(p.sign * p.shares * last_close.get(p.symbol, p.entry_price) for p in positions)
            curve[dt] = equity
            prev_equity = equity

        # 回測結束：以最後收盤平倉
        for p in list(positions):
            dc, _ = self._exit(p, p.shares, last_close.get(p.symbol, p.entry_price), "回測結束平倉", dates[-1])
            cash += dc
            closed.append(trade_record(p, dates[-1]))
        if dates:
            curve[dates[-1]] = cash
        equity = pd.Series(curve, dtype=float).sort_index()
        trades = pd.DataFrame(closed)
        stats = compute_stats(trades, equity, initial, cfg.account.target_return_pct,
                              cfg.account.duration_months, start=dates[0] if dates else None)
        stats["entries_intraday_replay"] = self.stats_counter["intraday"]
        stats["entries_daily_approx"] = self.stats_counter["approx"]
        return BacktestResult(trades=trades, equity=equity, stats=stats, signals=pd.DataFrame(sig_log))
