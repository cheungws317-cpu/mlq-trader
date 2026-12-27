"""
訊號生成模組 [規則 四、三種核心買法] + 止損計算 [規則 五]

結構分兩層：
  1. SetupDetector（日線，盤前執行）：找出「今天值得盯盤」的設置
       - 方法 1 回調買入 Pullback（優先）
       - 方法 2 突破買入 Breakout
       - 方法 3 EP 跳空（由 Gapper 掃描於開盤前產生候選）
  2. IntradayTrigger（分鐘圖，盤中執行）：在設置上等待精確進場觸發
       - 價格漲過前一根 K 線高點 / PDH / ORH / 假跌破後反轉
       - 同時依規則決定止損（LOD 或觸發 K 線低點），並檢查止損上限

做空：將 OHLC 取倒數（high' = 1/low, low' = 1/high ...），下跌趨勢即變為
上漲趨勢，直接套用同一套多頭規則，最後再把價位轉回真實價格。
ADR% 在倒數空間中完全不變（high/low 比值相同），百分比距離近似一致。
"""
from __future__ import annotations

import logging
import math

import numpy as np
import pandas as pd

from .config import AppConfig, RiskConfig
from .indicators import add_indicators, anchored_vwap, find_avwap_anchors, unfilled_gaps
from .models import DailySetup, SetupType, Side, Signal

log = logging.getLogger(__name__)

TICK = 0.01
TF_MINUTES = {"1m": 1, "2m": 2, "5m": 5, "15m": 15, "30m": 30, "60m": 60, "1h": 60}


# ----------------------------------------------------------------------------
# 工具
# ----------------------------------------------------------------------------
def invert_ohlc(df: pd.DataFrame) -> pd.DataFrame:
    """做空鏡像：價格取倒數，高低點互換，成交量不變。"""
    out = pd.DataFrame(index=df.index)
    out["open"] = 1.0 / df["open"]
    out["high"] = 1.0 / df["low"]
    out["low"] = 1.0 / df["high"]
    out["close"] = 1.0 / df["close"]
    out["volume"] = df["volume"]
    return out


def to_real(x: float, side: str) -> float:
    return 1.0 / x if side == Side.SHORT.value else x


def max_stop_pct(adr_pct: float, risk: RiskConfig) -> float:
    """[規則 5] 硬性上限：止損 ≤ ADR × 50%，且 ≤ 3%。"""
    return min(risk.max_stop_pct, risk.max_stop_adr_fraction * adr_pct)


def compute_stop(entry: float, lod: float, trigger_low: float, adr_pct: float,
                 risk: RiskConfig) -> tuple[float, str, float] | None:
    """
    [規則 5 止損]
      1) 六至七成交易的止損放在當天最低點（LOD）
      2) 若距離太遠，改放觸發 K 線（1m/5m）低點
      3) 兩者都超過上限（≤ 0.5 ADR 且 ≤ 3%）→ 不做這筆交易（回傳 None）
    回傳 (止損價, 類型, 止損%)；價位在偵測空間，tick 調整由呼叫端在真實空間處理。
    """
    limit = max_stop_pct(adr_pct, risk)
    for level, kind in ((lod, "LOD"), (trigger_low, "TRIGGER_BAR")):
        if level is None or not np.isfinite(level) or level >= entry:
            continue
        pct = (entry - level) / entry * 100.0
        if pct <= limit:
            if pct < risk.min_stop_pct:
                return entry * (1 - risk.min_stop_pct / 100.0), "MIN_STOP", risk.min_stop_pct
            return level, kind, pct
    return None


def best_cluster(levels: dict[str, float], tol: float) -> dict[str, float]:
    """在支撐價位中找出重疊最多（confluence）的一群；平手取最接近現價（最高）者。"""
    best: dict[str, float] = {}
    best_key = (-1, -math.inf)
    for _, v in levels.items():
        members = {k: w for k, w in levels.items() if abs(w - v) <= tol}
        key = (len(members), max(members.values()))
        if key > best_key:
            best_key, best = key, members
    return best


def minutes_from_open(ts: pd.Timestamp) -> float:
    return ts.hour * 60 + ts.minute + ts.second / 60.0 - 570.0


def pick_timeframe(minutes_since_open: float) -> str:
    """[規則 4 方法1] 開盤前 5 分鐘看 1 分圖，5~60 分鐘看 5 分圖，之後可切 15 分圖。"""
    if minutes_since_open < 5:
        return "1m"
    if minutes_since_open < 60:
        return "5m"
    return "15m"


# ----------------------------------------------------------------------------
# 日線設置偵測
# ----------------------------------------------------------------------------
class SetupDetector:
    def __init__(self, cfg: AppConfig):
        self.cfg = cfg

    def prepare(self, df: pd.DataFrame, side: str = Side.LONG.value) -> pd.DataFrame:
        base = df[["open", "high", "low", "close", "volume"]]
        if side == Side.SHORT.value:
            base = invert_ohlc(base)
        return add_indicators(base, self.cfg.scanner.adr_lookback, self.cfg.scanner.dollar_volume_lookback)

    def detect_all(self, symbol: str, df: pd.DataFrame, allow_short: bool | None = None,
                   catalysts: dict | None = None) -> list[DailySetup]:
        """df = 截至昨日收盤的原始日線 OHLCV。"""
        allow_short = self.cfg.risk.allow_short if allow_short is None else allow_short
        sides = [Side.LONG.value] + ([Side.SHORT.value] if allow_short else [])
        out: list[DailySetup] = []
        for side in sides:
            d = self.prepare(df, side)
            out.extend(self.detect_on_indicators(symbol, d, side, catalysts))
        return out

    def detect_on_indicators(self, symbol: str, d: pd.DataFrame, side: str,
                             catalysts: dict | None = None) -> list[DailySetup]:
        res = []
        if self.cfg.signals.pullback.enabled:
            s = self.detect_pullback(symbol, d, side, catalysts)
            if s:
                res.append(s)
        if self.cfg.signals.breakout.enabled:
            s = self.detect_breakout(symbol, d, side)
            if s:
                res.append(s)
        return res

    def _finalize(self, setup: DailySetup) -> DailySetup:
        setup.display_levels = {
            k: round(to_real(v, setup.side), 2) for k, v in setup.levels.items()
            if isinstance(v, (int, float)) and np.isfinite(v) and v > 0 and k != "ref_price"
        }
        # 做空時 high/low 命名對調，方便閱讀
        if setup.side == Side.SHORT.value:
            dl = setup.display_levels
            swap = {"pdh": "pdl", "pdl": "pdh", "zone_low": "zone_high", "zone_high": "zone_low",
                    "cons_high": "cons_low", "cons_low": "cons_high"}
            setup.display_levels = {swap.get(k, k): v for k, v in dl.items()}
        return setup

    # ---------------- 方法 1：回調買入 ----------------
    def detect_pullback(self, symbol: str, d: pd.DataFrame, side: str = Side.LONG.value,
                        catalysts: dict | None = None) -> DailySetup | None:
        c = self.cfg.signals.pullback
        n = len(d)
        if n < max(60, c.breakout_lookback + 10):
            return None
        last = d.iloc[-1]
        adr = float(last.adr_pct)
        if not np.isfinite(adr) or adr <= 0 or not np.isfinite(last.ema50):
            return None

        # 趨勢向上：9 > 21 EMA、21 EMA 上升、價格在 50 EMA 上方（或嚴格 9>21>50）
        ema21_prev = d["ema21"].iloc[-6]
        trend_ok = last.ema9 > last.ema21 and last.ema21 > ema21_prev and last.close > last.ema50
        if c.require_full_stack:
            trend_ok = trend_ok and last.ema21 > last.ema50
        if not trend_ok:
            return None

        # 找最近一次突破（收盤 > 前 N 日最高價）
        highs, closes = d["high"].values, d["close"].values
        L = c.breakout_lookback
        b = None
        for i in range(n - 1, max(L, n - 1 - c.max_bars_since_breakout) - 1, -1):
            if closes[i] > highs[i - L:i].max():
                b = i
                break
        if b is None:
            return None
        peak = b + int(np.argmax(highs[b:]))
        day_today = (n - 1 - peak) + 1            # 今日為回調第幾天
        if not (c.min_pullback_days <= day_today <= c.max_pullback_days):
            return None
        # 首次回調：突破到高點之間不曾收在 21 EMA 下；回調期間不可收破 50 EMA
        seg = d.iloc[b:peak + 1]
        if (seg["close"] < seg["ema21"]).any():
            return None
        pb = d.iloc[peak + 1:]
        if len(pb) and (pb["close"] < pb["ema50"]).any():
            return None

        # 關鍵支撐：9/21 EMA、AVWAP、前高（突破點）、未補缺口
        close = float(last.close)
        supports: dict[str, float] = {"EMA9": float(last.ema9), "EMA21": float(last.ema21),
                                      "前高(突破點)": float(highs[b - L:b].max())}
        tail = d.iloc[-160:]                     # 只看近 160 根，兼顧效能
        off = n - len(tail)
        anchors = find_avwap_anchors(tail, 120, catalysts)
        anchors["breakout"] = b - off
        for name, pos in anchors.items():
            if name == "high" or pos < 0:   # 從高點錨定的 AVWAP 屬於壓力，不列為支撐
                continue
            v = anchored_vwap(tail, pos).iloc[-1]
            if np.isfinite(v):
                supports[f"AVWAP({name})"] = float(v)
        for g in unfilled_gaps(tail, 60):
            supports[f"缺口({pd.Timestamp(g['date']).date()})"] = g["top"]

        reach = c.support_reach_adr * adr / 100 * close
        cand = {k: v for k, v in supports.items() if v <= close * 1.002 and close - v <= reach}
        if not cand:
            return None
        tol = c.support_tolerance_adr * adr / 100 * close
        zone = best_cluster(cand, tol)
        if len(zone) < c.min_confluence:
            return None

        score = len(zone) + (1.0 if last.ema21 > last.ema50 else 0.0) + (0.5 if day_today <= 5 else 0.0)
        setup = DailySetup(
            symbol=symbol, setup=SetupType.PULLBACK.value, side=side, date=d.index[-1],
            adr_pct=adr, score=score,
            levels={"zone_low": min(zone.values()), "zone_high": max(zone.values()),
                    "ref_price": close, "pdh": float(last.high), "pdl": float(last.low),
                    "peak": float(highs[peak]), "ema9": float(last.ema9), "ema21": float(last.ema21)},
            notes=[f"突破於 {pd.Timestamp(d.index[b]).date()}，回調第 {day_today} 天",
                   "支撐重疊：" + ", ".join(f"{k}={to_real(v, side):.2f}" for k, v in zone.items())],
        )
        return self._finalize(setup)

    # ---------------- 方法 2：突破買入 ----------------
    def detect_breakout(self, symbol: str, d: pd.DataFrame, side: str = Side.LONG.value) -> DailySetup | None:
        c = self.cfg.signals.breakout
        n = len(d)
        if n < c.prior_move_lookback + c.min_consolidation_days + 5:
            return None
        last = d.iloc[-1]
        adr = float(last.adr_pct)
        if not np.isfinite(adr) or adr <= 0 or not np.isfinite(last.ema50):
            return None
        if not (last.ema9 >= last.ema21 and last.close > last.ema50):
            return None

        # 整理 1~2 週以上：找出最長且總幅度 ≤ k × ADR 的整理天數
        highs, lows = d["high"].values, d["low"].values
        cons = 0
        for k in range(c.min_consolidation_days, min(c.max_consolidation_days, n - c.prior_move_lookback) + 1):
            rng = (highs[-k:].max() / lows[-k:].min() - 1) * 100
            if rng <= c.max_range_adr * adr:
                cons = k
            else:
                break
        if cons < c.min_consolidation_days:
            return None

        # 整理前需有一段明顯上漲（低點在前、高點在後）
        pre_l = lows[-(cons + c.prior_move_lookback):-cons + 1]
        pre_h = highs[-(cons + c.prior_move_lookback):]
        imin = int(np.argmin(pre_l))
        gain = (pre_h[imin:].max() / pre_l[imin] - 1) * 100
        if gain < c.prior_move_min_pct:
            return None

        # 最後幾天貼著 9 EMA、波動收窄
        t = d.iloc[-c.tight_days:]
        avg_rng = float(((t["high"] - t["low"]) / t["low"] * 100).mean())
        if avg_rng > c.tight_range_ratio * adr:
            return None
        if not ((t["close"] / t["ema9"] - 1).abs() * 100 <= c.near_ema9_adr * adr).all():
            return None
        inside = bool(last.inside_day)
        if c.require_inside_day and not inside:
            return None

        score = 1.0 + (1.0 if inside else 0.0) + (0.5 if cons >= 10 else 0.0) + \
            (0.5 if avg_rng <= 0.5 * adr else 0.0)
        setup = DailySetup(
            symbol=symbol, setup=SetupType.BREAKOUT.value, side=side, date=d.index[-1],
            adr_pct=adr, score=score,
            levels={"pdh": float(last.high), "pdl": float(last.low),
                    "cons_high": float(highs[-cons:].max()), "cons_low": float(lows[-cons:].min()),
                    "ema9": float(last.ema9), "ref_price": float(last.close)},
            notes=[f"整理 {cons} 天，前段漲幅 {gain:.0f}%",
                   f"近 {c.tight_days} 日平均振幅 {avg_rng:.1f}% (ADR {adr:.1f}%)"
                   + ("，Inside Day ✓" if inside else "")],
        )
        return self._finalize(setup)

    # ---------------- 方法 3：EP 候選 ----------------
    def make_ep_setup(self, symbol: str, d: pd.DataFrame, side: str = Side.LONG.value,
                      gap_pct: float | None = None, catalyst: str = "") -> DailySetup | None:
        """由 Gapper 掃描結果建立 EP 候選（d = 偵測空間指標資料，截至昨日）。"""
        if len(d) < 25:
            return None
        last = d.iloc[-1]
        setup = DailySetup(
            symbol=symbol, setup=SetupType.EP.value, side=side, date=d.index[-1],
            adr_pct=float(last.adr_pct), score=1.0 + (abs(gap_pct or 0) / 10.0),
            levels={"prev_close": float(last.close), "avg_vol": float(last.avg_vol),
                    "pdh": float(last.high), "ref_price": float(last.close)},
            notes=[f"跳空 {gap_pct:.1f}%" if gap_pct is not None else "EP 候選"]
                  + ([f"催化劑：{catalyst}"] if catalyst else []),
        )
        return self._finalize(setup)


# ----------------------------------------------------------------------------
# 盤中觸發
# ----------------------------------------------------------------------------
class IntradayTrigger:
    """
    bars = 當日正規時段分鐘 K（index 需為紐約時區），最後一根可為正在形成的 K。
    only_latest=True（即時模式）：只接受最後 fresh_bars 根內發生的觸發。
    """

    def __init__(self, cfg: AppConfig):
        self.cfg = cfg

    def check(self, setup: DailySetup, bars: pd.DataFrame, timeframe: str = "5m",
              only_latest: bool = False) -> Signal | None:
        if bars is None or len(bars) < 2:
            return None
        b = invert_ohlc(bars) if setup.side == Side.SHORT.value else bars[["open", "high", "low", "close", "volume"]]
        fn = {SetupType.PULLBACK.value: self._pullback,
              SetupType.BREAKOUT.value: self._breakout,
              SetupType.EP.value: self._ep}[setup.setup]
        sig = fn(setup, b, timeframe, only_latest)
        if sig and only_latest:
            # 防追高：現價不可高於進場價超過 max_chase_pct
            last_px = float(bars["close"].iloc[-1])
            chase = (last_px / sig.entry - 1) * 100 * (1 if sig.side == Side.LONG.value else -1)
            if chase > self.cfg.signals.max_chase_pct:
                log.info("%s 觸發但已追高 %.2f%%，放棄", setup.symbol, chase)
                return None
        return sig

    # --------------------------------------------------------------
    def _accept_index(self, i: int, n: int, only_latest: bool) -> bool:
        return (not only_latest) or i >= n - self.cfg.signals.fresh_bars

    def _finalize(self, setup: DailySetup, ts, entry: float, stop_info, tf: str, reason: str,
                  extra: dict) -> Signal:
        stop, kind, _ = stop_info
        if setup.side == Side.SHORT.value:
            entry_r, stop_r = 1.0 / entry - TICK, 1.0 / stop + TICK
        else:
            entry_r, stop_r = entry + TICK, stop - TICK
        return Signal(symbol=setup.symbol, setup=setup.setup, side=setup.side, timestamp=ts,
                      entry=round(entry_r, 2), stop=round(stop_r, 2), stop_type=kind,
                      adr_pct=setup.adr_pct, timeframe=tf, reason=reason, score=setup.score,
                      extra=extra)

    # ---------------- 方法 1：回調 —— 急跌碰支撐後 V 型反轉，漲過前一根高點 ----------------
    def _pullback(self, setup: DailySetup, b: pd.DataFrame, tf: str, only_latest: bool) -> Signal | None:
        c = self.cfg.signals.pullback
        lv = setup.levels
        ref = lv["ref_price"]
        tol = c.support_tolerance_adr * setup.adr_pct / 100 * ref
        undercut = c.support_undercut_adr * setup.adr_pct / 100 * ref
        o, h, l = b["open"].values, b["high"].values, b["low"].values
        n = len(b)
        lod, touched = math.inf, False
        session_high = -math.inf
        for i in range(n):
            if i > 0 and touched and h[i] > h[i - 1] and self._accept_index(i, n, only_latest):
                entry = max(h[i - 1], o[i])
                from_lod = (entry / lod - 1) * 100
                if from_lod <= c.max_from_lod_pct:            # 避免追高（距 LOD ≤ 3%）
                    st = compute_stop(entry, lod, l[i - 1], setup.adr_pct, self.cfg.risk)
                    if st:
                        drop = (session_high / lod - 1) * 100 if np.isfinite(session_high) else 0
                        v_shape = drop >= 0.5 * setup.adr_pct
                        return self._finalize(
                            setup, b.index[i], entry, st, tf,
                            f"回調至支撐 {to_real(lv['zone_low'], setup.side):.2f}-"
                            f"{to_real(lv['zone_high'], setup.side):.2f} 後反轉，漲過前一根 K 高點"
                            + ("（V 型急跌反轉）" if v_shape else ""),
                            {"bar_index": i, "lod": to_real(lod, setup.side), "v_shape": v_shape,
                             "from_lod_pct": round(from_lod, 2)})
            session_high = max(session_high, h[i])
            lod = min(lod, l[i])
            if lod < lv["zone_low"] - undercut:
                return None                                   # 支撐失效（跌穿過深）
            if lod <= lv["zone_high"] + tol:
                touched = True
        return None

    # ---------------- 方法 2：突破 —— 過 PDH 或 ORH ----------------
    def _breakout(self, setup: DailySetup, b: pd.DataFrame, tf: str, only_latest: bool) -> Signal | None:
        c = self.cfg.signals.breakout
        pdh = setup.levels["pdh"]
        o, h, l = b["open"].values, b["high"].values, b["low"].values
        mins = np.array([minutes_from_open(ts) for ts in b.index])
        n = len(b)
        tfm = TF_MINUTES.get(tf, 5)
        or_mask = mins < c.or_minutes
        gap_above_pdh = o[0] > pdh                      # 跳空過 PDH → 只用 ORH
        orh = None
        for i in range(1, n):
            if orh is None and mins[i] >= c.or_minutes and or_mask[:i].any():
                orh = h[:i][or_mask[:i]].max()
            levels = []
            if not gap_above_pdh and h[i] > pdh and h[:i].max() <= pdh:
                levels.append(("PDH", pdh))
            if orh is not None and mins[i] >= c.or_minutes and h[i] > orh and h[:i].max() <= orh:
                levels.append(("ORH", orh))
            if not levels or not self._accept_index(i, n, only_latest):
                continue
            name, level = min(levels, key=lambda x: x[1])
            entry = max(level, o[i])
            lod = min(l[:i].min(), o[i])
            st = compute_stop(entry, lod, l[i - 1], setup.adr_pct, self.cfg.risk)
            if st:
                return self._finalize(setup, b.index[i], entry, st, tf,
                                      f"整理收窄後突破 {name} {to_real(level, setup.side):.2f}",
                                      {"bar_index": i, "trigger": name, "lod": to_real(lod, setup.side),
                                       "orh_minutes": c.or_minutes, "tf_minutes": tfm})
        return None

    # ---------------- 方法 3：EP —— 等假跌破（undercut）或 ORH ----------------
    def _ep(self, setup: DailySetup, b: pd.DataFrame, tf: str, only_latest: bool) -> Signal | None:
        c = self.cfg.signals.ep
        prev_close, avg_vol = setup.levels["prev_close"], setup.levels.get("avg_vol", np.nan)
        o, h, l, v = b["open"].values, b["high"].values, b["low"].values, b["volume"].values
        gap = (o[0] / prev_close - 1) * 100
        if gap < c.min_gap_pct:
            return None
        mins = np.array([minutes_from_open(ts) for ts in b.index])
        tfm = TF_MINUTES.get(tf, 5)
        or_idx = np.flatnonzero(mins < c.or_minutes)
        if len(or_idx) == 0:
            return None
        start = int(or_idx[-1]) + 1
        or_low, or_high = l[:start].min(), h[:start].max()
        cumv = np.cumsum(v)
        n = len(b)
        undercut_i = None
        for i in range(start, n):
            elapsed = max(mins[i] + tfm, 1)
            rvol = cumv[i] / avg_vol / (elapsed / 390.0) if avg_vol and np.isfinite(avg_vol) else np.inf
            lod = l[:i].min()
            if c.mode == "undercut":
                if undercut_i is None:
                    if l[i] < or_low:
                        undercut_i = i                       # 先砸破開盤區間低點（假跌破）
                    continue
                if i > undercut_i and h[i] > h[i - 1]:
                    entry, level_name = max(h[i - 1], o[i]), "假跌破後漲過前一根 K 高點"
                else:
                    continue
            else:
                if h[i] > or_high and h[start:i].max(initial=-np.inf) <= or_high:
                    entry, level_name = max(or_high, o[i]), f"突破開盤區間高點 ORH {to_real(or_high, setup.side):.2f}"
                else:
                    continue
            if not self._accept_index(i, n, only_latest):
                continue
            if rvol < c.min_rvol:
                continue
            if lod <= prev_close:                            # 缺口已回補 → 放棄
                return None
            st = compute_stop(entry, lod, l[i - 1], setup.adr_pct, self.cfg.risk)
            if st:
                return self._finalize(setup, b.index[i], entry, st, tf,
                                      f"EP 跳空 {gap:.1f}%，{level_name}（RVOL≈{rvol:.1f}）",
                                      {"bar_index": i, "gap_pct": round(gap, 2), "rvol": round(float(rvol), 2),
                                       "lod": to_real(lod, setup.side)})
        return None
