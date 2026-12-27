"""
策略決策輔助模組（規則引擎）

依 Martin Luk × Qullamaggie 規則，自動將每日掃描結果整理成三類明確結論：
  1. 優先關注（已形成日線設置）：排出 #1 / #2 / #3，直接列出盤中觸發條件、
     止損硬上限與和其他標的的比較原因。
  2. 強勢但乖離過大：趨勢極佳但已拉離 9 EMA，不可追高，等 3~7 天回調。
  3. 建議跳過：在 50/150 EMA 下方或 3M/6M 為負的空頭反彈股。

⚠️ 本模組僅為策略規則自動評比，不構成投資建議。所有進場仍須等盤中觸發並嚴守止損。
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .config import AppConfig
from .models import DailySetup, SetupType
from .signals import max_stop_pct


@dataclass
class RankedCandidate:
    rank: int
    symbol: str
    setups: list[str]
    side: str
    score: float
    trend_label: str
    adr_pct: float
    stop_cap_pct: float
    trigger_text: str
    reasons: list[str] = field(default_factory=list)
    cautions: list[str] = field(default_factory=list)


def _trend_quality(row: pd.Series | None) -> tuple[float, str, list[str], list[str]]:
    """評估均線排列與多週期動能，回傳 (加分, 標籤, 優點, 風險提醒)。"""
    if row is None:
        return 0.0, "無完整均線資料", [], ["請於圖表確認價格是否在 50 / 150 EMA 上方"]

    c = float(row.get("close", np.nan))
    e9 = float(row.get("ema9", np.nan))
    e21 = float(row.get("ema21", np.nan))
    e50 = float(row.get("ema50", np.nan))
    e150 = float(row.get("ema150", np.nan))
    p1m = float(row.get("perf_1m", np.nan))
    p3m = float(row.get("perf_3m", np.nan))
    p6m = float(row.get("perf_6m", np.nan))

    pts = 0.0
    pros, cons = [], []

    full_4 = np.isfinite(e150) and (e9 > e21 > e50 > e150) and c > e21
    full_3 = (e9 > e21 > e50) and c > e21

    if full_4:
        pts += 4.0
        label = "四線多頭排列 (9>21>50>150)"
        pros.append("標準四線多頭排列，上方幾乎無套牢壓力")
    elif full_3 and (not np.isfinite(e150) or c > e150):
        pts += 2.5
        label = "三線多頭排列 (站上 150 EMA)"
        pros.append("9 > 21 > 50 EMA 且站上 150 EMA")
        if np.isfinite(e150) and e50 < e150:
            cons.append("50 EMA 仍在 150 EMA 下方，中長期結構剛翻多")
    elif c > e50:
        pts += 1.0
        label = "偏多但均線未完全對齊"
        if np.isfinite(e150) and c < e150:
            pts -= 1.5
            cons.append(f"價格仍在 150 EMA ({e150:.2f}) 下方，留意前波壓力")
    else:
        pts -= 3.0
        label = "空頭結構 (低於 50 EMA)"
        cons.append("收盤低於 50 EMA，不符強勢主升段條件")

    if np.isfinite(p1m) and np.isfinite(p3m) and np.isfinite(p6m):
        if p1m > 0 and p3m > 0 and p6m > 0:
            pts += 2.0
            pros.append(f"1M/3M/6M 全面正報酬 ({p1m:+.1f}% / {p3m:+.1f}% / {p6m:+.1f}%)")
        else:
            if p3m < 0:
                pts -= 1.5
                cons.append(f"近 3 個月為負 ({p3m:+.1f}%)")
            if p6m < 0:
                pts -= 1.0
                cons.append(f"近 6 個月為負 ({p6m:+.1f}%)")

    if row.get("category") == "Leading":
        pts += 1.5
    elif row.get("category") == "Lagging":
        pts -= 2.0
        cons.append("相對強度屬 Lagging（落後股）")

    return pts, label, pros, cons


def _trigger_instruction(group: list[DailySetup]) -> str:
    parts = []
    for s in group:
        dl = s.display_levels
        if s.setup == SetupType.PULLBACK.value:
            zl, zh = dl.get("zone_low"), dl.get("zone_high")
            z = f"{zl}~{zh}" if zl and zh and zl != zh else f"{zl or zh}"
            parts.append(f"【回調】開盤急跌碰支撐 {z} 後拉回，分鐘圖漲過前一根 K 高點進場")
        elif s.setup == SetupType.BREAKOUT.value:
            pdh = dl.get("pdh")
            parts.append(f"【突破】突破昨日高點 {pdh} 或 5 分鐘開盤區間高點 (ORH) 進場")
        elif s.setup == SetupType.EP.value:
            parts.append("【EP】等開盤先砸破 5m 開盤低點後，再漲過前一根 K 高點進場")
    return " ；或 ".join(parts)


def build_advice(cfg: AppConfig, metrics: pd.DataFrame, setups: list[DailySetup],
                 leading: pd.DataFrame | None = None, regime: dict | None = None) -> dict:
    """產出完整的策略決策評比結果（字典結構，供 Dashboard 與 CLI 共用）。"""
    m = metrics.copy() if metrics is not None and len(metrics) else pd.DataFrame()
    if len(m) and "symbol" in m.columns:
        m = m.set_index("symbol")

    # 1. 將同一標的的多重設置合併並評分
    by_sym: dict[str, list[DailySetup]] = {}
    for s in setups:
        by_sym.setdefault(s.symbol, []).append(s)

    ranked: list[RankedCandidate] = []
    for sym, grp in by_sym.items():
        row = m.loc[sym] if len(m) and sym in m.index else None
        t_pts, t_label, pros, cons = _trend_quality(row)
        setup_names = [s.setup for s in grp]
        # 方法優先加分：Pullback 優先，雙重設置額外加分
        s_pts = max(s.score for s in grp)
        if SetupType.PULLBACK.value in setup_names:
            s_pts += 1.0
        if len(set(setup_names)) >= 2:
            s_pts += 1.2
            pros.append("同時符合回調與突破雙重條件，進場彈性高")
        adr = float(grp[0].adr_pct)
        stop_cap = round(max_stop_pct(adr, cfg.risk), 2)
        notes = [n for s in grp for n in s.notes]
        total_score = round(t_pts + s_pts, 2)
        ranked.append(RankedCandidate(
            rank=0, symbol=sym, setups=setup_names, side=grp[0].side, score=total_score,
            trend_label=t_label, adr_pct=round(adr, 2), stop_cap_pct=stop_cap,
            trigger_text=_trigger_instruction(grp), reasons=pros + notes, cautions=cons,
        ))

    ranked.sort(key=lambda x: x.score, reverse=True)
    for idx, item in enumerate(ranked, 1):
        item.rank = idx

    # 2. 從強勢股名單分出「乖離過大等回調」與「空頭反彈跳過」
    pool = leading.copy() if leading is not None and len(leading) else m.copy()
    if len(pool) and "symbol" in pool.columns:
        pool = pool.set_index("symbol")

    wait_pullback = []
    skip_list = []
    for sym, row in pool.iterrows():
        if sym in by_sym:
            continue
        c = float(row.get("close", np.nan))
        e9 = float(row.get("ema9", np.nan))
        e21 = float(row.get("ema21", np.nan))
        e50 = float(row.get("ema50", np.nan))
        e150 = float(row.get("ema150", np.nan))
        p3m = float(row.get("perf_3m", np.nan))
        p6m = float(row.get("perf_6m", np.nan))
        ext9 = (c / e9 - 1) * 100 if np.isfinite(e9) and e9 > 0 else 0.0

        below_major = (np.isfinite(e50) and c < e50) or (np.isfinite(e150) and c < e150)
        neg_mt = (np.isfinite(p3m) and p3m < 0) and (np.isfinite(p6m) and p6m < 0)

        if below_major or neg_mt:
            why = []
            if np.isfinite(e50) and c < e50:
                why.append(f"低於 50 EMA ({e50:.2f})")
            if np.isfinite(e150) and c < e150:
                why.append(f"低於 150 EMA ({e150:.2f})")
            if np.isfinite(p3m) and p3m < 0:
                why.append(f"3M {p3m:+.1f}%")
            if np.isfinite(p6m) and p6m < 0:
                why.append(f"6M {p6m:+.1f}%")
            skip_list.append({
                "symbol": sym, "close": round(c, 2),
                "perf_1m%": round(float(row.get("perf_1m", 0)), 1),
                "perf_3m%": round(p3m, 1) if np.isfinite(p3m) else np.nan,
                "跳過原因": "、".join(why) + "（空頭反彈，上方壓力重）",
            })
        elif e9 > e21 > e50 and c > e9:
            wait_pullback.append({
                "symbol": sym, "close": round(c, 2), "ema9": round(e9, 2),
                "距9EMA乖離%": round(ext9, 2),
                "perf_1m%": round(float(row.get("perf_1m", 0)), 1),
                "perf_3m%": round(p3m, 1) if np.isfinite(p3m) else np.nan,
                "建議": f"趨勢極強但已高於 9 EMA {ext9:+.1f}%，不可追高；等 3~7 天回調靠近 9/21 EMA",
            })

    wait_pullback.sort(key=lambda x: x["距9EMA乖離%"])

    # 3. 產出一段白話總結
    summary_lines = []
    if regime:
        if not regime.get("allow_longs", True):
            summary_lines.append("⛔ 目前大盤（QQQ/IWM）環境極弱，策略建議**暫停開新多單、保持現金觀望**。")
        elif regime.get("multiplier", 1.0) < 1.0:
            summary_lines.append(f"⚠️ 市場環境分數 `{regime['score']:+d}`，建議自動將單筆風險縮減為 `×{regime['multiplier']}`。")
        else:
            summary_lines.append(f"✅ 市場環境分數 `{regime['score']:+d}`（偏多），可正常依單筆風險執行。")

    if ranked:
        top = ranked[0]
        summary_lines.append(
            f"🏆 **目前最符合策略規則的首選：`{top.symbol}`**（綜合評分 `{top.score}`｜{top.trend_label}）。"
        )
        summary_lines.append(f"   • 進場觸發：{top.trigger_text}")
        summary_lines.append(f"   • 止損硬上限：`≤ {top.stop_cap_pct}%`（沒觸發或開盤跳空過遠導致止損超標就放棄）")
        if len(ranked) > 1:
            others = "、".join(f"`{x.symbol}` ({x.score}分)" for x in ranked[1:4])
            summary_lines.append(f"   • 次選對比：{others}。")
    else:
        summary_lines.append("📭 今日掃描沒有同時符合趨勢與型態的日線設置，建議**空手等待**，切勿硬找交易。")

    if wait_pullback:
        w_syms = "、".join(x["symbol"] for x in wait_pullback[:5])
        summary_lines.append(f"⏳ 強勢但太乖離（放名單等回調、勿追高）：{w_syms}。")
    if skip_list:
        s_syms = "、".join(x["symbol"] for x in skip_list[:5])
        summary_lines.append(f"🚫 雖在漲幅榜但屬空頭反彈（建議跳過）：{s_syms}。")

    return {
        "summary": "\n".join(summary_lines),
        "ranked": ranked,
        "wait_pullback": pd.DataFrame(wait_pullback),
        "skip_list": pd.DataFrame(skip_list),
    }


def format_advice_cli(advice: dict) -> str:
    lines = ["=== 策略決策建議 ===", advice["summary"], ""]
    if advice["ranked"]:
        lines.append("=== 優先關注明細（已形成設置）===")
        for r in advice["ranked"]:
            lines.append(
                f"#{r.rank} {r.symbol} [{', '.join(r.setups)}] 評分 {r.score} | {r.trend_label} | 止損上限 ≤{r.stop_cap_pct}%"
            )
            lines.append(f"   觸發：{r.trigger_text}")
            lines.append(f"   理由：{'；'.join(r.reasons)}")
            if r.cautions:
                lines.append(f"   注意：{'；'.join(r.cautions)}")
    return "\n".join(lines)
