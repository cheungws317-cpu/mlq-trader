"""
MLQ Trader Streamlit 儀表板 [規則 7.1 / 7.3]

啟動：streamlit run dashboard.py
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

from mlq import DISCLAIMER
from mlq.advisor import annotate_leading_levels, build_advice
from mlq.backtest import Backtester
from mlq.config import load_config, save_config
from mlq.data import load_universe, make_provider
from mlq.engine import TradingEngine
from mlq.models import ExitAction
from mlq.options import (
    OptionEvalConfig,
    compare_multi_symbol_options,
    compare_stock_vs_options,
    fetch_option_candidates,
    scan_us_market_options,
)
from mlq.performance import compute_stats, max_drawdown, target_path
from mlq.planner import EdgeAssumption, monte_carlo, plan_report
from mlq.watchlist import export_tradingview_watchlist, parse_tradingview_watchlist

CONFIG_PATH = "config/config.yaml"

st.set_page_config(page_title="MLQ Trader | Martin Luk × Qullamaggie", layout="wide")
st.title("MLQ Trader — Martin Luk × Qullamaggie 半自動交易系統")
st.warning(DISCLAIMER)


def render_tv_chart(symbol: str, interval: str = "D", height: int = 660) -> None:
    """內嵌 TradingView Advanced Chart，預載 EMA 9 / 21 / 50（不使用 RSI/MACD/KD）。"""
    sym = symbol.strip().upper()
    if not sym:
        return
    widget_cfg = {
        "autosize": False,
        "width": "100%",
        "height": height,
        "symbol": sym,
        "interval": interval,
        "timezone": "America/New_York",
        "theme": "dark",
        "style": "1",
        "locale": "zh_TW",
        "allow_symbol_change": True,
        "calendar": False,
        "hide_side_toolbar": False,
        "withdateranges": True,
        "studies": [
            {"id": "MAExp@tv-basicstudies", "inputs": {"length": 9}},
            {"id": "MAExp@tv-basicstudies", "inputs": {"length": 21}},
            {"id": "MAExp@tv-basicstudies", "inputs": {"length": 50}},
        ],
        "support_host": "https://www.tradingview.com",
    }
    if interval == "D":
        widget_cfg["range"] = "6M"
    html = f"""
    <!doctype html>
    <html>
    <head>
      <style>
        html, body {{ margin: 0; padding: 0; width: 100%; height: {height}px; overflow: hidden; background: transparent; }}
      </style>
    </head>
    <body>
      <div class="tradingview-widget-container" style="height:{height}px;width:100%;">
        <div class="tradingview-widget-container__widget" style="height:{height}px;width:100%;"></div>
        <script type="text/javascript"
          src="https://s3.tradingview.com/external-embedding/embed-widget-advanced-chart.js" async>
          {json.dumps(widget_cfg)}
        </script>
      </div>
    </body>
    </html>
    """
    components.html(html, height=height + 10)


def render_tv_quote(symbol: str, height: int = 115) -> None:
    """內嵌 TradingView Single Quote 即時報價條（即時價、漲跌額與漲跌幅）。"""
    sym = symbol.strip().upper()
    if not sym:
        return
    widget_cfg = {
        "symbol": sym,
        "width": "100%",
        "isTransparent": True,
        "colorTheme": "dark",
        "locale": "zh_TW",
    }
    html = f"""
    <div class="tradingview-widget-container" style="width:100%;">
      <div class="tradingview-widget-container__widget"></div>
      <script type="text/javascript"
        src="https://s3.tradingview.com/external-embedding/embed-widget-single-quote.js" async>
        {json.dumps(widget_cfg)}
      </script>
    </div>
    """
    components.html(html, height=height)


def tv_symbol(sym: str, exchanges: dict | None = None) -> str:
    s = sym.strip().upper()
    if ":" in s or not exchanges:
        return s
    ex = exchanges.get(s)
    return f"{ex}:{s}" if ex else s


cfg = load_config(CONFIG_PATH)
engine = TradingEngine(cfg)

tabs = st.tabs([
    "📊 績效總覽", "✅ 待確認訂單", "💼 持倉管理", "🔍 選股掃描與觀察名單",
    "📐 期權比較", "🎯 目標規劃器", "🧪 回測", "📓 交易日誌", "⚙️ 參數設定",
])

# ------------------------------------------------------------------
# 1. 績效總覽
# ------------------------------------------------------------------
with tabs[0]:
    trades = engine.journal.closed_trades_df()
    eq = engine.journal.equity_series()
    st_dict = compute_stats(trades, eq, cfg.account.initial_capital, cfg.account.target_return_pct,
                            cfg.account.duration_months, start=cfg.account.start_date)

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("目前權益", f"${st_dict['equity']:,.2f}", f"{st_dict['return_pct']:+.2f}%")
    c2.metric("距目標還差", f"${st_dict['remaining_to_target']:,.2f}",
              f"進度 {st_dict['progress_pct']:.1f}%")
    c3.metric("最大回撤", f"{st_dict['max_drawdown_pct']:.2f}%")
    c4.metric("勝率 / 平均 R",
              f"{st_dict['win_rate'] if pd.notna(st_dict['win_rate']) else 0:.1f}%",
              f"平均 {st_dict['avg_r'] if pd.notna(st_dict['avg_r']) else 0:+.2f}R")
    c5.metric("目前連虧", f"{st_dict['current_losing_streak']} 筆",
              f"最長 {st_dict['max_losing_streak']} 筆")

    regime = engine.journal.get_kv("last_regime")
    if regime:
        st.info(f"**市場環境**（{regime.get('ts', '')}）｜分數 `{regime['score']:+d}`｜"
                f"風險乘數 `×{regime['multiplier']}`｜" + " / ".join(regime.get("details", [])))

    if len(eq):
        tp = target_path(cfg.account.initial_capital, cfg.account.target_return_pct,
                         cfg.account.start_date or eq.index[0], cfg.account.duration_months, eq.index)
        chart_df = pd.DataFrame({"實際權益": eq, "達標路徑": tp})
        st.subheader("資金曲線 vs 達標路徑")
        st.line_chart(chart_df)
        _, dd = max_drawdown(eq)
        st.subheader("回撤曲線 (%)")
        st.area_chart(dd.rename("回撤 %"))
    else:
        st.caption("尚無資金快照。執行 `python main.py eod` 或完成交易後將顯示資金曲線。")

    if st_dict.get("by_setup"):
        st.subheader("各買法表現")
        st.dataframe(pd.DataFrame(st_dict["by_setup"]).T, use_container_width=True)

# ------------------------------------------------------------------
# 2. 待確認訂單（半自動核心）
# ------------------------------------------------------------------
with tabs[1]:
    engine.journal.expire_pending()
    pending = engine.journal.list_pending("pending")
    st.caption(f"目前執行模式：`{cfg.execution.mode}` ｜ 券商：`{cfg.execution.broker}`")
    if not pending:
        st.info("目前沒有待確認訂單。")
    for plan, row in pending:
        with st.container(border=True):
            st.markdown(f"### {plan.signal.symbol} — `{plan.signal.setup.upper()}` ({plan.signal.side})")
            st.code(plan.summary())
            st.caption(f"建立：{row['created']} ｜ 到期：{row['expires']} ｜ 來源：{plan.signal.source}")
            b1, b2 = st.columns(2)
            if b1.button("✅ 確認送出下單", key=f"ok_{plan.id}", type="primary"):
                pos = engine.orders.approve(plan.id)
                st.success(f"已送出 {pos.symbol} {pos.shares} 股 @ {pos.entry_price:.2f}")
                st.rerun()
            if b2.button("❌ 拒絕", key=f"no_{plan.id}"):
                engine.orders.reject(plan.id, "儀表板人工拒絕")
                st.warning(f"已拒絕 {plan.id}")
                st.rerun()
            with st.expander(f"📈 查看 {plan.signal.symbol} TradingView 圖表（確認進場點與止損）"):
                render_tv_chart(plan.signal.symbol, interval="5", height=480)

# ------------------------------------------------------------------
# 3. 持倉管理
# ------------------------------------------------------------------
with tabs[2]:
    positions = engine.journal.open_positions()
    if st.button("🔄 執行 EOD 檢查（Breakeven / 9-21 EMA）"):
        for line in engine.run_eod_management():
            st.write(line)
        st.rerun()
    if not positions:
        st.info("目前無持倉。")
    for p in positions:
        with st.container(border=True):
            c1, c2, c3, c4 = st.columns([3, 2, 2, 2])
            c1.markdown(f"**{p.symbol}** (`{p.side}` / `{p.setup}`) — **{p.shares}** 股 @ `{p.entry_price:.2f}`")
            c1.caption(f"進場理由：{p.reason}")
            c2.metric("目前止損", f"{p.stop:.2f}", f"初始 {p.initial_stop:.2f}")
            c3.metric("移動止損線", f"EMA {p.trail_ema}", f"最高 {p.max_r:.1f}R")
            if c4.button("放寬至 21 EMA", key=f"w21_{p.id}"):
                p.trail_ema = cfg.exits.wide_trail_ema
                engine.journal.update_position(p)
                st.rerun()
            if c4.button("市價全平", key=f"cl_{p.id}"):
                engine.orders.apply_exit(p, ExitAction("exit_all", "儀表板手動平倉"))
                st.rerun()
            with st.expander(f"📈 查看 {p.symbol} TradingView 日線圖（9/21 EMA 移動止損）"):
                render_tv_chart(p.symbol, interval="D", height=480)

# ------------------------------------------------------------------
# 4. 選股掃描與 TradingView Watchlist
# ------------------------------------------------------------------
with tabs[3]:
    scope_choice = st.radio(
        "掃描範圍",
        ["🇺🇸 全美股（TradingView Screener 初篩 NYSE/NASDAQ/AMEX）", "📁 自訂名單（config/universe.txt）"],
        index=0 if cfg.scanner.use_tradingview_screener else 1,
        horizontal=True,
    )
    use_tv_us = scope_choice.startswith("🇺🇸")

    col_a, col_b = st.columns(2)
    if col_a.button("🚀 執行每日強勢股掃描", type="primary"):
        with st.spinner("正在掃描全美股並精算 EMA/AVWAP/買法設置（約 15~40 秒）..." if use_tv_us else "掃描中..."):
            res = engine.run_daily_scan(use_tv_us=use_tv_us)
        st.success(f"完成！範圍：{res['scope']}｜符合強勢條件 {len(res['leading'])} 檔，日線設置 {len(res['setups'])} 個。")
    if col_b.button("⚡ 執行盤前跳空掃描"):
        with st.spinner("抓取盤前跳空報價..."):
            g = engine.run_gapper_scan(use_tv_us=use_tv_us)
        if len(g):
            st.dataframe(g, use_container_width=True)
        else:
            st.info("目前無符合條件之跳空股。")

    last_scope = engine.journal.get_kv("last_scan_scope")
    if last_scope:
        st.caption(f"最近一次掃描範圍：**{last_scope}**")

    scan_dir = Path("data/scans")
    metrics_df = pd.read_csv(scan_dir / "metrics.csv") if (scan_dir / "metrics.csv").exists() else pd.DataFrame()
    leading_df = pd.read_csv(scan_dir / "leading.csv") if (scan_dir / "leading.csv").exists() else pd.DataFrame()
    setups = engine.load_active_setups()
    regime = engine.journal.get_kv("last_regime")

    # 🧭 策略決策建議（直接告訴你優先看哪檔、和其他比較與原因）
    if len(metrics_df) or setups:
        advice = build_advice(cfg, metrics_df, setups, leading_df, regime)
        st.subheader("🧭 策略決策建議（依 Martin Luk × Qullamaggie 規則自動評比）")
        st.info(advice["summary"])

        medals = {1: "🥇", 2: "🥈", 3: "🥉"}
        exchanges_map = engine.journal.get_kv("last_exchanges", {}) or {}
        tf_map = {"日線 (D)": "D", "1 小時 (60m)": "60", "15 分 (15m)": "15", "5 分 (5m)": "5", "1 分 (1m)": "1"}
        if advice["ranked"]:
            st.markdown("#### 🎯 明日優先關注排名（內嵌 TradingView 即時報價與圖表，等盤中觸發才買）")
            rc1, rc2, rc3 = st.columns([1, 1, 1])
            rank_tf_label = rc1.selectbox("排名圖表週期", list(tf_map.keys()), index=0, key="rank_tv_tf")
            expand_mode = rc2.selectbox(
                "預設展開圖表",
                ["前 3 名", "前 1 名", "全部展開", "全部摺疊"],
                index=0,
                key="rank_tv_expand",
            )
            chart_h = int(rc3.selectbox("圖表高度 (px)", [560, 660, 780, 900], index=1, key="rank_tv_h"))
            expand_n = {"前 3 名": 3, "前 1 名": 1, "全部展開": 999, "全部摺疊": 0}[expand_mode]

            for r in advice["ranked"]:
                tv_sym = tv_symbol(r.symbol, exchanges_map)
                with st.container(border=True):
                    head_col, stat_col = st.columns([3, 1])
                    head_col.markdown(
                        f"### {medals.get(r.rank, '🔹')} #{r.rank} `{r.symbol}` — "
                        f"`{' + '.join(s.upper() for s in r.setups)}` ｜ {r.trend_label}"
                    )
                    stat_col.metric("綜合評分", f"{r.score:.1f}", f"止損上限 ≤ {r.stop_cap_pct}%")
                    # 即時報價條（TradingView Single Quote）
                    render_tv_quote(tv_sym, height=110)
                    # 參考進場 / 止損 / 止盈目標價位
                    m1, m2, m3, m4, m5 = st.columns(5)
                    m1.metric("參考進場價", f"${r.entry_ref:.2f}")
                    m2.metric("參考止損價", f"${r.stop_price:.2f}", f"-{r.stop_pct:.2f}%", delta_color="inverse")
                    m3.metric("止盈 3R (減碼15%)", f"${r.tp_3r:.2f}", f"+{r.stop_pct * 3:.1f}%")
                    m4.metric("止盈 5R", f"${r.tp_5r:.2f}", f"+{r.stop_pct * 5:.1f}%")
                    m5.metric("止盈 10R / 9EMA", f"${r.tp_10r:.2f}", f"9EMA ${r.trail_ema9:.2f}")
                    st.markdown(f"**盤中觸發條件**：{r.trigger_text}")
                    st.markdown("**入選原因**：" + "；".join(r.reasons))
                    if r.cautions:
                        st.warning("**注意風險**：" + "；".join(r.cautions))
                    with st.expander(
                        f"📈 {r.symbol} TradingView 即時圖表（{rank_tf_label}｜EMA 9/21/50）",
                        expanded=(r.rank <= expand_n),
                    ):
                        render_tv_chart(tv_sym, interval=tf_map[rank_tf_label], height=chart_h)

        # 全強勢股每檔止損與止盈總表
        if len(leading_df):
            st.subheader("🎯 強勢股止損與止盈價位總表（每檔股票）")
            st.caption("止損遵循硬上限 min(3%, 0.5×ADR)；達 3R 且乖離過大先減碼 15%，剩餘倉位以日線 9 EMA（大波段 21 EMA）移動止損。")
            annotated_leading = annotate_leading_levels(leading_df, cfg, setups)
            st.dataframe(annotated_leading, use_container_width=True, hide_index=True)

        c_wait, c_skip = st.columns(2)
        with c_wait:
            st.markdown("#### ⏳ 強勢但乖離過大（勿追高，等 3~7 天回調）")
            if len(advice["wait_pullback"]):
                st.dataframe(advice["wait_pullback"], use_container_width=True, hide_index=True)
            else:
                st.caption("目前無過度乖離標的。")
        with c_skip:
            st.markdown("#### 🚫 建議跳過（空頭反彈／低於主要均線）")
            if len(advice["skip_list"]):
                st.dataframe(advice["skip_list"], use_container_width=True, hide_index=True)
            else:
                st.caption("目前無需跳過之反彈股。")
    else:
        advice = {"ranked": []}

    # 內嵌 TradingView 圖表（依評比優先順序排列）
    st.subheader("📈 TradingView 即時圖表（預載 EMA 9 / 21 / 50）")
    chart_syms: list[str] = [r.symbol for r in advice["ranked"]]
    for s in setups:
        if s.symbol not in chart_syms:
            chart_syms.append(s.symbol)
    if len(leading_df) and "symbol" in leading_df.columns:
        for sym in leading_df["symbol"].astype(str):
            if sym not in chart_syms:
                chart_syms.append(sym)
    for bench in ("QQQ", "IWM"):
        if bench not in chart_syms:
            chart_syms.append(bench)

    tc1, tc2, tc3 = st.columns([2, 2, 1])
    picked = tc1.selectbox("快速選擇標的（依優先順序：#1 設置 → 強勢股 → 大盤）", chart_syms, index=0)
    custom = tc2.text_input("或手動輸入代號（例如 NASDAQ:NVDA）", value="")
    tf_map = {"日線 (D)": "D", "1 小時 (60m)": "60", "15 分 (15m)": "15", "5 分 (5m)": "5", "1 分 (1m)": "1"}
    tf_label = tc3.selectbox("週期", list(tf_map.keys()), index=0)
    active_sym = custom.strip().upper() or picked
    render_tv_chart(active_sym, interval=tf_map[tf_label], height=660)

    with st.expander("📋 展開所有日線設置原始明細"):
        if setups:
            st.dataframe(pd.DataFrame([{
                "symbol": s.symbol, "setup": s.setup, "side": s.side,
                "adr%": round(s.adr_pct, 1), "levels": str(s.display_levels), "notes": " | ".join(s.notes),
            } for s in setups]), use_container_width=True)

    st.subheader("TradingView Watchlist 匯入 / 匯出")
    if (scan_dir / "tradingview_watchlist.txt").exists():
        tv_txt = (scan_dir / "tradingview_watchlist.txt").read_text(encoding="utf-8")
        st.download_button("⬇️ 下載 TradingView Watchlist (.txt)", tv_txt, "mlq_watchlist.txt")
    uploaded = st.file_uploader("匯入 TradingView 匯出的 Watchlist (.txt) 作為股票池", type=["txt"])
    if uploaded:
        text = uploaded.read().decode("utf-8", errors="ignore")
        groups = parse_tradingview_watchlist(text)
        Path(cfg.scanner.universe_file).parent.mkdir(parents=True, exist_ok=True)
        Path(cfg.scanner.universe_file).write_text(export_tradingview_watchlist(groups), encoding="utf-8")
        st.success(f"已更新股票池 {cfg.scanner.universe_file}（共 {sum(len(v) for v in groups.values())} 檔）")

# ------------------------------------------------------------------
# 5. 期權比較（正股 vs ITM/ATM/OTM 期權 + 多檔橫向比較）
# ------------------------------------------------------------------
with tabs[4]:
    st.subheader("📐 期權比較（嚴守 1R 風險、流動性與 IV/HV 檢核）")
    st.caption(
        "比較「直接買正股」與「波段期權（預設 25~90 DTE）」的買賣價差 (Spread%)、未平倉量 (OI)、"
        "IV/HV、每日 Theta 衰減，以及當正股達 +3R / +5R 時的預估報酬。若單口成本遠超 1R 或價差過大，系統會提醒改買正股。"
    )

    opt_ranked = [r.symbol for r in advice["ranked"]] if advice.get("ranked") else []
    default_multi = ",".join(opt_ranked[:5]) if opt_ranked else "NVDA,PLTR,APP,NET,CELH"
    stop_map = {r.symbol: r.stop_cap_pct for r in advice["ranked"]} if advice.get("ranked") else {}
    eq_now = engine.broker.get_equity()

    oc1, oc2, oc3, oc4 = st.columns(4)
    opt_side = oc1.selectbox("方向", ["long", "short"], format_func=lambda x: "做多 (Call)" if x == "long" else "做空 (Put)")
    min_dte = int(oc2.number_input("最短到期天數 (DTE)", value=25, min_value=7, max_value=180))
    max_dte = int(oc3.number_input("最長到期天數 (DTE)", value=90, min_value=14, max_value=365))
    hold_days = int(oc4.number_input("模擬達標持倉天數 (扣 Theta)", value=10, min_value=1, max_value=60))
    opt_cfg = OptionEvalConfig(min_dte=min_dte, max_dte=max_dte, hold_days_sim=hold_days)

    st.markdown("#### 1️⃣ 🇺🇸 全美股期權掃描（TradingView 全美股初篩 → 平行掃描選擇權鏈排名）")
    u1, u2, u3 = st.columns([1, 1, 1])
    us_limit = int(u1.slider("初篩檔數（全美股強勢前 N 檔）", 15, 100, 35, 5))
    us_dvol_m = float(u2.number_input("最小日成交金額 ($M)", value=100.0, min_value=50.0, step=50.0))
    only_good = u3.checkbox("只顯示「✅ 優質期權」", value=False)
    if st.button("🇺🇸 一鍵掃描全美股期權", type="primary"):
        prog = st.progress(0.0, text="正在從 TradingView 初篩全美股高流動性動能股...")

        def _cb(done, total, sym):
            prog.progress(done / max(total, 1), text=f"平行分析選擇權鏈 ({done}/{total})：{sym}")

        us_df, us_summary = scan_us_market_options(
            eq_now, cfg.risk.risk_per_trade_pct, side=opt_side,
            limit=us_limit, min_dvol=us_dvol_m * 1e6,
            opt_cfg=opt_cfg, only_qualified=only_good, progress_cb=_cb,
        )
        prog.empty()
        st.session_state["us_opt_df"] = us_df
        st.session_state["us_opt_summary"] = us_summary

    if "us_opt_summary" in st.session_state:
        st.info(st.session_state["us_opt_summary"])
    if "us_opt_df" in st.session_state and len(st.session_state["us_opt_df"]):
        st.dataframe(st.session_state["us_opt_df"], use_container_width=True, hide_index=True)

    st.divider()
    st.markdown("#### 2️⃣ 自訂多檔候選股期權橫向比較")
    multi_in = st.text_input("比較標的（逗號分隔，預設帶入最新掃描前 5 檔）", value=default_multi)
    if st.button("⚖️ 開始自訂多檔期權比較"):
        syms_m = [s.strip().upper() for s in multi_in.split(",") if s.strip()][:10]
        with st.spinner(f"正在抓取 {len(syms_m)} 檔即時選擇權鏈與計算 Greeks..."):
            mdf = compare_multi_symbol_options(syms_m, eq_now, cfg.risk.risk_per_trade_pct,
                                               stop_pct_map=stop_map, side=opt_side, opt_cfg=opt_cfg)
        if len(mdf):
            st.dataframe(mdf, use_container_width=True, hide_index=True)
        else:
            st.warning("無法取得期權資料，請確認標的代號與網路連線。")

    st.divider()
    st.markdown("#### 3️⃣ 單一標的深度比較：正股 vs ITM / ATM / OTM 期權")
    us_top_syms = (list(st.session_state["us_opt_df"]["symbol"].head(15))
                   if "us_opt_df" in st.session_state and len(st.session_state["us_opt_df"]) else [])
    s_opts = []
    for sym in us_top_syms + opt_ranked + ["NVDA", "PLTR", "APP", "NET", "CELH", "AXON", "QQQ"]:
        if sym not in s_opts:
            s_opts.append(sym)
    sc1, sc2, sc3 = st.columns([2, 2, 1])
    pick_sym = sc1.selectbox("選擇標的", s_opts, index=0, key="opt_pick")
    custom_sym = sc2.text_input("或手動輸入代號", value="", key="opt_custom")
    target_sym = custom_sym.strip().upper() or pick_sym
    default_stop = float(stop_map.get(target_sym, 2.5))
    stop_in = sc3.number_input("假設正股止損 %", value=default_stop, min_value=0.5, max_value=5.0, step=0.25)

    if st.button(f"🔍 分析 {target_sym} 正股 vs 期權"):
        with st.spinner(f"正在抓取 {target_sym} 選擇權鏈並進行 Black-Scholes 模擬..."):
            chain = fetch_option_candidates(target_sym, side=opt_side, opt_cfg=opt_cfg)
            comp = compare_stock_vs_options(chain, eq_now, cfg.risk.risk_per_trade_pct,
                                            stop_in, side=opt_side, opt_cfg=opt_cfg)
        st.info(comp["summary"])
        if len(comp["table"]):
            st.markdown("##### 📊 正股 vs 各類型最佳合約對照表")
            st.dataframe(comp["table"], use_container_width=True, hide_index=True)
        if len(chain):
            with st.expander(f"📋 展開 {target_sym} 所有篩選合約明細（共 {len(chain)} 檔，依品質分排序）"):
                st.dataframe(chain, use_container_width=True, hide_index=True)

# ------------------------------------------------------------------
# 6. 目標規劃器
# ------------------------------------------------------------------
with tabs[5]:
    c1, c2, c3, c4 = st.columns(4)
    p_cap = c1.number_input("本金 ($)", value=float(cfg.account.initial_capital), min_value=500.0, step=1000.0)
    p_tgt = c2.number_input("目標報酬率 (%)", value=float(cfg.account.target_return_pct), min_value=5.0, step=25.0)
    p_mon = c3.number_input("交易時長 (月)", value=int(cfg.account.duration_months), min_value=1, max_value=60)
    p_rsk = c4.slider("單筆風險 (%)", 0.2, 1.0, float(cfg.risk.risk_per_trade_pct), 0.05)

    e1, e2, e3, e4 = st.columns(4)
    wr = e1.slider("預估勝率", 0.15, 0.55, 0.30, 0.01)
    awr = e2.slider("平均獲利 R", 2.0, 10.0, 4.0, 0.5)
    alr = e3.slider("平均虧損 R", 0.5, 1.2, 1.0, 0.1)
    tpm = e4.slider("每月交易筆數", 3, 40, 12)
    edge = EdgeAssumption(wr, awr, alr, tpm)
    st.code(plan_report(p_cap, p_tgt, p_mon, p_rsk, edge, cfg.risk.max_risk_pct))
    mc = monte_carlo(p_cap, p_rsk, edge, p_mon, p_tgt)
    st.json(mc)

# ------------------------------------------------------------------
# 7. 回測
# ------------------------------------------------------------------
with tabs[6]:
    b1, b2, b3 = st.columns(3)
    bt_syms = b1.text_input("回測標的（留空則用 universe.txt）", value="")
    bt_period = b2.selectbox("資料長度", ["1y", "2y", "3y", "5y"], index=1)
    bt_start = b3.text_input("回測起始日 (YYYY-MM-DD，可留空)", value="")
    if st.button("▶️ 執行回測"):
        with st.spinner("下載資料並回測中..."):
            provider = make_provider(cfg)
            syms = [s.strip().upper() for s in bt_syms.split(",") if s.strip()] or load_universe(cfg.scanner.universe_file)
            daily = provider.get_many_daily(syms, period=bt_period)
            bench = provider.get_many_daily(cfg.data.benchmarks, period=bt_period)
            res = Backtester(cfg, daily, bench).run(start=bt_start or None)
        if not daily:
            st.error(f"無法下載任何標的的日線資料：{', '.join(syms)}（請確認代號是否正確與網路連線）。")
        else:
            st.success(f"已載入 {len(daily)}/{len(syms)} 檔標的日線資料，觸發訊號 {len(res.signals)} 次，實際成交 {res.stats.get('num_trades', 0)} 筆。")
            if res.stats.get("num_trades", 0) == 0:
                st.info(
                    "本次回測成交 0 筆，常見原因：單一標的在該期間內未同時滿足「日成交金額 ≥ $50M、週波動率 ≥ 3.5%、"
                    "多頭回調／突破型態與止損 ≤ min(3%, 0.5×ADR)」。建議將「資料長度」改為 `2y`、`3y`，"
                    "或**留空**直接回測整個股票池（40 檔）。"
                )
        st.code(res.report())
        if len(res.equity):
            st.line_chart(res.equity.rename("回測權益"))
        if len(res.trades):
            st.subheader("回測交易明細")
            st.dataframe(res.trades, use_container_width=True)
        if len(res.signals):
            with st.expander(f"📋 展開所有偵測到的訊號（含被風控拒絕原因，共 {len(res.signals)} 筆）"):
                st.dataframe(res.signals, use_container_width=True)

# ------------------------------------------------------------------
# 8. 交易日誌
# ------------------------------------------------------------------
with tabs[7]:
    st.subheader("已平倉交易（含進出場理由與 R 倍數）")
    st.dataframe(engine.journal.closed_trades_df(), use_container_width=True)
    st.subheader("歷史訊號")
    st.dataframe(engine.journal.signals_df(200), use_container_width=True)
    st.subheader("成交流水")
    st.dataframe(engine.journal.fills_df(), use_container_width=True)

# ------------------------------------------------------------------
# 9. 參數設定
# ------------------------------------------------------------------
with tabs[8]:
    with st.form("cfg_form"):
        st.subheader("帳戶與目標")
        s1, s2, s3 = st.columns(3)
        cfg.account.initial_capital = s1.number_input("本金 ($)", value=float(cfg.account.initial_capital), min_value=100.0)
        cfg.account.target_return_pct = s2.number_input("目標報酬率 (%)", value=float(cfg.account.target_return_pct), min_value=1.0)
        cfg.account.duration_months = int(s3.number_input("交易時長 (月)", value=int(cfg.account.duration_months), min_value=1))

        st.subheader("風險與執行")
        r1, r2, r3, r4 = st.columns(4)
        cfg.risk.risk_per_trade_pct = r1.slider("單筆風險 (%)", 0.2, 1.0, float(cfg.risk.risk_per_trade_pct), 0.05)
        cfg.risk.max_positions = int(r2.number_input("最大同時持倉數", value=int(cfg.risk.max_positions), min_value=1, max_value=20))
        cfg.risk.max_total_exposure_pct = r3.number_input("最大總曝險 (%)", value=float(cfg.risk.max_total_exposure_pct), min_value=10.0, max_value=200.0)
        cfg.risk.allow_short = r4.checkbox("允許做空", value=bool(cfg.risk.allow_short))

        e1, e2, e3 = st.columns(3)
        cfg.execution.mode = e1.selectbox("執行模式", ["manual", "auto"], index=0 if cfg.execution.mode == "manual" else 1)
        cfg.execution.broker = e2.selectbox("券商", ["paper", "ibkr", "alpaca"],
                                            index=["paper", "ibkr", "alpaca"].index(cfg.execution.broker))
        cfg.scanner.min_adr_pct = e3.number_input("全域最小 ADR (%)", value=float(cfg.scanner.min_adr_pct), min_value=1.0)
        cfg.scanner.min_dollar_volume = st.number_input("全域最小成交金額 ($)", value=float(cfg.scanner.min_dollar_volume), step=1e7)

        if st.form_submit_button("💾 儲存設定檔"):
            save_config(cfg, CONFIG_PATH)
            st.success(f"已儲存至 {CONFIG_PATH}")
