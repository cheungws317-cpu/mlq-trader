"""
MLQ Trader Streamlit 儀表板 [規則 7.1 / 7.3]

啟動：streamlit run dashboard.py
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st

from mlq import DISCLAIMER
from mlq.backtest import Backtester
from mlq.config import load_config, save_config
from mlq.data import load_universe, make_provider
from mlq.engine import TradingEngine
from mlq.models import ExitAction
from mlq.performance import compute_stats, max_drawdown, target_path
from mlq.planner import EdgeAssumption, monte_carlo, plan_report
from mlq.watchlist import export_tradingview_watchlist, parse_tradingview_watchlist

CONFIG_PATH = "config/config.yaml"

st.set_page_config(page_title="MLQ Trader | Martin Luk × Qullamaggie", layout="wide")
st.title("MLQ Trader — Martin Luk × Qullamaggie 半自動交易系統")
st.warning(DISCLAIMER)

cfg = load_config(CONFIG_PATH)
engine = TradingEngine(cfg)

tabs = st.tabs([
    "📊 績效總覽", "✅ 待確認訂單", "💼 持倉管理", "🔍 選股掃描與觀察名單",
    "🎯 目標規劃器", "🧪 回測", "📓 交易日誌", "⚙️ 參數設定",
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

# ------------------------------------------------------------------
# 4. 選股掃描與 TradingView Watchlist
# ------------------------------------------------------------------
with tabs[3]:
    col_a, col_b = st.columns(2)
    if col_a.button("🚀 執行每日強勢股掃描"):
        with st.spinner("掃描中..."):
            res = engine.run_daily_scan()
        st.success(f"完成！符合強勢條件 {len(res['leading'])} 檔，日線設置 {len(res['setups'])} 個。")
    if col_b.button("⚡ 執行盤前跳空掃描"):
        with st.spinner("抓取盤前報價..."):
            g = engine.run_gapper_scan()
        st.dataframe(g, use_container_width=True)

    scan_dir = Path("data/scans")
    if (scan_dir / "leading.csv").exists():
        st.subheader("最新強勢股掃描結果")
        st.dataframe(pd.read_csv(scan_dir / "leading.csv"), use_container_width=True)

    setups = engine.load_active_setups()
    if setups:
        st.subheader(f"待觸發日線設置（{len(setups)}）")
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
# 5. 目標規劃器
# ------------------------------------------------------------------
with tabs[4]:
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
# 6. 回測
# ------------------------------------------------------------------
with tabs[5]:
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
        st.code(res.report())
        if len(res.equity):
            st.line_chart(res.equity.rename("回測權益"))
        if len(res.trades):
            st.dataframe(res.trades, use_container_width=True)

# ------------------------------------------------------------------
# 7. 交易日誌
# ------------------------------------------------------------------
with tabs[6]:
    st.subheader("已平倉交易（含進出場理由與 R 倍數）")
    st.dataframe(engine.journal.closed_trades_df(), use_container_width=True)
    st.subheader("歷史訊號")
    st.dataframe(engine.journal.signals_df(200), use_container_width=True)
    st.subheader("成交流水")
    st.dataframe(engine.journal.fills_df(), use_container_width=True)

# ------------------------------------------------------------------
# 8. 參數設定
# ------------------------------------------------------------------
with tabs[7]:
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
