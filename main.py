#!/usr/bin/env python3
"""
MLQ Trader CLI 入口。

範例：
  python main.py scan                          # 執行每日強勢股掃描 + 產生日線設置與 TV Watchlist
  python main.py gapper                        # 盤前跳空掃描 + 建立 EP 候選
  python main.py watch --interval 60           # 盤中每 60 秒輪詢一次進場觸發與 1h 乖離出場
  python main.py eod                           # 收盤前/後檢查 Breakeven 與 9/21 EMA 移動止損
  python main.py webhook                       # 啟動 TradingView Webhook 接收伺服器
  python main.py pending                       # 查看待人工確認的訂單
  python main.py approve <ORDER_ID>            # 人工確認送出訂單
  python main.py reject <ORDER_ID>             # 拒絕待確認訂單
  python main.py positions                     # 查看目前持倉
  python main.py stats                         # 查看績效與目標進度
  python main.py plan                          # 計算達標所需風險與蒙地卡羅機率
  python main.py backtest --start 2024-01-01   # 執行回測
  streamlit run dashboard.py                   # 啟動視覺化儀表板
"""
from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path

from mlq import DISCLAIMER
from mlq.advisor import build_advice, format_advice_cli
from mlq.backtest import Backtester
from mlq.config import load_config
from mlq.data import load_universe, make_provider
from mlq.engine import TradingEngine
from mlq.performance import compute_stats, format_stats
from mlq.planner import EdgeAssumption, plan_report

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s",
                    datefmt="%H:%M:%S")


def cmd_scan(args, cfg):
    eng = TradingEngine(cfg)
    use_tv = False if args.universe else (True if args.us else None)
    res = eng.run_daily_scan(fetch_mcap=args.mcap, use_tv_us=use_tv)
    print(f"\n=== 掃描範圍：{res['scope']} ===")
    print(f"\n=== 市場環境 ===\n{res['regime'].summary()}")
    reg_dict = eng.journal.get_kv("last_regime")
    adv = build_advice(cfg, res["metrics"], res["setups"], res["leading"], reg_dict)
    print("\n" + format_advice_cli(adv))
    print("\n已匯出 TradingView Watchlist → data/scans/tradingview_watchlist.txt")


def cmd_advise(args, cfg):
    import pandas as pd
    eng = TradingEngine(cfg)
    scan_dir = Path("data/scans")
    metrics = pd.read_csv(scan_dir / "metrics.csv") if (scan_dir / "metrics.csv").exists() else pd.DataFrame()
    leading = pd.read_csv(scan_dir / "leading.csv") if (scan_dir / "leading.csv").exists() else pd.DataFrame()
    adv = build_advice(cfg, metrics, eng.load_active_setups(), leading, eng.journal.get_kv("last_regime"))
    print(format_advice_cli(adv))


def cmd_gapper(args, cfg):
    eng = TradingEngine(cfg)
    use_tv = False if args.universe else (True if args.us else None)
    df = eng.run_gapper_scan(use_tv_us=use_tv)
    if df.empty:
        print("無符合條件之盤前跳空股。")
        return
    cols = [c for c in ["close", "premarket", "gap_pct", "adr_pct", "avg_dvol", "ep_candidate"] if c in df.columns]
    print(df[cols].to_string())


def cmd_watch(args, cfg):
    eng = TradingEngine(cfg)
    print(f"開始盤中監控（模式：{cfg.execution.mode}，每 {args.interval} 秒輪詢，Ctrl+C 停止）...")
    try:
        while True:
            res = eng.poll_intraday_once()
            for plan, status in res:
                print(f"[{status}] {plan.summary()}\n")
            if args.once:
                break
            time.sleep(args.interval)
    except KeyboardInterrupt:
        print("\n已停止監控。")


def cmd_eod(args, cfg):
    eng = TradingEngine(cfg)
    for line in eng.run_eod_management():
        print(line)


def cmd_webhook(args, cfg):
    import uvicorn
    from mlq.webhook import create_app

    eng = TradingEngine(cfg)
    app = create_app(eng)
    print(f"啟動 TradingView Webhook：http://{cfg.webhook.host}:{cfg.webhook.port}/webhook/tradingview")
    uvicorn.run(app, host=cfg.webhook.host, port=cfg.webhook.port)


def cmd_pending(args, cfg):
    eng = TradingEngine(cfg)
    eng.journal.expire_pending()
    items = eng.journal.list_pending("pending")
    if not items:
        print("目前無待確認訂單。")
        return
    for plan, row in items:
        print(f"--- ID: {plan.id}（到期：{row['expires']}）---")
        print(plan.summary(), "\n")


def cmd_approve(args, cfg):
    eng = TradingEngine(cfg)
    pos = eng.orders.approve(args.order_id)
    print(f"已確認送出：{pos.symbol} {pos.shares} 股 @ {pos.entry_price:.2f}，止損 {pos.stop:.2f}")


def cmd_reject(args, cfg):
    eng = TradingEngine(cfg)
    eng.orders.reject(args.order_id, args.note)
    print(f"已拒絕訂單 {args.order_id}")


def cmd_positions(args, cfg):
    eng = TradingEngine(cfg)
    pos = eng.journal.open_positions()
    if not pos:
        print("目前無持倉。")
        return
    for p in pos:
        print(f"{p.symbol:6s} | {p.side:5s} {p.setup:8s} | {p.shares:5d} 股 @ {p.entry_price:8.2f} | "
              f"止損 {p.stop:8.2f} (初始 {p.initial_stop:8.2f}) | EMA{p.trail_ema} | maxR {p.max_r:.1f}")


def cmd_stats(args, cfg):
    eng = TradingEngine(cfg)
    trades = eng.journal.closed_trades_df()
    eq = eng.journal.equity_series()
    st = compute_stats(trades, eq, cfg.account.initial_capital, cfg.account.target_return_pct,
                       cfg.account.duration_months, start=cfg.account.start_date)
    print(format_stats(st))


def cmd_plan(args, cfg):
    edge = EdgeAssumption(win_rate=args.win_rate, avg_win_r=args.avg_win_r,
                          avg_loss_r=args.avg_loss_r, trades_per_month=args.trades_per_month)
    print(plan_report(cfg.account.initial_capital, cfg.account.target_return_pct,
                      cfg.account.duration_months, cfg.risk.risk_per_trade_pct,
                      edge, cfg.risk.max_risk_pct))


def cmd_backtest(args, cfg):
    provider = make_provider(cfg)
    syms = args.symbols.split(",") if args.symbols else load_universe(cfg.scanner.universe_file)
    daily = provider.get_many_daily(syms, period=args.period)
    bench = provider.get_many_daily(cfg.data.benchmarks, period=args.period)
    bt = Backtester(cfg, daily, bench)
    res = bt.run(start=args.start, end=args.end)
    out = res.save(args.out)
    print(res.report())
    print(f"\n回測明細已輸出至 {out}/")


def cmd_options(args, cfg):
    from mlq.options import (
        OptionEvalConfig,
        compare_multi_symbol_options,
        compare_stock_vs_options,
        fetch_option_candidates,
        scan_us_market_options,
    )
    eng = TradingEngine(cfg)
    eq = eng.broker.get_equity()
    ocfg = OptionEvalConfig(min_dte=args.min_dte, max_dte=args.max_dte)
    if args.us or not args.symbols:
        df, summary = scan_us_market_options(eq, cfg.risk.risk_per_trade_pct, side=args.side,
                                             limit=args.limit, opt_cfg=ocfg)
        print(summary, "\n")
        if len(df):
            print(df.head(20).to_string(index=False))
        return
    syms = [s.strip().upper() for s in args.symbols.split(",") if s.strip()]
    if len(syms) == 1:
        chain = fetch_option_candidates(syms[0], side=args.side, opt_cfg=ocfg)
        comp = compare_stock_vs_options(chain, eq, cfg.risk.risk_per_trade_pct,
                                        args.stop_pct, side=args.side, opt_cfg=ocfg)
        print(comp["summary"], "\n")
        if len(comp["table"]):
            print(comp["table"].to_string(index=False))
    else:
        df = compare_multi_symbol_options(syms, eq, cfg.risk.risk_per_trade_pct,
                                          side=args.side, opt_cfg=ocfg)
        print(df.to_string(index=False) if len(df) else "無法取得期權資料。")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="MLQ Trader — Martin Luk × Qullamaggie 風格半自動交易系統")
    p.add_argument("-c", "--config", default="config/config.yaml", help="YAML 設定檔路徑")
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("scan", help="每日強勢股掃描與日線設置偵測（預設全美股 TradingView Screener）")
    s.add_argument("--mcap", action="store_true", help="同時向 yfinance 抓取市值（僅自訂名單時需要）")
    s.add_argument("--us", action="store_true", help="強制掃描全美股（TradingView Screener）")
    s.add_argument("--universe", action="store_true", help="只掃描 config/universe.txt 自訂名單")
    s.set_defaults(func=cmd_scan)

    sub.add_parser("advise", help="依最新掃描結果產出優先買進評比與對比原因").set_defaults(func=cmd_advise)

    s = sub.add_parser("gapper", help="盤前跳空掃描與 EP 候選建立")
    s.add_argument("--us", action="store_true", help="掃描全美股跳空")
    s.add_argument("--universe", action="store_true", help="只掃描 config/universe.txt")
    s.set_defaults(func=cmd_gapper)

    s = sub.add_parser("watch", help="盤中輪詢進場訊號與出場提醒")
    s.add_argument("--interval", type=int, default=60, help="輪詢秒數")
    s.add_argument("--once", action="store_true", help="只執行一輪")
    s.set_defaults(func=cmd_watch)

    s = sub.add_parser("eod", help="收盤管理（Breakeven 與日線 9/21 EMA 移動止損）")
    s.set_defaults(func=cmd_eod)

    s = sub.add_parser("webhook", help="啟動 TradingView Webhook 伺服器")
    s.set_defaults(func=cmd_webhook)

    sub.add_parser("pending", help="列出待確認訂單").set_defaults(func=cmd_pending)

    s = sub.add_parser("approve", help="人工確認並送出訂單")
    s.add_argument("order_id")
    s.set_defaults(func=cmd_approve)

    s = sub.add_parser("reject", help="拒絕待確認訂單")
    s.add_argument("order_id")
    s.add_argument("--note", default="")
    s.set_defaults(func=cmd_reject)

    sub.add_parser("positions", help="檢視目前持倉").set_defaults(func=cmd_positions)
    sub.add_parser("stats", help="檢視績效與目標進度").set_defaults(func=cmd_stats)

    s = sub.add_parser("plan", help="目標報酬率與單筆風險規劃")
    s.add_argument("--win-rate", type=float, default=0.30)
    s.add_argument("--avg-win-r", type=float, default=4.0)
    s.add_argument("--avg-loss-r", type=float, default=1.0)
    s.add_argument("--trades-per-month", type=float, default=12.0)
    s.set_defaults(func=cmd_plan)

    s = sub.add_parser("backtest", help="執行歷史回測")
    s.add_argument("--symbols", help="逗號分隔標的（預設讀 universe.txt）")
    s.add_argument("--period", default="2y", help="下載歷史長度（yfinance 格式，如 2y / 5y）")
    s.add_argument("--start", default=None, help="回測起始日 YYYY-MM-DD")
    s.add_argument("--end", default=None, help="回測結束日 YYYY-MM-DD")
    s.add_argument("--out", default="data/backtest", help="輸出資料夾")
    s.set_defaults(func=cmd_backtest)

    s = sub.add_parser("options", help="全美股期權掃描、多檔橫向比較，或單一標的正股 vs 期權")
    s.add_argument("symbols", nargs="?", default="", help="留空或加 --us 即掃描全美股；也可指定 NVDA 或 CELH,AXON,NET")
    s.add_argument("--us", action="store_true", help="掃描全美股期權")
    s.add_argument("--limit", type=int, default=35, help="全美股初篩檔數（預設 35）")
    s.add_argument("--side", default="long", choices=["long", "short"])
    s.add_argument("--stop-pct", type=float, default=2.5, help="假設正股止損距離 %")
    s.add_argument("--min-dte", type=int, default=25)
    s.add_argument("--max-dte", type=int, default=90)
    s.set_defaults(func=cmd_options)
    return p


def main(argv=None):
    print(DISCLAIMER, "\n")
    args = build_parser().parse_args(argv)
    cfg = load_config(args.config)
    args.func(args, cfg)


if __name__ == "__main__":
    main(sys.argv[1:])
