"""
期權比較模組（Martin Luk × Qullamaggie 風格延伸）

設計原則（嚴守風險優先與 R 倍數思維）：
  1. 波段持倉多為數天至數週，預設篩選 30~90 DTE（避免短天期 Theta 劇烈衰減）。
  2. 檢查真實流動性（Bid-Ask Spread %、OI、成交量）與 IV/HV（避免買在 IV 過高處）。
  3. 用 Black-Scholes 計算 Delta / Theta / Vega，並模擬「標的於 N 天內漲至 +3R / +5R」
     時扣除時間衰減後的預估報酬，與「直接買正股」橫向比較。
  4. 特別檢查「小帳戶單口風險」：若 1 口期權權利金就遠高於 1R 風險預算，會明確警告改買正股。

⚠️ 僅供教育與研究用途，期權具高槓桿與歸零風險，不構成投資建議。
"""
from __future__ import annotations

import logging
import math
from dataclasses import dataclass

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)


# ------------------------------------------------------------------
# Black-Scholes 定價與 Greeks（純數學實作，免裝 scipy）
# ------------------------------------------------------------------
def _norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def _norm_pdf(x: float) -> float:
    return math.exp(-0.5 * x * x) / math.sqrt(2.0 * math.pi)


def bs_price_greeks(spot: float, strike: float, t_years: float, iv: float,
                    r: float = 0.045, opt_type: str = "call") -> dict[str, float]:
    """回傳 price, delta, theta_daily, vega_1pct。"""
    if spot <= 0 or strike <= 0 or t_years <= 0 or iv <= 0:
        intrinsic = max(spot - strike, 0.0) if opt_type == "call" else max(strike - spot, 0.0)
        delta = (1.0 if spot > strike else 0.0) if opt_type == "call" else (-1.0 if spot < strike else 0.0)
        return {"price": intrinsic, "delta": delta, "theta": 0.0, "vega": 0.0}

    sqrt_t = math.sqrt(t_years)
    d1 = (math.log(spot / strike) + (r + 0.5 * iv * iv) * t_years) / (iv * sqrt_t)
    d2 = d1 - iv * sqrt_t
    disc = math.exp(-r * t_years)
    pdf_d1 = _norm_pdf(d1)

    if opt_type == "call":
        price = spot * _norm_cdf(d1) - strike * disc * _norm_cdf(d2)
        delta = _norm_cdf(d1)
        theta_ann = -(spot * pdf_d1 * iv) / (2.0 * sqrt_t) - r * strike * disc * _norm_cdf(d2)
    else:
        price = strike * disc * _norm_cdf(-d2) - spot * _norm_cdf(-d1)
        delta = _norm_cdf(d1) - 1.0
        theta_ann = -(spot * pdf_d1 * iv) / (2.0 * sqrt_t) + r * strike * disc * _norm_cdf(-d2)

    vega = spot * pdf_d1 * sqrt_t / 100.0  # IV 每變動 1% 的價格變化
    return {
        "price": max(price, 0.0),
        "delta": delta,
        "theta": theta_ann / 365.0,
        "vega": vega,
    }


def historical_volatility(close: pd.Series, window: int = 20) -> float:
    """年化歷史波動率（小數，例如 0.55 = 55%）。"""
    if close is None or len(close) < window + 1:
        return float("nan")
    ret = np.log(close / close.shift(1)).dropna().tail(window)
    return float(ret.std(ddof=1) * math.sqrt(252)) if len(ret) >= 5 else float("nan")


# ------------------------------------------------------------------
# 期權鏈抓取與篩選評分
# ------------------------------------------------------------------
@dataclass
class OptionEvalConfig:
    min_dte: int = 25
    max_dte: int = 90
    target_dte: int = 45
    max_spread_pct: float = 12.0
    min_oi: int = 50
    hold_days_sim: int = 10      # 模擬正股達 +3R / +5R 所需天數（用來扣除 Theta）
    risk_free_rate: float = 0.045


def fetch_option_candidates(symbol: str, side: str = "long", spot: float | None = None,
                            hv20: float | None = None, opt_cfg: OptionEvalConfig | None = None) -> pd.DataFrame:
    """
    從 yfinance 抓取指定標的在 [min_dte, max_dte] 內的 Call（做多）或 Put（做空）合約，
    篩選靠近現價（-12% ~ +15%）的履約價並補齊 Greeks、Spread%、IV/HV 與評分。
    """
    import yfinance as yf

    c = opt_cfg or OptionEvalConfig()
    sym = symbol.split(":")[-1].replace(".", "-").upper()
    opt_type = "call" if side == "long" else "put"
    tk = yf.Ticker(sym)

    if spot is None or hv20 is None:
        hist = tk.history(period="3mo", interval="1d", auto_adjust=True)
        if hist.empty:
            return pd.DataFrame()
        if spot is None:
            spot = float(hist["Close"].iloc[-1])
        if hv20 is None:
            hv20 = historical_volatility(hist["Close"], 20)

    try:
        expirations = list(tk.options or [])
    except Exception as exc:  # noqa: BLE001
        log.warning("無法取得 %s 期權到期日：%s", sym, exc)
        return pd.DataFrame()

    today = pd.Timestamp.now().normalize()
    picked_exps: list[tuple[str, int]] = []
    for exp in expirations:
        dte = (pd.Timestamp(exp) - today).days
        if c.min_dte <= dte <= c.max_dte:
            picked_exps.append((exp, dte))
    if not picked_exps:
        # 退一步：取最接近 target_dte 的前兩個到期日（> 7 天）
        cand = [(e, (pd.Timestamp(e) - today).days) for e in expirations if (pd.Timestamp(e) - today).days >= 7]
        cand.sort(key=lambda x: abs(x[1] - c.target_dte))
        picked_exps = cand[:2]
    else:
        # 最多取最接近 target_dte 的 3 個到期日，加快速度
        picked_exps.sort(key=lambda x: abs(x[1] - c.target_dte))
        picked_exps = picked_exps[:3]

    rows = []
    for exp, dte in picked_exps:
        try:
            chain = tk.option_chain(exp)
            df = chain.calls if opt_type == "call" else chain.puts
        except Exception as exc:  # noqa: BLE001
            log.warning("讀取 %s %s 期權鏈失敗：%s", sym, exp, exc)
            continue
        if df is None or df.empty:
            continue
        t_yr = max(dte, 1) / 365.0
        for _, r in df.iterrows():
            strike = float(r.get("strike", 0))
            if strike <= 0:
                continue
            moneyness = (strike / spot - 1.0) * 100.0
            if not (-12.0 <= moneyness <= 15.0):
                continue
            bid = float(r.get("bid", 0) or 0)
            ask = float(r.get("ask", 0) or 0)
            last = float(r.get("lastPrice", 0) or 0)
            mid = (bid + ask) / 2.0 if (bid > 0 and ask > 0) else last
            if mid <= 0.05:
                continue
            spread_pct = ((ask - bid) / mid * 100.0) if (bid > 0 and ask > 0) else 25.0
            oi = int(r.get("openInterest", 0) or 0) if pd.notna(r.get("openInterest")) else 0
            vol = int(r.get("volume", 0) or 0) if pd.notna(r.get("volume")) else 0
            iv = float(r.get("impliedVolatility", 0) or 0)
            if iv <= 0.01 or iv > 5.0:
                iv = hv20 if (hv20 and np.isfinite(hv20)) else 0.50

            g = bs_price_greeks(spot, strike, t_yr, iv, c.risk_free_rate, opt_type)
            iv_hv = (iv / hv20) if (hv20 and np.isfinite(hv20) and hv20 > 0) else float("nan")

            # 分類：ITM / ATM / OTM
            abs_d = abs(g["delta"])
            if abs_d >= 0.62:
                bucket = "ITM (高Delta代股)"
            elif abs_d >= 0.42:
                bucket = "ATM (平衡型)"
            else:
                bucket = "OTM (高槓桿)"

            rows.append({
                "symbol": sym, "type": opt_type.upper(), "expiration": exp, "dte": dte,
                "strike": strike, "bucket": bucket, "spot": round(spot, 2),
                "bid": round(bid, 2), "ask": round(ask, 2), "mid": round(mid, 2),
                "contract_cost": round(mid * 100.0, 2),
                "spread_pct": round(spread_pct, 2), "oi": oi, "volume": vol,
                "iv_pct": round(iv * 100.0, 1),
                "hv20_pct": round(hv20 * 100.0, 1) if (hv20 and np.isfinite(hv20)) else np.nan,
                "iv_hv": round(iv_hv, 2) if np.isfinite(iv_hv) else np.nan,
                "delta": round(g["delta"], 3),
                "theta_day": round(g["theta"], 4),
                "theta_pct_day": round(abs(g["theta"]) / mid * 100.0, 2),
                "vega": round(g["vega"], 3),
                "leverage": round(abs(g["delta"]) * spot / mid, 2),
                "score": _score_contract(spread_pct, oi, vol, iv_hv, dte, abs_d, c),
            })

    if not rows:
        return pd.DataFrame()
    out = pd.DataFrame(rows).sort_values("score", ascending=False).reset_index(drop=True)
    return out


def _score_contract(spread_pct: float, oi: int, vol: int, iv_hv: float,
                    dte: int, abs_delta: float, c: OptionEvalConfig) -> float:
    """0~100 綜合品質分數（流動性 + IV 合理性 + DTE + 波段 Delta 適配度）。"""
    score = 50.0
    # 1. 流動性（Spread 與 OI 最重要）
    if spread_pct <= 3.0:
        score += 22
    elif spread_pct <= 6.0:
        score += 14
    elif spread_pct <= 10.0:
        score += 4
    else:
        score -= min(25.0, spread_pct)

    if oi >= 1000:
        score += 12
    elif oi >= 200:
        score += 7
    elif oi >= c.min_oi:
        score += 2
    else:
        score -= 12

    if vol >= 100:
        score += 5

    # 2. IV/HV 合理性
    if np.isfinite(iv_hv):
        if iv_hv <= 1.05:
            score += 10
        elif iv_hv <= 1.25:
            score += 4
        elif iv_hv >= 1.5:
            score -= 12
        else:
            score -= 5

    # 3. 波段適配：偏好 35~65 DTE 與 Delta 0.50~0.75
    if 35 <= dte <= 65:
        score += 6
    elif dte < 25:
        score -= 10

    if 0.48 <= abs_delta <= 0.75:
        score += 8
    elif abs_delta < 0.30:
        score -= 8

    return round(max(0.0, min(100.0, score)), 1)


# ------------------------------------------------------------------
# 正股 vs 期權（ITM / ATM / OTM）風險與 R 倍數比較
# ------------------------------------------------------------------
def compare_stock_vs_options(chain_df: pd.DataFrame, equity: float, risk_pct: float,
                             stop_pct: float, side: str = "long",
                             opt_cfg: OptionEvalConfig | None = None) -> dict:
    """
    將「直接買正股」與「最佳 ITM / ATM / OTM 期權」放在同一張表比較，並給出白話建議。
    """
    c = opt_cfg or OptionEvalConfig()
    one_r = equity * (risk_pct / 100.0)
    if chain_df is None or chain_df.empty:
        return {"table": pd.DataFrame(), "best": None, "summary": "找不到該標的可用之期權鏈，建議直接交易正股。"}

    spot = float(chain_df["spot"].iloc[0])
    sym = str(chain_df["symbol"].iloc[0])
    opt_type = "call" if side == "long" else "put"
    sign = 1.0 if side == "long" else -1.0

    # 計算正股 1R 倉位與 +3R / +5R 目標價
    rps = spot * (stop_pct / 100.0)
    shares = math.floor(one_r / rps) if rps > 0 else 0
    stock_cost = shares * spot
    px_stop = spot - sign * rps
    px_3r = spot + sign * 3.0 * rps
    px_5r = spot + sign * 5.0 * rps

    rows = [{
        "方案": "正股 (Stock)",
        "合約": f"{sym} 正股 ({shares}股)",
        "DTE": "-",
        "成本 ($)": round(stock_cost, 2),
        "Spread%": 0.05,
        "OI": "-",
        "IV/HV": "-",
        "Delta": 1.0 if side == "long" else -1.0,
        "每日Theta%": 0.0,
        "觸止損預估損益 ($)": round(-shares * rps, 2),
        "正股+3R預估獲利 ($)": round(shares * 3.0 * rps, 2),
        "正股+5R預估獲利 ($)": round(shares * 5.0 * rps, 2),
        "正股+5R報酬率%": round(5.0 * stop_pct, 1),
        "品質分": 85.0,
    }]

    # 各類型挑 1 個最高分合約（ITM / ATM / OTM）
    picked = []
    for bkt in ("ITM (高Delta代股)", "ATM (平衡型)", "OTM (高槓桿)"):
        sub = chain_df[chain_df["bucket"] == bkt]
        if len(sub):
            picked.append(sub.iloc[0])

    for r in picked:
        t_after = max(int(r["dte"]) - c.hold_days_sim, 1) / 365.0
        t_stop = max(int(r["dte"]) - 2, 1) / 365.0
        iv = float(r["iv_pct"]) / 100.0
        k = float(r["strike"])
        mid = float(r["mid"])
        cost_1 = float(r["contract_cost"])

        p_stop = bs_price_greeks(max(px_stop, 0.01), k, t_stop, iv, c.risk_free_rate, opt_type)["price"]
        p_3r = bs_price_greeks(max(px_3r, 0.01), k, t_after, iv, c.risk_free_rate, opt_type)["price"]
        p_5r = bs_price_greeks(max(px_5r, 0.01), k, t_after, iv, c.risk_free_rate, opt_type)["price"]

        # 依正股止損點估算每口虧損；若 1 口權利金小於 1R 則可買多口，否則至少 1 口並標註超額風險
        est_loss_1 = max((mid - p_stop) * 100.0, cost_1 * 0.25)
        qty_by_stop = max(1, math.floor(one_r / est_loss_1))
        qty_by_full = math.floor(one_r / cost_1)
        qty = qty_by_full if qty_by_full >= 1 else 1

        pnl_stop = (p_stop - mid) * 100.0 * qty
        pnl_3r = (p_3r - mid) * 100.0 * qty
        pnl_5r = (p_5r - mid) * 100.0 * qty
        ret_5r = (p_5r / mid - 1.0) * 100.0 if mid > 0 else 0.0

        rows.append({
            "方案": r["bucket"],
            "合約": f"{r['expiration']} {k:g}{r['type'][0]} ×{qty}口 (1口${cost_1:,.0f})",
            "DTE": int(r["dte"]),
            "成本 ($)": round(cost_1 * qty, 2),
            "Spread%": r["spread_pct"],
            "OI": int(r["oi"]),
            "IV/HV": r["iv_hv"] if pd.notna(r["iv_hv"]) else "-",
            "Delta": r["delta"],
            "每日Theta%": r["theta_pct_day"],
            "觸止損預估損益 ($)": round(pnl_stop, 2),
            "正股+3R預估獲利 ($)": round(pnl_3r, 2),
            "正股+5R預估獲利 ($)": round(pnl_5r, 2),
            "正股+5R報酬率%": round(ret_5r, 1),
            "品質分": r["score"],
            "_qty_by_stop": qty_by_stop,
            "_cost_1": cost_1,
        })

    table = pd.DataFrame(rows)
    best = chain_df.iloc[0]

    # 產出白話決策建議
    notes = [
        f"帳戶 1R 風險預算 = **${one_r:,.2f}**（本金 ${equity:,.0f} × {risk_pct}%），假設正股止損 `{stop_pct:.2f}%`（正股可買 `{shares}` 股，需資金 `${stock_cost:,.0f}`）。"
    ]
    best_cost = float(best["contract_cost"])
    best_spread = float(best["spread_pct"])
    best_iv_hv = float(best["iv_hv"]) if pd.notna(best["iv_hv"]) else 1.0

    warnings = []
    if best_spread > 8.0:
        warnings.append(f"最佳合約買賣價差達 `{best_spread:.1f}%`（滑價過大）")
    if int(best["oi"]) < c.min_oi:
        warnings.append(f"未平倉量 OI 僅 `{int(best['oi'])}`（流動性偏低）")
    if best_iv_hv >= 1.35:
        warnings.append(f"IV/HV = `{best_iv_hv:.2f}`（期權定價偏貴，留意 IV Crush）")
    if best_cost > one_r * 3.0:
        warnings.append(f"單口權利金 `${best_cost:,.0f}` 遠高於 1R (`${one_r:,.0f}`)，若隔夜跳空破止損恐承受超過 1R 虧損")

    if warnings:
        notes.append("🛡️ **結論：建議優先買「正股」** — 原因：" + "；".join(warnings) + "。")
    else:
        notes.append(
            f"✅ **期權條件良好**：最佳合約為 **`{sym} {best['expiration']} {best['strike']:g}{best['type'][0]}`** "
            f"（{best['bucket']}｜Mid `${best['mid']:.2f}`｜Spread `{best_spread:.1f}%`｜OI `{int(best['oi'])}`｜"
            f"Delta `{best['delta']}`｜槓桿 `{best['leverage']}x`｜品質分 `{best['score']}`）。"
        )
        notes.append("   • 操作原則：期權一樣以「正股止損價」作為離場依據，且絕對只用限價單（Limit Order）掛在 Mid 附近，不丟市價單。")

    clean_cols = [col for col in table.columns if not col.startswith("_")]
    return {"table": table[clean_cols], "best": best, "summary": "\n".join(notes)}


def compare_multi_symbol_options(symbols: list[str], equity: float, risk_pct: float,
                                 stop_pct_map: dict[str, float] | None = None,
                                 side: str = "long", opt_cfg: OptionEvalConfig | None = None) -> pd.DataFrame:
    """橫向比較多檔候選股各自的「最佳期權合約」，直接排序誰最適合用期權操作。"""
    rows = []
    one_r = equity * (risk_pct / 100.0)
    for sym in symbols:
        df = fetch_option_candidates(sym, side=side, opt_cfg=opt_cfg)
        if df.empty:
            rows.append({"symbol": sym, "最佳合約": "無可用期權", "建議": "只做正股", "品質分": 0.0})
            continue
        b = df.iloc[0]
        stop_p = (stop_pct_map or {}).get(sym, 2.5)
        cost1 = float(b["contract_cost"])
        verdict = "✅ 可考慮期權"
        if b["spread_pct"] > 8.0 or b["oi"] < 50:
            verdict = "⚠️ 流動性差→做正股"
        elif pd.notna(b["iv_hv"]) and b["iv_hv"] >= 1.35:
            verdict = "⚠️ IV偏貴→做正股"
        elif cost1 > one_r * 3.0:
            verdict = "⚠️ 單口超1R→做正股"
        rows.append({
            "symbol": sym,
            "現價": b["spot"],
            "假設止損%": round(stop_p, 2),
            "最佳合約": f"{b['expiration']} {b['strike']:g}{b['type'][0]}",
            "類型": b["bucket"],
            "DTE": int(b["dte"]),
            "1口成本($)": cost1,
            "Spread%": b["spread_pct"],
            "OI": int(b["oi"]),
            "IV%": b["iv_pct"],
            "IV/HV": b["iv_hv"] if pd.notna(b["iv_hv"]) else np.nan,
            "Delta": b["delta"],
            "槓桿": b["leverage"],
            "每日Theta%": b["theta_pct_day"],
            "品質分": b["score"],
            "建議": verdict,
        })
    out = pd.DataFrame(rows)
    if len(out) and "品質分" in out.columns:
        out = out.sort_values("品質分", ascending=False).reset_index(drop=True)
    return out


def tradingview_option_universe(side: str = "long", limit: int = 40,
                                min_dvol: float = 1e8, min_wvol: float = 3.5) -> pd.DataFrame:
    """
    從全美股（NYSE / NASDAQ / AMEX）透過 TradingView Screener 初篩高流動性動能股
    作為全美股期權掃描池（高成交金額標的才具備緊密 Bid-Ask Spread 與高 OI）。
    """
    import requests

    cols = ["name", "exchange", "close", "market_cap_basic", "Value.Traded",
            "Volatility.W", "Perf.1M", "Perf.3M"]
    trend_filter = ({"left": "close", "operation": "greater", "right": "EMA20"}
                    if side == "long" else
                    {"left": "close", "operation": "less", "right": "EMA20"})
    payload = {
        "filter": [
            {"left": "exchange", "operation": "in_range", "right": ["NYSE", "NASDAQ", "AMEX"]},
            {"left": "type", "operation": "in_range", "right": ["stock", "dr"]},
            {"left": "close", "operation": "egreater", "right": 5.0},
            {"left": "market_cap_basic", "operation": "egreater", "right": 5e8},
            {"left": "Value.Traded", "operation": "egreater", "right": min_dvol},
            {"left": "Volatility.W", "operation": "egreater", "right": min_wvol},
            trend_filter,
        ],
        "options": {"lang": "en"},
        "markets": ["america"],
        "symbols": {"query": {"types": []}, "tickers": []},
        "columns": cols,
        "sort": {"sortBy": "Perf.1M", "sortOrder": "desc" if side == "long" else "asc"},
        "range": [0, int(limit)],
    }
    resp = requests.post("https://scanner.tradingview.com/america/scan", json=payload, timeout=20)
    resp.raise_for_status()
    rows = [item["d"] for item in resp.json().get("data", [])]
    if not rows:
        return pd.DataFrame(columns=cols)
    df = pd.DataFrame(rows, columns=cols).rename(columns={
        "name": "symbol", "market_cap_basic": "market_cap",
        "Value.Traded": "dvol", "Volatility.W": "wvol_pct",
        "Perf.1M": "perf_1m", "Perf.3M": "perf_3m",
    })
    return df.drop_duplicates(subset=["symbol"])


def scan_us_market_options(equity: float, risk_pct: float, side: str = "long",
                           limit: int = 35, min_dvol: float = 1e8,
                           opt_cfg: OptionEvalConfig | None = None,
                           only_qualified: bool = False,
                           progress_cb=None) -> tuple[pd.DataFrame, str]:
    """
    全美股期權掃描：
      1. TradingView Screener 從全美股篩出高流動性動能股前 N 檔
      2. 多執行緒平行抓取每檔即時選擇權鏈、計算 Greeks / Spread% / IV-HV / 品質分
      3. 排出全美股最適合波段期權操作的標的與最佳合約
    """
    from concurrent.futures import ThreadPoolExecutor, as_completed

    c = opt_cfg or OptionEvalConfig()
    tv_df = tradingview_option_universe(side=side, limit=limit, min_dvol=min_dvol)
    if tv_df.empty:
        return pd.DataFrame(), "全美股初篩目前無符合條件標的。"

    tv_meta = tv_df.set_index("symbol").to_dict("index")
    syms = list(tv_df["symbol"].astype(str))
    one_r = equity * (risk_pct / 100.0)

    def _eval_one(sym: str) -> dict | None:
        meta = tv_meta.get(sym, {})
        df = fetch_option_candidates(sym, side=side, opt_cfg=c)
        if df.empty:
            return None
        b = df.iloc[0]
        cost1 = float(b["contract_cost"])
        verdict = "✅ 優質期權"
        if b["spread_pct"] > 8.0 or b["oi"] < c.min_oi:
            verdict = "⚠️ 流動性差→做正股"
        elif pd.notna(b["iv_hv"]) and b["iv_hv"] >= 1.35:
            verdict = "⚠️ IV偏貴→做正股"
        elif cost1 > one_r * 3.0:
            verdict = "⚠️ 單口超1R→做正股"
        return {
            "symbol": sym,
            "交易所": meta.get("exchange", ""),
            "現價": b["spot"],
            "1M漲幅%": round(float(meta.get("perf_1m", 0) or 0), 1),
            "3M漲幅%": round(float(meta.get("perf_3m", 0) or 0), 1),
            "最佳合約": f"{b['expiration']} {b['strike']:g}{b['type'][0]}",
            "類型": b["bucket"],
            "DTE": int(b["dte"]),
            "1口成本($)": cost1,
            "Spread%": b["spread_pct"],
            "OI": int(b["oi"]),
            "IV%": b["iv_pct"],
            "IV/HV": b["iv_hv"] if pd.notna(b["iv_hv"]) else np.nan,
            "Delta": b["delta"],
            "槓桿": b["leverage"],
            "每日Theta%": b["theta_pct_day"],
            "品質分": b["score"],
            "建議": verdict,
        }

    results = []
    done = 0
    with ThreadPoolExecutor(max_workers=6) as ex:
        futs = {ex.submit(_eval_one, s): s for s in syms}
        for fut in as_completed(futs):
            done += 1
            if progress_cb:
                progress_cb(done, len(syms), futs[fut])
            try:
                rec = fut.result()
                if rec:
                    results.append(rec)
            except Exception as exc:  # noqa: BLE001
                log.warning("期權掃描 %s 失敗：%s", futs[fut], exc)

    if not results:
        return pd.DataFrame(), f"已掃描全美股初篩 {len(syms)} 檔，但未取得可用期權鏈。"

    out = pd.DataFrame(results).sort_values(["品質分", "1M漲幅%"], ascending=[False, False]).reset_index(drop=True)
    if only_qualified:
        out = out[out["建議"] == "✅ 優質期權"].reset_index(drop=True)

    good = out[out["建議"] == "✅ 優質期權"]
    lines = [
        f"🇺🇸 **全美股期權掃描完成**：初篩 {len(syms)} 檔高流動性動能股 → 取得 {len(results)} 檔有效選擇權鏈，其中 **{len(good)} 檔**符合優質期權條件（帳戶 1R = `${one_r:,.0f}`）。"
    ]
    if len(good):
        top3 = "、".join(
            f"`{r['symbol']}` ({r['最佳合約']}｜品質分 {r['品質分']}｜Spread {r['Spread%']}%｜槓桿 {r['槓桿']}x)"
            for _, r in good.head(3).iterrows()
        )
        lines.append(f"🏆 **全美股期權首選前 3**：{top3}")
    elif len(out):
        top = out.iloc[0]
        lines.append(
            f"🛡️ 目前無同時通過所有嚴格門檻（含單口成本 ≤ 3×1R）之合約；最高分為 `{top['symbol']}`（{top['最佳合約']}｜品質分 {top['品質分']}｜{top['建議']}）。"
        )
    return out, "\n".join(lines)

