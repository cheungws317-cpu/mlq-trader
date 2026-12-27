"""
目標規劃器：把「本金 / 目標報酬率 / 交易時長」轉成可執行的參數建議。

核心關係（R 倍數思維）：
    每筆期望值 E(R) = 勝率 × 平均獲利R − (1−勝率) × 平均虧損R
    每筆期望報酬 ≈ 單筆風險% × E(R)
    期間報酬 ≈ (1 + 風險% × E)^(交易筆數) − 1
⚠️ 規劃器只能告訴你「目標需要什麼條件」，不能保證達成。若所需風險超過 1%
或所需期望值遠高於歷史，代表目標不切實際，應延長時長或降低目標，而非加大風險。
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

MARTIN_2025_REFERENCE = {
    "說明": "Martin Luk 2025 參考：虧損單平均 −2%、獲利單平均 +14%，一筆大贏家可覆蓋近 7 筆虧損",
    "avg_loss_pct": 2.0, "avg_win_pct": 14.0,
}


@dataclass
class EdgeAssumption:
    win_rate: float = 0.30        # 20%~25% 即可，預設稍保守 30%
    avg_win_r: float = 4.0        # 平均獲利 R
    avg_loss_r: float = 1.0       # 平均虧損 R（常因提早出場 < 1）
    trades_per_month: float = 12  # 每月交易筆數

    @property
    def expectancy_r(self) -> float:
        return self.win_rate * self.avg_win_r - (1 - self.win_rate) * self.avg_loss_r


def required_monthly_return(target_pct: float, months: float) -> float:
    return ((1 + target_pct / 100) ** (1 / months) - 1) * 100


def expected_period_return(risk_pct: float, edge: EdgeAssumption, months: float) -> float:
    n = edge.trades_per_month * months
    return ((1 + risk_pct / 100 * edge.expectancy_r) ** n - 1) * 100


def solve_required_risk(target_pct: float, months: float, edge: EdgeAssumption) -> float:
    """達到目標所需的單筆風險 %（E ≤ 0 時回傳 inf）。"""
    e = edge.expectancy_r
    n = edge.trades_per_month * months
    if e <= 0 or n <= 0:
        return math.inf
    per_trade = (1 + target_pct / 100) ** (1 / n) - 1
    return per_trade / e * 100


def monte_carlo(initial: float, risk_pct: float, edge: EdgeAssumption, months: float,
                target_pct: float, n_sims: int = 3000, seed: int | None = 42) -> dict:
    """
    蒙地卡羅模擬：獲利 R 以指數分佈模擬肥尾（少數大贏家），虧損 R 介於 0.3~1.1 之間。
    """
    rng = np.random.default_rng(seed)
    n = max(1, int(round(edge.trades_per_month * months)))
    wins = rng.random((n_sims, n)) < edge.win_rate
    win_r = 0.5 + rng.exponential(max(edge.avg_win_r - 0.5, 0.1), (n_sims, n))
    loss_r = -rng.uniform(max(0.3, 2 * edge.avg_loss_r - 1.1), 1.1, (n_sims, n))
    r = np.where(wins, win_r, loss_r)
    growth = 1 + r * risk_pct / 100
    curves = initial * np.cumprod(growth, axis=1)
    final = curves[:, -1]
    peaks = np.maximum.accumulate(np.concatenate([np.full((n_sims, 1), initial), curves], axis=1), axis=1)[:, 1:]
    mdd = ((curves / peaks) - 1).min(axis=1) * 100
    target_eq = initial * (1 + target_pct / 100)
    return {
        "trades": n,
        "prob_hit_target_pct": round(float((final >= target_eq).mean() * 100), 1),
        "median_return_pct": round(float((np.median(final) / initial - 1) * 100), 1),
        "p10_return_pct": round(float((np.percentile(final, 10) / initial - 1) * 100), 1),
        "p90_return_pct": round(float((np.percentile(final, 90) / initial - 1) * 100), 1),
        "prob_loss_pct": round(float((final < initial).mean() * 100), 1),
        "median_max_dd_pct": round(float(np.median(mdd)), 1),
        "p90_worst_dd_pct": round(float(np.percentile(mdd, 10)), 1),
    }


def plan_report(initial: float, target_pct: float, months: float, risk_pct: float,
                edge: EdgeAssumption, max_risk_pct: float = 1.0) -> str:
    req_m = required_monthly_return(target_pct, months)
    exp_ret = expected_period_return(risk_pct, edge, months)
    req_risk = solve_required_risk(target_pct, months, edge)
    mc = monte_carlo(initial, risk_pct, edge, months, target_pct)
    lines = [
        f"本金 ${initial:,.0f} → 目標 +{target_pct:.0f}%（${initial * (1 + target_pct / 100):,.0f}），時長 {months:g} 個月",
        f"所需月複利：{req_m:.1f}%",
        f"假設優勢：勝率 {edge.win_rate:.0%}、平均獲利 {edge.avg_win_r:.1f}R、平均虧損 {edge.avg_loss_r:.1f}R、"
        f"每月 {edge.trades_per_month:g} 筆 → 每筆期望值 {edge.expectancy_r:+.2f}R",
        f"以目前單筆風險 {risk_pct}% 估計期間報酬：{exp_ret:,.0f}%",
        f"達標所需單筆風險：{req_risk:.2f}%" if math.isfinite(req_risk) else "期望值 ≤ 0：任何風險都無法達標",
        f"蒙地卡羅（{mc['trades']} 筆）：達標機率 {mc['prob_hit_target_pct']}%、中位數報酬 {mc['median_return_pct']}%、"
        f"虧損機率 {mc['prob_loss_pct']}%、中位最大回撤 {mc['median_max_dd_pct']}%",
        "",
        "建議：",
    ]
    if not math.isfinite(req_risk) or req_risk > max_risk_pct:
        lines += [
            f"⚠️ 達標所需風險超過上限 {max_risk_pct}% —— 目標相對時長過於激進。",
            "   → 優先選項：延長交易時長、降低目標報酬率；",
            "   → 其次：提升選股品質（只做 Leading 名單、A+ 設置）以提高平均獲利 R；",
            "   → 不建議：把單筆風險拉到 1% 以上（違反策略風險優先原則）。",
        ]
    elif req_risk > risk_pct:
        lines.append(f"→ 可考慮把單筆風險由 {risk_pct}% 小幅提高至 {min(req_risk, max_risk_pct):.2f}%，"
                     f"但僅在市場環境良好且無連虧時使用。")
    else:
        lines.append(f"→ 目前風險 {risk_pct}% 理論上足夠；可維持或在獲利後降至 0.3% 保護成果。")
    lines.append("→ 用實際交易日誌（≥ 30 筆）的勝率與平均 R 取代假設值，重新規劃。")
    lines.append(MARTIN_2025_REFERENCE["說明"])
    return "\n".join(lines)
