"""
績效追蹤 [規則 7.3 儀表板]：目前報酬率、距離目標還差多少、最大回撤、勝率、平均 R、資金曲線。
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .risk import losing_streak


def target_path(initial: float, target_pct: float, start, months: int, index=None) -> pd.Series:
    """以複利等比成長畫出「達標路徑」：equity_t = initial × (1+target)^(t/T)。"""
    start = pd.Timestamp(start)
    end = start + pd.DateOffset(months=months)
    idx = index if index is not None else pd.bdate_range(start, end)
    total_days = max((end - start).days, 1)
    frac = np.clip(np.array([(pd.Timestamp(t) - start).days for t in idx]) / total_days, 0, None)
    return pd.Series(initial * (1 + target_pct / 100.0) ** frac, index=idx)


def max_drawdown(equity: pd.Series) -> tuple[float, pd.Series]:
    if equity is None or len(equity) == 0:
        return 0.0, pd.Series(dtype=float)
    peak = equity.cummax()
    dd = (equity / peak - 1) * 100
    return float(dd.min()), dd


def compute_stats(trades: pd.DataFrame, equity: pd.Series, initial: float, target_pct: float,
                  months: int, start=None) -> dict:
    st: dict = {}
    eq_now = float(equity.iloc[-1]) if len(equity) else initial
    start = pd.Timestamp(start) if start is not None else (equity.index[0] if len(equity) else pd.Timestamp.now())
    end = start + pd.DateOffset(months=months)
    now = equity.index[-1] if len(equity) else pd.Timestamp.now()
    target_eq = initial * (1 + target_pct / 100)
    days_total = max((end - start).days, 1)
    days_left = max((end - now).days, 0)

    st["equity"] = round(eq_now, 2)
    st["return_pct"] = round((eq_now / initial - 1) * 100, 2)
    st["target_equity"] = round(target_eq, 2)
    st["remaining_to_target"] = round(target_eq - eq_now, 2)
    st["remaining_to_target_pct"] = round((target_eq / eq_now - 1) * 100, 2) if eq_now > 0 else np.nan
    st["progress_pct"] = round(max(0.0, (eq_now - initial) / (target_eq - initial) * 100), 1) if target_eq != initial else 100.0
    st["days_elapsed"] = (now - start).days
    st["days_left"] = days_left
    path_now = initial * (1 + target_pct / 100) ** (min((now - start).days, days_total) / days_total)
    st["target_path_equity_now"] = round(path_now, 2)
    st["ahead_of_path_pct"] = round((eq_now / path_now - 1) * 100, 2)
    months_left = days_left / 30.44
    if months_left > 0 and eq_now > 0:
        st["required_monthly_return_pct"] = round(((target_eq / eq_now) ** (1 / months_left) - 1) * 100, 2)
    else:
        st["required_monthly_return_pct"] = np.nan
    mdd, _ = max_drawdown(equity)
    st["max_drawdown_pct"] = round(mdd, 2)

    if trades is None or trades.empty:
        st.update(num_trades=0, win_rate=np.nan, avg_r=np.nan, avg_win_r=np.nan, avg_loss_r=np.nan,
                  avg_win_pct=np.nan, avg_loss_pct=np.nan, profit_factor=np.nan, expectancy_r=np.nan,
                  largest_win_r=np.nan, current_losing_streak=0, max_losing_streak=0, win_loss_ratio=np.nan)
        return st
    r = trades["r_multiple"].astype(float)
    wins, losses = trades[r > 0], trades[r <= 0]
    st["num_trades"] = int(len(trades))
    st["win_rate"] = round(len(wins) / len(trades) * 100, 1)
    st["avg_r"] = round(r.mean(), 2)
    st["avg_win_r"] = round(wins["r_multiple"].mean(), 2) if len(wins) else 0.0
    st["avg_loss_r"] = round(losses["r_multiple"].mean(), 2) if len(losses) else 0.0
    st["avg_win_pct"] = round(wins["pnl_pct"].mean(), 2) if len(wins) else 0.0
    st["avg_loss_pct"] = round(losses["pnl_pct"].mean(), 2) if len(losses) else 0.0
    gp, gl = trades.loc[r > 0, "pnl"].sum(), -trades.loc[r <= 0, "pnl"].sum()
    st["profit_factor"] = round(gp / gl, 2) if gl > 0 else np.inf
    st["expectancy_r"] = st["avg_r"]
    st["largest_win_r"] = round(r.max(), 2)
    st["win_loss_ratio"] = round(abs(st["avg_win_pct"] / st["avg_loss_pct"]), 2) if st["avg_loss_pct"] else np.inf
    st["current_losing_streak"] = losing_streak(list(r))
    mx = cur = 0
    for x in r:
        cur = cur + 1 if x < 0 else 0
        mx = max(mx, cur)
    st["max_losing_streak"] = mx
    by_setup = trades.groupby("setup")["r_multiple"].agg(["count", "mean", lambda s: (s > 0).mean() * 100])
    by_setup.columns = ["trades", "avg_r", "win_rate"]
    st["by_setup"] = by_setup.round(2).to_dict("index")
    return st


STAT_LABELS = {
    "equity": "目前權益", "return_pct": "目前報酬率 %", "target_equity": "目標權益",
    "remaining_to_target": "距目標金額", "remaining_to_target_pct": "距目標還需 %",
    "progress_pct": "目標進度 %", "days_left": "剩餘天數", "ahead_of_path_pct": "領先達標路徑 %",
    "required_monthly_return_pct": "剩餘期間所需月報酬 %", "max_drawdown_pct": "最大回撤 %",
    "num_trades": "交易筆數", "win_rate": "勝率 %", "avg_r": "平均 R", "avg_win_r": "平均獲利 R",
    "avg_loss_r": "平均虧損 R", "avg_win_pct": "平均獲利 %", "avg_loss_pct": "平均虧損 %",
    "profit_factor": "獲利因子", "largest_win_r": "最大單筆 R", "win_loss_ratio": "盈虧比",
    "current_losing_streak": "目前連虧", "max_losing_streak": "最長連虧",
}


def format_stats(st: dict) -> str:
    lines = []
    for k, label in STAT_LABELS.items():
        if k in st:
            v = st[k]
            lines.append(f"{label:<14}: {v:,.2f}" if isinstance(v, float) else f"{label:<14}: {v}")
    if st.get("by_setup"):
        lines.append("—— 各買法 ——")
        for k, v in st["by_setup"].items():
            lines.append(f"{k:<10} 筆數 {v['trades']:.0f} | 平均 R {v['avg_r']:+.2f} | 勝率 {v['win_rate']:.0f}%")
    return "\n".join(lines)
