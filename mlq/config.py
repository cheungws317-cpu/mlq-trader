"""
設定模組：將 YAML 設定檔載入成有型別的 dataclass。

所有策略參數集中於此，每個欄位旁標註對應的策略規則章節，例如
[規則 1.1] = 需求文件「一、核心交易哲學 → 1」。
"""
from __future__ import annotations

import logging
import typing
from dataclasses import asdict, dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any

import yaml

log = logging.getLogger(__name__)


# ----------------------------------------------------------------------------
# 帳戶與目標  [規則 7.1]
# ----------------------------------------------------------------------------
@dataclass
class AccountConfig:
    initial_capital: float = 10_000.0      # 本金
    target_return_pct: float = 100.0       # 目標報酬率 (%)，例如 50 / 100 / 300 / 500
    duration_months: int = 12              # 交易時長（月）：3 / 6 / 12 ...
    start_date: str | None = None          # 起始日 YYYY-MM-DD；None = 首次執行日


# ----------------------------------------------------------------------------
# 風險管理  [規則 1.1 / 5 / 6]
# ----------------------------------------------------------------------------
@dataclass
class RiskConfig:
    risk_per_trade_pct: float = 0.5        # [1.1] 單筆最大風險 = 帳戶 0.5%
    min_risk_pct: float = 0.2              # [1.1] 可調範圍下限
    max_risk_pct: float = 1.0              # [1.1] 可調範圍上限
    late_stage_risk_pct: float = 0.3       # [1.1] 後期可降至 0.3%
    late_stage_after_gain_pct: float = 100.0  # 帳戶獲利達此 % 後啟用 late_stage（0=停用）
    max_stop_pct: float = 3.0              # [5] 止損距離一般超過 3% 就不做
    min_stop_pct: float = 0.3              # 防止止損過窄導致倉位爆量
    max_stop_adr_fraction: float = 0.5     # [5] 止損距離 ≤ ADR 的 50%
    max_positions: int = 6                 # [6] 最大同時持倉數
    max_total_exposure_pct: float = 100.0  # [6] 總曝險上限（佔權益 %）
    max_position_pct: float = 25.0         # 單一部位上限（佔權益 %）
    max_daily_loss_pct: float = 1.5        # [6] 最大日虧損 → 當日停止新倉
    # [6] 連虧時自動降低風險： [連虧筆數, 風險乘數]
    losing_streak_rules: list = field(default_factory=lambda: [[3, 0.5], [5, 0.25]])
    allow_short: bool = False              # [7.1] 是否允許做空
    use_market_regime: bool = True         # [6] 是否依 QQQ/IWM/名單強弱調整風險


@dataclass
class LeadingScanConfig:                    # [規則 3.1] 強勢股掃描
    min_market_cap: float = 1e8             # 市值 ≥ 1 億美元
    min_dollar_volume: float = 5e7          # 日成交金額 ≥ 5,000 萬美元
    min_weekly_volatility_pct: float = 3.5  # 近一週波動率 ≥ 3.5%
    above_ema: int = 21                     # 股價在 21 EMA 之上
    sort_by: str = "perf_1m"                # 依漲幅排序：perf_1w / perf_1m / perf_3m / perf_6m
    top_n: int = 100


@dataclass
class GapperScanConfig:                     # [規則 3.2] 盤前跳空掃描
    min_adr_pct: float = 5.0                # ADR > 5%
    min_dollar_volume: float = 1e8          # 成交金額通常 > 1 億美元
    min_gap_pct: float = 4.0                # 盤前跳空門檻
    ep_gap_pct: float = 10.0                # ≥10% 標記為 EP 候選


@dataclass
class ScannerConfig:
    leading: LeadingScanConfig = field(default_factory=LeadingScanConfig)
    gapper: GapperScanConfig = field(default_factory=GapperScanConfig)
    # [7.1] 全域過濾條件（訊號也會套用）
    min_price: float = 3.0
    min_dollar_volume: float = 2e7
    min_adr_pct: float = 3.0
    dollar_volume_lookback: int = 20
    adr_lookback: int = 20
    universe_file: str = "config/universe.txt"
    use_tradingview_screener: bool = True   # True = 全美股 TradingView Screener 初篩


@dataclass
class PullbackConfig:                        # [規則 4 方法1] 回調買入
    enabled: bool = True
    breakout_lookback: int = 20              # 「突破」= 收盤高於前 N 日最高價
    max_bars_since_breakout: int = 15
    min_pullback_days: int = 3               # 突破後首次回調（含今日）3~7 天
    max_pullback_days: int = 7
    support_reach_adr: float = 1.0           # 支撐須在收盤下方 1 ADR 內（今日可觸及）
    support_tolerance_adr: float = 0.25      # 支撐重疊/觸及容差（ADR 倍數）
    support_undercut_adr: float = 0.5        # 跌穿支撐區超過 0.5 ADR → 支撐失效
    min_confluence: int = 1                  # 至少幾個支撐重疊
    max_from_lod_pct: float = 3.0            # 已距當日低點 > 3% 不追
    require_full_stack: bool = False         # True: 要求 9 > 21 > 50 EMA


@dataclass
class BreakoutConfig:                        # [規則 4 方法2] 突破買入
    enabled: bool = True
    min_consolidation_days: int = 7          # 整理 1~2 週以上
    max_consolidation_days: int = 60
    max_range_adr: float = 4.0               # 整理區間總幅度 ≤ 4 × ADR
    prior_move_min_pct: float = 25.0         # 整理前需有一段明顯上漲
    prior_move_lookback: int = 60
    tight_days: int = 3                      # 最後幾天收窄
    tight_range_ratio: float = 0.8           # 最後幾天平均振幅 ≤ 0.8 × ADR
    near_ema9_adr: float = 0.6               # 收盤距 9EMA ≤ 0.6 ADR（貼著 9EMA）
    require_inside_day: bool = False         # 偏好 Inside Day（True=強制）
    or_minutes: int = 5                      # 開盤區間 ORH 分鐘數


@dataclass
class EPConfig:                              # [規則 4 方法3] Episodic Pivot
    enabled: bool = True
    min_gap_pct: float = 10.0                # 跳空 ≥ 10%
    min_rvol: float = 2.0                    # 預估相對成交量 ≥ 2 倍（放巨量）
    mode: str = "undercut"                   # undercut = 等假突破（2025 偏好）; orh = 開盤區間高點
    or_minutes: int = 5
    timeframe: str = "5m"                    # 5m 或 15m


@dataclass
class SignalsConfig:
    pullback: PullbackConfig = field(default_factory=PullbackConfig)
    breakout: BreakoutConfig = field(default_factory=BreakoutConfig)
    ep: EPConfig = field(default_factory=EPConfig)
    fresh_bars: int = 2                      # 即時模式：只接受最近 N 根 K 內的觸發
    max_chase_pct: float = 1.0               # 現價高於進場價超過 1% 視為追高，放棄


@dataclass
class ExitConfig:                            # [規則 5] 出場
    partial_min_r: float = 3.0               # [5.1] 至少 3R~5R
    partial_sell_pct: float = 15.0           # [5.1] 先賣約 15%
    extension_ema_1h: int = 21               # [5.1] 1 小時圖乖離基準 EMA
    extension_1h_adr_mult: float = 1.0       # 1h 收盤高於 1h EMA 超過 1×ADR% 視為乖離過大
    extension_daily_adr_mult: float = 2.0    # 回測近似：日收盤高於 9EMA 超過 2×ADR%
    breakeven_after_days: int = 2            # [5.2] 持倉 2~3 天後移至成本
    trail_ema: int = 9                       # [5.3] 日線 9 EMA 移動止損
    wide_trail_ema: int = 21                 # [5.4] 大行情放寬至 21 EMA
    widen_trail_after_r: float = 10.0        # 浮盈曾達 10R 自動放寬（0=停用）
    short_partial_r: float = 2.0             # [5.5] 做空快速平倉
    short_partial_pct: float = 50.0
    short_final_r: float = 4.0


@dataclass
class IBKRConfig:
    host: str = "127.0.0.1"
    port: int = 7497                         # 7497 = TWS 模擬盤, 7496 = TWS 實盤, 4002/4001 = Gateway
    client_id: int = 17
    account: str = ""


@dataclass
class AlpacaConfig:
    base_url: str = "https://paper-api.alpaca.markets"
    key_env: str = "ALPACA_API_KEY"
    secret_env: str = "ALPACA_API_SECRET"


@dataclass
class ExecutionConfig:                       # [規則 7.3] 訂單執行
    broker: str = "paper"                    # paper / ibkr / alpaca
    mode: str = "manual"                     # manual = 人工確認（建議）; auto = 嚴格風控自動
    order_expiry_minutes: int = 30           # 待確認訂單逾時失效
    entry_limit_offset_pct: float = 0.3      # Stop-Limit 的最大滑價
    auto_max_orders_per_day: int = 3
    kill_switch_file: str = "data/KILL"      # 檔案存在即停止所有新單
    paper_state_file: str = "data/paper_state.json"
    ibkr: IBKRConfig = field(default_factory=IBKRConfig)
    alpaca: AlpacaConfig = field(default_factory=AlpacaConfig)


@dataclass
class WebhookConfig:                         # [規則 7.2] TradingView Webhook
    host: str = "0.0.0.0"
    port: int = 8000
    passphrase: str = "CHANGE-ME"
    enforce_ip_allowlist: bool = False
    allowed_ips: list = field(default_factory=lambda: [
        "52.89.214.238", "34.212.75.30", "54.218.53.128", "52.32.178.7"])  # TradingView 官方 IP


@dataclass
class TelegramConfig:
    enabled: bool = False
    bot_token_env: str = "MLQ_TELEGRAM_TOKEN"
    chat_id: str = ""


@dataclass
class DiscordConfig:
    enabled: bool = False
    webhook_url_env: str = "MLQ_DISCORD_WEBHOOK"


@dataclass
class EmailConfig:
    enabled: bool = False
    smtp_host: str = "smtp.gmail.com"
    smtp_port: int = 587
    username: str = ""
    password_env: str = "MLQ_EMAIL_PASSWORD"
    to: str = ""


@dataclass
class NotifyConfig:
    telegram: TelegramConfig = field(default_factory=TelegramConfig)
    discord: DiscordConfig = field(default_factory=DiscordConfig)
    email: EmailConfig = field(default_factory=EmailConfig)


@dataclass
class DataConfig:
    provider: str = "yfinance"               # yfinance / csv
    csv_dir: str = "data/csv"
    cache_dir: str = "data/cache"
    db_path: str = "data/mlq.db"
    benchmarks: list = field(default_factory=lambda: ["QQQ", "IWM"])


@dataclass
class BacktestConfig:
    mode: str = "daily"                      # daily = 日線近似; intraday = 用 5m 資料重播
    slippage_pct: float = 0.05
    commission_per_share: float = 0.005
    pullback_entry_above_low_pct: float = 1.0  # 日線近似：假設於 LOD 上方 1% 進場（V 型反轉）
    warmup_bars: int = 80


@dataclass
class AppConfig:
    account: AccountConfig = field(default_factory=AccountConfig)
    risk: RiskConfig = field(default_factory=RiskConfig)
    scanner: ScannerConfig = field(default_factory=ScannerConfig)
    signals: SignalsConfig = field(default_factory=SignalsConfig)
    exits: ExitConfig = field(default_factory=ExitConfig)
    execution: ExecutionConfig = field(default_factory=ExecutionConfig)
    webhook: WebhookConfig = field(default_factory=WebhookConfig)
    notify: NotifyConfig = field(default_factory=NotifyConfig)
    data: DataConfig = field(default_factory=DataConfig)
    backtest: BacktestConfig = field(default_factory=BacktestConfig)

    def to_dict(self) -> dict:
        return asdict(self)

    def validate(self) -> list[str]:
        """檢查並修正不合理參數，回傳警告清單。"""
        warns: list[str] = []
        r = self.risk
        if not (r.min_risk_pct <= r.risk_per_trade_pct <= r.max_risk_pct):
            clamped = min(max(r.risk_per_trade_pct, r.min_risk_pct), r.max_risk_pct)
            warns.append(f"risk_per_trade_pct={r.risk_per_trade_pct} 超出 "
                         f"[{r.min_risk_pct},{r.max_risk_pct}]，已調整為 {clamped}")
            r.risk_per_trade_pct = clamped
        if r.max_stop_pct > 5:
            warns.append("max_stop_pct > 5% 已偏離策略原則（一般 ≤ 3%）")
        if self.execution.mode not in ("manual", "auto"):
            warns.append(f"未知 execution.mode={self.execution.mode}，改為 manual")
            self.execution.mode = "manual"
        if self.execution.mode == "auto":
            warns.append("⚠️ 自動下單模式已啟用 — 請確認已於模擬盤充分測試")
        if self.webhook.passphrase in ("", "CHANGE-ME"):
            warns.append("⚠️ webhook.passphrase 尚未修改，請設定強密碼")
        if self.account.initial_capital <= 0:
            raise ValueError("initial_capital 必須 > 0")
        return warns


# ----------------------------------------------------------------------------
# 載入工具
# ----------------------------------------------------------------------------
def _from_dict(cls, data: dict[str, Any]):
    hints = typing.get_type_hints(cls)
    kwargs = {}
    known = {f.name for f in fields(cls)}
    for key in data:
        if key not in known:
            log.warning("設定檔中有未知欄位 %s.%s（已忽略）", cls.__name__, key)
    for f in fields(cls):
        if f.name not in data:
            continue
        val = data[f.name]
        ftype = hints.get(f.name)
        if is_dataclass(ftype) and isinstance(val, dict):
            val = _from_dict(ftype, val)
        kwargs[f.name] = val
    return cls(**kwargs)


def load_config(path: str | Path | None = None) -> AppConfig:
    """從 YAML 載入設定；檔案不存在則使用預設值。"""
    if path is None or not Path(path).exists():
        if path is not None:
            log.warning("找不到設定檔 %s，使用預設值", path)
        cfg = AppConfig()
    else:
        with open(path, "r", encoding="utf-8") as fh:
            raw = yaml.safe_load(fh) or {}
        cfg = _from_dict(AppConfig, raw)
    for w in cfg.validate():
        log.warning(w)
    return cfg


def save_config(cfg: AppConfig, path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        yaml.safe_dump(cfg.to_dict(), fh, allow_unicode=True, sort_keys=False)
