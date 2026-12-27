# MLQ Trader — Martin Luk × Qullamaggie 風格半自動交易系統

> ⚠️ **重要聲明（DISCLAIMER）**
> 此系統僅為教育與研究用途。Martin Luk 與 Qullamaggie 的策略高度依賴人工判斷市場環境與選股品質，完全自動化執行難度極高。本系統設計為「**半自動**」：掃描 + 訊號提醒 + 自動計算倉位與下單建議，最終下單需人工確認，或於嚴格風控的自動模式下執行。過去績效不代表未來，交易有重大虧損風險。

---

## 一、系統架構與策略規則對照

```
┌──────────────────┐     ┌──────────────────┐     ┌────────────────────┐
│  DataProvider    │────▶│  Scanner         │────▶│  TradingView       │
│  (yfinance/CSV)  │     │  Leading/Gapper  │     │  Watchlist 匯出/匯入│
└────────┬─────────┘     │  3級名單分類      │     └────────────────────┘
         │               └────────┬─────────┘
         ▼                        ▼
┌──────────────────┐     ┌──────────────────┐     ┌────────────────────┐
│  Market Regime   │     │  SetupDetector   │     │  TradingView       │
│  QQQ/IWM + 強弱度 │     │  日線 PB/BO/EP   │     │  Pine Alert Webhook│
└────────┬─────────┘     └────────┬─────────┘     └─────────┬──────────┘
         │                        ▼                         │
         │               ┌──────────────────┐               │
         │               │  IntradayTrigger │               │
         │               │  1m/5m/15m 觸發  │               │
         │               └────────┬─────────┘               │
         ▼                        ▼                         ▼
┌──────────────────────────────────────────────────────────────────────┐
│  RiskManager（倉位倒推公式 + 止損硬上限 + 連虧降風險 + 總曝險/日虧限制）  │
└─────────────────────────────────┬────────────────────────────────────┘
                                  ▼
┌──────────────────────────────────────────────────────────────────────┐
│  OrderManager（預設 manual 人工確認 / 可選 auto 嚴格風控）              │
│   ├── PaperBroker（模擬盤）  ├── IBKRBroker（TWS 父子單）  ├── Alpaca  │
└─────────────────────────────────┬────────────────────────────────────┘
                                  ▼
┌──────────────────┐     ┌──────────────────┐     ┌────────────────────┐
│  ExitManager     │     │  Journal (SQLite)│     │  Streamlit 儀表板   │
│  3R減碼/BE/9EMA  │     │  訊號/成交/R倍數  │     │  績效/審單/規劃/回測 │
└──────────────────┘     └──────────────────┘     └────────────────────┘
```

| 策略章節 | 對應模組 | 核心實作 |
|---|---|---|
| 一、風險優先、R 倍數思維 | `mlq/risk.py`, `mlq/performance.py`, `mlq/planner.py` | 預設 0.5% 風險（0.2%~1%），獲利達門檻後期降至 0.3%，全程以 R 倍數追蹤 |
| 二、圖表指標 | `mlq/indicators.py`, `pinescript/mlq_indicators.pine` | 僅使用日線 EMA 9/21/50/150、AVWAP、Dollar Volume、ADR(20)%；不含 RSI/MACD/KD |
| 三、選股掃描器 | `mlq/scanner.py`, `mlq/watchlist.py`, `pinescript/mlq_scanner.pine` | Leading 掃描、Gapper 掃描、Leading / Mediocre / Lagging 三類分類與 TV Watchlist 雙向匯出入 |
| 四、三種核心買法 | `mlq/signals.py`, `pinescript/mlq_alerts.pine` | 方法 1 回調（優先）→ 方法 2 突破（PDH/ORH）→ 方法 3 EP（2025 假跌破反轉），並支援做空鏡像 |
| 五、止損、倉位與出場 | `mlq/signals.py`, `mlq/risk.py`, `mlq/exits.py` | LOD 優先/觸發K低點次之、≤ min(3%, 0.5×ADR)、倒推倉位公式、3R+乖離賣 15%、2~3天移 BE、9/21 EMA 移動止損、做空快平 |
| 六、市場環境與風控 | `mlq/regime.py`, `mlq/risk.py` | 連虧自動減風險、QQQ/IWM 趨勢分數、名單強弱比、最大日虧損、最大持倉與總曝險、Kill Switch (`data/KILL`) |
| 七、執行、Webhook、儀表板、回測 | `mlq/execution/`, `mlq/webhook.py`, `mlq/backtest.py`, `dashboard.py`, `main.py` | Paper/IBKR/Alpaca、FastAPI Webhook、SQLite 日誌、Telegram/Discord/Email、Streamlit 儀表板 |

---

## 二、安裝與快速開始

```bash
cd mlq_trader
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 1. 修改設定檔
編輯 `config/config.yaml`：
- 設定 `account.initial_capital`、`target_return_pct`、`duration_months`
- 設定 `risk.risk_per_trade_pct`（預設 `0.5`）
- **務必修改** `webhook.passphrase` 為自訂強密碼

### 2. 常用指令
```bash
# 每日盤後：強勢股掃描 + 市場環境 + 明日日線設置 + 匯出 TradingView Watchlist
python main.py scan

# 盤前（美東 08:30–09:20）：跳空掃描 + EP 候選
python main.py gapper

# 盤中：輪詢 1m/5m/15m 觸發與 1h 乖離減碼提醒（半自動下會寫入待確認清單）
python main.py watch --interval 60

# 查看並人工確認待送出訂單
python main.py pending
python main.py approve <ORDER_ID>

# 收盤前 5 分鐘或收盤後：評估 Breakeven 與日線 9/21 EMA 移動止損並記錄權益
python main.py eod

# 目標規劃器（檢查目標報酬率與時長是否合理）
python main.py plan

# 歷史回測
python main.py backtest --start 2024-01-01

# 啟動視覺化儀表板（推薦）
streamlit run dashboard.py
```

---

## 三、TradingView 連接教學

### A. 匯入圖表指標與掃描面板
1. 打開 TradingView → 下方 **Pine Editor**。
2. 貼上 `pinescript/mlq_indicators.pine` → **Add to chart**（顯示 EMA 9/21/50/150、AVWAP、ADR 與成交金額表）。
3. （選用）貼上 `pinescript/mlq_scanner.pine` 監看自訂 15 檔名單之 Leading/Gapper 狀態。

### B. 設定 TradingView Webhook Alert
1. 啟動本機 Webhook 伺服器：
   ```bash
   python main.py webhook
   ```
2. 透過反向代理（如 Cloudflare Tunnel / ngrok / 有 HTTPS 憑證的 VPS）將本機 `8000` 埠對外公開，取得 HTTPS 網址，例如：
   `https://your-domain.example.com/webhook/tradingview`
   （TradingView Webhook 僅支援 80/443 埠與公開網址）。
3. 在 TradingView 將 `pinescript/mlq_alerts.pine` 加入 **5 分鐘圖**（或開盤前 5 分鐘用 1 分圖），在指標設定中把 **Webhook Passphrase** 改成與 `config/config.yaml` 相同的值。
4. 點右上角 **Alert（鬧鐘）**：
   - **Condition**：選擇 `MLQ Entry Alerts (Webhook)` → `Any alert() function call`
   - **Notifications**：勾選 **Webhook URL**，填入上述網址
   - **Message**：留空即可（腳本內建 `alert(msg)` 會自動送出 JSON）
5. 收到訊號後，系統會依你的帳戶權益、連虧狀態與市場環境自動計算股數與止損，於 `manual` 模式下推播至 Telegram/Discord 並出現在儀表板「✅ 待確認訂單」。

### C. Watchlist 雙向同步
- **從 Python 匯入 TradingView**：執行 `python main.py scan` 後會產生 `data/scans/tradingview_watchlist.txt`（含 `###Leading`、`###Mediocre`、`###Lagging`、`###SCAN_LEADING` 分區），於 TradingView 右側 Watchlist 選單點 **Import list** 即可。
- **從 TradingView 匯入 Python**：在 TradingView Screener 篩選後 **Export list**，直接於儀表板「選股掃描與觀察名單」上傳 `.txt` 取代股票池。

---

## 四、連接券商教學

### 1. 模擬盤（預設 `broker: paper`）
免額外設定，狀態儲存在 `data/paper_state.json`。建議至少完整模擬操作 1–2 個月再考慮實盤。

### 2. Interactive Brokers（IBKR，優先支援）
1. 安裝套件：`pip install ib_async`
2. 啟動 TWS 或 IB Gateway（**先用模擬帳戶 Paper Trading**）：
   - `Edit → Global Configuration → API → Settings`
   - 勾選 `Enable ActiveX and Socket Clients`
   - 取消勾選 `Read-Only API`
   - 確認 Socket Port：TWS 模擬盤 `7497` / 實盤 `7496`；Gateway 模擬盤 `4002` / 實盤 `4001`
3. 在 `config/config.yaml` 設定 `execution.broker: ibkr` 與對應 `port`。
4. 下單採用 **父子單（Parent Stop-Limit + Child GTC Stop）**，確保進場當下硬止損同步掛上。

### 3. Alpaca
1. 在環境變數設定 `ALPACA_API_KEY` 與 `ALPACA_API_SECRET`。
2. 在 `config/config.yaml` 設定 `execution.broker: alpaca`（預設為 `paper-api.alpaca.markets` 模擬盤）。

### 緊急停止開關（Kill Switch）
任何時候只要建立空檔 `touch data/KILL`，系統會立即拒絕所有新進場單（仍正常管理既有持倉的止損與出場）。移除檔案 `rm data/KILL` 即可恢復。

---

## 五、通知設定（環境變數）

密鑰不寫入 YAML，請透過環境變數提供，並在 `config/config.yaml` 將對應通道設為 `enabled: true`：
```bash
export MLQ_TELEGRAM_TOKEN="123456:ABC..."   # 搭配 config.yaml 的 chat_id
export MLQ_DISCORD_WEBHOOK="https://discord.com/api/webhooks/..."
export MLQ_EMAIL_PASSWORD="your-app-password"
```

---

## 六、如何依「目標回報率與時長」調整參數

1. 先執行 `python main.py plan`（或打開儀表板「🎯 目標規劃器」），輸入你的本金、目標報酬率與時長。
2. 系統會以複利期望值公式反推「所需單筆風險 %」並執行 3,000 次蒙地卡羅模擬：
   - **若所需風險 ≤ 0.5%**：維持預設 `0.5%`，獲利翻倍後可降至 `0.3%`（`late_stage_risk_pct`）保護複利成果。
   - **若所需風險介於 0.5%~1.0%**：僅在**市場環境分數 ≥ +2 且無連虧**時微調風險，連虧時務必讓 `losing_streak_rules` 自動縮手。
   - **若所需風險 > 1.0%**：代表目標相對時長過於激進。**切勿把單筆風險拉破 1%**——正確做法是**延長時長**、**降低目標**，或透過**只做 Leading 名單中的 A+ 回調/突破與更窄止損（壓縮止損距離提高 R 倍數）**來提升平均獲利 R，而非加大風險。
3. 累積滿 30 筆模擬盤或實盤日誌後，將實際勝率與平均 R 填回規劃器重新校準。
