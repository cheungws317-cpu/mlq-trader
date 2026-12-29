#!/usr/bin/env python3
"""
產生可發佈於 GitHub Pages 的靜態互動網站（docs/index.html）。

特色：
  - 執行全美股強勢股掃描（TradingView Screener → yfinance 日線精算）
  - 產出策略決策建議、明日優先關注排名卡片、每檔股票的止損價與 3R/5R/10R 止盈價
  - 內嵌 TradingView 即時報價條與 660px 互動 EMA 9/21/50 圖表（點擊表格任一股票即可切圖）
"""
from __future__ import annotations

import html
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from mlq import DISCLAIMER
from mlq.advisor import annotate_leading_levels, build_advice
from mlq.config import load_config
from mlq.engine import TradingEngine


def _esc(val) -> str:
    return html.escape("" if val is None else str(val))


def _tv_sym(sym: str, exchanges: dict[str, str]) -> str:
    s = sym.strip().upper()
    ex = exchanges.get(s)
    return f"{ex}:{s}" if ex and ":" not in s else s


def build_html(cfg, res: dict, advice: dict, exchanges: dict[str, str]) -> str:
    updated = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    regime = res["regime"]
    annotated = annotate_leading_levels(res["leading"], cfg, res["setups"])

    # 1. 優先關注排名卡片
    medals = {1: "🥇", 2: "🥈", 3: "🥉"}
    cards_html = []
    for r in advice["ranked"]:
        tvs = _tv_sym(r.symbol, exchanges)
        caution_html = (
            f'<div class="caution">⚠️ 注意風險：{_esc("；".join(r.cautions))}</div>'
            if r.cautions else ""
        )
        quote_cfg = json.dumps({
            "symbol": tvs, "width": "100%", "isTransparent": True,
            "colorTheme": "dark", "locale": "zh_TW",
        })
        chart_cfg = json.dumps({
            "autosize": False, "width": "100%", "height": 620,
            "symbol": tvs, "interval": "D", "range": "6M",
            "timezone": "America/New_York", "theme": "dark", "style": "1",
            "locale": "zh_TW", "allow_symbol_change": True,
            "withdateranges": True, "hide_side_toolbar": False,
            "studies": [
                {"id": "MAExp@tv-basicstudies", "inputs": {"length": 9}},
                {"id": "MAExp@tv-basicstudies", "inputs": {"length": 21}},
                {"id": "MAExp@tv-basicstudies", "inputs": {"length": 50}},
            ],
            "support_host": "https://www.tradingview.com",
        })
        open_attr = " open" if r.rank <= 3 else ""
        cards_html.append(f"""
        <article class="card">
          <div class="card-head">
            <div>
              <h3>{medals.get(r.rank, '🔹')} #{r.rank} <span class="ticker">{_esc(r.symbol)}</span>
                <span class="badge">{_esc(' + '.join(s.upper() for s in r.setups))}</span>
                <span class="trend">{_esc(r.trend_label)}</span>
              </h3>
            </div>
            <div class="score-box">
              <div class="score-num">{r.score:.1f}</div>
              <div class="score-sub">綜合評分｜止損上限 ≤ {r.stop_cap_pct}%</div>
            </div>
          </div>
          <div class="tv-quote">
            <div class="tradingview-widget-container">
              <div class="tradingview-widget-container__widget"></div>
              <script type="text/javascript" src="https://s3.tradingview.com/external-embedding/embed-widget-single-quote.js" async>{quote_cfg}</script>
            </div>
          </div>
          <div class="levels-grid">
            <div class="lv"><span class="k">參考進場價</span><span class="v">${r.entry_ref:.2f}</span></div>
            <div class="lv stop"><span class="k">參考止損價</span><span class="v">${r.stop_price:.2f} <small>(-{r.stop_pct:.2f}%)</small></span></div>
            <div class="lv tp"><span class="k">止盈 3R (減碼15%)</span><span class="v">${r.tp_3r:.2f} <small>(+{r.stop_pct*3:.1f}%)</small></span></div>
            <div class="lv tp"><span class="k">止盈 5R</span><span class="v">${r.tp_5r:.2f} <small>(+{r.stop_pct*5:.1f}%)</small></span></div>
            <div class="lv tp"><span class="k">止盈 10R / 9EMA</span><span class="v">${r.tp_10r:.2f} <small>(9EMA ${r.trail_ema9:.2f})</small></span></div>
          </div>
          <p class="trigger"><strong>盤中觸發條件：</strong>{_esc(r.trigger_text)}</p>
          <p class="reasons"><strong>入選原因：</strong>{_esc('；'.join(r.reasons))}</p>
          {caution_html}
          <details class="chart-wrap"{open_attr}>
            <summary>📈 展開 / 收合 {_esc(r.symbol)} TradingView 即時圖表（日線 6M｜EMA 9/21/50）</summary>
            <div class="tv-chart-box">
              <div class="tradingview-widget-container" style="height:620px;width:100%;">
                <div class="tradingview-widget-container__widget" style="height:620px;width:100%;"></div>
                <script type="text/javascript" src="https://s3.tradingview.com/external-embedding/embed-widget-advanced-chart.js" async>{chart_cfg}</script>
              </div>
            </div>
          </details>
        </article>
        """)

    # 2. 全強勢股每檔止損與止盈總表
    show_cols = [c for c in ["symbol", "category", "close", "參考進場", "止損價", "止損%",
                             "止盈3R(減碼15%)", "止盈5R", "止盈10R", "9EMA移損", "21EMA移損",
                             "perf_1m", "perf_3m", "adr_pct", "rs_score"] if c in annotated.columns]
    th_html = "".join(f"<th>{_esc(c)}</th>" for c in show_cols)
    rows_html = []
    for _, row in annotated.iterrows():
        sym = str(row["symbol"])
        tvs = _tv_sym(sym, exchanges)
        tds = []
        for c in show_cols:
            v = row[c]
            if c == "symbol":
                tds.append(f'<td><button class="sym-btn" onclick="openChart(\'{_esc(tvs)}\')">{_esc(sym)}</button></td>')
            elif c == "止損價":
                tds.append(f'<td class="red">${float(v):.2f}</td>')
            elif c in ("止盈3R(減碼15%)", "止盈5R", "止盈10R"):
                tds.append(f'<td class="green">${float(v):.2f}</td>')
            elif isinstance(v, float):
                tds.append(f"<td>{v:.2f}</td>")
            else:
                tds.append(f"<td>{_esc(v)}</td>")
        rows_html.append(f"<tr data-sym=\"{_esc(sym.lower())}\">{''.join(tds)}</tr>")

    def _simple_table(df) -> str:
        if df is None or df.empty:
            return '<p class="muted">目前無資料。</p>'
        ths = "".join(f"<th>{_esc(c)}</th>" for c in df.columns)
        trs = []
        for _, rr in df.iterrows():
            tds = "".join(f"<td>{_esc(f'{v:.2f}' if isinstance(v, float) else v)}</td>" for v in rr.values)
            trs.append(f"<tr>{tds}</tr>")
        return f"<div class='tbl-scroll'><table><thead><tr>{ths}</tr></thead><tbody>{''.join(trs)}</tbody></table></div>"

    default_sym = _tv_sym(advice["ranked"][0].symbol, exchanges) if advice["ranked"] else "NASDAQ:QQQ"
    summary_html = "<br>".join(_esc(line) for line in advice["summary"].splitlines())

    return f"""<!doctype html>
<html lang="zh-Hant">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>MLQ Trader — Martin Luk × Qullamaggie 全美股掃描與止損/止盈面板</title>
  <style>
    :root {{ --bg:#0d1117; --panel:#161b22; --border:#30363d; --text:#e6edf3; --muted:#8b949e; --green:#3fb950; --red:#f85149; --blue:#58a6ff; --amber:#d29922; }}
    * {{ box-sizing:border-box; }}
    body {{ margin:0; font-family:-apple-system,BlinkMacSystemFont,"Segoe UI","Noto Sans TC",sans-serif; background:var(--bg); color:var(--text); line-height:1.55; }}
    .wrap {{ max-width:1380px; margin:0 auto; padding:20px; }}
    header {{ display:flex; flex-wrap:wrap; justify-content:space-between; align-items:center; gap:12px; border-bottom:1px solid var(--border); padding-bottom:14px; margin-bottom:16px; }}
    h1 {{ margin:0; font-size:1.5rem; }}
    .meta {{ color:var(--muted); font-size:0.9rem; }}
    .disclaimer {{ background:#2d2209; border:1px solid var(--amber); color:#f2cc60; padding:12px 16px; border-radius:8px; font-size:0.9rem; margin-bottom:18px; }}
    .summary {{ background:#112238; border:1px solid #1f6feb; padding:14px 18px; border-radius:10px; margin-bottom:22px; }}
    .card {{ background:var(--panel); border:1px solid var(--border); border-radius:12px; padding:18px; margin-bottom:18px; }}
    .card-head {{ display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:10px; }}
    .card h3 {{ margin:0; font-size:1.2rem; }}
    .ticker {{ background:#21262d; padding:2px 8px; border-radius:6px; color:var(--blue); font-family:monospace; }}
    .badge {{ background:#1f6feb33; color:var(--blue); padding:2px 8px; border-radius:6px; font-size:0.8rem; margin-left:6px; }}
    .trend {{ color:var(--muted); font-size:0.9rem; margin-left:8px; font-weight:normal; }}
    .score-box {{ text-align:right; }}
    .score-num {{ font-size:1.6rem; font-weight:700; color:var(--green); line-height:1.1; }}
    .score-sub {{ font-size:0.8rem; color:var(--muted); }}
    .tv-quote {{ margin:8px 0; }}
    .levels-grid {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(175px,1fr)); gap:10px; margin:12px 0; }}
    .lv {{ background:#0d1117; border:1px solid var(--border); border-radius:8px; padding:10px 12px; }}
    .lv .k {{ display:block; font-size:0.78rem; color:var(--muted); }}
    .lv .v {{ font-size:1.1rem; font-weight:700; }}
    .lv.stop .v {{ color:var(--red); }}
    .lv.tp .v {{ color:var(--green); }}
    .caution {{ background:#3b1d1d; border-left:3px solid var(--red); padding:8px 12px; border-radius:6px; margin:8px 0; font-size:0.9rem; }}
    details.chart-wrap {{ margin-top:10px; border:1px solid var(--border); border-radius:8px; padding:8px 12px; background:#0d1117; }}
    details.chart-wrap summary {{ cursor:pointer; font-weight:600; color:var(--blue); }}
    .tv-chart-box {{ margin-top:10px; }}
    .section {{ margin-top:28px; }}
    .search {{ width:100%; max-width:340px; padding:8px 12px; border-radius:8px; border:1px solid var(--border); background:var(--panel); color:var(--text); margin-bottom:10px; }}
    .tbl-scroll {{ overflow-x:auto; border:1px solid var(--border); border-radius:10px; }}
    table {{ width:100%; border-collapse:collapse; font-size:0.88rem; }}
    th, td {{ padding:9px 11px; border-bottom:1px solid var(--border); text-align:left; white-space:nowrap; }}
    th {{ background:#21262d; position:sticky; top:0; }}
    tr:hover {{ background:#1f242c; }}
    .red {{ color:var(--red); font-weight:600; }}
    .green {{ color:var(--green); font-weight:600; }}
    .sym-btn {{ background:#1f6feb33; color:var(--blue); border:1px solid #1f6feb66; border-radius:6px; padding:3px 9px; cursor:pointer; font-weight:700; }}
    .sym-btn:hover {{ background:#1f6feb; color:#fff; }}
    .two-col {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(420px,1fr)); gap:16px; }}
    .muted {{ color:var(--muted); }}
    #quick-chart-panel {{ background:var(--panel); border:1px solid var(--border); border-radius:12px; padding:16px; margin-top:16px; }}
  </style>
</head>
<body>
  <div class="wrap">
    <header>
      <div>
        <h1>MLQ Trader — Martin Luk × Qullamaggie 全美股掃描與止損／止盈面板</h1>
        <div class="meta">範圍：{_esc(res.get('scope', ''))} ｜ 市場分數：{regime.score:+d}（風險乘數 ×{regime.multiplier}）｜ 更新時間：{updated}</div>
      </div>
    </header>
    <div class="disclaimer">{_esc(DISCLAIMER)}</div>
    <div class="summary">{summary_html}</div>

    <section class="section">
      <h2>🎯 明日優先關注排名（含即時報價、止損價、3R/5R/10R 止盈價與 TradingView 圖表）</h2>
      {''.join(cards_html) if cards_html else '<p class="muted">今日無同時通過趨勢與型態之日線設置，建議空手等待。</p>'}
    </section>

    <section class="section">
      <h2>📊 全強勢股止損與止盈價位總表（點擊代號立即切換下方大圖）</h2>
      <input class="search" id="symFilter" placeholder="輸入股票代號篩選（例如 NVDA、BB、CELH）..." oninput="filterRows()" />
      <div class="tbl-scroll">
        <table id="leadTable">
          <thead><tr>{th_html}</tr></thead>
          <tbody>{''.join(rows_html)}</tbody>
        </table>
      </div>
      <div id="quick-chart-panel">
        <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:8px;">
          <strong id="quickTitle">📈 互動大圖：{_esc(default_sym)}（EMA 9 / 21 / 50）</strong>
          <select id="quickTf" onchange="reloadQuickChart()" style="background:#0d1117;color:#e6edf3;border:1px solid #30363d;padding:5px 10px;border-radius:6px;">
            <option value="D" selected>日線 (D)</option>
            <option value="60">1 小時 (60m)</option>
            <option value="15">15 分 (15m)</option>
            <option value="5">5 分 (5m)</option>
          </select>
        </div>
        <div id="quickChartContainer" style="height:660px;width:100%;"></div>
      </div>
    </section>

    <section class="section two-col">
      <div>
        <h3>⏳ 強勢但乖離過大（勿追高，等 3~7 天回調）</h3>
        {_simple_table(advice['wait_pullback'])}
      </div>
      <div>
        <h3>🚫 建議跳過（空頭反彈／低於主要均線）</h3>
        {_simple_table(advice['skip_list'])}
      </div>
    </section>
  </div>

  <script>
    let currentSym = {json.dumps(default_sym)};
    function openChart(sym) {{
      currentSym = sym;
      reloadQuickChart();
      document.getElementById('quick-chart-panel').scrollIntoView({{behavior:'smooth'}});
    }}
    function reloadQuickChart() {{
      const tf = document.getElementById('quickTf').value;
      document.getElementById('quickTitle').textContent = '📈 互動大圖：' + currentSym + '（EMA 9 / 21 / 50）';
      const box = document.getElementById('quickChartContainer');
      box.innerHTML = '';
      const wrap = document.createElement('div');
      wrap.className = 'tradingview-widget-container';
      wrap.style.height = '660px';
      wrap.style.width = '100%';
      const w = document.createElement('div');
      w.className = 'tradingview-widget-container__widget';
      w.style.height = '660px';
      w.style.width = '100%';
      const s = document.createElement('script');
      s.type = 'text/javascript';
      s.async = true;
      s.src = 'https://s3.tradingview.com/external-embedding/embed-widget-advanced-chart.js';
      const cfg = {{
        autosize: false, width: '100%', height: 660, symbol: currentSym,
        interval: tf, timezone: 'America/New_York', theme: 'dark', style: '1',
        locale: 'zh_TW', allow_symbol_change: true, withdateranges: true,
        hide_side_toolbar: false,
        studies: [
          {{id: 'MAExp@tv-basicstudies', inputs: {{length: 9}}}},
          {{id: 'MAExp@tv-basicstudies', inputs: {{length: 21}}}},
          {{id: 'MAExp@tv-basicstudies', inputs: {{length: 50}}}}
        ],
        support_host: 'https://www.tradingview.com'
      }};
      if (tf === 'D') cfg.range = '6M';
      s.text = JSON.stringify(cfg);
      wrap.appendChild(w);
      wrap.appendChild(s);
      box.appendChild(wrap);
    }}
    function filterRows() {{
      const q = document.getElementById('symFilter').value.trim().toLowerCase();
      document.querySelectorAll('#leadTable tbody tr').forEach(tr => {{
        tr.style.display = (!q || tr.dataset.sym.includes(q)) ? '' : 'none';
      }});
    }}
    reloadQuickChart();
  </script>
</body>
</html>"""


def main() -> None:
    cfg = load_config(ROOT / "config/config.yaml")
    eng = TradingEngine(cfg)
    res = eng.run_daily_scan(use_tv_us=True)
    reg_dict = eng.journal.get_kv("last_regime")
    exchanges = eng.journal.get_kv("last_exchanges", {}) or {}
    advice = build_advice(cfg, res["metrics"], res["setups"], res["leading"], reg_dict)

    out_dir = ROOT / "docs"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / ".nojekyll").write_text("", encoding="utf-8")
    (out_dir / "index.html").write_text(build_html(cfg, res, advice, exchanges), encoding="utf-8")
    print(f"已產生 GitHub Pages 網站：{out_dir / 'index.html'}（強勢股 {len(res['leading'])} 檔，設置 {len(res['setups'])} 個）")


if __name__ == "__main__":
    main()
