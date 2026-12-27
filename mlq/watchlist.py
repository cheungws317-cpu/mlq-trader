"""
TradingView Watchlist 匯入 / 匯出 [規則 7.2]

TradingView 匯出格式（右上角 watchlist 選單 → Export list）為單行或多行逗號分隔：
    ###LEADING,NASDAQ:NVDA,NYSE:ANET,###LAGGING,NASDAQ:INTC
以 "###" 開頭的為分區（section）名稱。本模組可解析此格式，
也可把掃描結果輸出成同格式，再於 TradingView 「Import list」匯入。
"""
from __future__ import annotations

from pathlib import Path


def parse_tradingview_watchlist(text: str) -> dict[str, list[str]]:
    groups: dict[str, list[str]] = {}
    current = "DEFAULT"
    tokens = [t.strip() for line in text.splitlines() for t in line.split(",")]
    for tok in tokens:
        if not tok:
            continue
        if tok.startswith("###"):
            current = tok[3:].strip() or "DEFAULT"
            groups.setdefault(current, [])
            continue
        groups.setdefault(current, [])
        if tok not in groups[current]:
            groups[current].append(tok)
    return {k: v for k, v in groups.items() if v}


def strip_exchange(symbol: str) -> str:
    return symbol.split(":")[-1].strip().upper()


def load_symbols_file(path: str | Path) -> list[str]:
    p = Path(path)
    if not p.exists():
        return []
    text = p.read_text(encoding="utf-8")
    groups = parse_tradingview_watchlist(
        "\n".join(line for line in text.splitlines() if not line.strip().startswith("#")
                  or line.strip().startswith("###")))
    seen, out = set(), []
    for syms in groups.values():
        for s in syms:
            s2 = strip_exchange(s)
            if s2 and s2 not in seen:
                seen.add(s2)
                out.append(s2)
    return out


def export_tradingview_watchlist(groups: dict[str, list[str]],
                                 exchanges: dict[str, str] | None = None) -> str:
    """輸出可直接匯入 TradingView 的 watchlist 文字。"""
    parts: list[str] = []
    for name, syms in groups.items():
        if not syms:
            continue
        parts.append(f"###{name}")
        for s in syms:
            ex = (exchanges or {}).get(s)
            parts.append(f"{ex}:{s}" if ex and ":" not in s else s)
    return ",".join(parts)
