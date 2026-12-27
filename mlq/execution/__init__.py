"""訂單執行模組 [規則 7.3]：模擬盤 + Interactive Brokers + Alpaca。"""
from .base import Broker, BrokerFill
from .paper import PaperBroker


def make_broker(cfg) -> Broker:
    name = cfg.execution.broker.lower()
    if name == "ibkr":
        from .ibkr import IBKRBroker
        return IBKRBroker(cfg.execution.ibkr, cfg.execution.entry_limit_offset_pct)
    if name == "alpaca":
        from .alpaca import AlpacaBroker
        return AlpacaBroker(cfg.execution.alpaca, cfg.execution.entry_limit_offset_pct)
    return PaperBroker(cfg.execution.paper_state_file, cfg.account.initial_capital)


__all__ = ["Broker", "BrokerFill", "PaperBroker", "make_broker"]
