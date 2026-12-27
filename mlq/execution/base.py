"""券商介面。任何券商只要實作這幾個方法即可接入系統。"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any


@dataclass
class BrokerFill:
    symbol: str
    side: str            # long / short（部位方向）
    action: str          # entry / exit / stop
    shares: int
    price: float
    refs: dict[str, Any] = field(default_factory=dict)


class Broker(ABC):
    name = "base"

    def connect(self) -> None:  # noqa: B027
        pass

    def disconnect(self) -> None:  # noqa: B027
        pass

    @abstractmethod
    def get_equity(self) -> float: ...

    @abstractmethod
    def get_positions(self) -> dict[str, int]:
        """{symbol: 帶正負號股數}"""

    @abstractmethod
    def place_entry_with_stop(self, symbol: str, side: str, shares: int, entry: float,
                              stop: float) -> dict[str, Any]:
        """
        進場單 + 立即掛好硬止損 [規則 5：進場當下立即掛好硬止損]。
        建議進場用 Stop-Limit（價格漲過觸發價才成交，限價防滑價），
        止損用 GTC Stop 單並以 OCA/父子單綁定。回傳 refs（含 order id）。
        """

    @abstractmethod
    def modify_stop(self, symbol: str, refs: dict[str, Any], new_stop: float,
                    new_qty: int | None = None) -> None: ...

    @abstractmethod
    def close(self, symbol: str, side: str, shares: int, refs: dict[str, Any] | None = None,
              price_hint: float | None = None) -> BrokerFill | None:
        """市價平倉（部分或全部）。"""

    def poll_fills(self, prices: dict[str, float] | None = None) -> list[BrokerFill]:
        """回傳自上次呼叫後的被動成交（例如止損被觸發）。"""
        return []
