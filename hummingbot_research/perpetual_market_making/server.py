"""
永续合约做市策略研究工具 — FastAPI 后端

基于 Hummingbot perpetual_market_making 策略，实时连接交易所获取行情数据，
运行合约做市算法（固定价差 + 仓位管理），支持模拟交易。
通过 WebSocket 推送结果到前端。

启动: python server.py
访问: http://localhost:8889
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
import uuid
from pathlib import Path
from typing import Any

import ccxt.pro as ccxtpro
import uvicorn
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse

# ---------------------------------------------------------------------------
# 日志配置
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("perpetual_mm")

# ---------------------------------------------------------------------------
# 永续合约做市引擎
# ---------------------------------------------------------------------------


class PerpetualEngine:
    """永续合约做市算法 — 固定价差 + 仓位管理"""

    def __init__(self) -> None:
        # === 做市参数 ===
        self.bid_spread: float = 0.1          # 买单距中间价的百分比
        self.ask_spread: float = 0.1          # 卖单距中间价的百分比
        self.order_amount: float = 0.001      # 每笔订单合约数量
        self.order_levels: int = 1            # 每侧订单层数
        self.order_level_spread: float = 1.0  # 层间价差递增 %
        self.order_level_amount: float = 0.0  # 层间数量递增
        self.order_refresh_time: float = 15.0 # 刷新间隔(秒)
        self.filled_order_delay: float = 10.0 # 成交后延迟下单(秒)
        self.order_optimization: bool = False # 贴近盘口优化
        self.minimum_spread: float = 0.0      # 最小价差 %

        # === 仓位管理 ===
        self.leverage: int = 5
        self.position_mode: str = "one-way"   # "one-way" 或 "hedge"
        self.long_profit_taking_spread: float = 1.0   # 多头止盈 %
        self.short_profit_taking_spread: float = 1.0  # 空头止盈 %
        self.stop_loss_spread: float = 2.0             # 止损 %
        self.stop_loss_slippage_buffer: float = 0.5    # 止损滑点 %
        self.price_ceiling: float = -1.0      # 价格上限 (-1=禁用)
        self.price_floor: float = -1.0        # 价格下限 (-1=禁用)

        # === 行情状态 ===
        self.mid_price: float = 0.0
        self.best_bid: float = 0.0
        self.best_ask: float = 0.0
        self.mark_price: float = 0.0
        self.funding_rate: float = 0.0
        self.next_funding_time: float = 0.0

        # === 仓位状态(模拟) ===
        self.position_side: str = "none"      # "none", "long", "short"
        self.position_amount: float = 0.0     # 正=多, 负=空
        self.position_entry_price: float = 0.0
        self.position_leverage: int = 5
        self.unrealized_pnl: float = 0.0
        self.liquidation_price: float = 0.0

        # === 资金 ===
        self.wallet_balance: float = 10000.0  # USDT 保证金
        self.available_balance: float = 10000.0
        self.realized_pnl: float = 0.0
        self.total_fees_paid: float = 0.0
        self.fee_rate: float = 0.0004         # maker 费率

        # === 订单 ===
        self.active_orders: list[dict] = []
        self.filled_orders: list[dict] = []
        self.price_history: list[float] = []

        # === 追踪 ===
        self.session_start_time: float = time.time()
        self.initial_balance: float = 10000.0
        self.total_trades: int = 0
        self.auto_trading: bool = False
        self.emergency_stopped: bool = False

    # ------------------------------------------------------------------
    # 行情更新
    # ------------------------------------------------------------------

    def update_market_data(self, ticker: dict, order_book: dict) -> None:
        """每个 tick 调用，更新行情"""
        bid = ticker.get("bid") or 0
        ask = ticker.get("ask") or 0
        if bid <= 0 or ask <= 0:
            return

        self.mid_price = (bid + ask) / 2.0
        self.best_bid = bid
        self.best_ask = ask

        # 尝试获取资金费率
        info = ticker.get("info", {}) or {}
        fr = info.get("fundingRate") or info.get("funding_rate") or info.get("r")
        if fr is not None:
            try:
                self.funding_rate = float(fr)
            except (ValueError, TypeError):
                pass

        nft = info.get("nextFundingTime") or info.get("next_funding_time")
        if nft is not None:
            try:
                self.next_funding_time = float(nft)
            except (ValueError, TypeError):
                pass

        self.price_history.append(self.mid_price)
        if len(self.price_history) > 500:
            self.price_history = self.price_history[-500:]

        # 更新未实现盈亏
        self._update_position_pnl()

    def _update_position_pnl(self) -> None:
        """更新仓位未实现盈亏和预估强平价"""
        if self.position_amount != 0 and self.mid_price > 0:
            if self.position_amount > 0:  # 多仓
                self.unrealized_pnl = (
                    (self.mid_price - self.position_entry_price)
                    * abs(self.position_amount)
                )
            else:  # 空仓
                self.unrealized_pnl = (
                    (self.position_entry_price - self.mid_price)
                    * abs(self.position_amount)
                )

            # 预估强平价(简化)
            margin = self.wallet_balance
            if margin > 0 and abs(self.position_amount) > 0:
                if self.position_amount > 0:
                    self.liquidation_price = max(
                        0,
                        self.position_entry_price
                        - margin / abs(self.position_amount),
                    )
                else:
                    self.liquidation_price = (
                        self.position_entry_price
                        + margin / abs(self.position_amount)
                    )
            else:
                self.liquidation_price = 0.0
        else:
            self.unrealized_pnl = 0.0
            self.liquidation_price = 0.0

    # ------------------------------------------------------------------
    # 订单生成
    # ------------------------------------------------------------------

    def calculate_orders(self) -> None:
        """根据策略参数生成订单提案"""
        if self.mid_price <= 0:
            return

        price = self.mid_price
        self.active_orders = []

        # 无仓位 → 创建开仓订单
        if self.position_amount == 0:
            for level in range(self.order_levels):
                bid_price = price * (
                    1
                    - self.bid_spread / 100
                    - level * self.order_level_spread / 100
                )
                ask_price = price * (
                    1
                    + self.ask_spread / 100
                    + level * self.order_level_spread / 100
                )
                amount = self.order_amount + level * self.order_level_amount

                # 贴近盘口优化
                if self.order_optimization and level == 0:
                    bid_price = max(bid_price, self.best_bid)
                    ask_price = min(ask_price, self.best_ask)

                # 最小价差检查
                if self.minimum_spread > 0:
                    min_bid = price * (1 - self.minimum_spread / 100)
                    min_ask = price * (1 + self.minimum_spread / 100)
                    if bid_price > min_bid:
                        bid_price = min_bid
                    if ask_price < min_ask:
                        ask_price = min_ask

                # 价格天花板/地板
                add_buy = True
                add_sell = True
                if self.price_ceiling > 0 and price >= self.price_ceiling:
                    add_buy = False
                if self.price_floor > 0 and price <= self.price_floor:
                    add_sell = False

                if add_buy:
                    self.active_orders.append({
                        "side": "buy",
                        "price": round(bid_price, 2),
                        "size": amount,
                        "level": level,
                        "action": "open",
                    })
                if add_sell:
                    self.active_orders.append({
                        "side": "sell",
                        "price": round(ask_price, 2),
                        "size": amount,
                        "level": level,
                        "action": "open",
                    })
        else:
            # 有仓位 → 管理仓位(止盈 + 止损)
            self._generate_exit_orders()

    def _generate_exit_orders(self) -> None:
        """生成止盈止损订单"""
        if self.position_amount > 0:
            # 多仓 → 卖出平仓
            tp_price = self.position_entry_price * (
                1 + self.long_profit_taking_spread / 100
            )
            # 止盈单(价格在止盈位以上时下单)
            self.active_orders.append({
                "side": "sell",
                "price": round(tp_price, 2),
                "size": abs(self.position_amount),
                "level": 0,
                "action": "close",
                "type": "take_profit",
            })
            # 止损
            sl_price = self.position_entry_price * (
                1 - self.stop_loss_spread / 100
            )
            if self.mid_price <= sl_price:
                sl_exec = sl_price * (
                    1 - self.stop_loss_slippage_buffer / 100
                )
                self.active_orders.append({
                    "side": "sell",
                    "price": round(sl_exec, 2),
                    "size": abs(self.position_amount),
                    "level": 0,
                    "action": "close",
                    "type": "stop_loss",
                })

        elif self.position_amount < 0:
            # 空仓 → 买入平仓
            tp_price = self.position_entry_price * (
                1 - self.short_profit_taking_spread / 100
            )
            self.active_orders.append({
                "side": "buy",
                "price": round(tp_price, 2),
                "size": abs(self.position_amount),
                "level": 0,
                "action": "close",
                "type": "take_profit",
            })
            sl_price = self.position_entry_price * (
                1 + self.stop_loss_spread / 100
            )
            if self.mid_price >= sl_price:
                sl_exec = sl_price * (
                    1 + self.stop_loss_slippage_buffer / 100
                )
                self.active_orders.append({
                    "side": "buy",
                    "price": round(sl_exec, 2),
                    "size": abs(self.position_amount),
                    "level": 0,
                    "action": "close",
                    "type": "stop_loss",
                })

    # ------------------------------------------------------------------
    # 模拟成交
    # ------------------------------------------------------------------

    def check_simulated_fills(self) -> None:
        """检测模拟成交"""
        now = time.time()
        newly_filled: list[dict] = []

        for order in list(self.active_orders):
            filled = False
            if order["side"] == "buy" and self.best_ask > 0 and self.best_ask <= order["price"]:
                filled = True
            elif order["side"] == "sell" and self.best_bid > 0 and self.best_bid >= order["price"]:
                filled = True

            if filled:
                fee = order["price"] * order["size"] * self.fee_rate
                self.total_fees_paid += fee

                if order.get("action") == "open":
                    if order["side"] == "buy":
                        self._open_long(order["price"], order["size"], fee)
                    else:
                        self._open_short(order["price"], order["size"], fee)
                elif order.get("action") == "close":
                    self._close_position(
                        order["price"],
                        order["size"],
                        fee,
                        order.get("type", ""),
                    )

                fill_record = {
                    **order,
                    "fill_price": order["price"],
                    "fee": fee,
                    "timestamp": now,
                }
                newly_filled.append(fill_record)
                self.filled_orders.append(fill_record)
                self.total_trades += 1

        # 移除已成交的订单
        for f in newly_filled:
            if f in self.active_orders:
                self.active_orders.remove(f)

        if len(self.filled_orders) > 500:
            self.filled_orders = self.filled_orders[-500:]

    def _open_long(self, price: float, size: float, fee: float) -> None:
        """开多 / 加仓 / 反向平空"""
        if self.position_amount < 0:
            # 先平空仓
            close_size = min(size, abs(self.position_amount))
            pnl = (self.position_entry_price - price) * close_size
            self.realized_pnl += pnl - fee
            self.wallet_balance += pnl - fee
            remaining = size - abs(self.position_amount)
            if remaining > 0:
                self.position_amount = remaining
                self.position_entry_price = price
                self.position_side = "long"
            else:
                self.position_amount += size
                if self.position_amount == 0:
                    self.position_entry_price = 0.0
                    self.position_side = "none"
        else:
            if self.position_amount > 0:
                # 加仓 — 均价
                total = self.position_amount + size
                self.position_entry_price = (
                    self.position_entry_price * self.position_amount
                    + price * size
                ) / total
                self.position_amount = total
            else:
                # 新开多仓
                self.position_amount = size
                self.position_entry_price = price
            self.position_side = "long"
            self.wallet_balance -= fee

        self.available_balance = self.wallet_balance + self.unrealized_pnl

    def _open_short(self, price: float, size: float, fee: float) -> None:
        """开空 / 加仓 / 反向平多"""
        if self.position_amount > 0:
            close_size = min(size, self.position_amount)
            pnl = (price - self.position_entry_price) * close_size
            self.realized_pnl += pnl - fee
            self.wallet_balance += pnl - fee
            remaining = size - self.position_amount
            if remaining > 0:
                self.position_amount = -remaining
                self.position_entry_price = price
                self.position_side = "short"
            else:
                self.position_amount -= size
                if self.position_amount == 0:
                    self.position_entry_price = 0.0
                    self.position_side = "none"
        else:
            if self.position_amount < 0:
                total = abs(self.position_amount) + size
                self.position_entry_price = (
                    self.position_entry_price * abs(self.position_amount)
                    + price * size
                ) / total
                self.position_amount = -total
            else:
                self.position_amount = -size
                self.position_entry_price = price
            self.position_side = "short"
            self.wallet_balance -= fee

        self.available_balance = self.wallet_balance + self.unrealized_pnl

    def _close_position(
        self, price: float, size: float, fee: float, close_type: str
    ) -> None:
        """平仓"""
        if self.position_amount > 0:
            pnl = (price - self.position_entry_price) * min(
                size, abs(self.position_amount)
            )
        else:
            pnl = (self.position_entry_price - price) * min(
                size, abs(self.position_amount)
            )
        self.realized_pnl += pnl - fee
        self.wallet_balance += pnl - fee

        if abs(self.position_amount) <= size:
            self.position_amount = 0.0
            self.position_entry_price = 0.0
            self.position_side = "none"
        else:
            if self.position_amount > 0:
                self.position_amount -= size
            else:
                self.position_amount += size

        self.available_balance = self.wallet_balance + self.unrealized_pnl
        logger.info(
            f"[模拟] 平仓({close_type}) PnL={pnl:.4f} 已实现总盈亏={self.realized_pnl:.4f}"
        )

    # ------------------------------------------------------------------
    # 状态导出
    # ------------------------------------------------------------------

    def get_state(self) -> dict[str, Any]:
        """返回完整状态"""
        return {
            # 行情
            "mid_price": self.mid_price,
            "best_bid": self.best_bid,
            "best_ask": self.best_ask,
            "funding_rate": self.funding_rate,
            "next_funding_time": self.next_funding_time,
            # 策略参数
            "bid_spread": self.bid_spread,
            "ask_spread": self.ask_spread,
            "order_amount": self.order_amount,
            "order_levels": self.order_levels,
            "order_level_spread": self.order_level_spread,
            "order_level_amount": self.order_level_amount,
            "order_refresh_time": self.order_refresh_time,
            "order_optimization": self.order_optimization,
            "leverage": self.leverage,
            "position_mode": self.position_mode,
            "long_profit_taking_spread": self.long_profit_taking_spread,
            "short_profit_taking_spread": self.short_profit_taking_spread,
            "stop_loss_spread": self.stop_loss_spread,
            "stop_loss_slippage_buffer": self.stop_loss_slippage_buffer,
            "minimum_spread": self.minimum_spread,
            "price_ceiling": self.price_ceiling,
            "price_floor": self.price_floor,
            "fee_rate": self.fee_rate,
            # 仓位
            "position_side": self.position_side,
            "position_amount": self.position_amount,
            "position_entry_price": self.position_entry_price,
            "unrealized_pnl": self.unrealized_pnl,
            "liquidation_price": self.liquidation_price,
            # 资金
            "wallet_balance": self.wallet_balance,
            "available_balance": self.available_balance,
            "realized_pnl": self.realized_pnl,
            "total_fees_paid": self.total_fees_paid,
            "total_pnl": self.realized_pnl + self.unrealized_pnl,
            # 订单
            "active_orders": self.active_orders,
            "filled_orders": self.filled_orders[-50:],
            "total_trades": self.total_trades,
            "auto_trading": self.auto_trading,
            "emergency_stopped": self.emergency_stopped,
            # 历史
            "price_history": self.price_history[-300:],
            "is_ready": len(self.price_history) >= 3,
        }

    def update_params(self, params: dict) -> None:
        """从前端更新参数"""
        ALLOWED = {
            "bid_spread", "ask_spread", "order_amount", "order_levels",
            "order_level_spread", "order_level_amount", "order_refresh_time",
            "filled_order_delay", "leverage", "position_mode",
            "long_profit_taking_spread", "short_profit_taking_spread",
            "stop_loss_spread", "stop_loss_slippage_buffer", "minimum_spread",
            "price_ceiling", "price_floor", "fee_rate", "order_optimization",
            "wallet_balance",
        }
        for k, v in params.items():
            if k in ALLOWED and hasattr(self, k):
                expected_type = type(getattr(self, k))
                try:
                    setattr(self, k, expected_type(v))
                except (ValueError, TypeError):
                    logger.warning(f"参数类型转换失败: {k}={v}")

    def reset(self) -> None:
        """重置仓位和历史"""
        self.position_amount = 0.0
        self.position_entry_price = 0.0
        self.position_side = "none"
        self.unrealized_pnl = 0.0
        self.liquidation_price = 0.0
        self.wallet_balance = 10000.0
        self.available_balance = 10000.0
        self.realized_pnl = 0.0
        self.total_fees_paid = 0.0
        self.filled_orders.clear()
        self.price_history.clear()
        self.active_orders.clear()
        self.total_trades = 0
        self.session_start_time = time.time()
        logger.info("引擎已重置")


# ---------------------------------------------------------------------------
# 订单管理器
# ---------------------------------------------------------------------------


class OrderManager:
    """管理模拟订单"""

    def __init__(self) -> None:
        self.auto_trading: bool = False
        self.emergency_stopped: bool = False
        self.live_orders: dict[str, dict] = {}
        self.fills: list[dict] = []
        self.last_order_time: float = 0.0
        self.total_orders_placed: int = 0
        self.total_fills: int = 0

    async def place_order(
        self,
        engine: PerpetualEngine,
        side: str,
        price: float,
        amount: float,
        action: str = "open",
        order_type: str = "",
    ) -> dict:
        """模拟下单"""
        if self.emergency_stopped:
            raise ValueError("紧急停止已激活，无法下单")

        order_info: dict[str, Any] = {
            "id": f"sim_{uuid.uuid4().hex[:12]}",
            "side": side,
            "price": price,
            "amount": amount,
            "action": action,
            "order_type": order_type,
            "status": "open",
            "timestamp": time.time(),
        }

        self.live_orders[order_info["id"]] = order_info
        self.total_orders_placed += 1
        self.last_order_time = time.time()
        return order_info

    async def cancel_all_orders(self) -> int:
        """取消所有活跃订单"""
        count = len(self.live_orders)
        self.live_orders.clear()
        return count

    def check_simulated_fills(self, engine: PerpetualEngine) -> None:
        """模拟模式: 检查挂单是否被穿越"""
        for oid, order in list(self.live_orders.items()):
            filled = False
            if (
                order["side"] == "buy"
                and engine.best_ask > 0
                and engine.best_ask <= order["price"]
            ):
                filled = True
            elif (
                order["side"] == "sell"
                and engine.best_bid > 0
                and engine.best_bid >= order["price"]
            ):
                filled = True

            if filled:
                fee = order["price"] * order["amount"] * engine.fee_rate
                engine.total_fees_paid += fee

                action = order.get("action", "open")
                if action == "open":
                    if order["side"] == "buy":
                        engine._open_long(order["price"], order["amount"], fee)
                    else:
                        engine._open_short(order["price"], order["amount"], fee)
                elif action == "close":
                    engine._close_position(
                        order["price"],
                        order["amount"],
                        fee,
                        order.get("order_type", ""),
                    )

                order["status"] = "filled"
                order["fill_price"] = order["price"]
                order["fill_timestamp"] = time.time()
                order["fee"] = fee
                self.fills.append(order)
                del self.live_orders[oid]
                self.total_fills += 1
                engine.total_trades += 1
                engine.filled_orders.append(order)
                logger.info(
                    f"[模拟] 订单成交 {order['side']} "
                    f"{order['amount']}@{order['fill_price']} "
                    f"({action}/{order.get('order_type', '')})"
                )

    def get_state(self) -> dict[str, Any]:
        return {
            "auto_trading": self.auto_trading,
            "emergency_stopped": self.emergency_stopped,
            "live_orders": list(self.live_orders.values()),
            "fills": self.fills[-100:],
            "total_orders_placed": self.total_orders_placed,
            "total_fills": self.total_fills,
        }


# ---------------------------------------------------------------------------
# 全局状态
# ---------------------------------------------------------------------------

engine = PerpetualEngine()
order_manager = OrderManager()

current_exchange: Any = None
current_symbol: str = "BTC/USDT:USDT"
current_exchange_id: str = "gate"
running: bool = False
connected_clients: set[WebSocket] = set()
data_feed_task: asyncio.Task | None = None

_reconnect_lock = asyncio.Lock()

# SOCKS5 代理
PROXY: str = "socks5://127.0.0.1:11080"

# 支持的交易所
SUPPORTED_EXCHANGES: list[str] = [
    "gate", "okx", "bybit", "binance", "htx", "kucoin",
]

# 常用永续合约交易对
COMMON_SYMBOLS: list[str] = [
    "BTC/USDT:USDT", "ETH/USDT:USDT", "SOL/USDT:USDT",
    "DOGE/USDT:USDT", "XRP/USDT:USDT", "ADA/USDT:USDT",
    "AVAX/USDT:USDT", "LINK/USDT:USDT", "BNB/USDT:USDT",
    "MATIC/USDT:USDT",
]

STATIC_DIR = Path(__file__).parent


# ---------------------------------------------------------------------------
# 辅助函数: WebSocket 事件推送
# ---------------------------------------------------------------------------


async def notify_event(event_type: str, data: dict) -> None:
    """向所有 WebSocket 客户端推送事件"""
    msg = json.dumps(
        {"type": "event", "event": event_type, "data": data}, default=str
    )
    dead: set[WebSocket] = set()
    for ws in connected_clients:
        try:
            await ws.send_text(msg)
        except Exception:
            dead.add(ws)
    connected_clients.difference_update(dead)


# ---------------------------------------------------------------------------
# 交易所连接 (永续合约)
# ---------------------------------------------------------------------------


async def connect_exchange(exchange_id: str, symbol: str) -> None:
    """连接交易所并加载永续合约市场"""
    global current_exchange, current_symbol, current_exchange_id, running

    # 关闭现有连接
    if current_exchange is not None:
        running = False
        await asyncio.sleep(0.5)
        try:
            await current_exchange.close()
        except Exception:
            pass
        current_exchange = None

    exchange_id = exchange_id.lower().strip()
    exchange_class = getattr(ccxtpro, exchange_id, None)
    if exchange_class is None:
        raise ValueError(f"不支持的交易所: {exchange_id}")

    # 构建初始化参数 — 永续合约使用 swap
    options: dict[str, Any] = {
        "defaultType": "swap",
        "adjustForTimeDifference": True,
        "recvWindow": 60000,
    }

    params: dict[str, Any] = {"options": options}

    if PROXY:
        params["socksProxy"] = PROXY

    logger.info(f"正在连接交易所: {exchange_id} / {symbol} (永续合约) ...")

    ex = exchange_class(params)

    # 临时清除 API 密钥以避免认证问题（仅使用公开数据）
    saved_key = ex.apiKey
    saved_secret = ex.secret
    ex.apiKey = ""
    ex.secret = ""
    try:
        await ex.load_markets()
    finally:
        ex.apiKey = saved_key
        ex.secret = saved_secret

    # 验证交易对是否存在
    if symbol not in ex.markets:
        # 尝试 swap 交易对格式
        swap_candidates = [
            s for s in ex.markets
            if ex.markets[s].get("swap", False) and "USDT" in s
        ][:30]
        await ex.close()
        raise ValueError(
            f"交易对 {symbol} 在 {exchange_id} 上不存在。"
            f" 可用永续合约: {', '.join(swap_candidates[:10])}"
        )

    current_exchange = ex
    current_exchange_id = exchange_id
    current_symbol = symbol
    running = True

    logger.info(
        f"已连接: {exchange_id} / {symbol} "
        f"(共 {len(ex.markets)} 个市场)"
    )


# ---------------------------------------------------------------------------
# 数据采集循环
# ---------------------------------------------------------------------------


async def data_feed_loop() -> None:
    """主数据采集循环 — REST 轮询"""
    global running

    reconnect_delay = 1.0
    max_reconnect_delay = 30.0

    while True:
        if not running or current_exchange is None:
            await asyncio.sleep(1)
            reconnect_delay = 1.0
            continue

        try:
            ticker = await current_exchange.fetch_ticker(current_symbol)
            order_book = await current_exchange.fetch_order_book(
                current_symbol, limit=20
            )

            engine.update_market_data(ticker, order_book)
            engine.calculate_orders()
            engine.check_simulated_fills()

            # 同时检查 order_manager 的挂单
            order_manager.check_simulated_fills(engine)

            # 构建推送消息
            state = engine.get_state()
            state["exchange"] = current_exchange_id
            state["symbol"] = current_symbol
            state["timestamp"] = time.time()
            state["orders"] = order_manager.get_state()

            state_msg = json.dumps(
                {"type": "update", "data": state}, default=str
            )
            ob_msg = json.dumps(
                {
                    "type": "orderbook",
                    "data": {
                        "bids": (order_book.get("bids") or [])[:20],
                        "asks": (order_book.get("asks") or [])[:20],
                    },
                },
                default=str,
            )
            tick_msg = json.dumps(
                {
                    "type": "tick",
                    "data": {
                        "price": engine.mid_price,
                        "bid": engine.best_bid,
                        "ask": engine.best_ask,
                        "timestamp": time.time(),
                    },
                },
                default=str,
            )

            # 推送到所有 WebSocket 客户端
            dead: set[WebSocket] = set()
            for ws in connected_clients:
                try:
                    await ws.send_text(state_msg)
                    await ws.send_text(ob_msg)
                    await ws.send_text(tick_msg)
                except Exception:
                    dead.add(ws)
            connected_clients.difference_update(dead)

            reconnect_delay = 1.0

        except asyncio.CancelledError:
            logger.info("数据采集循环已取消")
            break
        except Exception as e:
            logger.warning(f"数据采集异常: {type(e).__name__}: {e}")
            reconnect_delay = min(reconnect_delay * 2, max_reconnect_delay)
            logger.info(f"将在 {reconnect_delay:.0f} 秒后重试 ...")
            await asyncio.sleep(reconnect_delay)
            continue

        await asyncio.sleep(1)


# ---------------------------------------------------------------------------
# 自动交易循环
# ---------------------------------------------------------------------------


async def auto_trading_loop() -> None:
    """根据策略自动下单/撤单"""
    while True:
        try:
            if not order_manager.auto_trading or order_manager.emergency_stopped:
                await asyncio.sleep(1)
                continue

            if len(engine.price_history) < 3 or engine.mid_price <= 0:
                await asyncio.sleep(1)
                continue

            if not running or current_exchange is None:
                await asyncio.sleep(1)
                continue

            # 1. 撤销所有现有挂单
            cancelled = await order_manager.cancel_all_orders()
            if cancelled:
                logger.info(f"自动交易: 已撤销 {cancelled} 个订单")

            # 2. 重新计算
            engine.calculate_orders()

            # 3. 根据订单提案下单
            for order_spec in engine.active_orders:
                side = order_spec["side"]
                price = order_spec["price"]
                size = order_spec["size"]
                action = order_spec.get("action", "open")
                otype = order_spec.get("type", "")

                try:
                    order = await order_manager.place_order(
                        engine, side, price, size, action, otype
                    )
                    logger.info(
                        f"[模拟] 下单 {side} {size}@{price} "
                        f"({action}/{otype}) -> {order['id']}"
                    )
                    await notify_event("order_placed", order)
                except Exception as e:
                    logger.error(f"下单失败 {side} {size}@{price}: {e}")

        except asyncio.CancelledError:
            logger.info("自动交易循环已取消")
            break
        except Exception as e:
            logger.error(f"自动交易循环异常: {e}")

        await asyncio.sleep(engine.order_refresh_time)


# ---------------------------------------------------------------------------
# FastAPI 应用
# ---------------------------------------------------------------------------

app = FastAPI(title="永续合约做市策略研究工具")


# ---- 页面 ----

@app.get("/")
async def index():
    """提供前端页面"""
    html_path = STATIC_DIR / "index.html"
    if not html_path.exists():
        return JSONResponse({"error": "index.html 未找到"}, status_code=404)
    return FileResponse(str(html_path), media_type="text/html")


# ---- REST API ----

@app.get("/api/state")
async def get_state():
    """获取当前引擎状态"""
    state = engine.get_state()
    state["exchange"] = current_exchange_id
    state["symbol"] = current_symbol
    state["timestamp"] = time.time()
    state["orders"] = order_manager.get_state()
    return state


@app.post("/api/params")
async def update_params(params: dict):
    """更新策略参数"""
    engine.update_params(params)
    logger.info(f"参数已更新: {list(params.keys())}")
    return {"status": "ok", "updated": list(params.keys())}


@app.post("/api/exchange")
async def change_exchange(body: dict):
    """切换交易所/交易对"""
    exchange_id = body.get("exchange", "gate")
    symbol = body.get("symbol", "BTC/USDT:USDT")

    # 停止自动交易
    order_manager.auto_trading = False
    await order_manager.cancel_all_orders()

    # 重置引擎
    engine.reset()

    try:
        await connect_exchange(exchange_id, symbol)
        return {"status": "ok", "exchange": exchange_id, "symbol": symbol}
    except Exception as e:
        logger.error(f"切换交易所失败: {e}")
        return JSONResponse(
            {"status": "error", "message": str(e)},
            status_code=400,
        )


@app.post("/api/reset")
async def reset():
    """重置模拟"""
    order_manager.auto_trading = False
    await order_manager.cancel_all_orders()
    engine.reset()
    order_manager.fills.clear()
    order_manager.live_orders.clear()
    order_manager.total_orders_placed = 0
    order_manager.total_fills = 0
    logger.info("已重置")
    return {"status": "ok"}


@app.get("/api/exchanges")
async def list_exchanges():
    """列出可用交易所和交易对"""
    return {
        "exchanges": SUPPORTED_EXCHANGES,
        "symbols": COMMON_SYMBOLS,
        "current_exchange": current_exchange_id,
        "current_symbol": current_symbol,
    }


@app.post("/api/auto-trade")
async def toggle_auto_trade(body: dict):
    """启动/停止自动交易"""
    action = body.get("action", "stop")
    if action == "start":
        if order_manager.emergency_stopped:
            return JSONResponse(
                {"status": "error", "message": "请先解除紧急停止"},
                status_code=400,
            )
        order_manager.auto_trading = True
        engine.auto_trading = True
        logger.info("自动交易已启动")
    else:
        order_manager.auto_trading = False
        engine.auto_trading = False
        cancelled = await order_manager.cancel_all_orders()
        logger.info(f"自动交易已停止，取消了 {cancelled} 个订单")
    return {"status": "ok", "auto_trading": order_manager.auto_trading}


@app.post("/api/emergency-stop")
async def emergency_stop():
    """紧急停止"""
    order_manager.emergency_stopped = True
    engine.emergency_stopped = True
    order_manager.auto_trading = False
    engine.auto_trading = False
    cancelled = await order_manager.cancel_all_orders()
    await notify_event("emergency_stop", {"cancelled": cancelled})
    logger.warning(f"紧急停止已激活，取消了 {cancelled} 个订单")
    return {"status": "ok", "cancelled": cancelled}


@app.post("/api/release-emergency")
async def release_emergency():
    """解除紧急停止"""
    order_manager.emergency_stopped = False
    engine.emergency_stopped = False
    logger.info("紧急停止已解除")
    return {"status": "ok"}


# ---- WebSocket ----

@app.websocket("/ws")
async def websocket_endpoint(ws: WebSocket):
    """WebSocket 实时推送"""
    await ws.accept()
    connected_clients.add(ws)
    client_addr = ws.client.host if ws.client else "unknown"
    logger.info(
        f"WebSocket 客户端已连接: {client_addr} "
        f"(当前 {len(connected_clients)} 个)"
    )

    try:
        # 立即推送当前状态
        state = engine.get_state()
        state["exchange"] = current_exchange_id
        state["symbol"] = current_symbol
        state["timestamp"] = time.time()
        state["orders"] = order_manager.get_state()
        await ws.send_text(
            json.dumps({"type": "update", "data": state}, default=str)
        )

        while True:
            try:
                raw = await asyncio.wait_for(ws.receive_text(), timeout=60)
            except asyncio.TimeoutError:
                try:
                    await ws.send_text(json.dumps({"type": "ping"}))
                except Exception:
                    break
                continue

            try:
                msg = json.loads(raw)
                msg_type = msg.get("type", "")
                if msg_type == "params":
                    engine.update_params(msg.get("data", {}))
                elif msg_type == "pong":
                    pass
            except json.JSONDecodeError:
                pass

    except WebSocketDisconnect:
        pass
    except Exception as e:
        logger.debug(f"WebSocket 异常: {e}")
    finally:
        connected_clients.discard(ws)
        logger.info(
            f"WebSocket 客户端已断开: {client_addr} "
            f"(剩余 {len(connected_clients)} 个)"
        )


# ---- 生命周期 ----

@app.on_event("startup")
async def startup():
    """应用启动"""
    global data_feed_task

    logger.info("=" * 60)
    logger.info("永续合约做市策略研究工具 启动中 ...")
    logger.info(f"代理: {PROXY or '无'}")
    logger.info(f"交易所: {current_exchange_id} / {current_symbol}")
    logger.info("模式: 永续合约 (swap)")
    logger.info("=" * 60)

    try:
        await connect_exchange(current_exchange_id, current_symbol)
    except Exception as e:
        logger.error(f"启动连接 {current_exchange_id} 失败: {e}")
        logger.info("服务器仍将启动，可通过 /api/exchange 手动连接")

    data_feed_task = asyncio.create_task(data_feed_loop())
    asyncio.create_task(auto_trading_loop())
    logger.info("数据采集循环已启动")
    logger.info("自动交易循环已启动 (等待激活)")


@app.on_event("shutdown")
async def shutdown():
    """应用关闭"""
    global running, data_feed_task

    logger.info("正在关闭 ...")
    running = False
    order_manager.auto_trading = False

    if data_feed_task is not None:
        data_feed_task.cancel()
        try:
            await data_feed_task
        except asyncio.CancelledError:
            pass

    if current_exchange is not None:
        try:
            await current_exchange.close()
        except Exception:
            pass

    for ws in list(connected_clients):
        try:
            await ws.close()
        except Exception:
            pass
    connected_clients.clear()

    logger.info("已关闭")


# ---------------------------------------------------------------------------
# 入口
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    uvicorn.run(
        "server:app",
        host="0.0.0.0",
        port=8889,
        reload=False,
        log_level="info",
        access_log=True,
    )
