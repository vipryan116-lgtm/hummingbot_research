"""
Avellaneda-Stoikov 做市策略研究工具 — FastAPI 后端

实时连接交易所获取行情数据，运行 A-S 算法，支持模拟与实盘交易。
通过 WebSocket 推送结果到前端。

模式:
  - simulation: 虚拟资金，模拟成交
  - live: 真实 API 下单，需配置 API 密钥

启动: python server.py
访问: http://localhost:8888
"""

from __future__ import annotations

import asyncio
import json
import logging
import math
import time
import uuid
from enum import Enum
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
logger = logging.getLogger("avellaneda")

# ---------------------------------------------------------------------------
# 交易模式枚举
# ---------------------------------------------------------------------------


class TradingMode(str, Enum):
    SIMULATION = "simulation"  # 模拟模式：虚拟资金，模拟成交
    LIVE = "live"              # 实盘模式：真实 API 下单


# ---------------------------------------------------------------------------
# Avellaneda-Stoikov 引擎
# ---------------------------------------------------------------------------


class AvellanedaEngine:
    """Avellaneda-Stoikov 做市算法 — 纯 Python 实现"""

    def __init__(self) -> None:
        # ---- 可调参数 ----
        self.gamma: float = 1.0               # 风险因子
        self.eta: float = 0.0                  # 订单量形状因子
        self.min_spread: float = 0.0           # 最小价差 (mid price 的百分比)
        self.order_amount: float = 0.01        # 每笔订单量 (base)
        self.inventory_target_base_pct: float = 50.0  # 目标 base 占比 %
        self.order_levels: int = 1
        self.level_distances: float = 0.0
        self.add_transaction_costs: bool = False
        self.fee_rate: float = 0.001           # 0.1%
        self.order_refresh_time: float = 10.0  # 秒

        # ---- 模拟持仓 ----
        self.base_balance: float = 1.0         # BTC
        self.quote_balance: float = 50000.0    # USDT

        # ---- 行情状态 ----
        self.mid_price: float = 0.0
        self.best_bid: float = 0.0
        self.best_ask: float = 0.0
        self.volatility: float = 0.0           # 滚动标准差
        self.alpha: float = 0.0                # 订单簿强度
        self.kappa: float = 0.0                # 订单簿深度参数

        # ---- 算法输出 ----
        self.reservation_price: float = 0.0
        self.optimal_spread: float = 0.0
        self.optimal_bid: float = 0.0
        self.optimal_ask: float = 0.0
        self.q: float = 0.0                    # 相对库存偏移

        # ---- 波动率追踪 ----
        self.price_history: list[float] = []
        self.volatility_buffer_size: int = 200

        # ---- 订单与成交 ----
        self.active_orders: list[dict] = []
        self.filled_orders: list[dict] = []
        self.total_pnl: float = 0.0

        # ---- 资产标识 ----
        self.current_base_asset: str = "BTC"
        self.current_quote_asset: str = "USDT"
        self.initial_portfolio_value: float = 0.0  # 首次行情到达时设定
        self.session_start_time: float = time.time()

    # ------------------------------------------------------------------
    # 就绪状态
    # ------------------------------------------------------------------

    @property
    def is_ready(self) -> bool:
        return len(self.price_history) >= 5

    # ------------------------------------------------------------------
    # 行情更新
    # ------------------------------------------------------------------

    def update_market_data(self, ticker: dict, order_book: dict) -> None:
        """每个 tick 调用，更新行情与波动率"""
        bid = ticker.get("bid") or 0
        ask = ticker.get("ask") or 0
        if bid <= 0 or ask <= 0:
            return

        self.mid_price = (bid + ask) / 2.0
        self.best_bid = bid
        self.best_ask = ask

        # 初始化组合价值
        if self.initial_portfolio_value <= 0 and self.mid_price > 0:
            self.initial_portfolio_value = (
                self.base_balance * self.mid_price + self.quote_balance
            )

        # 更新价格历史
        self.price_history.append(self.mid_price)
        if len(self.price_history) > self.volatility_buffer_size:
            self.price_history = self.price_history[-self.volatility_buffer_size:]

        # 计算波动率 (价格变化的标准差)
        if len(self.price_history) >= 2:
            returns = [
                self.price_history[i] - self.price_history[i - 1]
                for i in range(1, len(self.price_history))
            ]
            self.volatility = (sum(r * r for r in returns) / len(returns)) ** 0.5

        # 从订单簿估算 kappa / alpha
        self._estimate_order_book_params(order_book)

    def _estimate_order_book_params(self, order_book: dict) -> None:
        """从订单簿深度估算 alpha 和 kappa"""
        bids = (order_book.get("bids") or [])[:20]
        asks = (order_book.get("asks") or [])[:20]

        if not bids or not asks or self.mid_price <= 0:
            self.alpha = 1.0
            self.kappa = 1.0
            return

        total_bid_vol = sum(b[1] for b in bids)
        total_ask_vol = sum(a[1] for a in asks)

        if total_bid_vol > 0 and total_ask_vol > 0:
            bid_depth = (
                sum(b[1] * abs(b[0] - self.mid_price) for b in bids) / total_bid_vol
            )
            ask_depth = (
                sum(a[1] * abs(a[0] - self.mid_price) for a in asks) / total_ask_vol
            )
            avg_depth = (bid_depth + ask_depth) / 2.0

            if avg_depth > 0:
                self.kappa = max(0.1, self.mid_price / avg_depth / 100.0)
                self.alpha = max(0.01, (total_bid_vol + total_ask_vol) / 2.0)
            else:
                self.kappa = 1.0
                self.alpha = 1.0
        else:
            self.kappa = 1.0
            self.alpha = 1.0

    # ------------------------------------------------------------------
    # 核心算法
    # ------------------------------------------------------------------

    def calculate(self) -> None:
        """运行 A-S 算法 — 计算保留价格与最优价差"""
        if self.mid_price <= 0 or self.volatility <= 0 or self.kappa <= 0:
            return

        price = self.mid_price

        # 计算相对库存 q
        base_value = self.base_balance * price
        total_value = base_value + self.quote_balance
        if total_value <= 0:
            return

        target_base_value = total_value * (self.inventory_target_base_pct / 100.0)
        target_base_amount = target_base_value / price
        inventory_in_base = self.base_balance + self.quote_balance / price

        if inventory_in_base <= 0:
            return

        self.q = (self.base_balance - target_base_amount) / inventory_in_base

        # 保留价格: r = s - q * gamma * sigma * T  (T=1 无限时间框架)
        T = 1.0
        self.reservation_price = price - self.q * self.gamma * self.volatility * T

        # 最优价差: delta = gamma * sigma * T + 2 * ln(1 + gamma/kappa) / gamma
        self.optimal_spread = self.gamma * self.volatility * T
        self.optimal_spread += 2.0 * math.log(1.0 + self.gamma / self.kappa) / self.gamma

        # 最小价差约束
        min_spread_abs = price * self.min_spread / 100.0
        max_limit_bid = price - min_spread_abs / 2.0
        min_limit_ask = price + min_spread_abs / 2.0

        self.optimal_bid = min(
            self.reservation_price - self.optimal_spread / 2.0, max_limit_bid
        )
        self.optimal_ask = max(
            self.reservation_price + self.optimal_spread / 2.0, min_limit_ask
        )

        # eta 变换订单量
        buy_amount = self.order_amount
        sell_amount = self.order_amount
        if self.eta > 0:
            if self.q > 0:
                buy_amount *= math.exp(-self.eta * self.q)
            if self.q < 0:
                sell_amount *= math.exp(self.eta * self.q)

        # 手续费
        if self.add_transaction_costs:
            self.optimal_bid *= 1.0 - self.fee_rate
            self.optimal_ask *= 1.0 + self.fee_rate

        # 构建多档订单
        self.active_orders = []
        levels = max(1, self.order_levels)
        level_step = (
            (self.optimal_spread / 2.0 / 100.0) * self.level_distances
            if levels > 1
            else 0.0
        )

        for i in range(levels):
            bid_price = self.optimal_bid - i * level_step
            ask_price = self.optimal_ask + i * level_step
            self.active_orders.append(
                {"side": "buy", "price": bid_price, "size": buy_amount, "level": i}
            )
            self.active_orders.append(
                {"side": "sell", "price": ask_price, "size": sell_amount, "level": i}
            )

    # ------------------------------------------------------------------
    # 状态导出
    # ------------------------------------------------------------------

    def get_state(self) -> dict[str, Any]:
        """返回完整状态，用于 WebSocket 推送"""
        portfolio_value = (
            self.base_balance * self.mid_price + self.quote_balance
            if self.mid_price > 0
            else 0.0
        )
        return {
            "mid_price": self.mid_price,
            "best_bid": self.best_bid,
            "best_ask": self.best_ask,
            "reservation_price": self.reservation_price,
            "optimal_spread": self.optimal_spread,
            "optimal_bid": self.optimal_bid,
            "optimal_ask": self.optimal_ask,
            "volatility": self.volatility,
            "q": self.q,
            "gamma": self.gamma,
            "kappa": self.kappa,
            "alpha": self.alpha,
            "eta": self.eta,
            "base_balance": self.base_balance,
            "quote_balance": self.quote_balance,
            "inventory_target_base_pct": self.inventory_target_base_pct,
            "order_amount": self.order_amount,
            "min_spread": self.min_spread,
            "fee_rate": self.fee_rate,
            "add_transaction_costs": self.add_transaction_costs,
            "order_levels": self.order_levels,
            "level_distances": self.level_distances,
            "order_refresh_time": self.order_refresh_time,
            "active_orders": self.active_orders,
            "filled_orders": self.filled_orders[-50:],
            "total_portfolio_value": portfolio_value,
            "price_history": self.price_history[-300:],
            "is_ready": self.is_ready,
            "buffer_progress": min(
                100.0,
                len(self.price_history) / self.volatility_buffer_size * 100.0,
            ),
            "initial_portfolio_value": self.initial_portfolio_value,
            "session_start_time": self.session_start_time,
        }

    def update_params(self, params: dict) -> None:
        """从前端更新参数"""
        ALLOWED = {
            "gamma", "eta", "min_spread", "order_amount",
            "inventory_target_base_pct", "order_levels", "level_distances",
            "add_transaction_costs", "fee_rate", "order_refresh_time",
            "base_balance", "quote_balance", "volatility_buffer_size",
        }
        for k, v in params.items():
            if k in ALLOWED and hasattr(self, k):
                expected_type = type(getattr(self, k))
                try:
                    setattr(self, k, expected_type(v))
                except (ValueError, TypeError):
                    logger.warning(f"参数类型转换失败: {k}={v}")

    def reset(self) -> None:
        """重置持仓和历史"""
        self.base_balance = 1.0
        self.quote_balance = 50000.0
        self.filled_orders.clear()
        self.price_history.clear()
        self.active_orders.clear()
        self.volatility = 0.0
        self.reservation_price = 0.0
        self.optimal_spread = 0.0
        self.optimal_bid = 0.0
        self.optimal_ask = 0.0
        self.q = 0.0
        self.total_pnl = 0.0
        self.initial_portfolio_value = 0.0
        self.session_start_time = time.time()


# ---------------------------------------------------------------------------
# 订单管理器
# ---------------------------------------------------------------------------


class OrderManager:
    """管理真实和模拟订单"""

    def __init__(self) -> None:
        self.mode: TradingMode = TradingMode.SIMULATION
        self.api_key: str = ""
        self.api_secret: str = ""
        self.api_password: str = ""  # OKX 需要
        self.auto_trading: bool = False
        self.emergency_stopped: bool = False

        # 活跃订单 (交易所上或模拟)
        self.live_orders: dict[str, dict] = {}  # order_id -> order_info
        # 成交历史
        self.fills: list[dict] = []
        # 已取消订单
        self.cancelled: list[dict] = []

        # 订单跟踪
        self.last_order_time: float = 0.0
        self.total_orders_placed: int = 0
        self.total_fills: int = 0

    async def place_order(
        self,
        exchange: Any,
        symbol: str,
        side: str,
        price: float,
        amount: float,
    ) -> dict:
        """下单 — 根据模式决定真实下单或模拟"""
        if self.emergency_stopped:
            raise ValueError("紧急停止已激活，无法下单")

        if self.mode == TradingMode.LIVE:
            if exchange is None:
                raise ValueError("交易所未连接")
            order = await exchange.create_limit_order(symbol, side, amount, price)
            order_info: dict[str, Any] = {
                "id": order["id"],
                "symbol": symbol,
                "side": side,
                "price": price,
                "amount": amount,
                "filled": 0.0,
                "remaining": amount,
                "status": "open",
                "timestamp": time.time(),
                "exchange_order": order,
                "is_real": True,
            }
        else:
            order_info = {
                "id": f"sim_{uuid.uuid4().hex[:12]}",
                "symbol": symbol,
                "side": side,
                "price": price,
                "amount": amount,
                "filled": 0.0,
                "remaining": amount,
                "status": "open",
                "timestamp": time.time(),
                "is_real": False,
            }

        self.live_orders[order_info["id"]] = order_info
        self.total_orders_placed += 1
        self.last_order_time = time.time()
        return order_info

    async def cancel_order(
        self, exchange: Any, symbol: str, order_id: str
    ) -> bool:
        """取消单个订单"""
        if order_id not in self.live_orders:
            return False

        order = self.live_orders[order_id]

        if self.mode == TradingMode.LIVE and order.get("is_real"):
            if exchange is None:
                logger.error("取消订单失败: 交易所未连接")
                return False
            try:
                await exchange.cancel_order(order_id, symbol)
            except Exception as e:
                logger.error(f"取消订单失败 {order_id}: {e}")
                return False

        order["status"] = "cancelled"
        order["cancel_timestamp"] = time.time()
        self.cancelled.append(order)
        del self.live_orders[order_id]
        return True

    async def cancel_all_orders(
        self, exchange: Any, symbol: str
    ) -> list[tuple[str, bool]]:
        """取消所有活跃订单"""
        order_ids = list(self.live_orders.keys())
        results: list[tuple[str, bool]] = []
        for oid in order_ids:
            r = await self.cancel_order(exchange, symbol, oid)
            results.append((oid, r))
        return results

    async def check_fills(
        self, exchange: Any, symbol: str, engine: AvellanedaEngine
    ) -> None:
        """检查订单成交状态"""
        if not self.live_orders:
            return

        if self.mode == TradingMode.LIVE:
            await self._check_live_fills(exchange, symbol, engine)
        else:
            self._check_simulated_fills(engine)

    async def _check_live_fills(
        self, exchange: Any, symbol: str, engine: AvellanedaEngine
    ) -> None:
        """检查实盘订单成交"""
        if exchange is None:
            return
        try:
            open_orders = await exchange.fetch_open_orders(symbol)
            open_ids = {o["id"] for o in open_orders}

            for oid, order in list(self.live_orders.items()):
                if not order.get("is_real"):
                    continue
                if oid not in open_ids:
                    # 订单不再活跃 — 查询是否成交
                    try:
                        fetched = await exchange.fetch_order(oid, symbol)
                        if fetched["status"] == "closed":
                            order["status"] = "filled"
                            order["filled"] = fetched["filled"]
                            order["fill_price"] = fetched.get(
                                "average", order["price"]
                            )
                            order["fill_timestamp"] = time.time()
                            self.fills.append(order)
                            del self.live_orders[oid]
                            self.total_fills += 1
                            self._apply_fill_to_engine(order, engine)
                            logger.info(
                                f"[实盘] 订单成交 {order['side']} "
                                f"{order['filled']}@{order['fill_price']}"
                            )
                        elif fetched["status"] == "canceled":
                            order["status"] = "cancelled"
                            order["cancel_timestamp"] = time.time()
                            self.cancelled.append(order)
                            del self.live_orders[oid]
                    except Exception as e:
                        logger.debug(f"查询订单 {oid} 状态失败: {e}")
        except Exception as e:
            logger.warning(f"检查订单状态失败: {e}")

    def _check_simulated_fills(self, engine: AvellanedaEngine) -> None:
        """模拟模式: 检查市场价是否穿越挂单"""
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
                order["status"] = "filled"
                order["filled"] = order["amount"]
                order["fill_price"] = order["price"]
                order["fill_timestamp"] = time.time()
                self.fills.append(order)
                del self.live_orders[oid]
                self.total_fills += 1
                self._apply_fill_to_engine(order, engine)
                logger.info(
                    f"[模拟] 订单成交 {order['side']} "
                    f"{order['filled']}@{order['fill_price']}"
                )

        # 同时维护 engine.filled_orders 以保持向后兼容
        engine.filled_orders = self.fills[-500:]

    def _apply_fill_to_engine(
        self, order: dict, engine: AvellanedaEngine
    ) -> None:
        """成交后更新引擎余额"""
        fill_price = order.get("fill_price", order["price"])
        filled_amount = order.get("filled", order["amount"])

        if order["side"] == "buy":
            engine.base_balance += filled_amount
            engine.quote_balance -= fill_price * filled_amount
            fee = fill_price * filled_amount * engine.fee_rate
            engine.quote_balance -= fee
        else:
            engine.base_balance -= filled_amount
            engine.quote_balance += fill_price * filled_amount
            fee = fill_price * filled_amount * engine.fee_rate
            engine.quote_balance -= fee

    async def sync_balances(
        self, exchange: Any, engine: AvellanedaEngine
    ) -> None:
        """实盘模式下同步交易所余额"""
        if self.mode != TradingMode.LIVE:
            return
        if exchange is None:
            return
        try:
            balance = await exchange.fetch_balance()
            base = engine.current_base_asset
            quote = engine.current_quote_asset
            if base in balance:
                engine.base_balance = float(balance[base].get("free", 0))
            if quote in balance:
                engine.quote_balance = float(balance[quote].get("free", 0))
            logger.info(
                f"余额已同步: {base}={engine.base_balance:.6f}, "
                f"{quote}={engine.quote_balance:.2f}"
            )
        except Exception as e:
            logger.warning(f"同步余额失败: {e}")

    def get_state(self) -> dict[str, Any]:
        return {
            "mode": self.mode.value,
            "auto_trading": self.auto_trading,
            "emergency_stopped": self.emergency_stopped,
            "live_orders": list(self.live_orders.values()),
            "fills": self.fills[-100:],
            "cancelled": self.cancelled[-50:],
            "total_orders_placed": self.total_orders_placed,
            "total_fills": self.total_fills,
            "has_api_keys": bool(self.api_key),
        }


# ---------------------------------------------------------------------------
# 风控管理器
# ---------------------------------------------------------------------------


class RiskManager:
    """订单风控检查"""

    def __init__(self) -> None:
        self.max_position_base: float = 2.0       # 最大 base 持仓
        self.max_order_value_usdt: float = 5000.0  # 单笔订单最大金额
        self.max_active_orders: int = 10           # 最大活跃订单数
        self.max_spread_from_mid_pct: float = 2.0  # 最大偏离中间价 %
        self.daily_loss_limit_usdt: float = 500.0  # 日亏损限额
        self.min_order_interval_sec: float = 1.0   # 最小下单间隔

        # 日内跟踪
        self.daily_pnl: float = 0.0
        self.daily_start_value: float = 0.0
        self.day_start_ts: float = 0.0

    def check_order(
        self,
        side: str,
        price: float,
        amount: float,
        engine: AvellanedaEngine,
        order_manager: OrderManager,
    ) -> tuple[bool, str]:
        """校验订单是否通过风控。返回 (是否允许, 原因)"""
        # 紧急停止
        if order_manager.emergency_stopped:
            return False, "紧急停止已激活"

        # 活跃订单数
        if len(order_manager.live_orders) >= self.max_active_orders:
            return False, f"活跃订单数已达上限 {self.max_active_orders}"

        # 单笔订单金额
        order_value = price * amount
        if order_value > self.max_order_value_usdt:
            return (
                False,
                f"订单金额 {order_value:.2f} 超过上限 {self.max_order_value_usdt}",
            )

        # 持仓限额
        if side == "buy" and engine.base_balance + amount > self.max_position_base:
            return (
                False,
                f"买入后持仓 {engine.base_balance + amount:.4f} "
                f"超过上限 {self.max_position_base}",
            )

        # 偏离中间价
        if engine.mid_price > 0:
            spread_pct = abs(price - engine.mid_price) / engine.mid_price * 100
            if spread_pct > self.max_spread_from_mid_pct:
                return (
                    False,
                    f"价格偏离中间价 {spread_pct:.2f}% "
                    f"超过上限 {self.max_spread_from_mid_pct}%",
                )

        # 下单间隔
        elapsed = time.time() - order_manager.last_order_time
        if elapsed < self.min_order_interval_sec:
            return (
                False,
                f"下单间隔 {elapsed:.1f}s 小于最小间隔 "
                f"{self.min_order_interval_sec}s",
            )

        # 日亏损限额
        if self.daily_loss_limit_usdt > 0 and self.daily_pnl < -self.daily_loss_limit_usdt:
            return (
                False,
                f"日亏损 {abs(self.daily_pnl):.2f} 超过限额 "
                f"{self.daily_loss_limit_usdt}",
            )

        # 余额检查
        if side == "buy":
            cost = price * amount * (1 + engine.fee_rate)
            if engine.quote_balance < cost:
                return (
                    False,
                    f"USDT 余额不足: 需要 {cost:.2f}, "
                    f"可用 {engine.quote_balance:.2f}",
                )
        else:
            if engine.base_balance < amount:
                return (
                    False,
                    f"Base 余额不足: 需要 {amount:.6f}, "
                    f"可用 {engine.base_balance:.6f}",
                )

        return True, ""

    def update_daily_pnl(self, engine: AvellanedaEngine) -> None:
        """更新日内盈亏"""
        now = time.time()
        if now - self.day_start_ts > 86400:
            self.day_start_ts = now
            if engine.mid_price > 0:
                self.daily_start_value = (
                    engine.base_balance * engine.mid_price + engine.quote_balance
                )
            self.daily_pnl = 0.0
        elif self.daily_start_value > 0 and engine.mid_price > 0:
            current_value = (
                engine.base_balance * engine.mid_price + engine.quote_balance
            )
            self.daily_pnl = current_value - self.daily_start_value

    def get_state(self) -> dict[str, Any]:
        return {
            "max_position_base": self.max_position_base,
            "max_order_value_usdt": self.max_order_value_usdt,
            "max_active_orders": self.max_active_orders,
            "max_spread_from_mid_pct": self.max_spread_from_mid_pct,
            "daily_loss_limit_usdt": self.daily_loss_limit_usdt,
            "min_order_interval_sec": self.min_order_interval_sec,
            "daily_pnl": self.daily_pnl,
        }

    def update_params(self, params: dict) -> None:
        ALLOWED = {
            "max_position_base",
            "max_order_value_usdt",
            "max_active_orders",
            "max_spread_from_mid_pct",
            "daily_loss_limit_usdt",
            "min_order_interval_sec",
        }
        for k, v in params.items():
            if k in ALLOWED and hasattr(self, k):
                expected_type = type(getattr(self, k))
                try:
                    setattr(self, k, expected_type(v))
                except (ValueError, TypeError):
                    logger.warning(f"风控参数类型转换失败: {k}={v}")


# ---------------------------------------------------------------------------
# 全局状态
# ---------------------------------------------------------------------------

engine = AvellanedaEngine()
order_manager = OrderManager()
risk_manager = RiskManager()

current_exchange: Any = None
current_symbol: str = "BTC/USDT"
current_exchange_id: str = "gate"
running: bool = False
connected_clients: set[WebSocket] = set()
data_feed_task: asyncio.Task | None = None

# 重连锁 — 防止并发重连
_reconnect_lock = asyncio.Lock()

# SOCKS5 代理（留空字符串表示不使用代理）
PROXY: str = "socks5://127.0.0.1:11080"

# 支持的交易所列表
SUPPORTED_EXCHANGES: list[str] = [
    "gate", "okx", "bybit", "mexc", "binance", "htx", "kucoin",
]

# 常用交易对
COMMON_SYMBOLS: list[str] = [
    "BTC/USDT", "ETH/USDT", "SOL/USDT", "DOGE/USDT", "XRP/USDT",
    "ADA/USDT", "AVAX/USDT", "LINK/USDT", "BNB/USDT", "MATIC/USDT",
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
# 辅助函数: 从交易对解析 base / quote 资产
# ---------------------------------------------------------------------------


def _parse_assets(symbol: str) -> tuple[str, str]:
    """从 'BTC/USDT' 解析出 ('BTC', 'USDT')"""
    parts = symbol.split("/")
    if len(parts) == 2:
        return parts[0].strip(), parts[1].strip()
    return "BTC", "USDT"


# ---------------------------------------------------------------------------
# 交易所连接
# ---------------------------------------------------------------------------


async def connect_exchange(exchange_id: str, symbol: str) -> None:
    """连接交易所并加载市场数据（公开数据，不需要 API 密钥）"""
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

    # 构建初始化参数
    options: dict[str, Any] = {
        "defaultType": "spot",
        "adjustForTimeDifference": True,
        "recvWindow": 60000,
    }

    # Binance / MEXC 只加载现货市场
    if exchange_id in ("binance", "mexc"):
        options["fetchMarkets"] = ["spot"]

    params: dict[str, Any] = {"options": options}

    if PROXY:
        params["socksProxy"] = PROXY

    logger.info(f"正在连接交易所: {exchange_id} / {symbol} ...")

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
        available = [s for s in ex.markets if s.endswith("/USDT")][:20]
        await ex.close()
        raise ValueError(
            f"交易对 {symbol} 在 {exchange_id} 上不存在。"
            f" 可用: {', '.join(available[:10])}"
        )

    current_exchange = ex
    current_exchange_id = exchange_id
    current_symbol = symbol
    running = True

    # 解析并存储 base/quote 资产名
    base, quote = _parse_assets(symbol)
    engine.current_base_asset = base
    engine.current_quote_asset = quote

    logger.info(f"已连接: {exchange_id} / {symbol} (共 {len(ex.markets)} 个市场)")


# ---------------------------------------------------------------------------
# 使用 API 密钥重连（实盘模式）
# ---------------------------------------------------------------------------


async def reconnect_with_keys() -> None:
    """使用 API 密钥重新连接交易所 — 用于认证端点"""
    global current_exchange, running

    async with _reconnect_lock:
        if current_exchange is None or not order_manager.api_key:
            return

        running = False
        await asyncio.sleep(0.5)

        try:
            await current_exchange.close()
        except Exception:
            pass

        exchange_class = getattr(ccxtpro, current_exchange_id, None)
        if exchange_class is None:
            logger.error(f"重连失败: 未知交易所 {current_exchange_id}")
            return

        options: dict[str, Any] = {
            "defaultType": "spot",
            "adjustForTimeDifference": True,
            "recvWindow": 60000,
        }
        if current_exchange_id in ("binance", "mexc"):
            options["fetchMarkets"] = ["spot"]

        params: dict[str, Any] = {
            "apiKey": order_manager.api_key,
            "secret": order_manager.api_secret,
            "options": options,
        }
        if order_manager.api_password:
            params["password"] = order_manager.api_password
        if PROXY:
            params["socksProxy"] = PROXY

        try:
            ex = exchange_class(params)
            await ex.load_markets()
            current_exchange = ex
            running = True
            logger.info(f"已使用 API 密钥重新连接: {current_exchange_id}")
        except Exception as e:
            logger.error(f"使用 API 密钥重连失败: {e}")
            # 回退到无认证连接
            try:
                await connect_exchange(current_exchange_id, current_symbol)
            except Exception as e2:
                logger.error(f"回退连接也失败: {e2}")


# ---------------------------------------------------------------------------
# 数据采集循环
# ---------------------------------------------------------------------------

# 余额同步计时器
_last_balance_sync: float = 0.0


async def data_feed_loop() -> None:
    """主数据采集循环 — REST 轮询模式"""
    global running, _last_balance_sync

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
            engine.calculate()

            # 更新风控日内盈亏
            risk_manager.update_daily_pnl(engine)

            # 实盘模式下每 30 秒同步余额
            now = time.time()
            if (
                order_manager.mode == TradingMode.LIVE
                and now - _last_balance_sync > 30
            ):
                _last_balance_sync = now
                try:
                    await order_manager.sync_balances(current_exchange, engine)
                except Exception as e:
                    logger.debug(f"余额同步失败: {e}")

            # 构建推送消息
            state = engine.get_state()
            state["exchange"] = current_exchange_id
            state["symbol"] = current_symbol
            state["timestamp"] = time.time()

            # 附加交易管理状态
            state["orders"] = order_manager.get_state()
            state["risk"] = risk_manager.get_state()
            state["trading_mode"] = order_manager.mode.value
            state["auto_trading"] = order_manager.auto_trading
            state["emergency_stopped"] = order_manager.emergency_stopped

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

            # 成功后重置重连延迟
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
# 成交检查循环
# ---------------------------------------------------------------------------


async def fill_checker_loop() -> None:
    """每 2 秒检查一次订单成交状态"""
    while True:
        try:
            if running and current_exchange is not None:
                await order_manager.check_fills(
                    current_exchange, current_symbol, engine
                )
        except asyncio.CancelledError:
            logger.info("成交检查循环已取消")
            break
        except Exception as e:
            logger.debug(f"成交检查异常: {e}")
        await asyncio.sleep(2)


# ---------------------------------------------------------------------------
# 自动交易循环
# ---------------------------------------------------------------------------


async def auto_trading_loop() -> None:
    """根据 A-S 算法自动下单/撤单"""
    while True:
        try:
            if not order_manager.auto_trading or order_manager.emergency_stopped:
                await asyncio.sleep(1)
                continue

            if not engine.is_ready or engine.mid_price <= 0:
                await asyncio.sleep(1)
                continue

            if not running or current_exchange is None:
                await asyncio.sleep(1)
                continue

            # 1. 撤销所有现有订单
            cancelled = await order_manager.cancel_all_orders(
                current_exchange, current_symbol
            )
            if cancelled:
                logger.info(f"自动交易: 已撤销 {len(cancelled)} 个订单")
            await asyncio.sleep(0.5)  # 等待交易所处理

            # 2. 重新计算报价
            engine.calculate()

            # 3. 根据最优 bid/ask 下单
            for order_spec in engine.active_orders:
                side = order_spec["side"]
                price = order_spec["price"]
                size = order_spec["size"]

                # 风控检查
                allowed, reason = risk_manager.check_order(
                    side, price, size, engine, order_manager
                )
                if not allowed:
                    logger.warning(f"风控拦截 {side} {size}@{price}: {reason}")
                    await notify_event(
                        "risk_reject",
                        {"side": side, "price": price, "size": size, "reason": reason},
                    )
                    continue

                # 下单
                try:
                    order = await order_manager.place_order(
                        current_exchange, current_symbol, side, price, size
                    )
                    mode_label = "实盘" if order.get("is_real") else "模拟"
                    logger.info(
                        f"[{mode_label}] 下单 {side} {size}@{price} -> {order['id']}"
                    )
                    await notify_event("order_placed", order)
                except Exception as e:
                    logger.error(f"下单失败 {side} {size}@{price}: {e}")
                    await notify_event(
                        "order_error",
                        {"side": side, "price": price, "error": str(e)},
                    )

        except asyncio.CancelledError:
            logger.info("自动交易循环已取消")
            break
        except Exception as e:
            logger.error(f"自动交易循环异常: {e}")

        await asyncio.sleep(engine.order_refresh_time)


# ---------------------------------------------------------------------------
# FastAPI 应用
# ---------------------------------------------------------------------------

app = FastAPI(title="Avellaneda-Stoikov 做市策略研究工具")


# ---- 页面 ----

@app.get("/")
async def index():
    """提供前端页面"""
    html_path = STATIC_DIR / "index.html"
    if not html_path.exists():
        return JSONResponse(
            {"error": "index.html 未找到"},
            status_code=404,
        )
    return FileResponse(str(html_path), media_type="text/html")


@app.get("/trading")
async def trading_page():
    """提供交易管理页面"""
    html_path = STATIC_DIR / "trading.html"
    if not html_path.exists():
        return JSONResponse(
            {"error": "trading.html 未找到"},
            status_code=404,
        )
    return FileResponse(str(html_path), media_type="text/html")


# ---- REST API: 原有端点 ----

@app.get("/api/state")
async def get_state():
    """获取当前引擎状态"""
    state = engine.get_state()
    state["exchange"] = current_exchange_id
    state["symbol"] = current_symbol
    state["timestamp"] = time.time()
    # 附加交易管理状态
    state["orders"] = order_manager.get_state()
    state["risk"] = risk_manager.get_state()
    state["trading_mode"] = order_manager.mode.value
    state["auto_trading"] = order_manager.auto_trading
    state["emergency_stopped"] = order_manager.emergency_stopped
    return state


@app.post("/api/params")
async def update_params(params: dict):
    """更新算法参数"""
    engine.update_params(params)
    logger.info(f"参数已更新: {list(params.keys())}")
    return {"status": "ok", "updated": list(params.keys())}


@app.post("/api/exchange")
async def change_exchange(body: dict):
    """切换交易所/交易对"""
    exchange_id = body.get("exchange", "gate")
    symbol = body.get("symbol", "BTC/USDT")

    # 切换交易所时先取消所有订单
    if order_manager.live_orders:
        try:
            await order_manager.cancel_all_orders(current_exchange, current_symbol)
        except Exception as e:
            logger.warning(f"切换交易所前取消订单失败: {e}")
    order_manager.auto_trading = False

    # 重置引擎状态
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
    """重置模拟持仓"""
    # 取消所有订单
    if order_manager.live_orders:
        try:
            await order_manager.cancel_all_orders(current_exchange, current_symbol)
        except Exception:
            pass
    order_manager.auto_trading = False
    engine.reset()
    # 清空订单管理器的历史
    order_manager.fills.clear()
    order_manager.cancelled.clear()
    order_manager.live_orders.clear()
    order_manager.total_orders_placed = 0
    order_manager.total_fills = 0
    order_manager.last_order_time = 0.0
    # 重置风控日内计数
    risk_manager.daily_pnl = 0.0
    risk_manager.daily_start_value = 0.0
    risk_manager.day_start_ts = 0.0
    logger.info("持仓已重置")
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


# ---- REST API: 交易模式 ----

@app.post("/api/mode")
async def set_mode(body: dict):
    """切换交易模式 (simulation / live)"""
    mode = body.get("mode", "simulation")
    if mode == "live":
        if not order_manager.api_key:
            return JSONResponse(
                {"status": "error", "message": "请先配置 API 密钥"},
                status_code=400,
            )
        order_manager.mode = TradingMode.LIVE
        # 用 API 密钥重连
        await reconnect_with_keys()
        logger.info("已切换到实盘模式")
    else:
        # 切换到模拟前先取消所有实盘订单
        if order_manager.mode == TradingMode.LIVE and order_manager.live_orders:
            await order_manager.cancel_all_orders(current_exchange, current_symbol)
        order_manager.mode = TradingMode.SIMULATION
        logger.info("已切换到模拟模式")
    return {"status": "ok", "mode": order_manager.mode.value}


# ---- REST API: API 密钥 ----

@app.post("/api/keys")
async def set_api_keys(body: dict):
    """设置交易所 API 密钥"""
    order_manager.api_key = body.get("api_key", "")
    order_manager.api_secret = body.get("api_secret", "")
    order_manager.api_password = body.get("api_password", "")
    has_keys = bool(order_manager.api_key)
    logger.info(f"API 密钥已{'配置' if has_keys else '清除'}")
    return {"status": "ok", "has_keys": has_keys}


# ---- REST API: 自动交易 ----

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
        logger.info("自动交易已启动")
    else:
        order_manager.auto_trading = False
        # 停止时取消所有订单
        results = await order_manager.cancel_all_orders(
            current_exchange, current_symbol
        )
        logger.info(f"自动交易已停止，取消了 {len(results)} 个订单")
    return {"status": "ok", "auto_trading": order_manager.auto_trading}


# ---- REST API: 紧急停止 ----

@app.post("/api/emergency-stop")
async def emergency_stop():
    """紧急停止 — 取消所有订单并禁止下单"""
    order_manager.emergency_stopped = True
    order_manager.auto_trading = False
    results = await order_manager.cancel_all_orders(
        current_exchange, current_symbol
    )
    await notify_event("emergency_stop", {"cancelled": len(results)})
    logger.warning(f"紧急停止已激活，取消了 {len(results)} 个订单")
    return {"status": "ok", "cancelled": len(results)}


@app.post("/api/release-emergency")
async def release_emergency():
    """解除紧急停止"""
    order_manager.emergency_stopped = False
    logger.info("紧急停止已解除")
    return {"status": "ok"}


# ---- REST API: 手动下单 ----

@app.post("/api/order")
async def place_manual_order(body: dict):
    """手动下单"""
    side = body.get("side", "buy")
    try:
        price = float(body.get("price", 0))
        amount = float(body.get("amount", 0))
    except (ValueError, TypeError):
        return JSONResponse(
            {"status": "error", "message": "价格和数量必须为数字"},
            status_code=400,
        )

    if price <= 0 or amount <= 0:
        return JSONResponse(
            {"status": "error", "message": "价格和数量必须大于 0"},
            status_code=400,
        )

    allowed, reason = risk_manager.check_order(
        side, price, amount, engine, order_manager
    )
    if not allowed:
        return JSONResponse(
            {"status": "error", "message": reason},
            status_code=400,
        )

    try:
        order = await order_manager.place_order(
            current_exchange, current_symbol, side, price, amount
        )
        mode_label = "实盘" if order.get("is_real") else "模拟"
        logger.info(
            f"[{mode_label}] 手动下单 {side} {amount}@{price} -> {order['id']}"
        )
        await notify_event("order_placed", order)
        return {"status": "ok", "order": order}
    except Exception as e:
        logger.error(f"手动下单失败: {e}")
        return JSONResponse(
            {"status": "error", "message": str(e)},
            status_code=500,
        )


# ---- REST API: 撤单 ----

@app.post("/api/cancel-order")
async def cancel_specific_order(body: dict):
    """取消指定订单"""
    order_id = body.get("order_id", "")
    if not order_id:
        return JSONResponse(
            {"status": "error", "message": "缺少 order_id"},
            status_code=400,
        )
    result = await order_manager.cancel_order(
        current_exchange, current_symbol, order_id
    )
    if result:
        logger.info(f"订单已取消: {order_id}")
    return {"status": "ok" if result else "error"}


@app.post("/api/cancel-all")
async def cancel_all():
    """取消所有活跃订单"""
    results = await order_manager.cancel_all_orders(
        current_exchange, current_symbol
    )
    logger.info(f"批量取消订单: {len(results)} 个")
    return {"status": "ok", "cancelled": len(results)}


# ---- REST API: 成交历史 ----

@app.get("/api/fills")
async def get_fills():
    """获取成交历史"""
    return order_manager.fills[-200:]


# ---- REST API: 风控参数 ----

@app.get("/api/risk")
async def get_risk():
    """获取风控参数"""
    return risk_manager.get_state()


@app.post("/api/risk")
async def update_risk(body: dict):
    """更新风控参数"""
    risk_manager.update_params(body)
    logger.info(f"风控参数已更新: {list(body.keys())}")
    return {"status": "ok"}


# ---- REST API: 余额同步 ----

@app.post("/api/sync-balances")
async def sync_balances():
    """同步交易所真实余额（仅实盘模式）"""
    if order_manager.mode == TradingMode.LIVE:
        await order_manager.sync_balances(current_exchange, engine)
        return {
            "status": "ok",
            "base": engine.base_balance,
            "quote": engine.quote_balance,
        }
    return {"status": "ok", "message": "模拟模式无需同步"}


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
        state["risk"] = risk_manager.get_state()
        state["trading_mode"] = order_manager.mode.value
        state["auto_trading"] = order_manager.auto_trading
        state["emergency_stopped"] = order_manager.emergency_stopped
        await ws.send_text(
            json.dumps({"type": "update", "data": state}, default=str)
        )

        # 保持连接 — 接收客户端消息（心跳/参数更新）
        while True:
            try:
                raw = await asyncio.wait_for(ws.receive_text(), timeout=60)
            except asyncio.TimeoutError:
                # 发送 ping 保持连接
                try:
                    await ws.send_text(json.dumps({"type": "ping"}))
                except Exception:
                    break
                continue

            # 处理客户端消息
            try:
                msg = json.loads(raw)
                msg_type = msg.get("type", "")
                if msg_type == "params":
                    engine.update_params(msg.get("data", {}))
                elif msg_type == "pong":
                    pass  # 心跳回复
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
    """应用启动 — 连接交易所并启动数据采集"""
    global data_feed_task

    logger.info("=" * 60)
    logger.info("Avellaneda-Stoikov 做市策略研究工具 启动中 ...")
    logger.info(f"代理: {PROXY or '无'}")
    logger.info(f"交易所: {current_exchange_id} / {current_symbol}")
    logger.info(f"交易模式: {order_manager.mode.value}")
    logger.info("=" * 60)

    try:
        await connect_exchange(current_exchange_id, current_symbol)
    except Exception as e:
        logger.error(f"启动连接 {current_exchange_id} 失败: {e}")
        logger.info("服务器仍将启动，可通过 /api/exchange 手动连接")

    data_feed_task = asyncio.create_task(data_feed_loop())
    asyncio.create_task(auto_trading_loop())
    asyncio.create_task(fill_checker_loop())
    logger.info("数据采集循环已启动")
    logger.info("自动交易循环已启动 (等待激活)")
    logger.info("成交检查循环已启动")


@app.on_event("shutdown")
async def shutdown():
    """应用关闭 — 清理资源"""
    global running, data_feed_task

    logger.info("正在关闭 ...")
    running = False

    # 停止自动交易并取消所有订单
    order_manager.auto_trading = False
    if current_exchange is not None and order_manager.live_orders:
        try:
            await order_manager.cancel_all_orders(current_exchange, current_symbol)
            logger.info("已取消所有活跃订单")
        except Exception as e:
            logger.warning(f"关闭时取消订单失败: {e}")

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

    # 关闭所有 WebSocket 连接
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
        port=8888,
        reload=False,
        log_level="info",
        access_log=True,
    )
