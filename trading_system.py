
from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


@dataclass
class RiskConfig:
    initial_capital: float = 1_000_000.0
    risk_per_trade: float = 0.03
    max_position_pct: float = 0.95
    stop_atr_multiple: float = 2.0
    take_profit_atr_multiple: float = 4.0
    trailing_atr_multiple: float = 2.5
    commission_rate: float = 0.0003
    slippage_rate: float = 0.0002
    lot_size: int = 100


@dataclass
class TradeRecord:
    entry_time: pd.Timestamp
    exit_time: pd.Timestamp
    entry_price: float
    exit_price: float
    shares: int
    pnl: float
    return_pct: float
    holding_days: int
    exit_reason: str


class BacktestTradingSystem:
    """支持下一交易日开盘执行的单标的回测系统。"""

    def __init__(self, strategy, risk_config: Optional[RiskConfig] = None):
        self.strategy = strategy
        self.risk_config = risk_config or RiskConfig()

    def run_backtest(self, raw_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict]:
        data = self._prepare_data(raw_df)

        cash = float(self.risk_config.initial_capital)
        position = 0
        entry_price = 0.0
        entry_time = None
        stop_price = np.nan
        take_profit_price = np.nan
        trailing_stop = np.nan
        highest_close = np.nan

        pending_entry = False
        pending_exit = False

        trades: list[TradeRecord] = []
        equity_curve: list[dict] = []

        for i in range(len(data)):
            dt = data.index[i]
            row = data.iloc[i]
            open_price = float(row["open"])
            high_price = float(row["high"])
            low_price = float(row["low"])
            close_price = float(row["close"])
            atr = float(row["atr"]) if pd.notna(row["atr"]) else np.nan

            # 1) 执行上一交易日收盘后形成的信号（本日开盘成交）
            if position == 0 and pending_entry and pd.notna(atr) and atr > 0:
                shares = self._calculate_position_size(cash=cash, price=open_price, atr=atr)
                if shares > 0:
                    gross_buy = shares * open_price
                    buy_cost = gross_buy * self._transaction_cost_rate()
                    total_buy = gross_buy + buy_cost
                    if total_buy <= cash:
                        cash -= total_buy
                        position = shares
                        entry_price = open_price
                        entry_time = dt
                        stop_price = entry_price - atr * self.risk_config.stop_atr_multiple
                        take_profit_price = entry_price + atr * self.risk_config.take_profit_atr_multiple
                        trailing_stop = stop_price
                        highest_close = close_price
                pending_entry = False

            elif position > 0 and pending_exit:
                sell_price = open_price
                cash, trade = self._close_position(
                    cash=cash,
                    shares=position,
                    exit_price=sell_price,
                    entry_price=entry_price,
                    entry_time=entry_time,
                    exit_time=dt,
                    exit_reason="signal_exit",
                )
                trades.append(trade)
                position = 0
                entry_price = 0.0
                entry_time = None
                stop_price = np.nan
                take_profit_price = np.nan
                trailing_stop = np.nan
                highest_close = np.nan
                pending_exit = False

            # 2) 持仓状态下，检查盘中止损/止盈/追踪止损
            if position > 0:
                exit_reason = None
                execution_price = None

                if low_price <= stop_price:
                    exit_reason = "stop_loss"
                    execution_price = open_price if open_price < stop_price else stop_price
                elif high_price >= take_profit_price:
                    exit_reason = "take_profit"
                    execution_price = open_price if open_price > take_profit_price else take_profit_price
                else:
                    if close_price > highest_close:
                        highest_close = close_price
                    trailing_candidate = highest_close - atr * self.risk_config.trailing_atr_multiple
                    trailing_stop = max(trailing_stop, trailing_candidate)

                    if low_price <= trailing_stop:
                        exit_reason = "trailing_stop"
                        execution_price = open_price if open_price < trailing_stop else trailing_stop

                if exit_reason is not None and execution_price is not None:
                    cash, trade = self._close_position(
                        cash=cash,
                        shares=position,
                        exit_price=execution_price,
                        entry_price=entry_price,
                        entry_time=entry_time,
                        exit_time=dt,
                        exit_reason=exit_reason,
                    )
                    trades.append(trade)
                    position = 0
                    entry_price = 0.0
                    entry_time = None
                    stop_price = np.nan
                    take_profit_price = np.nan
                    trailing_stop = np.nan
                    highest_close = np.nan
                    pending_exit = False

            # 3) 日终净值记录
            equity = cash + position * close_price
            equity_curve.append(
                {
                    "datetime": dt,
                    "open": open_price,
                    "close": close_price,
                    "position": position,
                    "cash": cash,
                    "equity": equity,
                }
            )

            # 4) 收盘后生成信号，下一交易日开盘执行
            if i < len(data) - 1:
                if position == 0 and row["entry_signal"] == 1:
                    pending_entry = True
                elif position > 0 and row["exit_signal"] == -1:
                    pending_exit = True

        # 回测结束后强制平仓
        if position > 0:
            last_dt = data.index[-1]
            last_close = float(data.iloc[-1]["close"])
            cash, trade = self._close_position(
                cash=cash,
                shares=position,
                exit_price=last_close,
                entry_price=entry_price,
                entry_time=entry_time,
                exit_time=last_dt,
                exit_reason="end_of_test",
            )
            trades.append(trade)
            equity_curve[-1]["cash"] = cash
            equity_curve[-1]["position"] = 0
            equity_curve[-1]["equity"] = cash

        equity_df = pd.DataFrame(equity_curve).set_index("datetime")
        trade_df = pd.DataFrame([asdict(t) for t in trades])
        benchmark_df = self._build_benchmark(equity_df)
        metrics = self._calculate_metrics(equity_df, trade_df, benchmark_df)
        return data, equity_df, trade_df, metrics

    def _prepare_data(self, df: pd.DataFrame) -> pd.DataFrame:
        data = df.copy()
        data.columns = [str(c).lower() for c in data.columns]

        required_cols = {"open", "high", "low", "close"}
        missing = required_cols - set(data.columns)
        if missing:
            raise ValueError(f"缺少必要字段: {sorted(missing)}")

        if "datetime" in data.columns:
            data["datetime"] = pd.to_datetime(data["datetime"])
            data = data.set_index("datetime")
        elif "date" in data.columns:
            data["date"] = pd.to_datetime(data["date"])
            data = data.set_index("date")
        else:
            data.index = pd.to_datetime(data.index)

        data = data.sort_index()
        data = data[~data.index.duplicated(keep="first")]
        data = data.dropna(subset=["open", "high", "low", "close"])

        enriched = self.strategy.prepare_indicators(data)
        return enriched.dropna().copy()

    def _calculate_position_size(self, cash: float, price: float, atr: float) -> int:
        risk_capital = cash * self.risk_config.risk_per_trade
        stop_distance = atr * self.risk_config.stop_atr_multiple
        if stop_distance <= 0:
            return 0

        risk_based_shares = int(risk_capital / stop_distance)
        cap_based_shares = int((cash * self.risk_config.max_position_pct) / price)
        raw_shares = max(min(risk_based_shares, cap_based_shares), 0)

        lot = max(self.risk_config.lot_size, 1)
        return (raw_shares // lot) * lot

    def _transaction_cost_rate(self) -> float:
        return self.risk_config.commission_rate + self.risk_config.slippage_rate

    def _close_position(
        self,
        cash: float,
        shares: int,
        exit_price: float,
        entry_price: float,
        entry_time: pd.Timestamp,
        exit_time: pd.Timestamp,
        exit_reason: str,
    ) -> tuple[float, TradeRecord]:
        gross_amount = shares * exit_price
        exit_cost = gross_amount * self._transaction_cost_rate()
        entry_cost = shares * entry_price * self._transaction_cost_rate()
        pnl = (exit_price - entry_price) * shares - entry_cost - exit_cost
        cash += gross_amount - exit_cost
        holding_days = int((pd.Timestamp(exit_time) - pd.Timestamp(entry_time)).days)

        trade = TradeRecord(
            entry_time=pd.Timestamp(entry_time),
            exit_time=pd.Timestamp(exit_time),
            entry_price=float(entry_price),
            exit_price=float(exit_price),
            shares=int(shares),
            pnl=float(pnl),
            return_pct=float(pnl / max(shares * entry_price, 1e-9)),
            holding_days=holding_days,
            exit_reason=exit_reason,
        )
        return cash, trade

    def _build_benchmark(self, equity_df: pd.DataFrame) -> pd.DataFrame:
        first_close = equity_df["close"].iloc[0]
        benchmark_nav = self.risk_config.initial_capital * equity_df["close"] / first_close
        return pd.DataFrame({"benchmark_equity": benchmark_nav}, index=equity_df.index)

    def _calculate_metrics(self, equity_df: pd.DataFrame, trade_df: pd.DataFrame, benchmark_df: pd.DataFrame) -> dict:
        returns = equity_df["equity"].pct_change().dropna()
        benchmark_returns = benchmark_df["benchmark_equity"].pct_change().dropna()

        total_return = equity_df["equity"].iloc[-1] / equity_df["equity"].iloc[0] - 1
        annual_return = (1 + total_return) ** (252 / max(len(equity_df), 1)) - 1

        rolling_max = equity_df["equity"].cummax()
        drawdown = equity_df["equity"] / rolling_max - 1
        max_drawdown = drawdown.min()

        sharpe = 0.0
        sortino = 0.0
        annual_vol = 0.0
        if not returns.empty and returns.std(ddof=0) > 0:
            annual_vol = float(returns.std(ddof=0) * np.sqrt(252))
            sharpe = float(np.sqrt(252) * returns.mean() / returns.std(ddof=0))
            downside = returns[returns < 0]
            if len(downside) > 0 and downside.std(ddof=0) > 0:
                sortino = float(np.sqrt(252) * returns.mean() / downside.std(ddof=0))

        calmar = 0.0 if max_drawdown == 0 else float(annual_return / abs(max_drawdown))
        benchmark_total_return = benchmark_df["benchmark_equity"].iloc[-1] / benchmark_df["benchmark_equity"].iloc[0] - 1

        win_rate = 0.0
        profit_factor = 0.0
        payoff_ratio = 0.0
        avg_trade_return = 0.0
        avg_holding_days = 0.0

        if not trade_df.empty:
            wins = trade_df[trade_df["pnl"] > 0]
            losses = trade_df[trade_df["pnl"] < 0]
            win_rate = float(len(wins) / len(trade_df))
            gross_profit = float(wins["pnl"].sum()) if not wins.empty else 0.0
            gross_loss = float(abs(losses["pnl"].sum())) if not losses.empty else 0.0
            profit_factor = float(gross_profit / gross_loss) if gross_loss > 0 else 0.0
            avg_win = float(wins["pnl"].mean()) if not wins.empty else 0.0
            avg_loss = float(abs(losses["pnl"].mean())) if not losses.empty else 0.0
            payoff_ratio = float(avg_win / avg_loss) if avg_loss > 0 else 0.0
            avg_trade_return = float(trade_df["return_pct"].mean())
            avg_holding_days = float(trade_df["holding_days"].mean())

        return {
            "strategy_name": getattr(self.strategy, "name", "strategy"),
            "initial_capital": float(self.risk_config.initial_capital),
            "ending_equity": float(equity_df["equity"].iloc[-1]),
            "total_return": float(total_return),
            "annual_return": float(annual_return),
            "annual_volatility": float(annual_vol),
            "max_drawdown": float(max_drawdown),
            "sharpe_ratio": float(sharpe),
            "sortino_ratio": float(sortino),
            "calmar_ratio": float(calmar),
            "trade_count": int(len(trade_df)),
            "win_rate": float(win_rate),
            "profit_factor": float(profit_factor),
            "payoff_ratio": float(payoff_ratio),
            "avg_trade_return": float(avg_trade_return),
            "avg_holding_days": float(avg_holding_days),
            "benchmark_total_return": float(benchmark_total_return),
            "excess_return": float(total_return - benchmark_total_return),
        }


def load_ohlc_data(csv_path: str) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    if "datetime" not in [c.lower() for c in df.columns] and "date" not in [c.lower() for c in df.columns]:
        raise ValueError("CSV 需要包含 datetime 或 date 列")
    return df


def create_sample_data(size: int = 800, seed: int = 42) -> pd.DataFrame:
    """
    生成具有趋势切换特征的样本 OHLC 数据，便于课程作业演示趋势跟随策略。
    如果用户提供真实市场数据，程序会优先使用真实数据。
    """
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2021-01-04", periods=size)

    segments = [
        (200, 0.0012, 0.0080),
        (150, -0.0004, 0.0100),
        (250, 0.0015, 0.0090),
        (200, -0.0001, 0.0110),
    ]

    rets = []
    for seg_len, drift, vol in segments:
        seg_rets = rng.normal(drift, vol, seg_len)
        for i in range(1, seg_len):
            seg_rets[i] = 0.25 * seg_rets[i - 1] + 0.75 * seg_rets[i]
        rets.extend(seg_rets.tolist())

    rets = np.array(rets[:size])
    close = 100 * np.cumprod(1 + rets)

    open_ = np.empty_like(close)
    open_[0] = close[0] * (1 + rng.normal(0, 0.002))
    open_[1:] = close[:-1] * (1 + rng.normal(0, 0.002, size - 1))
    high = np.maximum(open_, close) * (1 + rng.uniform(0.001, 0.012, size))
    low = np.minimum(open_, close) * (1 - rng.uniform(0.001, 0.012, size))
    volume = rng.integers(3_000_000, 10_000_000, size=size)

    return pd.DataFrame(
        {
            "datetime": dates,
            "open": open_,
            "high": high,
            "low": low,
            "close": close,
            "volume": volume,
        }
    )


def format_metrics(metrics: dict) -> str:
    lines = [
        "策略绩效指标",
        f"策略名称: {metrics['strategy_name']}",
        f"初始资金: {metrics['initial_capital']:.2f}",
        f"期末权益: {metrics['ending_equity']:.2f}",
        f"总收益率: {metrics['total_return']:.2%}",
        f"年化收益率: {metrics['annual_return']:.2%}",
        f"基准总收益率: {metrics['benchmark_total_return']:.2%}",
        f"超额收益率: {metrics['excess_return']:.2%}",
        f"最大回撤: {metrics['max_drawdown']:.2%}",
        f"夏普比率: {metrics['sharpe_ratio']:.2f}",
        f"索提诺比率: {metrics['sortino_ratio']:.2f}",
        f"Calmar 比率: {metrics['calmar_ratio']:.2f}",
        f"年化波动率: {metrics['annual_volatility']:.2%}",
        f"交易次数: {metrics['trade_count']}",
        f"胜率: {metrics['win_rate']:.2%}",
        f"赔率(平均盈利/平均亏损): {metrics['payoff_ratio']:.2f}",
        f"利润因子: {metrics['profit_factor']:.2f}",
        f"单笔平均收益率: {metrics['avg_trade_return']:.2%}",
        f"平均持仓天数: {metrics['avg_holding_days']:.2f}",
    ]
    return "\n".join(lines)


def save_outputs(
    output_dir: str | Path,
    enriched_df: pd.DataFrame,
    equity_df: pd.DataFrame,
    trade_df: pd.DataFrame,
    metrics: dict,
    strategy_name: str,
) -> None:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    enriched_df.to_csv(output_dir / "enriched_data.csv", encoding="utf-8-sig")
    equity_df.to_csv(output_dir / "equity_curve.csv", encoding="utf-8-sig")
    trade_df.to_csv(output_dir / "trade_log.csv", encoding="utf-8-sig", index=False)

    with open(output_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)

    with open(output_dir / "metrics.txt", "w", encoding="utf-8") as f:
        f.write(format_metrics(metrics))

    plot_results(enriched_df, equity_df, trade_df, strategy_name, output_dir)


def plot_results(
    enriched_df: pd.DataFrame,
    equity_df: pd.DataFrame,
    trade_df: pd.DataFrame,
    strategy_name: str,
    output_dir: str | Path,
) -> None:
    output_dir = Path(output_dir)

    buy_points = trade_df[["entry_time", "entry_price"]] if not trade_df.empty else pd.DataFrame(columns=["entry_time", "entry_price"])
    sell_points = trade_df[["exit_time", "exit_price"]] if not trade_df.empty else pd.DataFrame(columns=["exit_time", "exit_price"])

    plt.figure(figsize=(12, 6))
    plt.plot(enriched_df.index, enriched_df["close"], label="Close")
    if "breakout_high" in enriched_df.columns:
        plt.plot(enriched_df.index, enriched_df["breakout_high"], label="Breakout High")
    if "breakout_low" in enriched_df.columns:
        plt.plot(enriched_df.index, enriched_df["breakout_low"], label="Breakout Low")
    if "fast_ma" in enriched_df.columns:
        plt.plot(enriched_df.index, enriched_df["fast_ma"], label="Fast MA")
    if "slow_ma" in enriched_df.columns:
        plt.plot(enriched_df.index, enriched_df["slow_ma"], label="Slow MA")
    if not buy_points.empty:
        plt.scatter(pd.to_datetime(buy_points["entry_time"]), buy_points["entry_price"], marker="^", s=60, label="Buy")
    if not sell_points.empty:
        plt.scatter(pd.to_datetime(sell_points["exit_time"]), sell_points["exit_price"], marker="v", s=60, label="Sell")
    plt.title(f"{strategy_name} Price and Signals")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_dir / "price_signals.png", dpi=200)
    plt.close()

    plt.figure(figsize=(12, 6))
    strategy_nav = equity_df["equity"] / equity_df["equity"].iloc[0]
    benchmark_nav = equity_df["close"] / equity_df["close"].iloc[0]
    plt.plot(equity_df.index, strategy_nav, label="Strategy NAV")
    plt.plot(equity_df.index, benchmark_nav, label="Benchmark NAV")
    plt.title("Net Asset Value Curve")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_dir / "equity_curve.png", dpi=200)
    plt.close()

    rolling_max = equity_df["equity"].cummax()
    drawdown = equity_df["equity"] / rolling_max - 1

    plt.figure(figsize=(12, 4.5))
    plt.plot(drawdown.index, drawdown, label="Drawdown")
    plt.title("Drawdown Curve")
    plt.tight_layout()
    plt.savefig(output_dir / "drawdown_curve.png", dpi=200)
    plt.close()
