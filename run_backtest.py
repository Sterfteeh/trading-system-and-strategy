
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from strategy import BreakoutStrategy, DoubleMAStrategy
from trading_system import (
    BacktestTradingSystem,
    RiskConfig,
    create_sample_data,
    format_metrics,
    load_ohlc_data,
    save_outputs,
)


def sensitivity_analysis(
    data: pd.DataFrame,
    strategy_name: str,
    output_dir: str | Path,
) -> pd.DataFrame:
    output_dir = Path(output_dir)
    records = []

    if strategy_name == "breakout":
        lookbacks = [10, 20, 30]
        for lb in lookbacks:
            strat = BreakoutStrategy(lookback=lb, exit_lookback=max(lb // 2, 5), adx_threshold=18)
            system = BacktestTradingSystem(strat, RiskConfig())
            _, _, trade_df, metrics = system.run_backtest(data)
            records.append(
                {
                    "parameter_set": f"lookback={lb}, exit={max(lb // 2, 5)}",
                    "total_return": metrics["total_return"],
                    "annual_return": metrics["annual_return"],
                    "max_drawdown": metrics["max_drawdown"],
                    "sharpe_ratio": metrics["sharpe_ratio"],
                    "trade_count": metrics["trade_count"],
                }
            )
    else:
        params = [(10, 30), (20, 60), (30, 90)]
        for fast, slow in params:
            strat = DoubleMAStrategy(fast_window=fast, slow_window=slow, adx_threshold=18)
            system = BacktestTradingSystem(strat, RiskConfig())
            _, _, trade_df, metrics = system.run_backtest(data)
            records.append(
                {
                    "parameter_set": f"fast={fast}, slow={slow}",
                    "total_return": metrics["total_return"],
                    "annual_return": metrics["annual_return"],
                    "max_drawdown": metrics["max_drawdown"],
                    "sharpe_ratio": metrics["sharpe_ratio"],
                    "trade_count": metrics["trade_count"],
                }
            )

    result = pd.DataFrame(records)
    result.to_csv(output_dir / "sensitivity_analysis.csv", index=False, encoding="utf-8-sig")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="课程大作业：趋势/突破交易系统")
    parser.add_argument("--input", type=str, default="", help="CSV 数据路径；留空则自动生成样本数据")
    parser.add_argument("--output_dir", type=str, default="results", help="结果输出目录")
    parser.add_argument("--strategy", type=str, default="breakout", choices=["breakout", "double_ma"])
    args = parser.parse_args()

    if args.input:
        data = load_ohlc_data(args.input)
    else:
        data = create_sample_data()

    if args.strategy == "breakout":
        strategy = BreakoutStrategy(lookback=20, exit_lookback=10, adx_threshold=18)
    else:
        strategy = DoubleMAStrategy(fast_window=20, slow_window=60, adx_threshold=18)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if not args.input:
        data.to_csv(output_dir / "sample_ohlc.csv", index=False, encoding="utf-8-sig")

    system = BacktestTradingSystem(strategy=strategy, risk_config=RiskConfig())
    enriched_df, equity_df, trade_df, metrics = system.run_backtest(data)

    save_outputs(
        output_dir=output_dir,
        enriched_df=enriched_df,
        equity_df=equity_df,
        trade_df=trade_df,
        metrics=metrics,
        strategy_name=args.strategy,
    )

    sensitivity_df = sensitivity_analysis(data=data, strategy_name=args.strategy, output_dir=output_dir)
    print(format_metrics(metrics))
    print("\n参数敏感性分析：")
    print(sensitivity_df.to_string(index=False))


if __name__ == "__main__":
    main()
