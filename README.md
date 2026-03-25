
# 课程大作业：趋势/突破交易系统

## 项目说明
本项目给出一个可直接运行的单标的量化交易系统，包含：
- 策略模块：双均线策略、突破策略
- 回测模块：下一交易日开盘执行，避免未来函数
- 资金管理：单笔风险控制、最大仓位控制、整数手交易
- 风险控制：ATR 止损、止盈、追踪止损、交易成本
- 绩效评价：收益率、年化收益率、最大回撤、夏普比率、胜率、赔率、利润因子等
- 可视化输出：买卖点图、净值曲线、回撤曲线
- 稳健性检验：参数敏感性分析

## 文件结构
- `strategy.py`：策略与指标计算
- `trading_system.py`：回测引擎、资金管理、绩效指标与图表输出
- `run_backtest.py`：一键运行脚本
- `report_final.docx / report_final.pdf`：提交版课程报告
- `results/`：运行后自动生成的结果文件

## 运行方式

### 1. 使用内置样本数据演示
```bash
python run_backtest.py --strategy breakout --output_dir results
```

### 2. 使用自己的 CSV 数据
CSV 至少包含以下列：
- `datetime` 或 `date`
- `open`
- `high`
- `low`
- `close`

运行命令：
```bash
python run_backtest.py --input your_data.csv --strategy breakout --output_dir results
```

### 3. 选择双均线策略
```bash
python run_backtest.py --input your_data.csv --strategy double_ma --output_dir results
```

## 结果输出
程序运行后会生成：
- `metrics.txt`
- `metrics.json`
- `trade_log.csv`
- `equity_curve.csv`
- `enriched_data.csv`
- `price_signals.png`
- `equity_curve.png`
- `drawdown_curve.png`
- `sensitivity_analysis.csv`

## 提交建议
如果老师要求使用指定市场数据，请先将课程数据保存为 CSV，再运行脚本生成正式结果。当前报告文件基于程序内置样本数据演示生成，替换数据后可保留报告结构并更新结果章节。
