# 检验标本物流振动频谱溶血预测系统

## 项目简介

检验标本在物流传送过程中，振动是导致溶血的重要因素之一。本系统对检验标本物流传送带振动时序数据进行 FFT 频域分析，结合 SPC 控制图检测异常振动模式，在检验结果出来前预测溶血概率，帮助检验技师提前发现溶血风险标本，减少重复抽血浪费。

## 核心功能

- **振动数据生成器**：生成模拟传送带振动时序数据，包含正常振动和异常振动事件
- **FFT 频谱分析引擎**：对振动数据进行频域分析，提取主频率、频谱重心、频谱熵、频带能量比等特征
- **SPC 控制图检测引擎**：基于频谱特征实现 X-bar/S 控制图，检测时间序列漂移事件
- **溶血预测模型**：基于 SPC 漂移事件和振动频谱特征，建立逻辑回归预测模型
- **HTML 可视化报告**：生成包含振动时序图、频谱热力图、SPC 控制图、溶血风险评分的可视化报告
- **CLI 交互工具**：提供 generate、analyze、report、demo 四个子命令

## 技术架构

```
振动数据 → FFT频谱分析 → SPC控制图检测 → 溶血预测模型 → HTML报告
    ↑                              ↑                    ↑
数据生成器                    异常检测              可视化引擎
```

## 安装

```bash
pip install -r requirements.txt
```

## 快速开始

### 1. 生成示例数据

```bash
# 生成100个检验标本的振动数据
python -m src.cli generate --n-specimens 100 --output data/specimens.csv

# 指定采样率和时长
python -m src.cli generate --n-specimens 50 --sampling-rate 1000 --duration 10 --output data/specimens.csv

# 指定随机种子确保可复现
python -m src.cli generate --n-specimens 30 --random-seed 42 --output reproducible.csv

# 指定异常振动比例（默认0.3，即30%标本有异常振动）
python -m src.cli generate --n-specimens 50 --abnormal-ratio 0.5 --output half_risky.csv
```

### 2. 分析数据

```bash
# 分析单个CSV文件
python -m src.cli analyze --input data/specimens.csv --output-dir output/

# 批量分析整个文件夹中的所有CSV文件
python -m src.cli analyze --input ./data/ --recursive --output-dir output/

# 自定义FFT窗口大小和SPC窗口大小
python -m src.cli analyze --input data.csv --fft-window-size 512 --spc-window-size 30

# 使用指定预训练模型进行分析
python -m src.cli analyze --input data.csv --model-path data/hemolysis_model.pkl

# 无预训练模型时自动训练
python -m src.cli analyze --input data.csv --train-if-no-model

# 启用详细日志输出到文件
python -m src.cli analyze --input data.csv --log-level DEBUG --log-file analysis.log
```

### 3. 生成报告

```bash
# 基于分析结果生成HTML可视化报告
python -m src.cli report --input output/analysis_results.json --output report.html

# 为每个标本生成独立的HTML摘要报告卡
python -m src.cli report --input output/analysis_results.json --cards --cards-dir specimen_cards/

# 为每个标本生成独立的完整HTML报告页面
python -m src.cli report --input output/analysis_results.json --standalone --cards-dir specimen_reports/
```

### 4. 一键演示

```bash
# 标准演示（生成数据+分析+报告）
python -m src.cli demo

# 演示并指定标本数量
python -m src.cli demo --n-specimens 100

# 演示并启用实时告警模式
python -m src.cli demo --realtime --alert-threshold 0.7

# 演示并指定输出目录
python -m src.cli demo --output-dir ./demo_output/
```

### 5. 查看帮助

```bash
# 查看主命令帮助
python -m src.cli --help

# 查看 generate 子命令帮助
python -m src.cli generate --help

# 查看 analyze 子命令帮助
python -m src.cli analyze --help

# 查看 report 子命令帮助
python -m src.cli report --help

# 查看 demo 子命令帮助
python -m src.cli demo --help
```

## 配置文件

关键阈值可在 `config.yaml` 中修改：

- 溶血振幅阈值
- FFT 窗口大小
- SPC 控制限倍数
- 漂移检测窗口长度

## 项目结构

```
specimen-hemolysis-vibration-predictor/
├── README.md              # 本文档
├── requirements.txt       # Python 依赖
├── config.yaml            # 配置文件
├── .gitignore
├── buymeacoffee.png       # 打赏图片
├── data/                  # 数据目录
├── templates/             # HTML 模板目录
└── src/
    ├── __init__.py
    ├── cli.py             # CLI 入口
    ├── config.py          # 配置加载
    ├── data_generator.py  # 振动数据生成器
    ├── fft_engine.py      # FFT 频谱分析
    ├── spc_engine.py      # SPC 控制图
    ├── predictor.py       # 溶血预测模型
    ├── reporter.py        # 报告生成器
    ├── data_loader.py     # 数据加载器
    └── simulator.py       # 传感器模拟器
```

## 输出说明

### CLI 输出

- 溶血风险标本清单
- 各模块统计摘要
- 实时告警（颜色高亮）

### HTML 报告

- 标本溶血风险分布直方图
- 振动时序与频谱热力图
- SPC 控制图
- 高风险标本清单表格
- 标本级别摘要报告卡

## 适用场景

- 医院检验科标本物流监控
- 传送带设备维护预警
- 质控部门数据分析

## 许可证

MIT License

---

## 支持作者

如果您觉得这个项目对您有帮助，欢迎打赏支持！
Wechat:gdgdmp
![Buy Me a Coffee](buymeacoffee.png)

**Buy me a coffee (crypto)**

| 币种 | 地址 |
|------|------|
| BTC | `bc1qc0f5tv577z7yt59tw8sqaq3tey98xehy32frzd` |
| ETH / USDT | `0x3b7b6c47491e4778157f0756102f134d05070704` |
| SOL | `6Xuk373zc6x6XWcAAuqvbWW92zabJdCmN3CSwpsVM6sd` |
