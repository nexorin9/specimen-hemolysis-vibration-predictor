"""
CLI交互工具 - 检验标本物流振动频谱溶血预测系统命令行工具
"""

import argparse
import sys
import os
import logging
import json
from typing import Optional, Dict, Any, List
from datetime import datetime

import numpy as np
import pandas as pd

# 添加项目根目录到路径
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.data_generator import generate_vibration_data, export_to_csv
from src.fft_engine import FFTEngine
from src.spc_engine import SPCEngine
from src.predictor import HemolysisPredictor
from src.reporter import generate_html_report, generate_specimen_card, generate_standalone_specimen_report, generate_batch_summary_report


def simple_load_data(file_path: str) -> pd.DataFrame:
    """
    简单的数据加载函数（Task 15将实现完整版本）

    Args:
        file_path: CSV文件路径

    Returns:
        DataFrame
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"文件不存在: {file_path}")
    return pd.read_csv(file_path)


# 全局日志器
logger = logging.getLogger(__name__)

# 全局 alerts 日志路径（由 setup_logging 初始化后设置）
_alerts_log_path: Optional[str] = None


def setup_logging(log_file: Optional[str] = None, level: int = logging.INFO) -> None:
    """
    配置日志输出（控制台+文件）

    Args:
        log_file: 日志文件路径，若为None则只输出到控制台
        level: logging级别（默认INFO=20）
    """
    # 创建 formatter
    formatter = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )

    # 配置根日志器
    root_logger = logging.getLogger()
    root_logger.setLevel(level)

    # 清除现有 handlers
    root_logger.handlers.clear()

    # 控制台 handler
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(level)
    console_handler.setFormatter(formatter)
    root_logger.addHandler(console_handler)

    # 文件 handler
    if log_file:
        log_dir = os.path.dirname(log_file)
        if log_dir:
            os.makedirs(log_dir, exist_ok=True)
        file_handler = logging.FileHandler(log_file, encoding='utf-8')
        file_handler.setLevel(level)
        file_handler.setFormatter(formatter)
        root_logger.addHandler(file_handler)
        logger.info(f"日志文件: {log_file}")

    # 初始化 alerts 日志路径
    global _alerts_log_path
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    _alerts_log_path = os.path.join(project_root, 'logs', 'alerts.log')
    os.makedirs(os.path.dirname(_alerts_log_path), exist_ok=True)


# ANSI 颜色码
class _AnsiColors:
    RED = '\033[91m'
    YELLOW = '\033[93m'
    GREEN = '\033[92m'
    CYAN = '\033[96m'
    BOLD = '\033[1m'
    END = '\033[0m'


def _output_realtime_alert(
    specimen_id: str,
    probability: float,
    threshold: float,
    spc_drift_count: int = 0,
    attribution: Optional[Dict[str, float]] = None
) -> None:
    """
    输出实时告警（带颜色的控制台输出 + 写入 logs/alerts.log）

    Args:
        specimen_id: 标本ID
        probability: 溶血概率
        threshold: 告警阈值
        spc_drift_count: SPC漂移事件数量
        attribution: 归因字典（可选）
    """
    # 确定告警级别
    if probability >= 0.8:
        level_str = f"{_AnsiColors.RED}{_AnsiColors.BOLD}[极高风险]{_AnsiColors.END}"
    elif probability >= 0.7:
        level_str = f"{_AnsiColors.RED}[高风险]{_AnsiColors.END}"
    elif probability >= 0.5:
        level_str = f"{_AnsiColors.YELLOW}[中风险]{_AnsiColors.END}"
    else:
        level_str = f"{_AnsiColors.CYAN}[低风险]{_AnsiColors.END}"

    # 构建控制台输出
    timestamp = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    console_msg = (
        f"{_AnsiColors.BOLD}{timestamp}{_AnsiColors.END} "
        f"{level_str} "
        f"{_AnsiColors.BOLD}标本:{specimen_id}{_AnsiColors.END} "
        f"溶血概率: {probability:.2%} "
        f"(阈值: {threshold:.0%})"
    )
    if spc_drift_count > 0:
        console_msg += f" SPC漂移:{spc_drift_count}次"
    if attribution:
        dominant = max(attribution, key=attribution.get)
        console_msg += f" 主因:{dominant}"

    # 输出到控制台
    print(console_msg)

    # 写入 alerts.log
    if _alerts_log_path:
        log_entry = (
            f"{timestamp} | 标本:{specimen_id} | "
            f"概率:{probability:.4f} | 阈值:{threshold:.4f} | "
            f"SPC漂移:{spc_drift_count}次"
        )
        if attribution:
            attr_str = "; ".join(f"{k}:{v:.3f}" for k, v in attribution.items())
            log_entry += f" | 归因:{attr_str}"
        log_entry += "\n"
        try:
            with open(_alerts_log_path, 'a', encoding='utf-8') as f:
                f.write(log_entry)
        except Exception:
            pass  # 日志写入失败不影响主流程


def create_parser() -> argparse.ArgumentParser:
    """
    创建CLI参数解析器

    Returns:
        ArgumentParser实例
    """
    parser = argparse.ArgumentParser(
        description='检验标本物流振动频谱溶血预测系统 — 对检验标本物流传送带振动时序数据进行 FFT 频域分析，结合 SPC 控制图检测异常振动模式，在检验结果出来前预测溶血概率。',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog='''
使用示例:
  # 1. 生成示例数据（100个检验标本的振动数据）
  %(prog)s generate --n-specimens 100 --output data/specimens.csv

  # 2. 分析已有数据，输出分析结果到指定目录
  %(prog)s analyze --input data/specimens.csv --output-dir output/

  # 3. 批量分析整个文件夹中的所有CSV文件
  %(prog)s analyze --input ./data/ --recursive --output-dir output/

  # 4. 基于分析结果生成HTML可视化报告
  %(prog)s report --input output/analysis_results.json --output report.html

  # 5. 为每个标本生成独立的HTML报告卡片
  %(prog)s report --input output/analysis_results.json --standalone --cards-dir specimen_reports/

  # 6. 一键运行完整演示流程（生成数据+分析+报告）
  %(prog)s demo

  # 7. 演示模式并启用实时告警（超过阈值时立即输出颜色告警）
  %(prog)s demo --realtime --alert-threshold 0.7

  # 8. 生成数据时指定随机种子确保可复现
  %(prog)s generate --n-specimens 50 --random-seed 42 --output reproducible_data.csv

  # 9. 自定义FFT和SPC参数进行分析
  %(prog)s analyze --input data.csv --fft-window-size 512 --spc-window-size 30

  # 10. 启用详细日志输出
  %(prog)s analyze --input data.csv --log-level DEBUG --log-file analysis.log

更多信息请访问项目仓库。
        '''
    )

    # 全局参数
    parser.add_argument(
        '--log-file',
        type=str,
        default=None,
        help='日志文件路径（可选）'
    )
    parser.add_argument(
        '--log-level',
        type=str,
        default='INFO',
        choices=['DEBUG', 'INFO', 'WARNING', 'ERROR'],
        help='日志级别'
    )
    parser.add_argument(
        '--verbose', '-v',
        action='store_true',
        help='详细输出（等于 --log-level DEBUG）'
    )

    # 子命令
    subparsers = parser.add_subparsers(dest='command', help='子命令')

    # generate 子命令
    generate_parser = subparsers.add_parser(
        'generate',
        help='生成合成振动数据（模拟传送带物流过程）',
        description='生成模拟检验标本物流传送带振动时序数据。生成的CSV文件包含：timestamp（时间戳）、specimen_id（标本ID）、amplitude（振幅）、dominant_frequency（主频率）、hemolysis_label（溶血标签0/1）。溶血标签由振幅阈值+持续时间+频率异常共同决定。'
    )
    generate_parser.add_argument(
        '--n-specimens',
        type=int,
        default=100,
        help='标本数量（默认: 100）'
    )
    generate_parser.add_argument(
        '--sampling-rate',
        type=float,
        default=1000.0,
        help='采样率 Hz（默认: 1000）'
    )
    generate_parser.add_argument(
        '--duration',
        type=float,
        default=10.0,
        help='单条数据时长 秒（默认: 10）'
    )
    generate_parser.add_argument(
        '--abnormal-ratio',
        type=float,
        default=0.3,
        help='异常振动比例 0~1（默认: 0.3）'
    )
    generate_parser.add_argument(
        '--random-seed',
        type=int,
        default=None,
        help='随机种子（可选）'
    )
    generate_parser.add_argument(
        '--output', '-o',
        type=str,
        default='data/specimens.csv',
        help='输出CSV文件路径（默认: data/specimens.csv）'
    )

    # analyze 子命令
    analyze_parser = subparsers.add_parser(
        'analyze',
        help='对振动数据执行 FFT频谱分析 + SPC控制图检测 + 溶血预测',
        description='''对振动数据执行完整的频谱分析、SPC控制图检测和溶血预测。
分析流程：
1. 读取CSV中的振动时序数据（amplitude列）
2. 执行FFT变换，提取频域特征（主频率、频谱重心、频谱熵、频带能量比）
3. 基于频谱特征执行SPC X-bar/S控制图检测，发现时间序列漂移事件
4. 使用逻辑回归模型预测每个标本的溶血概率
5. 输出分析结果JSON和汇总报告

支持单文件或文件夹批量分析模式。'''
    )
    analyze_parser.add_argument(
        '--input', '-i',
        type=str,
        required=True,
        help='输入CSV文件路径或包含多个CSV文件的文件夹路径'
    )
    analyze_parser.add_argument(
        '--recursive', '-r',
        action='store_true',
        help='递归扫描子文件夹中的CSV文件'
    )
    analyze_parser.add_argument(
        '--output-dir', '-o',
        type=str,
        default='output/',
        help='输出目录（默认: output/）'
    )
    analyze_parser.add_argument(
        '--sampling-rate',
        type=float,
        default=1000.0,
        help='采样率 Hz（默认: 1000）'
    )
    analyze_parser.add_argument(
        '--fft-window-size',
        type=int,
        default=1024,
        help='FFT窗口大小（默认: 1024）'
    )
    analyze_parser.add_argument(
        '--fft-overlap',
        type=float,
        default=0.5,
        help='FFT窗口重叠率（默认: 0.5）'
    )
    analyze_parser.add_argument(
        '--spc-window-size',
        type=int,
        default=20,
        help='SPC窗口大小（默认: 20）'
    )
    analyze_parser.add_argument(
        '--model-path',
        type=str,
        default=None,
        help='预训练模型路径（可选）'
    )
    analyze_parser.add_argument(
        '--train-if-no-model',
        action='store_true',
        help='当无预训练模型时自动训练'
    )

    # report 子命令
    report_parser = subparsers.add_parser(
        'report',
        help='基于分析结果生成 HTML 可视化报告',
        description='''基于 analyze 命令输出的分析结果（analysis_results.json）生成 HTML 可视化报告。

报告内容包含：
- 标本溶血风险分布直方图
- 振动时序与频谱热力图
- SPC控制图（X-bar/S控制限）
- 高风险标本清单表格
- 标本级别摘要报告卡（可选）

使用 --standalone 或 --cards 选项可为每个标本生成独立的HTML报告页面。'''
    )
    report_parser.add_argument(
        '--input', '-i',
        type=str,
        required=True,
        help='分析结果目录或 analysis_results.json 文件路径'
    )
    report_parser.add_argument(
        '--output', '-o',
        type=str,
        default='report.html',
        help='输出HTML文件路径（默认: report.html）'
    )
    report_parser.add_argument(
        '--cards',
        action='store_true',
        help='为每个标本生成独立的HTML摘要报告卡'
    )
    report_parser.add_argument(
        '--cards-dir',
        type=str,
        default='specimen_cards/',
        help='标本卡片输出目录（默认: specimen_cards/）'
    )
    report_parser.add_argument(
        '--standalone',
        action='store_true',
        help='为每个标本生成独立的完整HTML报告页面'
    )

    # demo 子命令
    demo_parser = subparsers.add_parser(
        'demo',
        help='一键运行完整演示流程（生成数据→分析→报告）',
        description='''一键运行完整演示流程，自动执行以下步骤：
1. 生成正常标本数据（--normal-output，异常比例0%）
2. 生成高风险标本数据（--risky-output，异常比例100%）
3. 合并数据并执行 FFT + SPC 分析
4. 训练溶血预测模型并评估（AUC、准确率、召回率）
5. 对所有标本进行溶血概率预测
6. 生成 HTML 可视化报告（--output-dir/demo_report.html）

添加 --realtime 可启用实时告警模式，使用传感器模拟器边采集边分析，当溶血概率超过阈值时立即输出颜色高亮告警。'''
    )
    demo_parser.add_argument(
        '--n-specimens',
        type=int,
        default=50,
        help='标本数量（默认: 50）'
    )
    demo_parser.add_argument(
        '--output-dir',
        type=str,
        default='output/',
        help='输出目录（默认: output/）'
    )
    demo_parser.add_argument(
        '--normal-output',
        type=str,
        default='data/normal_specimens.csv',
        help='正常标本数据输出路径（默认: data/normal_specimens.csv）'
    )
    demo_parser.add_argument(
        '--risky-output',
        type=str,
        default='data/risky_specimens.csv',
        help='高风险标本数据输出路径（默认: data/risky_specimens.csv）'
    )
    demo_parser.add_argument(
        '--realtime',
        action='store_true',
        help='启用实时告警模式'
    )
    demo_parser.add_argument(
        '--alert-threshold',
        type=float,
        default=0.7,
        help='告警阈值 0~1（默认: 0.7）'
    )

    return parser


def handle_generate(args: argparse.Namespace) -> int:
    """
    处理 generate 子命令：生成合成振动数据

    Args:
        args: 解析后的命令行参数

    Returns:
        退出码 (0=成功)
    """
    logger.info("=" * 50)
    logger.info("开始生成振动数据")
    logger.info(f"标本数量: {args.n_specimens}")
    logger.info(f"采样率: {args.sampling_rate} Hz")
    logger.info(f"时长: {args.duration} 秒")
    logger.info(f"异常比例: {args.abnormal_ratio}")
    logger.info("=" * 50)

    # 确保输出目录存在
    output_dir = os.path.dirname(args.output)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)

    # 生成数据
    df = generate_vibration_data(
        n_specimens=args.n_specimens,
        sampling_rate=args.sampling_rate,
        duration=args.duration,
        abnormal_ratio=args.abnormal_ratio,
        random_seed=args.random_seed,
        output_path=args.output
    )

    # 统计信息
    n_hemolysis = df['hemolysis_label'].sum()
    n_normal = len(df['specimen_id'].unique()) - df.groupby('specimen_id')['hemolysis_label'].first().sum()
    n_specimens = df['specimen_id'].nunique()
    hemolysis_specimens = df.groupby('specimen_id')['hemolysis_label'].first().sum()

    logger.info("=" * 50)
    logger.info("数据生成完成")
    logger.info(f"文件: {args.output}")
    logger.info(f"总标本数: {n_specimens}")
    logger.info(f"溶血风险标本数: {hemolysis_specimens} ({hemolysis_specimens/n_specimens*100:.1f}%)")
    logger.info(f"正常标本数: {n_specimens - hemolysis_specimens}")
    logger.info("=" * 50)

    return 0


def handle_analyze(args: argparse.Namespace) -> int:
    """
    处理 analyze 子命令：对已有数据执行 FFT+SPC+预测

    支持单文件或文件夹批量分析模式

    Args:
        args: 解析后的命令行参数

    Returns:
        退出码 (0=成功)
    """
    logger.info("=" * 50)
    logger.info("开始分析振动数据")
    logger.info(f"输入路径: {args.input}")
    logger.info(f"输出目录: {args.output_dir}")
    if os.path.isdir(args.input):
        logger.info("检测到文件夹输入，启用批量分析模式")
    logger.info("=" * 50)

    # 创建输出目录
    os.makedirs(args.output_dir, exist_ok=True)

    # 确定要分析的CSV文件列表
    if os.path.isdir(args.input):
        csv_files = []
        if args.recursive:
            for root, _, files in os.walk(args.input):
                csv_files.extend([
                    os.path.join(root, f) for f in files
                    if f.lower().endswith('.csv')
                ])
        else:
            csv_files = [
                os.path.join(args.input, f)
                for f in os.listdir(args.input)
                if f.lower().endswith('.csv')
            ]
        csv_files.sort()
        logger.info(f"找到 {len(csv_files)} 个CSV文件待分析")

        if not csv_files:
            logger.error(f"在文件夹 {args.input} 中未找到CSV文件")
            return 1
    else:
        csv_files = [args.input]

    # 批量分析：收集所有标本数据
    all_dataframes = []
    all_specimen_ids = []
    all_true_labels = {}

    logger.info("加载数据...")
    for csv_file in csv_files:
        logger.info(f"  加载: {csv_file}")
        try:
            df = simple_load_data(csv_file)
            all_dataframes.append(df)
            specimen_ids = df['specimen_id'].unique()
            all_specimen_ids.extend(specimen_ids)
            for spec_id in specimen_ids:
                spec_df = df[df['specimen_id'] == spec_id]
                if not spec_df.empty:
                    all_true_labels[spec_id] = spec_df['hemolysis_label'].iloc[0]
        except Exception as e:
            logger.warning(f"  加载失败 {csv_file}: {e}")

    if not all_dataframes:
        logger.error("没有成功加载任何数据")
        return 1

    # 合并所有数据
    combined_df = pd.concat(all_dataframes, ignore_index=True)
    combined_df = combined_df.reset_index(drop=True)
    specimen_ids = combined_df['specimen_id'].unique()
    logger.info(f"总共加载了 {len(specimen_ids)} 个标本的数据")

    # 初始化引擎
    fft_engine = FFTEngine(
        sampling_rate=args.sampling_rate,
        window_size=args.fft_window_size,
        overlap=args.fft_overlap
    )
    spc_engine = SPCEngine(window_size=args.spc_window_size)
    predictor = HemolysisPredictor()

    # 分析结果存储
    analysis_results = {
        'specimen_ids': list(specimen_ids),
        'risk_scores': {},
        'spc_results': {},
        'spectrum_features': {},
        'drift_events': {},
        'true_labels': all_true_labels,
        'attributions': {},
        'dataframe': combined_df
    }

    # 收集所有标本的频谱特征用于训练
    all_spectral_features = []
    all_labels = []

    logger.info("开始 FFT 和 SPC 分析...")
    for spec_id in specimen_ids:
        spec_df = combined_df[combined_df['specimen_id'] == spec_id].copy()
        if spec_df.empty:
            continue

        # 获取真实标签
        true_label = spec_df['hemolysis_label'].iloc[0]
        analysis_results['true_labels'][spec_id] = true_label

        # 提取时序信号
        time_series = spec_df['amplitude'].values

        # FFT 分析
        spectral_features = fft_engine.process_stream(time_series)
        analysis_results['spectrum_features'][spec_id] = spectral_features.to_dict('records')

        # SPC 分析
        spc_data = spc_engine.process(spectral_features, 'dominant_frequency')
        spc_dict = [dp.__dict__ for dp in spc_data]
        analysis_results['spc_results'][spec_id] = spc_dict

        # 收集漂移事件
        drift_events = spc_engine.get_drift_events()
        analysis_results['drift_events'][spec_id] = drift_events

        # 准备训练数据
        if len(spectral_features) > 0:
            spec_agg = {
                'dominant_frequency_mean': spectral_features['dominant_frequency'].mean(),
                'dominant_frequency_max': spectral_features['dominant_frequency'].max(),
                'dominant_frequency_min': spectral_features['dominant_frequency'].min(),
                'spectral_centroid_mean': spectral_features['spectral_centroid'].mean(),
                'spectral_centroid_max': spectral_features['spectral_centroid'].max(),
                'spectral_entropy_mean': spectral_features['spectral_entropy'].mean(),
                'spectral_entropy_max': spectral_features['spectral_entropy'].max(),
                'low_freq_ratio_mean': spectral_features['low_freq_ratio'].mean(),
                'mid_freq_ratio_mean': spectral_features['mid_freq_ratio'].mean(),
                'high_freq_ratio_mean': spectral_features['high_freq_ratio'].mean(),
                'magnitude_max_mean': spectral_features['magnitude_max'].mean(),
                'magnitude_max_max': spectral_features['magnitude_max'].max(),
                'magnitude_mean_mean': spectral_features['magnitude_mean'].mean(),
            }
            all_spectral_features.append(spec_agg)
            all_labels.append(true_label)

    logger.info(f"分析了 {len(specimen_ids)} 个标本")

    # 训练或加载模型
    if args.model_path and os.path.exists(args.model_path):
        logger.info(f"加载预训练模型: {args.model_path}")
        predictor.load_model(args.model_path)
    else:
        logger.info("训练预测模型...")
        if len(all_spectral_features) > 0:
            X = pd.DataFrame(all_spectral_features)
            y = np.array(all_labels)
            predictor.fit(X, y)

            # 保存模型
            model_path = os.path.join(args.output_dir, 'hemolysis_model.pkl')
            predictor.save_model(model_path)
            logger.info(f"模型已保存: {model_path}")
        else:
            logger.warning("没有足够的训练数据，跳过模型训练")
            return 1

    # 计算并保存特征重要性（用于HTML报告展示）
    if len(all_spectral_features) > 0 and len(all_labels) > 0:
        X_for_importance = pd.DataFrame(all_spectral_features)
        y_for_importance = np.array(all_labels)
        try:
            feature_importance = predictor.get_permutation_importance(X_for_importance, y_for_importance, n_repeats=10, random_state=42)
            analysis_results['feature_importance'] = feature_importance
            logger.info(f"特征重要性已计算并保存（{len(feature_importance)}个特征）")
        except Exception as e:
            logger.warning(f"特征重要性计算失败: {e}")
            # 回退到系数重要性
            analysis_results['feature_importance'] = predictor.get_feature_importance()

    # 预测
    logger.info("开始溶血预测...")
    for i, spec_id in enumerate(specimen_ids):
        spec_df = combined_df[combined_df['specimen_id'] == spec_id].copy()
        if spec_df.empty:
            continue

        time_series = spec_df['amplitude'].values
        spectral_features = fft_engine.process_stream(time_series)
        spc_engine.process(spectral_features, 'dominant_frequency')
        drift_events = spc_engine.get_drift_events()

        # 构建特征
        if len(spectral_features) > 0:
            features = predictor.build_features(spectral_features, drift_events)
            prob = predictor.predict_proba(features)[0][1]
            analysis_results['risk_scores'][spec_id] = prob

            # 归因分析
            attribution = predictor.attribution_analysis(features)
            analysis_results['attributions'][spec_id] = attribution

            logger.info(f"  {spec_id}: 溶血概率={prob:.2%}")

    # 保存分析结果（完整版，含生成卡片所需的全部数据）
    results_path = os.path.join(args.output_dir, 'analysis_results.json')
    serializable_results = {
        'specimen_ids': analysis_results['specimen_ids'],
        'risk_scores': {k: float(v) for k, v in analysis_results['risk_scores'].items()},
        'true_labels': analysis_results['true_labels'],
        'spc_results': analysis_results.get('spc_results', {}),
        'spectrum_features': analysis_results.get('spectrum_features', {}),
        'attributions': analysis_results.get('attributions', {}),
        'drift_events': analysis_results.get('drift_events', {}),
        'feature_importance': {k: float(v) for k, v in analysis_results.get('feature_importance', {}).items()},
    }
    with open(results_path, 'w', encoding='utf-8') as f:
        json.dump(serializable_results, f, ensure_ascii=False, indent=2)
    logger.info(f"分析结果已保存: {results_path}")

    # 生成摘要统计
    risk_scores = list(analysis_results['risk_scores'].values())
    if risk_scores:
        summary = {
            'total_specimens': len(specimen_ids),
            'high_risk_count': sum(1 for p in risk_scores if p >= 0.5),
            'medium_risk_count': sum(1 for p in risk_scores if 0.3 <= p < 0.5),
            'low_risk_count': sum(1 for p in risk_scores if p < 0.3),
            'mean_risk': sum(risk_scores) / len(risk_scores),
            'max_risk': max(risk_scores),
            'min_risk': min(risk_scores)
        }
        analysis_results['summary'] = summary

        # 生成高风险标本清单
        high_risk_specimens = []
        for spec_id, prob in analysis_results['risk_scores'].items():
            if prob >= 0.5:
                drift_count = len(analysis_results.get('drift_events', {}).get(spec_id, []))
                true_label = analysis_results.get('true_labels', {}).get(spec_id, None)
                high_risk_specimens.append({
                    'specimen_id': spec_id,
                    'probability': float(prob),
                    'drift_count': drift_count,
                    'true_label': true_label
                })
        # 按概率降序排列
        high_risk_specimens.sort(key=lambda x: x['probability'], reverse=True)

        # 保存汇总报告
        summary_path = os.path.join(args.output_dir, 'batch_summary.json')
        batch_summary = {
            'summary': summary,
            'high_risk_specimens': high_risk_specimens,
            'input_files': csv_files if len(csv_files) > 1 else None,
            'total_files': len(csv_files)
        }
        with open(summary_path, 'w', encoding='utf-8') as f:
            json.dump(batch_summary, f, ensure_ascii=False, indent=2)
        logger.info(f"汇总报告已保存: {summary_path}")

        # 生成批量汇总HTML报告
        batch_summary_html_path = os.path.join(args.output_dir, 'batch_summary_report.html')
        generate_batch_summary_report(batch_summary, batch_summary_html_path)
        logger.info(f"批量汇总HTML报告已生成: {batch_summary_html_path}")

        logger.info("=" * 50)
        logger.info("分析完成 - 批量分析摘要统计")
        logger.info(f"总标本数: {summary['total_specimens']}")
        logger.info(f"高风险 (≥0.5): {summary['high_risk_count']}")
        logger.info(f"中风险 (0.3-0.5): {summary['medium_risk_count']}")
        logger.info(f"低风险 (<0.3): {summary['low_risk_count']}")
        logger.info(f"平均溶血概率: {summary['mean_risk']:.2%}")
        if len(csv_files) > 1:
            logger.info(f"分析文件数: {len(csv_files)}")
        logger.info("=" * 50)

    return 0


def handle_report(args: argparse.Namespace) -> int:
    """
    处理 report 子命令：生成HTML报告

    Args:
        args: 解析后的命令行参数

    Returns:
        退出码 (0=成功)
    """
    logger.info("=" * 50)
    logger.info("开始生成HTML报告")
    logger.info(f"输入: {args.input}")
    logger.info(f"输出: {args.output}")
    logger.info("=" * 50)

    # 加载分析结果
    if os.path.isdir(args.input):
        results_file = os.path.join(args.input, 'analysis_results.json')
    else:
        results_file = args.input

    if not os.path.exists(results_file):
        logger.error(f"分析结果文件不存在: {results_file}")
        return 1

    with open(results_file, 'r', encoding='utf-8') as f:
        analysis_results = json.load(f)

    # 生成报告
    output_path = generate_html_report(
        analysis_results=analysis_results,
        output_path=args.output
    )

    logger.info("=" * 50)
    logger.info(f"HTML报告已生成: {output_path}")
    logger.info("=" * 50)

    # 生成标本级别摘要报告卡
    if args.cards or args.standalone:
        specimen_ids = analysis_results.get('specimen_ids', [])
        risk_scores = analysis_results.get('risk_scores', {})
        spc_results = analysis_results.get('spc_results', {})
        spectrum_features = analysis_results.get('spectrum_features', {})
        attributions = analysis_results.get('attributions', {})
        drift_events = analysis_results.get('drift_events', {})
        true_labels = analysis_results.get('true_labels', {})

        logger.info("")
        logger.info(f"开始生成标本级别摘要报告...")

        cards_dir = args.cards_dir
        os.makedirs(cards_dir, exist_ok=True)

        card_paths = []
        for spec_id in specimen_ids:
            specimen_data = {
                'specimen_id': spec_id,
                'probability': risk_scores.get(spec_id, 0),
                'spc_data': spc_results.get(spec_id, []),
                'spectrum_features': spectrum_features.get(spec_id, []),
                'attribution': attributions.get(spec_id, {}),
                'drift_events': drift_events.get(spec_id, []),
                'true_label': true_labels.get(spec_id),
                'dataframe': None,  # 卡片不需要原始DataFrame
            }

            if args.standalone:
                # 生成独立完整报告页面
                standalone_path = os.path.join(cards_dir, f'{spec_id}_report.html')
                generate_standalone_specimen_report(specimen_data, standalone_path)
                logger.info(f"  [独立报告] {spec_id} -> {standalone_path}")
            else:
                # 生成HTML片段卡片
                card_path = generate_specimen_card(specimen_data, cards_dir)
                card_paths.append(card_path)
                logger.info(f"  [卡片] {spec_id} -> {card_path}")

        if args.cards and card_paths:
            logger.info(f"已生成 {len(card_paths)} 个标本卡片到: {cards_dir}")

        if args.standalone:
            logger.info(f"已生成 {len(specimen_ids)} 个独立报告页面到: {cards_dir}")

    return 0


def handle_demo_realtime(args: argparse.Namespace) -> int:
    """
    处理 demo 子命令的实时告警模式：使用传感器模拟器增量执行 FFT+SPC

    Args:
        args: 解析后的命令行参数

    Returns:
        退出码 (0=成功)
    """
    from src.simulator import SpecimenSimulator
    import time

    logger.info("=" * 60)
    logger.info("检验标本物流振动频谱溶血预测系统 - 实时告警模式")
    logger.info("=" * 60)
    logger.info(f"告警阈值: {args.alert_threshold:.0%}")
    logger.info("")

    # 初始化引擎
    fft_engine = FFTEngine(sampling_rate=1000.0, window_size=32, overlap=0.5)
    spc_engine = SPCEngine(window_size=20)
    predictor = HemolysisPredictor()

    # 先训练一个基础模型（使用少量合成数据）
    logger.info("[准备] 训练基础预测模型...")
    train_df = generate_vibration_data(
        n_specimens=20,
        sampling_rate=1000.0,
        duration=10.0,
        abnormal_ratio=0.5,
        random_seed=999,
        output_path=None
    )

    all_features = []
    all_labels = []
    train_specimen_ids = train_df['specimen_id'].unique()
    for spec_id in train_specimen_ids:
        spec_df = train_df[train_df['specimen_id'] == spec_id].copy()
        if spec_df.empty:
            continue
        time_series = spec_df['amplitude'].values
        spectral_features = fft_engine.process_stream(time_series)
        spc_engine.process(spectral_features, 'dominant_frequency')
        drift_events = spc_engine.get_drift_events()
        if len(spectral_features) > 0:
            features = predictor.build_features(spectral_features, drift_events)
            if not features.empty:
                all_features.append(features)
                all_labels.append(spec_df['hemolysis_label'].iloc[0])

    if all_features:
        X_train = pd.concat(all_features, ignore_index=True)
        y_train = np.array(all_labels)
        predictor.fit(X_train, y_train)
        logger.info(f"      模型训练完成，样本数: {len(y_train)}")

    # 确保 logs 目录存在（alerts.log 需要）
    logs_dir = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        'logs'
    )
    os.makedirs(logs_dir, exist_ok=True)

    # 开始实时模拟
    logger.info("")
    logger.info("[实时监控] 启动传感器模拟器...")
    logger.info("-" * 60)

    # 创建模拟器：先正常，后注入异常
    simulator = SpecimenSimulator(
        sampling_rate=1000.0,
        duration=5.0,  # 5秒正常数据
        normal_amplitude=0.5,
        normal_frequency=50.0,
        random_seed=42
    )
    simulator.start()

    specimen_id = "REALTIME_001"
    chunk_size = 128  # 每次读取128点
    all_features = []
    total_chunks = 0
    alert_count = 0

    # 实时分析循环
    while not simulator.is_finished():
        # 读取数据块
        t, signal = simulator.read_chunk(chunk_size)

        if len(signal) == 0:
            break

        # 增量FFT分析
        if len(signal) >= 32:  # 至少32点才能做FFT
            spectral_features = fft_engine.process_stream(signal)
            if len(spectral_features) > 0:
                # 收集特征用于SPC
                for _, row in spectral_features.iterrows():
                    all_features.append(row.to_dict())

        total_chunks += 1

        # 当收集到足够特征时，执行SPC和预测
        if len(all_features) >= 20:
            features_df = pd.DataFrame(all_features[-100:])  # 保留最近100个窗口
            spc_engine.process(features_df, 'dominant_frequency')
            drift_events = spc_engine.get_drift_events()

            if len(features_df) > 0:
                features = predictor.build_features(features_df, drift_events)
                if not features.empty:
                    prob = predictor.predict_proba(features)[0][1]

                    # 实时告警
                    if prob >= args.alert_threshold:
                        attribution = predictor.attribution_analysis(features)
                        drift_count = len(drift_events)
                        _output_realtime_alert(
                            specimen_id=specimen_id,
                            probability=prob,
                            threshold=args.alert_threshold,
                            spc_drift_count=drift_count,
                            attribution=attribution
                        )
                        alert_count += 1

        # 模拟实时采集间隔
        time.sleep(0.05)

    # 注入异常事件后继续
    logger.info("")
    logger.info("[异常注入] 模拟设备松动 + 转弯冲击...")
    logger.info("-" * 60)

    # 继续模拟，注入异常
    simulator2 = SpecimenSimulator(
        sampling_rate=1000.0,
        duration=3.0,
        normal_amplitude=0.5,
        normal_frequency=50.0,
        random_seed=456
    )
    simulator2.inject_anomaly('equipment_loose', duration=1.5, amplitude_multiplier=1.8)
    simulator2.inject_anomaly('spike', duration=0.3, amplitude_multiplier=3.0)
    simulator2.start()

    specimen_id = "REALTIME_002"
    all_features = []
    total_chunks = 0

    while not simulator2.is_finished():
        t, signal = simulator2.read_chunk(chunk_size)

        if len(signal) == 0:
            break

        if len(signal) >= 32:
            spectral_features = fft_engine.process_stream(signal)
            if len(spectral_features) > 0:
                for _, row in spectral_features.iterrows():
                    all_features.append(row.to_dict())

        total_chunks += 1

        if len(all_features) >= 20:
            features_df = pd.DataFrame(all_features[-100:])
            spc_engine.process(features_df, 'dominant_frequency')
            drift_events = spc_engine.get_drift_events()

            if len(features_df) > 0:
                features = predictor.build_features(features_df, drift_events)
                if not features.empty:
                    prob = predictor.predict_proba(features)[0][1]

                    if prob >= args.alert_threshold:
                        attribution = predictor.attribution_analysis(features)
                        drift_count = len(drift_events)
                        _output_realtime_alert(
                            specimen_id=specimen_id,
                            probability=prob,
                            threshold=args.alert_threshold,
                            spc_drift_count=drift_count,
                            attribution=attribution
                        )
                        alert_count += 1

        time.sleep(0.05)

    logger.info("")
    logger.info("=" * 60)
    logger.info("实时告警模式完成")
    logger.info(f"总处理 chunks: {total_chunks}")
    logger.info(f"触发告警次数: {alert_count}")
    logger.info(f"告警日志: {logs_dir}/alerts.log")
    logger.info("=" * 60)

    return 0


def handle_demo(args: argparse.Namespace) -> int:
    """
    处理 demo 子命令：一键运行完整演示流程

    Args:
        args: 解析后的命令行参数

    Returns:
        退出码 (0=成功)
    """
    # 如果启用了实时告警模式，调用实时处理函数
    if args.realtime:
        return handle_demo_realtime(args)

    logger.info("=" * 60)
    logger.info("检验标本物流振动频谱溶血预测系统 - DEMO 模式")
    logger.info("=" * 60)

    # 确保输出目录存在
    os.makedirs(args.output_dir, exist_ok=True)

    # 步骤1: 生成正常标本数据
    logger.info("")
    logger.info("[1/5] 生成正常标本数据...")
    normal_df = generate_vibration_data(
        n_specimens=args.n_specimens,
        sampling_rate=1000.0,
        duration=10.0,
        abnormal_ratio=0.0,  # 正常数据
        random_seed=42,
        output_path=args.normal_output
    )
    normal_hemolysis = normal_df.groupby('specimen_id')['hemolysis_label'].first().sum()
    logger.info(f"      生成 {args.n_specimens} 条正常标本数据")
    logger.info(f"      溶血标本数: {normal_hemolysis}")

    # 步骤2: 生成高风险标本数据
    logger.info("")
    logger.info("[2/5] 生成高风险标本数据...")
    risky_df = generate_vibration_data(
        n_specimens=args.n_specimens,
        sampling_rate=1000.0,
        duration=10.0,
        abnormal_ratio=1.0,  # 全部异常
        random_seed=123,
        output_path=args.risky_output
    )
    risky_hemolysis = risky_df.groupby('specimen_id')['hemolysis_label'].first().sum()
    logger.info(f"      生成 {args.n_specimens} 条高风险标本数据")
    logger.info(f"      溶血标本数: {risky_hemolysis}")

    # 步骤3: 合并数据并分析
    logger.info("")
    logger.info("[3/5] 执行 FFT + SPC 分析...")

    # 加载两个数据集
    from src.data_loader import load_data
    normal_df = simple_load_data(args.normal_output)
    risky_df = simple_load_data(args.risky_output)

    # 为risky数据添加ID偏移，避免与normal数据ID重叠
    n_normal = normal_df['specimen_id'].nunique()
    risky_df['specimen_id'] = risky_df['specimen_id'].apply(
        lambda x: x.replace(f"SPEC_", f"RISK_")
    )

    combined_df = pd.concat([normal_df, risky_df], ignore_index=True)

    specimen_ids = combined_df['specimen_id'].unique()
    logger.info(f"      总标本数: {len(specimen_ids)}")

    # 初始化引擎 (注意: 数据每标本约100点，需用小窗口)
    fft_engine = FFTEngine(sampling_rate=1000.0, window_size=32, overlap=0.5)
    spc_engine = SPCEngine(window_size=20)
    predictor = HemolysisPredictor()

    # 收集特征和标签
    all_features = []
    all_labels = []
    analysis_results = {
        'specimen_ids': list(specimen_ids),
        'risk_scores': {},
        'spc_results': {},
        'spectrum_features': {},
        'drift_events': {},
        'true_labels': {},
        'attributions': {},
        'dataframe': combined_df
    }

    for spec_id in specimen_ids:
        spec_df = combined_df[combined_df['specimen_id'] == spec_id].copy()
        if spec_df.empty:
            continue

        true_label = spec_df['hemolysis_label'].iloc[0]
        analysis_results['true_labels'][spec_id] = true_label
        time_series = spec_df['amplitude'].values

        # FFT
        spectral_features = fft_engine.process_stream(time_series)
        analysis_results['spectrum_features'][spec_id] = spectral_features.to_dict('records')

        # SPC
        spc_data = spc_engine.process(spectral_features, 'dominant_frequency')
        spc_dict = [dp.__dict__ for dp in spc_data]
        analysis_results['spc_results'][spec_id] = spc_dict
        drift_events = spc_engine.get_drift_events()
        analysis_results['drift_events'][spec_id] = drift_events

        # 特征 (使用与预测一致的build_features方法)
        if len(spectral_features) > 0:
            features = predictor.build_features(spectral_features, drift_events)
            if not features.empty:
                all_features.append(features)
                all_labels.append(true_label)

    # 步骤4: 训练模型并预测
    logger.info("")
    logger.info("[4/5] 训练溶血预测模型...")

    X = pd.concat(all_features, ignore_index=True) if all_features else pd.DataFrame()
    y = np.array(all_labels)
    predictor.fit(X, y)

    # 评估模型
    metrics = predictor.evaluate(X, y)
    logger.info(f"      AUC: {metrics['AUC']:.3f}")
    logger.info(f"      准确率: {metrics['accuracy']:.3f}")
    logger.info(f"      召回率: {metrics['recall']:.3f}")

    # 计算 Permutation Importance 并输出
    try:
        perm_importance = predictor.get_permutation_importance(X, y, n_repeats=10, random_state=42)
        if perm_importance:
            sorted_importance = sorted(perm_importance.items(), key=lambda x: x[1], reverse=True)
            logger.info("")
            logger.info("      特征重要性排序 (Permutation Importance):")
            for name, imp in sorted_importance[:10]:
                # 简化特征名显示
                short_name = name.replace('_mean', '').replace('_max', '').replace('_min', '')[:30]
                logger.info(f"        {short_name}: {imp:.4f}")
    except Exception as e:
        logger.warning(f"      Permutation Importance 计算失败: {e}")

    # 预测
    for i, spec_id in enumerate(specimen_ids):
        spec_df = combined_df[combined_df['specimen_id'] == spec_id]
        time_series = spec_df['amplitude'].values
        spectral_features = fft_engine.process_stream(time_series)
        spc_engine.process(spectral_features, 'dominant_frequency')
        drift_events = spc_engine.get_drift_events()

        if len(spectral_features) > 0:
            features = predictor.build_features(spectral_features, drift_events)
            prob = predictor.predict_proba(features)[0][1]
            analysis_results['risk_scores'][spec_id] = prob

            # 归因分析
            attribution = predictor.attribution_analysis(features)
            analysis_results['attributions'][spec_id] = attribution

            # 实时告警
            if args.realtime and prob >= args.alert_threshold:
                drift_count = len(drift_events)
                _output_realtime_alert(
                    specimen_id=spec_id,
                    probability=prob,
                    threshold=args.alert_threshold,
                    spc_drift_count=drift_count,
                    attribution=attribution
                )

    # 保存模型
    model_path = os.path.join(args.output_dir, 'hemolysis_model.pkl')
    predictor.save_model(model_path)

    # 步骤5: 生成HTML报告
    logger.info("")
    logger.info("[5/5] 生成HTML可视化报告...")

    risk_scores = list(analysis_results['risk_scores'].values())
    summary = {
        'total_specimens': len(specimen_ids),
        'high_risk_count': sum(1 for p in risk_scores if p >= 0.5),
        'medium_risk_count': sum(1 for p in risk_scores if 0.3 <= p < 0.5),
        'low_risk_count': sum(1 for p in risk_scores if p < 0.3),
        'mean_risk': sum(risk_scores) / len(risk_scores) if risk_scores else 0
    }
    analysis_results['summary'] = summary

    report_path = os.path.join(args.output_dir, 'demo_report.html')
    generate_html_report(analysis_results, output_path=report_path)

    logger.info("")
    logger.info("=" * 60)
    logger.info("DEMO 完成!")
    logger.info("=" * 60)
    logger.info(f"正常标本数据: {args.normal_output}")
    logger.info(f"高风险标本数据: {args.risky_output}")
    logger.info(f"预训练模型: {model_path}")
    logger.info(f"HTML报告: {report_path}")
    logger.info("")
    logger.info("摘要统计:")
    logger.info(f"  总标本数: {summary['total_specimens']}")
    logger.info(f"  高风险 (≥0.5): {summary['high_risk_count']}")
    logger.info(f"  中风险 (0.3-0.5): {summary['medium_risk_count']}")
    logger.info(f"  低风险 (<0.3): {summary['low_risk_count']}")
    logger.info(f"  平均溶血概率: {summary['mean_risk']:.2%}")
    logger.info("=" * 60)

    return 0


def main() -> int:
    """
    CLI主入口

    Returns:
        退出码
    """
    parser = create_parser()
    args = parser.parse_args()

    # 如果没有子命令，显示帮助
    if args.command is None:
        parser.print_help()
        return 0

    # 设置日志级别
    log_level = logging.DEBUG if args.verbose else getattr(logging, args.log_level.upper(), logging.INFO)

    # 设置日志
    setup_logging(args.log_file, log_level)

    logger.info(f"检验标本物流振动频谱溶血预测系统 v1.0")
    logger.info(f"命令: {args.command}")

    try:
        # 根据子命令调用对应处理函数
        if args.command == 'generate':
            return handle_generate(args)
        elif args.command == 'analyze':
            return handle_analyze(args)
        elif args.command == 'report':
            return handle_report(args)
        elif args.command == 'demo':
            return handle_demo(args)
        else:
            logger.error(f"未知命令: {args.command}")
            return 1
    except Exception as e:
        logger.exception(f"执行出错: {e}")
        return 1


if __name__ == '__main__':
    sys.exit(main())