"""
振动数据生成器 - 生成模拟检验标本物流振动时序数据
"""

import logging
import os

# 配置模块级日志器
_logger = logging.getLogger("hemolysis.data_generator")
if not _logger.handlers:
    _handler = logging.FileHandler(
        os.path.join(os.path.dirname(__file__), '..', 'logs', 'analysis.log'),
        encoding='utf-8'
    )
    _handler.setLevel(logging.INFO)
    _fmt = logging.Formatter(
        '%(asctime)s [%(levelname)s] %(name)s: %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )
    _handler.setFormatter(_fmt)
    _logger.addHandler(_handler)
    _logger.setLevel(logging.INFO)

import numpy as np
import pandas as pd
from typing import Optional, Dict, Any, Tuple

# 尝试导入配置模块
try:
    from .config import load_config
    _config = None  # 延迟加载
except ImportError:
    load_config = None
    _config = None


def _get_config() -> Dict[str, Any]:
    """获取配置（延迟加载）"""
    global _config
    if _config is None:
        if load_config is not None:
            try:
                _config = load_config()
            except Exception:
                _config = _get_default_thresholds()
        else:
            _config = _get_default_thresholds()
    return _config


def _get_default_thresholds() -> Dict[str, Any]:
    """获取默认阈值（配置加载失败时使用）"""
    return {
        'hemolysis_amplitude_threshold': 1.5,
        'hemolysis_duration_threshold': 0.3,
        'hemolysis_frequency_threshold': 80.0,
        'normal_base_frequency': 50.0,
        'normal_amplitude': 0.5,
        'noise_level': 0.1,
    }


def _get_thresholds_from_config() -> Dict[str, Any]:
    """从配置获取阈值（兼容旧接口）"""
    cfg = _get_config()
    return {
        'hemolysis_amplitude_threshold': cfg.get('hemolysis_amplitude_threshold', 1.5),
        'hemolysis_duration_threshold': cfg.get('hemolysis_duration_threshold', 0.3),
        'hemolysis_frequency_threshold': cfg.get('hemolysis_frequency_threshold', 80.0),
        'normal_base_frequency': cfg.get('normal_base_frequency', 50.0),
        'normal_amplitude': cfg.get('normal_amplitude', 0.5),
        'noise_level': cfg.get('noise_level', 0.1),
    }


# 从配置获取阈值作为模块级常量（向后兼容）
_thresholds = _get_thresholds_from_config()

HEMOLYSIS_AMPLITUDE_THRESHOLD = _thresholds['hemolysis_amplitude_threshold']
HEMOLYSIS_DURATION_THRESHOLD = _thresholds['hemolysis_duration_threshold']
HEMOLYSIS_FREQUENCY_THRESHOLD = _thresholds['hemolysis_frequency_threshold']
NORMAL_BASE_FREQUENCY = _thresholds['normal_base_frequency']
NORMAL_AMPLITUDE = _thresholds['normal_amplitude']
NOISE_LEVEL = _thresholds['noise_level']


def generate_vibration_data(
    n_specimens: int = 100,
    sampling_rate: float = 1000.0,
    duration: float = 10.0,
    abnormal_ratio: float = 0.3,
    random_seed: Optional[int] = None,
    output_path: Optional[str] = None
) -> pd.DataFrame:
    """
    生成模拟振动时序数据

    Args:
        n_specimens: 标本数量
        sampling_rate: 采样率 (Hz)
        duration: 单条数据时长 (秒)
        abnormal_ratio: 异常振动比例 (0~1)
        random_seed: 随机种子
        output_path: CSV输出路径，若为None则不保存

    Returns:
        DataFrame，含 columns: timestamp, specimen_id, amplitude, frequency_components, hemolysis_label
    """
    if random_seed is not None:
        np.random.seed(random_seed)

    _logger.info(
        "开始生成振动数据: n_specimens=%d, sampling_rate=%.1f, duration=%.1f, "
        "abnormal_ratio=%.2f, random_seed=%s, output_path=%s",
        n_specimens, sampling_rate, duration, abnormal_ratio, random_seed, output_path
    )

    n_samples = int(sampling_rate * duration)
    records = []
    abnormal_count = 0

    for i in range(n_specimens):
        specimen_id = f"SPEC_{i+1:05d}"
        is_abnormal = np.random.random() < abnormal_ratio

        if is_abnormal:
            abnormal_count += 1
            # 生成异常振动
            event_type = np.random.choice(['high_amplitude', 'frequency_shift', 'combined'])
            signal_data, stats = generate_abnormal_vibration(sampling_rate, duration, event_type)
            hemolysis_label = determine_hemolysis_label(
                amplitude=stats['max_amplitude'],
                duration=stats['abnormal_duration'],
                frequency_anomaly=stats['frequency_anomaly']
            )
            _logger.debug(
                "specimen_id=%s, event_type=%s, max_amplitude=%.3f, "
                "abnormal_duration=%.3f, hemolysis_label=%d",
                specimen_id, event_type, stats['max_amplitude'],
                stats['abnormal_duration'], hemolysis_label
            )
        else:
            # 生成正常振动
            signal_data, stats = generate_normal_vibration(sampling_rate, duration)
            hemolysis_label = 0

        # 构建频率成分描述
        freq_components = f"{stats['dominant_freq']:.1f}Hz"

        # 每隔一定间隔采样记录（避免数据量过大）
        step = max(1, n_samples // 100)  # 每条标本保留100个数据点
        for j in range(0, n_samples, step):
            timestamp_ms = j / sampling_rate * 1000  # 毫秒
            records.append({
                'timestamp': timestamp_ms,
                'specimen_id': specimen_id,
                'amplitude': signal_data[j],
                'frequency_components': freq_components,
                'hemolysis_label': hemolysis_label
            })

    df = pd.DataFrame(records)

    hemolysis_count = int(df['hemolysis_label'].sum())
    _logger.info(
        "振动数据生成完成: 总记录数=%d, 异常标本数=%d, 溶血标本数=%d, "
        "hemolysis_ratio=%.2f",
        len(df), abnormal_count, hemolysis_count,
        hemolysis_count / n_specimens if n_specimens > 0 else 0.0
    )

    if output_path is not None:
        os.makedirs(os.path.dirname(output_path) if os.path.dirname(output_path) else '.', exist_ok=True)
        df.to_csv(output_path, index=False)
        _logger.info("数据已保存至: %s", output_path)

    return df


def generate_normal_vibration(
    sampling_rate: float,
    duration: float,
    noise_level: float = NOISE_LEVEL
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """
    生成正常振动信号（固定频率+小幅随机噪声）

    Args:
        sampling_rate: 采样率 (Hz)
        duration: 时长 (秒)
        noise_level: 噪声水平

    Returns:
        (信号数组, 统计信息字典)
    """
    n_samples = int(sampling_rate * duration)
    t = np.linspace(0, duration, n_samples)

    # 正常传送带振动：固定频率 + 小幅随机噪声
    signal = NORMAL_AMPLITUDE * np.sin(2 * np.pi * NORMAL_BASE_FREQUENCY * t)
    noise = np.random.normal(0, noise_level, n_samples)
    signal = signal + noise

    # 防止过载
    signal = np.clip(signal, -3.0, 3.0)

    stats = {
        'dominant_freq': NORMAL_BASE_FREQUENCY,
        'mean_amplitude': np.mean(np.abs(signal)),
        'max_amplitude': np.max(np.abs(signal)),
        'spectral_centroid': NORMAL_BASE_FREQUENCY,
        'abnormal_duration': 0.0,
        'frequency_anomaly': False
    }

    return signal, stats


def generate_abnormal_vibration(
    sampling_rate: float,
    duration: float,
    event_type: str = 'high_amplitude'
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """
    注入异常振动事件（振幅突增、频率跳变等）

    Args:
        sampling_rate: 采样率 (Hz)
        duration: 时长 (秒)
        event_type: 异常类型 ('high_amplitude', 'frequency_shift', 'combined')

    Returns:
        (信号数组, 统计信息字典)
    """
    n_samples = int(sampling_rate * duration)
    t = np.linspace(0, duration, n_samples)

    # 正常基准信号
    base_signal = NORMAL_AMPLITUDE * np.sin(2 * np.pi * NORMAL_BASE_FREQUENCY * t)
    noise = np.random.normal(0, NOISE_LEVEL, n_samples)

    # 异常事件参数
    abnormal_start = int(n_samples * 0.3)  # 异常从30%处开始
    abnormal_end = int(n_samples * 0.8)    # 异常持续到80%
    abnormal_duration = (abnormal_end - abnormal_start) / sampling_rate

    signal = base_signal.copy()

    if event_type == 'high_amplitude':
        # 振幅突增：高转速、传送带打滑等
        abnormal_amplitude = np.random.uniform(1.8, 2.5)
        abnormal_freq = NORMAL_BASE_FREQUENCY
        signal[abnormal_start:abnormal_end] = (
            abnormal_amplitude * np.sin(2 * np.pi * abnormal_freq * t[abnormal_start:abnormal_end])
        )

    elif event_type == 'frequency_shift':
        # 频率跳变：设备松动、共振等
        abnormal_amplitude = NORMAL_AMPLITUDE
        abnormal_freq = np.random.uniform(90.0, 150.0)  # 高频异常
        signal[abnormal_start:abnormal_end] = (
            abnormal_amplitude * np.sin(2 * np.pi * abnormal_freq * t[abnormal_start:abnormal_end])
        )

    else:  # 'combined'
        # 组合异常：振幅和频率都异常
        abnormal_amplitude = np.random.uniform(2.0, 3.0)
        abnormal_freq = np.random.uniform(100.0, 180.0)
        signal[abnormal_start:abnormal_end] = (
            abnormal_amplitude * np.sin(2 * np.pi * abnormal_freq * t[abnormal_start:abnormal_end])
        )

    # 添加噪声
    signal = signal + noise

    # 防止过载
    signal = np.clip(signal, -3.5, 3.5)

    stats = {
        'dominant_freq': abnormal_freq if event_type != 'high_amplitude' else NORMAL_BASE_FREQUENCY,
        'mean_amplitude': np.mean(np.abs(signal)),
        'max_amplitude': np.max(np.abs(signal)),
        'spectral_centroid': abnormal_freq,
        'abnormal_duration': abnormal_duration,
        'frequency_anomaly': event_type in ('frequency_shift', 'combined'),
        'event_type': event_type
    }

    return signal, stats


def determine_hemolysis_label(
    amplitude: float,
    duration: float,
    frequency_anomaly: bool
) -> int:
    """
    根据振幅阈值+持续时间+频率异常确定溶血标签

    溶血判定规则（确定性规则）：
    1. 振幅超过阈值 AND 持续时间超过阈值 -> 溶血
    2. 频率异常（>80Hz）AND 持续时间超过阈值 -> 溶血
    3. 振幅和频率都异常 -> 溶血

    Args:
        amplitude: 最大振幅值 (g)
        duration: 异常持续时间 (秒)
        frequency_anomaly: 是否频率异常

    Returns:
        1 表示溶血风险，0 表示正常
    """
    config = _get_config()

    # 从配置获取阈值
    amplitude_threshold = config.get('hemolysis_amplitude_threshold', 1.5)
    duration_threshold = config.get('hemolysis_duration_threshold', 0.3)

    # 振幅超标
    amplitude_exceed = amplitude > amplitude_threshold
    # 持续时间超标
    duration_exceed = duration > duration_threshold
    # 频率异常
    freq_exceed = frequency_anomaly

    # 溶血判定
    if amplitude_exceed and duration_exceed:
        return 1
    if freq_exceed and duration_exceed:
        return 1
    if amplitude_exceed and freq_exceed:
        return 1

    return 0


def export_to_csv(df: pd.DataFrame, output_path: str) -> None:
    """
    导出数据到CSV文件

    Args:
        df: 包含振动数据的 DataFrame
        output_path: 输出文件路径
    """
    os.makedirs(os.path.dirname(output_path) if os.path.dirname(output_path) else '.', exist_ok=True)
    df.to_csv(output_path, index=False)


if __name__ == '__main__':
    # 演示：生成10条测试数据
    df = generate_vibration_data(
        n_specimens=10,
        sampling_rate=1000.0,
        duration=5.0,
        abnormal_ratio=0.3,
        random_seed=42,
        output_path='data/test_vibration.csv'
    )
    print(f"生成了 {len(df)} 条记录")
    print(f"溶血标本数: {df['hemolysis_label'].sum()}")
    print(df.head())
