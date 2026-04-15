"""
配置加载模块 - 从config.yaml加载系统参数
"""

import yaml
from typing import Dict, Any, Optional
import os


# 全局配置缓存
_config_cache: Optional[Dict[str, Any]] = None


def load_config(config_path: Optional[str] = None) -> Dict[str, Any]:
    """
    加载配置文件

    Args:
        config_path: 配置文件路径，若为None则使用默认路径

    Returns:
        配置字典

    Raises:
        FileNotFoundError: 配置文件不存在
        yaml.YAMLError: YAML格式错误
    """
    global _config_cache

    if config_path is None:
        # 默认路径：项目根目录的 config.yaml
        config_path = os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            'config.yaml'
        )

    if not os.path.exists(config_path):
        # 配置文件不存在时返回默认配置
        return get_default_config()

    try:
        with open(config_path, 'r', encoding='utf-8') as f:
            config = yaml.safe_load(f)
    except yaml.YAMLError as e:
        raise yaml.YAMLError(f"配置文件格式错误: {e}")

    if config is None:
        return get_default_config()

    # 验证配置
    validated_config = validate_config(config)

    # 合并默认配置
    default_config = get_default_config()
    _config_cache = merge_config(default_config, validated_config)

    return _config_cache


def get_config() -> Dict[str, Any]:
    """
    获取已加载的配置（用于需要全局访问配置的场景）

    Returns:
        配置字典
    """
    global _config_cache
    if _config_cache is None:
        _config_cache = load_config()
    return _config_cache


def get_default_config() -> Dict[str, Any]:
    """
    获取默认配置

    Returns:
        默认配置字典
    """
    return {
        # 振动数据生成参数
        'sampling_rate': 1000.0,
        'duration': 10.0,
        'abnormal_ratio': 0.3,
        'hemolysis_amplitude_threshold': 2.5,
        'hemolysis_duration_threshold': 3.0,

        # FFT参数
        'fft_window_size': 1024,
        'fft_overlap': 0.5,
        'fft_low_freq_band': 0.0,
        'fft_high_freq_band': 500.0,

        # SPC参数
        'ucl_multiplier': 3.0,
        'spc_window_size': 20,
        'spc_trend_length': 7,

        # 预测参数
        'prediction_threshold': 0.5,

        # 输出参数
        'output_dir': 'output',
        'log_dir': 'logs',
        'data_dir': 'data',
    }


def validate_config(config: Dict[str, Any]) -> Dict[str, Any]:
    """
    验证配置合法性

    Args:
        config: 配置字典

    Returns:
        验证通过后的配置字典

    Raises:
        ValueError: 配置值不合法
    """
    validated = {}

    # 验证 data_generation 配置
    if 'data_generation' in config:
        dg = config['data_generation']
        validated['data_generation'] = {
            'sampling_rate': float(dg.get('sampling_rate', 1000.0)),
            'duration': float(dg.get('duration', 10.0)),
            'normal_amplitude': float(dg.get('normal_amplitude', 0.5)),
            'abnormal_amplitude_threshold': float(dg.get('abnormal_amplitude_threshold', 2.0)),
            'hemolysis_duration_threshold': float(dg.get('hemolysis_duration_threshold', 3.0)),
        }

    # 验证 fft 配置
    if 'fft' in config:
        fft = config['fft']
        validated['fft'] = {
            'window_size': int(fft.get('window_size', 256)),
            'overlap_ratio': float(fft.get('overlap_ratio', 0.5)),
            'frequency_bands': fft.get('frequency_bands', {
                'low': [0, 10],
                'mid': [10, 50],
                'high': [50, 200]
            }),
        }

    # 验证 spc 配置
    if 'spc' in config:
        spc = config['spc']
        validated['spc'] = {
            'control_limit_sigma': float(spc.get('control_limit_sigma', 3.0)),
            'trend_length': int(spc.get('trend_length', 7)),
            'window_size': int(spc.get('window_size', 20)),
        }

    # 验证 prediction 配置
    if 'prediction' in config:
        pred = config['prediction']
        validated['prediction'] = {
            'probability_threshold': float(pred.get('probability_threshold', 0.6)),
            'model_type': str(pred.get('model_type', 'logistic_regression')),
        }

    # 验证 report 配置
    if 'report' in config:
        rep = config['report']
        validated['report'] = {
            'output_dir': str(rep.get('output_dir', 'output')),
            'template': str(rep.get('template', 'templates/report.html')),
        }

    # 验证 logging 配置
    if 'logging' in config:
        log = config['logging']
        validated['logging'] = {
            'level': str(log.get('level', 'INFO')),
            'file': str(log.get('file', 'logs/analysis.log')),
        }

    return validated


def merge_config(base_config: Dict[str, Any], override_config: Dict[str, Any]) -> Dict[str, Any]:
    """
    合并配置（override覆盖base）

    Args:
        base_config: 基础配置
        override_config: 覆盖配置

    Returns:
        合并后的配置
    """
    merged = base_config.copy()

    for key, value in override_config.items():
        if key in merged and isinstance(merged[key], dict) and isinstance(value, dict):
            # 递归合并嵌套字典
            merged[key] = merge_config(merged[key], value)
        else:
            merged[key] = value

    return merged
