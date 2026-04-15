"""
SPC控制图检测引擎 - 基于频谱特征实现SPC X-bar/S控制图
"""

import logging
import os

# 配置模块级日志器
_logger = logging.getLogger("hemolysis.spc_engine")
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
from typing import List, Dict, Tuple, Optional
from dataclasses import dataclass


@dataclass
class SPCDataPoint:
    """SPC数据点"""
    index: int
    value: float
    x_bar: Optional[float] = None
    s_value: Optional[float] = None
    ucl: Optional[float] = None
    lcl: Optional[float] = None
    is_out_of_control: bool = False


class SPCEngine:
    """SPC X-bar/S 控制图引擎"""

    def __init__(
        self,
        ucl_multiplier: float = 3.0,
        window_size: int = 20,
        trend_length: int = 7
    ):
        """
        初始化SPC引擎

        Args:
            ucl_multiplier: UCL/LCL倍数（默认3σ）
            window_size: 滑动窗口大小
            trend_length: 连续趋势检测长度（默认连续7点）
        """
        self.ucl_multiplier = ucl_multiplier
        self.window_size = window_size
        self.trend_length = trend_length
        self.center_line = None
        self.ucl = None
        self.lcl = None
        self._history: List[float] = []
        self._drift_events: List[Dict] = []
        self._in_control_indices: List[int] = []

    def compute_x_bar(self, window: np.ndarray) -> float:
        """
        计算X-bar（窗口均值）

        Args:
            window: 数据窗口

        Returns:
            均值
        """
        if len(window) == 0:
            return 0.0
        return float(np.mean(window))

    def compute_s_chart(self, window: np.ndarray) -> float:
        """
        计算S图标准差

        Args:
            window: 数据窗口

        Returns:
            标准差
        """
        if len(window) <= 1:
            return 0.0
        return float(np.std(window, ddof=1))  # 使用样本标准差

    def compute_control_limits(self, data: np.ndarray) -> Tuple[float, float, float]:
        """
        计算均值中心线和UCL/LCL控制限

        Args:
            data: 历史数据

        Returns:
            (center_line, ucl, lcl)
        """
        if len(data) == 0:
            return 0.0, 0.0, 0.0

        center_line = float(np.mean(data))
        std_dev = float(np.std(data, ddof=1)) if len(data) > 1 else 0.0

        ucl = center_line + self.ucl_multiplier * std_dev
        lcl = center_line - self.ucl_multiplier * std_dev

        return center_line, ucl, lcl

    def detect_out_of_control(self, value: float) -> bool:
        """
        检测是否超出控制限

        Args:
            value: 当前值

        Returns:
            是否超限
        """
        if self.ucl is None or self.lcl is None:
            return False
        return value > self.ucl or value < self.lcl

    def detect_trend(self, values: List[float]) -> bool:
        """
        检测连续趋势（单调递增或递减）

        Args:
            values: 历史值列表

        Returns:
            是否存在趋势（连续7点递增或递减）
        """
        if len(values) < self.trend_length:
            return False

        # 检查最近 trend_length 个点
        recent = values[-self.trend_length:]

        # 递增趋势
        is_increasing = all(recent[i] < recent[i+1] for i in range(len(recent)-1))

        # 递减趋势
        is_decreasing = all(recent[i] > recent[i+1] for i in range(len(recent)-1))

        return is_increasing or is_decreasing

    def process(self, features: pd.DataFrame, feature_name: str = 'dominant_frequency') -> List[SPCDataPoint]:
        """
        处理频谱特征时间序列，检测漂移事件

        Args:
            features: 频谱特征DataFrame
            feature_name: 待分析的列名

        Returns:
            SPCDataPoint列表，含漂移标签
        """
        _logger.info(
            "SPC控制图分析开始: 特征列=%s, 数据点数=%d, 窗口大小=%d, UCL倍数=%.1f",
            feature_name, len(features), self.window_size, self.ucl_multiplier
        )

        if feature_name not in features.columns:
            _logger.error("SPC分析失败: 特征列 '%s' 不存在", feature_name)
            raise ValueError(f"特征列 '{feature_name}' 不存在于数据中")

        values = features[feature_name].values
        n = len(values)

        if n == 0:
            _logger.warning("SPC分析: 输入数据为空")
            return []

        # 初始化：使用初始窗口计算控制限
        if n >= self.window_size:
            initial_window = values[:self.window_size]
        else:
            initial_window = values

        self.center_line, self.ucl, self.lcl = self.compute_control_limits(initial_window)
        _logger.debug(
            "SPC初始控制限: center_line=%.4f, ucl=%.4f, lcl=%.4f",
            self.center_line, self.ucl, self.lcl
        )

        # 处理每个数据点
        results: List[SPCDataPoint] = []
        all_values: List[float] = list(initial_window)
        self._drift_events = []  # 清空之前的事件
        self._in_control_indices = []  # 清空之前的索引

        for i, value in enumerate(values):
            # 动态更新控制限（使用滑动窗口）
            if i >= self.window_size:
                window_start = i - self.window_size
                window = values[window_start:i]
                self.center_line, self.ucl, self.lcl = self.compute_control_limits(window)

            is_out_of_control = self.detect_out_of_control(value)
            all_values.append(value)

            # 记录控制限内的点
            if not is_out_of_control:
                self._in_control_indices.append(i)

            data_point = SPCDataPoint(
                index=i,
                value=float(value),
                x_bar=self.center_line,
                s_value=self.compute_s_chart(np.array(all_values[-self.window_size:])) if len(all_values) >= 2 else 0.0,
                ucl=self.ucl,
                lcl=self.lcl,
                is_out_of_control=is_out_of_control
            )
            results.append(data_point)

            # 检测漂移事件
            if is_out_of_control:
                drift_magnitude = 0.0
                if self.ucl is not None and self.lcl is not None:
                    center = (self.ucl + self.lcl) / 2
                    drift_magnitude = abs(value - center)
                self._drift_events.append({
                    'index': i,
                    'value': float(value),
                    'drift_magnitude': drift_magnitude,
                    'type': 'out_of_control'
                })
                _logger.debug(
                    "SPC漂移事件[超限]: index=%d, value=%.4f, drift_magnitude=%.4f",
                    i, value, drift_magnitude
                )
            elif len(all_values) >= self.trend_length and self.detect_trend(all_values):
                drift_magnitude = 0.0
                if self.ucl is not None and self.lcl is not None:
                    center = (self.ucl + self.lcl) / 2
                    drift_magnitude = abs(value - center)
                self._drift_events.append({
                    'index': i,
                    'value': float(value),
                    'drift_magnitude': drift_magnitude,
                    'type': 'trend'
                })
                _logger.debug(
                    "SPC漂移事件[趋势]: index=%d, value=%.4f, drift_magnitude=%.4f",
                    i, value, drift_magnitude
                )

        n_ooc = sum(1 for e in self._drift_events if e['type'] == 'out_of_control')
        n_trend = sum(1 for e in self._drift_events if e['type'] == 'trend')
        _logger.info(
            "SPC控制图分析完成: 总数据点=%d, 超限漂移=%d, 趋势漂移=%d, "
            "in_control_ratio=%.2f",
            n, n_ooc, n_trend,
            len(self._in_control_indices) / n if n > 0 else 0.0
        )
        return results

    def get_drift_events(self) -> List[Dict]:
        """
        获取漂移事件清单

        Returns:
            漂移事件列表，每项含 index, value, drift_magnitude
        """
        return self._drift_events.copy()

    def get_in_control_sequence(self) -> List[int]:
        """
        获取控制限内数据点索引序列

        Returns:
            控制限内的索引列表
        """
        return self._in_control_indices.copy()
