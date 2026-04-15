"""
传感器模拟器 - 模拟实时传感器数据流
"""

import numpy as np
from typing import Iterator, Dict, Any, Optional, Tuple, List
import time


class AnomalyEvent:
    """异常事件描述"""

    def __init__(
        self,
        anomaly_type: str,
        start_time: float,
        duration: float,
        amplitude_multiplier: float = 2.0,
        frequency_multiplier: float = 1.0
    ):
        self.anomaly_type = anomaly_type
        self.start_time = start_time
        self.duration = duration
        self.amplitude_multiplier = amplitude_multiplier
        self.frequency_multiplier = frequency_multiplier
        self.end_time = start_time + duration

    def is_active(self, current_time: float) -> bool:
        """判断当前时间是否在异常期间内"""
        return self.start_time <= current_time < self.end_time

    def get_signal(
        self,
        t: np.ndarray,
        base_signal: np.ndarray,
        base_freq: float
    ) -> np.ndarray:
        """在指定时间段生成异常信号"""
        result = base_signal.copy()
        start_idx = 0
        end_idx = len(t)

        # 找到在 t 范围内的索引
        for i, ti in enumerate(t):
            if ti >= self.start_time:
                start_idx = i
                break

        for i in range(start_idx, len(t)):
            if t[i] >= self.end_time:
                end_idx = i
                break

        if start_idx < len(t):
            # 计算当前是异常事件的什么阶段
            current_time = t[start_idx]
            progress = (current_time - self.start_time) / self.duration

            if self.anomaly_type == 'spike':
                # 尖峰异常：短时大幅振幅
                result[start_idx:end_idx] *= self.amplitude_multiplier

            elif self.anomaly_type == 'frequency_shift':
                # 频率跳变
                new_freq = base_freq * self.frequency_multiplier
                result[start_idx:end_idx] = (
                    self.amplitude_multiplier *
                    np.sin(2 * np.pi * new_freq * t[start_idx:end_idx])
                )

            elif self.anomaly_type == 'equipment_loose':
                # 设备松动：中高频噪声叠加
                noise = np.random.normal(0, 0.3, end_idx - start_idx)
                result[start_idx:end_idx] = (
                    base_signal[start_idx:end_idx] * 1.2 + noise
                )

            elif self.anomaly_type == 'ramp':
                # 渐进式振幅增加
                ramp_factor = 1.0 + (self.amplitude_multiplier - 1.0) * progress
                result[start_idx:end_idx] *= ramp_factor

        return result


class SpecimenSimulator:
    """检验标本传感器模拟器"""

    # 正常振动参数默认值
    DEFAULT_NORMAL_AMPLITUDE = 0.5
    DEFAULT_NORMAL_FREQUENCY = 50.0
    DEFAULT_NOISE_LEVEL = 0.1

    def __init__(
        self,
        sampling_rate: float = 1000.0,
        duration: Optional[float] = None,
        normal_amplitude: float = 0.5,
        normal_frequency: float = 50.0,
        random_seed: Optional[int] = None
    ):
        """
        初始化传感器模拟器

        Args:
            sampling_rate: 采样率 (Hz)
            duration: 总时长（秒），若为None则无限长
            normal_amplitude: 正常振幅
            normal_frequency: 正常频率 (Hz)
            random_seed: 随机种子
        """
        self.sampling_rate = sampling_rate
        self.duration = duration
        self.normal_amplitude = normal_amplitude
        self.normal_frequency = normal_frequency
        self.noise_level = self.DEFAULT_NOISE_LEVEL
        self._rng = np.random.RandomState(random_seed)
        self._time_elapsed = 0.0
        self._is_running = False
        self._is_paused = False

        # 异常事件列表
        self._anomaly_events: List[AnomalyEvent] = []

        # 缓冲的数据（用于read_chunk）
        self._buffer_size = 0
        self._buffer_time: Optional[np.ndarray] = None
        self._buffer_signal: Optional[np.ndarray] = None

    def start(self) -> None:
        """启动模拟器"""
        self._is_running = True
        self._is_paused = False
        self._time_elapsed = 0.0

    def stop(self) -> None:
        """停止模拟器"""
        self._is_running = False

    def pause(self) -> None:
        """暂停模拟器"""
        self._is_paused = True

    def resume(self) -> None:
        """恢复模拟器"""
        self._is_paused = False

    def _generate_base_signal(self, n_samples: int, start_time: float = 0.0) -> Tuple[np.ndarray, np.ndarray]:
        """
        生成基准振动信号

        Args:
            n_samples: 样本数量
            start_time: 起始时间

        Returns:
            (时间数组, 信号数组)
        """
        t = np.linspace(start_time, start_time + n_samples / self.sampling_rate, n_samples)
        signal = self.normal_amplitude * np.sin(2 * np.pi * self.normal_frequency * t)
        noise = self._rng.normal(0, self.noise_level, n_samples)
        signal = signal + noise
        signal = np.clip(signal, -3.0, 3.0)
        return t, signal

    def _apply_anomalies(self, t: np.ndarray, signal: np.ndarray) -> np.ndarray:
        """应用所有激活的异常事件"""
        result = signal.copy()
        current_time = self._time_elapsed

        for event in self._anomaly_events:
            if event.is_active(current_time + t[-1]) or event.is_active(current_time):
                result = event.get_signal(t, result, self.normal_frequency)

        return result

    def read_chunk(self, chunk_size: int = 1024) -> Tuple[np.ndarray, np.ndarray]:
        """
        读取一小段振动数据

        Args:
            chunk_size: 每次返回的点数

        Returns:
            (时间轴数组, 振幅数组)
        """
        # 如果已完成（duration模式且时间已用完），直接返回空
        if self.duration is not None and self._time_elapsed >= self.duration:
            self._is_running = False
            return np.array([]), np.array([])

        if not self._is_running:
            self.start()

        # 生成基准信号
        t, signal = self._generate_base_signal(chunk_size, self._time_elapsed)

        # 应用异常事件
        signal = self._apply_anomalies(t, signal)

        # 更新时间
        self._time_elapsed += chunk_size / self.sampling_rate

        # 检查是否完成
        if self.duration is not None and self._time_elapsed >= self.duration:
            self._is_running = False

        return t, signal

    def stream(self) -> Iterator[Tuple[float, float]]:
        """
        生成器接口：持续产生振动数据点

        Yields:
            (timestamp, amplitude)
        """
        if not self._is_running:
            self.start()

        while self._is_running:
            if self._is_paused:
                time.sleep(0.01)
                continue

            if self.duration is not None and self._time_elapsed >= self.duration:
                break

            # 每次生成一个数据点
            t_single = np.array([self._time_elapsed])
            _, signal = self._generate_base_signal(1, self._time_elapsed)

            # 应用异常
            signal = self._apply_anomalies(t_single, signal)

            yield float(self._time_elapsed), float(signal[0])

            self._time_elapsed += 1.0 / self.sampling_rate

            if self.duration is not None and self._time_elapsed >= self.duration:
                self._is_running = False

    def inject_anomaly(
        self,
        anomaly_type: str,
        duration: float,
        amplitude_multiplier: float = 2.0,
        frequency_multiplier: float = 1.0
    ) -> None:
        """
        注入异常事件

        Args:
            anomaly_type: 异常类型 ('spike', 'frequency_shift', 'equipment_loose', 'ramp')
            duration: 持续时间 (秒)
            amplitude_multiplier: 振幅倍数
            frequency_multiplier: 频率倍数
        """
        event = AnomalyEvent(
            anomaly_type=anomaly_type,
            start_time=self._time_elapsed,
            duration=duration,
            amplitude_multiplier=amplitude_multiplier,
            frequency_multiplier=frequency_multiplier
        )
        self._anomaly_events.append(event)

    def inject_periodic_anomaly(
        self,
        anomaly_type: str,
        interval: float,
        duration: float,
        amplitude_multiplier: float = 2.0,
        n_times: int = 3
    ) -> None:
        """
        注入周期性异常事件

        Args:
            anomaly_type: 异常类型
            interval: 异常间隔 (秒)
            duration: 每次持续时间 (秒)
            amplitude_multiplier: 振幅倍数
            n_times: 重复次数
        """
        for i in range(n_times):
            event = AnomalyEvent(
                anomaly_type=anomaly_type,
                start_time=self._time_elapsed + i * interval,
                duration=duration,
                amplitude_multiplier=amplitude_multiplier
            )
            self._anomaly_events.append(event)

    def get_status(self) -> Dict[str, Any]:
        """
        获取模拟器状态

        Returns:
            状态字典
        """
        active_anomalies = []
        current_time = self._time_elapsed

        for event in self._anomaly_events:
            if event.is_active(current_time):
                active_anomalies.append({
                    'type': event.anomaly_type,
                    'remaining_time': event.end_time - current_time
                })

        return {
            'is_running': self._is_running,
            'is_paused': self._is_paused,
            'time_elapsed': self._time_elapsed,
            'duration': self.duration,
            'progress': self._time_elapsed / self.duration if self.duration else None,
            'sampling_rate': self.sampling_rate,
            'normal_amplitude': self.normal_amplitude,
            'normal_frequency': self.normal_frequency,
            'active_anomalies': active_anomalies,
            'total_anomalies': len(self._anomaly_events),
            'is_finished': self.is_finished()
        }

    def reset(self) -> None:
        """重置模拟器状态"""
        self._time_elapsed = 0.0
        self._is_running = False
        self._is_paused = False
        self._anomaly_events = []

    def is_finished(self) -> bool:
        """
        判断是否已完成（duration模式下）

        Returns:
            是否已完成
        """
        if self.duration is None:
            return not self._is_running
        return self._time_elapsed >= self.duration

    def get_chunk_for_analysis(self, chunk_size: int = 1024) -> Tuple[np.ndarray, np.ndarray]:
        """
        获取数据块用于FFT分析（与read_chunk功能相同，但语义更明确）

        Args:
            chunk_size: 每次返回的点数

        Returns:
            (时间轴数组, 振幅数组)
        """
        return self.read_chunk(chunk_size)

    def get_incremental_features(self, fft_engine, chunk_size: int = 1024) -> Dict[str, Any]:
        """
        获取增量分析特征（实时FFT分析）

        Args:
            fft_engine: FFTEngine实例
            chunk_size: 数据块大小

        Returns:
            频谱特征字典
        """
        t, signal = self.read_chunk(chunk_size)

        if len(signal) == 0:
            return {}

        features_df = fft_engine.process_stream(signal)

        if len(features_df) == 0:
            return {}

        # 返回最后窗口的特征
        last_features = features_df.iloc[-1].to_dict()
        return last_features

    def __repr__(self) -> str:
        status = self.get_status()
        return (
            f"SpecimenSimulator("
            f"sampling_rate={self.sampling_rate}, "
            f"duration={self.duration}, "
            f"is_running={status['is_running']}, "
            f"elapsed={status['time_elapsed']:.2f}s)"
        )
