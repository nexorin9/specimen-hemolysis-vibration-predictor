"""
FFT频谱分析引擎 - 对振动时序数据进行FFT频域分析
"""

import logging
import os

# 配置模块级日志器
_logger = logging.getLogger("hemolysis.fft_engine")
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


class FFTEngine:
    """FFT频谱分析引擎"""

    def __init__(
        self,
        sampling_rate: float = 1000.0,
        window_size: int = 1024,
        overlap: float = 0.5
    ):
        """
        初始化FFT引擎

        Args:
            sampling_rate: 采样率 (Hz)
            window_size: FFT窗口大小（点数）
            overlap: 窗口重叠率 (0~1)
        """
        self.sampling_rate = sampling_rate
        self.window_size = window_size
        self.overlap = overlap
        self._window = self._create_window()

    def _create_window(self) -> np.ndarray:
        """创建Hanning窗函数"""
        return np.hanning(self.window_size)

    def split_windows(self, signal: np.ndarray) -> List[np.ndarray]:
        """
        将时序信号分割为滚动窗口

        Args:
            signal: 时序信号数组

        Returns:
            窗口列表
        """
        n_samples = len(signal)
        step = int(self.window_size * (1 - self.overlap))

        if step <= 0:
            step = 1

        windows = []
        start = 0
        while start + self.window_size <= n_samples:
            window = signal[start:start + self.window_size]
            windows.append(window)
            start += step

        return windows

    def compute_fft(self, windowed_signal: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        对窗口信号执行FFT变换

        Args:
            windowed_signal: 加窗后的时序信号

        Returns:
            (频率轴, 复数频谱)
        """
        # 应用窗函数
        windowed = windowed_signal * self._window

        # 执行FFT
        spectrum_complex = np.fft.fft(windowed)

        # 计算频率轴
        freqs = np.fft.fftfreq(len(windowed_signal), 1.0 / self.sampling_rate)

        # 只取正频率部分
        n_positive = len(freqs) // 2
        positive_freqs = freqs[:n_positive]
        positive_spectrum = spectrum_complex[:n_positive]

        return positive_freqs, positive_spectrum

    def compute_spectral_centroid(self, spectrum: np.ndarray, freqs: np.ndarray) -> float:
        """
        计算频谱重心

        Args:
            spectrum: 复数频谱（幅度谱）
            freqs: 频率轴

        Returns:
            频谱重心 (Hz)
        """
        magnitude = np.abs(spectrum)
        if np.sum(magnitude) == 0:
            return 0.0
        centroid = np.sum(freqs * magnitude) / np.sum(magnitude)
        return float(centroid)

    def compute_spectral_entropy(self, spectrum: np.ndarray) -> float:
        """
        计算频谱熵

        Args:
            spectrum: 复数频谱（幅度谱）

        Returns:
            频谱熵
        """
        magnitude = np.abs(spectrum)
        mag_sum = np.sum(magnitude)

        if mag_sum == 0:
            return 0.0

        # 归一化得到概率分布
        p = magnitude / mag_sum
        p = p[p > 0]  # 去除零值避免log(0)

        if len(p) == 0:
            return 0.0

        entropy = -np.sum(p * np.log2(p))
        return float(entropy)

    def compute_band_energy_ratio(
        self,
        spectrum: np.ndarray,
        freqs: np.ndarray,
        low_freq: float,
        high_freq: float
    ) -> float:
        """
        计算指定频带能量占比

        Args:
            spectrum: 复数频谱（幅度谱）
            freqs: 频率轴
            low_freq: 低频阈值 (Hz)
            high_freq: 高频阈值 (Hz)

        Returns:
            频带能量占比 (0~1)
        """
        total_energy = np.sum(np.abs(spectrum) ** 2)
        if total_energy == 0:
            return 0.0

        # 找到指定频带
        mask = (freqs >= low_freq) & (freqs <= high_freq)
        band_energy = np.sum(np.abs(spectrum[mask]) ** 2)

        return float(band_energy / total_energy)

    def extract_features(self, spectrum: np.ndarray, freqs: np.ndarray) -> Dict[str, float]:
        """
        提取频域特征

        Args:
            spectrum: 复数频谱
            freqs: 频率轴

        Returns:
            特征字典，含：dominant_frequency, spectral_centroid, spectral_entropy, band_energy_ratio
        """
        magnitude = np.abs(spectrum)

        # 主频率（幅值最大的频率）
        dominant_idx = np.argmax(magnitude)
        dominant_frequency = float(freqs[dominant_idx]) if dominant_idx < len(freqs) else 0.0

        # 频谱重心
        spectral_centroid = self.compute_spectral_centroid(magnitude, freqs)

        # 频谱熵
        spectral_entropy = self.compute_spectral_entropy(magnitude)

        # 低频带能量比 (0-100Hz)
        low_freq_ratio = self.compute_band_energy_ratio(magnitude, freqs, 0.0, 100.0)

        # 中频带能量比 (100-300Hz)
        mid_freq_ratio = self.compute_band_energy_ratio(magnitude, freqs, 100.0, 300.0)

        # 高频带能量比 (>300Hz)
        high_freq_ratio = self.compute_band_energy_ratio(magnitude, freqs, 300.0, self.sampling_rate / 2)

        return {
            'dominant_frequency': dominant_frequency,
            'spectral_centroid': spectral_centroid,
            'spectral_entropy': spectral_entropy,
            'low_freq_ratio': low_freq_ratio,
            'mid_freq_ratio': mid_freq_ratio,
            'high_freq_ratio': high_freq_ratio,
            'magnitude_max': float(np.max(magnitude)),
            'magnitude_mean': float(np.mean(magnitude))
        }

    def process_stream(self, time_series: np.ndarray) -> pd.DataFrame:
        """
        批量处理时序数据，输出频谱特征向量

        Args:
            time_series: 时序数据数组

        Returns:
            DataFrame，含每段窗口的频谱特征
        """
        _logger.info(
            "FFT分析开始: 采样点数=%d, 窗口大小=%d, 重叠率=%.2f",
            len(time_series), self.window_size, self.overlap
        )

        windows = self.split_windows(time_series)

        if len(windows) == 0:
            _logger.warning("FFT分析: 无有效窗口，数据长度=%d", len(time_series))
            return pd.DataFrame()

        _logger.info("FFT分析: 分割为 %d 个窗口", len(windows))

        results = []
        for i, window in enumerate(windows):
            freqs, spectrum = self.compute_fft(window)
            features = self.extract_features(spectrum, freqs)
            features['window_index'] = i
            results.append(features)

        df = pd.DataFrame(results)
        _logger.info(
            "FFT分析完成: 输出 %d 行特征, dominant_freq_mean=%.2f, "
            "spectral_entropy_mean=%.3f",
            len(df),
            df['dominant_frequency'].mean() if len(df) > 0 else 0.0,
            df['spectral_entropy'].mean() if len(df) > 0 else 0.0
        )
        return df

    def get_frequency_bands(self) -> Dict[str, Tuple[float, float]]:
        """
        获取默认频带划分

        Returns:
            频带字典 {频带名: (起始频率, 结束频率)}
        """
        nyquist = self.sampling_rate / 2
        return {
            'very_low': (0.0, 30.0),
            'low': (30.0, 100.0),
            'mid': (100.0, 300.0),
            'high': (300.0, 450.0),
            'very_high': (450.0, nyquist)
        }


def analyze_specimen_vibration(
    time_series: np.ndarray,
    sampling_rate: float = 1000.0,
    window_size: int = 1024,
    overlap: float = 0.5
) -> pd.DataFrame:
    """
    分析单个标本振动数据的便捷函数

    Args:
        time_series: 时序振动数据
        sampling_rate: 采样率 (Hz)
        window_size: FFT窗口大小
        overlap: 窗口重叠率

    Returns:
        DataFrame，含频谱特征
    """
    engine = FFTEngine(
        sampling_rate=sampling_rate,
        window_size=window_size,
        overlap=overlap
    )
    return engine.process_stream(time_series)


if __name__ == '__main__':
    # 测试FFT引擎
    import numpy as np

    # 生成测试信号：50Hz正弦波 + 噪声
    sampling_rate = 1000.0
    duration = 2.0
    n_samples = int(sampling_rate * duration)
    t = np.linspace(0, duration, n_samples)

    # 50Hz正常振动信号
    signal = 0.5 * np.sin(2 * np.pi * 50 * t) + 0.1 * np.random.randn(n_samples)

    engine = FFTEngine(sampling_rate=sampling_rate, window_size=1024, overlap=0.5)
    features_df = engine.process_stream(signal)

    print(f"分析了 {len(features_df)} 个窗口")
    print("\n特征统计:")
    print(features_df.describe())
    print("\n主频率均值:", features_df['dominant_frequency'].mean())
    print("频谱重心均值:", features_df['spectral_centroid'].mean())
    print("频谱熵均值:", features_df['spectral_entropy'].mean())
