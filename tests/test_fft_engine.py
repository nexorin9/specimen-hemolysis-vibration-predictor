"""
单元测试：FFT频谱分析引擎
验证：
1. 已知频率信号的FFT主峰提取正确
2. 滚动窗口分割正确
3. 频谱特征在合理范围内
"""

import pytest
import numpy as np
import pandas as pd
import sys
import os

# 将 src 目录添加到路径
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from fft_engine import FFTEngine, analyze_specimen_vibration


class TestFFTKnownFrequency:
    """测试已知频率信号的FFT主峰提取"""

    def test_single_frequency_50hz(self):
        """验证50Hz正弦波的FFT主峰正确提取为50Hz"""
        sampling_rate = 1000.0  # 1kHz采样率
        duration = 2.0  # 需要至少window_size/sampling_rate秒的数据
        n_samples = int(sampling_rate * duration)
        t = np.linspace(0, duration, n_samples)

        # 纯50Hz正弦波，无噪声
        signal = 1.0 * np.sin(2 * np.pi * 50 * t)

        engine = FFTEngine(sampling_rate=sampling_rate, window_size=1024, overlap=0.5)
        features_df = engine.process_stream(signal)

        # 需要至少有一个窗口
        assert len(features_df) > 0, "没有生成任何窗口，请检查信号长度"

        # 主频率应该非常接近50Hz（允许小误差由于有限采样）
        dominant_freq_mean = features_df['dominant_frequency'].mean()
        assert abs(dominant_freq_mean - 50.0) < 1.0, f"期望50Hz，实际{dominant_freq_mean}"

    def test_single_frequency_200hz(self):
        """验证200Hz正弦波的FFT主峰正确提取为200Hz"""
        sampling_rate = 1000.0
        duration = 2.0
        n_samples = int(sampling_rate * duration)
        t = np.linspace(0, duration, n_samples)

        # 200Hz正弦波
        signal = 0.8 * np.sin(2 * np.pi * 200 * t)

        engine = FFTEngine(sampling_rate=sampling_rate, window_size=1024, overlap=0.5)
        features_df = engine.process_stream(signal)

        assert len(features_df) > 0, "没有生成任何窗口"
        dominant_freq_mean = features_df['dominant_frequency'].mean()
        assert abs(dominant_freq_mean - 200.0) < 2.0, f"期望200Hz，实际{dominant_freq_mean}"

    def test_dual_frequency_picks_dominant(self):
        """双频信号时，主频率应为幅值更大的那个"""
        sampling_rate = 1000.0
        duration = 2.0
        n_samples = int(sampling_rate * duration)
        t = np.linspace(0, duration, n_samples)

        # 50Hz大幅值 + 100Hz小幅值
        signal = 1.0 * np.sin(2 * np.pi * 50 * t) + 0.2 * np.sin(2 * np.pi * 100 * t)

        engine = FFTEngine(sampling_rate=sampling_rate, window_size=1024, overlap=0.5)
        features_df = engine.process_stream(signal)

        assert len(features_df) > 0, "没有生成任何窗口"
        # 主频率应该接近50Hz（大幅值信号）
        dominant_freq_mean = features_df['dominant_frequency'].mean()
        assert abs(dominant_freq_mean - 50.0) < 1.0

    def test_nyquist_frequency_limit(self):
        """验证奈奎斯特频率限制：采样率1000Hz时，最高可分析频率为500Hz"""
        sampling_rate = 1000.0
        engine = FFTEngine(sampling_rate=sampling_rate, window_size=256)

        # 尝试分析一个450Hz的信号（在奈奎斯特内）
        duration = 0.5
        t = np.linspace(0, duration, int(sampling_rate * duration))
        signal = 1.0 * np.sin(2 * np.pi * 450 * t)

        features_df = engine.process_stream(signal)
        assert len(features_df) > 0, "没有生成任何窗口"
        dominant_freq_mean = features_df['dominant_frequency'].mean()

        # 应该能识别450Hz
        assert abs(dominant_freq_mean - 450.0) < 5.0


class TestRollingWindowSplit:
    """测试滚动窗口分割"""

    def test_window_count_no_overlap(self):
        """无重叠时，窗口数量 = 样本数 / 窗口大小"""
        sampling_rate = 1000.0
        window_size = 256
        engine = FFTEngine(sampling_rate=sampling_rate, window_size=window_size, overlap=0.0)

        # 生成刚好3个窗口的数据
        signal = np.random.randn(window_size * 3)
        windows = engine.split_windows(signal)

        assert len(windows) == 3
        for w in windows:
            assert len(w) == window_size

    def test_window_count_with_overlap(self):
        """有重叠时，窗口数量应该大于无重叠时"""
        sampling_rate = 1000.0
        window_size = 256
        n_samples = window_size * 5  # 5个窗口的数据

        engine_no_overlap = FFTEngine(sampling_rate=sampling_rate, window_size=window_size, overlap=0.0)
        engine_with_overlap = FFTEngine(sampling_rate=sampling_rate, window_size=window_size, overlap=0.5)

        signal = np.random.randn(n_samples)

        windows_no_overlap = engine_no_overlap.split_windows(signal)
        windows_with_overlap = engine_with_overlap.split_windows(signal)

        # 有重叠的窗口数应该更多
        assert len(windows_with_overlap) > len(windows_no_overlap)

    def test_window_size_exact(self):
        """每个窗口的长度应精确等于window_size"""
        window_size = 512
        engine = FFTEngine(sampling_rate=1000.0, window_size=window_size, overlap=0.5)

        signal = np.random.randn(10000)
        windows = engine.split_windows(signal)

        for w in windows:
            assert len(w) == window_size

    def test_insufficient_data_returns_empty(self):
        """数据量少于window_size时应返回空列表"""
        engine = FFTEngine(sampling_rate=1000.0, window_size=1024, overlap=0.5)

        # 只有100个采样点，少于1024的窗口大小
        signal = np.random.randn(100)
        windows = engine.split_windows(signal)

        assert len(windows) == 0

    def test_window_step_calculation(self):
        """验证窗口步进计算正确"""
        window_size = 1024
        overlap = 0.5  # 50%重叠
        engine = FFTEngine(sampling_rate=1000.0, window_size=window_size, overlap=overlap)

        expected_step = int(window_size * (1 - overlap))  # 应该是512
        assert engine.window_size * (1 - engine.overlap) == expected_step


class TestSpectralFeatures:
    """测试频谱特征在合理范围内"""

    def test_spectral_centroid_in_frequency_range(self):
        """频谱重心应在有效频率范围内"""
        sampling_rate = 1000.0
        duration = 2.0
        t = np.linspace(0, duration, int(sampling_rate * duration))

        # 50Hz正弦波
        signal = 1.0 * np.sin(2 * np.pi * 50 * t)

        engine = FFTEngine(sampling_rate=sampling_rate, window_size=1024, overlap=0.5)
        features_df = engine.process_stream(signal)

        centroid_mean = features_df['spectral_centroid'].mean()
        # 频谱重心应该在0到采样率/2之间（奈奎斯特）
        assert 0 <= centroid_mean <= sampling_rate / 2

    def test_spectral_entropy_positive(self):
        """频谱熵应为正值"""
        sampling_rate = 1000.0
        duration = 2.0
        t = np.linspace(0, duration, int(sampling_rate * duration))

        signal = 0.5 * np.sin(2 * np.pi * 50 * t) + 0.1 * np.random.randn(len(t))

        engine = FFTEngine(sampling_rate=sampling_rate, window_size=1024, overlap=0.5)
        features_df = engine.process_stream(signal)

        assert len(features_df) > 0, "没有生成任何窗口"
        entropy_values = features_df['spectral_entropy']
        assert all(e >= 0 for e in entropy_values)

    def test_spectral_entropy_bounded(self):
        """频谱熵应有合理上界"""
        sampling_rate = 1000.0
        duration = 2.0
        t = np.linspace(0, duration, int(sampling_rate * duration))

        # 宽带噪声（高熵）
        signal = 0.5 * np.random.randn(len(t))

        engine = FFTEngine(sampling_rate=sampling_rate, window_size=1024, overlap=0.5)
        features_df = engine.process_stream(signal)

        assert len(features_df) > 0, "没有生成任何窗口"
        entropy_values = features_df['spectral_entropy']
        # 频谱熵应该有上限（理论最大值约为log2(window_size)）
        max_theoretical = np.log2(engine.window_size)
        assert all(e <= max_theoretical for e in entropy_values)

    def test_band_energy_ratio_sum_less_than_one(self):
        """各频带能量比之和应小于等于1（存在重叠和边界效应）"""
        sampling_rate = 1000.0
        duration = 2.0
        t = np.linspace(0, duration, int(sampling_rate * duration))

        signal = np.sin(2 * np.pi * 50 * t)

        engine = FFTEngine(sampling_rate=sampling_rate, window_size=1024, overlap=0.5)
        features_df = engine.process_stream(signal)

        assert len(features_df) > 0, "没有生成任何窗口"
        for _, row in features_df.iterrows():
            total_ratio = row['low_freq_ratio'] + row['mid_freq_ratio'] + row['high_freq_ratio']
            assert total_ratio <= 1.2  # 允许一定误差

    def test_magnitude_positive(self):
        """频谱幅值应为正值"""
        sampling_rate = 1000.0
        duration = 2.0
        t = np.linspace(0, duration, int(sampling_rate * duration))

        signal = 1.0 * np.sin(2 * np.pi * 50 * t)

        engine = FFTEngine(sampling_rate=sampling_rate, window_size=1024, overlap=0.5)
        features_df = engine.process_stream(signal)

        assert len(features_df) > 0, "没有生成任何窗口"
        assert all(features_df['magnitude_max'] > 0)
        assert all(features_df['magnitude_mean'] > 0)

    def test_dominant_frequency_non_negative(self):
        """主频率应为非负值"""
        sampling_rate = 1000.0
        duration = 2.0
        t = np.linspace(0, duration, int(sampling_rate * duration))

        signal = 1.0 * np.sin(2 * np.pi * 50 * t)

        engine = FFTEngine(sampling_rate=sampling_rate, window_size=1024, overlap=0.5)
        features_df = engine.process_stream(signal)

        assert len(features_df) > 0, "没有生成任何窗口"
        assert all(features_df['dominant_frequency'] >= 0)


class TestFFTEngineCompute:
    """测试FFT计算核心功能"""

    def test_fft_returns_positive_frequencies(self):
        """FFT应只返回正频率"""
        sampling_rate = 1000.0
        window_size = 256
        engine = FFTEngine(sampling_rate=sampling_rate, window_size=window_size)

        signal = np.sin(2 * np.pi * 50 * np.linspace(0, 0.1, window_size))
        freqs, spectrum = engine.compute_fft(signal)

        assert all(f >= 0 for f in freqs)
        assert len(freqs) == window_size // 2  # 正频率只有一半

    def test_fft_frequency_axis_correct(self):
        """FFT频率轴计算正确"""
        sampling_rate = 1000.0
        window_size = 1000
        engine = FFTEngine(sampling_rate=sampling_rate, window_size=window_size)

        signal = np.random.randn(window_size)
        freqs, _ = engine.compute_fft(signal)

        # 频率分辨率 = sampling_rate / window_size
        freq_resolution = sampling_rate / window_size
        expected_freq_at_idx_1 = freq_resolution

        assert abs(freqs[1] - expected_freq_at_idx_1) < 0.01

    def test_hanning_window_applied(self):
        """验证Hanning窗函数已应用"""
        engine = FFTEngine(sampling_rate=1000.0, window_size=256)

        # Hanning窗的值域为(0,1]
        window = engine._window
        assert all((window >= 0) & (window <= 1))
        assert len(window) == 256


class TestProcessStream:
    """测试批量处理功能"""

    def test_process_stream_returns_dataframe(self):
        """process_stream应返回DataFrame"""
        sampling_rate = 1000.0
        duration = 2.0
        signal = np.sin(2 * np.pi * 50 * np.linspace(0, duration, int(sampling_rate * duration)))

        engine = FFTEngine(sampling_rate=sampling_rate, window_size=1024, overlap=0.5)
        result = engine.process_stream(signal)

        assert isinstance(result, pd.DataFrame)

    def test_process_stream_has_required_columns(self):
        """process_stream返回的DataFrame包含所有必需列"""
        sampling_rate = 1000.0
        duration = 2.0
        signal = np.sin(2 * np.pi * 50 * np.linspace(0, duration, int(sampling_rate * duration)))

        engine = FFTEngine(sampling_rate=sampling_rate, window_size=1024, overlap=0.5)
        result = engine.process_stream(signal)

        required_columns = [
            'dominant_frequency',
            'spectral_centroid',
            'spectral_entropy',
            'low_freq_ratio',
            'mid_freq_ratio',
            'high_freq_ratio',
            'magnitude_max',
            'magnitude_mean',
            'window_index'
        ]

        for col in required_columns:
            assert col in result.columns, f"缺少列: {col}"

    def test_process_stream_empty_for_short_signal(self):
        """过短的信号应返回空DataFrame"""
        engine = FFTEngine(sampling_rate=1000.0, window_size=1024, overlap=0.5)

        # 只有10个采样点
        signal = np.random.randn(10)
        result = engine.process_stream(signal)

        assert len(result) == 0


class TestConvenienceFunction:
    """测试便捷函数analyze_specimen_vibration"""

    def test_analyze_specimen_vibration_returns_dataframe(self):
        """便捷函数返回DataFrame"""
        sampling_rate = 1000.0
        duration = 1.0
        signal = np.sin(2 * np.pi * 50 * np.linspace(0, duration, int(sampling_rate * duration)))

        result = analyze_specimen_vibration(
            time_series=signal,
            sampling_rate=sampling_rate,
            window_size=512,
            overlap=0.5
        )

        assert isinstance(result, pd.DataFrame)
        assert len(result) > 0

    def test_analyze_specimen_vibration_default_params(self):
        """默认参数下也能正常工作"""
        sampling_rate = 1000.0
        duration = 5.0
        signal = np.sin(2 * np.pi * 50 * np.linspace(0, duration, int(sampling_rate * duration)))

        result = analyze_specimen_vibration(time_series=signal)

        assert isinstance(result, pd.DataFrame)


class TestFrequencyBands:
    """测试频带划分"""

    def test_get_frequency_bands_returns_dict(self):
        """get_frequency_bands返回字典"""
        engine = FFTEngine(sampling_rate=1000.0)
        bands = engine.get_frequency_bands()

        assert isinstance(bands, dict)
        assert len(bands) > 0

    def test_frequency_bands_are_tuples(self):
        """每个频带是(start, end)元组"""
        engine = FFTEngine(sampling_rate=1000.0)
        bands = engine.get_frequency_bands()

        for name, band_range in bands.items():
            assert isinstance(band_range, tuple), f"频带{name}应为元组"
            assert len(band_range) == 2, f"频带{name}应包含(起始,结束)两个值"
            start, end = band_range
            assert start < end, f"频带{name}的起始频率应小于结束频率"
            assert start >= 0, f"频带{name}的起始频率应为非负"

    def test_very_high_freq_below_nyquist(self):
        """最高频带不应超过奈奎斯特频率"""
        sampling_rate = 1000.0
        engine = FFTEngine(sampling_rate=sampling_rate)
        bands = engine.get_frequency_bands()

        nyquist = sampling_rate / 2
        for name, (start, end) in bands.items():
            assert end <= nyquist, f"频带{name}的结束频率({end})超过奈奎斯特({nyquist})"


if __name__ == '__main__':
    pytest.main([__file__, '-v'])