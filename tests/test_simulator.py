"""
传感器模拟器测试 - 验证实时传感器数据回放功能
"""

import pytest
import numpy as np
import sys
import os

# 添加 src 目录到路径
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from simulator import SpecimenSimulator, AnomalyEvent
from fft_engine import FFTEngine


class TestAnomalyEvent:
    """测试异常事件类"""

    def test_anomaly_is_active(self):
        """测试异常事件激活状态判断"""
        event = AnomalyEvent(
            anomaly_type='spike',
            start_time=1.0,
            duration=2.0,
            amplitude_multiplier=2.0
        )

        # 在异常期间内
        assert event.is_active(1.5) is True
        assert event.is_active(2.0) is True
        assert event.is_active(2.99) is True

        # 不在异常期间
        assert event.is_active(0.5) is False
        assert event.is_active(3.0) is False

    def test_anomaly_end_time(self):
        """测试异常事件结束时间"""
        event = AnomalyEvent(
            anomaly_type='spike',
            start_time=1.0,
            duration=2.0
        )
        assert event.end_time == 3.0


class TestSpecimenSimulator:
    """测试检验标本传感器模拟器"""

    def test_simulator_init(self):
        """测试模拟器初始化"""
        sim = SpecimenSimulator(
            sampling_rate=1000.0,
            duration=10.0,
            normal_amplitude=0.5,
            normal_frequency=50.0,
            random_seed=42
        )

        assert sim.sampling_rate == 1000.0
        assert sim.duration == 10.0
        assert sim.normal_amplitude == 0.5
        assert sim.normal_frequency == 50.0
        assert sim._is_running is False

    def test_start_stop(self):
        """测试模拟器启动和停止"""
        sim = SpecimenSimulator(sampling_rate=1000.0, duration=1.0)

        sim.start()
        assert sim._is_running is True

        sim.stop()
        assert sim._is_running is False

    def test_pause_resume(self):
        """测试模拟器暂停和恢复"""
        sim = SpecimenSimulator(sampling_rate=1000.0, duration=1.0)

        sim.start()
        sim.pause()
        assert sim._is_paused is True

        sim.resume()
        assert sim._is_paused is False

    def test_read_chunk(self):
        """测试读取数据块"""
        sim = SpecimenSimulator(
            sampling_rate=1000.0,
            duration=1.0,
            random_seed=42
        )

        t, signal = sim.read_chunk(chunk_size=1024)

        assert len(t) == 1024
        assert len(signal) == 1024
        assert sim._time_elapsed > 0

    def test_read_chunk_auto_start(self):
        """测试未启动时自动启动"""
        sim = SpecimenSimulator(sampling_rate=1000.0, duration=1.0)

        assert sim._is_running is False
        t, signal = sim.read_chunk(chunk_size=512)
        assert sim._is_running is True

    def test_read_chunk_returns_empty_when_finished(self):
        """测试完成后返回空数组"""
        sim = SpecimenSimulator(sampling_rate=1000.0, duration=0.001)

        sim.start()
        # 读取两次，第二次应该返回空
        sim.read_chunk(chunk_size=10000)
        t, signal = sim.read_chunk(chunk_size=1024)

        assert len(t) == 0
        assert len(signal) == 0

    def test_stream_generator(self):
        """测试流式数据生成器"""
        sim = SpecimenSimulator(
            sampling_rate=1000.0,
            duration=0.1,
            random_seed=42
        )

        sim.start()
        points = list(sim.stream())

        # 应该产生约100个点 (0.1秒 * 1000Hz)
        assert len(points) >= 90  # 允许一些误差

        for point in points:
            assert len(point) == 2
            timestamp, amplitude = point
            assert isinstance(timestamp, float)
            assert isinstance(amplitude, float)

    def test_inject_anomaly(self):
        """测试注入异常事件"""
        sim = SpecimenSimulator(sampling_rate=1000.0, duration=2.0)

        sim.inject_anomaly(
            anomaly_type='spike',
            duration=0.5,
            amplitude_multiplier=3.0
        )

        assert len(sim._anomaly_events) == 1
        event = sim._anomaly_events[0]
        assert event.anomaly_type == 'spike'
        assert event.amplitude_multiplier == 3.0

    def test_inject_periodic_anomaly(self):
        """测试注入周期性异常"""
        sim = SpecimenSimulator(sampling_rate=1000.0, duration=10.0)

        sim.inject_periodic_anomaly(
            anomaly_type='spike',
            interval=1.0,
            duration=0.2,
            n_times=3
        )

        assert len(sim._anomaly_events) == 3

    def test_get_status(self):
        """测试获取模拟器状态"""
        sim = SpecimenSimulator(
            sampling_rate=1000.0,
            duration=10.0,
            random_seed=42
        )

        status = sim.get_status()

        assert 'is_running' in status
        assert 'is_paused' in status
        assert 'time_elapsed' in status
        assert 'duration' in status
        assert 'sampling_rate' in status
        assert status['duration'] == 10.0

    def test_reset(self):
        """测试重置模拟器"""
        sim = SpecimenSimulator(sampling_rate=1000.0, duration=1.0)

        sim.start()
        sim.read_chunk(chunk_size=512)
        assert sim._time_elapsed > 0

        sim.reset()
        assert sim._time_elapsed == 0.0
        assert sim._is_running is False
        assert len(sim._anomaly_events) == 0

    def test_is_finished(self):
        """测试完成状态判断"""
        sim = SpecimenSimulator(sampling_rate=1000.0, duration=0.001)

        assert sim.is_finished() is False

        sim.start()
        sim.read_chunk(chunk_size=10000)  # 读取足够数据触发完成
        assert sim.is_finished() is True

    def test_get_chunk_for_analysis(self):
        """测试获取分析用数据块"""
        sim = SpecimenSimulator(sampling_rate=1000.0, duration=1.0)

        t, signal = sim.get_chunk_for_analysis(chunk_size=512)

        assert len(t) == 512
        assert len(signal) == 512


class TestIncrementalFFTAnalysis:
    """测试增量FFT分析接口"""

    def test_get_incremental_features(self):
        """测试增量FFT特征提取"""
        sim = SpecimenSimulator(
            sampling_rate=1000.0,
            duration=2.0,
            random_seed=42
        )

        fft_engine = FFTEngine(
            sampling_rate=1000.0,
            window_size=256,
            overlap=0.5
        )

        # 启动模拟器
        sim.start()

        # 注入一个尖峰异常
        sim.inject_anomaly(
            anomaly_type='spike',
            duration=0.5,
            amplitude_multiplier=3.0
        )

        # 获取增量特征
        features = sim.get_incremental_features(fft_engine, chunk_size=512)

        # 验证返回的特征
        assert isinstance(features, dict)
        assert 'dominant_frequency' in features
        assert 'spectral_centroid' in features
        assert 'spectral_entropy' in features

    def test_incremental_features_after_completion(self):
        """测试完成后获取增量特征返回空字典"""
        sim = SpecimenSimulator(sampling_rate=1000.0, duration=0.001)
        fft_engine = FFTEngine(sampling_rate=1000.0, window_size=256)

        sim.start()
        sim.read_chunk(chunk_size=10000)  # 消耗完所有数据

        features = sim.get_incremental_features(fft_engine, chunk_size=512)
        assert features == {}

    def test_multiple_incremental_chunks(self):
        """测试连续多次增量分析"""
        sim = SpecimenSimulator(
            sampling_rate=1000.0,
            duration=5.0,
            random_seed=42
        )

        fft_engine = FFTEngine(
            sampling_rate=1000.0,
            window_size=256,
            overlap=0.5
        )

        sim.start()

        all_features = []
        for _ in range(10):
            features = sim.get_incremental_features(fft_engine, chunk_size=256)
            if features:
                all_features.append(features)

        # 应该能获取多组特征
        assert len(all_features) > 0

        # 验证时间递增
        status = sim.get_status()
        assert status['time_elapsed'] > 0


class TestRealTimeReplayIntegration:
    """测试实时回放集成功能"""

    def test_realtime_data_flow(self):
        """测试实时数据流完整流程"""
        sim = SpecimenSimulator(
            sampling_rate=1000.0,
            duration=1.0,
            normal_amplitude=0.5,
            normal_frequency=50.0,
            random_seed=42
        )

        fft_engine = FFTEngine(
            sampling_rate=1000.0,
            window_size=256,
            overlap=0.5
        )

        # 启动模拟器
        sim.start()

        # 注入异常
        sim.inject_anomaly(
            anomaly_type='spike',
            duration=0.3,
            amplitude_multiplier=2.5
        )

        # 边采集边分析
        analysis_results = []
        chunk_count = 0

        while not sim.is_finished():
            features = sim.get_incremental_features(fft_engine, chunk_size=256)
            if features:
                analysis_results.append(features)
            chunk_count += 1

            # 安全退出，防止无限循环
            if chunk_count > 100:
                break

        # 验证分析结果
        assert len(analysis_results) > 0

        # 检查是否有异常期间的特征（振幅应该更高）
        max_amplitudes = [r.get('magnitude_max', 0) for r in analysis_results]
        assert max(max_amplitudes) > 0  # 应该有某种信号

    def test_stream_interface_integration(self):
        """测试stream接口与FFT联动"""
        sim = SpecimenSimulator(
            sampling_rate=1000.0,
            duration=0.5,
            random_seed=42
        )

        sim.start()

        points_collected = 0
        for timestamp, amplitude in sim.stream():
            points_collected += 1
            if points_collected >= 500:
                break

        assert points_collected == 500


if __name__ == '__main__':
    pytest.main([__file__, '-v', '--tb=short'])
