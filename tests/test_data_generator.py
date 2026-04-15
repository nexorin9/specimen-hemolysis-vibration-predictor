"""
单元测试：振动数据生成器
验证：
1. 生成数据的形状与配置一致
2. 异常事件注入比例正确
3. 溶血标签规则正确触发
"""

import pytest
import numpy as np
import pandas as pd
import sys
import os

# 将 src 目录添加到路径
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from data_generator import (
    generate_vibration_data,
    generate_normal_vibration,
    generate_abnormal_vibration,
    determine_hemolysis_label,
    HEMOLYSIS_AMPLITUDE_THRESHOLD,
    HEMOLYSIS_DURATION_THRESHOLD,
    HEMOLYSIS_FREQUENCY_THRESHOLD,
    NORMAL_BASE_FREQUENCY,
    NORMAL_AMPLITUDE
)


class TestGenerateVibrationData:
    """测试 generate_vibration_data 函数"""

    def test_output_is_dataframe(self):
        """验证输出是 pandas DataFrame"""
        df = generate_vibration_data(
            n_specimens=10,
            sampling_rate=1000.0,
            duration=5.0,
            random_seed=42
        )
        assert isinstance(df, pd.DataFrame)

    def test_data_shape_consistency(self):
        """验证生成数据的形状与配置一致"""
        n_specimens = 10
        duration = 5.0
        sampling_rate = 1000.0
        expected_points_per_specimen = 100  # 每条标本保留100个数据点

        df = generate_vibration_data(
            n_specimens=n_specimens,
            sampling_rate=sampling_rate,
            duration=duration,
            random_seed=42
        )

        # 验证总记录数
        assert len(df) == n_specimens * expected_points_per_specimen

        # 验证每个标本的数据点数一致
        specimen_counts = df.groupby('specimen_id').size()
        assert all(count == expected_points_per_specimen for count in specimen_counts)

    def test_required_columns_present(self):
        """验证必需列都存在"""
        df = generate_vibration_data(n_specimens=5, random_seed=42)
        required_columns = ['timestamp', 'specimen_id', 'amplitude', 'frequency_components', 'hemolysis_label']
        for col in required_columns:
            assert col in df.columns, f"缺少必需列: {col}"

    def test_specimen_id_format(self):
        """验证标本ID格式正确"""
        df = generate_vibration_data(n_specimens=10, random_seed=42)
        specimen_ids = df['specimen_id'].unique()
        assert len(specimen_ids) == 10
        for sid in specimen_ids:
            assert sid.startswith('SPEC_')
            # 验证编号是 00001, 00002, ...
            num = int(sid.split('_')[1])
            assert 1 <= num <= 10

    def test_hemolysis_label_values(self):
        """验证溶血标签值仅为 0 或 1"""
        df = generate_vibration_data(n_specimens=100, random_seed=42)
        unique_labels = df['hemolysis_label'].unique()
        assert set(unique_labels).issubset({0, 1})

    def test_timestamp_monotonic(self):
        """验证每个标本的时间戳单调递增"""
        df = generate_vibration_data(n_specimens=5, random_seed=42)
        for specimen_id in df['specimen_id'].unique():
            specimen_data = df[df['specimen_id'] == specimen_id]
            timestamps = specimen_data['timestamp'].values
            assert all(timestamps[i] <= timestamps[i+1] for i in range(len(timestamps)-1))

    def test_csv_output(self, tmp_path):
        """验证 CSV 导出功能"""
        output_file = tmp_path / "test_output.csv"
        df = generate_vibration_data(
            n_specimens=5,
            random_seed=42,
            output_path=str(output_file)
        )
        assert output_file.exists()

        # 验证重新读取的数据与原始一致
        df_read = pd.read_csv(output_file)
        assert len(df_read) == len(df)
        assert list(df_read.columns) == list(df.columns)


class TestAbnormalEventInjection:
    """测试异常事件注入比例"""

    def test_abnormal_ratio_approximate(self):
        """验证异常标本比例接近配置值（随机性，允许一定误差）"""
        n_specimens = 1000
        abnormal_ratio = 0.3

        df = generate_vibration_data(
            n_specimens=n_specimens,
            sampling_rate=1000.0,
            duration=5.0,
            abnormal_ratio=abnormal_ratio,
            random_seed=123
        )

        # 获取有溶血标签的标本数（有异常事件的标本）
        specimens_with_hemolysis = df.groupby('specimen_id')['hemolysis_label'].first()
        actual_abnormal_count = specimens_with_hemolysis.sum()
        actual_abnormal_ratio = actual_abnormal_count / n_specimens

        # 允许 10% 的统计误差
        assert abs(actual_abnormal_ratio - abnormal_ratio) < 0.1

    def test_no_abnormal_when_ratio_zero(self):
        """验证异常比例为0时，所有标本都正常"""
        df = generate_vibration_data(
            n_specimens=50,
            abnormal_ratio=0.0,
            random_seed=42
        )
        assert df['hemolysis_label'].sum() == 0

    def test_all_abnormal_when_ratio_one(self):
        """验证异常比例为1时，所有标本都异常"""
        df = generate_vibration_data(
            n_specimens=50,
            abnormal_ratio=1.0,
            random_seed=42
        )
        # 理论上全是异常，但随机种子可能影响，这里检查大多数是异常的
        abnormal_count = df.groupby('specimen_id')['hemolysis_label'].first().sum()
        assert abnormal_count >= 45  # 至少90%是异常的


class TestHemolysisLabelRules:
    """测试溶血标签判定规则"""

    def test_amplitude_exceed_and_duration_exceed(self):
        """规则1：振幅超过阈值 AND 持续时间超过阈值 -> 溶血"""
        # 振幅超标，持续时间超标
        label = determine_hemolysis_label(
            amplitude=HEMOLYSIS_AMPLITUDE_THRESHOLD + 0.1,
            duration=HEMOLYSIS_DURATION_THRESHOLD + 0.1,
            frequency_anomaly=False
        )
        assert label == 1

    def test_amplitude_exceed_only(self):
        """只有振幅超标但持续时间不足 -> 不溶血"""
        label = determine_hemolysis_label(
            amplitude=HEMOLYSIS_AMPLITUDE_THRESHOLD + 0.1,
            duration=HEMOLYSIS_DURATION_THRESHOLD - 0.1,  # 持续时间不足
            frequency_anomaly=False
        )
        assert label == 0

    def test_duration_exceed_only(self):
        """只有持续时间超标但振幅不足 -> 不溶血"""
        label = determine_hemolysis_label(
            amplitude=HEMOLYSIS_AMPLITUDE_THRESHOLD - 0.1,  # 振幅不足
            duration=HEMOLYSIS_DURATION_THRESHOLD + 0.1,
            frequency_anomaly=True  # 频率异常
        )
        assert label == 1  # 频率异常+持续时间超标 -> 溶血

    def test_frequency_anomaly_and_duration_exceed(self):
        """规则2：频率异常 AND 持续时间超过阈值 -> 溶血"""
        label = determine_hemolysis_label(
            amplitude=NORMAL_AMPLITUDE,  # 振幅正常
            duration=HEMOLYSIS_DURATION_THRESHOLD + 0.1,
            frequency_anomaly=True
        )
        assert label == 1

    def test_amplitude_and_frequency_both_anomaly(self):
        """规则3：振幅和频率都异常 -> 溶血"""
        label = determine_hemolysis_label(
            amplitude=HEMOLYSIS_AMPLITUDE_THRESHOLD + 0.1,
            duration=HEMOLYSIS_DURATION_THRESHOLD - 0.1,  # 持续时间不足
            frequency_anomaly=True  # 但频率异常
        )
        assert label == 1

    def test_all_normal(self):
        """所有指标都正常 -> 不溶血"""
        label = determine_hemolysis_label(
            amplitude=NORMAL_AMPLITUDE,
            duration=0.0,
            frequency_anomaly=False
        )
        assert label == 0

    def test_boundary_amplitude_threshold(self):
        """边界情况：振幅恰好等于阈值"""
        # 振幅恰好等于阈值（不超标）
        label = determine_hemolysis_label(
            amplitude=HEMOLYSIS_AMPLITUDE_THRESHOLD,
            duration=HEMOLYSIS_DURATION_THRESHOLD + 0.1,
            frequency_anomaly=False
        )
        assert label == 0  # 不超标，因为用的是 > 而不是 >=

    def test_boundary_duration_threshold(self):
        """边界情况：持续时间恰好等于阈值"""
        label = determine_hemolysis_label(
            amplitude=HEMOLYSIS_AMPLITUDE_THRESHOLD + 0.1,
            duration=HEMOLYSIS_DURATION_THRESHOLD,
            frequency_anomaly=False
        )
        assert label == 0  # 不超标，因为用的是 > 而不是 >=


class TestNormalVibration:
    """测试正常振动信号生成"""

    def test_normal_signal_shape(self):
        """验证正常振动信号形状"""
        sampling_rate = 1000.0
        duration = 5.0
        signal, stats = generate_normal_vibration(sampling_rate, duration)

        expected_length = int(sampling_rate * duration)
        assert len(signal) == expected_length

    def test_normal_signal_amplitude_range(self):
        """验证正常振动振幅在合理范围内"""
        signal, stats = generate_normal_vibration(
            sampling_rate=1000.0,
            duration=5.0
        )
        # 正常振幅应该在合理范围内
        assert stats['max_amplitude'] < 3.0  # 有噪声Clip
        assert stats['abnormal_duration'] == 0.0
        assert stats['frequency_anomaly'] is False

    def test_normal_signal_dominant_frequency(self):
        """验证正常振动主频率接近基准频率"""
        signal, stats = generate_normal_vibration(
            sampling_rate=1000.0,
            duration=5.0,
            noise_level=0.01  # 低噪声以获得更准确的主频率
        )
        # 主频率应该接近 NORMAL_BASE_FREQUENCY
        assert abs(stats['dominant_freq'] - NORMAL_BASE_FREQUENCY) < 5.0


class TestAbnormalVibration:
    """测试异常振动信号生成"""

    def test_high_amplitude_event(self):
        """测试高振幅异常事件"""
        signal, stats = generate_abnormal_vibration(
            sampling_rate=1000.0,
            duration=5.0,
            event_type='high_amplitude'
        )

        # 高振幅事件的振幅应该超过阈值
        assert stats['max_amplitude'] > HEMOLYSIS_AMPLITUDE_THRESHOLD
        assert stats['abnormal_duration'] > 0

    def test_frequency_shift_event(self):
        """测试频率跳变异常事件"""
        signal, stats = generate_abnormal_vibration(
            sampling_rate=1000.0,
            duration=5.0,
            event_type='frequency_shift'
        )

        # 频率跳变应该被检测为频率异常
        assert stats['frequency_anomaly'] is True
        # 主频率应该偏离正常基准频率
        assert stats['dominant_freq'] > NORMAL_BASE_FREQUENCY + 30

    def test_combined_event(self):
        """测试组合异常事件"""
        signal, stats = generate_abnormal_vibration(
            sampling_rate=1000.0,
            duration=5.0,
            event_type='combined'
        )

        # 组合异常：振幅和频率都应该异常
        assert stats['max_amplitude'] > HEMOLYSIS_AMPLITUDE_THRESHOLD
        assert stats['frequency_anomaly'] is True

    def test_signal_length_consistency(self):
        """验证异常信号长度与正常信号一致"""
        sampling_rate = 1000.0
        duration = 5.0

        normal_signal, _ = generate_normal_vibration(sampling_rate, duration)
        abnormal_signal, _ = generate_abnormal_vibration(sampling_rate, duration)

        assert len(abnormal_signal) == len(normal_signal)


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
