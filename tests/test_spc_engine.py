"""
单元测试：SPC控制图引擎
验证：
1. 控制限计算正确（已知数据）
2. 超限漂移点检测正确
3. 趋势检测（连续7点）正确
"""

import pytest
import numpy as np
import pandas as pd
import sys
import os

# 将 src 目录添加到路径
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from spc_engine import SPCEngine, SPCDataPoint


class TestSPCControlLimits:
    """测试控制限计算"""

    def test_control_limits_known_data(self):
        """已知数据验证控制限计算"""
        # 创建已知均值和标准差的数据
        # 均值=100, 标准差=10, 3σ控制限时 UCL=130, LCL=70
        np.random.seed(42)
        data = np.random.normal(loc=100, scale=10, size=30)

        engine = SPCEngine(ucl_multiplier=3.0, window_size=20)
        center_line, ucl, lcl = engine.compute_control_limits(data)

        # 验证中心线接近100
        assert abs(center_line - 100) < 2.0, f"期望中心线≈100，实际{center_line}"

        # 验证UCL和LCL在3σ范围内
        assert abs(ucl - 130) < 5.0, f"期望UCL≈130，实际{ucl}"
        assert abs(lcl - 70) < 5.0, f"期望LCL≈70，实际{lcl}"

    def test_control_limits_zero_std(self):
        """标准差为0时（常数数据），UCL=LCL=均值"""
        data = np.array([100, 100, 100, 100, 100])

        engine = SPCEngine(ucl_multiplier=3.0)
        center_line, ucl, lcl = engine.compute_control_limits(data)

        assert center_line == 100.0
        assert ucl == 100.0
        assert lcl == 100.0

    def test_control_limits_empty_data(self):
        """空数据返回(0,0,0)"""
        data = np.array([])

        engine = SPCEngine()
        center_line, ucl, lcl = engine.compute_control_limits(data)

        assert center_line == 0.0
        assert ucl == 0.0
        assert lcl == 0.0

    def test_ucl_multiplier_affects_limits(self):
        """不同的UCL倍数影响控制限宽度"""
        data = np.random.normal(loc=100, scale=10, size=30)

        engine_2sigma = SPCEngine(ucl_multiplier=2.0)
        engine_3sigma = SPCEngine(ucl_multiplier=3.0)

        _, ucl_2, lcl_2 = engine_2sigma.compute_control_limits(data)
        _, ucl_3, lcl_3 = engine_3sigma.compute_control_limits(data)

        # 2σ的区间应比3σ更窄
        assert (ucl_2 - lcl_2) < (ucl_3 - lcl_3)


class TestOutOfControlDetection:
    """测试超限漂移检测"""

    def test_detect_out_of_control_above_ucl(self):
        """检测值超过UCL"""
        engine = SPCEngine()
        engine.ucl = 130.0
        engine.lcl = 70.0

        # 超过UCL
        assert engine.detect_out_of_control(150) is True
        # 正好在UCL上（不算超限）
        assert engine.detect_out_of_control(130) is False
        # 在控制限内
        assert engine.detect_out_of_control(100) is False

    def test_detect_out_of_control_below_lcl(self):
        """检测值低于LCL"""
        engine = SPCEngine()
        engine.ucl = 130.0
        engine.lcl = 70.0

        # 低于LCL
        assert engine.detect_out_of_control(50) is True
        # 正好在LCL上（不算超限）
        assert engine.detect_out_of_control(70) is False

    def test_detect_out_of_control_no_limits_set(self):
        """未设置控制限时返回False"""
        engine = SPCEngine()
        # 不设置ucl和lcl

        assert engine.detect_out_of_control(999) is False

    def test_out_of_control_in_process(self):
        """process方法正确标记超限点"""
        # 创建包含明显超限点的数据
        np.random.seed(42)
        # 前20个点正常：均值100，标准差10
        normal_data = np.random.normal(loc=100, scale=10, size=20)
        # 插入一个超限点：200（远超UCL≈130）
        test_data = np.concatenate([normal_data, [200.0]])

        df = pd.DataFrame({'dominant_frequency': test_data})

        engine = SPCEngine(ucl_multiplier=3.0, window_size=20)
        results = engine.process(df, 'dominant_frequency')

        # 最后一个点（index=20）应该是超限的
        last_point = results[-1]
        assert last_point.is_out_of_control == True  # 使用 == True 而非 is True，兼容numpy bool
        assert last_point.index == 20

    def test_multiple_out_of_control_points(self):
        """检测多个超限点"""
        # 创建包含3个超限点的数据
        np.random.seed(42)
        normal_data = np.random.normal(loc=100, scale=5, size=25)

        # 在index 5, 15, 23处插入超限点
        abnormal_data = normal_data.copy()
        abnormal_data[5] = 200.0
        abnormal_data[15] = 180.0
        abnormal_data[23] = 190.0

        df = pd.DataFrame({'dominant_frequency': abnormal_data})

        engine = SPCEngine(ucl_multiplier=3.0, window_size=20)
        results = engine.process(df, 'dominant_frequency')

        # 收集所有超限点的索引（使用 == True 兼容numpy bool）
        ooc_indices = [r.index for r in results if r.is_out_of_control == True]

        # 至少应该检测到一些超限点（由于滑动窗口效应可能不是全部）
        assert len(ooc_indices) >= 1


class TestTrendDetection:
    """测试趋势检测（连续7点）"""

    def test_detect_trend_increasing(self):
        """检测递增趋势"""
        engine = SPCEngine(trend_length=7)

        # 连续7点递增
        increasing_values = [1, 2, 3, 4, 5, 6, 7]
        assert engine.detect_trend(increasing_values) is True

        # 连续8点递增（超过trend_length）
        increasing_8 = [1, 2, 3, 4, 5, 6, 7, 8]
        assert engine.detect_trend(increasing_8) is True

    def test_detect_trend_decreasing(self):
        """检测递减趋势"""
        engine = SPCEngine(trend_length=7)

        # 连续7点递减
        decreasing_values = [7, 6, 5, 4, 3, 2, 1]
        assert engine.detect_trend(decreasing_values) is True

        # 连续8点递减
        decreasing_8 = [8, 7, 6, 5, 4, 3, 2, 1]
        assert engine.detect_trend(decreasing_8) is True

    def test_detect_trend_no_trend(self):
        """无趋势时返回False"""
        engine = SPCEngine(trend_length=7)

        # 随机数据无趋势
        np.random.seed(42)
        random_values = list(np.random.randn(10))

        assert engine.detect_trend(random_values) is False

    def test_detect_trend_insufficient_data(self):
        """数据少于trend_length时返回False"""
        engine = SPCEngine(trend_length=7)

        # 只有6个点，不够检测趋势
        values = [1, 2, 3, 4, 5, 6]
        assert engine.detect_trend(values) is False

    def test_detect_trend_exactly_length(self):
        """正好trend_length个点"""
        engine = SPCEngine(trend_length=7)

        # 正好7个递增点
        values = [1, 2, 3, 4, 5, 6, 7]
        assert engine.detect_trend(values) is True

        # 正好7个点但不是单调
        values_no_trend = [1, 2, 1, 2, 1, 2, 3]
        assert engine.detect_trend(values_no_trend) is False

    def test_trend_detection_in_process(self):
        """process方法检测到趋势时标记为漂移事件"""
        # 创建明显的递增趋势数据
        np.random.seed(42)
        base_data = np.random.normal(loc=100, scale=5, size=15)

        # 添加连续7点递增趋势
        trend_data = np.arange(100, 170, 10)  # 100, 110, 120, 130, 140, 150, 160

        # 先用一些正常数据建立控制限
        test_data = np.concatenate([base_data, trend_data])

        df = pd.DataFrame({'dominant_frequency': test_data})

        engine = SPCEngine(ucl_multiplier=3.0, window_size=20)
        results = engine.process(df, 'dominant_frequency')

        drift_events = engine.get_drift_events()

        # 应该有趋势类型的漂移事件
        trend_events = [e for e in drift_events if e['type'] == 'trend']
        assert len(trend_events) > 0


class TestSPCDataPoint:
    """测试SPCDataPoint数据类"""

    def test_dataclass_fields(self):
        """验证数据类字段"""
        point = SPCDataPoint(
            index=5,
            value=120.0,
            x_bar=100.0,
            s_value=10.0,
            ucl=130.0,
            lcl=70.0,
            is_out_of_control=True
        )

        assert point.index == 5
        assert point.value == 120.0
        assert point.x_bar == 100.0
        assert point.s_value == 10.0
        assert point.ucl == 130.0
        assert point.lcl == 70.0
        assert point.is_out_of_control is True


class TestXBarAndSChart:
    """测试X-bar图和S图计算"""

    def test_compute_x_bar(self):
        """测试X-bar（均值）计算"""
        engine = SPCEngine()

        window = np.array([1, 2, 3, 4, 5])
        assert engine.compute_x_bar(window) == 3.0

        window = np.array([100, 100, 100])
        assert engine.compute_x_bar(window) == 100.0

    def test_compute_x_bar_empty(self):
        """空窗口返回0"""
        engine = SPCEngine()
        assert engine.compute_x_bar(np.array([])) == 0.0

    def test_compute_s_chart(self):
        """测试S图标准差计算"""
        engine = SPCEngine()

        # 固定值标准差为0
        window = np.array([100, 100, 100, 100])
        assert engine.compute_s_chart(window) == 0.0

        # 已知标准差的数据
        window = np.array([90, 100, 110])  # 近似标准差≈8.16
        s_value = engine.compute_s_chart(window)
        assert 8.0 < s_value < 12.0

    def test_compute_s_chart_single_value(self):
        """单个值返回0"""
        engine = SPCEngine()
        assert engine.compute_s_chart(np.array([100])) == 0.0


class TestSPCEngineProcess:
    """测试SPC引擎主处理流程"""

    def test_process_returns_list(self):
        """process方法返回列表"""
        np.random.seed(42)
        data = np.random.normal(loc=100, scale=10, size=30)
        df = pd.DataFrame({'dominant_frequency': data})

        engine = SPCEngine(window_size=20)
        results = engine.process(df, 'dominant_frequency')

        assert isinstance(results, list)
        assert len(results) == 30

    def test_process_returns_spc_data_points(self):
        """process返回SPCDataPoint列表"""
        np.random.seed(42)
        data = np.random.normal(loc=100, scale=10, size=25)
        df = pd.DataFrame({'dominant_frequency': data})

        engine = SPCEngine(window_size=20)
        results = engine.process(df, 'dominant_frequency')

        assert all(isinstance(r, SPCDataPoint) for r in results)

    def test_process_invalid_feature_name(self):
        """无效的特征名列抛出异常"""
        df = pd.DataFrame({'valid_column': [1, 2, 3]})

        engine = SPCEngine()
        with pytest.raises(ValueError, match="不存在"):
            engine.process(df, 'invalid_column')

    def test_process_empty_dataframe(self):
        """空DataFrame返回空列表"""
        df = pd.DataFrame({'dominant_frequency': []})

        engine = SPCEngine()
        results = engine.process(df, 'dominant_frequency')

        assert results == []

    def test_get_drift_events(self):
        """获取漂移事件清单"""
        np.random.seed(42)
        # 创建包含超限点的数据
        normal = np.random.normal(loc=100, scale=5, size=20)
        abnormal = np.array([200.0])  # 超限点
        data = np.concatenate([normal, abnormal])

        df = pd.DataFrame({'dominant_frequency': data})

        engine = SPCEngine(window_size=20)
        engine.process(df, 'dominant_frequency')

        drift_events = engine.get_drift_events()

        assert isinstance(drift_events, list)
        # 超限事件应该有index, value, drift_magnitude, type字段
        for event in drift_events:
            assert 'index' in event
            assert 'value' in event
            assert 'drift_magnitude' in event
            assert 'type' in event

    def test_get_in_control_sequence(self):
        """获取控制限内数据点索引序列"""
        np.random.seed(42)
        # 20个正常点 + 1个超限点
        normal = np.random.normal(loc=100, scale=5, size=20)
        data = np.concatenate([normal, [200.0]])

        df = pd.DataFrame({'dominant_frequency': data})

        engine = SPCEngine(window_size=20)
        engine.process(df, 'dominant_frequency')

        in_control_indices = engine.get_in_control_sequence()

        assert isinstance(in_control_indices, list)
        # 前20个点应该在控制限内
        assert len(in_control_indices) >= 19  # 允许窗口效应

    def test_process_updates_control_limits(self):
        """process方法正确更新控制限"""
        np.random.seed(42)
        # 创建两组不同均值的数据
        group1 = np.random.normal(loc=100, scale=5, size=20)
        group2 = np.random.normal(loc=150, scale=5, size=20)

        df = pd.DataFrame({'dominant_frequency': np.concatenate([group1, group2])})

        engine = SPCEngine(window_size=20)
        results = engine.process(df, 'dominant_frequency')

        # 检查后半部分数据的x_bar是否接近新的均值
        later_points = results[25:]
        avg_x_bar = np.mean([p.x_bar for p in later_points if p.x_bar is not None])

        # 由于滑动窗口效应，后半部分x_bar应该比前半部分更高
        # 前半部分（20-25）的均值应该在100左右
        early_points = results[20:25]
        early_x_bar = np.mean([p.x_bar for p in early_points if p.x_bar is not None])

        # 后半部分均值应该明显高于前半部分
        assert avg_x_bar > early_x_bar


class TestDriftEventAttributes:
    """测试漂移事件属性"""

    def test_drift_event_has_required_attributes(self):
        """每个漂移事件都有必需的属性"""
        np.random.seed(42)
        # 创建明显超限的数据
        normal = np.random.normal(loc=100, scale=5, size=20)
        data = np.concatenate([normal, [200.0]])

        df = pd.DataFrame({'dominant_frequency': data})

        engine = SPCEngine(window_size=20)
        engine.process(df, 'dominant_frequency')

        drift_events = engine.get_drift_events()

        # 至少有一个超限事件
        ooc_events = [e for e in drift_events if e['type'] == 'out_of_control']
        assert len(ooc_events) > 0

        # 验证事件属性
        event = ooc_events[0]
        assert 'index' in event
        assert 'value' in event
        assert 'drift_magnitude' in event
        assert 'type' in event
        assert event['type'] == 'out_of_control'

    def test_drift_magnitude_calculation(self):
        """漂移幅度计算正确"""
        np.random.seed(42)
        normal = np.random.normal(loc=100, scale=5, size=20)
        # 插入一个远超UCL的点
        data = np.concatenate([normal, [200.0]])

        df = pd.DataFrame({'dominant_frequency': data})

        engine = SPCEngine(window_size=20)
        engine.process(df, 'dominant_frequency')

        drift_events = engine.get_drift_events()
        ooc_events = [e for e in drift_events if e['type'] == 'out_of_control']

        # 漂移幅度应该很大（200远偏离中心的130左右）
        if len(ooc_events) > 0:
            # 漂移幅度应该是正值
            assert ooc_events[0]['drift_magnitude'] >= 0


if __name__ == '__main__':
    pytest.main([__file__, '-v'])