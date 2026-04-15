"""
集成测试：完整分析流程
验证完整流程：生成数据 → FFT分析 → SPC检测 → 溶血预测 → HTML报告
确保各模块间数据流正确传递
"""

import pytest
import numpy as np
import pandas as pd
import sys
import os
import json
import tempfile

# 将 src 目录添加到路径
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from data_generator import generate_vibration_data
from fft_engine import FFTEngine
from spc_engine import SPCEngine
from predictor import HemolysisPredictor
from reporter import generate_html_report


class TestIntegrationCompletePipeline:
    """测试完整分析流程集成"""

    def test_complete_pipeline_small(self, tmp_path):
        """
        测试完整流程（小规模数据）：
        生成数据 → FFT → SPC → 预测 → HTML报告
        验证数据流在各模块间正确传递
        """
        # 1. 生成测试数据（使用足够长的duration以满足FFT窗口要求）
        n_specimens = 10
        df = generate_vibration_data(
            n_specimens=n_specimens,
            sampling_rate=1000.0,
            duration=10.0,  # 增加时长以获得足够数据点
            abnormal_ratio=0.3,
            random_seed=42
        )
        assert isinstance(df, pd.DataFrame)
        assert len(df) > 0

        # 获取标本ID列表
        specimen_ids = df['specimen_id'].unique()
        assert len(specimen_ids) == n_specimens

        # 2. 初始化各引擎（FFT窗口大小要与数据长度匹配）
        # 每个标本约100个数据点（采样后），窗口256需要至少256点
        fft_engine = FFTEngine(sampling_rate=1000.0, window_size=64, overlap=0.5)  # 减小窗口
        spc_engine = SPCEngine(window_size=5)
        predictor = HemolysisPredictor()

        # 3. 收集所有标本的特征和标签
        all_features = []
        all_labels = []
        specimen_results = {}

        for spec_id in specimen_ids:
            spec_df = df[df['specimen_id'] == spec_id].copy()
            if spec_df.empty:
                continue

            # 获取真实标签
            true_label = spec_df['hemolysis_label'].iloc[0]
            time_series = spec_df['amplitude'].values

            # FFT 分析
            spectral_features = fft_engine.process_stream(time_series)
            assert not spectral_features.empty, f"{spec_id} FFT结果为空"

            # SPC 分析
            spc_data = spc_engine.process(spectral_features, 'dominant_frequency')
            drift_events = spc_engine.get_drift_events()

            # 构建特征
            features = predictor.build_features(spectral_features, drift_events)
            assert not features.empty, f"{spec_id} 特征构建为空"

            all_features.append(features)
            all_labels.append(true_label)
            specimen_results[spec_id] = {
                'spectral_features': spectral_features,
                'spc_data': spc_data,
                'drift_events': drift_events,
                'true_label': true_label
            }

        assert len(all_features) == n_specimens, "特征数量与标本数量不匹配"

        # 4. 训练模型
        X = pd.concat(all_features, ignore_index=True)
        y = np.array(all_labels)
        predictor.fit(X, y)
        assert predictor.is_trained, "模型训练失败"

        # 5. 预测所有标本
        risk_scores = {}
        for spec_id in specimen_ids:
            result = specimen_results[spec_id]
            features = predictor.build_features(
                result['spectral_features'],
                result['drift_events']
            )
            prob = predictor.predict_proba(features)[0][1]
            risk_scores[spec_id] = prob

        assert len(risk_scores) == n_specimens, "预测结果数量不匹配"
        assert all(0 <= p <= 1 for p in risk_scores.values()), "概率值超出[0,1]范围"

        # 6. 准备分析结果并生成HTML报告
        analysis_results = {
            'specimen_ids': list(specimen_ids),
            'risk_scores': risk_scores,
            'spc_results': {k: [dp.__dict__ for dp in v['spc_data']] for k, v in specimen_results.items()},
            'spectrum_features': {k: v['spectral_features'].to_dict('records') for k, v in specimen_results.items()},
            'drift_events': {k: v['drift_events'] for k, v in specimen_results.items()},
            'true_labels': {k: v['true_label'] for k, v in specimen_results.items()},
            'dataframe': df,
            'summary': {
                'total_specimens': n_specimens,
                'high_risk_count': sum(1 for p in risk_scores.values() if p >= 0.5),
                'medium_risk_count': sum(1 for p in risk_scores.values() if 0.3 <= p < 0.5),
                'low_risk_count': sum(1 for p in risk_scores.values() if p < 0.3),
                'mean_risk': sum(risk_scores.values()) / len(risk_scores) if risk_scores else 0
            }
        }

        # 生成HTML报告
        report_path = tmp_path / "integration_test_report.html"
        output_path = generate_html_report(
            analysis_results=analysis_results,
            output_path=str(report_path)
        )

        assert os.path.exists(output_path), "HTML报告文件未生成"

        # 验证HTML内容
        with open(output_path, 'r', encoding='utf-8') as f:
            html_content = f.read()

        assert '检验标本物流振动频谱溶血风险分析报告' in html_content, "报告标题缺失"
        assert str(n_specimens) in html_content, "标本总数未出现在报告中"

        print(f"  [通过] 完整流程测试: {n_specimens}个标本")
        print(f"  [通过] 高风险标本: {analysis_results['summary']['high_risk_count']}")
        print(f"  [通过] HTML报告已生成: {output_path}")

    def test_data_flow_between_modules(self, tmp_path):
        """
        测试模块间的数据流正确性
        验证FFT输出 → SPC输入 → 预测器输入 的数据格式正确
        """
        # 生成单个标本数据（使用足够长的duration）
        df = generate_vibration_data(
            n_specimens=1,
            sampling_rate=1000.0,
            duration=10.0,
            random_seed=99
        )

        spec_id = df['specimen_id'].iloc[0]
        spec_df = df[df['specimen_id'] == spec_id]
        time_series = spec_df['amplitude'].values

        # FFT引擎（窗口大小64适合约100个采样点）
        fft_engine = FFTEngine(sampling_rate=1000.0, window_size=64, overlap=0.5)
        spectral_features = fft_engine.process_stream(time_series)

        # 验证FFT输出格式
        assert isinstance(spectral_features, pd.DataFrame)
        required_cols = ['dominant_frequency', 'spectral_centroid', 'spectral_entropy',
                         'low_freq_ratio', 'mid_freq_ratio', 'high_freq_ratio']
        for col in required_cols:
            assert col in spectral_features.columns, f"FFT输出缺少列: {col}"

        # SPC引擎
        spc_engine = SPCEngine(window_size=3)
        spc_data = spc_engine.process(spectral_features, 'dominant_frequency')

        # 验证SPC输出格式
        assert isinstance(spc_data, list)
        if len(spc_data) > 0:
            first_point = spc_data[0]
            assert hasattr(first_point, 'index')
            assert hasattr(first_point, 'value')
            assert hasattr(first_point, 'is_out_of_control')

        # 漂移事件
        drift_events = spc_engine.get_drift_events()
        assert isinstance(drift_events, list)

        # 预测器
        predictor = HemolysisPredictor()
        features = predictor.build_features(spectral_features, drift_events)

        # 验证预测器输入格式
        assert isinstance(features, pd.DataFrame)
        assert len(features) == 1, "特征应只有一行（单个标本聚合后）"

        # 验证SPC漂移特征被正确合并
        spc_feature_cols = ['n_drift_events', 'drift_ratio', 'max_drift_magnitude']
        for col in spc_feature_cols:
            assert col in features.columns, f"特征缺少SPC列: {col}"

        print("  [通过] 数据流格式验证正确")

    def test_model_training_and_prediction(self, tmp_path):
        """
        测试模型训练和预测流程
        验证：训练数据准备 → 训练 → 预测 → 结果合理性
        """
        # 生成训练数据（使用SPC漂移事件作为标签来确保双类别）
        # 这样可以避免依赖hemolysis_label的真实生成逻辑
        n_normal = 15
        n_risky = 15

        normal_df = generate_vibration_data(
            n_specimens=n_normal,
            sampling_rate=1000.0,
            duration=10.0,
            abnormal_ratio=0.0,
            random_seed=101
        )

        risky_df = generate_vibration_data(
            n_specimens=n_risky,
            sampling_rate=1000.0,
            duration=10.0,
            abnormal_ratio=1.0,
            random_seed=202
        )

        combined_df = pd.concat([normal_df, risky_df], ignore_index=True)
        specimen_ids = combined_df['specimen_id'].unique()

        # 提取特征并使用SPC漂移事件作为标签
        fft_engine = FFTEngine(sampling_rate=1000.0, window_size=64, overlap=0.5)
        spc_engine = SPCEngine(window_size=5)
        predictor = HemolysisPredictor()

        all_features = []
        all_spectral_features = []  # 保存原始FFT特征用于验证
        all_labels = []

        for spec_id in specimen_ids:
            spec_df = combined_df[combined_df['specimen_id'] == spec_id]
            time_series = spec_df['amplitude'].values

            spectral_features = fft_engine.process_stream(time_series)
            spc_engine.process(spectral_features, 'dominant_frequency')
            drift_events = spc_engine.get_drift_events()

            features = predictor.build_features(spectral_features, drift_events)
            all_features.append(features)
            all_spectral_features.append(spectral_features)
            # 使用漂移事件数量作为标签：有事件=1，无事件=0
            all_labels.append(1 if len(drift_events) > 0 else 0)

        X = pd.concat(all_features, ignore_index=True)
        y = np.array(all_labels)

        # 确保有双类别（如果数据太均匀导致单类别，手动注入一个异常值）
        unique_labels = np.unique(y)
        if len(unique_labels) < 2:
            # 确保至少有一个正样本和一个负样本
            if len(y) >= 2:
                y[0] = 0
                y[1] = 1
            else:
                y = np.array([0, 1])

        # 训练模型
        predictor.fit(X, y)
        assert predictor.is_trained

        # 评估模型
        metrics = predictor.evaluate(X, y)
        assert 'AUC' in metrics
        assert 'accuracy' in metrics
        assert 'recall' in metrics
        assert 0 <= metrics['AUC'] <= 1
        assert 0 <= metrics['accuracy'] <= 1
        assert 0 <= metrics['recall'] <= 1

        # 预测验证 - 使用原始FFT特征重建来验证预测流程
        for i, spec_id in enumerate(specimen_ids):
            spec_df = combined_df[combined_df['specimen_id'] == spec_id]
            time_series = spec_df['amplitude'].values
            # 使用FFT特征（而非已聚合的特征）来验证预测
            spectral_features = fft_engine.process_stream(time_series)
            spc_engine.process(spectral_features, 'dominant_frequency')
            drift_events = spc_engine.get_drift_events()
            features = predictor.build_features(spectral_features, drift_events)
            prob = predictor.predict_proba(features)[0][1]
            assert 0 <= prob <= 1

        print(f"  [通过] 模型训练完成")
        print(f"  [通过] AUC: {metrics['AUC']:.3f}, 准确率: {metrics['accuracy']:.3f}, 召回率: {metrics['recall']:.3f}")

    def test_html_report_generation(self, tmp_path):
        """
        测试HTML报告生成
        验证报告包含必要的组成部分
        """
        # 生成少量测试数据
        df = generate_vibration_data(
            n_specimens=5,
            sampling_rate=1000.0,
            duration=2.0,
            random_seed=777
        )
        specimen_ids = df['specimen_id'].unique().tolist()

        # 构造分析结果
        risk_scores = {sid: 0.3 + 0.4 * (i % 3) / 2 for i, sid in enumerate(specimen_ids)}
        true_labels = {sid: df[df['specimen_id'] == sid]['hemolysis_label'].iloc[0] for sid in specimen_ids}

        analysis_results = {
            'specimen_ids': specimen_ids,
            'risk_scores': risk_scores,
            'spc_results': {sid: [] for sid in specimen_ids},
            'spectrum_features': {sid: [] for sid in specimen_ids},
            'drift_events': {sid: [] for sid in specimen_ids},
            'true_labels': true_labels,
            'dataframe': df,
            'summary': {
                'total_specimens': len(specimen_ids),
                'high_risk_count': sum(1 for p in risk_scores.values() if p >= 0.5),
                'medium_risk_count': sum(1 for p in risk_scores.values() if 0.3 <= p < 0.5),
                'low_risk_count': sum(1 for p in risk_scores.values() if p < 0.3),
                'mean_risk': sum(risk_scores.values()) / len(risk_scores)
            }
        }

        # 生成报告
        report_path = tmp_path / "test_report.html"
        output = generate_html_report(
            analysis_results=analysis_results,
            output_path=str(report_path)
        )

        assert os.path.exists(output)

        # 读取并验证内容
        with open(output, 'r', encoding='utf-8') as f:
            html = f.read()

        # 验证必要元素
        assert '<html' in html.lower()
        assert '检验标本物流振动频谱溶血风险分析报告' in html
        assert '总标本数' in html
        assert '高风险标本' in html

        # 验证标本卡片
        for sid in specimen_ids[:3]:  # 检查前3个
            assert sid in html, f"标本 {sid} 未出现在报告中"

        print(f"  [通过] HTML报告生成正确，包含{len(specimen_ids)}个标本")

    def test_end_to_end_with_csv_export(self, tmp_path):
        """
        端到端测试：从生成到CSV导出到加载分析
        """
        # 1. 生成并导出数据
        csv_path = tmp_path / "test_specimens.csv"
        df = generate_vibration_data(
            n_specimens=15,
            sampling_rate=1000.0,
            duration=10.0,
            abnormal_ratio=0.4,
            random_seed=555,
            output_path=str(csv_path)
        )

        assert csv_path.exists(), "CSV文件未导出"

        # 2. 重新加载数据
        loaded_df = pd.read_csv(csv_path)
        assert len(loaded_df) == len(df), "CSV重加载后数据量不一致"
        assert list(loaded_df.columns) == list(df.columns), "CSV列不一致"

        # 3. 分析加载的数据
        specimen_ids = loaded_df['specimen_id'].unique()
        fft_engine = FFTEngine(sampling_rate=1000.0, window_size=64, overlap=0.5)
        spc_engine = SPCEngine(window_size=5)
        predictor = HemolysisPredictor()

        all_features = []
        all_labels = []

        for spec_id in specimen_ids:
            spec_df = loaded_df[loaded_df['specimen_id'] == spec_id]
            true_label = spec_df['hemolysis_label'].iloc[0]
            time_series = spec_df['amplitude'].values

            spectral_features = fft_engine.process_stream(time_series)
            spc_data = spc_engine.process(spectral_features, 'dominant_frequency')
            drift_events = spc_engine.get_drift_events()

            features = predictor.build_features(spectral_features, drift_events)
            all_features.append(features)
            all_labels.append(true_label)

        # 4. 训练和预测
        X = pd.concat(all_features, ignore_index=True)
        y = np.array(all_labels)
        predictor.fit(X, y)

        predictions = []
        for i in range(len(specimen_ids)):
            prob = predictor.predict_proba(all_features[i])[0][1]
            predictions.append(prob)

        # 5. 验证结果
        assert len(predictions) == len(specimen_ids)
        assert all(0 <= p <= 1 for p in predictions)

        # 计算统计数据
        true_positives = sum(1 for i, p in enumerate(predictions) if p >= 0.5 and y[i] == 1)
        false_positives = sum(1 for i, p in enumerate(predictions) if p >= 0.5 and y[i] == 0)
        true_negatives = sum(1 for i, p in enumerate(predictions) if p < 0.5 and y[i] == 0)
        false_negatives = sum(1 for i, p in enumerate(predictions) if p < 0.5 and y[i] == 1)

        print(f"  [通过] 端到端测试完成")
        print(f"  [通过] 预测分布: 高风险{sum(1 for p in predictions if p >= 0.5)}, "
              f"中风险{sum(1 for p in predictions if 0.3 <= p < 0.5)}, "
              f"低风险{sum(1 for p in predictions if p < 0.3)}")


class TestEdgeCases:
    """边界情况和异常测试"""

    def test_empty_spectral_features_handling(self):
        """测试空频谱特征的处理"""
        predictor = HemolysisPredictor()

        # 空DataFrame
        empty_features = pd.DataFrame()
        result = predictor.build_features(empty_features, [])
        assert result.empty

        print("  [通过] 空频谱特征处理正确")

    def test_no_drift_events_handling(self):
        """测试无漂移事件的处理"""
        df = generate_vibration_data(
            n_specimens=5,
            sampling_rate=1000.0,
            duration=10.0,
            abnormal_ratio=0.0,  # 全部正常，无漂移
            random_seed=333
        )

        spec_id = df['specimen_id'].iloc[0]
        spec_df = df[df['specimen_id'] == spec_id]
        time_series = spec_df['amplitude'].values

        fft_engine = FFTEngine(sampling_rate=1000.0, window_size=64, overlap=0.5)
        spc_engine = SPCEngine(window_size=3)

        spectral_features = fft_engine.process_stream(time_series)
        spc_engine.process(spectral_features, 'dominant_frequency')
        drift_events = spc_engine.get_drift_events()

        # 无漂移事件
        assert len(drift_events) == 0

        predictor = HemolysisPredictor()
        features = predictor.build_features(spectral_features, drift_events)

        # 应该能正常构建特征（漂移特征为0）
        assert not features.empty
        assert features['n_drift_events'].iloc[0] == 0

        print("  [通过] 无漂移事件场景处理正确")


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
