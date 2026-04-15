"""
溶血预测模型 - 基于SPC漂移事件+振动频谱特征建立逻辑回归预测模型
"""

import logging
import os

# 配置模块级日志器
_logger = logging.getLogger("hemolysis.predictor")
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
from typing import List, Dict, Tuple, Optional, Any
try:
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score, accuracy_score, recall_score
except ImportError:
    LogisticRegression = None


class HemolysisPredictor:
    """溶血概率预测模型"""

    def __init__(self, threshold: float = 0.5, **model_params):
        """
        初始化预测器

        Args:
            threshold: 溶血概率阈值
            **model_params: 传给 sklearn LogisticRegression 的参数
        """
        if LogisticRegression is None:
            raise ImportError("scikit-learn is required for HemolysisPredictor")
        self.threshold = threshold
        self.model = LogisticRegression(**model_params)
        self.is_trained = False
        self.feature_names_: Optional[List[str]] = None

    def build_features(
        self,
        spectral_features: pd.DataFrame,
        spc_drift_events: List[Dict]
    ) -> pd.DataFrame:
        """
        特征工程：合并频谱特征 + SPC漂移特征

        Args:
            spectral_features: 频谱特征DataFrame（FFTEngine.process_stream输出）
            spc_drift_events: SPC漂移事件列表（SPCEngine.get_drift_events()输出）

        Returns:
            合并后的特征DataFrame，每行代表一个标本窗口
        """
        if spectral_features.empty:
            return pd.DataFrame()

        # 频谱特征聚合（按窗口聚合，取均值和最大值）
        spec_agg = pd.DataFrame({
            'dominant_frequency_mean': spectral_features['dominant_frequency'].mean(),
            'dominant_frequency_max': spectral_features['dominant_frequency'].max(),
            'dominant_frequency_min': spectral_features['dominant_frequency'].min(),
            'spectral_centroid_mean': spectral_features['spectral_centroid'].mean(),
            'spectral_centroid_max': spectral_features['spectral_centroid'].max(),
            'spectral_entropy_mean': spectral_features['spectral_entropy'].mean(),
            'spectral_entropy_max': spectral_features['spectral_entropy'].max(),
            'low_freq_ratio_mean': spectral_features['low_freq_ratio'].mean(),
            'mid_freq_ratio_mean': spectral_features['mid_freq_ratio'].mean(),
            'high_freq_ratio_mean': spectral_features['high_freq_ratio'].mean(),
            'magnitude_max_mean': spectral_features['magnitude_max'].mean(),
            'magnitude_max_max': spectral_features['magnitude_max'].max(),
            'magnitude_mean_mean': spectral_features['magnitude_mean'].mean(),
        }, index=[0])

        # SPC漂移特征工程
        n_drifts = len(spc_drift_events)
        max_drift_magnitude = 0.0
        total_drift_magnitude = 0.0
        drift_types = []

        for event in spc_drift_events:
            total_drift_magnitude += event.get('drift_magnitude', 0.0)
            if event.get('drift_magnitude', 0.0) > max_drift_magnitude:
                max_drift_magnitude = event.get('drift_magnitude', 0.0)
            drift_types.append(event.get('type', 'unknown'))

        # 计算漂移比率（漂移点/总窗口数）
        n_windows = len(spectral_features)
        drift_ratio = n_drifts / n_windows if n_windows > 0 else 0.0

        # 漂移类型统计
        n_out_of_control = sum(1 for t in drift_types if t == 'out_of_control')
        n_trend = sum(1 for t in drift_types if t == 'trend')

        spc_features = pd.DataFrame({
            'n_drift_events': n_drifts,
            'drift_ratio': drift_ratio,
            'max_drift_magnitude': max_drift_magnitude,
            'total_drift_magnitude': total_drift_magnitude,
            'mean_drift_magnitude': total_drift_magnitude / n_drifts if n_drifts > 0 else 0.0,
            'n_out_of_control': n_out_of_control,
            'n_trend': n_trend,
        }, index=[0])

        # 合并频谱特征和SPC特征
        combined = pd.concat([spec_agg, spc_features], axis=1)

        # 记录特征名
        self.feature_names_ = list(combined.columns)

        _logger.debug(
            "特征构建完成: 频谱特征行=%d, SPC漂移事件数=%d, 合并后特征数=%d",
            len(spectral_features), len(spc_drift_events), combined.shape[1]
        )
        return combined

    def fit(
        self,
        X: pd.DataFrame,
        y: np.ndarray,
        **kwargs
    ) -> 'HemolysisPredictor':
        """
        训练模型

        Args:
            X: 特征矩阵
            y: 标签 (0=正常, 1=溶血)
            **kwargs: 传给sklearn.fit的参数

        Returns:
            self
        """
        if X.empty or len(y) == 0:
            raise ValueError("训练数据不能为空")

        if len(X) != len(y):
            raise ValueError(f"特征矩阵行数({len(X)})与标签长度({len(y)})不匹配")

        # 确保所有特征列为数值类型
        X = X.copy()
        for col in X.columns:
            X[col] = pd.to_numeric(X[col], errors='coerce')

        # 处理缺失值
        if X.isnull().any().any():
            X = X.fillna(0.0)

        _logger.info(
            "模型训练开始: 样本数=%d, 特征数=%d, 正样本比例=%.2f",
            len(X), X.shape[1], y.sum() / len(y) if len(y) > 0 else 0.0
        )

        self.model.fit(X, y, **kwargs)
        self.is_trained = True

        _logger.info("模型训练完成: is_trained=True")
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """
        预测溶血概率

        Args:
            X: 特征矩阵

        Returns:
            概率数组 [P(正常), P(溶血)]
        """
        if not self.is_trained:
            _logger.error("预测失败: 模型尚未训练")
            raise ValueError("模型尚未训练，请先调用fit()")

        X = X.copy()
        for col in X.columns:
            X[col] = pd.to_numeric(X[col], errors='coerce')

        if X.isnull().any().any():
            X = X.fillna(0.0)

        proba = self.model.predict_proba(X)
        hemolysis_proba_mean = proba[:, 1].mean() if len(proba) > 0 else 0.0
        _logger.info(
            "溶血预测完成: 样本数=%d, 溶血概率均值=%.3f, 阈值=%.2f",
            len(X), hemolysis_proba_mean, self.threshold
        )
        return proba

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """
        预测标签

        Args:
            X: 特征矩阵

        Returns:
            标签数组 (0或1)
        """
        proba = self.predict_proba(X)
        return (proba[:, 1] >= self.threshold).astype(int)

    def evaluate(
        self,
        X: pd.DataFrame,
        y: np.ndarray
    ) -> Dict[str, float]:
        """
        评估模型

        Args:
            X: 特征矩阵
            y: 真实标签

        Returns:
            评估指标字典，含 AUC, accuracy, recall
        """
        if not self.is_trained:
            raise ValueError("模型尚未训练，请先调用fit()")

        y_pred = self.predict(X)
        y_proba = self.predict_proba(X)[:, 1]

        # 计算AUC
        try:
            auc = roc_auc_score(y, y_proba)
        except ValueError:
            auc = 0.5

        # 计算准确率
        accuracy = accuracy_score(y, y_pred)

        # 计算召回率
        recall = recall_score(y, y_pred, zero_division=0)

        return {
            'AUC': auc,
            'accuracy': accuracy,
            'recall': recall
        }

    def save_model(self, model_path: str, config_path: Optional[str] = None) -> None:
        """
        保存模型到文件

        Args:
            model_path: 模型文件路径
            config_path: 特征配置JSON路径
        """
        import joblib
        import json

        # 保存模型
        joblib.dump({
            'model': self.model,
            'threshold': self.threshold,
            'feature_names': self.feature_names_,
            'is_trained': self.is_trained
        }, model_path)

        # 保存特征配置
        if config_path is not None:
            config = {
                'threshold': self.threshold,
                'feature_names': self.feature_names_ or []
            }
            with open(config_path, 'w', encoding='utf-8') as f:
                json.dump(config, f, ensure_ascii=False, indent=2)

    def load_model(self, model_path: str, config_path: Optional[str] = None) -> 'HemolysisPredictor':
        """
        从文件加载模型

        Args:
            model_path: 模型文件路径
            config_path: 特征配置JSON路径

        Returns:
            self
        """
        import joblib
        import json

        # 加载模型
        data = joblib.load(model_path)
        self.model = data['model']
        self.threshold = data['threshold']
        self.feature_names_ = data.get('feature_names', None)
        self.is_trained = data.get('is_trained', True)

        return self

    def get_feature_importance(self) -> Dict[str, float]:
        """
        获取特征重要性（逻辑回归系数绝对值）

        Returns:
            特征名→重要性字典
        """
        if not self.is_trained or self.feature_names_ is None:
            return {}

        # 获取模型系数
        coefficients = np.abs(self.model.coef_[0])
        importance_dict = {}

        for name, coef in zip(self.feature_names_, coefficients):
            importance_dict[name] = float(coef)

        return importance_dict

    def get_permutation_importance(
        self,
        X: pd.DataFrame,
        y: np.ndarray,
        n_repeats: int = 10,
        random_state: int = 42
    ) -> Dict[str, float]:
        """
        计算 Permutation Importance（排列重要性）

        Args:
            X: 特征矩阵（验证集）
            y: 标签数组
            n_repeats: 排列重复次数
            random_state: 随机种子

        Returns:
            特征名→重要性字典（基于 Permutation Importance 均值）
        """
        try:
            from sklearn.inspection import permutation_importance
        except ImportError:
            # sklearn < 1.0 fallback: return coefficient-based importance
            return self.get_feature_importance()

        if not self.is_trained or X.empty or len(y) == 0:
            return {}

        X = X.copy()
        for col in X.columns:
            X[col] = pd.to_numeric(X[col], errors='coerce')
        if X.isnull().any().any():
            X = X.fillna(0.0)

        # 计算 permutation importance
        result = permutation_importance(
            self.model, X.values, y,
            n_repeats=n_repeats,
            random_state=random_state,
            scoring='roc_auc'
        )

        importance_dict = {}
        for name, mean_imp, std_imp in zip(self.feature_names_, result.importances_mean, result.importances_std):
            importance_dict[name] = float(mean_imp)

        _logger.info(
            "Permutation Importance 计算完成: n_repeats=%d, 特征数=%d",
            n_repeats, len(importance_dict)
        )
        return importance_dict

    def get_overall_importance(
        self,
        X: pd.DataFrame,
        y: np.ndarray,
        method: str = 'permutation'
    ) -> Dict[str, float]:
        """
        获取综合特征重要性

        Args:
            X: 特征矩阵
            y: 标签数组
            method: 'permutation' 或 'coefficient'

        Returns:
            特征名→重要性字典
        """
        if method == 'permutation':
            return self.get_permutation_importance(X, y)
        else:
            return self.get_feature_importance()

    def attribution_analysis(self, X: pd.DataFrame) -> Dict[str, float]:
        """
        归因分析：分解溶血原因为各因子贡献度

        Args:
            X: 特征矩阵（单样本或多样本）

        Returns:
            归因向量，含 amplitude_factor, frequency_factor, duration_factor, spc_drift_factor
        """
        X = X.copy()
        for col in X.columns:
            X[col] = pd.to_numeric(X[col], errors='coerce')
        if X.isnull().any().any():
            X = X.fillna(0.0)

        # 计算归因分数（基于特征值的加权组合）
        result = {}

        # 振幅因子：dominant_frequency_max, magnitude_max相关特征
        amplitude_features = [
            'dominant_frequency_max', 'dominant_frequency_mean',
            'magnitude_max_mean', 'magnitude_max_max'
        ]
        amplitude_score = 0.0
        for feat in amplitude_features:
            if feat in X.columns:
                # 归一化贡献
                amplitude_score += float(X[feat].mean()) * 0.1
        result['amplitude_factor'] = min(1.0, max(0.0, amplitude_score))

        # 频率因子：spectral_centroid, dominant_frequency_min
        frequency_features = [
            'spectral_centroid_mean', 'spectral_centroid_max',
            'dominant_frequency_min', 'dominant_frequency_mean'
        ]
        frequency_score = 0.0
        for feat in frequency_features:
            if feat in X.columns:
                frequency_score += float(X[feat].mean()) * 0.01
        result['frequency_factor'] = min(1.0, max(0.0, frequency_score))

        # 持续时间因子：频带能量比（异常频率成分）
        duration_features = [
            'high_freq_ratio_mean', 'mid_freq_ratio_mean',
            'low_freq_ratio_mean'
        ]
        duration_score = 0.0
        for feat in duration_features:
            if feat in X.columns:
                duration_score += float(X[feat].mean())
        result['duration_factor'] = min(1.0, max(0.0, duration_score))

        # SPC漂移因子
        spc_features = [
            'n_drift_events', 'drift_ratio',
            'max_drift_magnitude', 'total_drift_magnitude'
        ]
        spc_score = 0.0
        for feat in spc_features:
            if feat in X.columns:
                spc_score += float(X[feat].mean()) * 0.1
        result['spc_drift_factor'] = min(1.0, max(0.0, spc_score))

        # 归一化使总和为1
        total = sum(result.values())
        if total > 0:
            for key in result:
                result[key] = result[key] / total

        return result
