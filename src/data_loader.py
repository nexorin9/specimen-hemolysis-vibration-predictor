"""
数据加载器 - 支持从CSV/JSON/Excel加载振动数据
"""

import pandas as pd
import numpy as np
from typing import Optional, Union, Dict, Any, List
import os


# 必需列
REQUIRED_COLUMNS = ['timestamp', 'specimen_id', 'amplitude']
# 可选列
OPTIONAL_COLUMNS = ['frequency_components', 'hemolysis_label']
# 所有列
ALL_COLUMNS = REQUIRED_COLUMNS + OPTIONAL_COLUMNS


def validate_data(df: pd.DataFrame) -> Dict[str, Any]:
    """
    验证数据完整性和合法性

    Args:
        df: 待验证的DataFrame

    Returns:
        验证结果字典，含 is_valid, errors, warnings
    """
    errors: List[str] = []
    warnings: List[str] = []
    is_valid = True

    if df is None or df.empty:
        errors.append("数据为空")
        return {"is_valid": False, "errors": errors, "warnings": warnings}

    # 检查必需列
    missing_cols = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing_cols:
        errors.append(f"缺少必需列: {', '.join(missing_cols)}")
        is_valid = False

    # 检查数据类型
    if 'timestamp' in df.columns:
        if not pd.api.types.is_numeric_dtype(df['timestamp']):
            try:
                df['timestamp'] = pd.to_numeric(df['timestamp'])
                warnings.append("timestamp已转换为数值类型")
            except (ValueError, TypeError):
                errors.append("timestamp列包含非数值数据")
                is_valid = False

    if 'amplitude' in df.columns:
        if not pd.api.types.is_numeric_dtype(df['amplitude']):
            try:
                df['amplitude'] = pd.to_numeric(df['amplitude'])
                warnings.append("amplitude已转换为数值类型")
            except (ValueError, TypeError):
                errors.append("amplitude列包含非数值数据")
                is_valid = False

    # 检查缺失值
    missing_counts = df[REQUIRED_COLUMNS].isnull().sum()
    for col, count in missing_counts.items():
        if count > 0:
            warnings.append(f"{col}列存在{count}个缺失值 ({count/len(df)*100:.1f}%)")

    # 检查异常值（振幅范围）
    if 'amplitude' in df.columns:
        amplitude_out_of_range = df[(df['amplitude'] < -5) | (df['amplitude'] > 5)]
        if len(amplitude_out_of_range) > 0:
            warnings.append(f"amplitude列有{len(amplitude_out_of_range)}个值超出合理范围(-5, 5)")

    # 检查重复
    if 'specimen_id' in df.columns and 'timestamp' in df.columns:
        duplicates = df.duplicated(subset=['specimen_id', 'timestamp'], keep=False)
        dup_count = duplicates.sum()
        if dup_count > 0:
            warnings.append(f"发现{dup_count}个重复的(specimen_id, timestamp)组合")

    return {
        "is_valid": is_valid,
        "errors": errors,
        "warnings": warnings,
        "stats": {
            "total_rows": len(df),
            "total_columns": len(df.columns),
            "missing_values": df.isnull().sum().to_dict(),
            "specimen_count": df['specimen_id'].nunique() if 'specimen_id' in df.columns else 0
        }
    }


def load_csv(file_path: str, **kwargs) -> pd.DataFrame:
    """
    从CSV加载振动数据

    Args:
        file_path: CSV文件路径
        **kwargs: 传给pandas.read_csv的参数

    Returns:
        DataFrame
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"文件不存在: {file_path}")

    # 设置默认参数
    default_kwargs = {
        'encoding': 'utf-8',
        'low_memory': False
    }
    default_kwargs.update(kwargs)

    try:
        df = pd.read_csv(file_path, **default_kwargs)
    except UnicodeDecodeError:
        # 尝试其他编码
        df = pd.read_csv(file_path, encoding='gbk', low_memory=False)

    return df


def load_json(file_path: str, **kwargs) -> pd.DataFrame:
    """
    从JSON加载振动数据

    Args:
        file_path: JSON文件路径
        **kwargs: 传给pandas.read_json的参数

    Returns:
        DataFrame
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"文件不存在: {file_path}")

    # 设置默认参数
    default_kwargs = {
        'encoding': 'utf-8'
    }
    default_kwargs.update(kwargs)

    try:
        df = pd.read_json(file_path, **default_kwargs)
    except ValueError as e:
        # 尝试不同格式
        try:
            df = pd.read_json(file_path, encoding='utf-8', lines=True)
        except ValueError:
            df = pd.read_json(file_path, encoding='gbk')

    return df


def load_excel(file_path: str, **kwargs) -> pd.DataFrame:
    """
    从Excel加载振动数据

    Args:
        file_path: Excel文件路径
        **kwargs: 传给pandas.read_excel的参数

    Returns:
        DataFrame
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"文件不存在: {file_path}")

    # 设置默认参数
    default_kwargs = {
        'engine': 'openpyxl'
    }
    default_kwargs.update(kwargs)

    # 如果没有指定sheet名称，默认读取第一个sheet
    if 'sheet_name' not in kwargs:
        default_kwargs['sheet_name'] = 0

    df = pd.read_excel(file_path, **default_kwargs)

    return df


def load_data(
    file_path: str,
    file_type: Optional[str] = None,
    **kwargs
) -> pd.DataFrame:
    """
    统一数据加载接口（支持CSV/JSON/Excel）

    Args:
        file_path: 文件路径
        file_type: 文件类型，若为None则根据扩展名推断
        **kwargs: 传给具体加载函数的参数

    Returns:
        DataFrame

    Raises:
        ValueError: 不支持的文件类型
        FileNotFoundError: 文件不存在
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"文件不存在: {file_path}")

    # 根据扩展名推断文件类型
    if file_type is None:
        ext = os.path.splitext(file_path)[1].lower()
        if ext == '.csv':
            file_type = 'csv'
        elif ext in ['.json', '.js']:
            file_type = 'json'
        elif ext in ['.xlsx', '.xls', '.xlsm']:
            file_type = 'excel'
        else:
            raise ValueError(f"不支持的文件类型: {ext}，请指定 file_type 为 'csv', 'json' 或 'excel'")

    # 根据类型加载
    if file_type == 'csv':
        df = load_csv(file_path, **kwargs)
    elif file_type == 'json':
        df = load_json(file_path, **kwargs)
    elif file_type == 'excel':
        df = load_excel(file_path, **kwargs)
    else:
        raise ValueError(f"不支持的文件类型: {file_type}，请使用 'csv', 'json' 或 'excel'")

    return df


def handle_missing_values(df: pd.DataFrame, strategy: str = 'drop') -> pd.DataFrame:
    """
    处理缺失值

    Args:
        df: DataFrame
        strategy: 处理策略 ('drop', 'fill', 'interpolate')

    Returns:
        处理后的DataFrame
    """
    if strategy == 'drop':
        # 删除包含缺失值的行
        return df.dropna(subset=REQUIRED_COLUMNS)
    elif strategy == 'fill':
        # 用前向填充
        df_filled = df.copy()
        for col in df.columns:
            if df[col].isnull().any():
                if pd.api.types.is_numeric_dtype(df[col]):
                    df_filled[col] = df[col].fillna(df[col].median())
                else:
                    df_filled[col] = df[col].fillna(method='ffill')
        return df_filled
    elif strategy == 'interpolate':
        # 线性插值
        df_interp = df.copy()
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        for col in numeric_cols:
            df_interp[col] = df[col].interpolate(method='linear')
        # 用前向/后向填充处理首尾的缺失
        df_interp = df_interp.fillna(method='ffill').fillna(method='bfill')
        return df_interp
    else:
        raise ValueError(f"不支持的策略: {strategy}，请使用 'drop', 'fill' 或 'interpolate'")


def detect_outliers(df: pd.DataFrame, column: str, method: str = 'iqr') -> pd.Series:
    """
    检测异常值

    Args:
        df: DataFrame
        column: 列名
        method: 检测方法 ('iqr', 'zscore')

    Returns:
        布尔Series，True表示异常
    """
    if column not in df.columns:
        raise ValueError(f"列不存在: {column}")

    if not pd.api.types.is_numeric_dtype(df[column]):
        raise ValueError(f"列必须是数值类型: {column}")

    if method == 'iqr':
        # IQR方法
        Q1 = df[column].quantile(0.25)
        Q3 = df[column].quantile(0.75)
        IQR = Q3 - Q1
        lower_bound = Q1 - 1.5 * IQR
        upper_bound = Q3 + 1.5 * IQR
        return (df[column] < lower_bound) | (df[column] > upper_bound)
    elif method == 'zscore':
        # Z-score方法
        mean = df[column].mean()
        std = df[column].std()
        z_scores = np.abs((df[column] - mean) / std)
        return z_scores > 3  # 超过3个标准差视为异常
    else:
        raise ValueError(f"不支持的方法: {method}，请使用 'iqr' 或 'zscore'")


if __name__ == '__main__':
    # 测试代码
    print("数据加载器模块测试")
    print("-" * 40)
    print("validate_data: 函数已实现")
    print("load_csv: 函数已实现")
    print("load_json: 函数已实现")
    print("load_excel: 函数已实现")
    print("load_data: 函数已实现")
    print("handle_missing_values: 函数已实现")
    print("detect_outliers: 函数已实现")