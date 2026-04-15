"""
HTML可视化报告生成器 - 使用Jinja2模板生成HTML分析报告
"""

import os
import base64
import io
import json
from datetime import datetime
from typing import Dict, List, Optional, Any

import pandas as pd
import numpy as np

try:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import matplotlib.colors as mcolors
except ImportError:
    plt = None

try:
    from jinja2 import Environment, FileSystemLoader, Template
except ImportError:
    Template = None


# 输出图片目录
OUTPUT_IMAGES_DIR = 'output_images'
os.makedirs(OUTPUT_IMAGES_DIR, exist_ok=True)


def _save_plot_to_base64(fig) -> str:
    """将matplotlib图表转换为base64编码的PNG字符串"""
    if plt is None:
        return ""
    buf = io.BytesIO()
    fig.savefig(buf, format='png', dpi=100, bbox_inches='tight')
    buf.seek(0)
    img_base64 = base64.b64encode(buf.read()).decode('utf-8')
    plt.close(fig)
    buf.close()
    return img_base64


def _save_plot_to_file(fig, filename: str) -> str:
    """将matplotlib图表保存到文件，返回文件路径"""
    if plt is None:
        return ""
    filepath = os.path.join(OUTPUT_IMAGES_DIR, filename)
    fig.savefig(filepath, format='png', dpi=100, bbox_inches='tight')
    plt.close(fig)
    return filepath


def generate_vibration_timeseries_chart(
    df: pd.DataFrame,
    specimen_id: str,
    output_path: Optional[str] = None
) -> str:
    """
    生成振动时序图（matplotlib）

    Args:
        df: 含 timestamp, amplitude 的DataFrame
        specimen_id: 标本ID
        output_path: 图片输出路径（可选）

    Returns:
        base64编码的图片数据或文件路径
    """
    if plt is None:
        return ""

    # 筛选该标本的数据
    spec_df = df[df['specimen_id'] == specimen_id].copy()
    if spec_df.empty:
        return ""

    fig, ax = plt.subplots(figsize=(12, 4))

    timestamps = spec_df['timestamp'].values / 1000.0  # 转为秒
    amplitudes = spec_df['amplitude'].values

    # 绘制时序图
    ax.plot(timestamps, amplitudes, 'b-', linewidth=0.8, alpha=0.8)
    ax.fill_between(timestamps, amplitudes, alpha=0.3)

    # 高亮异常区域（振幅超过阈值）
    threshold = 1.5
    abnormal_mask = np.abs(amplitudes) > threshold
    if np.any(abnormal_mask):
        ax.scatter(timestamps[abnormal_mask], amplitudes[abnormal_mask],
                   c='red', s=20, zorder=5, label=f'异常 (>±{threshold}g)')

    ax.axhline(y=threshold, color='r', linestyle='--', alpha=0.5, label=f'上限 ({threshold}g)')
    ax.axhline(y=-threshold, color='r', linestyle='--', alpha=0.5)

    ax.set_xlabel('时间 (秒)')
    ax.set_ylabel('振幅 (g)')
    ax.set_title(f'标本 {specimen_id} 振动时序图')
    ax.legend(loc='upper right', fontsize=8)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()

    if output_path:
        result = _save_plot_to_file(fig, output_path)
    else:
        result = _save_plot_to_base64(fig)

    return result


def generate_spectrum_heatmap(
    spectrum_data: List[Dict[str, Any]],
    output_path: Optional[str] = None
) -> str:
    """
    生成频谱热力图（matplotlib）

    Args:
        spectrum_data: 频谱数据字典列表，每个元素含 dominant_frequency, spectral_centroid, low_freq_ratio, mid_freq_ratio, high_freq_ratio
        output_path: 图片输出路径（可选）

    Returns:
        base64编码的图片数据或文件路径
    """
    if plt is None or not spectrum_data:
        return ""

    # 提取各频带能量比
    n_windows = len(spectrum_data)
    low_ratio = [d.get('low_freq_ratio', 0) for d in spectrum_data]
    mid_ratio = [d.get('mid_freq_ratio', 0) for d in spectrum_data]
    high_ratio = [d.get('high_freq_ratio', 0) for d in spectrum_data]

    # 构建热力图数据
    heatmap_data = np.array([low_ratio, mid_ratio, high_ratio])

    fig, ax = plt.subplots(figsize=(12, 4))

    # 绘制热力图
    im = ax.imshow(heatmap_data, aspect='auto', cmap='YlOrRd', vmin=0, vmax=1)

    # 设置标签
    ax.set_yticks([0, 1, 2])
    ax.set_yticklabels(['低频 (0-100Hz)', '中频 (100-300Hz)', '高频 (>300Hz)'])
    ax.set_xlabel('窗口索引')
    ax.set_title('频谱能量热力图')

    # 颜色条
    cbar = plt.colorbar(im, ax=ax)
    cbar.set_label('能量占比')

    plt.tight_layout()

    if output_path:
        result = _save_plot_to_file(fig, output_path)
    else:
        result = _save_plot_to_base64(fig)

    return result


def generate_spc_control_chart(
    spc_data: List[Dict],
    specimen_id: str,
    output_path: Optional[str] = None
) -> str:
    """
    生成SPC控制图（matplotlib）

    Args:
        spc_data: SPC数据列表，每项含 index, value, x_bar, ucl, lcl, is_out_of_control
        specimen_id: 标本ID
        output_path: 图片输出路径（可选）

    Returns:
        base64编码的图片数据或文件路径
    """
    if plt is None or not spc_data:
        return ""

    indices = [d['index'] for d in spc_data]
    values = [d['value'] for d in spc_data]
    ucl_values = [d.get('ucl', 0) for d in spc_data]
    lcl_values = [d.get('lcl', 0) for d in spc_data]
    x_bar_values = [d.get('x_bar', 0) for d in spc_data]
    out_of_control = [d.get('is_out_of_control', False) for d in spc_data]

    fig, ax = plt.subplots(figsize=(12, 4))

    # 绘制控制限线和中心线
    ax.axhline(y=x_bar_values[0] if x_bar_values else 0, color='g', linestyle='-',
               linewidth=1.5, label='中心线 (X-bar)')
    ax.plot(indices, ucl_values, 'r--', linewidth=1, label='UCL (控制上限)')
    ax.plot(indices, lcl_values, 'r--', linewidth=1, label='LCL (控制下限)')

    # 绘制数据点
    in_control_indices = [i for i, oc in zip(indices, out_of_control) if not oc]
    in_control_values = [v for v, oc in zip(values, out_of_control) if not oc]
    out_of_control_indices = [i for i, oc in zip(indices, out_of_control) if oc]
    out_of_control_values = [v for v, oc in zip(values, out_of_control) if oc]

    ax.plot(in_control_indices, in_control_values, 'b-', linewidth=0.8, alpha=0.7)
    ax.scatter(in_control_indices, in_control_values, c='blue', s=15, alpha=0.6)

    if out_of_control_indices:
        ax.scatter(out_of_control_indices, out_of_control_values,
                   c='red', s=50, zorder=5, marker='x', label='漂移点')

    ax.set_xlabel('窗口索引')
    ax.set_ylabel('频谱特征值')
    ax.set_title(f'标本 {specimen_id} SPC控制图')
    ax.legend(loc='upper right', fontsize=8)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()

    if output_path:
        result = _save_plot_to_file(fig, output_path)
    else:
        result = _save_plot_to_base64(fig)

    return result


def generate_risk_distribution_chart(
    risk_scores: List[float],
    output_path: Optional[str] = None
) -> str:
    """
    生成溶血风险分布直方图

    Args:
        risk_scores: 溶血概率列表
        output_path: 图片输出路径（可选）

    Returns:
        base64编码的图片数据或文件路径
    """
    if plt is None or not risk_scores:
        return ""

    fig, ax = plt.subplots(figsize=(8, 4))

    # 绘制直方图
    n, bins, patches = ax.hist(risk_scores, bins=20, edgecolor='black', alpha=0.7)

    # 高风险区域（>0.5）用红色标注
    for i, patch in enumerate(patches):
        bin_center = (bins[i] + bins[i+1]) / 2
        if bin_center > 0.5:
            patch.set_facecolor('red')
            patch.set_alpha(0.7)

    ax.axvline(x=0.5, color='orange', linestyle='--', linewidth=2, label='风险阈值 (0.5)')
    ax.set_xlabel('溶血概率')
    ax.set_ylabel('标本数量')
    ax.set_title('溶血风险分布')
    ax.legend()
    ax.grid(True, alpha=0.3)

    plt.tight_layout()

    if output_path:
        result = _save_plot_to_file(fig, output_path)
    else:
        result = _save_plot_to_base64(fig)

    return result


def generate_attribution_radar_chart(
    attribution: Dict[str, float],
    specimen_id: str,
    output_path: Optional[str] = None
) -> str:
    """
    生成归因雷达图

    Args:
        attribution: 归因字典，含 amplitude_factor, frequency_factor, duration_factor, spc_drift_factor
        specimen_id: 标本ID
        output_path: 图片输出路径（可选）

    Returns:
        base64编码的图片数据或文件路径
    """
    if plt is None or not attribution:
        return ""

    # 归因维度
    categories = ['振幅异常', '频率异常', '持续时间', 'SPC漂移']
    keys = ['amplitude_factor', 'frequency_factor', 'duration_factor', 'spc_drift_factor']
    values = [attribution.get(k, 0) for k in keys]

    # 闭合雷达图（首尾相连）
    values_closed = values + [values[0]]

    # 角度（与闭合后的values长度一致）
    n_categories = len(categories)
    angles = np.linspace(0, 2 * np.pi, n_categories, endpoint=False)
    angles_closed = np.append(angles, angles[0])  # 闭合

    fig, ax = plt.subplots(figsize=(6, 6), subplot_kw=dict(polar=True))

    ax.plot(angles_closed, values_closed, 'o-', linewidth=2, color='#ff6b6b')
    ax.fill(angles_closed, values_closed, alpha=0.25, color='#ff6b6b')

    ax.set_thetagrids(np.degrees(angles), categories)
    ax.set_title(f'标本 {specimen_id} 溶血归因分析', pad=20)
    ax.set_ylim(0, 1)

    plt.tight_layout()

    if output_path:
        result = _save_plot_to_file(fig, output_path)
    else:
        result = _save_plot_to_base64(fig)

    return result


def generate_feature_importance_chart(
    importance: Dict[str, float],
    output_path: Optional[str] = None
) -> str:
    """
    生成特征重要性条形图

    Args:
        importance: 特征重要性字典
        output_path: 图片输出路径（可选）

    Returns:
        base64编码的图片数据或文件路径
    """
    if plt is None or not importance:
        return ""

    # 排序
    sorted_items = sorted(importance.items(), key=lambda x: x[1], reverse=True)
    features = [item[0] for item in sorted_items[:10]]  # 取前10个
    values = [item[1] for item in sorted_items[:10]]

    fig, ax = plt.subplots(figsize=(10, 5))

    colors = plt.cm.RdYlGn(np.linspace(0.2, 0.8, len(features)))[::-1]
    bars = ax.barh(features, values, color=colors)

    ax.set_xlabel('重要性')
    ax.set_title('特征重要性排序 (Top 10)')
    ax.grid(True, alpha=0.3, axis='x')

    # 添加数值标签
    for bar, val in zip(bars, values):
        ax.text(val + 0.01, bar.get_y() + bar.get_height()/2,
                f'{val:.3f}', va='center', fontsize=8)

    plt.tight_layout()

    if output_path:
        result = _save_plot_to_file(fig, output_path)
    else:
        result = _save_plot_to_base64(fig)

    return result


def generate_html_report(
    analysis_results: Dict[str, Any],
    template_path: Optional[str] = None,
    output_path: str = 'report.html'
) -> str:
    """
    生成完整HTML分析报告

    Args:
        analysis_results: 分析结果字典，包含:
            - specimen_ids: 标本ID列表
            - risk_scores: 溶血概率字典 {specimen_id: probability}
            - spc_results: SPC结果字典 {specimen_id: spc_data_list}
            - spectrum_features: 频谱特征字典 {specimen_id: feature_list}
            - drift_events: 漂移事件字典 {specimen_id: events_list}
            - summary: 汇总统计
        template_path: Jinja2模板路径，若为None使用内嵌模板
        output_path: HTML输出路径

    Returns:
        HTML报告文件路径
    """
    # 准备报告数据
    specimen_ids = analysis_results.get('specimen_ids', [])
    risk_scores = analysis_results.get('risk_scores', {})
    spc_results = analysis_results.get('spc_results', {})
    spectrum_features = analysis_results.get('spectrum_features', {})
    drift_events = analysis_results.get('drift_events', {})
    summary = analysis_results.get('summary', {})

    # 生成高风险标本清单
    high_risk_specimens = []
    for spec_id, prob in risk_scores.items():
        if prob >= 0.5:
            hemolysis_label = analysis_results.get('true_labels', {}).get(spec_id, None)
            high_risk_specimens.append({
                'specimen_id': spec_id,
                'probability': prob,
                'drift_count': len(drift_events.get(spec_id, [])),
                'true_label': hemolysis_label
            })

    # 按概率排序
    high_risk_specimens.sort(key=lambda x: x['probability'], reverse=True)

    # 生成各标本的图表
    specimen_charts = {}
    df = analysis_results.get('dataframe', None)

    for spec_id in specimen_ids:
        charts = {}

        # 振动时序图
        if df is not None:
            ts_img = generate_vibration_timeseries_chart(df, spec_id, f'{spec_id}_timeseries.png')
            charts['timeseries'] = ts_img if ts_img else None

        # SPC控制图
        spc_data = spc_results.get(spec_id, [])
        if spc_data:
            spc_img = generate_spc_control_chart(spc_data, spec_id, f'{spec_id}_spc.png')
            charts['spc'] = spc_img if spc_img else None

        # 频谱热力图
        spec_features = spectrum_features.get(spec_id, [])
        if spec_features:
            heatmap_img = generate_spectrum_heatmap(spec_features, f'{spec_id}_heatmap.png')
            charts['heatmap'] = heatmap_img if heatmap_img else None

        # 归因雷达图
        if spec_id in risk_scores and risk_scores[spec_id] >= 0.3:
            # 计算归因（从分析结果获取或计算）
            attribution = analysis_results.get('attributions', {}).get(spec_id, {})
            if attribution:
                radar_img = generate_attribution_radar_chart(attribution, spec_id, f'{spec_id}_radar.png')
                charts['radar'] = radar_img if radar_img else None

        specimen_charts[spec_id] = charts

    # 风险分布图
    risk_dist_img = None
    if risk_scores:
        risk_dist_img = generate_risk_distribution_chart(list(risk_scores.values()))

    # 特征重要性图
    importance_img = None
    overall_importance = analysis_results.get('feature_importance', {})
    if overall_importance:
        importance_img = generate_feature_importance_chart(overall_importance)

    # 数据质量评估
    quality_assessment = None
    quality_table_html = None
    if df is not None and not df.empty:
        sampling_rate = analysis_results.get('sampling_rate', 1000.0)
        quality_assessment = generate_data_quality_assessment(df, sampling_rate)
        quality_table_html = generate_data_quality_table(quality_assessment)

    # 使用Jinja2模板渲染（如果提供了模板路径）
    if template_path and Template is not None and os.path.exists(template_path):
        env = Environment(loader=FileSystemLoader(os.path.dirname(template_path)))
        template = env.get_template(os.path.basename(template_path))

        total_specimens = len(specimen_ids)
        high_risk_count = len([p for p in risk_scores.values() if p >= 0.5])
        medium_risk_count = len([p for p in risk_scores.values() if 0.3 <= p < 0.5])
        average_risk = sum(risk_scores.values()) / len(risk_scores) if risk_scores else 0

        # 预计算切片后的标本图表列表（用于Jinja2模板，Python3 dict.items()不可直接切片）
        specimen_charts_list = list(specimen_charts.items())[:12]

        html_content = template.render(
            total_specimens=total_specimens,
            high_risk_count=high_risk_count,
            medium_risk_count=medium_risk_count,
            average_risk=f'{average_risk:.2%}',
            generated_time=datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            risk_dist_img=risk_dist_img,
            importance_img=importance_img,
            high_risk_specimens=high_risk_specimens[:20],
            specimen_charts=specimen_charts_list,
            risk_scores=risk_scores,
            quality_assessment=quality_assessment,
            quality_table_html=quality_table_html
        )
    else:
        # 回退到内嵌模板
        html_content = _render_html_template(
            specimen_ids=specimen_ids,
            risk_scores=risk_scores,
            high_risk_specimens=high_risk_specimens,
            specimen_charts=specimen_charts,
            risk_dist_img=risk_dist_img,
            importance_img=importance_img,
            summary=summary,
            generated_time=datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        )

    # 保存HTML文件
    with open(output_path, 'w', encoding='utf-8') as f:
        f.write(html_content)

    return output_path


def _render_html_template(
    specimen_ids: List[str],
    risk_scores: Dict[str, float],
    high_risk_specimens: List[Dict],
    specimen_charts: Dict[str, Dict],
    risk_dist_img: Optional[str],
    importance_img: Optional[str],
    summary: Dict[str, Any],
    generated_time: str
) -> str:
    """渲染HTML模板"""

    # 构建HTML
    html = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>检验标本溶血风险分析报告</title>
    <style>
        * {{ box-sizing: border-box; margin: 0; padding: 0; }}
        body {{ font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, 'Helvetica Neue', Arial, sans-serif;
               background-color: #f5f7fa; color: #333; line-height: 1.6; }}
        .container {{ max-width: 1200px; margin: 0 auto; padding: 20px; }}
        .header {{ background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
                   color: white; padding: 30px; border-radius: 10px; margin-bottom: 30px; }}
        .header h1 {{ font-size: 2em; margin-bottom: 10px; }}
        .header .meta {{ opacity: 0.9; font-size: 0.9em; }}
        .summary-cards {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr)); gap: 20px; margin-bottom: 30px; }}
        .card {{ background: white; padding: 20px; border-radius: 10px; box-shadow: 0 2px 10px rgba(0,0,0,0.1); }}
        .card h3 {{ color: #667eea; font-size: 0.9em; text-transform: uppercase; margin-bottom: 10px; }}
        .card .value {{ font-size: 2em; font-weight: bold; color: #333; }}
        .card .value.high-risk {{ color: #e74c3c; }}
        .card .value.medium-risk {{ color: #f39c12; }}
        .card .value.low-risk {{ color: #27ae60; }}
        .section {{ background: white; padding: 25px; border-radius: 10px; box-shadow: 0 2px 10px rgba(0,0,0,0.1); margin-bottom: 20px; }}
        .section h2 {{ color: #667eea; margin-bottom: 20px; padding-bottom: 10px; border-bottom: 2px solid #f0f0f0; }}
        .chart-container {{ text-align: center; margin: 20px 0; }}
        .chart-container img {{ max-width: 100%; height: auto; border-radius: 8px; }}
        table {{ width: 100%; border-collapse: collapse; margin-top: 15px; }}
        th, td {{ padding: 12px 15px; text-align: left; border-bottom: 1px solid #eee; }}
        th {{ background-color: #f8f9fa; color: #667eea; font-weight: 600; }}
        tr:hover {{ background-color: #f8f9fa; }}
        .risk-badge {{ display: inline-block; padding: 4px 12px; border-radius: 20px; font-size: 0.85em; font-weight: bold; }}
        .risk-badge.high {{ background: #ffeaea; color: #e74c3c; }}
        .risk-badge.medium {{ background: #fff4e6; color: #f39c12; }}
        .risk-badge.low {{ background: #eafaf1; color: #27ae60; }}
        .specimen-grid {{ display: grid; grid-template-columns: repeat(auto-fill, minmax(350px, 1fr)); gap: 20px; }}
        .specimen-card {{ border: 1px solid #eee; border-radius: 10px; padding: 15px; background: #fafafa; }}
        .specimen-card h4 {{ color: #667eea; margin-bottom: 10px; }}
        .specimen-card .charts {{ display: grid; gap: 10px; }}
        .specimen-card .charts img {{ width: 100%; height: auto; }}
        .footer {{ text-align: center; padding: 20px; color: #999; font-size: 0.85em; }}
    </style>
</head>
<body>
    <div class="container">
        <div class="header">
            <h1>检验标本物流振动频谱溶血风险分析报告</h1>
            <div class="meta">生成时间: {generated_time}</div>
        </div>

        <div class="summary-cards">
            <div class="card">
                <h3>总标本数</h3>
                <div class="value">{len(specimen_ids)}</div>
            </div>
            <div class="card">
                <h3>高风险标本</h3>
                <div class="value high-risk">{len([p for p in risk_scores.values() if p >= 0.5])}</div>
            </div>
            <div class="card">
                <h3>中风险标本</h3>
                <div class="value medium-risk">{len([p for p in risk_scores.values() if 0.3 <= p < 0.5])}</div>
            </div>
            <div class="card">
                <h3>平均溶血概率</h3>
                <div class="value">{sum(risk_scores.values()) / len(risk_scores) if risk_scores else 0:.2%}</div>
            </div>
        </div>
"""

    # 风险分布图
    if risk_dist_img:
        html += f"""
        <div class="section">
            <h2>溶血风险分布</h2>
            <div class="chart-container">
                <img src="data:image/png;base64,{risk_dist_img}" alt="风险分布">
            </div>
        </div>
"""

    # 特征重要性图
    if importance_img:
        html += f"""
        <div class="section">
            <h2>特征重要性分析</h2>
            <div class="chart-container">
                <img src="data:image/png;base64,{importance_img}" alt="特征重要性">
            </div>
        </div>
"""

    # 高风险标本清单
    if high_risk_specimens:
        html += """
        <div class="section">
            <h2>高风险标本清单</h2>
            <table>
                <thead>
                    <tr>
                        <th>标本ID</th>
                        <th>溶血概率</th>
                        <th>漂移事件数</th>
                        <th>风险等级</th>
                    </tr>
                </thead>
                <tbody>
"""
        for spec in high_risk_specimens[:20]:  # 最多显示20条
            prob = spec['probability']
            if prob >= 0.7:
                risk_class = 'high'
                risk_text = '高危'
            else:
                risk_class = 'medium'
                risk_text = '中危'

            html += f"""
                    <tr>
                        <td>{spec['specimen_id']}</td>
                        <td>{prob:.2%}</td>
                        <td>{spec['drift_count']}</td>
                        <td><span class="risk-badge {risk_class}">{risk_text}</span></td>
                    </tr>
"""
        html += """
                </tbody>
            </table>
        </div>
"""

    # 各标本详细分析
    html += """
        <div class="section">
            <h2>标本详细分析</h2>
            <div class="specimen-grid">
"""

    for spec_id in specimen_ids[:12]:  # 最多显示12个标本卡片
        charts = specimen_charts.get(spec_id, {})
        prob = risk_scores.get(spec_id, 0)

        if prob >= 0.5:
            card_class = 'high'
        elif prob >= 0.3:
            card_class = 'medium'
        else:
            card_class = 'low'

        html += f"""
                <div class="specimen-card">
                    <h4>{spec_id} <span class="risk-badge {card_class}">{prob:.2%}</span></h4>
                    <div class="charts">
"""

        if charts.get('timeseries'):
            html += f"""                        <img src="data:image/png;base64,{charts['timeseries']}" alt="时序图">
"""
        if charts.get('spc'):
            html += f"""                        <img src="data:image/png;base64,{charts['spc']}" alt="SPC控制图">
"""
        if charts.get('heatmap'):
            html += f"""                        <img src="data:image/png;base64,{charts['heatmap']}" alt="频谱热力图">
"""
        if charts.get('radar'):
            html += f"""                        <img src="data:image/png;base64,{charts['radar']}" alt="归因雷达图">
"""

        html += """                    </div>
                </div>
"""

    html += """
            </div>
        </div>

        <div class="footer">
            <p>检验标本物流振动频谱溶血预测系统 | 由AI辅助分析生成</p>
        </div>
    </div>
</body>
</html>
"""

    return html


def generate_specimen_card(
    specimen_data: Dict[str, Any],
    output_dir: str,
    include_alerts: bool = True
) -> str:
    """
    生成单个标本的摘要报告卡（HTML片段）

    Args:
        specimen_data: 标本分析数据，包含:
            - specimen_id: 标本ID
            - probability: 溶血概率
            - spc_data: SPC数据列表
            - spectrum_features: 频谱特征列表
            - attribution: 归因字典
            - dataframe: 原始DataFrame
            - drift_events: 漂移事件列表
            - true_label: 真实标签（可选）
        output_dir: 输出目录
        include_alerts: 是否包含告警信息

    Returns:
        HTML文件路径
    """
    spec_id = specimen_data.get('specimen_id', 'UNKNOWN')
    probability = specimen_data.get('probability', 0)
    spc_data = specimen_data.get('spc_data', [])
    spectrum_features = specimen_data.get('spectrum_features', [])
    attribution = specimen_data.get('attribution', {})
    df = specimen_data.get('dataframe', None)
    drift_events = specimen_data.get('drift_events', [])
    true_label = specimen_data.get('true_label', None)

    # 生成图表
    charts = {}

    if df is not None:
        ts_img = generate_vibration_timeseries_chart(df, spec_id)
        if ts_img:
            charts['timeseries'] = ts_img

    if spc_data:
        spc_img = generate_spc_control_chart(spc_data, spec_id)
        if spc_img:
            charts['spc'] = spc_img

    if spectrum_features:
        heatmap_img = generate_spectrum_heatmap(spectrum_features)
        if heatmap_img:
            charts['heatmap'] = heatmap_img

    if attribution:
        radar_img = generate_attribution_radar_chart(attribution, spec_id)
        if radar_img:
            charts['radar'] = radar_img

    # 风险等级
    if probability >= 0.5:
        risk_class = 'high'
        risk_text = '高危'
    elif probability >= 0.3:
        risk_class = 'medium'
        risk_text = '中危'
    else:
        risk_class = 'low'
        risk_text = '低危'

    # 告警信息
    alert_html = ''
    if include_alerts and probability >= 0.3:
        alert_items = []
        if probability >= 0.5:
            alert_items.append(f'<span class="alert-tag critical">⚠ 溶血概率 {probability:.2%}，建议复查</span>')
        if drift_events and len(drift_events) > 0:
            alert_items.append(f'<span class="alert-tag warning">检测到 {len(drift_events)} 个SPC漂移事件</span>')
        if attribution:
            # 找出主要归因因子
            max_factor = max(attribution.items(), key=lambda x: x[1] if isinstance(x[1], (int, float)) else 0, default=('', 0))
            if isinstance(max_factor[1], (int, float)) and max_factor[1] > 0.3:
                factor_names = {
                    'amplitude_factor': '振幅异常',
                    'frequency_factor': '频率异常',
                    'duration_factor': '持续时间过长',
                    'spc_drift_factor': 'SPC漂移'
                }
                alert_items.append(f'<span class="alert-tag info">主要归因: {factor_names.get(max_factor[0], max_factor[0])}</span>')

        if alert_items:
            alert_html = '<div class="card-alerts">' + ''.join(alert_items) + '</div>'

    # 元信息
    meta_items = []
    if true_label is not None:
        match_icon = '✓' if bool(true_label) == (probability >= 0.5) else '✗'
        match_class = 'match' if match_icon == '✓' else 'mismatch'
        meta_items.append(f'<span class="meta-tag {match_class}">预测{"正确" if match_icon == "✓" else "偏差"}</span>')
    if drift_events:
        meta_items.append(f'<span class="meta-tag">漂移事件: {len(drift_events)}</span>')
    meta_html = '<div class="card-meta">' + ''.join(meta_items) + '</div>' if meta_items else ''

    # 渲染卡片HTML
    html = f"""<div class="specimen-card" data-specimen="{spec_id}" data-risk="{risk_class}">
    <h4>{spec_id} <span class="risk-badge {risk_class}">{risk_text} ({probability:.2%})</span></h4>
    {meta_html}
    {alert_html}
    <div class="charts">
"""

    for chart_type, chart_data in charts.items():
        chart_labels = {
            'timeseries': '振动时序图',
            'spc': 'SPC控制图',
            'heatmap': '频谱热力图',
            'radar': '归因雷达图'
        }
        if chart_data:
            html += f'<div class="chart-item"><label>{chart_labels.get(chart_type, chart_type)}</label><img src="data:image/png;base64,{chart_data}" alt="{chart_type}"></div>\n'

    html += """    </div>
</div>"""

    # 保存
    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, f'{spec_id}_card.html')
    with open(output_path, 'w', encoding='utf-8') as f:
        f.write(html)

    return output_path


def generate_standalone_specimen_report(
    specimen_data: Dict[str, Any],
    output_path: str
) -> str:
    """
    生成单个标本的独立完整HTML报告页面

    Args:
        specimen_data: 标本分析数据
        output_path: 输出HTML文件路径

    Returns:
        HTML文件路径
    """
    spec_id = specimen_data.get('specimen_id', 'UNKNOWN')
    probability = specimen_data.get('probability', 0)
    spc_data = specimen_data.get('spc_data', [])
    spectrum_features = specimen_data.get('spectrum_features', [])
    attribution = specimen_data.get('attribution', {})
    df = specimen_data.get('dataframe', None)
    drift_events = specimen_data.get('drift_events', [])
    true_label = specimen_data.get('true_label', None)

    # 生成图表
    charts = {}
    if df is not None:
        ts_img = generate_vibration_timeseries_chart(df, spec_id)
        if ts_img:
            charts['timeseries'] = ('振动时序图', ts_img)

    if spc_data:
        spc_img = generate_spc_control_chart(spc_data, spec_id)
        if spc_img:
            charts['spc'] = ('SPC控制图', spc_img)

    if spectrum_features:
        heatmap_img = generate_spectrum_heatmap(spectrum_features)
        if heatmap_img:
            charts['heatmap'] = ('频谱热力图', heatmap_img)

    if attribution:
        radar_img = generate_attribution_radar_chart(attribution, spec_id)
        if radar_img:
            charts['radar'] = ('归因雷达图', radar_img)

    # 风险等级
    if probability >= 0.5:
        risk_class = 'high'
        risk_text = '高危'
    elif probability >= 0.3:
        risk_class = 'medium'
        risk_text = '中危'
    else:
        risk_class = 'low'
        risk_text = '低危'

    # 生成告警和建议
    alerts = []
    if probability >= 0.7:
        alerts.append(('critical', f'溶血概率 {probability:.2%}，建议立即复查'))
    elif probability >= 0.5:
        alerts.append(('warning', f'溶血概率 {probability:.2%}，建议密切关注'))
    if drift_events and len(drift_events) > 3:
        alerts.append(('warning', f'检测到 {len(drift_events)} 个SPC漂移事件，振动异常'))
    if attribution:
        sorted_factors = sorted(attribution.items(), key=lambda x: x[1] if isinstance(x[1], (int, float)) else 0, reverse=True)
        top_factor = sorted_factors[0] if sorted_factors else ('', 0)
        if isinstance(top_factor[1], (int, float)) and top_factor[1] > 0.35:
            factor_names = {
                'amplitude_factor': '振幅异常是主要风险因子',
                'frequency_factor': '频率异常是主要风险因子',
                'duration_factor': '持续时间过长是主要风险因子',
                'spc_drift_factor': 'SPC漂移是主要风险因子'
            }
            alerts.append(('info', factor_names.get(top_factor[0], f'{top_factor[0]}贡献最大')))

    alerts_html = ''
    if alerts:
        alerts_html = '<div class="alerts-section">'
        for level, msg in alerts:
            alerts_html += f'<div class="alert-item {level}">{msg}</div>'
        alerts_html += '</div>'

    # 归因详情
    attribution_details = ''
    if attribution:
        factor_names_cn = {
            'amplitude_factor': '振幅异常',
            'frequency_factor': '频率异常',
            'duration_factor': '持续时间',
            'spc_drift_factor': 'SPC漂移'
        }
        attribution_details = '<div class="attribution-section"><h3>归因分析</h3><table>'
        for key, val in attribution.items():
            if isinstance(val, (int, float)):
                pct = val * 100
                bar_width = min(100, pct)
                factor_name = factor_names_cn.get(key, key)
                attribution_details += f'''<tr>
                    <td>{factor_name}</td>
                    <td><div class="attribution-bar"><div class="attribution-fill" style="width:{bar_width}%"></div></div></td>
                    <td>{pct:.1f}%</td>
                </tr>'''
        attribution_details += '</table></div>'

    # 真实标签对比
    label_comparison = ''
    if true_label is not None:
        pred_correct = (true_label == 1) == (probability >= 0.5)
        label_comparison = f'''<div class="label-comparison">
        <span class="label-item">真实标签: {'溶血' if true_label else '正常'}</span>
        <span class="label-item">预测结果: {'溶血' if probability >= 0.5 else '正常'}</span>
        <span class="label-item {'correct' if pred_correct else 'wrong'}">{'预测正确' if pred_correct else '预测偏差'}</span>
    </div>'''

    generated_time = datetime.now().strftime('%Y-%m-%d %H:%M:%S')

    html = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>标本 {spec_id} 溶血风险分析报告</title>
    <style>
        * {{ box-sizing: border-box; margin: 0; padding: 0; }}
        body {{ font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
               background-color: #f5f7fa; color: #333; line-height: 1.6; }}
        .container {{ max-width: 1000px; margin: 0 auto; padding: 20px; }}
        .header {{ background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
                   color: white; padding: 30px; border-radius: 10px; margin-bottom: 30px; }}
        .header h1 {{ font-size: 1.8em; margin-bottom: 10px; }}
        .header .meta {{ opacity: 0.9; font-size: 0.9em; }}
        .specimen-id {{ font-size: 2em; font-weight: bold; margin-bottom: 15px; }}
        .risk-score {{ display: inline-block; padding: 10px 25px; border-radius: 25px;
                       font-size: 1.2em; font-weight: bold; margin: 10px 0; }}
        .risk-score.high {{ background: #ffeaea; color: #e74c3c; }}
        .risk-score.medium {{ background: #fff4e6; color: #f39c12; }}
        .risk-score.low {{ background: #eafaf1; color: #27ae60; }}
        .section {{ background: white; padding: 25px; border-radius: 10px;
                    box-shadow: 0 2px 10px rgba(0,0,0,0.1); margin-bottom: 20px; }}
        .section h2 {{ color: #667eea; margin-bottom: 15px; padding-bottom: 10px;
                       border-bottom: 2px solid #f0f0f0; }}
        .section h3 {{ color: #555; margin-bottom: 10px; font-size: 1.1em; }}
        .chart-item {{ margin-bottom: 20px; }}
        .chart-item label {{ display: block; font-weight: 600; color: #555; margin-bottom: 8px; }}
        .chart-item img {{ max-width: 100%; height: auto; border-radius: 8px; }}
        .alerts-section {{ margin-bottom: 20px; }}
        .alert-item {{ padding: 12px 15px; border-radius: 8px; margin-bottom: 8px; font-weight: 500; }}
        .alert-item.critical {{ background: #ffeaea; color: #c0392b; border-left: 4px solid #e74c3c; }}
        .alert-item.warning {{ background: #fff4e6; color: #d35400; border-left: 4px solid #f39c12; }}
        .alert-item.info {{ background: #eaf4fb; color: #2980b9; border-left: 4px solid #3498db; }}
        .attribution-section table {{ width: 100%; border-collapse: collapse; margin-top: 10px; }}
        .attribution-section td {{ padding: 8px 12px; border-bottom: 1px solid #eee; }}
        .attribution-section td:first-child {{ width: 120px; }}
        .attribution-section td:last-child {{ width: 60px; text-align: right; }}
        .attribution-bar {{ background: #f0f0f0; border-radius: 4px; height: 20px; overflow: hidden; }}
        .attribution-fill {{ background: linear-gradient(90deg, #667eea, #764ba2); height: 100%; border-radius: 4px; }}
        .label-comparison {{ display: flex; gap: 20px; align-items: center; flex-wrap: wrap; }}
        .label-item {{ padding: 8px 16px; background: #f0f0f0; border-radius: 6px; }}
        .label-item.correct {{ background: #eafaf1; color: #27ae60; }}
        .label-item.wrong {{ background: #ffeaea; color: #e74c3c; }}
        .meta-tags {{ display: flex; gap: 10px; flex-wrap: wrap; margin-top: 10px; }}
        .meta-tag {{ padding: 4px 10px; background: #f0f0f0; border-radius: 4px; font-size: 0.85em; }}
        .footer {{ text-align: center; padding: 20px; color: #999; font-size: 0.85em; }}
    </style>
</head>
<body>
    <div class="container">
        <div class="header">
            <h1>检验标本溶血风险分析报告</h1>
            <div class="specimen-id">{spec_id}</div>
            <div class="meta">生成时间: {generated_time}</div>
            <div class="risk-score {risk_class}">{risk_text} - {probability:.2%}</div>
        </div>

        {alerts_html}

        {label_comparison}

        <div class="section">
            <h2>图表分析</h2>
"""

    for chart_type, (chart_label, chart_data) in charts.items():
        html += f"""            <div class="chart-item">
                <label>{chart_label}</label>
                <img src="data:image/png;base64,{chart_data}" alt="{chart_type}">
            </div>
"""

    html += f"""        </div>

        {attribution_details}

        <div class="footer">
            <p>检验标本物流振动频谱溶血预测系统 | 标本级别分析报告</p>
        </div>
    </div>
</body>
</html>"""

    with open(output_path, 'w', encoding='utf-8') as f:
        f.write(html)

    return output_path


def assemble_multi_specimen_report(
    specimen_cards: List[str],
    summary: Dict[str, Any],
    output_path: str
) -> str:
    """
    组装多标本汇总报告

    Args:
        specimen_cards: 各标本HTML卡片路径列表
        summary: 汇总统计数据
        output_path: 输出HTML路径

    Returns:
        HTML文件路径
    """
    # 读取各卡片内容
    card_contents = []
    for card_path in specimen_cards:
        if os.path.exists(card_path):
            with open(card_path, 'r', encoding='utf-8') as f:
                card_contents.append(f.read())

    # 生成汇总报告
    generated_time = datetime.now().strftime('%Y-%m-%d %H:%M:%S')

    html = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
    <meta charset="UTF-8">
    <title>多标本汇总报告</title>
    <style>
        body {{ font-family: Arial, sans-serif; margin: 20px; background-color: #f5f7fa; }}
        .header {{ background: #667eea; color: white; padding: 20px; border-radius: 10px; margin-bottom: 20px; }}
        .summary {{ display: grid; grid-template-columns: repeat(3, 1fr); gap: 15px; margin-bottom: 20px; }}
        .summary-card {{ background: white; padding: 15px; border-radius: 8px; text-align: center; }}
        .cards-grid {{ display: grid; grid-template-columns: repeat(auto-fill, minmax(350px, 1fr)); gap: 20px; }}
    </style>
</head>
<body>
    <div class="header">
        <h1>检验标本溶血风险汇总报告</h1>
        <p>生成时间: {generated_time}</p>
        <p>标本总数: {len(card_contents)}</p>
    </div>
    <div class="summary">
        <div class="summary-card">
            <h3>高风险</h3>
            <p>{summary.get('high_risk_count', 0)}</p>
        </div>
        <div class="summary-card">
            <h3>中风险</h3>
            <p>{summary.get('medium_risk_count', 0)}</p>
        </div>
        <div class="summary-card">
            <h3>低风险</h3>
            <p>{summary.get('low_risk_count', 0)}</p>
        </div>
    </div>
    <div class="cards-grid">
        {''.join(card_contents)}
    </div>
</body>
</html>"""

    with open(output_path, 'w', encoding='utf-8') as f:
        f.write(html)

    return output_path


def generate_data_quality_assessment(
    df: pd.DataFrame,
    sampling_rate: float = 1000.0
) -> Dict[str, Any]:
    """
    生成数据质量评估报告

    Args:
        df: 原始数据DataFrame
        sampling_rate: 采样率

    Returns:
        质量评估结果字典
    """
    results = {
        'total_specimens': df['specimen_id'].nunique(),
        'total_records': len(df),
        'sampling_rate_stable': True,
        'missing_timestamps': False,
        'noise_anomalies': False,
        'quality_score': 100,
        'issues': []
    }

    # 检查采样率稳定性
    for spec_id in df['specimen_id'].unique()[:5]:  # 抽样检查
        spec_df = df[df['specimen_id'] == spec_id].sort_values('timestamp')
        if len(spec_df) > 1:
            intervals = spec_df['timestamp'].diff().dropna()
            interval_std = intervals.std()
            interval_mean = intervals.mean()
            if interval_mean > 0 and interval_std / interval_mean > 0.2:
                results['sampling_rate_stable'] = False
                results['issues'].append(f'标本 {spec_id} 采样率不稳定')
                results['quality_score'] -= 10

    # 检查缺失时间戳
    if df['timestamp'].isnull().any():
        results['missing_timestamps'] = True
        results['issues'].append(f'存在 {df["timestamp"].isnull().sum()} 个缺失时间戳')
        results['quality_score'] -= 20

    # 检查异常高频/低频噪声
    amplitude_std = df['amplitude'].std()
    amplitude_mean = df['amplitude'].mean()
    outliers = df[np.abs(df['amplitude'] - amplitude_mean) > 3 * amplitude_std]
    if len(outliers) > len(df) * 0.05:
        results['noise_anomalies'] = True
        results['issues'].append(f'存在 {len(outliers)} 个异常振幅点')
        results['quality_score'] -= 15

    results['quality_score'] = max(0, results['quality_score'])

    return results


def generate_data_quality_table(
    quality_assessment: Dict[str, Any]
) -> str:
    """
    生成数据质量评估表格HTML

    Args:
        quality_assessment: 质量评估结果

    Returns:
        HTML字符串
    """
    quality_score = quality_assessment.get('quality_score', 100)
    if quality_score >= 80:
        score_class = 'low-risk'
        score_text = '优秀'
    elif quality_score >= 60:
        score_class = 'medium-risk'
        score_text = '良好'
    else:
        score_class = 'high-risk'
        score_text = '需改善'

    issues = quality_assessment.get('issues', [])
    total_records = quality_assessment.get('total_records', 0)
    total_specimens = quality_assessment.get('total_specimens', 0)

    html = f"""
        <div style="text-align: center; margin: 20px 0;">
            <span class="risk-badge {score_class}" style="font-size: 1.5em; padding: 10px 30px;">{quality_score}分 - {score_text}</span>
        </div>
        <div class="summary-cards" style="margin-bottom: 20px;">
            <div class="card">
                <h3><i class="bi bi-collection"></i> 总记录数</h3>
                <div class="value">{total_records}</div>
            </div>
            <div class="card">
                <h3><i class="bi bi-vinyl"></i> 标本数</h3>
                <div class="value">{total_specimens}</div>
            </div>
        </div>
        <table class="table table-hover">
            <thead>
                <tr>
                    <th><i class="bi bi-clipboard-check"></i> 检查项</th>
                    <th><i class="bi bi-info-circle"></i> 状态</th>
                </tr>
            </thead>
            <tbody>
                <tr>
                    <td>采样率稳定性</td>
                    <td>
                        {'<span class="badge bg-success"><i class="bi bi-check-circle"></i> 稳定</span>' if quality_assessment.get('sampling_rate_stable') else '<span class="badge bg-warning text-dark"><i class="bi bi-exclamation-triangle"></i> 不稳定</span>'}
                    </td>
                </tr>
                <tr>
                    <td>缺失时间戳</td>
                    <td>
                        {'<span class="badge bg-success"><i class="bi bi-check-circle"></i> 无</span>' if not quality_assessment.get('missing_timestamps') else '<span class="badge bg-danger"><i class="bi bi-x-circle"></i> 存在</span>'}
                    </td>
                </tr>
                <tr>
                    <td>噪声异常</td>
                    <td>
                        {'<span class="badge bg-success"><i class="bi bi-check-circle"></i> 无</span>' if not quality_assessment.get('noise_anomalies') else '<span class="badge bg-danger"><i class="bi bi-x-circle"></i> 存在</span>'}
                    </td>
                </tr>
            </tbody>
        </table>
"""
    if issues:
        html += "<h5><i class='bi bi-exclamation-triangle'></i> 问题列表:</h5><ul class='list-group'>"
        for issue in issues:
            html += f"<li class='list-group-item list-group-item-warning'><i class='bi bi-exclamation-circle'></i> {issue}</li>"
        html += "</ul>"

    return html


def generate_batch_summary_report(
    batch_summary: Dict[str, Any],
    output_path: str = 'batch_summary_report.html'
) -> str:
    """
    生成批量分析汇总报告HTML

    Args:
        batch_summary: 批量分析汇总数据，包含:
            - summary: 统计摘要
            - high_risk_specimens: 高风险标本清单
            - input_files: 输入文件列表（可选）
            - total_files: 总文件数
        output_path: 输出HTML文件路径

    Returns:
        HTML报告文件路径
    """
    summary = batch_summary.get('summary', {})
    high_risk_specimens = batch_summary.get('high_risk_specimens', [])
    input_files = batch_summary.get('input_files', [])
    total_files = batch_summary.get('total_files', 1)

    generated_time = datetime.now().strftime('%Y-%m-%d %H:%M:%S')

    # 风险分布饼图数据
    high_risk = summary.get('high_risk_count', 0)
    medium_risk = summary.get('medium_risk_count', 0)
    low_risk = summary.get('low_risk_count', 0)
    total = summary.get('total_specimens', 0)

    html = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>检验标本溶血风险批量分析报告</title>
    <style>
        * {{ box-sizing: border-box; margin: 0; padding: 0; }}
        body {{ font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, 'Helvetica Neue', Arial, sans-serif;
               background-color: #f5f7fa; color: #333; line-height: 1.6; }}
        .container {{ max-width: 1200px; margin: 0 auto; padding: 20px; }}
        .header {{ background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
                   color: white; padding: 30px; border-radius: 10px; margin-bottom: 30px; }}
        .header h1 {{ font-size: 2em; margin-bottom: 10px; }}
        .header .meta {{ opacity: 0.9; font-size: 0.9em; }}
        .summary-cards {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr)); gap: 20px; margin-bottom: 30px; }}
        .card {{ background: white; padding: 20px; border-radius: 10px; box-shadow: 0 2px 10px rgba(0,0,0,0.1); }}
        .card h3 {{ color: #667eea; font-size: 0.9em; text-transform: uppercase; margin-bottom: 10px; }}
        .card .value {{ font-size: 2em; font-weight: bold; color: #333; }}
        .card .value.high-risk {{ color: #e74c3c; }}
        .card .value.medium-risk {{ color: #f39c12; }}
        .card .value.low-risk {{ color: #27ae60; }}
        .section {{ background: white; padding: 25px; border-radius: 10px; box-shadow: 0 2px 10px rgba(0,0,0,0.1); margin-bottom: 20px; }}
        .section h2 {{ color: #667eea; margin-bottom: 20px; padding-bottom: 10px; border-bottom: 2px solid #f0f0f0; }}
        table {{ width: 100%; border-collapse: collapse; margin-top: 15px; }}
        th, td {{ padding: 12px 15px; text-align: left; border-bottom: 1px solid #eee; }}
        th {{ background-color: #f8f9fa; color: #667eea; font-weight: 600; }}
        tr:hover {{ background-color: #f8f9fa; }}
        .risk-badge {{ display: inline-block; padding: 4px 12px; border-radius: 20px; font-size: 0.85em; font-weight: bold; }}
        .risk-badge.high {{ background: #ffeaea; color: #e74c3c; }}
        .risk-badge.medium {{ background: #fff4e6; color: #f39c12; }}
        .risk-badge.low {{ background: #eafaf1; color: #27ae60; }}
        .file-list {{ background: #f8f9fa; padding: 15px; border-radius: 8px; margin-top: 10px; }}
        .file-list code {{ display: block; padding: 5px 0; color: #555; word-break: break-all; }}
        .footer {{ text-align: center; padding: 20px; color: #999; font-size: 0.85em; }}
        .empty-state {{ text-align: center; padding: 40px; color: #999; }}
    </style>
</head>
<body>
    <div class="container">
        <div class="header">
            <h1>检验标本物流振动频谱溶血风险批量分析报告</h1>
            <div class="meta">生成时间: {generated_time}</div>
        </div>

        <div class="summary-cards">
            <div class="card">
                <h3>总标本数</h3>
                <div class="value">{total}</div>
            </div>
            <div class="card">
                <h3>高风险标本</h3>
                <div class="value high-risk">{high_risk}</div>
            </div>
            <div class="card">
                <h3>中风险标本</h3>
                <div class="value medium-risk">{medium_risk}</div>
            </div>
            <div class="card">
                <h3>低风险标本</h3>
                <div class="value low-risk">{low_risk}</div>
            </div>
            <div class="card">
                <h3>平均溶血概率</h3>
                <div class="value">{summary.get('mean_risk', 0):.2%}</div>
            </div>
            <div class="card">
                <h3>分析文件数</h3>
                <div class="value">{total_files}</div>
            </div>
        </div>
"""

    # 高风险标本清单
    html += """
        <div class="section">
            <h2>高风险标本清单（溶血概率 ≥ 0.5）</h2>
"""
    if high_risk_specimens:
        html += """
            <table>
                <thead>
                    <tr>
                        <th>序号</th>
                        <th>标本ID</th>
                        <th>溶血概率</th>
                        <th>SPC漂移事件数</th>
                        <th>真实标签</th>
                        <th>风险等级</th>
                    </tr>
                </thead>
                <tbody>
"""
        for idx, spec in enumerate(high_risk_specimens, 1):
            prob = spec.get('probability', 0)
            if prob >= 0.7:
                risk_class = 'high'
                risk_text = '高危'
            else:
                risk_class = 'medium'
                risk_text = '中危'

            true_label = spec.get('true_label')
            label_text = '溶血' if true_label == 1 else ('正常' if true_label == 0 else '未知')

            html += f"""
                    <tr>
                        <td>{idx}</td>
                        <td><code>{spec.get('specimen_id', 'N/A')}</code></td>
                        <td>{prob:.2%}</td>
                        <td>{spec.get('drift_count', 0)}</td>
                        <td>{label_text}</td>
                        <td><span class="risk-badge {risk_class}">{risk_text}</span></td>
                    </tr>
"""
        html += """
                </tbody>
            </table>
"""
    else:
        html += """
            <div class="empty-state">未检测到高风险标本</div>
"""

    html += """
        </div>
"""

    # 输入文件列表
    if input_files:
        html += f"""
        <div class="section">
            <h2>分析文件列表</h2>
            <p>共分析 {len(input_files)} 个文件：</p>
            <div class="file-list">
"""
        for f in input_files:
            html += f"                <code>{f}</code>\n"
        html += """
            </div>
        </div>
"""

    html += f"""
        <div class="footer">
            <p>检验标本物流振动频谱溶血预测系统 | 批量分析报告 | {generated_time}</p>
        </div>
    </div>
</body>
</html>
"""

    with open(output_path, 'w', encoding='utf-8') as f:
        f.write(html)

    return output_path
