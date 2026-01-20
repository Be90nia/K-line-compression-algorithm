#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
K线数据压缩与AI还原演示程序

该程序演示了如何使用K线压缩器将K线数据压缩，然后使用AI将压缩数据还原为完整K线图。
"""

import os
import sys
import json
import numpy as np
from datetime import datetime
import matplotlib.pyplot as plt
from matplotlib.dates import DateFormatter, date2num
import pandas as pd
from kline_data import KLineData, DynamicDecimalEncoder
from kline_compressor import KLineCompressor, AdvancedKLineCompressor
from kline_restorer import KLineRestorer
from ai_client import AIClient


def plot_kline(original_data: KLineData, restored_data: KLineData, save_path: str = None):
    """
    绘制原始K线和还原后的K线图，添加峰谷标记和差异分析
    
    Args:
        original_data: 原始K线数据
        restored_data: 还原后的K线数据
        save_path: 保存图片的路径，None表示不保存
    """
    print("\n7. 绘制K线图...")
    
    # 将K线数据转换为DataFrame
    original_df = original_data.df.copy()
    restored_df = restored_data.df.copy()
    
    # 确保时间格式正确
    original_df['time'] = original_df.index
    restored_df['time'] = restored_df.index
    
    # 提取峰谷点
    def get_peaks_valleys(df):
        """提取峰谷点"""
        peaks = []
        valleys = []
        for i in range(1, len(df)-1):
            if df['high'].iloc[i] > df['high'].iloc[i-1] and df['high'].iloc[i] > df['high'].iloc[i+1]:
                peaks.append((i, df['high'].iloc[i]))
            if df['low'].iloc[i] < df['low'].iloc[i-1] and df['low'].iloc[i] < df['low'].iloc[i+1]:
                valleys.append((i, df['low'].iloc[i]))
        return peaks, valleys
    
    original_peaks, original_valleys = get_peaks_valleys(original_df)
    restored_peaks, restored_valleys = get_peaks_valleys(restored_df)
    
    # 创建画布
    fig = plt.figure(figsize=(14, 12))
    
    # 设置中文显示
    plt.rcParams['font.sans-serif'] = ['SimHei', 'Arial Unicode MS']
    plt.rcParams['axes.unicode_minus'] = False
    
    # 1. 原始K线图
    ax1 = plt.subplot(3, 1, 1)
    ax1.set_title('原始K线数据', fontsize=14)
    ax1.grid(True, alpha=0.3)
    
    # 绘制原始K线蜡烛图
    original_dates = date2num(original_df.index)
    for i in range(len(original_dates)):
        color = 'green' if original_df['close'].iloc[i] > original_df['open'].iloc[i] else 'red'
        ax1.plot([original_dates[i], original_dates[i]], [original_df['low'].iloc[i], original_df['high'].iloc[i]], color=color, linewidth=1)
        ax1.plot([original_dates[i], original_dates[i]], [original_df['open'].iloc[i], original_df['close'].iloc[i]], color=color, linewidth=2)
    
    # 标记原始数据的峰谷点
    for peak_idx, peak_price in original_peaks:
        ax1.scatter(original_dates[peak_idx], peak_price, color='red', marker='^', s=100, zorder=5, label='峰' if peak_idx == original_peaks[0][0] else "")
    for valley_idx, valley_price in original_valleys:
        ax1.scatter(original_dates[valley_idx], valley_price, color='green', marker='v', s=100, zorder=5, label='谷' if valley_idx == original_valleys[0][0] else "")
    
    ax1.legend()
    
    # 2. 还原后的K线图
    ax2 = plt.subplot(3, 1, 2, sharex=ax1)
    ax2.set_title('还原后的K线数据', fontsize=14)
    ax2.grid(True, alpha=0.3)
    
    # 绘制还原K线蜡烛图
    restored_dates = date2num(restored_df.index)
    for i in range(len(restored_dates)):
        color = 'green' if restored_df['close'].iloc[i] > restored_df['open'].iloc[i] else 'red'
        ax2.plot([restored_dates[i], restored_dates[i]], [restored_df['low'].iloc[i], restored_df['high'].iloc[i]], color=color, linewidth=1)
        ax2.plot([restored_dates[i], restored_dates[i]], [restored_df['open'].iloc[i], restored_df['close'].iloc[i]], color=color, linewidth=2)
    
    # 标记还原数据的峰谷点
    for peak_idx, peak_price in restored_peaks:
        ax2.scatter(restored_dates[peak_idx], peak_price, color='red', marker='^', s=100, zorder=5, label='峰' if peak_idx == restored_peaks[0][0] else "")
    for valley_idx, valley_price in restored_valleys:
        ax2.scatter(restored_dates[valley_idx], valley_price, color='green', marker='v', s=100, zorder=5, label='谷' if valley_idx == restored_valleys[0][0] else "")
    
    ax2.legend()
    
    # 3. 差异分析图
    ax3 = plt.subplot(3, 1, 3, sharex=ax1)
    ax3.set_title('还原差异分析', fontsize=14)
    ax3.grid(True, alpha=0.3)
    
    # 计算收盘价差异
    common_index = original_df.index.intersection(restored_df.index)
    original_close = original_df.loc[common_index]['close']
    restored_close = restored_df.loc[common_index]['close']
    price_diff = restored_close - original_close
    price_diff_pct = (price_diff / original_close) * 100  # 百分比差异
    
    # 绘制价格差异折线图
    diff_dates = date2num(common_index)
    ax3.plot(diff_dates, price_diff_pct, color='blue', label='收盘价百分比差异 (%)')
    ax3.axhline(y=0, color='black', linestyle='--', linewidth=1, alpha=0.5)
    
    # 填充差异区域
    ax3.fill_between(diff_dates, price_diff_pct, 0, where=(price_diff_pct > 0), color='red', alpha=0.3)
    ax3.fill_between(diff_dates, price_diff_pct, 0, where=(price_diff_pct < 0), color='green', alpha=0.3)
    
    # 添加价格范围标记
    original_min = original_df['close'].min()
    original_max = original_df['close'].max()
    restored_min = restored_df['close'].min()
    restored_max = restored_df['close'].max()
    
    ax3.text(0.01, 0.95, f'原始价格范围: {original_min:.2f} - {original_max:.2f}', transform=ax3.transAxes, fontsize=10, color='black')
    ax3.text(0.01, 0.85, f'还原价格范围: {restored_min:.2f} - {restored_max:.2f}', transform=ax3.transAxes, fontsize=10, color='black')
    
    # 添加峰谷数量标记
    ax3.text(0.01, 0.75, f'原始峰数量: {len(original_peaks)}, 谷数量: {len(original_valleys)}', transform=ax3.transAxes, fontsize=10, color='black')
    ax3.text(0.01, 0.65, f'还原峰数量: {len(restored_peaks)}, 谷数量: {len(restored_valleys)}', transform=ax3.transAxes, fontsize=10, color='black')
    
    ax3.legend()
    ax3.set_ylabel('百分比差异 (%)')
    ax3.set_xlabel('时间')
    
    # 设置日期格式
    date_formatter = DateFormatter('%Y-%m-%d %H:%M')
    ax3.xaxis.set_major_formatter(date_formatter)
    fig.autofmt_xdate()  # 自动调整x轴日期格式
    
    # 调整布局
    plt.tight_layout()
    plt.subplots_adjust(hspace=0.3)
    
    # 保存图片
    if save_path:
        plt.savefig(os.path.join(save_path, 'kline_comparison.png'), dpi=300, bbox_inches='tight')
        print(f"   ✓ K线图已保存到: {os.path.join(save_path, 'kline_comparison.png')}")
    
    # 显示图片
    plt.show()
    print("   ✓ K线图绘制完成")
    print()


def print_banner():
    """打印程序横幅"""
    print("=" * 60)
    print("          K线数据压缩与AI还原演示")
    print("=" * 60)
    print()


def generate_sample_data():
    """
    生成样本K线数据
    
    Returns:
        KLineData: 生成的K线数据对象
    """
    print("1. 生成样本K线数据...")
    
    # 生成24小时的小时线数据
    kline_data = KLineData.generate_sample_data(
        start_time='2023-01-01 00:00:00',
        end_time='2023-01-02 00:00:00',
        interval='1h',
        volatility=0.02
    )
    
    print(f"   ✓ 生成完成，共 {len(kline_data.data)} 条K线")
    print(f"   ✓ 时间范围: {kline_data.get_time_range()[0]} 到 {kline_data.get_time_range()[1]}")
    print(f"   ✓ 价格范围: {kline_data.get_price_range()[0]:.2f} 到 {kline_data.get_price_range()[1]:.2f}")
    print()
    
    return kline_data


def compress_data(kline_data, compression_level=5):
    """
    压缩K线数据
    
    Args:
        kline_data: 原始K线数据
        compression_level: 压缩级别，1-10
        
    Returns:
        dict: 压缩结果
    """
    print(f"2. 压缩K线数据 (压缩级别: {compression_level})...")
    
    # 使用标准压缩器
    compressor = KLineCompressor(compression_level=compression_level)
    compressed_result = compressor.compress(kline_data)
    
    # 获取实际的AI提示词（使用restorer生成）
    ai_client = AIClient()
    restorer = KLineRestorer(ai_client)
    actual_prompt = restorer._prepare_prompt(compressed_result)
    
    # 计算压缩比，包含提示词
    compression_ratio = compressor.calculate_compression_ratio(kline_data, compressed_result, actual_prompt)
    
    # 获取完整的压缩信息
    compression_info = compressor.get_compression_info(kline_data, compressed_result, actual_prompt)
    
    # 计算原始数据的token量
    original_text = str(kline_data.data)
    original_tokens = compressor.count_tokens(original_text)
    
    print(f"   ✓ 压缩完成")
    print(f"   ✓ 原始数据大小: {compression_info['original_size_bytes']:,} 字节")
    print(f"   ✓ 原始数据token量: {original_tokens:,}")
    print(f"   ✓ 压缩后大小: {compression_info['compressed_size_bytes']:,} 字节")
    print(f"   ✓ 提示词大小: {compression_info['prompt_size_bytes']:,} 字节")
    print(f"   ✓ 总数据大小: {compression_info['total_size_bytes']:,} 字节")
    print(f"   ✓ 总token量: {compression_info['total_tokens']:,}")
    print(f"   ✓ 压缩比: {compression_ratio:.2f}x")
    print(f"   ✓ Token节省率: {(1 - compression_info['total_tokens'] / original_tokens) * 100:.1f}%")
    print(f"   ✓ 压缩数据: {compressed_result['compressed_data'][:100]}...")
    print()
    
    return compressed_result


def restore_data(compressed_result):
    """
    使用AI还原K线数据

    Args:
        compressed_result: 压缩结果

    Returns:
        KLineData: 还原后的K线数据
    """
    print("3. 使用AI还原K线数据...")

    try:
        # 创建AI客户端
        ai_client = AIClient()
        
        # 创建还原器
        restorer = KLineRestorer(ai_client)
        
        # 只使用AI还原
        restored_data = restorer.restore(compressed_result)
        
        if restored_data:
            print(f"   ✓ AI还原完成，共 {len(restored_data.data)} 条K线")
            print(f"   ✓ 还原时间范围: {restored_data.get_time_range()[0]} 到 {restored_data.get_time_range()[1]}")
            print(f"   ✓ 还原价格范围: {restored_data.get_price_range()[0]:.2f} 到 {restored_data.get_price_range()[1]:.2f}")
            print()
            return restored_data
        else:
            print("   ✗ AI还原失败")
            print()
            return None

    except Exception as e:
        print(f"   ✗ 还原过程中发生错误: {e}")
        print()
        return None


def evaluate_restoration(original_data, restored_data):
    """
    评估还原效果
    
    Args:
        original_data: 原始K线数据
        restored_data: 还原后的K线数据
        
    Returns:
        dict: 评估结果
    """
    print("4. 评估还原效果...")
    
    # 创建还原器实例以使用评估功能
    ai_client = AIClient()
    restorer = KLineRestorer(ai_client)
    
    # 评估还原效果
    evaluation = restorer.evaluate_restoration(original_data, restored_data)
    
    # 打印评估结果
    print("   还原评估结果:")
    print(f"   ✓ 价格相似度: {evaluation['price_similarity']:.4f}")
    print(f"   ✓ 趋势相似度: {evaluation['trend_similarity']:.4f}")
    print(f"   ✓ 波动率相似度: {evaluation['volatility_similarity']:.4f}")
    print(f"   ✓ 峰谷匹配度: {evaluation['peak_valley_match']:.4f}")
    print(f"   ✓ 价格范围匹配度: {evaluation['range_coverage']:.4f}")
    print(f"   ✓ 长度一致性: {evaluation['length_consistency']:.4f}")
    print(f"   ✓ 综合评分: {evaluation['overall_score']:.4f}")
    print()
    
    # 生成详细报告
    report = restorer.generate_restoration_report(original_data, restored_data)
    
    return evaluation, report


def save_results(original_data, compressed_result, restored_data, evaluation):
    """
    保存结果到文件，确保所有数据类型可JSON序列化

    Args:
        original_data: 原始K线数据
        compressed_result: 压缩结果
        restored_data: 还原后的K线数据
        evaluation: 评估结果
    
    Returns:
        保存结果的目录路径
    """
    print("5. 保存结果到文件...")
    
    # 创建结果目录
    result_dir = f"results_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    os.makedirs(result_dir, exist_ok=True)
    
    # 保存原始数据
    with open(os.path.join(result_dir, "original_data.json"), "w") as f:
        json.dump(original_data.to_dict(dynamic_decimals=True), f, indent=2, ensure_ascii=False, cls=DynamicDecimalEncoder)
    
    # 保存压缩结果，确保所有数据类型可序列化
    compressed_result_serializable = compressed_result.copy()
    # 转换元数据中的numpy类型为Python原生类型
    if 'metadata' in compressed_result_serializable:
        for key, value in compressed_result_serializable['metadata'].items():
            if isinstance(value, np.integer):
                compressed_result_serializable['metadata'][key] = int(value)
            elif isinstance(value, np.floating):
                compressed_result_serializable['metadata'][key] = float(value)
    # 转换参数中的numpy类型
    if 'params' in compressed_result_serializable:
        for key, value in compressed_result_serializable['params'].items():
            if isinstance(value, np.integer):
                compressed_result_serializable['params'][key] = int(value)
            elif isinstance(value, np.floating):
                compressed_result_serializable['params'][key] = float(value)
    
    with open(os.path.join(result_dir, "compressed_result.json"), "w") as f:
        json.dump(compressed_result_serializable, f, indent=2, ensure_ascii=False)
    
    # 保存还原数据
    if restored_data:
        with open(os.path.join(result_dir, "restored_data.json"), "w") as f:
            json.dump(restored_data.to_dict(dynamic_decimals=True), f, indent=2, ensure_ascii=False, cls=DynamicDecimalEncoder)
    
    # 保存评估结果，确保所有数据类型可序列化
    evaluation_serializable = evaluation.copy()
    for key, value in evaluation_serializable.items():
        if isinstance(value, np.integer):
            evaluation_serializable[key] = int(value)
        elif isinstance(value, np.floating):
            evaluation_serializable[key] = float(value)
    
    with open(os.path.join(result_dir, "evaluation.json"), "w") as f:
        json.dump(evaluation_serializable, f, indent=2, ensure_ascii=False)
    
    print(f"   ✓ 结果已保存到目录: {result_dir}")
    print()
    
    return result_dir


def compare_compression_levels(original_data):
    """
    比较不同压缩级别的效果
    
    Args:
        original_data: 原始K线数据
    """
    print("6. 比较不同压缩级别的效果...")
    
    compression_levels = [3, 5, 7]
    results = []
    ai_client = AIClient()
    restorer = KLineRestorer(ai_client)
    
    # 计算原始数据的token量
    original_text = str(original_data.data)
    original_size = len(original_text.encode('utf-8'))
    original_tokens = KLineCompressor().count_tokens(original_text)
    
    for level in compression_levels:
        print(f"   测试压缩级别 {level}...")
        
        # 压缩数据
        compressor = KLineCompressor(compression_level=level)
        compressed_result = compressor.compress(original_data)
        
        # 获取实际提示词
        actual_prompt = restorer._prepare_prompt(compressed_result)
        
        # 计算压缩比，包含提示词
        compression_ratio = compressor.calculate_compression_ratio(original_data, compressed_result, actual_prompt)
        
        # 获取压缩信息
        compression_info = compressor.get_compression_info(original_data, compressed_result, actual_prompt)
        
        results.append({
            'level': level,
            'compression_ratio': compression_ratio,
            'compressed_size': compression_info['compressed_size_bytes'],
            'prompt_size': compression_info['prompt_size_bytes'],
            'total_size': compression_info['total_size_bytes'],
            'total_tokens': compression_info['total_tokens'],
            'token_saving': original_tokens - compression_info['total_tokens'],
            'token_saving_pct': (1 - compression_info['total_tokens'] / original_tokens) * 100
        })
    
    # 打印比较结果
    print()
    print("   压缩级别比较结果:")
    print("   " + "-" * 80)
    print("   | 压缩级别 | 压缩比   | 总数据大小 | 总token量 | Token节省率 |")
    print("   " + "-" * 80)
    
    for result in results:
        print(f"   | {result['level']:^9} | {result['compression_ratio']:^7.2f}x | {result['total_size']:^11,} | {result['total_tokens']:^10,} | {result['token_saving_pct']:^11.1f}% |")
    
    print("   " + "-" * 80)
    print(f"   原始数据: {original_size:,} 字节, {original_tokens:,} tokens")
    print()


def main():
    """主函数"""
    print_banner()
    
    try:
        # 1. 生成样本数据
        original_data = generate_sample_data()
        
        # 2. 选择压缩级别（用户要求使用压缩级别5）
        compression_level = 5  # 用户要求的压缩级别
        
        # 3. 压缩数据
        compressed_result = compress_data(original_data, compression_level)
        
        # 4. 使用AI API还原K线数据
        restored_data = restore_data(compressed_result)
        
        if restored_data:
            # 6. 评估还原效果
            evaluation, report = evaluate_restoration(original_data, restored_data)
            
            # 7. 保存结果
            save_path = save_results(original_data, compressed_result, restored_data, evaluation)
            
            # 8. 绘制K线图
            plot_kline(original_data, restored_data, save_path)
            
            # 9. 比较不同压缩级别的效果
            compare_compression_levels(original_data)
            
            # 10. 打印总结
            print("=" * 60)
            print("演示完成！")
            print("=" * 60)
            print(f"原始数据: {len(original_data.data)} 条K线")
            print(f"压缩级别: {compression_level}")
            print(f"压缩比: {KLineCompressor().calculate_compression_ratio(original_data, compressed_result):.2f}x")
            print(f"综合还原评分: {evaluation['overall_score']:.4f}")
            print("=" * 60)
        else:
            print("还原失败，无法继续后续步骤。")
            print("请检查配置或网络连接。")
            
    except Exception as e:
        print(f"程序执行过程中发生错误: {e}")
        import traceback
        traceback.print_exc()
        return 1
    
    return 0


if __name__ == "__main__":
    sys.exit(main())
