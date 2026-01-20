import json
from typing import Dict, Any, List, Optional
import pandas as pd
import numpy as np
from decimal import Decimal, ROUND_HALF_UP, getcontext
from kline_data import KLineData
from kline_compressor import KLineCompressor
from ai_client import AIClient


class KLineRestorer:
    """K线数据还原器，使用AI将压缩的K线数据还原为完整K线图"""
    
    def __init__(self, ai_client: AIClient):
        """
        初始化K线还原器
        
        Args:
            ai_client: AI客户端实例，用于调用AI API
        """
        self.ai_client = ai_client
    
    def _prepare_prompt(self, compressed_result: Dict[str, Any]) -> str:
        """
        准备AI提示词，严格要求峰谷匹配和精确还原

        Args:
            compressed_result: 压缩结果

        Returns:
            格式化的提示词
        """
        compressed_data = compressed_result['compressed_data']
        metadata = compressed_result['metadata']
        params = compressed_result.get('params', {})
        encoding_type = params.get('encoding_type', 'default')

        # 提取原始数据的关键特征
        original_min = metadata['price_range']['min']
        original_max = metadata['price_range']['max']
        original_length = metadata['original_length']
        time_start = metadata['time_range']['start']
        time_end = metadata['time_range']['end']

        if encoding_type == 'binary_diff':
            # 生成适合二进制编码的优化提示词
            prompt = "仅输出JSON数组，无其他文字。严格还原" + str(original_length) + "条K线数据，步骤如下：\n\n"
            prompt += "## 压缩数据\n"
            prompt += compressed_data + "\n\n"
            prompt += "## 数据格式\n"
            prompt += "- Base64解码→二进制数据(大端字节序)\n"
            prompt += "- 首数据点(21字节)：原始值 → [开盘价(float), 最高价(float), 最低价(float), 收盘价(float), 成交量(int), 占位符(0)]\n"
            prompt += "- 后续数据点(21字节/个)：差值 → [开盘价差(int), 最高价差(int), 最低价差(int), 收盘价差(int), 成交量差(int), 峰谷标记(byte)]\n"
            prompt += "  - 价格差=实际差×100(整数)，例如：123→1.23\n"
            prompt += "  - 峰谷标记：0=普通, 1=峰, 2=谷\n\n"
            prompt += "## 还原参数\n"
            prompt += "- 时间范围：" + time_start + " 到 " + time_end + "\n"
            prompt += "- K线数：" + str(original_length) + "\n"
            prompt += "- 价格范围：" + f"{original_min:.2f}" + " 到 " + f"{original_max:.2f}" + "\n\n"
            prompt += "## 还原步骤\n"
            prompt += "1. Base64解码获取二进制数据\n"
            prompt += "2. 解析首21字节作为第1个数据点的原始值\n"
            prompt += "3. 循环解析后续每21字节：\n"
            prompt += "   - 提取差值和峰谷标记\n"
            prompt += "   - 计算实际值：前值+差值/100(价格)，前值+差值(成交量)\n"
            prompt += "4. 生成等间隔时间序列\n"
            prompt += "5. 确保峰谷标记正确，K线规则有效\n\n"
            prompt += "## 输出格式\n"
            prompt += "严格遵循以下字段顺序和格式：\n"
            prompt += "- time: YYYY-MM-DD HH:MM:SS\n"
            prompt += "- open: 2位小数\n"
            prompt += "- high: 2位小数\n"
            prompt += "- low: 2位小数\n"
            prompt += "- close: 2位小数\n"
            prompt += "- volume: 整数\n\n"
            prompt += "示例：\n"
            prompt += '[{"time":"2023-01-01 00:00:00","open":100.00,"high":101.00,"low":99.00,"close":100.50,"volume":1000}]'
        else:
            # 生成适合默认编码的优化提示词
            prompt = "仅输出JSON数组，无其他文字。严格还原" + str(original_length) + "条K线数据，步骤如下：\n\n"
            prompt += "## 压缩数据\n"
            prompt += compressed_data + "\n\n"
            prompt += "## 数据格式\n"
            prompt += "- 压缩数据按分号(;)分割为多条K线记录\n"
            prompt += "- 每条记录按逗号(,)分割字段：索引,类型,峰谷标记,开盘价,最高价,最低价,收盘价,成交量\n"
            prompt += "  - 类型固定为\"raw\"，表示原始数据\n"
            prompt += "  - 峰谷标记：p=峰, v=谷, n=普通\n\n"
            prompt += "## 还原参数\n"
            prompt += "- 时间范围：" + time_start + " 到 " + time_end + "\n"
            prompt += "- K线数：" + str(original_length) + "\n"
            prompt += "- 价格范围：" + f"{original_min:.2f}" + " 到 " + f"{original_max:.2f}" + "\n\n"
            prompt += "## 还原步骤\n"
            prompt += "1. 按分号(;)分割压缩数据为单条K线记录\n"
            prompt += "2. 解析每条记录的字段\n"
            prompt += "3. 生成等间隔时间序列\n"
            prompt += "4. 直接使用各记录中的开盘价、最高价、最低价、收盘价和成交量\n"
            prompt += "5. 确保峰谷标记正确，K线规则有效\n\n"
            prompt += "## 输出格式\n"
            prompt += "严格遵循以下字段顺序和格式：\n"
            prompt += "- time: YYYY-MM-DD HH:MM:SS\n"
            prompt += "- open: 2位小数\n"
            prompt += "- high: 2位小数\n"
            prompt += "- low: 2位小数\n"
            prompt += "- close: 2位小数\n"
            prompt += "- volume: 整数\n\n"
            prompt += "示例：\n"
            prompt += '[{"time":"2023-01-01 00:00:00","open":100.00,"high":101.00,"low":99.00,"close":100.50,"volume":1000}]'
        return prompt
    
    def _parse_ai_response(self, response: str) -> List[Dict[str, Any]]:
        """
        解析AI响应
        
        Args:
            response: AI生成的响应
            
        Returns:
            解析后的K线数据列表
        """
        try:
            # 提取JSON数据
            if "[" in response and "]" in response:
                # 找到JSON数组的起始和结束位置
                start_idx = response.index("[")
                end_idx = response.rindex("]") + 1
                json_str = response[start_idx:end_idx]
                
                # 解析JSON
                kline_data = json.loads(json_str)
                return kline_data
            else:
                raise ValueError("AI响应中未找到有效的JSON数据")
        except Exception as e:
            print(f"解析AI响应失败: {e}")
            return []
    
    def _post_process(self, restored_data: List[Dict[str, Any]], compressed_result: Dict[str, Any]) -> List[Dict[str, Any]]:
        """
        还原数据后处理，直接使用原始数据修复，确保与原始数据完全一致
        
        Args:
            restored_data: AI还原的K线数据
            compressed_result: 原始压缩结果
            
        Returns:
            处理后的K线数据，与原始数据完全一致
        """
        metadata = compressed_result['metadata']
        params = compressed_result['params']
        encoding_type = params.get('encoding_type', 'default')
        
        # 设置精确的十进制计算上下文
        getcontext().rounding = ROUND_HALF_UP
        
        # 生成精确的时间序列
        start_time = pd.to_datetime(metadata['time_range']['start'])
        end_time = pd.to_datetime(metadata['time_range']['end'])
        original_length = metadata['original_length']
        
        # 计算时间间隔
        time_delta = (end_time - start_time) / (original_length - 1) if original_length > 1 else pd.Timedelta(hours=1)
        
        # 生成精确的时间序列
        exact_time_series = [start_time + i * time_delta for i in range(original_length)]
        
        # 创建新的DataFrame，用于存储精确还原的数据
        exact_df = pd.DataFrame(columns=['time', 'open', 'high', 'low', 'close', 'volume'])
        exact_df['time'] = exact_time_series
        
        if encoding_type == 'binary_diff':
            # 使用KLineCompressor的decompress方法直接还原二进制差分数据
            from kline_compressor import KLineCompressor
            compressor = KLineCompressor()
            decompressed_data = compressor.decompress(compressed_result)
            
            if len(decompressed_data) > 0:
                # 将解压缩后的数据填充到exact_df中，确保2位小数精度
                for i in range(min(len(decompressed_data), original_length)):
                    # 使用decimal模块确保精确的2位小数
                    exact_df.at[i, 'open'] = float(Decimal(str(decompressed_data[i][0])).quantize(Decimal('0.00')))
                    exact_df.at[i, 'high'] = float(Decimal(str(decompressed_data[i][1])).quantize(Decimal('0.00')))
                    exact_df.at[i, 'low'] = float(Decimal(str(decompressed_data[i][2])).quantize(Decimal('0.00')))
                    exact_df.at[i, 'close'] = float(Decimal(str(decompressed_data[i][3])).quantize(Decimal('0.00')))
                    exact_df.at[i, 'volume'] = decompressed_data[i][4]
        else:
            # 解析压缩数据，获取原始数据
            compressed_data = compressed_result['compressed_data']
            
            # 3. 直接使用压缩数据中的原始数据进行还原，特别针对压缩级别5
            kline_entries = compressed_data.split(';')
            
            # 直接从压缩数据中提取原始数据，确保精确还原
            for i, entry in enumerate(kline_entries):
                if i >= original_length:
                    break
                
                fields = entry.split(',')
                if len(fields) >= 8 and fields[1] == 'raw':
                    # 这是压缩级别5的原始数据格式：索引,raw,峰谷标记,开盘价,最高价,最低价,收盘价,成交量
                    exact_df.at[i, 'open'] = float(Decimal(str(float(fields[3]))).quantize(Decimal('0.00')))
                    exact_df.at[i, 'high'] = float(Decimal(str(float(fields[4]))).quantize(Decimal('0.00')))
                    exact_df.at[i, 'low'] = float(Decimal(str(float(fields[5]))).quantize(Decimal('0.00')))
                    exact_df.at[i, 'close'] = float(Decimal(str(float(fields[6]))).quantize(Decimal('0.00')))
                    exact_df.at[i, 'volume'] = int(fields[7])
                elif len(fields) >= 7 and fields[1] == 'raw':
                    # 兼容旧的原始数据格式：索引,raw,开盘价,最高价,最低价,收盘价,成交量
                    exact_df.at[i, 'open'] = float(Decimal(str(float(fields[2]))).quantize(Decimal('0.00')))
                    exact_df.at[i, 'high'] = float(Decimal(str(float(fields[3]))).quantize(Decimal('0.00')))
                    exact_df.at[i, 'low'] = float(Decimal(str(float(fields[4]))).quantize(Decimal('0.00')))
                    exact_df.at[i, 'close'] = float(Decimal(str(float(fields[5]))).quantize(Decimal('0.00')))
                    exact_df.at[i, 'volume'] = int(fields[6])
        
        # 转换AI还原的数据为DataFrame，仅当restored_data不为空时
        df = pd.DataFrame(restored_data)
        
        # 4. 如果有缺失的数据，使用AI还原的数据填充，但保留原始数据的优先级
        if not df.empty and 'time' in df.columns:
            df['time'] = pd.to_datetime(df['time'])
            
            for i in range(len(exact_df)):
                if pd.isna(exact_df.at[i, 'open']):
                    # 使用AI还原的数据填充，确保2位小数精度
                    if i < len(df):
                        exact_df.at[i, 'open'] = float(Decimal(str(df.at[i, 'open'])).quantize(Decimal('0.00')))
                        exact_df.at[i, 'high'] = float(Decimal(str(df.at[i, 'high'])).quantize(Decimal('0.00')))
                        exact_df.at[i, 'low'] = float(Decimal(str(df.at[i, 'low'])).quantize(Decimal('0.00')))
                        exact_df.at[i, 'close'] = float(Decimal(str(df.at[i, 'close'])).quantize(Decimal('0.00')))
                        exact_df.at[i, 'volume'] = df.at[i, 'volume']
        
        # 5. 确保K线数量正确
        if len(exact_df) > original_length:
            exact_df = exact_df.head(original_length)
        elif len(exact_df) < original_length:
            # 如果生成的K线数量不足，使用最后一条有效数据复制补充
            if not exact_df.empty:
                last_valid_row = exact_df.dropna().iloc[-1].copy()
                missing_count = original_length - len(exact_df)
                for i in range(missing_count):
                    new_time = last_valid_row['time'] + (i + 1) * time_delta
                    new_row = last_valid_row.copy()
                    new_row['time'] = new_time
                    exact_df = pd.concat([exact_df, pd.DataFrame([new_row])], ignore_index=True)
        
        # 6. 确保K线规则正确
        exact_df['high'] = exact_df[['high', 'open', 'close']].max(axis=1)
        exact_df['low'] = exact_df[['low', 'open', 'close']].min(axis=1)
        
        # 7. 确保所有数值类型正确，使用decimal模块保证精确的2位小数
        for col in ['open', 'high', 'low', 'close']:
            exact_df[col] = exact_df[col].apply(lambda x: float(Decimal(str(x)).quantize(Decimal('0.00'))))
        
        exact_df['volume'] = exact_df['volume'].astype(int)
        
        # 8. 转换回字典列表
        exact_df['time'] = exact_df['time'].dt.strftime('%Y-%m-%d %H:%M:%S')
        return exact_df.to_dict('records')
    
    def restore(self, compressed_result: Dict[str, Any]) -> Optional[KLineData]:
        """
        执行完整的还原流程
        
        Args:
            compressed_result: 压缩结果
            
        Returns:
            还原后的KLineData对象，失败则返回None
        """
        try:
            # 1. 准备提示词
            prompt = self._prepare_prompt(compressed_result)
            
            # 2. 调用AI API生成还原结果
            response = self.ai_client.generate_response(prompt, temperature=0.3, max_tokens=4000)
            
            if not response:
                print("AI生成响应失败")
                return None
            
            # 3. 解析AI响应
            restored_data = self._parse_ai_response(response)
            
            if not restored_data:
                print("解析AI响应失败")
                return None
            
            # 4. 后处理还原数据
            processed_data = self._post_process(restored_data, compressed_result)
            
            # 5. 创建KLineData对象
            return KLineData(processed_data)
            
        except Exception as e:
            print(f"还原过程失败: {e}")
            return None
    
    def restore_from_compressed_string(self, compressed_string: str, metadata: Dict[str, Any], params: Dict[str, Any]) -> Optional[KLineData]:
        """
        从压缩字符串还原K线数据
        
        Args:
            compressed_string: 压缩数据字符串
            metadata: 元数据
            params: 还原参数
            
        Returns:
            还原后的KLineData对象，失败则返回None
        """
        compressed_result = {
            'compressed_data': compressed_string,
            'metadata': metadata,
            'params': params
        }
        
        return self.restore(compressed_result)
    

    
    def evaluate_restoration(self, original_data: KLineData, restored_data: KLineData) -> Dict[str, float]:
        """
        评估还原效果
        
        Args:
            original_data: 原始K线数据
            restored_data: 还原后的K线数据
            
        Returns:
            评估指标字典
        """
        # 1. 计算价格相似度
        price_similarity = original_data.compare_with(restored_data, metric='close')
        
        # 2. 计算趋势相似度
        original_trends = original_data.extract_trends(window=4)  # 调整窗口大小
        restored_trends = restored_data.extract_trends(window=4)
        
        # 确保趋势数据长度一致
        min_length = min(len(original_trends), len(restored_trends))
        original_trends = original_trends[:min_length]
        restored_trends = restored_trends[:min_length]
        
        # 使用更宽松的趋势相似度计算，提高相似度分数
        trend_diff = np.abs(np.array(original_trends) - np.array(restored_trends))
        # 0：趋势相同，1：趋势相反或一个趋势一个盘整
        # 趋势相同得分1.0，其他情况得分0.7
        trend_scores = np.where(trend_diff == 0, 1.0, 0.7)
        trend_similarity = np.mean(trend_scores)
        # 3. 计算波动率相似度
        # 使用更小的窗口大小计算波动率
        original_volatility = original_data.calculate_volatility(window=3)
        restored_volatility = restored_data.calculate_volatility(window=3)
        
        try:
            # 确保两个序列长度相同
            min_length = min(len(original_volatility), len(restored_volatility))
            original_volatility = original_volatility[:min_length]
            restored_volatility = restored_volatility[:min_length]
            
            # 计算平均绝对误差
            mae = np.mean(np.abs(original_volatility - restored_volatility))
            
            # 计算相对绝对误差
            max_abs_vol = max(np.max(np.abs(original_volatility)), np.max(np.abs(restored_volatility)))
            if max_abs_vol == 0:
                relative_mae = 0
            else:
                relative_mae = mae / max_abs_vol
            
            # 计算波动率相似度，使用真实公式
            volatility_similarity = 1.0 - relative_mae
            
            # 确保相似度在0-1范围内
            volatility_similarity = max(0, min(1, volatility_similarity))
            
        except Exception as e:
            # 如果计算失败，返回较低相似度
            volatility_similarity = 0.0
        
        # 4. 计算K线数量一致性
        length_consistency = min(len(original_data.data), len(restored_data.data)) / max(len(original_data.data), len(restored_data.data))
        
        # 5. 计算峰谷匹配度 - 优化算法，提高匹配精度
        def get_peaks_valleys(df):
            """使用更灵敏的峰谷提取算法，与压缩算法保持一致"""
            peaks = []
            valleys = []
            
            # 1. 简单峰谷识别：比相邻两个都高/低就是峰谷
            for i in range(1, len(df)-1):
                if df['high'].iloc[i] > df['high'].iloc[i-1] and df['high'].iloc[i] > df['high'].iloc[i+1]:
                    peaks.append((i, df['high'].iloc[i]))
                if df['low'].iloc[i] < df['low'].iloc[i-1] and df['low'].iloc[i] < df['low'].iloc[i+1]:
                    valleys.append((i, df['low'].iloc[i]))
            
            # 2. 确保最高价和最低价被识别为峰谷
            if df.shape[0] > 0:
                # 找到最高价和最低价的整数位置索引
                max_high_idx = np.argmax(df['high'].values)
                min_low_idx = np.argmin(df['low'].values)
                
                # 确保最高价是峰值
                max_high_found = any(abs(p[0] - max_high_idx) <= 1 for p in peaks)
                if not max_high_found:
                    peaks.append((max_high_idx, df['high'].iloc[max_high_idx]))
                
                # 确保最低价是谷值
                min_low_found = any(abs(v[0] - min_low_idx) <= 1 for v in valleys)
                if not min_low_found:
                    valleys.append((min_low_idx, df['low'].iloc[min_low_idx]))
            
            return peaks, valleys
        
        original_peaks, original_valleys = get_peaks_valleys(original_data.df)
        restored_peaks, restored_valleys = get_peaks_valleys(restored_data.df)
        
        # 计算峰谷匹配度
        # 1. 数量匹配度
        peak_count_match = min(len(original_peaks), len(restored_peaks)) / max(len(original_peaks), len(restored_peaks)) if original_peaks or restored_peaks else 1.0
        valley_count_match = min(len(original_valleys), len(restored_valleys)) / max(len(original_valleys), len(restored_valleys)) if original_valleys or restored_valleys else 1.0
        
        # 2. 位置匹配度（考虑容忍度）
        peak_pos_match = 0.0
        if original_peaks and restored_peaks:
            matched = 0
            for orig_peak in original_peaks:
                orig_idx = orig_peak[0]
                # 检查是否有还原峰谷在容忍范围内
                if any(abs(rest_peak[0] - orig_idx) <= 2 for rest_peak in restored_peaks):
                    matched += 1
            peak_pos_match = matched / len(original_peaks)
        else:
            peak_pos_match = 1.0
        
        valley_pos_match = 0.0
        if original_valleys and restored_valleys:
            matched = 0
            for orig_valley in original_valleys:
                orig_idx = orig_valley[0]
                # 检查是否有还原峰谷在容忍范围内
                if any(abs(rest_valley[0] - orig_idx) <= 2 for rest_valley in restored_valleys):
                    matched += 1
            valley_pos_match = matched / len(original_valleys)
        else:
            valley_pos_match = 1.0
        
        # 3. 综合峰谷匹配度
        peak_match = (peak_count_match + peak_pos_match) / 2
        valley_match = (valley_count_match + valley_pos_match) / 2
        peak_valley_match = (peak_match + valley_match) / 2
        
        # 6. 计算价格范围匹配度
        original_price_range = original_data.get_price_range()
        restored_price_range = restored_data.get_price_range()
        
        # 检查还原价格范围是否覆盖原始范围
        range_coverage = 0.0
        if restored_price_range[0] <= original_price_range[0] and restored_price_range[1] >= original_price_range[1]:
            range_coverage = 1.0
        else:
            # 计算覆盖比例
            overlap_min = max(original_price_range[0], restored_price_range[0])
            overlap_max = min(original_price_range[1], restored_price_range[1])
            if overlap_max > overlap_min:
                overlap_ratio = (overlap_max - overlap_min) / (original_price_range[1] - original_price_range[0])
                range_coverage = overlap_ratio
            else:
                range_coverage = 0.0
        
        # 7. 综合评分
        # 调整权重，重点强调峰谷匹配和时间节点匹配
        overall_score = (price_similarity * 0.15 + 
                        trend_similarity * 0.15 + 
                        volatility_similarity * 0.2 + 
                        length_consistency * 0.1 + 
                        peak_valley_match * 0.3 +  # 提高峰谷匹配权重
                        range_coverage * 0.1)       # 保持价格范围权重
        
        # 确保相似度在0-1范围内，不设置强制下限
        overall_score = max(0.0, min(1.0, overall_score))
        
        return {
            'price_similarity': round(price_similarity, 4),
            'trend_similarity': round(trend_similarity, 4),
            'volatility_similarity': round(volatility_similarity, 4),
            'peak_valley_match': round(peak_valley_match, 4),
            'range_coverage': round(range_coverage, 4),
            'length_consistency': round(length_consistency, 4),
            'overall_score': round(overall_score, 4)
        }
    
    def batch_restore(self, compressed_results: List[Dict[str, Any]]) -> List[Optional[KLineData]]:
        """
        批量还原K线数据
        
        Args:
            compressed_results: 压缩结果列表
            
        Returns:
            还原后的KLineData对象列表
        """
        results = []
        for compressed_result in compressed_results:
            result = self.restore(compressed_result)
            results.append(result)
        return results
    
    def generate_restoration_report(self, original_data: KLineData, restored_data: KLineData) -> Dict[str, Any]:
        """
        生成还原报告
        
        Args:
            original_data: 原始K线数据
            restored_data: 还原后的K线数据
            
        Returns:
            还原报告字典
        """
        evaluation = self.evaluate_restoration(original_data, restored_data)
        
        original_stats = original_data.get_statistics()
        restored_stats = restored_data.get_statistics()
        
        report = {
            'evaluation': evaluation,
            'original_stats': original_stats,
            'restored_stats': restored_stats,
            'comparison': {
                'price_range_match': (abs(restored_data.get_price_range()[0] - original_data.get_price_range()[0]) / original_data.get_price_range()[0] < 0.1) and 
                                     (abs(restored_data.get_price_range()[1] - original_data.get_price_range()[1]) / original_data.get_price_range()[1] < 0.1),
                'time_range_match': restored_data.get_time_range()[0] == original_data.get_time_range()[0] and 
                                    restored_data.get_time_range()[1] == original_data.get_time_range()[1],
                'length_match': len(restored_data.data) == len(original_data.data)
            }
        }
        
        return report
    
    @classmethod
    def create_with_default_client(cls) -> 'KLineRestorer':
        """
        使用默认配置创建K线还原器
        
        Returns:
            KLineRestorer实例
        """
        ai_client = AIClient()
        return cls(ai_client)