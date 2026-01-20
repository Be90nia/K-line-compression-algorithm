import pandas as pd
import numpy as np
from typing import List, Dict, Any, Optional
from datetime import datetime
from decimal import Decimal, ROUND_HALF_UP
import json


class DynamicDecimalEncoder(json.JSONEncoder):
    """
    动态小数位数JSON编码器，用于在序列化时自动移除不必要的小数位
    """
    def __init__(self, max_decimals: int = 8, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.max_decimals = max_decimals
    
    def default(self, obj):
        if isinstance(obj, (float, Decimal)):
            # 转换为Decimal以提高精度
            decimal_obj = Decimal(str(obj)) if isinstance(obj, float) else obj
            
            # 移除末尾不必要的零
            decimal_str = format(decimal_obj, f'.{self.max_decimals}f').rstrip('0').rstrip('.')
            
            # 尝试转换为整数，如果可以则返回整数
            try:
                return int(decimal_str)
            except ValueError:
                return decimal_str
        return super().default(obj)


class KLineData:
    """K线数据类，封装K线数据结构和基本操作"""
    
    def __init__(self, data: List[Dict[str, Any]]):
        """
        初始化K线数据
        
        Args:
            data: K线数据列表，每个元素包含time, open, high, low, close, volume字段
        """
        self.data = data
        self.df = self._convert_to_dataframe()
    
    def _convert_to_dataframe(self) -> pd.DataFrame:
        """将K线数据转换为DataFrame格式"""
        df = pd.DataFrame(self.data)
        df['time'] = pd.to_datetime(df['time'])
        df = df.set_index('time')
        return df
    
    def get_time_range(self) -> tuple:
        """获取K线数据的时间范围"""
        return self.df.index.min(), self.df.index.max()
    
    def get_price_range(self) -> tuple:
        """获取K线数据的价格范围"""
        return self.df['low'].min(), self.df['high'].max()
    
    def calculate_returns(self) -> pd.Series:
        """计算收益率"""
        return self.df['close'].pct_change().fillna(0)
    
    def calculate_volatility(self, window: int = 20) -> pd.Series:
        """计算波动率"""
        returns = self.calculate_returns()
        # 使用min_periods=1确保即使数据不足也能计算出结果，避免NaN值
        return returns.rolling(window, min_periods=1).std() * np.sqrt(window)
    
    def extract_trends(self, window: int = 5) -> pd.Series:
        """提取趋势特征"""
        # 更稳定的趋势判断：短期均线与长期均线的关系，使用更严格的阈值
        short_ma = self.df['close'].rolling(window).mean()
        long_ma = self.df['close'].rolling(window * 3).mean()
        
        def get_trend(short, long):
            if short > long * 1.005:  # 上涨趋势（更宽松的阈值）
                return 1
            elif short < long * 0.995:  # 下跌趋势（更宽松的阈值）
                return -1
            else:  # 盘整趋势
                return 0
        
        return short_ma.combine(long_ma, get_trend)
    
    def extract_volatility_features(self) -> Dict[str, Any]:
        """提取波动率特征"""
        returns = self.calculate_returns()
        volatility = self.calculate_volatility()
        
        return {
            'avg_return': returns.mean(),
            'std_return': returns.std(),
            'avg_volatility': volatility.mean(),
            'max_volatility': volatility.max(),
            'min_volatility': volatility.min()
        }
    
    def extract_patterns(self) -> List[Dict[str, Any]]:
        """提取简单K线形态"""
        patterns = []
        
        for i in range(1, len(self.df)-1):
            current = self.df.iloc[i]
            prev = self.df.iloc[i-1]
            next_ = self.df.iloc[i+1]
            
            # 顶分型识别
            if (current['high'] > prev['high'] and 
                current['high'] > next_['high']):
                patterns.append({
                    'type': 'top',
                    'index': i,
                    'price': current['high'],
                    'time': self.df.index[i].strftime('%Y-%m-%d %H:%M:%S')
                })
            
            # 底分型识别
            elif (current['low'] < prev['low'] and 
                  current['low'] < next_['low']):
                patterns.append({
                    'type': 'bottom',
                    'index': i,
                    'price': current['low'],
                    'time': self.df.index[i].strftime('%Y-%m-%d %H:%M:%S')
                })
        
        return patterns
    
    @staticmethod
    def detect_optimal_decimals(value: float, context: Dict[str, Any] = None) -> int:
        """
        检测数值的最佳小数位数
        
        Args:
            value: 待检测的数值
            context: 上下文信息，包含数据的波动范围、价格水平等
            
        Returns:
            最佳小数位数
        """
        # 处理整数情况
        if value == int(value):
            return 0
        
        # 使用Decimal进行精确计算，避免浮点数表示问题
        from decimal import Decimal, ROUND_HALF_UP
        decimal_value = Decimal(str(value)).quantize(Decimal('1.00000000'), rounding=ROUND_HALF_UP)
        
        # 转换为字符串，获取原始小数位数
        value_str = str(decimal_value)
        if '.' not in value_str:
            return 0
        
        decimal_part = value_str.split('.')[1]
        
        # 移除末尾的零
        decimal_part = decimal_part.rstrip('0')
        
        # 如果没有小数部分，返回0
        if not decimal_part:
            return 0
        
        # 基于价格水平动态调整
        abs_value = abs(value)
        if abs_value >= 1000:
            # 高价格水平，小数位数较少
            max_decimals = 2
        elif abs_value >= 100:
            max_decimals = 3
        elif abs_value >= 10:
            max_decimals = 4
        elif abs_value >= 1:
            max_decimals = 5
        else:
            # 低价格水平，小数位数较多
            max_decimals = 8
        
        # 取原始小数位数和动态最大值的最小值
        return min(len(decimal_part), max_decimals)
    
    @staticmethod
    def detect_volatility_based_decimals(price_series: pd.Series) -> int:
        """
        基于波动率检测最佳小数位数
        
        Args:
            price_series: 价格序列
            
        Returns:
            最佳小数位数
        """
        # 计算价格波动率
        volatility = price_series.pct_change().std() * 100
        
        # 根据波动率调整小数位数
        if volatility >= 5:
            return 2
        elif volatility >= 2:
            return 3
        elif volatility >= 1:
            return 4
        elif volatility >= 0.5:
            return 5
        else:
            return 6
    
    def to_dict(self, dynamic_decimals: bool = True) -> List[Dict[str, Any]]:
        """
        将K线数据转换为字典列表格式
        
        Args:
            dynamic_decimals: 是否使用动态小数位数
            
        Returns:
            格式化后的字典列表
        """
        df_copy = self.df.reset_index()
        df_copy['time'] = df_copy['time'].dt.strftime('%Y-%m-%d %H:%M:%S')
        
        if not dynamic_decimals:
            return df_copy.to_dict('records')
        
        # 计算列级别的波动率小数位数
        column_volatility_decimals = {}
        for col in ['open', 'high', 'low', 'close']:
            column_volatility_decimals[col] = self.detect_volatility_based_decimals(df_copy[col])
        
        # 格式化数据
        formatted_data = []
        for _, row in df_copy.iterrows():
            formatted_row = {
                'time': row['time'],
                'volume': int(row['volume'])  # 成交量始终为整数
            }
            
            for col in ['open', 'high', 'low', 'close']:
                value = row[col]
                
                # 首先检查是否为整数
                if value == int(value):
                    formatted_row[col] = int(value)
                    continue
                
                # 结合列级波动率小数位数和单个值的最优小数位数
                column_vol = column_volatility_decimals[col]
                optimal_decimals = self.detect_optimal_decimals(value)
                
                # 取两者中的合理值，确保不会过多或过少
                final_precision = min(max(column_vol, optimal_decimals), 8)
                
                # 格式化值，先保留指定精度，再移除末尾的零
                formatted_value = f"{value:.{final_precision}f}"
                
                # 移除末尾不必要的零和小数点
                stripped_value = formatted_value.rstrip('0')
                if stripped_value.endswith('.'):
                    stripped_value = stripped_value.rstrip('.')
                
                # 转换回数值类型（整数或浮点数）
                try:
                    formatted_row[col] = int(stripped_value)
                except ValueError:
                    formatted_row[col] = float(stripped_value)
            
            formatted_data.append(formatted_row)
        
        return formatted_data
    
    def normalize(self) -> 'KLineData':
        """归一化K线数据"""
        normalized_data = []
        base_price = self.data[0]['close']
        
        for kline in self.data:
            normalized = {
                'time': kline['time'],
                'open': kline['open'] / base_price,
                'high': kline['high'] / base_price,
                'low': kline['low'] / base_price,
                'close': kline['close'] / base_price,
                'volume': kline['volume'] / (max(self.df['volume']) + 1e-9)  # 避免除零
            }
            normalized_data.append(normalized)
        
        return KLineData(normalized_data)
    
    @classmethod
    def generate_sample_data(cls, start_time: str, end_time: str, interval: str = '1h', volatility: float = 0.02) -> 'KLineData':
        """
        生成样本K线数据，包含多个峰谷
        
        Args:
            start_time: 起始时间，格式为'YYYY-MM-DD HH:MM:SS'
            end_time: 结束时间，格式为'YYYY-MM-DD HH:MM:SS'
            interval: 时间周期，如'1h', '4h', '1d'
            volatility: 波动率参数，控制价格波动幅度
            
        Returns:
            生成的KLineData对象
        """
        # 生成时间序列
        date_range = pd.date_range(start=start_time, end=end_time, freq=interval)
        num_periods = len(date_range)
        
        # 生成有多个峰谷的价格序列
        np.random.seed(42)  # 设置随机种子，保证结果可重现
        
        # 生成趋势成分
        trend = np.linspace(0, 0.2, num_periods)  # 轻微上升趋势
        
        # 生成多个峰谷的周期性成分
        # 使用多个不同频率的正弦波叠加，产生错落有致的峰谷
        peak_valley = (np.sin(np.linspace(0, 3 * np.pi, num_periods)) * 0.15 +  # 主周期
                     np.sin(np.linspace(0, 7 * np.pi, num_periods)) * 0.08 +  # 次周期
                     np.sin(np.linspace(0, 11 * np.pi, num_periods)) * 0.05)    # 第三周期
        
        # 添加随机噪声
        noise = np.random.normal(0, volatility, num_periods)
        
        # 组合成分生成价格序列
        log_returns = trend + peak_valley + noise
        prices = [100.0]  # 初始价格
        
        for ret in log_returns:
            prices.append(prices[-1] * (1 + ret))
        
        # 生成K线数据
        data = []
        for i, time in enumerate(date_range):
            # 确保有足够的价格数据
            if i + 1 >= len(prices):
                break
                
            open_price = prices[i]
            close_price = prices[i + 1]
            
            # 根据价格变化动态调整波动率，使峰谷处波动更大
            price_change = abs(close_price - open_price) / open_price
            dynamic_volatility = volatility * (1 + price_change * 3)  # 峰谷处波动率增加
            
            # 生成最高价和最低价，峰谷处波动更大
            high_price = max(open_price, close_price) * (1 + np.random.uniform(0, dynamic_volatility/2))
            low_price = min(open_price, close_price) * (1 - np.random.uniform(0, dynamic_volatility/2))
            
            # 成交量在峰谷处更大
            base_volume = 5000
            volume_multiplier = 1 + price_change * 5  # 价格波动大时成交量增加
            volume = np.random.randint(int(base_volume * 0.5), int(base_volume * 1.5)) * volume_multiplier
            volume = int(volume)
            
            data.append({
                'time': time.strftime('%Y-%m-%d %H:%M:%S'),
                'open': round(open_price, 2),
                'high': round(high_price, 2),
                'low': round(low_price, 2),
                'close': round(close_price, 2),
                'volume': volume
            })
        
        return cls(data)
    
    def resample(self, interval: str) -> 'KLineData':
        """重新采样K线数据到指定时间周期"""
        resampled = self.df.resample(interval).agg({
            'open': 'first',
            'high': 'max',
            'low': 'min',
            'close': 'last',
            'volume': 'sum'
        }).dropna()
        
        # 转换为字典列表
        resampled_data = []
        for time, row in resampled.iterrows():
            resampled_data.append({
                'time': time.strftime('%Y-%m-%d %H:%M:%S'),
                'open': round(row['open'], 2),
                'high': round(row['high'], 2),
                'low': round(row['low'], 2),
                'close': round(row['close'], 2),
                'volume': int(row['volume'])
            })
        
        return KLineData(resampled_data)
    
    def get_statistics(self) -> Dict[str, Any]:
        """获取K线数据统计信息"""
        return {
            'total_candles': len(self.data),
            'time_range': f"{self.get_time_range()[0]} to {self.get_time_range()[1]}",
            'price_range': f"{self.get_price_range()[0]} to {self.get_price_range()[1]}",
            'avg_volume': self.df['volume'].mean(),
            'avg_amplitude': ((self.df['high'] - self.df['low']) / self.df['open']).mean()
        }
    
    def compare_with(self, other: 'KLineData', metric: str = 'close') -> float:
        """
        比较当前K线数据与另一个K线数据的相似度，包含峰谷匹配度
        
        Args:
            other: 要比较的K线数据
            metric: 比较的指标，默认为close价格
            
        Returns:
            相似度分数，范围0-1，越接近1表示越相似
        """
        # 确保时间索引一致
        common_index = self.df.index.intersection(other.df.index)
        if len(common_index) == 0:
            return 0.0
        
        # 提取共同时间范围的数据
        self_df = self.df.loc[common_index]
        other_df = other.df.loc[common_index]
        
        self_common = self_df[metric]
        other_common = other_df[metric]
        
        # 1. 计算价格变化相关系数，更能反映趋势相似度
        self_returns = self_common.pct_change().fillna(0)
        other_returns = other_common.pct_change().fillna(0)
        returns_correlation = np.corrcoef(self_returns, other_returns)[0, 1]
        returns_correlation = max(-1, min(1, returns_correlation))  # 确保在有效范围内
        correlation_score = (returns_correlation + 1) / 2  # 转换为0-1范围
        
        # 2. 计算绝对价格误差
        # 计算平均绝对误差
        mae = np.mean(np.abs(self_common - other_common))
        # 计算归一化绝对误差，考虑两个数据的价格范围
        self_price_range = self_common.max() - self_common.min()
        other_price_range = other_common.max() - other_common.min()
        avg_price_range = (self_price_range + other_price_range) / 2
        
        if avg_price_range == 0:
            absolute_price_score = 1.0 if mae == 0 else 0.0
        else:
            normalized_mae = mae / avg_price_range
            absolute_price_score = max(0.0, min(1.0, 1 - normalized_mae))
        
        # 3. 计算价格水平相似度（改进版）
        # 归一化到相同起点
        self_normalized = self_common / self_common.iloc[0]
        other_normalized = other_common / other_common.iloc[0]
        
        # 使用改进的MAPE，对小价格变化更友好
        mape = np.mean(np.abs((self_normalized - other_normalized) / self_normalized.replace(0, 1e-9)))  # 避免除零
        # 使用指数衰减，让MAPE对相似度的影响更平滑
        mape_score = max(0, min(1, np.exp(-5 * mape)))  # 转换为0-1范围，使用指数衰减
        
        # 4. 计算峰谷匹配度（优化版）
        def get_peaks_valleys(df):
            """使用更灵敏的峰谷提取算法"""
            peaks = []
            valleys = []
            
            # 1. 简单峰谷识别
            for i in range(1, len(df)-1):
                if df['high'].iloc[i] > df['high'].iloc[i-1] and df['high'].iloc[i] > df['high'].iloc[i+1]:
                    peaks.append(i)
                if df['low'].iloc[i] < df['low'].iloc[i-1] and df['low'].iloc[i] < df['low'].iloc[i+1]:
                    valleys.append(i)
            
            # 2. 确保最高价和最低价被识别为峰谷
            if df.shape[0] > 0:
                # 找到最高价和最低价的整数位置索引
                max_high_idx = np.argmax(df['high'].values)
                min_low_idx = np.argmin(df['low'].values)
                
                # 确保最高价是峰值
                max_high_found = any(abs(p - max_high_idx) <= 1 for p in peaks)
                if not max_high_found:
                    peaks.append(max_high_idx)
                
                # 确保最低价是谷值
                min_low_found = any(abs(v - min_low_idx) <= 1 for v in valleys)
                if not min_low_found:
                    valleys.append(min_low_idx)
            
            return peaks, valleys
        
        self_peaks, self_valleys = get_peaks_valleys(self_df)
        other_peaks, other_valleys = get_peaks_valleys(other_df)
        
        # 计算峰谷匹配度
        # 1. 数量匹配度
        peak_count_match = min(len(self_peaks), len(other_peaks)) / max(len(self_peaks), len(other_peaks)) if self_peaks or other_peaks else 1.0
        valley_count_match = min(len(self_valleys), len(other_valleys)) / max(len(self_valleys), len(other_valleys)) if self_valleys or other_valleys else 1.0
        
        # 2. 位置匹配度（考虑容忍度）
        peak_pos_match = 0.0
        if self_peaks and other_peaks:
            matched = 0
            for orig_peak in self_peaks:
                # 检查是否有还原峰谷在容忍范围内
                if any(abs(rest_peak - orig_peak) <= 2 for rest_peak in other_peaks):
                    matched += 1
            peak_pos_match = matched / len(self_peaks)
        else:
            peak_pos_match = 1.0
        
        valley_pos_match = 0.0
        if self_valleys and other_valleys:
            matched = 0
            for orig_valley in self_valleys:
                # 检查是否有还原峰谷在容忍范围内
                if any(abs(rest_valley - orig_valley) <= 2 for rest_valley in other_valleys):
                    matched += 1
            valley_pos_match = matched / len(self_valleys)
        else:
            valley_pos_match = 1.0
        
        # 3. 综合峰谷匹配度
        peak_match = (peak_count_match + peak_pos_match) / 2
        valley_match = (valley_count_match + valley_pos_match) / 2
        peak_valley_match = (peak_match + valley_match) / 2
        
        # 5. 综合相似度分数，调整权重，提高峰谷匹配度的权重
        similarity = (correlation_score * 0.2 + 
                     absolute_price_score * 0.2 + 
                     mape_score * 0.2 + 
                     peak_valley_match * 0.4)  # 提高峰谷匹配度权重
        
        # 确保相似度在0-1范围内
        similarity = max(0.0, min(1.0, similarity))
        
        return round(similarity, 4)
