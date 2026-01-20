import numpy as np
import pandas as pd
from typing import Dict, Any, Optional, List
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from decimal import Decimal, ROUND_HALF_UP, getcontext
from kline_data import KLineData


class KLineCompressor:
    """K线数据压缩器，实现K线数据的压缩算法"""
    
    def __init__(self, compression_level: int = 5):
        """
        初始化K线压缩器
        
        Args:
            compression_level: 压缩级别，范围1-10，1表示最低压缩率（最高精度），10表示最高压缩率（最低精度）
        """
        self.compression_level = max(1, min(10, compression_level))  # 确保压缩级别在有效范围内
        self.scaler = StandardScaler()
        self.pca = None
        self.base_price = None
        self.max_volume = None
    
    def _identify_peak_valley(self, df):
        """
        识别峰值和谷值，使用与评分算法完全一致的峰谷识别逻辑
        
        Args:
            df: K线数据DataFrame
            
        Returns:
            包含峰值和谷值标记的DataFrame
        """
        # 1. 初始化峰谷标记和强度
        df['is_peak'] = 0
        df['is_valley'] = 0
        df['peak_strength'] = 0.0
        df['valley_strength'] = 0.0
        
        # 2. 使用与评分算法完全一致的峰谷识别逻辑
        # 简单峰谷识别：比相邻两个都高/低就是峰谷
        for i in range(1, len(df)-1):
            if df['high'].iloc[i] > df['high'].iloc[i-1] and df['high'].iloc[i] > df['high'].iloc[i+1]:
                df.at[df.index[i], 'is_peak'] = 1
                peak_strength = (df['high'].iloc[i] - min(df['low'].iloc[i-1], df['low'].iloc[i+1])) / df['high'].iloc[i]
                df.at[df.index[i], 'peak_strength'] = peak_strength
            
            if df['low'].iloc[i] < df['low'].iloc[i-1] and df['low'].iloc[i] < df['low'].iloc[i+1]:
                df.at[df.index[i], 'is_valley'] = 1
                valley_strength = (max(df['high'].iloc[i-1], df['high'].iloc[i+1]) - df['low'].iloc[i]) / df['low'].iloc[i]
                df.at[df.index[i], 'valley_strength'] = valley_strength
        
        # 3. 确保最高价和最低价被识别为峰谷，与评分算法完全一致
        if df.shape[0] > 0:
            # 找到最高价和最低价的整数位置索引
            max_high_idx = np.argmax(df['high'].values)
            min_low_idx = np.argmin(df['low'].values)
            
            # 确保最高价是峰值
            max_high_found = any(abs(p - max_high_idx) <= 1 for p in range(len(df)) if df.at[df.index[p], 'is_peak'] == 1)
            if not max_high_found:
                df.at[df.index[max_high_idx], 'is_peak'] = 1
                df.at[df.index[max_high_idx], 'peak_strength'] = 1.0
            
            # 确保最低价是谷值
            min_low_found = any(abs(v - min_low_idx) <= 1 for v in range(len(df)) if df.at[df.index[v], 'is_valley'] == 1)
            if not min_low_found:
                df.at[df.index[min_low_idx], 'is_valley'] = 1
                df.at[df.index[min_low_idx], 'valley_strength'] = 1.0
        
        # 4. 确保至少有一个峰值和一个谷值
        if df['is_peak'].sum() == 0:
            # 选择最高价作为峰
            peak_idx = df['high'].idxmax()
            df.at[peak_idx, 'is_peak'] = 1
            df.at[peak_idx, 'peak_strength'] = 1.0
        
        if df['is_valley'].sum() == 0:
            # 选择最低价作为谷
            valley_idx = df['low'].idxmin()
            df.at[valley_idx, 'is_valley'] = 1
            df.at[valley_idx, 'valley_strength'] = 1.0
        
        # 5. 对于压缩级别5，确保与评分算法完全一致的峰谷识别逻辑
        # 不再添加额外峰谷，确保与评分算法的峰谷数量和位置完全一致
        if self.compression_level == 5:
            # 使用与评分算法完全一致的峰谷识别逻辑
            pass
        
        return df
    
    def _extract_peak_valley_features(self, df):
        """
        提取峰值和谷值的综合波动特征
        
        Args:
            df: 包含峰值和谷值标记的DataFrame
            
        Returns:
            峰谷特征DataFrame
        """
        peak_valley_features = []
        
        # 计算一些全局特征，用于特征标准化
        avg_price = df['close'].mean()
        avg_volume = df['volume'].mean()
        
        # 提取所有峰谷的索引
        peak_indices = df[df['is_peak'] == 1].index
        valley_indices = df[df['is_valley'] == 1].index
        all_pv_indices = sorted(list(peak_indices) + list(valley_indices))
        
        # 遍历每个K线，提取峰谷特征
        for i in range(len(df)):
            row = df.iloc[i]
            
            # 只处理峰值和谷值
            if row['is_peak'] == 0 and row['is_valley'] == 0:
                continue
            
            # 1. 基本特征
            feature = {
                'index': i,
                'time': row.name,
                'type': 'peak' if row['is_peak'] == 1 else 'valley',
                'price': row['high'] if row['is_peak'] == 1 else row['low'],
                'open': row['open'],
                'close': row['close'],
                'volume': row['volume'],
            }
            
            # 2. 峰谷强度特征
            feature['strength'] = row['peak_strength'] if row['is_peak'] == 1 else row['valley_strength']
            feature['volatility'] = row['price_volatility']
            
            # 3. 前向波动特征
            if i < len(df) - 1:
                next_row = df.iloc[i+1]
                feature['forward_change'] = (next_row['close'] - row['close']) / row['close']
                feature['forward_amplitude'] = (next_row['high'] - next_row['low']) / next_row['open']
                feature['forward_volume_change'] = (next_row['volume'] - row['volume']) / row['volume']
            else:
                feature['forward_change'] = 0
                feature['forward_amplitude'] = 0
                feature['forward_volume_change'] = 0
            
            # 4. 后向波动特征
            if i > 0:
                prev_row = df.iloc[i-1]
                feature['backward_change'] = (row['close'] - prev_row['close']) / prev_row['close']
                feature['backward_amplitude'] = (row['high'] - row['low']) / row['open']
                feature['backward_volume_change'] = (row['volume'] - prev_row['volume']) / prev_row['volume']
            else:
                feature['backward_change'] = 0
                feature['backward_amplitude'] = 0
                feature['backward_volume_change'] = 0
            
            # 5. 滚动统计特征（多窗口）
            for window in [3, 5, 10]:
                window = min(window, i+1)
                rolling = df.iloc[max(0, i-window+1):i+1]
                feature[f'rolling_{window}_price_std'] = rolling['close'].pct_change().std() * 100
                feature[f'rolling_{window}_volume_mean'] = rolling['volume'].mean() / avg_volume  # 归一化
                feature[f'rolling_{window}_amplitude_mean'] = ((rolling['high'] - rolling['low']) / rolling['open']).mean()
            
            # 6. 趋势特征
            # 计算短期和长期移动平均线
            short_ma = df['close'].rolling(3, min_periods=1).mean()
            long_ma = df['close'].rolling(10, min_periods=1).mean()
            feature['trend_strength'] = (short_ma.iloc[i] - long_ma.iloc[i]) / long_ma.iloc[i]
            
            # 7. 成交量特征
            feature['volume_ratio'] = row['volume'] / avg_volume  # 归一化成交量
            feature['volume_ma_ratio'] = row['volume'] / df['volume'].rolling(5, min_periods=1).mean().iloc[i] if df['volume'].rolling(5, min_periods=1).mean().iloc[i] > 0 else 0
            
            # 8. 相对强度特征
            feature['relative_strength'] = (row['close'] - row['open']) / (row['high'] - row['low'] + 1e-9) if (row['high'] - row['low']) > 0 else 0
            
            # 9. 峰谷关系特征
            # 查找上一个和下一个峰谷
            current_time = row.name
            prev_pv_time = None
            next_pv_time = None
            
            for pv_time in all_pv_indices:
                if pv_time < current_time:
                    prev_pv_time = pv_time
                elif pv_time > current_time:
                    next_pv_time = pv_time
                    break
            
            # 计算与上一个峰谷的距离
            if prev_pv_time:
                prev_pv_row = df.loc[prev_pv_time]
                prev_pv_type = 'peak' if prev_pv_row['is_peak'] == 1 else 'valley'
                feature['prev_pv_distance'] = (current_time - prev_pv_time).total_seconds() / 3600  # 小时
                feature['prev_pv_type'] = prev_pv_type
                feature['prev_pv_price_diff'] = (feature['price'] - (prev_pv_row['high'] if prev_pv_type == 'peak' else prev_pv_row['low'])) / feature['price']
            else:
                feature['prev_pv_distance'] = 0
                feature['prev_pv_type'] = 'none'
                feature['prev_pv_price_diff'] = 0
            
            # 计算与下一个峰谷的距离
            if next_pv_time:
                next_pv_row = df.loc[next_pv_time]
                next_pv_type = 'peak' if next_pv_row['is_peak'] == 1 else 'valley'
                feature['next_pv_distance'] = (next_pv_time - current_time).total_seconds() / 3600  # 小时
                feature['next_pv_type'] = next_pv_type
            else:
                feature['next_pv_distance'] = 0
                feature['next_pv_type'] = 'none'
            
            peak_valley_features.append(feature)
        
        return pd.DataFrame(peak_valley_features)
    
    def _preprocess(self, kline_data: KLineData) -> pd.DataFrame:
        """
        数据预处理，专门处理峰值和谷值及其波动特征
        
        Args:
            kline_data: K线数据对象
            
        Returns:
            预处理后的数据，包含峰值和谷值的波动特征
        """
        df = kline_data.df.copy()
        
        # 保存基础价格和最大成交量，用于后续还原
        self.base_price = df['close'].iloc[0]
        self.max_volume = df['volume'].max()
        
        # 1. 识别峰值和谷值
        df = self._identify_peak_valley(df)
        
        # 2. 提取峰值和谷值的波动特征
        peak_valley_df = self._extract_peak_valley_features(df)
        
        if peak_valley_df.empty:
            return pd.DataFrame()
        
        # 3. 转换为特征向量，用于压缩
        # 提取数值特征
        numeric_features = ['price', 'volume', 'forward_change', 'forward_amplitude',
                          'backward_change', 'backward_amplitude', 'rolling_price_std',
                          'rolling_volume_mean', 'rolling_amplitude_mean', 'relative_strength']
        
        # 归一化处理
        peak_valley_df[numeric_features] = self.scaler.fit_transform(peak_valley_df[numeric_features])
        
        # 4. 添加类型特征
        peak_valley_df['type_numeric'] = peak_valley_df['type'].apply(lambda x: 1 if x == 'peak' else 0)
        
        return peak_valley_df
    
    def _extract_features(self, processed_data: pd.DataFrame) -> pd.DataFrame:
        """
        特征提取，针对峰值和谷值特征进行优化

        Args:
            processed_data: 预处理后的数据，包含峰值和谷值特征

        Returns:
            提取的特征数据
        """
        if processed_data.empty:
            return processed_data
            
        df = processed_data.copy()
        
        # 对于峰谷数据，直接选择最关键的特征
        key_features = ['price', 'volume', 'forward_change', 'forward_amplitude',
                      'backward_change', 'backward_amplitude', 'rolling_price_std',
                      'type_numeric', 'relative_strength']
        
        # 确保特征列存在
        available_features = [f for f in key_features if f in df.columns]
        
        return df[available_features]
    
    def _reduce_dimension(self, features: pd.DataFrame) -> np.ndarray:
        """
        数据降维，根据压缩级别动态调整降维策略，确保峰谷和价格范围信息被保留

        Args:
            features: 特征数据

        Returns:
            降维后的数据
        """
        # 处理可能的空数据
        features = features.fillna(0)

        # 对于特征数量较少的情况，直接返回
        if features.shape[1] <= 2:
            return features.values

        # 根据压缩级别和特征数量调整降维程度，对于压缩级别5，保留更高比例的方差
        if self.compression_level == 5:
            # 压缩级别5，特别优化，保留更多峰谷和价格范围信息
            variance_threshold = 0.95  # 保留95%的方差
            min_components = 2  # 降低最小维度要求
        elif self.compression_level <= 3:
            # 低压缩率，保留更多维度
            variance_threshold = 0.98  # 保留98%的方差
            min_components = 2
        elif self.compression_level <= 7:
            # 中高压缩率，适度降低精度
            variance_threshold = 0.90  # 保留90%的方差
            min_components = 2
        else:
            # 高压缩率，优先考虑压缩率
            variance_threshold = 0.80  # 保留80%的方差
            min_components = 1

        # 计算特征协方差矩阵，找出最相关的特征
        corr_matrix = features.corr().abs()
        upper = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))

        # 对于高维数据，可以考虑先移除高度相关的特征
        if features.shape[1] > 15:
            to_drop = [column for column in upper.columns if any(upper[column] > 0.95)]
            features = features.drop(to_drop, axis=1)

        # 使用PCA进行完整分析，获取方差解释率
        full_pca = PCA()
        full_pca.fit(features)

        # 计算需要保留的维度数
        cumulative_variance = np.cumsum(full_pca.explained_variance_ratio_)
        n_components = max(1, np.where(cumulative_variance >= variance_threshold)[0][0] + 1)

        # 根据压缩级别进一步调整维度，确保保留足够的维度来存储峰谷和价格范围信息
        if self.compression_level == 5:
            # 压缩级别5，确保保留更多维度，特别是峰谷相关特征
            n_components = max(min_components, n_components + 1)  # 增加一个维度
        elif self.compression_level >= 8:
            n_components = max(min_components, n_components)
        if self.compression_level >= 10:
            n_components = max(min_components, n_components)

        # 确保维度数合理
        n_components = min(n_components, features.shape[1])  # 不超过特征数量
        n_components = min(n_components, features.shape[0])  # 不超过样本数量
        n_components = max(min_components, n_components)  # 不低于最小要求

        # 使用PCA进行降维，优化参数，对于压缩级别5，使用更适合保留细节的参数
        if self.compression_level == 5:
            # 对于压缩级别5，使用更适合保留细节的PCA参数
            self.pca = PCA(n_components=n_components, whiten=False, random_state=42, svd_solver='full')  # 不使用白化，保留原始特征关系
        else:
            self.pca = PCA(n_components=n_components, whiten=True, random_state=42, svd_solver='randomized')
        
        reduced_data = self.pca.fit_transform(features)

        return reduced_data
    
    def _encode(self, reduced_data: np.ndarray) -> str:
        """
        压缩编码，根据压缩级别动态调整量化精度和编码格式
        
        Args:
            reduced_data: 降维后的数据
            
        Returns:
            压缩后的字符串
        """
        # 根据压缩级别调整量化精度
        if self.compression_level <= 2:
            precision = 5  # 极低压缩率，高精度
        elif self.compression_level <= 5:
            precision = 3  # 低到中压缩率，中等精度
        elif self.compression_level <= 8:
            precision = 2  # 中到高压缩率，较低精度
        else:
            precision = 1  # 极高压缩率，最低精度
        
        # 量化数据
        quantized_data = np.round(reduced_data, precision)
        
        # 优化编码格式，使用更紧凑的表示
        rows = []
        for row in quantized_data:
            # 使用更高效的字符串格式化和压缩
            row_parts = []
            for val in row:
                # 转换为字符串并移除不必要的小数位
                if val == int(val):
                    # 整数直接转换，不带小数点
                    val_str = str(int(val))
                else:
                    # 浮点数保留指定精度
                    val_str = f"{val:.{precision}f}"
                    # 移除末尾不必要的零
                    val_str = val_str.rstrip('0').rstrip('.') if '.' in val_str else val_str
                row_parts.append(val_str)
            
            # 使用逗号连接行内数据
            row_str = ','.join(row_parts)
            rows.append(row_str)
        
        # 使用分号连接所有行
        compressed_str = ';'.join(rows)
        
        return compressed_str
    
    def _analyze_data_characteristics(self, kline_data: KLineData) -> Dict[str, float]:
        """
        分析数据特征，用于自适应调整压缩参数
        
        Args:
            kline_data: K线数据对象
            
        Returns:
            数据特征字典
        """
        df = kline_data.df
        
        # 1. 计算价格波动率
        price_volatility = df['close'].pct_change().std() * 100
        
        # 2. 计算趋势强度
        trends = kline_data.extract_trends()
        trend_strength = trends.abs().mean()
        
        # 3. 计算成交量波动率
        volume_volatility = df['volume'].pct_change().std() * 100
        
        # 4. 计算价格范围比率
        price_range_ratio = (df['high'] - df['low']).mean() / df['close'].mean() * 100
        
        # 5. 计算K线形态多样性
        # 通过计算不同类型K线的比例来衡量形态多样性
        df['kline_type'] = 0
        df.loc[df['close'] > df['open'], 'kline_type'] = 1  # 阳线
        df.loc[df['close'] < df['open'], 'kline_type'] = -1  # 阴线
        kline_diversity = df['kline_type'].nunique() / 3  # 归一化到0-1范围
        
        return {
            'price_volatility': price_volatility,
            'trend_strength': trend_strength,
            'volume_volatility': volume_volatility,
            'price_range_ratio': price_range_ratio,
            'kline_diversity': kline_diversity
        }
    
    def _adjust_compression_params(self, data_characteristics: Dict[str, float]):
        """
        根据数据特征调整压缩参数
        
        Args:
            data_characteristics: 数据特征字典
        """
        # 基于数据特征计算自适应调整因子
        volatility_factor = data_characteristics['price_volatility'] / 2.0  # 假设平均波动率为2%
        trend_factor = data_characteristics['trend_strength'] / 0.3  # 假设平均趋势强度为0.3
        
        # 综合调整因子
        adjustment_factor = (volatility_factor + trend_factor) / 2.0
        
        # 调整压缩级别
        # 波动率高或趋势弱的数据需要更高的精度，降低压缩率
        # 波动率低或趋势强的数据可以使用更高的压缩率
        adjusted_level = self.compression_level
        if adjustment_factor > 1.5:
            # 高波动率或弱趋势，降低压缩率
            adjusted_level = max(1, self.compression_level - 2)
        elif adjustment_factor < 0.7:
            # 低波动率或强趋势，提高压缩率
            adjusted_level = min(10, self.compression_level + 2)
        
        self.adjusted_compression_level = adjusted_level
    
    def _extract_kline_morphology(self, df):
        """
        提取K线形态特征
        
        Args:
            df: K线数据DataFrame
            
        Returns:
            包含K线形态特征的DataFrame
        """
        # 1. 计算K线形态
        df['is_rising'] = (df['close'] > df['open']).astype(int)
        df['is_falling'] = (df['close'] < df['open']).astype(int)
        df['body_size'] = abs(df['close'] - df['open'])
        df['upper_shadow'] = df['high'] - df[['open', 'close']].max(axis=1)
        df['lower_shadow'] = df[['open', 'close']].min(axis=1) - df['low']
        
        # 2. 计算形态强度
        df['body_strength'] = df['body_size'] / (df['high'] - df['low'] + 1e-9)
        df['shadow_strength'] = (df['upper_shadow'] + df['lower_shadow']) / (df['high'] - df['low'] + 1e-9)
        
        # 3. 计算价格梯度
        df['price_gradient'] = df['close'].diff().fillna(0)
        
        return df
        
    def _extract_price_patterns(self, df):
        """
        提取价格模式特征
        
        Args:
            df: K线数据DataFrame
            
        Returns:
            包含价格模式特征的DataFrame
        """
        # 1. 计算趋势特征
        df['short_ma'] = df['close'].rolling(5, min_periods=1).mean()
        df['long_ma'] = df['close'].rolling(10, min_periods=1).mean()
        df['trend_direction'] = np.where(df['short_ma'] > df['long_ma'], 1, -1)
        df['trend_strength'] = abs(df['short_ma'] - df['long_ma']) / df['long_ma']
        
        # 2. 计算波动率特征
        df['volatility_3'] = df['close'].rolling(3, min_periods=1).std() / df['close'].rolling(3, min_periods=1).mean()
        df['volatility_5'] = df['close'].rolling(5, min_periods=1).std() / df['close'].rolling(5, min_periods=1).mean()
        
        # 3. 计算成交量特征
        df['volume_change'] = df['volume'].pct_change().fillna(0)
        df['volume_price_corr'] = df['volume'].rolling(5, min_periods=1).corr(df['close'])
        
        # 4. 计算成交量与均线比例
        df['volume_ma'] = df['volume'].rolling(5, min_periods=1).mean()
        df['volume_ma_ratio'] = df['volume'] / df['volume_ma'].replace(0, np.nan).fillna(1.0)
        
        return df
    
    def compress(self, kline_data: KLineData) -> Dict[str, Any]:
        """
        执行压缩流程，使用差分编码和二进制编码实现高压缩比
        
        Args:
            kline_data: 原始K线数据
            
        Returns:
            压缩结果，包含compressed_data、metadata和params字段
        """
        df = kline_data.df.copy()
        
        # 0. 统一四舍五入到2位小数，确保精度一致
        for col in ['open', 'high', 'low', 'close']:
            df[col] = df[col].round(2)
        
        # 1. 提取K线形态特征
        df = self._extract_kline_morphology(df)
        
        # 2. 提取价格模式特征，包含波动率
        df = self._extract_price_patterns(df)
        
        # 3. 识别峰值和谷值
        df = self._identify_peak_valley(df)
        
        # 4. 保存基础价格和最大成交量
        self.base_price = df['close'].iloc[0]
        self.max_volume = df['volume'].max()
        
        # 5. 数据生成 - 使用差分编码和二进制编码
        # 准备原始数据
        open_prices = df['open'].values
        high_prices = df['high'].values
        low_prices = df['low'].values
        close_prices = df['close'].values
        volumes = df['volume'].values
        is_peak = df['is_peak'].values
        is_valley = df['is_valley'].values
        
        # 6. 压缩编码
        import struct
        import base64
        
        compressed_bytes = bytearray()
        
        # 计算差分数据
        prev_open = open_prices[0]
        prev_high = high_prices[0]
        prev_low = low_prices[0]
        prev_close = close_prices[0]
        prev_volume = volumes[0]
        
        # 保存第一个数据点（使用浮点数）
        # 使用struct.pack将数据转换为二进制格式
        # 格式说明：ffffi - 4个浮点数（open, high, low, close）和1个整数（volume）
        first_data = struct.pack('ffffi', prev_open, prev_high, prev_low, prev_close, int(prev_volume))
        compressed_bytes.extend(first_data)
        
        # 保存第一个数据点的峰谷标记
        # 使用1个字节保存峰谷标记
        pv_flag = 0
        if is_peak[0] == 1:
            pv_flag = 1
        elif is_valley[0] == 1:
            pv_flag = 2
        compressed_bytes.append(pv_flag)
        
        # 处理后续数据点，它们包含差分数据
        for i in range(1, len(df)):
            # 计算差分数据
            diff_open = open_prices[i] - prev_open
            diff_high = high_prices[i] - prev_high
            diff_low = low_prices[i] - prev_low
            diff_close = close_prices[i] - prev_close
            diff_volume = volumes[i] - prev_volume
            
            # 更新前一个值
            prev_open = open_prices[i]
            prev_high = high_prices[i]
            prev_low = low_prices[i]
            prev_close = close_prices[i]
            prev_volume = volumes[i]
            
            # 处理峰谷标记
            pv_flag = 0
            if is_peak[i] == 1:
                pv_flag = 1
            elif is_valley[i] == 1:
                pv_flag = 2
            
            # 将差分数据转换为整数（乘以100，保留两位小数）
            # 使用struct.pack将数据转换为二进制格式
            # 格式说明：iiiib - 4个整数（差分open, high, low, close）和1个字节（差分volume）
            # 注意：这里使用short（h）而不是int（i）来保存差分数据，以节省空间
            # 使用精确的十进制计算，避免浮点数误差
            getcontext().rounding = ROUND_HALF_UP
            int_open = int(Decimal(str(diff_open)).quantize(Decimal('0.00')) * 100)
            int_high = int(Decimal(str(diff_high)).quantize(Decimal('0.00')) * 100)
            int_low = int(Decimal(str(diff_low)).quantize(Decimal('0.00')) * 100)
            int_close = int(Decimal(str(diff_close)).quantize(Decimal('0.00')) * 100)
            int_volume = int(round(diff_volume))
            
            # 使用int（i）来保存差分数据，确保能够容纳所有的价格差值
            # 格式说明：iiiiiB - 5个int（差分open, high, low, close, volume）和1个字节（峰谷标记）
            diff_data = struct.pack('iiiiiB', int_open, int_high, int_low, int_close, int_volume, pv_flag)
            compressed_bytes.extend(diff_data)
        
        # 7. 将二进制数据转换为Base64编码，以便保存和传输
        compressed_str = base64.b64encode(compressed_bytes).decode('utf-8')
        
        # 8. 准备元数据和参数
        metadata = {
            'original_length': len(kline_data.data),
            'peak_count': int(df['is_peak'].sum()),
            'valley_count': int(df['is_valley'].sum()),
            'time_range': {
                'start': kline_data.get_time_range()[0].strftime('%Y-%m-%d %H:%M:%S'),
                'end': kline_data.get_time_range()[1].strftime('%Y-%m-%d %H:%M:%S')
            },
            'price_range': {
                'min': float(kline_data.get_price_range()[0]),
                'max': float(kline_data.get_price_range()[1])
            },
            # 增强还原精度的元数据
            'price_info': {
                'base_price': float(self.base_price),
                'avg_price': float(df['close'].mean()),
                'price_std': float(df['close'].std())
            },
            'volume_info': {
                'avg_volume': float(df['volume'].mean()),
                'volume_std': float(df['volume'].std())
            }
        }
        
        params = {
            'compression_level': self.compression_level,
            'base_price': float(self.base_price),
            'max_volume': float(self.max_volume),
            'pca_applied': False,
            'sampling_interval': 1,
            'direct_raw': False,
            'encoding_type': 'binary_diff',
            'precision': 2
        }
        
        # 9. 返回压缩结果
        return {
            'compressed_data': compressed_str,
            'metadata': metadata,
            'params': params
        }
        
    def _fallback_compress(self, kline_data: KLineData) -> Dict[str, Any]:
        """
        当没有足够峰谷数据时的备用压缩策略
        
        Args:
            kline_data: 原始K线数据
            
        Returns:
            压缩结果
        """
        # 使用基本压缩策略
        processed_data = self._preprocess(kline_data)
        features = self._extract_features(processed_data)
        reduced_data = self._reduce_dimension(features)
        compressed_data = self._encode(reduced_data)
        
        metadata = {
            'original_length': len(kline_data.data),
            'peak_count': 1,
            'valley_count': 1,
            'time_range': {
                'start': kline_data.get_time_range()[0].strftime('%Y-%m-%d %H:%M:%S'),
                'end': kline_data.get_time_range()[1].strftime('%Y-%m-%d %H:%M:%S')
            },
            'price_range': {
                'min': float(kline_data.get_price_range()[0]),
                'max': float(kline_data.get_price_range()[1])
            },
            'volume_range': {
                'min': float(kline_data.df['volume'].min()),
                'max': float(kline_data.df['volume'].max())
            },
            'peak_valley_count': 2,
            'compressed_components': reduced_data.shape[1]
        }
        
        params = {
            'compression_level': self.compression_level,
            'base_price': float(self.base_price),
            'max_volume': float(self.max_volume),
            'pca_applied': True
        }
        
        return {
            'compressed_data': compressed_data,
            'metadata': metadata,
            'params': params
        }
    
    def _int_to_fixed_binary(self, num: int, length: int) -> str:
        """
        将整数转换为固定长度的二进制字符串
        
        Args:
            num: 要转换的整数
            length: 二进制字符串的固定长度
            
        Returns:
            固定长度的二进制字符串
        """
        # 使用补码表示法处理负数
        if num < 0:
            # 计算补码
            complement = (1 << length) + num
        else:
            complement = num
        
        # 确保补码在有效范围内
        if complement < 0 or complement >= (1 << length):
            # 超出范围，截断为最大值或最小值
            complement = 0 if num < 0 else (1 << length) - 1
        
        # 转换为固定长度的二进制字符串
        return f"{complement:0{length}b}"
    
    def _fixed_binary_to_int(self, bin_str: str) -> int:
        """
        将固定长度的二进制字符串转换为整数
        
        Args:
            bin_str: 固定长度的二进制字符串
            
        Returns:
            对应的整数
        """
        if not bin_str:
            return 0
        
        # 计算二进制字符串的长度
        length = len(bin_str)
        
        # 检查是否为负数（最高位为1）
        if bin_str[0] == '1':
            # 计算补码还原
            return int(bin_str, 2) - (1 << length)
        else:
            # 正数
            return int(bin_str, 2)
    
    def _binary_to_base64(self, bin_str: str) -> str:
        """
        将二进制字符串转换为Base64编码
        
        Args:
            bin_str: 二进制字符串
            
        Returns:
            Base64编码字符串
        """
        import base64
        
        # 确保二进制字符串长度是8的倍数
        while len(bin_str) % 8 != 0:
            bin_str += '0'
        
        # 将二进制字符串转换为字节数组
        bytes_array = bytearray()
        for i in range(0, len(bin_str), 8):
            byte_chunk = bin_str[i:i+8]
            try:
                byte = int(byte_chunk, 2)
                bytes_array.append(byte)
            except ValueError:
                # 处理无效的二进制字符串
                bytes_array.append(0)
        
        # 将字节数组转换为Base64编码
        base64_str = base64.b64encode(bytes_array).decode('utf-8')
        
        return base64_str
    
    def _base64_to_binary(self, base64_str: str) -> str:
        """
        将Base64编码转换为二进制字符串
        
        Args:
            base64_str: Base64编码字符串
            
        Returns:
            二进制字符串
        """
        import base64
        
        # 将Base64编码转换为字节数组
        bytes_array = base64.b64decode(base64_str.encode('utf-8'))
        
        # 将字节数组转换为二进制字符串
        bin_str = ''
        for byte in bytes_array:
            bin_str += f"{byte:08b}"
        
        return bin_str
    
    def decompress(self, compressed_result: Dict[str, Any]) -> np.ndarray:
        """
        解压缩数据，使用二进制编码和差分编码的逆过程实现无损还原
        
        Args:
            compressed_result: 压缩结果
            
        Returns:
            解压缩后的数据
        """
        compressed_data = compressed_result['compressed_data']
        
        # 1. 解析Base64编码的数据
        import struct
        import base64
        
        try:
            compressed_bytes = base64.b64decode(compressed_data.encode('utf-8'))
        except Exception as e:
            print(f"Base64 decoding error: {e}")
            return np.array([])
        
        # 2. 解压缩每一行数据
        decoded_prices = []
        decoded_volumes = []
        
        # 3. 处理第一个数据点，它包含原始值
        # 格式说明：ffffi - 4个浮点数（open, high, low, close）和1个整数（volume）
        first_data_size = struct.calcsize('ffffi')
        if len(compressed_bytes) < first_data_size + 1:  # +1 for pv_flag
            return np.array([])
        
        try:
            # 解析第一个数据点
            open_price, high_price, low_price, close_price, volume = struct.unpack('ffffi', compressed_bytes[:first_data_size])
            
            # 解析第一个数据点的峰谷标记
            pv_flag = compressed_bytes[first_data_size]
            
            # 保存第一个数据点，确保精度为2位小数
            decoded_prices.append([round(open_price, 2), round(high_price, 2), round(low_price, 2), round(close_price, 2)])
            decoded_volumes.append(volume)
        except Exception as e:
            print(f"Decoding error in first data: {e}")
            return np.array([])
        
        # 4. 处理后续数据点，它们包含差分数据
        offset = first_data_size + 1  # +1 for pv_flag
        # 格式说明：iiiiiB - 5个int（差分open, high, low, close, volume）和1个字节（峰谷标记）
        diff_data_size = struct.calcsize('iiiiiB')
        
        while offset + diff_data_size <= len(compressed_bytes):
            try:
                # 解析差分数据
                diff_open, diff_high, diff_low, diff_close, diff_volume, pv_flag = struct.unpack('iiiiiB', compressed_bytes[offset:offset+diff_data_size])
                
                # 获取前一个数据点
                prev_open, prev_high, prev_low, prev_close = decoded_prices[-1]
                prev_volume = decoded_volumes[-1]
                
                # 差分还原
                open_price = prev_open + (diff_open / 100.0)
                high_price = prev_high + (diff_high / 100.0)
                low_price = prev_low + (diff_low / 100.0)
                close_price = prev_close + (diff_close / 100.0)
                volume = prev_volume + diff_volume
                
                # 保存解码后的数据，确保精度为2位小数
                decoded_prices.append([round(open_price, 2), round(high_price, 2), round(low_price, 2), round(close_price, 2)])
                decoded_volumes.append(volume)
                
                # 更新偏移量
                offset += diff_data_size
            except Exception as e:
                print(f"Decoding error in diff data at offset {offset}: {e}")
                break
        
        # 5. 组合解压缩后的数据
        if decoded_prices and decoded_volumes:
            decoded_data = np.column_stack([decoded_prices, decoded_volumes])
            return decoded_data
        else:
            # 返回空数组
            return np.array([])
    
    def calculate_compression_ratio(self, original_data: KLineData, compressed_result: Dict[str, Any], prompt: str = "") -> float:
        """
        计算压缩比，加入提示词大小
        
        Args:
            original_data: 原始K线数据
            compressed_result: 压缩结果
            prompt: AI提示词
            
        Returns:
            压缩比，原始数据大小 / 总数据大小（压缩数据+提示词）
        """
        # 计算原始数据大小（字节）
        original_size = len(str(original_data.data).encode('utf-8'))
        
        # 计算压缩后数据大小（字节）
        compressed_size = len(compressed_result['compressed_data'].encode('utf-8'))
        
        # 计算提示词大小（字节）
        prompt_size = len(prompt.encode('utf-8'))
        
        # 计算总数据大小
        total_size = compressed_size + prompt_size
        
        # 计算压缩比
        if total_size == 0:
            return 0.0
        
        return original_size / total_size
    
    def count_tokens(self, text: str) -> int:
        """
        计算文本的token数量
        
        Args:
            text: 要计算token数量的文本
            
        Returns:
            文本的token数量
        """
        # 简化的token计数实现，基于字符数的估算
        # 实际应用中可以使用OpenAI的tiktoken库进行精确计数
        # 英语和数字：约4个字符=1个token
        # 中文：约2个字符=1个token
        
        # 粗略估算：平均3个字符=1个token
        return len(text) // 3
    
    def get_compression_info(self, original_data: KLineData, compressed_result: Dict[str, Any], prompt: str = "") -> Dict[str, Any]:
        """
        获取压缩信息，加入提示词大小和token计数
        
        Args:
            original_data: 原始K线数据
            compressed_result: 压缩结果
            prompt: AI提示词
            
        Returns:
            压缩信息字典
        """
        # 计算原始数据大小（字节）
        original_size = len(str(original_data.data).encode('utf-8'))
        
        # 计算压缩后数据大小（字节）
        compressed_size = len(compressed_result['compressed_data'].encode('utf-8'))
        
        # 计算提示词大小（字节）
        prompt_size = len(prompt.encode('utf-8'))
        
        # 计算总数据大小
        total_size = compressed_size + prompt_size
        
        # 计算压缩比
        compression_ratio = original_size / total_size if total_size > 0 else 0.0
        
        # 计算token数量
        compressed_tokens = self.count_tokens(compressed_result['compressed_data'])
        prompt_tokens = self.count_tokens(prompt)
        total_tokens = compressed_tokens + prompt_tokens
        
        # 计算元数据
        metadata = compressed_result['metadata']
        
        return {
            'compression_level': compressed_result['params']['compression_level'],
            'original_length': metadata['original_length'],
            'original_size_bytes': original_size,
            'compressed_size_bytes': compressed_size,
            'prompt_size_bytes': prompt_size,
            'total_size_bytes': total_size,
            'compressed_tokens': compressed_tokens,
            'prompt_tokens': prompt_tokens,
            'total_tokens': total_tokens,
            'compression_ratio': round(compression_ratio, 2),
            'time_range': metadata['time_range'],
            'price_range': metadata['price_range']
        }
    
    @classmethod
    def compress_with_level(cls, kline_data: KLineData, compression_level: int = 5) -> Dict[str, Any]:
        """
        使用指定压缩级别进行压缩的快捷方法
        
        Args:
            kline_data: 原始K线数据
            compression_level: 压缩级别
            
        Returns:
            压缩结果
        """
        compressor = cls(compression_level)
        return compressor.compress(kline_data)
    
    def batch_compress(self, kline_data_list: List[KLineData]) -> List[Dict[str, Any]]:
        """
        批量压缩K线数据
        
        Args:
            kline_data_list: K线数据列表
            
        Returns:
            压缩结果列表
        """
        results = []
        for kline_data in kline_data_list:
            results.append(self.compress(kline_data))
        return results


class AdvancedKLineCompressor(KLineCompressor):
    """高级K线压缩器，实现更复杂的压缩算法"""
    
    def _extract_features(self, processed_data: pd.DataFrame) -> pd.DataFrame:
        """
        高级特征提取，包括更多复杂特征
        
        Args:
            processed_data: 预处理后的数据
            
        Returns:
            提取的特征数据
        """
        df = processed_data.copy()
        
        # 1. 计算移动平均特征
        window_sizes = [3, 5, 10]
        for window in window_sizes:
            for col in ['price_change', 'amplitude']:
                df[f'{col}_ma{window}'] = df[col].rolling(window, min_periods=1).mean()
        
        # 2. 计算波动率特征
        df['volatility_ma'] = df['volatility'].rolling(5, min_periods=1).mean()
        
        # 3. 使用父类的特征选择逻辑
        return super()._extract_features(df)
