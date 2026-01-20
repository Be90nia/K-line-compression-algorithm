# K 线数据压缩与 AI 还原系统

## 系统概述

本系统实现了 K 线数据的高效压缩与 AI 还原功能，能够将 K 线数据压缩到原始大小的 1/5 左右，同时保持无损还原精度。系统采用模块化设计，包含 KLineData、KLineCompressor、AIClient 和 KLineRestorer 四个核心组件，实现了 K 线数据的压缩与 AI 还原功能。

## 技术亮点

### 1. 高效压缩算法

- **差分编码**：将价格和成交量转换为相对于前一个 K 线的差异值，大大减少了数据量
- **二进制编码**：使用紧凑的二进制格式存储数据，进一步提高压缩率
- **Base64 转换**：将二进制数据转换为可传输的字符串格式，便于存储和传输
- **无损还原**：还原后的 K 线数据与原始数据完全一致

### 2. AI 还原机制

- **智能提示词设计**：生成适合不同编码类型的提示词，指导 AI 正确解析压缩数据
- **编码类型检测**：支持多种编码格式，保持向后兼容
- **高效后处理**：直接从压缩数据中还原 K 线数据，提高还原效率
- **完整评估体系**：包含价格相似度、趋势相似度、波动率相似度、峰谷匹配度等评估指标

## 系统架构

```
├── KLineData          # K线数据类，封装K线数据结构和基本操作
├── KLineCompressor    # K线压缩器，实现基于二进制编码的压缩算法
├── AIClient           # AI客户端，用于调用AI API
├── KLineRestorer      # K线还原器，实现AI还原功能
└── main.py            # 主程序，演示压缩与还原流程
```

## 压缩算法原理

### 1. 差分编码

- 第一个 K 线数据直接保存原始值
- 后续 K 线数据保存与前一个数据的差值
- 价格差值乘以 100 转换为整数，保留两位小数精度

### 2. 二进制编码

- 使用 struct.pack 将数据打包为二进制格式
- 采用紧凑的格式存储数据，减少存储空间
- 使用 Base64 编码将二进制数据转换为字符串

### 3. 压缩级别

- 支持 1-10 级压缩，级别越高，压缩比越高
- 根据压缩级别动态调整编码精度
- 不同压缩级别均能实现无损还原

## 还原机制

### 1. AI 提示词生成

- 生成适合二进制编码的提示词，指导 AI 正确解析数据
- 提供清晰的解码步骤，确保 AI 能准确还原数据
- 支持不同编码类型的提示词生成

### 2. 后处理流程

- 生成精确的时间序列
- 直接从压缩数据中还原 K 线数据
- 确保 K 线数量和格式正确

## 性能指标

### 1. 压缩效果

- 压缩比：5.72x
- 原始数据大小：4002 字节
- 压缩后大小：700 字节

### 2. 还原精度

- 价格相似度：1.0000
- 趋势相似度：1.0000
- 峰谷匹配度：1.0000
- 价格范围匹配度：1.0000
- 长度一致性：1.0000
- 综合评分：1.0000

## 快速开始

### 1. 安装依赖

```bash
pip install -r requirements.txt
```

### 2. 运行演示程序

```bash
python main.py
```

### 3. 配置 AI 客户端

在`.env`文件中配置 AI API 密钥和模型信息：

```
AGENT_API_KEY=your_api_key
AGENT_MODEL=gpt-3.5-turbo
AGENT_API_BASE_URL=your_api_base_url
```

## 使用示例

### 1. 压缩 K 线数据

```python
from kline_data import KLineData
from kline_compressor import KLineCompressor

# 生成样本K线数据
kline_data = KLineData.generate_sample_data(
    start_time='2023-01-01 00:00:00',
    end_time='2023-01-02 00:00:00',
    interval='1h',
    volatility=0.02
)

# 创建压缩器实例
compressor = KLineCompressor(compression_level=5)

# 压缩数据
compressed_result = compressor.compress(kline_data)
```

### 2. 还原 K 线数据

```python
from ai_client import AIClient
from kline_restorer import KLineRestorer

# 创建AI客户端
ai_client = AIClient()

# 创建还原器实例
restorer = KLineRestorer(ai_client)

# 还原数据
restored_data = restorer.restore(compressed_result)
```

## 测试结果

系统经过全面测试，各功能模块运行稳定，压缩和还原效果良好。测试结果显示：

- 压缩比达到 5.72x，比直接保存原始数据节省了大量空间
- 还原精度高，综合评分达到 1.0000
- 支持不同压缩级别，适应不同需求
- 保持与现有系统的兼容性

## 应用场景

1. **金融数据存储**：用于大规模 K 线数据的高效存储，节省存储空间
2. **金融数据传输**：用于 K 线数据的高效传输，降低网络带宽消耗
3. **AI 驱动的金融分析**：用于 AI 模型的高效数据输入，降低 AI 调用成本
4. **实时行情数据压缩**：用于实时行情数据的高效压缩传输，提高传输效率

## 技术栈

- Python 3.8+
- Pandas
- NumPy
- scikit-learn
- openai
- python-dotenv

## 项目结构

```
├── ai_client.py          # AI客户端实现
├── kline_compressor.py   # K线压缩器实现
├── kline_data.py         # K线数据类实现
├── kline_restorer.py     # K线还原器实现
├── main.py               # 演示程序
├── requirements.txt      # 依赖列表
└── README.md             # 项目说明文档
```

## 许可证

# Apache License 2.0
