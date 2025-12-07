# GarmentOTD 🚢👕

*提升服装外贸企业订单准时交付率的智能供应链分析系统*

[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)


GarmentOTD (Garment On-Time Delivery) 是一个专为服装外贸企业设计的供应链数据协同分析平台，通过智能事件标注、风险预测和可视化监控，帮助企业识别交期延误风险，优化准交率。

## 🎯 核心特性

- **智能数据预处理**：自动化清洗多源供应链数据
- **交期事件标注**：精准识别延误根因
- **风险预警引擎**：基于历史数据预测订单延期概率
- **实时监控仪表盘**：多维度展示准交率指标与供应链健康度
- **可配置分析模型**：支持不同品类、供应商的个性化规则

## 📁 项目结构

| 路径 | 说明 |
|------|------|
| `config/` | 配置文件 |
| `data/` | 数据目录 |
| &emsp;`├── raw/` | 原始数据 |
| &emsp;`└── processed/` | 处理后数据 |
| `src/` | 源代码 |
| &emsp;`├── data_processing/` | 数据处理模块 |
| &emsp;`├── event_labeling/` | 事件标注模块 |
| &emsp;`├── analysis/` | 分析模块 |
| &emsp;`├── dashboard/` | 仪表盘模块 |
| &emsp;`└── utils/` | 工具模块 |
| `main.py` | 主程序 |
| `requirements.txt` | 依赖包 |

## 🚀 快速开始

### 环境要求

- Python 3.8+
- pip 21.0+

### 安装依赖

```bash
git clone https://github.com/yourusername/GarmentOTD.git
cd GarmentOTD
pip install -r requirements.txt
```

### 运行项目

```bash
python main.py
```

## 🔧 主要模块详解

### 1. 数据处理模块 (`src/data_processing/`)

- **清洗**：自动处理缺失值、异常日期、重复订单
- **转换**：生成交期天数、产能负荷率等衍生指标
- **整合**：关联订单、生产进度、物流追踪等多表数据

### 2. 事件标注模块 (`src/event_labeling/`)

- **延误识别**：计算实际交期 vs 承诺交期的偏差
- **根因分类**：自动归类为面料、产能、质检、物流、海关等类型
- **影响评估**：量化延误对客户满意度和成本的影响

### 3. 风险分析模块 (`src/analysis/`)

- **风险评分**：基于随机森林/XGBoost预测延期概率
- **供应商画像**：评估各供应商的准交率、质量稳定性
- **缓解建议**：智能推荐备选方案（换供应商、空运改海运等）

### 4. 仪表盘模块 (`src/dashboard/`)

- **准交率趋势**：按周/月/季度展示准交率变化
- **风险热力图**：实时监控高风险订单与供应商
- **根因分析图**：可视化延误主要原因分布
- **交互式下钻**：支持按客户、品类、供应商筛选

## 📄 许可证

本项目遵循 [MIT 许可证](LICENSE) 开源。