# -*- coding: utf-8 -*-
import matplotlib.pyplot as plt
import os
import platform

# 文件路径配置
SHEET_NAME = 0
DATA_DIR = "data"
RAW_DATA_DIR = os.path.join(DATA_DIR, "raw")
PROCESSED_DATA_DIR = os.path.join(DATA_DIR, "processed")

# 原始数据文件
PATH_COLOR_INFO = os.path.join(RAW_DATA_DIR, "颜色信息.xlsx")
PATH_STYLE_INFO = os.path.join(RAW_DATA_DIR, "款式信息.xlsx")
PATH_RAW_DATASET = os.path.join(RAW_DATA_DIR, "赛题数据集.xlsx")

# 处理后数据文件
PATH_PREPROCESSED = os.path.join(PROCESSED_DATA_DIR, "预处理好后的数据集.xlsx")
PATH_LABELED = os.path.join(PROCESSED_DATA_DIR, "标注好后的数据集.xlsx")

# 汇率参数
APP_ID = 'f5e9c16b5e204cfcb76fd72fc406f936' # OpenExchangeRates的API，'f5e9c16b5e204cfcb76fd72fc406f936'为我们生成的API密钥
BACKUP_RATE = 6.9                           # 兜底汇率

# 根据操作系统设置字体
if platform.system() == 'Windows':   # Windows
    rc_font = ['SimHei', 'Microsoft YaHei']
elif platform.system() == 'Darwin':  # macOS
    rc_font = ['Arial Unicode MS', 'PingFang SC']
else:                                # Linux
    rc_font = ['DejaVu Sans', 'Noto Sans CJK SC', 'WenQuanYi Zen Hei']

# 写入 rcParams
plt.rcParams['font.sans-serif'] = rc_font
plt.rcParams['axes.unicode_minus'] = False

# 可视化保存路径
VISUALIZATION_DIR = "images"