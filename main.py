# -*- coding: utf-8 -*-
import os
from config.settings import *
from src.utils.helpers import ensure_dir_exists
from src.data_processing.difficulty_completion import DifficultyCompletion
from src.data_processing.color_style_mapping import ColorStyleMapper
from src.data_processing.data_cleaning import DataCleaner
from src.data_processing.knn_imputation import KNNImputer
from src.event_labeling.event_annotator import EventAnnotator
from src.analysis.risk_analysis import RiskAnalyzer
from src.analysis.supplier_analysis import SupplierAnalyzer
from src.analysis.feature_importance import FeatureImportanceAnalyzer
from src.dashboard.supplier_dashboard import SupplierDashboard
import pandas as pd

def main():
    """主程序"""
    print("🚀 开始完整供应链数据处理...")
    
    # 确保目录存在
    ensure_dir_exists(RAW_DATA_DIR)
    ensure_dir_exists(PROCESSED_DATA_DIR)
    
    # 读取原始数据
    df = pd.read_excel(PATH_RAW_DATASET, sheet_name=SHEET_NAME)
    print(f'原始数据条数: {len(df)}')
    
    # 第一阶段：难度系数补齐
    difficulty_completer = DifficultyCompletion()
    df = difficulty_completer.complete_difficulty(df)
    
    # 第二阶段：颜色标签 + 款式归类
    color_style_mapper = ColorStyleMapper(PATH_COLOR_INFO, PATH_STYLE_INFO, SHEET_NAME)
    df = color_style_mapper.map_color_labels(df)
    df = color_style_mapper.map_style_categories(df)
    
    # 第三阶段：数据清洗
    data_cleaner = DataCleaner(APP_ID, BACKUP_RATE)
    df = data_cleaner.clean_data(df)
    
    # 第四阶段：KNN插补
    knn_imputer = KNNImputer(n_neighbors=5)
    df = knn_imputer.impute_missing_dates(df)
    
    # 保存预处理后数据
    df.to_excel(PATH_PREPROCESSED, index=False)
    print(f'✅ 预处理完成！数据已保存：{os.path.abspath(PATH_PREPROCESSED)}')
    print(f'📊 预处理后数据量：{len(df)} 条记录')
    
    # 第五阶段：事件标注
    event_annotator = EventAnnotator()
    df = event_annotator.annotate_events(df)
    
    # 保存标注后数据
    df.to_excel(PATH_LABELED, index=False)
    print(f'✅ 事件标注完成！数据已保存：{os.path.abspath(PATH_LABELED)}')
    
    # 第六阶段：分析
    print("\n=== 开始分析阶段 ===")
    
    # 风险分析
    risk_analyzer = RiskAnalyzer()
    risk_analyzer.analyze_delay_risk(df)
    
    # 供应商分析
    supplier_analyzer = SupplierAnalyzer(min_orders=3)
    supplier_analyzer.analyze_suppliers(df)
    
    # 特征重要性分析
    feature_analyzer = FeatureImportanceAnalyzer()
    feature_analyzer.analyze_feature_importance(df)
    
    print("\n🎉 完整供应链数据处理执行完毕！")
    
    # 可选：启动仪表盘
    launch_dashboard = input("是否启动供应商仪表盘？(y/n): ").lower().strip()
    if launch_dashboard == 'y':
        print("🚀 启动供应商仪表盘...")
        dashboard = SupplierDashboard(PATH_LABELED)
        dashboard.run(debug=True, port=8050, use_reloader=False)

if __name__ == "__main__":
    main()