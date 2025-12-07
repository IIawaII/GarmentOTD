# -*- coding: utf-8 -*-
from config.settings import VISUALIZATION_DIR
import os
import pandas as pd
import numpy as np
import lightgbm as lgb
from lightgbm import early_stopping, log_evaluation
import shap
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

class FeatureImportanceAnalyzer:
    def __init__(self):
        self.encoders = {}
        self.model = None
    
    def analyze_feature_importance(self, df):
        """分析特征重要性"""
        print("=== 特征重要性分析 ===")
        
        # 构造目标变量
        df['延迟天数'] = (df['开船日期'] - df['销售交期']).dt.days
        
        # 特征工程
        cat_cols = ['品牌', '业务小组', '业务员', '底色', '配色1', '配色2',
                    '类型1', '类型2', '运输方式', '生产类型', '供应商', '采购审批',
                    '出运状态', '款式', '难度系数', '年份']
        
        num_cols = ['数量', '采购金额', '销售交期', '采购交期', '建立日期',
                    '进仓日期', '查货日期']
        
        # 保留存在且缺失率<30%的列
        keep_cols = [c for c in cat_cols + num_cols if c in df.columns]
        keep_cols = [c for c in keep_cols if df[c].isnull().mean() < 0.3]
        
        # 剔除datetime类型列
        dt_cols = df[keep_cols].select_dtypes(include=['datetime64']).columns
        keep_cols = [c for c in keep_cols if c not in dt_cols]
        
        print(f'最终入模特征: {keep_cols}')
        df_model = df[keep_cols + ['延迟天数']].copy()
        
        # 类别特征编码
        for col in keep_cols:
            if col in cat_cols:
                le = LabelEncoder()
                df_model[col] = le.fit_transform(df_model[col].astype(str))
                self.encoders[col] = le
        
        # 划分训练/测试
        X = df_model[keep_cols].copy()
        y = df_model['延迟天数']
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42)
        
        # LightGBM训练
        lgb_params = dict(
            objective='regression',
            metric='rmse',
            n_estimators=200, 
            learning_rate=0.05, 
            max_depth=6, 
            reg_alpha=0.1, 
            reg_lambda=0.1, 
            subsample=0.8, 
            colsample_bytree=0.8, 
            random_state=42, 
            verbose=-1, 
        )
        
        self.model = lgb.LGBMRegressor(**lgb_params) # type: ignore
        self.model.fit(
            X_train, y_train,
            eval_set=[(X_test, y_test)],
            callbacks=[
                early_stopping(100),
                log_evaluation(0)
            ]
        )
        
        # SHAP解释
        explainer = shap.TreeExplainer(self.model)
        shap_values = explainer.shap_values(X)
        
        # 特征重要性排名
        shap_sum = np.abs(shap_values).mean(axis=0)
        feat_imp = pd.DataFrame({
            'feature': X.columns,
            'shap_abs': shap_sum
        }).sort_values('shap_abs', ascending=False)
        
        print('SHAP 前 20 特征：')
        print(feat_imp.head(20))
        
        # 可视化
        self._visualize_importance(shap_values, X, feat_imp)
        
        print("✅ 特征重要性分析完成")
        return feat_imp
    
    def _visualize_importance(self, shap_values, X, feat_imp):
        """可视化特征重要性（SHAP 汇总图 + 重要性柱状图）"""
        # 设置中文字体为 SimHei
        plt.rcParams['font.family'] = 'SimHei'
        # 防止负号显示为方块
        plt.rcParams['axes.unicode_minus'] = False
        # ===== 1. SHAP 汇总图 =====
        plt.figure(figsize=(12, 8))
        shap.summary_plot(
            shap_values,
            X,
            max_display=20,
            show=False,
            plot_type="dot",
            color_bar_label="特征值"
        )
        plt.title('SHAP 特征重要性汇总图（前20特征）', fontsize=14, pad=20)
        plt.xlabel('SHAP 值（对延迟天数的影响）', fontsize=12)
        plt.ylabel('特征名称', fontsize=12)
        plt.tight_layout()
        
        os.makedirs(VISUALIZATION_DIR, exist_ok=True)
        
        plt.savefig(
            os.path.join(VISUALIZATION_DIR, "SHAP特征重要性汇总图.png"),
            dpi=300,
            bbox_inches='tight'
        )
        plt.close()

        # ===== 2. SHAP 平均绝对值柱状图（Top 10）=====
        top_n = min(10, len(feat_imp))
        plt.figure(figsize=(10, top_n * 0.6))

        # 取 TopN 并倒序，让最重要的特征在最上面
        plot_df = feat_imp.head(top_n).iloc[::-1].reset_index(drop=True)

        sns.barplot(
            data=plot_df,
            x='shap_abs',
            y='feature',
            hue='feature',        
            palette='Blues',
            legend=False          
        )

        plt.title(f'LightGBM 模型：SHAP 平均绝对重要性（前{top_n}特征）', fontsize=14)
        plt.xlabel('平均绝对 SHAP 值', fontsize=12)
        plt.ylabel('特征名称', fontsize=12)
        plt.grid(axis='x', linestyle='--', alpha=0.6)
        plt.tight_layout()

        os.makedirs(VISUALIZATION_DIR, exist_ok=True)
        plt.savefig(
            os.path.join(VISUALIZATION_DIR, "SHAP特征重要性柱状图.png"),
            dpi=300,
            bbox_inches='tight'
        )
        plt.close()
