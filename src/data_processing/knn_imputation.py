# -*- coding: utf-8 -*-
from config.settings import VISUALIZATION_DIR
import os
import pandas as pd
import numpy as np
from sklearn.neighbors import KNeighborsRegressor
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
import seaborn as sns

class KNNImputer:
    def __init__(self, n_neighbors=5):
        self.n_neighbors = n_neighbors
    
    def impute_missing_dates(self, df):
        """KNN插补缺失日期"""
        print("=== KNN插补 ===")
        df = self._prepare_features(df)
        df = self._impute_warehouse_date(df)
        df = self._impute_inspection_date(df)
        temp_cols = ['delta_days', '销售交期_delta', '采购交期_delta', '建立日期_delta', '查货_delta']
        df = df.drop(columns=temp_cols, errors='ignore')
        print("✅ KNN插补完成")
        return df
    
    def _prepare_features(self, df):
        df['delta_days'] = (df['进仓日期'] - df['开船日期']).dt.days
        for col in ['销售交期', '采购交期', '建立日期']:
            df[f'{col}_delta'] = (df[col] - df['开船日期']).dt.days
        X_cols = [f'{col}_delta' for col in ['销售交期', '采购交期', '建立日期']] + ['数量', '采购金额']
        df[X_cols] = df[X_cols].fillna(df[X_cols].median())
        return df
    
    def _impute_warehouse_date(self, df):
        X_cols = ['销售交期_delta', '采购交期_delta', '建立日期_delta', '数量', '采购金额']
        train = df.dropna(subset=['delta_days'])
        missing = df[df['delta_days'].isna()]
        
        if not missing.empty:
            X_train = train[X_cols]
            y_train = train['delta_days'].clip(upper=0)
            X_missing = missing[X_cols]
            
            scaler = StandardScaler()
            X_train_scaled = scaler.fit_transform(X_train)
            X_missing_scaled = scaler.transform(X_missing)
            
            knn = KNeighborsRegressor(n_neighbors=self.n_neighbors)
            knn.fit(X_train_scaled, y_train)
            
            y_pred = knn.predict(X_missing_scaled)
            y_pred = np.clip(y_pred, a_min=None, a_max=0)
            
            df.loc[df['delta_days'].isna(), 'delta_days'] = y_pred
            df['进仓日期'] = df['开船日期'] + pd.to_timedelta(df['delta_days'], unit='D')
            print(f'KNN 插补进仓日期完成，共填补 {len(missing)} 条缺失记录')
            
            # 可视化进仓日期预测效果
            self._plot_predictions(y_train, knn.predict(X_train_scaled), "进仓日期")
        else:
            print('无缺失进仓日期，跳过 KNN 插补')
        return df
    
    def _impute_inspection_date(self, df):
        df['查货_delta'] = (df['查货日期'] - df['开船日期']).dt.days
        
        train_qc = df.dropna(subset=['查货_delta', '跟单QC'])
        missing_qc = df[df['查货日期'].isna() & df['跟单QC'].notna()]
        
        if not missing_qc.empty:
            print(f'发现 {len(missing_qc)} 条有"跟单QC"但缺失"查货日期"的记录，开始 KNN 插补...')
            
            X_cols_qc = ['销售交期_delta', '采购交期_delta', '建立日期_delta', '数量', '采购金额']
            X_train_qc = train_qc[X_cols_qc]
            y_train_qc = train_qc['查货_delta'].clip(upper=0)
            X_missing_qc = missing_qc[X_cols_qc]
            
            scaler_qc = StandardScaler()
            X_train_qc_scaled = scaler_qc.fit_transform(X_train_qc)
            X_missing_qc_scaled = scaler_qc.transform(X_missing_qc)
            
            knn_qc = KNeighborsRegressor(n_neighbors=self.n_neighbors)
            knn_qc.fit(X_train_qc_scaled, y_train_qc)
            
            y_pred_qc = knn_qc.predict(X_missing_qc_scaled)
            y_pred_qc = np.clip(y_pred_qc, a_min=None, a_max=0)
            
            df.loc[missing_qc.index, '查货_delta'] = y_pred_qc
            df.loc[missing_qc.index, '查货日期'] = df.loc[missing_qc.index, '开船日期'] + pd.to_timedelta(y_pred_qc, unit='D')
            
            print(f'KNN 插补"查货日期"完成，共填补 {len(missing_qc)} 条记录')
            
            # ✅ 新增：可视化查货日期预测效果
            self._plot_predictions(y_train_qc, knn_qc.predict(X_train_qc_scaled), "查货日期")
        else:
            print('无"跟单QC"缺失"查货日期"的记录，跳过插补')
        return df

    def _plot_predictions(self, y_true, y_pred, title):
        """可视化预测结果（进仓日期/查货货期）"""
        plt.figure(figsize=(6, 5))
        sns.scatterplot(x=y_true, y=y_pred, alpha=0.7)
        plt.xlabel('实际延迟天数', fontsize=12)
        plt.ylabel('预测延迟天数', fontsize=12)
        plt.title(f'KNN 回归预测效果：{title}（相对于开船日期）', fontsize=13)
        
        # 动态设置参考线范围
        min_val = min(y_true.min(), y_pred.min())
        max_val = 0
        plt.plot([min_val, max_val], [min_val, max_val], 'r--', label='理想预测线')
        plt.legend()
        plt.grid(True, linestyle='--', alpha=0.5)
        plt.tight_layout()
        
        os.makedirs(VISUALIZATION_DIR, exist_ok=True)
        # 使用动态文件名，避免覆盖
        safe_title = title.replace(" ", "").replace("/", "_")
        filename = f"KNN（{safe_title}）插补效果.png"
        plt.savefig(os.path.join(VISUALIZATION_DIR, filename), dpi=300, bbox_inches='tight')
        plt.close()