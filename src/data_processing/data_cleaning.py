# -*- coding: utf-8 -*-
import pandas as pd
import numpy as np
from ..utils.helpers import get_usd_to_rmb_rate

class DataCleaner:
    def __init__(self, app_id, backup_rate):
        self.app_id = app_id
        self.backup_rate = backup_rate
    
    def clean_data(self, df):
        """执行数据清洗"""
        print("=== 数据清洗 ===")
        
        # 统一日期字段格式
        date_columns = ['销售交期', '采购交期', '进仓日期', '开船日期', '建立日期', '查货日期', '产前样批复时间']
        for col in date_columns:
            if col in df.columns:
                df[col] = pd.to_datetime(df[col], errors='coerce')
        
        # 基础数值字段
        numeric_columns = ['数量', '出运数量', '采购金额']
        for col in numeric_columns:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors='coerce')
        
        # 清洗颜色字段
        if '颜色' in df.columns:
            df['颜色'] = df['颜色'].astype(str)
            mask = (df['颜色'].str.contains('待定', na=False) |
                    df['颜色'].isin(['', 'nan', 'None']) |
                    df['颜色'].isna())
            df.loc[mask, '颜色'] = '待定'
        
        # USD->RMB 汇率换算
        df = self._convert_usd_to_rmb(df)
        
        # 过滤出运状态
        if '出运状态' in df.columns:
            bad = df['出运状态'] == '未出运'
            df = df[~bad].copy()
            print(f'已剔除 {bad.sum()} 条出运状态为"未出运"的记录')
        
        # 剔除进仓日期 > 开船日期
        if all(col in df.columns for col in ['进仓日期', '开船日期']):
            bad = df['进仓日期'] > df['开船日期']
            df = df[~bad].copy()
            print(f'已剔除 {bad.sum()} 条进仓日期晚于开船日期的记录')
        
        # 剔除查货日期 > 开船日期
        if all(col in df.columns for col in ['查货日期', '开船日期']):
            bad = df['查货日期'] > df['开船日期']
            df = df[~bad].copy()
            print(f'已剔除 {bad.sum()} 条查货日期晚于开船日期的记录')
        
        # 3σ异常值检测
        df = self._remove_outliers(df)
        
        print("✅ 数据清洗完成")
        return df
    
    def _convert_usd_to_rmb(self, df):
        """USD转RMB汇率换算"""
        if all(col in df.columns for col in ['采购币别', '采购金额', '采购交期']):
            usd_mask = df['采购币别'] == 'USD'
            usd_rows = df[usd_mask]
            if not usd_rows.empty:
                print(f'发现 {len(usd_rows)} 条USD记录，开始汇率换算...')
                for idx, row in usd_rows.iterrows():
                    exchange_date = row['采购交期']
                    if pd.isna(exchange_date):
                        exchange_date = row['建立日期']
                    date_str = exchange_date.strftime('%Y-%m-%d') if pd.notna(exchange_date) else None
                    rate = get_usd_to_rmb_rate(date_str, self.app_id, self.backup_rate)
                    original = row['采购金额']
                    if pd.notna(original):
                        rmb_amt = round(original * rate, 2)
                        df.at[idx, '采购金额'] = rmb_amt
                        df.at[idx, '采购币别'] = 'RMB'
        return df
    
    def _remove_outliers(self, df):
        """3σ异常值检测"""
        if all(col in df.columns for col in ['数量', '出运数量']):
            df = df.dropna(subset=['数量', '出运数量'])
            df['超额比例'] = (df['出运数量'] - df['数量']) / df['数量']
            mu, sigma = df['超额比例'].mean(), df['超额比例'].std()
            lo, hi = mu - 3*sigma, mu + 3*sigma
            mask = (df['超额比例'] >= lo) & (df['超额比例'] <= hi)
            df_clean = df[mask].copy()
            n_del = len(df) - len(df_clean)
            print(f'超额比例 均值={mu:.3f}，标准差={sigma:.3f}，3σ区间 [{lo:.3f}, {hi:.3f}]')
            print(f'共删除 {n_del} 条极端超额记录，占 {n_del/len(df)*100:.2f}%')
            return df_clean.drop(columns=['超额比例'])
        else:
            print('缺少数量或出运数量字段，跳过3σ异常值检测')
            return df