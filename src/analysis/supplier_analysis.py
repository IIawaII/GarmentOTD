# -*- coding: utf-8 -*-
from config.settings import VISUALIZATION_DIR
import pandas as pd
import seaborn as sns
import os
import matplotlib.pyplot as plt

class SupplierAnalyzer:
    def __init__(self, min_orders=3):
        self.min_orders = min_orders
    
    def analyze_suppliers(self, df):
        """分析供应商表现"""
        print("=== 供应商分析 ===")
        
        # 构造辅助字段
        df['严重延迟'] = df['事件类型'].str.contains('严重延迟')
        df['中度延迟'] = df['事件类型'].str.contains('中度延迟')
        df['一般延迟'] = df['事件类型'].str.contains('一般延迟')
        df['缺货'] = df['事件类型'].str.contains('缺货')
        df['质量问题'] = df['事件类型'].str.contains('质量问题')
        df['超额出运'] = df['出运数量'] / df['数量'] > 1.05
        
        # 过滤订单数少的供应商
        supp_cnt = df['供应商'].value_counts()
        valid_supp = supp_cnt[supp_cnt >= self.min_orders].index
        df_filtered = df[df['供应商'].isin(valid_supp)]
        
        # 供应商聚合
        supplier = df_filtered.groupby('供应商').agg(
            订单数=('事件类型', 'count'),
            严重延迟率=('严重延迟', 'mean'),
            中度延迟率=('中度延迟', 'mean'),
            一般延迟率=('一般延迟', 'mean'),
            缺货率=('缺货', 'mean'),
            质量问题率=('质量问题', 'mean'),
            超额出运率=('超额出运', 'mean'),
        ).round(3)
        
        # 综合打分
        supplier['可靠性得分'] = (
            5*(1-supplier['严重延迟率']) +
            3*(1-supplier['中度延迟率']) +
            1*(1-supplier['一般延迟率']) +
            2*(1-supplier['缺货率']) +
            3*(1-supplier['质量问题率']) -
            1*supplier['超额出运率']
        ).round(2)
        
        # 排序
        top_suppliers = supplier.sort_values('可靠性得分', ascending=False)
        print("📊 供应商可靠性排名（Top 10）:")
        print(top_suppliers.head(10))
        
        # 可视化
        self._visualize_suppliers(supplier)
        
        print("✅ 供应商分析完成")
        return supplier
    
    def _visualize_suppliers(self, supplier):
        """可视化供应商分析：每张图单独保存为一个文件"""
    
        # 设置中文字体为 SimHei
        plt.rcParams['font.family'] = 'SimHei'
        # 防止负号显示为方块
        plt.rcParams['axes.unicode_minus'] = False

        os.makedirs(VISUALIZATION_DIR, exist_ok=True)

        # === 供应商可靠性象限图 ===
        plt.figure(figsize=(8, 6))
        sns.scatterplot(
            data=supplier,
            x='严重延迟率',
            y='质量问题率',
            size='订单数',
            hue='可靠性得分',
            palette='RdYlGn',
            sizes=(50, 500)
        )
        plt.title('供应商可靠性象限图')
        plt.xlabel('严重延迟率')
        plt.ylabel('质量问题率')
        plt.axhline(supplier['质量问题率'].median(), ls='--', c='gray')
        plt.axvline(supplier['严重延迟率'].median(), ls='--', c='gray')
        plt.tight_layout()
        plt.savefig(os.path.join(VISUALIZATION_DIR, "供应商可靠性象限图.png"), dpi=300, bbox_inches='tight')
        plt.close()

        # === Top 15 供应商可靠性得分 ===
        plt.figure(figsize=(8, 10))
        top10 = supplier.nlargest(10, '可靠性得分')
        sns.barplot(
            data=top10.reset_index(),
            x='可靠性得分',
            y='供应商',
            hue='供应商',
            palette='Blues_d',
            legend=False
)
        plt.title('Top 10 供应商可靠性得分')
        plt.tight_layout()
        plt.savefig(os.path.join(VISUALIZATION_DIR, "供应商可靠性得分.png"), dpi=300, bbox_inches='tight')
        plt.close()

        # === 延迟率分布箱线图 ===
        plt.figure(figsize=(8, 6))
        delay_cols = ['严重延迟率', '中度延迟率', '一般延迟率']
        supplier[delay_cols].plot(kind='box')
        plt.title('延迟率分布')
        plt.ylabel('延迟率')
        plt.tight_layout()
        plt.savefig(os.path.join(VISUALIZATION_DIR, "延迟率分布箱线图.png"), dpi=300, bbox_inches='tight')
        plt.close()

        # === 可靠性得分分布直方图===
        plt.figure(figsize=(8, 6))
        plt.hist(supplier['可靠性得分'], bins=20, color='skyblue', edgecolor='black')
        plt.title('供应商可靠性得分分布')
        plt.xlabel('可靠性得分')
        plt.ylabel('供应商数量')
        plt.tight_layout()
        plt.savefig(os.path.join(VISUALIZATION_DIR, "供应商可靠性得分分布.png"), dpi=300, bbox_inches='tight')
        plt.close()