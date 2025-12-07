# -*- coding: utf-8 -*-
from config.settings import VISUALIZATION_DIR
import os
import seaborn as sns
import matplotlib.pyplot as plt

class RiskAnalyzer:
    def __init__(self):
        pass
    
    def analyze_delay_risk(self, df):
        """分析延迟风险相关性"""
        print("=== 延迟风险分析 ===")
        
        # 标记延迟事件
        df['delay'] = df['事件类型'].astype(str).str.contains('延迟', na=False).astype(int)
        df_sub = df[df['delay'] == 1].copy()
        
        # 定义风险特征列
        cols = ['底色', '配色1', '类型1', '备注', '款式', '类型', '运输方式', '数量', '采购金额']
        
        # 计算各特征的延迟率（含非延迟样本）
        risk_code = {}
        for c in cols:
            if c in df.columns:
                # 使用全局分组计算延迟率（含非延迟样本）
                rate = df.groupby(c)['delay'].mean()
                risk_code[c] = rate
        
        # 映射风险编码到延迟子集
        code_cols = []
        for c in cols:
            if c in df_sub.columns:
                col_name = f'{c}_risk'
                df_sub[col_name] = df_sub[c].map(risk_code[c])
                code_cols.append(col_name)
        
        # 仅当有至少两个风险特征时绘制热力图
        if len(code_cols) >= 2:           
            corr_mat = df_sub[code_cols].corr()
            
            # 清理特征名用于显示
            display_names = [name.replace('_risk', '') for name in code_cols]
            
            # 设置绘图风格
            plt.figure(figsize=(10, 8))
            sns.set_style("white")
            
            # 设置中文字体为 SimHei
            plt.rcParams['font.family'] = 'SimHei'
            # 防止负号显示为方块
            plt.rcParams['axes.unicode_minus'] = False
            
            sns.heatmap(
                corr_mat,
                mask=None,  
                annot=True,
                fmt='.2f',
                cmap='YlGnBu',  
                center=0,
                square=True,
                linewidths=0.5,
                cbar_kws={'shrink': 0.8, 'label': 'Pearson 相关系数'},
                xticklabels=display_names,
                yticklabels=display_names
            )
            
            plt.title('延迟风险特征相关性热力图', fontsize=14, pad=20)
            plt.xticks(rotation=45, ha='right', fontsize=10)
            plt.yticks(rotation=0, fontsize=10)
            plt.tight_layout()
            
            # 确保目录存在并保存高清图
            os.makedirs(VISUALIZATION_DIR, exist_ok=True)
            plt.savefig(
                os.path.join(VISUALIZATION_DIR, "延迟风险热力图.png"),
                dpi=300,
                bbox_inches='tight'
            )
            plt.close()
        else:
            print("⚠️ 风险特征不足，跳过热力图绘制。")
        
        print("✅ 延迟风险分析完成")
        return df_sub