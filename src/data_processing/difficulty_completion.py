# -*- coding: utf-8 -*-
import pandas as pd
import numpy as np
import re

class DifficultyCompletion:
    def __init__(self):
        self.KEY_HARD = [
            '返修', '返工', '客诉', '工厂承担', '色差', '修色', '尺寸不稳定', '偏大', '偏小',
            '担保出运', '抽纱', '接线不良', '起吊', '扭', '爆口', '掉坑', '脏污', '水印',
            '针路印', '印花有缺口', '粘连', '走前', '下摆不直', '未拷边', '线头', '环口'
        ]
        self.KEY_EASY = ['全部出运', '无异常', '合格', 'OK', '尾查已通过']
    
    def score_row(self, row: pd.Series) -> int:
        """为单行数据打分"""
        score = 0
        
        # 款式复杂度
        style = str(row.get('款式', ''))
        if re.search(r'连体|西装|外套|夹克|厚类', style):
            score += 25
        elif re.search(r'连衣裙|半身裙|裤装', style):
            score += 15
        elif re.search(r'衬衫|T桖|背心|吊带', style):
            score += 5

        # 生产类型
        if str(row.get('生产类型', '')) == '梭织':
            score += 15

        # 数量
        qty = pd.to_numeric(row.get('数量', 0), errors='coerce')
        if qty >= 1000:
            score += 15
        elif qty >= 500:
            score += 8

        # 验货结果
        chk = str(row.get('验货结果', ''))
        if '担保' in chk or '返修' in chk:
            score += 20
        elif '部分出运' in chk:
            score += 8

        # 备注关键词
        note = str(row.get('跟单备注', '')) + str(row.get('业务员备注', ''))
        note = note.lower()
        if any(k in note for k in self.KEY_HARD):
            score += 20
        if any(k in note for k in self.KEY_EASY):
            score -= 10

        # 颜色/印花
        color = str(row.get('颜色', ''))
        if re.search(r'印花|条纹|格子|多色|烫钻|绣花', color):
            score += 10

        return max(0, min(100, score))
    
    def score2level(self, x):
        """分数映射到等级"""
        if x >= 80:
            return 'E'
        elif x >= 60:
            return 'D'
        elif x >= 40:
            return 'C'
        elif x >= 20:
            return 'B'
        else:
            return 'A'
    
    def complete_difficulty(self, df):
        """补齐难度系数"""
        print("=== 难度系数补齐 ===")
        
        # 统一空值
        df['难度系数'] = df['难度系数'].astype(str).str.strip()
        df.loc[df['难度系数'].isin(['', 'nan', 'NaN', 'None']), '难度系数'] = np.nan
        
        # 补齐缺失值
        mask = df['难度系数'].isna()
        df.loc[mask, '难度系数'] = (
            df[mask].apply(self.score_row, axis=1).apply(self.score2level)
        )
        
        # 冲突检查
        conflict = df.groupby(['订单号', '颜色']).filter(lambda g: g['难度系数'].nunique() > 1)
        if not conflict.empty:
            print('⚠️  发现同一订单+颜色存在多种难度系数，请人工复核：')
            print(conflict[['订单号', '颜色', '难度系数']].drop_duplicates())
        
        print(f"✅ 难度系数补齐完成！共补齐 {mask.sum()} 条缺失记录")
        print("📊 难度系数分布：")
        print(df['难度系数'].value_counts().sort_index())
        
        return df