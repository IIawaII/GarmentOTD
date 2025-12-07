# -*- coding: utf-8 -*-
import pandas as pd

class ColorStyleMapper:
    def __init__(self, color_info_path, style_info_path, sheet_name=0):
        self.color_info = pd.read_excel(color_info_path, sheet_name=sheet_name)
        self.style_info = pd.read_excel(style_info_path, sheet_name=sheet_name)
    
    def map_color_labels(self, df):
        """添加颜色标签"""
        print("=== 颜色标签映射 ===")
        
        # 准备颜色映射
        color_mapping = self.color_info[['颜色', '底色', '配色1', '配色2', '类型1', '类型2', '备注']].copy()
        color_mapping.set_index('颜色', inplace=True)
        new_columns = ['底色', '配色1', '配色2', '类型1', '类型2', '备注']
        
        # 循环合并版
        expanded_rows = []
        for _, row in df.iterrows():
            color_val = row['颜色']
            base_row = row.drop('颜色').to_dict()
            if color_val in color_mapping.index:
                mapped = color_mapping.loc[color_val]
                for col in new_columns:
                    base_row[col] = mapped[col]
            else:
                for col in new_columns:
                    base_row[col] = None
            expanded_rows.append(base_row)
        
        df_expanded = pd.DataFrame(expanded_rows)
        
        # 调整列顺序
        original_columns = df.columns.tolist()
        color_idx = original_columns.index('颜色')
        final_col_order = (
            original_columns[:color_idx] +
            new_columns +
            original_columns[color_idx + 1:]
        )
        df_expanded = df_expanded[final_col_order]
        
        print("✅ 颜色标签映射完成")
        return df_expanded
    
    def map_style_categories(self, df):
        """款式归类"""
        print("=== 款式归类 ===")
        
        style_dict = self.style_info.set_index('款式')['分类'].to_dict()
        df['款式'] = df['款式'].map(style_dict)
        
        # 未匹配→其它
        unmapped = df['款式'].isna()
        if unmapped.any():
            print("⚠️  警告：发现未定义的款式，已设为'其它'")
            df.loc[unmapped, '款式'] = '其它'
        
        print(f"✅ 款式归类完成！当前'款式'列唯一值: {df['款式'].nunique()} 个")
        print("📊 归类后分布：")
        print(df['款式'].value_counts().sort_index())
        
        return df