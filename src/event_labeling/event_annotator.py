# -*- coding: utf-8 -*-
from config.settings import VISUALIZATION_DIR
import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from ..utils.helpers import parse_datetime

class EventAnnotator:
    def __init__(self):
        self.MONTH_WINDOW = 6
        self.SUSTAIN_MONTHS = 3
        self.LIFT_THRESH_M = 1.3
        self.ZSCORE_THRESH_M = 0.8
        self.Q_LIFT = 0.80
        self.Q_Z = 0.80
        self.SHORTAGE_RATIO = 0.95
    
    def annotate_events(self, df):
        """事件标注主函数"""
        print("=== 事件标注 ===")
    
        # 准备临时字段
        sale_dt = parse_datetime(df['销售交期'])
        ship_dt = parse_datetime(df['开船日期'])
        delay_d = (ship_dt - sale_dt).dt.days.fillna(0)
        deliver_ratio = (df['出运数量'] / df['数量']).fillna(1).clip(0, 2)
        sale_month = sale_dt.dt.to_period('M')
    
        # 自适应旺季识别
        metric = pd.to_numeric(df['数量'], errors='coerce').fillna(1)
        peak_map = self._infer_peak_months(sale_month, metric)
        is_peak = sale_month.map(peak_map).fillna(False)
    
        # 统计阈值
        q1, med, q3 = delay_d.quantile([0.25, 0.5, 0.75])
        iqr = q3 - q1
        threshold_general = med
        threshold_severe = q3 + 1.5 * iqr
        print(f'⚙️  统计阈值——一般延迟: {threshold_general:.1f}天, 严重延迟: {threshold_severe:.1f}天')
    
        # 事件标注
        remark = (df.get('跟单备注', '').astype(str) +
                df.get('备注', '').astype(str) +
                df.get('验货结果', '').astype(str))
    
        df['事件类型'] = [
            '+'.join(self._build_labels(d, r, p, rem, threshold_general, threshold_severe))
            for d, r, p, rem in zip(delay_d, deliver_ratio, is_peak, remark)
        ]
    
        # 统一调用一个可视化函数，生成直方图和箱线图
        self._plot_delay_analysis(delay_d, threshold_general, threshold_severe, plot_type='distribution')
        self._plot_delay_analysis(delay_d, threshold_general, threshold_severe, plot_type='boxplot')
        
        event_cnt = df['事件类型'].value_counts()

        # 画事件分布
        plt.figure(figsize=(10, 6))
        top10 = event_cnt.head(10)
        sns.barplot(x=top10.values, y=top10.index, hue=top10.index, palette='Blues_r', legend=False)
        plt.title('供应链事件类型分布（Top 10）')
        plt.xlabel('事件数量')
        plt.ylabel('事件类型')
        plt.tight_layout()
        plt.savefig(os.path.join(VISUALIZATION_DIR, "事件类型分布.png"), dpi=300, bbox_inches='tight')
        plt.close()
        
        print("✅ 事件标注完成")
        return df

    def _infer_peak_months(self, s_month, metric):
        """推断旺季月份"""
        df_tmp = pd.DataFrame({'销售月份': s_month, '度量': metric})
        s = df_tmp.groupby('销售月份')['度量'].sum().sort_index()
        full_idx = pd.period_range(s.index.min(), s.index.max(), freq='M')
        s = s.reindex(full_idx, fill_value=0.0)
        baseline, mean_, std_ = self._rolling_stats(s, self.MONTH_WINDOW)
        lift = s / baseline.replace(0, np.nan)
        z = (s - mean_) / std_.replace(0, np.nan)
        peak_m = ((lift >= self.LIFT_THRESH_M) | (z >= self.ZSCORE_THRESH_M)).astype(int)
        is_peak = self._enforce_run_length(peak_m, self.SUSTAIN_MONTHS).astype(bool)
        if not is_peak.any():
            lv = lift.replace([np.inf, -np.inf], np.nan).dropna()
            zv = z.replace([np.inf, -np.inf], np.nan).dropna()
            lq = max(1.05, float(lv.quantile(self.Q_LIFT))) if len(lv) else 1.05
            zq = max(0.4, float(zv.quantile(self.Q_Z))) if len(zv) else 0.4
            peak_m = ((lift >= lq) | (z >= zq)).astype(int)
            is_peak = self._enforce_run_length(peak_m, min(self.SUSTAIN_MONTHS, len(s))).astype(bool)
        return pd.Series(is_peak.values, index=s.index)
    
    def _rolling_stats(self, series, win):
        """滚动统计"""
        W = min(max(3, win), len(series))
        MP = min(W, max(1, max(2, W//3)))
        baseline = series.rolling(W, min_periods=MP).median()
        mean_ = series.rolling(W, min_periods=MP).mean()
        std_ = series.rolling(W, min_periods=MP).std()
        return baseline, mean_, std_
    
    def _enforce_run_length(self, peak_flag, K):
        """强制运行长度"""
        grp = (peak_flag != peak_flag.shift()).cumsum()
        run_len = peak_flag.groupby(grp).transform('sum')
        return (peak_flag.eq(1) & (run_len >= K))
    
    def _build_labels(self, d, ratio, peak, remark, threshold_general, threshold_severe):
        """构建事件标签"""
        labels = []
        
        # 延迟分类
        if d <= 0:
            labels.append('正常交货')
        elif d <= threshold_general:
            labels.append('一般延迟交货')
        elif d <= threshold_severe:
            labels.append('中度延迟交货')
        else:
            labels.append('严重延迟交货')
        
        # 缺货判断
        if ratio < self.SHORTAGE_RATIO:
            labels.append('旺季缺货' if peak else '淡季缺货')
        
        # 质量问题
        quality_kw = ['返修', '返工', '客诉', '色差', '尺寸不稳定', '担保出运']
        has_quality = any(k in remark.lower() for k in quality_kw) or \
                      any(k in remark.lower() for k in ['担保', '返修', '部分'])
        if has_quality:
            labels.append('质量问题')
        
        return labels

    def _plot_delay_analysis(self, delay_d, threshold_general, threshold_severe, plot_type):
        """统一的延迟分析可视化函数"""
        os.makedirs(VISUALIZATION_DIR, exist_ok=True)
        
        if plot_type == 'distribution':
            plt.figure(figsize=(12, 4))
            sns.histplot(delay_d, bins=60, kde=True, color='skyblue')
            plt.axvline(threshold_general, color='orange', lw=2,
                        label=f'一般延迟阈值（中位数）{threshold_general:.1f}天')
            plt.axvline(threshold_severe, color='red', lw=2,
                        label=f'严重延迟阈值（Q3+1.5×IQR）{threshold_severe:.1f}天')
            plt.title('实际延迟天数分布与统计阈值', fontsize=14)
            plt.xlabel('延迟天数', fontsize=12)
            plt.ylabel('频次', fontsize=12)
            plt.legend()
            plt.grid(True, linestyle='--', alpha=0.5)
            plt.tight_layout()
            plt.savefig(os.path.join(VISUALIZATION_DIR, "延迟天数分布直方图.png"), dpi=300, bbox_inches='tight')
            plt.close()

        elif plot_type == 'boxplot':
            plt.figure(figsize=(6, 4))
            # 去除极端异常值（保留98%分位数以内）
            delay_clean = delay_d[delay_d <= delay_d.quantile(0.98)]
            sns.boxplot(x=delay_clean, color='skyblue')
            plt.title('延迟天数箱线图（保留98%分位数以内）', fontsize=14)
            plt.xlabel('延迟天数', fontsize=12)
            plt.grid(True, axis='x', linestyle='--', alpha=0.5)
            plt.tight_layout()
            plt.savefig(os.path.join(VISUALIZATION_DIR, "延迟天数箱线图.png"), dpi=300, bbox_inches='tight')
            plt.close()

        else:
            raise ValueError("plot_type 必须为 'distribution' 或 'boxplot'")