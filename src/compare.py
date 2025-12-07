# -*- coding: utf-8 -*-
import os
import sys
import pandas as pd
import numpy as np
import lightgbm as lgb
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    roc_curve, auc, 
    precision_recall_curve, average_precision_score,
    accuracy_score, precision_score, recall_score, f1_score,
    classification_report
)
from xgboost import XGBClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.utils.class_weight import compute_class_weight

# ===== 配置 =====
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
VISUALIZATION_DIR = os.path.join(SCRIPT_DIR, '..', 'report')
os.makedirs(VISUALIZATION_DIR, exist_ok=True)

class ModelComparator:
    def __init__(self):
        self.encoders = {}
        self.feature_names = []
    
    def run_analysis(self, df):
        print("=== Processing Data and Training Models ===")
        print(f"Original data shape: {df.shape}")
        
        # --- 1. 数据清洗与特征工程 ---
        # 日期转换
        date_cols = ['开船日期', '销售交期', '建立日期', '采购交期', '进仓日期', '查货日期']
        for col in date_cols:
            if col in df.columns:
                df[col] = pd.to_datetime(df[col], errors='coerce')
        
        # 定义目标变量：是否延迟（二分类）
        if '开船日期' in df.columns and '销售交期' in df.columns:
            df['是否延迟'] = (df['开船日期'] > df['销售交期']).astype(int)
            print(f"\nClass distribution:\n{df['是否延迟'].value_counts(normalize=True)}")
            print(f"Delay rate: {df['是否延迟'].mean():.2%} (1=延迟, 0=准时)")
        else:
            raise ValueError("Error: Missing necessary date columns.")
        
        # ======= 关键修复：删除泄露的原始日期列 =======
        df = df.drop(columns=['开船日期', '销售交期'], errors='ignore')
        print(f"\nAfter dropping target-related dates: {df.shape}")
        
        # 创建有意义的日期差特征（然后删除原始日期）
        current_date = pd.Timestamp.now()
        
        if '建立日期' in df.columns and '采购交期' in df.columns:
            df['日期差_采购交期-建立日期'] = (df['采购交期'] - df['建立日期']).dt.days
            df['日期差_当前-建立日期'] = (current_date - df['建立日期']).dt.days
        
        if '进仓日期' in df.columns and '查货日期' in df.columns:
            df['日期差_进仓-查货'] = (df['进仓日期'] - df['查货日期']).dt.days
        
        # 删除所有原始日期列（避免泄露）
        df = df.drop(columns=date_cols, errors='ignore')
        print(f"After dropping all date columns: {df.shape}")
        
        # 定义特征（排除目标变量）
        cat_cols = ['品牌', '业务小组', '业务员', '底色', '配色1', '配色2',
                    '类型1', '类型2', '运输方式', '生产类型', '供应商', '采购审批',
                    '出运状态', '款式', '难度系数', '年份']
        num_cols = ['数量', '采购金额', '日期差_采购交期-建立日期', '日期差_当前-建立日期', '日期差_进仓-查货']
        
        # 筛选有效列
        keep_cols = [c for c in cat_cols + num_cols if c in df.columns]
        keep_cols = [c for c in keep_cols if df[c].isnull().mean() < 0.3]  # 删除缺失值>30%的列
        
        df_model = df[keep_cols + ['是否延迟']].copy()
        print(f"\nFinal features count: {len(keep_cols)}")
        print(f"Final data shape: {df_model.shape}")
        
        # 编码分类变量
        for col in keep_cols:
            if col in cat_cols and col in df_model.columns:
                le = LabelEncoder()
                # 处理缺失值和罕见值
                df_model[col] = df_model[col].astype(str).fillna('Missing')
                # 将频次低于1%的类别合并为"Other"
                if df_model[col].nunique() > 50:
                    freq = df_model[col].value_counts(normalize=True)
                    rare_categories = freq[freq < 0.01].index
                    df_model[col] = df_model[col].replace(rare_categories, 'Other')
                
                df_model[col] = le.fit_transform(df_model[col])
                self.encoders[col] = le
        
        # 填充数值型缺失值
        num_features = [c for c in keep_cols if c in num_cols and c in df_model.columns]
        if num_features:
            imputer = SimpleImputer(strategy='median')  # 改用中位数，更鲁棒
            df_model[num_features] = imputer.fit_transform(df_model[num_features])
        
        X = df_model[keep_cols].copy()
        y = df_model['是否延迟']
        
        print(f"\nValid samples: {len(X)}")
        print(f"Features: {list(keep_cols)}")
        
        # 检查类别不平衡
        class_balance = y.mean()
        if class_balance < 0.1 or class_balance > 0.9:
            print("\n⚠️  WARNING: Severe class imbalance detected!")
            print("Consider using class_weight='balanced' or SMOTE.")
        
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        
        # --- 2. 定义分类模型（增加类别权重）---
        # 计算类别权重
        class_weights = compute_class_weight('balanced', classes=np.unique(y_train), y=y_train)
        scale_pos_weight = class_weights[1] / class_weights[0]
        
        models = {
            'LightGBM': lgb.LGBMClassifier(
                n_estimators=300, learning_rate=0.03, max_depth=3, 
                reg_alpha=0.1, reg_lambda=0.1, subsample=0.8, 
                colsample_bytree=0.8, random_state=42, verbose=-1,
                class_weight='balanced'
            ),
            'XGBoost': XGBClassifier(
                n_estimators=200, max_depth=3, learning_rate=0.05, 
                random_state=42, n_jobs=-1, eval_metric='logloss',
                scale_pos_weight=scale_pos_weight
            ),
            'RandomForest': RandomForestClassifier(
                n_estimators=100, max_depth=4, random_state=42, n_jobs=-1,
                class_weight='balanced'
            ),
            'DecisionTree': DecisionTreeClassifier(
                max_depth=5, random_state=42,
                class_weight='balanced'
            ),
            'LogisticRegression': LogisticRegression(
                random_state=42, max_iter=1000, n_jobs=-1,
                class_weight='balanced'
            )
        }

        # --- 3. 执行评估并生成结果 ---
        self._process_and_export(models, X_train, X_test, y_train, y_test, y)

    def _process_and_export(self, models, X_train, X_test, y_train, y_test, y_full):
        """训练模型，计算全面指标，并导出结果"""
        
        all_metrics = []
        plt.style.use('default')
        sns.set_palette("husl")
        
        fig, axes = plt.subplots(1, 2, figsize=(14, 6))
        fig.suptitle('Model Performance Comparison', fontsize=16, fontweight='bold')
        
        ax_roc, ax_pr = axes[0], axes[1]
        
        # ROC 对角线
        ax_roc.plot([0, 1], [0, 1], 'k--', lw=1, alpha=0.5)
        
        colors = {
            'LightGBM': '#d62728',
            'XGBoost': '#ff7f0e',
            'RandomForest': '#2ca02c',
            'DecisionTree': '#9467bd',
            'LogisticRegression': '#7f7f7f'
        }
        
        best_model_name = ""
        best_f1 = 0.0
        best_model_instance = None
        
        # ======= 关键修复：初始化变量以避免未绑定警告 =======
        feature_importance_df = None
        
        print("\nTraining models and calculating comprehensive metrics...")
        
        for name, model in models.items():
            print(f"\n--- {name} ---")
            
            # 训练
            model.fit(X_train, y_train)
            
            # 预测
            y_pred = model.predict(X_test)
            y_pred_proba = model.predict_proba(X_test)[:, 1]
            
            # 计算指标
            accuracy = accuracy_score(y_test, y_pred)
            precision = precision_score(y_test, y_pred)
            recall = recall_score(y_test, y_pred)
            f1 = f1_score(y_test, y_pred)
            
            # ROC
            fpr, tpr, _ = roc_curve(y_test, y_pred_proba)
            roc_auc = auc(fpr, tpr)
            
            # PR
            precision_curve, recall_curve, _ = precision_recall_curve(y_test, y_pred_proba)
            pr_auc = average_precision_score(y_test, y_pred_proba)
            
            # 记录最佳模型
            if f1 > best_f1:
                best_f1 = f1
                best_model_name = name
                best_model_instance = model
            
            # 打印详细报告
            print(f"\nClassification Report:\n{classification_report(y_test, y_pred)}")
            
            # 收集结果
            all_metrics.append({
                'Model': name,
                'Accuracy': accuracy,
                'Precision': precision,
                'Recall': recall,
                'F1 Score': f1,
                'ROC AUC': roc_auc,
                'PR AUC': pr_auc
            })
            
            # 绘制 ROC 曲线
            lw = 3 if name == 'LightGBM' else 2
            alpha = 1.0 if name == 'LightGBM' else 0.7
            ax_roc.plot(fpr, tpr, color=colors.get(name), lw=lw, alpha=alpha,
                       label=f'{name} (AUC = {roc_auc:.3f})')
            
            # 绘制 PR 曲线
            ax_pr.plot(recall_curve, precision_curve, color=colors.get(name), lw=lw, alpha=alpha,
                      label=f'{name} (AP = {pr_auc:.3f})')
        
        # --- 格式化图表 ---
        ax_roc.set_title('ROC Curve', fontweight='bold')
        ax_roc.set_xlabel('False Positive Rate')
        ax_roc.set_ylabel('True Positive Rate')
        ax_roc.legend(loc="lower right", fontsize=9)
        ax_roc.grid(True, alpha=0.3)
        
        ax_pr.set_title('Precision-Recall Curve', fontweight='bold')
        ax_pr.set_xlabel('Recall')
        ax_pr.set_ylabel('Precision')
        ax_pr.legend(loc="lower left", fontsize=9)
        ax_pr.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        # 保存分析图表
        analysis_path = os.path.join(VISUALIZATION_DIR, "模型性能比较曲线图.png")
        plt.savefig(analysis_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        # --- 导出详细指标 Excel ---
        results_df = pd.DataFrame(all_metrics)
        
        summary_stats = {
            'Metric': ['Best Model', 'Highest F1', 'Dataset Shape', 'Class Balance (1:0)'],
            'Value': [
                best_model_name,
                f"{results_df['F1 Score'].max():.3f}",
                f"{len(X_train)} train / {len(X_test)} test",
                f"{y_full.sum()}:{len(y_full)-y_full.sum()} ({y_full.mean():.1%})"
            ]
        }
        
        excel_path = os.path.join(VISUALIZATION_DIR, "模型性能比较.xlsx")
        
        with pd.ExcelWriter(excel_path, engine='openpyxl') as writer:
            results_df.to_excel(writer, sheet_name='Model Metrics', index=False)
            pd.DataFrame(summary_stats).to_excel(writer, sheet_name='Summary', index=False)
            
            # ======= 关键修复：检查变量是否为 None 再使用 =======
            if feature_importance_df is not None:
                feature_importance_df.to_excel(writer, sheet_name='Feature Importance', index=False)
            
            explanation = pd.DataFrame({
                'Metric': ['Accuracy', 'Precision', 'Recall', 'F1 Score', 'ROC AUC', 'PR AUC'],
                'Explanation': [
                    'Overall correctness',
                    'True positives / (True + False positives)',
                    'True positives / (True positives + False negatives)',
                    'Harmonic mean of Precision and Recall',
                    'Area under ROC curve (threshold independent)',
                    'Area under Precision-Recall curve'
                ]
            })
            explanation.to_excel(writer, sheet_name='Metric Explanations', index=False)
        
        print(f"✓ Detailed evaluation results saved to: {excel_path}")
        print(f"\n=== Best Model: {best_model_name} (F1 Score: {best_f1:.3f}) ===")

# 主程序
if __name__ == '__main__':
    DATA_FILE_PATH = r'data\processed\标注好后的数据集.xlsx'
    
    try:
        if not os.path.exists(DATA_FILE_PATH):
            print(f"Warning: File {DATA_FILE_PATH} not found. Please check path.")
        else:
            df = pd.read_excel(DATA_FILE_PATH) if DATA_FILE_PATH.endswith('.xlsx') else pd.read_csv(DATA_FILE_PATH)
            print(f"✓ Data loaded. Shape: {df.shape}")
            
            comparator = ModelComparator()
            comparator.run_analysis(df)
            print("\n=== All tasks completed successfully ===")
        
    except Exception as e:
        print(f"\n❌ Error: {str(e)}")
        import traceback
        traceback.print_exc()
