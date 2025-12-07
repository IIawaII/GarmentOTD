# -*- coding: utf-8 -*-
from __future__ import annotations

from typing import Any, Dict, List, Hashable, Optional

import os

import pandas as pd
import dash
from dash import dcc, html, dash_table, Input, Output, State
import plotly.express as px
import plotly.graph_objects as go


class SupplierDashboard:
    def __init__(self, data_path: str) -> None:
        self.data_path: str = data_path

        # 明确声明为 DataFrame，而不是 None，避免“可能是 None”
        self.df_raw: pd.DataFrame = pd.DataFrame()
        self.df_filt: pd.DataFrame = pd.DataFrame()          # 主数据（已筛≥3单）
        self.agg_df: pd.DataFrame = pd.DataFrame()           # 供应商级聚合
        self.style_agg: pd.DataFrame = pd.DataFrame()        # 款式级聚合
        self.best_per_style: pd.DataFrame = pd.DataFrame()   # 各款式最佳
        self.monthly: pd.DataFrame = pd.DataFrame()          # 全局月度

        self.app = dash.Dash(__name__)
        self.server = self.app.server

        self._load_and_process_data()
        self._setup_layout()
        self._setup_callbacks()

    # ---------- 1. 数据加工 ----------
    def _load_and_process_data(self) -> None:
        # 1.1 读数 & 基本清洗
        df = pd.read_excel(self.data_path)
        df.columns = df.columns.str.strip()
        df = df.dropna(subset=['订单号'])

        # 1.2 直接用你标注好的"事件类型"做延迟标记
        if '事件类型' not in df.columns:
            raise KeyError('"事件类型"列不存在，请检查文件！')

        delay_map = {
            '正常交货': '准时',
            '一般延迟交货': '一般延迟',
            '中度延迟交货': '中度延迟',
            '严重延迟交货': '严重延迟',
            '一般延迟交货+质量问题': '一般延迟',
            '中度延迟交货+质量问题': '中度延迟',
            '严重延迟交货+质量问题': '严重延迟',
            '一般延迟交货+旺季缺货': '一般延迟',
            '中度延迟交货+旺季缺货': '中度延迟',
            '严重延迟交货+旺季缺货': '严重延迟',
        }
        df['延迟等级'] = df['事件类型'].map(delay_map).fillna('其他')
        df['是否准时'] = df['延迟等级'] == '准时'

        # 转成日期，Pylance 也更好推断类型
        df['进仓日期'] = pd.to_datetime(df['进仓日期'], errors='coerce')

        # 1.3 主表：≥3单
        df_clean = df[(df['进仓日期'].notna()) & (df['供应商'].notna())].copy()
        supp_cnt = df_clean.groupby('供应商')['订单号'].count()
        valid_supp = supp_cnt[supp_cnt >= 3].index
        self.df_filt = df_clean[df_clean['供应商'].isin(valid_supp)].copy()

        # 为了让 Pylance 确定类型，用局部变量替代 self.df_filt
        df_filt = self.df_filt

        # 1.4 供应商级聚合
        self.agg_df = (
            df_filt
            .groupby('供应商')
            .agg(
                总订单数=('订单号', 'count'),
                准时订单数=('是否准时', 'sum'),
                总出运数量=('出运数量', 'sum'),
                # 这里原来 lambda 里引用 self.df_filt.loc[…]
                # 改成用闭包传入 df_filt，Pylance 能看出 df_filt 不为 None
                准时出运数量=(
                    '出运数量',
                    lambda x, d=df_filt: x[d.loc[x.index, '是否准时']].sum()
                ),
                一般延迟=('延迟等级', lambda g: (g == '一般延迟').sum()),
                中度延迟=('延迟等级', lambda g: (g == '中度延迟').sum()),
                严重延迟=('延迟等级', lambda g: (g == '严重延迟').sum()),
            )
            .assign(
                订单准交率=lambda d: d['准时订单数'] / d['总订单数'],
                数量准交率=lambda d: d['准时出运数量'] / d['总出运数量'],
            )
            .reset_index()
        )

        # 1.5 款式级聚合
        self.style_agg = (
            df_filt
            .groupby(['款式', '供应商'])
            .agg(
                总订单数=('订单号', 'count'),
                准时订单数=('是否准时', 'sum'),
            )
            .assign(订单准交率=lambda d: d['准时订单数'] / d['总订单数'])
            .reset_index()
        )
        self.style_agg = self.style_agg[self.style_agg['总订单数'] >= 3]

        # 1.6 各款式最佳（Top3）
        self.best_per_style = (
            self.style_agg
            .sort_values(['款式', '订单准交率'], ascending=[True, False])
            .groupby('款式')
            .head(3)
            .reset_index(drop=True)
        )
        os.makedirs('report', exist_ok=True)
        self.best_per_style.to_excel('report/各款式最佳供应商.xlsx', index=False)

        # 1.7 全局月度
        self.monthly = (
            df_filt
            .assign(
                # Pylance 对 to_period 不认识，直接 ignore 掉
                进仓月份=lambda d: d['进仓日期'].dt.to_period('M').astype(str)  # type: ignore[attr-defined]
            )
            .groupby('进仓月份')
            .agg(
                总订单=('订单号', 'count'),
                准时订单=('是否准时', 'sum'),
            )
            .assign(月度准交率=lambda d: d['准时订单'] / d['总订单'])
            .reset_index()
        )

        # 1.8 保留原始完整数据备用
        self.df_raw = df

    # ---------- 2. 布局 ----------
    def _setup_layout(self) -> None:
        # 明确类型，方便 Pylance
        style_options: List[Dict[str, str]] = (
            [{'label': '全部', 'value': '全部'}]
            + [
                {'label': st, 'value': st}
                for st in sorted(self.style_agg['款式'].unique())
            ]
        )

        self.app.layout = html.Div([
            html.H1("📦 供应商准交率动态评估仪表盘", style={'textAlign': 'center'}),

            html.Div([
                html.Label("选择款式："),
                dcc.Dropdown(
                    id='style-dropdown',
                    options=style_options,  # type: ignore[arg-type]
                    value='全部',
                    clearable=False,
                    style={'width': '300px'}
                )
            ], style={'padding': '20px'}),

            html.Div([
                html.Label("排序维度："),
                dcc.RadioItems(
                    id='sort-by',
                    options=[
                        {'label': '订单准交率', 'value': '订单准交率'},
                        {'label': '数量准交率', 'value': '数量准交率'},
                    ],
                    value='订单准交率',
                    inline=True
                )
            ], style={'padding': '20px'}),

            html.Div(id='top-suppliers', style={'padding': '20px'}),

            html.Div([
                dcc.Graph(id='otdr-bar-chart'),
                dcc.Graph(id='delay-stack-chart'),
                dcc.Graph(id='monthly-trend')
            ], style={'padding': '20px'}),

            html.H3("📊 供应商评分明细（订单数 ≥ 3）", style={'padding': '20px'}),
            dash_table.DataTable(
                id='supplier-table',
                columns=[{"name": i, "id": i} for i in self.agg_df.columns],
                page_size=10,
                sort_action='native',
                filter_action='none',
                style_table={'overflowX': 'auto'},
                style_cell={'textAlign': 'center', 'minWidth': '80px'}
            ),

            html.H3("🔍 订单明细（点击行查看）", style={'padding': '20px'}),
            dash_table.DataTable(
                id='order-detail-table',
                columns=[{"name": i, "id": i}
                         for i in ['订单号', '销售交期', '进仓日期', '延迟等级', '出运数量']],
                page_size=8,
                style_table={'overflowX': 'auto'}
            )
        ])

    # ---------- 3. 回调 ----------
    def _setup_callbacks(self) -> None:
        # 工具：返回所选款式下的供应商集合
        def _suppliers_in_style(selected_style: str) -> set:
            if selected_style == '全部':
                return set(self.agg_df['供应商'])
            return set(
                self.style_agg[self.style_agg['款式'] == selected_style]['供应商']
            )

        @self.app.callback(
            Output('supplier-table', 'data'),
            Input('sort-by', 'value'),
            Input('style-dropdown', 'value')
        )
        def update_table(sort_col: str, style: str) -> List[Dict[Hashable, Any]]:
            s_set = _suppliers_in_style(style)
            df_plot = (
                self.agg_df[self.agg_df['供应商'].isin(s_set)]
                .sort_values(sort_col, ascending=False)
            )
            return df_plot.to_dict('records')

        @self.app.callback(
            Output('otdr-bar-chart', 'figure'),
            Input('sort-by', 'value'),
            Input('style-dropdown', 'value'))
        def bar_chart(sort_col: str, style: str) -> go.Figure:
            s_set = _suppliers_in_style(style)
            df_plot = (
                self.agg_df[self.agg_df['供应商'].isin(s_set)]
                .nlargest(15, sort_col)
            )
            fig = px.bar(
                df_plot,
                x='供应商',
                y=sort_col,
                title=f'【{style}】Top 15 供应商 - {sort_col}',
                color=sort_col,
                color_continuous_scale='Blues'
            )
            fig.update_layout(xaxis_tickangle=-45)
            return fig

        @self.app.callback(
            Output('delay-stack-chart', 'figure'),
            Input('sort-by', 'value'),
            Input('style-dropdown', 'value'))
        def stack_chart(sort_col: str, style: str) -> go.Figure:
            s_set = _suppliers_in_style(style)
            df_plot = (
                self.agg_df[self.agg_df['供应商'].isin(s_set)]
                .nlargest(15, sort_col)
            )
            fig = go.Figure()
            fig.add_trace(go.Bar(
                x=df_plot['供应商'],
                y=df_plot['一般延迟'],
                name='一般延迟',
                marker_color='#FFD700'
            ))
            fig.add_trace(go.Bar(
                x=df_plot['供应商'],
                y=df_plot['中度延迟'],
                name='中度延迟',
                marker_color='#FFA500'
            ))
            fig.add_trace(go.Bar(
                x=df_plot['供应商'],
                y=df_plot['严重延迟'],
                name='严重延迟',
                marker_color='#FF4500'
            ))
            fig.update_layout(
                barmode='stack',
                title=f'【{style}】延迟订单分布',
                xaxis_tickangle=-45
            )
            return fig

        @self.app.callback(
            Output('monthly-trend', 'figure'),
            Input('sort-by', 'value'),
            Input('style-dropdown', 'value'))
        def monthly_trend(_: str, style: str) -> go.Figure:
            if style == '全部':
                m = self.monthly
            else:
                df_f = self.df_filt[self.df_filt['款式'] == style].copy()
                df_f['进仓日期'] = pd.to_datetime(df_f['进仓日期'], errors='coerce')
                df_f['进仓月份'] = (
                    df_f['进仓日期'].dt.to_period('M').astype(str)  # type: ignore[attr-defined]
                )
                m = (
                    df_f
                    .groupby('进仓月份')
                    .agg(
                        总订单=('订单号', 'count'),
                        准时订单=('是否准时', 'sum'),
                    )
                    .assign(月度准交率=lambda d: d['准时订单'] / d['总订单'])
                    .reset_index()
                )

            fig = px.line(
                m,
                x='进仓月份',
                y='月度准交率',
                title=f'【{style}】月度准交率趋势',
                markers=True
            )
            fig.update_yaxes(range=[0, 1])
            return fig

        @self.app.callback(
            Output('order-detail-table', 'data'),
            Input('supplier-table', 'active_cell'),
            State('supplier-table', 'data'))
        def order_detail(
            active: Optional[Dict[str, Any]],
            data: Optional[List[Dict[str, Any]]]
        ) -> List[Dict[str, Any]]:
            # 解决 “None 不可下标” 报错：先判断 active 和 data 是否存在
            if not active or not data:
                return []

            row_idx = active.get('row')
            if row_idx is None or row_idx >= len(data):
                return []

            supp = data[row_idx].get('供应商')
            if supp is None:
                return []

            detail = (
                self.df_filt[self.df_filt['供应商'] == supp]
                [['订单号', '销售交期', '进仓日期', '延迟等级', '出运数量']]
                .copy()
            )
            for col in ['销售交期', '进仓日期']:
                detail[col] = pd.to_datetime(
                    detail[col], errors='coerce'
                ).dt.strftime('%Y-%m-%d')

            return detail.to_dict('records')

    # ---------- 4. 启动 ----------
    def run(self, debug: bool = True, port: int = 8050, use_reloader: bool = False) -> None:
        self.app.run(debug=debug, port=port, use_reloader=use_reloader)
