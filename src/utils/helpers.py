# -*- coding: utf-8 -*-
import pandas as pd
import numpy as np
import requests
import time
from datetime import datetime

def get_usd_to_rmb_rate(date_str=None, app_id=None, backup_rate=6.9, max_retry=3):
    """获取 USD→CNY 历史汇率"""
    if date_str is None:
        date_str = datetime.today().strftime('%Y-%m-%d')
    url = f'https://openexchangerates.org/api/historical/{date_str}.json'
    params = {'app_id': app_id, 'symbols': 'CNY'}
    
    for attempt in range(max_retry):
        try:
            r = requests.get(url, params=params, timeout=10)
            if r.status_code == 200:
                return r.json()['rates']['CNY']
            else:
                print(f'汇率API返回错误 {r.status_code}，重试 {attempt+1}/{max_retry}')
        except Exception as e:
            print(f'获取汇率异常: {e}，重试 {attempt+1}/{max_retry}')
        time.sleep(1)
    
    print('汇率API多次失败，使用备用汇率')
    return backup_rate

def parse_datetime(s: pd.Series) -> pd.Series:
    """解析日期时间字段"""
    dt = pd.to_datetime(s, errors='coerce')
    num = pd.to_numeric(s, errors='coerce')
    m = dt.isna() & num.notna()
    if m.any():
        dt.loc[m] = pd.to_datetime('1899-12-30') + pd.to_timedelta(num.loc[m], unit='D')
    return dt.dt.normalize()

def ensure_dir_exists(path):
    """确保目录存在"""
    import os
    os.makedirs(path, exist_ok=True)