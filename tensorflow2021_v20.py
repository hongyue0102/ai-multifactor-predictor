"""
V10 多因子 AI 预测系统 v2.0（稳定版）
- 独立训练：每次循环重新创建模型，50 次取均值
- 时间分割：训练集到 2024 年底，验证集 2025 年，消除前视偏差
- 统一输出：H/M/L 预测结果写入同一张表
- 3 月实盘验证 IC=0.36，L 组 IC=0.58

优化记录详见：CODE_OPTIMIZATION.md、TEST_REPORT.md
"""

import tensorflow as tf
import numpy as np
import pandas as pd

from tensorflow import keras
from sklearn.preprocessing import StandardScaler
from sqlalchemy import create_engine, text

# ====== 配置 ======
DB_URL = 'postgresql://postgres:123456@localhost:5432/postgres'
PREDICT_DATE = '2026/04/30'       # 预测日期
TRAIN_END_DATE = '2026/04/01'     # 训练数据截止日期（不含预测月）
RESULT_TABLE = 'v10_test_2026'    # 预测结果写入表
N_ROUNDS = 50                      # 独立训练轮次
DENSE_UNITS = 64                   # 隐藏层单元数

engine = create_engine(DB_URL, echo=False)


def insert_predict_result(dates, sig, portfolio, ret, table_name):
    try:
        with engine.connect() as conn:
            conn.execute(
                text(f"INSERT INTO {table_name}(date, sig, portfolio, ycret) VALUES (:dates, :sig, :portfolio, :ret)"),
                {"dates": dates, "sig": sig, "portfolio": portfolio, "ret": ret}
            )
            conn.commit()
    except Exception as e:
        print(f"[ERROR] 插入失败: {e}")


def predict(p_datafm, p_datafmyclist, n_rounds=N_ROUNDS, table_name=RESULT_TABLE, dense_units=DENSE_UNITS):
    # 准备训练数据
    ret_alpha = p_datafm[['ret']]
    col = p_datafm.columns.values.tolist()
    for c in ['ret', 'Date', 'sig', 'portfolio']:
        col.remove(c)
    factor_data = p_datafm[col].copy()

    # 时间分割：训练集到 2024 年底，验证集 2025 年
    p_datafm_sorted = p_datafm.copy()
    p_datafm_sorted['Date_dt'] = pd.to_datetime(p_datafm_sorted['Date'])

    train_mask = p_datafm_sorted['Date_dt'] < '2025/01/01'
    valid_mask = p_datafm_sorted['Date_dt'] >= '2025/01/01'

    x_train = factor_data[train_mask]
    y_train = ret_alpha[train_mask]
    x_valid = factor_data[valid_mask]
    y_valid = ret_alpha[valid_mask]

    print(f"训练集: {train_mask.sum()} 条 ({p_datafm_sorted[train_mask]['Date'].min()} ~ {p_datafm_sorted[train_mask]['Date'].max()})")
    print(f"验证集: {valid_mask.sum()} 条 ({p_datafm_sorted[valid_mask]['Date'].min()} ~ {p_datafm_sorted[valid_mask]['Date'].max()})")

    # 归一化
    scaler = StandardScaler()
    x_train_scaled = scaler.fit_transform(x_train)
    x_valid_scaled = scaler.transform(x_valid)

    # 预测数据的因子列
    portfolio_list = p_datafmyclist['portfolio'].unique()
    colyc = p_datafmyclist.columns.values.tolist()
    for c in ['Date', 'sig', 'portfolio']:
        colyc.remove(c)

    # 独立训练 + 预测
    for num in range(n_rounds):
        print(f"=== 第 {num+1}/{n_rounds} 轮 ===")

        model = tf.keras.Sequential([
            tf.keras.layers.Dense(dense_units, activation='relu', input_shape=x_train.shape[1:]),
            tf.keras.layers.Dense(1)
        ])
        model.compile(optimizer='adam', loss='mse')

        model.fit(x_train_scaled, y_train,
                  validation_data=(x_valid_scaled, y_valid),
                  epochs=3000,
                  callbacks=[keras.callbacks.EarlyStopping(patience=5, min_delta=1e-3)],
                  verbose=0)

        # 按 H/M/L 三个组合分别预测
        for portfolio in portfolio_list:
            # 筛选当前组合的数据
            p_datafm_port = p_datafmyclist[p_datafmyclist.portfolio == portfolio]
            # 逐个因子预测超额收益
            for asig in p_datafm_port['sig']:
                # 取该因子的特征行
                p_datafmyc = p_datafm_port[p_datafm_port.sig == asig]
                # 取预测日期
                sdate = p_datafmyc['Date'].values[0]
                # 取因子特征列（去掉 Date/sig/portfolio）
                factor_datayc = p_datafmyc[colyc].copy()
                # 归一化后预测，转为 Python float
                pred_val = float(model.predict(scaler.transform(factor_datayc), verbose=0)[0][0])
                print(f"  {portfolio} {sdate} {asig} -> {pred_val:.6f}")
                # 写入数据库
                insert_predict_result(sdate, asig, portfolio, pred_val, table_name)


# ====== 主流程 ======
if __name__ == '__main__':
    # 读取训练数据（用 TO_DATE 解决日期格式不一致问题，如 2025/1/31 vs 2025/01/31）
    train_data = pd.read_sql_query(
        f'select * from v10_ai_300_sigret where TO_DATE("Date", \'YYYY/MM/DD\') < \'{TRAIN_END_DATE}\'', con=engine)

    # 读取预测数据（H/M/L 全部）
    predict_data = pd.read_sql_query(
        f'select * from v10_avgratio where TO_DATE("Date", \'YYYY/MM/DD\') = \'{PREDICT_DATE}\'', con=engine)

    print(f"预测日期: {PREDICT_DATE}")
    print(f"训练数据截止: {TRAIN_END_DATE}")
    print(f"训练轮次: {N_ROUNDS}")
    print(f"隐藏层: {DENSE_UNITS}")
    print(f"结果表: {RESULT_TABLE}")
    print()

    # 直接跑 N_ROUNDS 轮预测
    predict(train_data, predict_data, n_rounds=N_ROUNDS, table_name=RESULT_TABLE)
    print(f"\n=== 完成 {N_ROUNDS} 轮预测 ===")
