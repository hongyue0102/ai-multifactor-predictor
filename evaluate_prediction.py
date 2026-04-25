"""
V10 预测结果 vs 实际收益对比分析

从数据库读取预测结果（取 N 次均值）和实际因子收益，
计算 IC、Rank IC、符号一致率等指标，输出对比报告和 CSV。

用法：
  conda activate tf_predict
  python evaluate_prediction.py --date 2026/03/31 --table v10_test_2026
"""

import argparse
import pandas as pd
from scipy import stats
from sqlalchemy import create_engine

DB_URL = 'postgresql://postgres:123456@localhost:5432/postgres'
engine = create_engine(DB_URL, echo=False)


def evaluate(predict_date, table_name):
    print("=" * 60)
    print(f"预测 vs 实际收益对比分析")
    print(f"预测日期: {predict_date}")
    print(f"预测表: {table_name}")
    print("=" * 60)

    # 读取预测结果（取 N 次均值）
    df_pred = pd.read_sql_query(
        f'''SELECT portfolio, sig, ROUND(AVG(ycret)::numeric, 6) as pred_ret
            FROM {table_name}
            WHERE date = '{predict_date}'
            GROUP BY portfolio, sig''', con=engine)

    if df_pred.empty:
        print(f"[ERROR] 表 {table_name} 中没有日期 {predict_date} 的预测数据")
        return

    print(f"预测数据: {len(df_pred)} 条（{df_pred['portfolio'].unique().tolist()} 组）")

    # 读取实际收益（v10_exret 每行一个 portfolio，列是因子）
    df_actual_wide = pd.read_sql_query(
        f'''SELECT * FROM v10_exret WHERE "Date" = '{predict_date}' ''', con=engine)

    if df_actual_wide.empty:
        print(f"[ERROR] v10_exret 中没有日期 {predict_date} 的实际收益数据")
        return

    # 转为长格式：portfolio, sig, actual_ret
    actual_rows = []
    for _, row in df_actual_wide.iterrows():
        port = row['portfolio']
        for col_name in df_actual_wide.columns:
            if col_name not in ['Date', 'portfolio']:
                actual_rows.append({
                    'portfolio': port,
                    'sig': col_name,
                    'actual_ret': round(float(row[col_name]), 6)
                })
    df_actual = pd.DataFrame(actual_rows)

    # 合并预测和实际
    compare = df_pred.merge(df_actual, on=['portfolio', 'sig'])
    compare['error'] = (compare['pred_ret'] - compare['actual_ret']).round(6)
    compare['abs_error'] = compare['error'].abs()
    compare['sign_match'] = (compare['pred_ret'] * compare['actual_ret'] > 0).astype(int)
    compare = compare.sort_values(['portfolio', 'pred_ret'], ascending=[True, False])

    # ====== 输出报告 ======
    print(f"\n{'─' * 60}")
    print(f"{'指标':<16} {'H 组':<12} {'M 组':<12} {'L 组':<12} {'全局':<12}")
    print(f"{'─' * 60}")

    ic_list = []
    for port in ['H', 'M', 'L']:
        sub = compare[compare['portfolio'] == port]
        ic, _ = stats.pearsonr(sub['pred_ret'], sub['actual_ret'])
        rank_ic, _ = stats.spearmanr(sub['pred_ret'], sub['actual_ret'])
        sign_rate = sub['sign_match'].mean()
        avg_err = sub['abs_error'].mean()
        ic_list.append({
            'portfolio': port, 'IC': ic, 'Rank_IC': rank_ic,
            'sign_rate': sign_rate, 'avg_err': avg_err
        })

    # 全局
    ic_all, _ = stats.pearsonr(compare['pred_ret'], compare['actual_ret'])
    rank_ic_all, _ = stats.spearmanr(compare['pred_ret'], compare['actual_ret'])
    sign_all = compare['sign_match'].mean()
    avg_err_all = compare['abs_error'].mean()

    print(f"{'IC':<16} {ic_list[0]['IC']:<12.4f} {ic_list[1]['IC']:<12.4f} {ic_list[2]['IC']:<12.4f} {ic_all:<12.4f}")
    print(f"{'Rank IC':<16} {ic_list[0]['Rank_IC']:<12.4f} {ic_list[1]['Rank_IC']:<12.4f} {ic_list[2]['Rank_IC']:<12.4f} {rank_ic_all:<12.4f}")
    print(f"{'符号一致率':<16} {ic_list[0]['sign_rate']:<12.1%} {ic_list[1]['sign_rate']:<12.1%} {ic_list[2]['sign_rate']:<12.1%} {sign_all:<12.1%}")
    print(f"{'平均绝对误差':<16} {ic_list[0]['avg_err']:<12.4f} {ic_list[1]['avg_err']:<12.4f} {ic_list[2]['avg_err']:<12.4f} {avg_err_all:<12.4f}")
    print(f"{'─' * 60}")

    # 评价
    print(f"\n{'=' * 60}")
    print("评价标准：")
    print("  IC > 0.03 为合格，> 0.1 为优秀")
    print("  Rank IC > 0.05 为合格，> 0.1 为优秀")
    print("  符号一致率 > 50% 为合格")
    print(f"{'=' * 60}")

    # 判定
    if ic_all > 0.1:
        verdict = "优秀"
    elif ic_all > 0.03:
        verdict = "合格"
    else:
        verdict = "不合格"

    print(f"\n全局 IC={ic_all:.4f}，评价: {verdict}")

    # 保存 CSV
    outpath = f'/Users/falcon/test-project/tensorflow/evaluate_{predict_date.replace("/", "")}.csv'
    compare.to_csv(outpath, index=False)
    print(f"\n详细对比已保存: {outpath}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='V10 预测结果 vs 实际收益对比')
    parser.add_argument('--date', required=True, help='预测日期，如 2026/03/31')
    parser.add_argument('--table', default='v10_test_2026', help='预测结果表名')
    args = parser.parse_args()
    evaluate(args.date, args.table)
