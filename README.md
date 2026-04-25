# V10 多因子 AI 预测系统

基于 52 因子截面数据，使用 2 层 DNN 预测 H/M/L 组合因子超额收益。

## 环境要求

- Python 3.11
- PostgreSQL（默认 `postgres@localhost:5432/postgres`）
- conda 环境名：`tf_predict`

```bash
conda create -n tf_predict python=3.11
conda activate tf_predict
pip install -r requirements.txt
```

## 使用方法

### 1. 预测

修改 `tensorflow2021_v20.py` 顶部两个参数：

```python
PREDICT_DATE = '2026/04/30'       # 预测日期
TRAIN_END_DATE = '2026/04/01'     # 训练数据截止日期（不含预测月）
```

运行：

```bash
/opt/anaconda3/envs/tf_predict/bin/python tensorflow2021_v20.py
```

50 轮独立训练取均值，结果写入数据库表 `v10_test_2026`。

### 2. 评估

```bash
/opt/anaconda3/envs/tf_predict/bin/python evaluate_prediction.py --date 2026/03/31
```

可选参数 `--table` 指定预测结果表名，默认 `v10_test_2026`。

## 数据库表结构

| 表名 | 说明 | 行数 |
|------|------|------|
| v10_ai_300_sigret | 训练数据（52因子+ret） | 37284 |
| v10_avgratio | 预测输入（52因子，无ret） | 12480 |
| v10_exret | 实际收益（用于验证） | - |
| v10_test_2026 | 预测结果（date/sig/portfolio/ycret） | - |

## 模型参数

- 网络结构：Dense(64, relu) → Dense(1)
- 训练方式：50 轮独立训练取均值
- 时间分割：训练集 < 2025，验证集 >= 2025
- EarlyStopping：patience=5, min_delta=1e-3

## 回测结果（7 个月）

| 月份 | 全局 IC | H 组 IC | 符号一致率 | 评价 |
|------|---------|---------|-----------|------|
| 25/09 | +0.06 | +0.49 | 65% | 合格 |
| 25/10 | +0.56 | +0.75 | 84% | 优秀 |
| 25/11 | +0.21 | +0.21 | 59% | 优秀 |
| 25/12 | +0.07 | -0.08 | 28% | 合格 |
| 26/01 | +0.05 | +0.25 | 28% | 合格 |
| 26/02 | -0.11 | +0.14 | 24% | 不合格 |
| 26/03 | +0.26 | +0.55 | 87% | 优秀 |

7 个月平均全局 IC = +0.16，H 组平均 IC = +0.33。

## 文件说明

```
tensorflow2021_v20.py       # 生产版本（主程序）
evaluate_prediction.py      # 预测结果评估工具
_archive/                   # 历史版本备份（v1-v5）
CODE_OPTIMIZATION.md        # 代码优化记录
TEST_REPORT.md              # 测试报告
OPTIMIZATION.md             # 完整优化文档
```
