# V10 代码优化说明

> 优化日期：2026-04-24

---

## 优化 1：独立训练（消除累加训练导致的预测极值）

### 问题

原始代码在循环外创建模型，循环内反复 `model.fit()`：

```python
model = tf.keras.Sequential(...)  # 循环外创建一次

for num in range(0, 2000):
    model.fit(...)      # 在同一模型上累加训练
    model.predict(...)
```

这导致：
- 第 1 轮从头训练，后面 1999 轮在已收敛的权重上继续训练
- 后期轮次权重发散，预测出现极端值（个别因子预测收益达 19%、-159%）
- 2000 次不是独立实验，结果高度相关

### 修改

将模型创建移入循环内，每次独立训练：

```python
for num in range(0, n_rounds):
    # 每次重新创建模型
    model = tf.keras.Sequential(
        [tf.keras.layers.Dense(64, activation='relu', input_shape=x_train.shape[1:]),
         tf.keras.layers.Dense(1)]
    )
    model.compile(optimizer='adam', loss='mse')
    model.fit(...)
    model.predict(...)
```

### 效果

- 消除了预测极端值（旧模型最大偏差 -159，新模型在 ±1 以内）
- 每轮训练互不影响，50 次取均值更稳定
- 循环次数从 2000 降为 50（经测试 50 次已足够收敛）

---

## 优化 2：时间分割（消除前视偏差）

### 问题

原始代码使用随机 shuffle 分割训练集和验证集：

```python
x_train, x_valid, y_train, y_valid = train_test_split(
    factor_data, ret_alpha, random_state=7, test_size=0.2
)
```

随机打乱后，模型可能用 2024 年的数据"预测" 2015 年，等于提前偷看了未来。这叫**前视偏差（look-ahead bias）**：
- 回测时看起来很准（因为训练集和验证集混在一起）
- 实盘预测时可能不准（真正预测未来时没有偷看的机会）

### 修改

改为按日期分割，训练集用历史数据，验证集用最近数据：

```python
p_datafm_sorted = p_datafm.copy()
p_datafm_sorted['Date_dt'] = pd.to_datetime(p_datafm_sorted['Date'])

train_mask = p_datafm_sorted['Date_dt'] < '2025/01/01'
valid_mask = p_datafm_sorted['Date_dt'] >= '2025/01/01'

x_train = factor_data[train_mask]   # 2006/10 ~ 2024/12，34,944 条
y_train = ret_alpha[train_mask]
x_valid = factor_data[valid_mask]   # 2025/01 ~ 2025/09，1,872 条
y_valid = ret_alpha[valid_mask]
```

### 效果

- 训练集：34,944 条（2006/10 - 2024/12）
- 验证集：1,872 条（2025/01 - 2025/09）
- 完全消除前视偏差，验证集 loss 反映真实的预测水平
- 3 月实盘验证 IC=0.36，证明时间分割有效

---

## 附：其他代码修复

| 修复项 | 原代码 | 修改后 |
|--------|--------|--------|
| SQL 注入 | 字符串拼接 INSERT | `text()` + 参数化查询 |
| API 误用 | `pd.read_sql_query()` 做 INSERT | `conn.execute()` + `conn.commit()` |
| 异常处理 | 空 `except: pass` | 打印具体错误信息 |
| numpy 类型 | 直接传 `numpy.float32` | 转为 `float()` 后写入 |
| 数据库连接 | `echo=True` 导致日志刷屏 | `echo=False` |
| H/M/L 分三份代码 | 维护三个几乎相同的文件 | 合并为一个，`portfolio` 参数区分 |

---

## 运行方式

稳定版代码文件：`tensorflow2021_v20.py`

运行环境：`tf_predict`（conda 环境，Python 3.11 + TensorFlow 2.21）

```bash
# 方式一：直接指定 python 路径（无需激活环境）
cd /Users/falcon/test-project/tensorflow
/opt/anaconda3/envs/tf_predict/bin/python tensorflow2021_v20.py

# 方式二：先激活环境再跑
conda activate tf_predict
cd /Users/falcon/test-project/tensorflow
python tensorflow2021_v20.py
```

每月使用时修改顶部配置即可：

```python
TRAIN_END_DATE = '2026/05/01'     # 训练数据截止日期（不含）
PREDICT_DATE = '2026/05/31'       # 预测日期
```

---

## 预测结果对比分析

稳定版代码文件：`evaluate_prediction.py`

用已知实际收益验证预测效果，输出 IC、Rank IC、符号一致率等指标。

```bash
# 对比指定月份的预测结果
python evaluate_prediction.py --date 2026/03/31 --table v10_test_2026

# 对比旧模型
python evaluate_prediction.py --date 2026/03/31 --table v10_test_l_2026
```

输出示例：

```
指标               H 组          M 组          L 组          全局
IC               0.5265       -0.2953      0.5843       0.3593
Rank IC          0.5913       -0.2863      0.5741       0.3377
符号一致率            46.2%        67.3%        63.5%        59.0%
平均绝对误差           0.0278       0.0366       0.0256       0.0300

全局 IC=0.3593，评价: 优秀
```

详细对比数据会保存为 CSV 文件（`evaluate_YYYYMMDD.csv`）。
