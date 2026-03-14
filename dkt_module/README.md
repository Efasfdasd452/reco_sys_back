# DKT 模块

基于 LSTM 的知识追踪模型，用于替代 NEW_STUDENT_KG.md 里简单正确率公式，给新学生实时估算 mlkc。

## 文件结构

```
dkt_module/
├── config.py            # 路径和超参配置
├── model.py             # DKT 模型（LSTM，与 pyKT 架构一致）
├── dataset.py           # 数据加载（读 pyKT 格式 CSV）
├── train.py             # 训练脚本
├── inference.py         # 在线推理接口
├── verify_consistency.py # 验证与原始 kc_pre 的一致性
└── saved_model/
    └── dkt.pt           # 训练完成后自动保存
```

---

## 一致性说明

TransE 训练时使用的 mlkc 关系名来自 pyKT 的 kc_pre 值（四舍五入到 2 位小数，如 mlkc0.57）。
本模块 DKT 输出同样是 float 0~1，四舍五入后对应同一套关系嵌入，因此与 TransE 兼容。

---

## 使用步骤

### 第一步：准备完整数据集

当前 `pyKT_example/Algebra2005_head_10.csv` 只有 10 个学生（样本），
**完整训练需要全量 Algebra2005 数据**，格式相同（字段：uid, questions, concepts, timestamps, kc_pre, responses, next_kc_pre, time_interval, frkc）。

若只有样本数据，可先用 10 个学生跑通流程，验证代码正确性。

### 第二步：训练模型

```bash
# 用默认路径（pyKT_example/Algebra2005_head_10.csv）
python dkt_module/train.py

# 指定完整数据集路径
python dkt_module/train.py --data /path/to/full_algebra2005.csv
```

训练完成后模型保存到 `dkt_module/saved_model/dkt.pt`。

### 第三步：验证与原始 kc_pre 的一致性

```bash
python dkt_module/verify_consistency.py
```

输出示例：
```
Spearman 相关系数: 0.82
平均绝对误差 MAE:  0.11
关系名完全一致（四舍五入后相同）: 41.3%
差距 ≤0.05（±1个关系档位）:      73.6%
```

### 第四步：在新学生推荐中使用

```python
from dkt_module.inference import DKTInference, expand_exercise_to_interactions

dkt = DKTInference()  # 自动加载 saved_model/dkt.pt

# 构造交互序列（一题多KC时展开）
interactions = []
for ex_id, is_correct in student_answers:
    interactions += expand_exercise_to_interactions(ex_id, is_correct, Q)

# 获取 mlkc（只含交互过的KC）
mlkc = dkt.predict_mlkc(interactions)
# => {"kc0": 0.62, "kc3": 0.45, ...}

# 传给推荐接口
# POST /api/v1/recommend  {"mlkc": mlkc, "pkc": pkc, "exfr": exfr, ...}
```

---

## 依赖

在原项目 requirements.txt 基础上额外需要：
```
scikit-learn   # 验证脚本用 roc_auc_score
scipy          # 验证脚本用 spearmanr
```
