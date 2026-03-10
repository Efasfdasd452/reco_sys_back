# knowledge_trace — 第一阶段：LSTM 知识追踪

本模块实现论文 KG4Ex 的第一阶段：用 DKT（Deep Knowledge Tracing）从学生做题历史中提取三类特征，再生成供 TransE 训练的知识图谱三元组。

## 目录结构

```
knowledge_trace/
├── config.py      # 路径 & 超参数
├── dataset.py     # 数据加载（读取 uid_kc_response.txt）
├── model.py       # DKT 模型（Embedding → LSTM → Linear → Sigmoid）
├── train.py       # 训练脚本
├── extract.py     # 特征提取 → 生成 triples.txt
└── checkpoints/   # 模型权重保存目录
```

## 两步走

### 第一步：训练 DKT

```bash
cd knowledge_trace
python train.py
# 可选参数：
python train.py --epochs 50 --lr 0.001 --batch_size 32
```

训练完成后最优模型保存至 `checkpoints/dkt_best.pt`。

### 第二步：提取特征，生成 triples.txt

```bash
python extract.py
# 加 --keep_rec 保留已有 triples.txt 中的 rec 三元组
python extract.py --keep_rec
```

生成的 `triples.txt` 会覆盖 `../data/algebra2005/triples.txt`，
然后即可运行 TransE 训练：

```bash
cd ../codes
python run.py --do_train --data_path ../data/algebra2005 \
              --model TransE -b 1024 -d 1000 -g 12.0 -a 1.0 \
              -lr 0.001 -adv -save models/algebra2005/TransE_adv
```

## 三类特征说明

| 特征 | 计算方式 | 含义 |
|------|---------|------|
| MLKC | DKT 最后时间步输出 y[-1] | 学生对各知识点的掌握程度 |
| PKC  | 各 KC 在历史序列中的出现频率 | 下一题涉及各 KC 的概率 |
| EXFR | exp(-λ × 距上次练习的步数) | 习题遗忘率（越久没练越高）|

## 数据说明

当前使用 `algebra2005_uid_kc_response.txt`，格式为：
```
uid218  82,5,4,7,...
```
该文件只有 KC 序列，无答题正误记录，因此统一将所有回答视为正确（r=1）。
如需更准确的结果，可替换为包含正误信息的原始 Algebra 2005 数据集
（`algebra_2005_2006_train.txt`，可从 PSLC DataShop 下载）。
