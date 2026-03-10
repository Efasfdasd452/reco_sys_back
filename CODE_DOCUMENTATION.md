# KG4Ex项目代码文档说明

本文档提供了项目中所有Python文件的详细说明。

## 📚 文件结构

```
improved_recommend_system/
├── codes/
│   ├── model.py          # 知识图谱嵌入模型（TransE、RotatE）
│   ├── dataloader.py     # 数据加载器（训练、测试、迭代器）
│   ├── run.py            # 模型训练主程序
│   └── test_TransE.py    # TransE推荐评估脚本
├── data/                 # 数据文件
├── README.md             # 项目说明
└── requirements.txt      # 依赖包
```

## 🔍 核心文件说明

### 1. model.py - 知识图谱嵌入模型

**主要类：`KGEModel`**

这是知识图谱嵌入的核心模型类，实现了TransE和RotatE两种经典的知识图谱嵌入方法。

**核心方法：**

#### `__init__(self, model_name, nentity, nrelation, hidden_dim, gamma, triplere_u, ...)`
- **功能**：初始化模型
- **参数**：
  - `model_name` (str): 模型类型，'TransE'或'RotatE'
  - `nentity` (int): 实体总数
  - `nrelation` (int): 关系总数
  - `hidden_dim` (int): 嵌入向量维度
  - `gamma` (float): margin参数
  - `double_entity_embedding` (bool): 是否使用双倍实体嵌入
  - `double_relation_embedding` (bool): 是否使用双倍关系嵌入
- **返回值**：无（构造函数）
- **作用**：创建并初始化实体和关系的嵌入矩阵

#### `forward(self, sample, mode='single')`
- **功能**：前向传播，计算三元组评分
- **参数**：
  - `sample`: 输入样本（三元组或批次）
  - `mode` (str): 模式（'single', 'head-batch', 'tail-batch'）
- **返回值**：`torch.Tensor` - 评分张量，评分越高表示三元组越可能为真
- **作用**：根据模型类型调用相应的评分函数

#### `TransE(self, head, relation, tail, mode)`
- **功能**：TransE评分函数
- **参数**：
  - `head` (torch.Tensor): 头实体嵌入
  - `relation` (torch.Tensor): 关系嵌入
  - `tail` (torch.Tensor): 尾实体嵌入
  - `mode` (str): 批处理模式
- **返回值**：`torch.Tensor` - 评分（γ - ||head + relation - tail||₁）
- **作用**：实现TransE的评分逻辑（基于平移假设）

#### `RotatE(self, head, relation, tail, mode)`
- **功能**：RotatE评分函数
- **参数**：同TransE
- **返回值**：`torch.Tensor` - 评分（γ - ||head ∘ relation - tail||）
- **作用**：实现RotatE的评分逻辑（基于旋转假设，复数空间）

#### `train_step(model, optimizer, train_iterator, args)` (静态方法)
- **功能**：执行一次训练步骤
- **参数**：
  - `model` (KGEModel): 模型实例
  - `optimizer`: 优化器
  - `train_iterator`: 数据迭代器
  - `args`: 训练配置参数
- **返回值**：`dict` - 包含损失信息的日志字典
- **作用**：前向传播→计算损失→反向传播→更新参数

---

### 2. dataloader.py - 数据加载器

**主要类：**

#### `TrainDataset` - 训练数据集

**核心方法：**

##### `__init__(self, triples, nentity, nrelation, negative_sample_size, mode)`
- **功能**：初始化训练数据集
- **参数**：
  - `triples` (list): 三元组列表
  - `nentity` (int): 实体总数
  - `nrelation` (int): 关系总数
  - `negative_sample_size` (int): 负样本数量
  - `mode` (str): 采样模式（'head-batch'或'tail-batch'）
- **作用**：准备数据集，构建频率统计和真实三元组索引

##### `__getitem__(self, idx)`
- **功能**：获取训练样本
- **参数**：`idx` (int) - 样本索引
- **返回值**：`tuple` - (正样本, 负样本, 子采样权重, 模式)
- **作用**：
  1. 获取正样本三元组
  2. 生成负样本（过滤真实三元组）
  3. 计算子采样权重

##### `count_frequency(triples, start=4)` (静态方法)
- **功能**：统计三元组频率
- **参数**：
  - `triples` (list): 三元组列表
  - `start` (int): 初始计数值
- **返回值**：`dict` - 频率字典
- **作用**：为子采样权重计算提供频率信息

##### `get_true_head_and_tail(triples)` (静态方法)
- **功能**：构建真实三元组索引
- **参数**：`triples` (list) - 三元组列表
- **返回值**：`tuple` - (true_head, true_tail)字典
- **作用**：用于负采样时过滤真实三元组

#### `TestDataset` - 测试数据集

##### `__getitem__(self, idx)`
- **功能**：获取测试样本
- **参数**：`idx` (int) - 样本索引
- **返回值**：`tuple` - (正样本, 候选实体, 过滤标记, 模式)
- **作用**：生成所有候选实体并标记真实三元组

#### `BidirectionalOneShotIterator` - 双向迭代器

##### `__next__(self)`
- **功能**：获取下一个批次
- **返回值**：训练批次数据
- **作用**：交替返回head-batch和tail-batch数据

---

### 3. run.py - 训练主程序

**主要函数：**

#### `parse_args(args=None)`
- **功能**：解析命令行参数
- **参数**：`args` (list, optional) - 参数列表
- **返回值**：`argparse.Namespace` - 解析后的参数对象
- **作用**：定义并解析所有训练相关的命令行参数

#### `override_config(args)`
- **功能**：从checkpoint覆盖配置
- **参数**：`args` - 参数对象
- **返回值**：无（修改args）
- **作用**：从config.json读取配置并覆盖当前参数

#### `save_model(model, optimizer, save_variable_list, args)`
- **功能**：保存模型checkpoint
- **参数**：
  - `model` (KGEModel): 模型实例
  - `optimizer`: 优化器
  - `save_variable_list` (dict): 要保存的变量
  - `args`: 训练配置
- **返回值**：无
- **作用**：
  1. 保存配置为JSON
  2. 保存模型和优化器状态
  3. 单独保存嵌入矩阵（.npy格式）

#### `read_triple(file_path, entity2id, relation2id)`
- **功能**：读取三元组文件
- **参数**：
  - `file_path` (str): 文件路径
  - `entity2id` (dict): 实体映射
  - `relation2id` (dict): 关系映射
- **返回值**：`list` - 三元组ID列表
- **作用**：将文本格式的三元组转换为ID表示

#### `set_logger(args)`
- **功能**：配置日志系统
- **参数**：`args` - 参数对象
- **返回值**：无
- **作用**：设置日志输出到文件和控制台

#### `log_metrics(mode, step, metrics)`
- **功能**：记录评估指标
- **参数**：
  - `mode` (str): 评估模式
  - `step` (int): 当前步数
  - `metrics` (dict): 指标字典
- **返回值**：无
- **作用**：格式化并记录评估指标

#### `main(args)`
- **功能**：主训练函数
- **参数**：`args` - 训练参数
- **返回值**：无
- **作用**：执行完整的训练流程
  1. 验证参数
  2. 加载数据
  3. 初始化模型
  4. 训练循环
  5. 保存checkpoint

**训练流程：**
```
加载数据 → 初始化模型 → 训练循环
                           ↓
           前向传播 → 计算损失 → 反向传播 → 更新参数
                           ↓
           定期保存checkpoint和日志
```

---

### 4. test_TransE.py - 推荐评估脚本

**主要函数：**

#### `TransE(head, relation, tail, gamma=12.0)`
- **功能**：TransE评分函数
- **参数**：
  - `head` (np.ndarray): 头实体嵌入
  - `relation` (np.ndarray): 关系嵌入
  - `tail` (np.ndarray): 尾实体嵌入
  - `gamma` (float): margin参数
- **返回值**：`float` - 评分（γ - ||head + relation - tail||₂）
- **作用**：计算三元组评分，用于推荐

#### `ACC(uid_mlkc_dict, uid_ex_scores, Q, r1, n)`
- **功能**：计算推荐准确性指标
- **参数**：
  - `uid_mlkc_dict` (dict): 学生知识掌握度
  - `uid_ex_scores` (list): 推荐评分
  - `Q` (list): Q矩阵
  - `r1` (float): 目标掌握度（如0.7）
  - `n` (int): 推荐数量
- **返回值**：`tuple` - (mean_acc, std_acc)
- **作用**：评估推荐习题的难度适配度
  - 计算预期掌握度与目标的偏差
  - 偏差越小，准确性越高

#### `Nov(uid_kc_response, uid_ex_scores, Q, n)`
- **功能**：计算推荐新颖性指标
- **参数**：
  - `uid_kc_response` (dict): 已练习知识点
  - `uid_ex_scores` (list): 推荐评分
  - `Q` (list): Q矩阵
  - `n` (int): 推荐数量
- **返回值**：`tuple` - (mean_nov, std_nov)
- **作用**：评估推荐习题的多样性
  - 使用Jaccard距离衡量知识点差异
  - 距离越大，新颖性越高

**评估流程：**
```
加载模型嵌入 → 加载测试数据 → 计算推荐评分
                                    ↓
                          评估ACC（准确性）
                                    ↓
                          评估NOV（新颖性）
```

---

## 💡 关键概念解释

### 1. TransE模型
- **核心思想**：h + r ≈ t（头实体 + 关系 ≈ 尾实体）
- **评分函数**：γ - ||h + r - t||
- **优点**：简单高效，适合大规模图谱

### 2. RotatE模型
- **核心思想**：关系是复数平面上的旋转
- **评分函数**：γ - ||h ∘ r - t||（复数乘法）
- **优点**：能更好地建模复杂关系

### 3. 负采样
- **目的**：为正样本生成负样本进行对比学习
- **策略**：
  - 随机采样实体
  - 过滤真实三元组
  - 可选：对抗负采样（给难分样本更高权重）

### 4. 子采样权重
- **灵感**：类似Word2Vec的频率采样
- **作用**：降低常见三元组的权重，提高稀有三元组的权重
- **计算**：weight = sqrt(1 / frequency)

### 5. 评估指标

#### ACC（Accuracy）
- **衡量**：推荐习题难度的适配度
- **公式**：ACC = 1/N Σ (1 - |r1 - 预期掌握度|)
- **解释**：评估推荐的习题难度是否符合学生水平

#### NOV（Novelty）
- **衡量**：推荐习题的新颖性
- **公式**：NOV = 1/N Σ Jaccard距离
- **解释**：评估推荐是否引入新知识点

---

## 🚀 使用示例

### 训练模型

```bash
python run.py --do_train --cuda \
    --data_path ../data/algebra2005 \
    --model TransE \
    -b 1024 \
    -d 1000 \
    -g 12.0 \
    -a 1.0 \
    -lr 0.001 \
    -adv \
    -save models/algebra2005/TransE_adv
```

### 评估推荐

```bash
python test_TransE.py
```

---

## 📖 代码阅读建议

1. **从模型开始**：先理解`model.py`中的TransE和RotatE实现
2. **理解数据流**：查看`dataloader.py`了解数据如何被加载和处理
3. **掌握训练流程**：阅读`run.py`了解完整的训练过程
4. **学习评估方法**：研究`test_TransE.py`了解如何使用模型进行推荐

---

## 🎯 核心改进点

相比原始代码，改进版本添加了：

✅ **详细的文档字符串**：每个函数都有完整的参数、返回值和功能说明
✅ **逐行注释**：关键代码都有解释性注释
✅ **数学公式说明**：重要的数学计算都有公式和解释
✅ **流程图说明**：用文字描述算法流程
✅ **参数类型标注**：明确每个参数的类型和格式
✅ **示例说明**：关键概念都有使用示例
✅ **错误处理说明**：列出可能的异常情况

---

## 📧 问题反馈

如有任何疑问，请参考：
- 项目README.md
- 相关论文：KG4Ex (CIKM'23)
- 代码注释和文档字符串
