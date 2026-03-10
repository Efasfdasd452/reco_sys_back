# KG4Ex: Knowledge Graph 4 Exercise Recommendation

<img src="KG4Ex.png" alt="drawing" width = "2000"> 

This is the official implementation for our paper **KG4Ex: An Explainable Knowledge Graph-Based Approach for Exercise Recommendation**, accepted by **CIKM'23**.




## Requirements
The code is built on Pytorch and the [pyKT](https://github.com/pykt-team/pykt-toolkit/tree/main) benchmark library. Run the following code to satisfy the requeiremnts by pip: `pip install -r requirements.txt`


## Datasets
- Download the three public datasets we use in the paper at:

  [ASSISTments 2009](https://sites.google.com/site/assistmentsdata/home/2009-2010-assistment-data/skill-builder-data-2009-2010)

  [Algebra 2005](https://pslcdatashop.web.cmu.edu/KDDCup/)

  [Statics 2011](https://pslcdatashop.web.cmu.edu/DatasetInfo?datasetId=507)

- Preprocess the dataset using [pyKT](https://github.com/pykt-team/pykt-toolkit/tree/main) to obtain the student's mastery level of knowledge concepts **(MLKC)**, the probability of knowledge concepts appearing in the next exercise **(PKC)**, and the forgetting rate of knowledge concepts **(FRKC)**.

- We provide an example of a CSV file obtained after [pyKT](https://github.com/pykt-team/pykt-toolkit/tree/main) processing using the [Algebra 2005](https://pslcdatashop.web.cmu.edu/KDDCup/) dataset (top 10 rows), located in `KG4Ex/pyKT_example/Algebra2005_head_10.csv`.


## Run KG4Ex

1. Construct the knowledge graph: use pyKT preprocessed files, for example, `Algebra2005_head_10.csv`, to construct `entities.dict` (entity dictionaries), `relations.dict` (relationship dictionaries), `triples.txt` (triples required for knowledge graphs) and `Q.txt` (Q-matrix). Place the three generated files in folder `KG4Ex/data/algebra2005`.

2. Embedding learning: `python run.py --do_train --cuda --data_path ../data/algebra2005 --model TransE -b 1024 -d 1000 -g 12.0 -a 1.0 -lr 0.001 -adv -save models/algebra2005/TransE_adv`.

3. Recommendation and evaluation: the embedding vectors of entities and relations are saved in `KG4Ex/codes/models/algebra2005/TransE_adv`. Run `test_TransE.py` to obtain corresponding indicator results.


## HTTP API 服务

模型训练完成后，可以通过 HTTP API 对外提供实时推荐服务。

### 快速启动

**第一步：安装依赖**

```bash
pip install -r requirements.txt
```

**第二步：配置环境变量**

```bash
cd codes
cp .env.example .env
```

打开 `.env`，至少修改以下字段：

```ini
# 数据目录和嵌入向量目录（按实际路径填写）
DATA_PATH=../data/algebra2005
EMBEDDING_PATH=./models/algebra2005/TransE_adv

# API 鉴权密钥（调用方在请求头中携带）
API_KEY=your-secret-key-here

# 服务监听地址和端口
HOST=0.0.0.0
PORT=8000
```

**第三步：启动服务**

```bash
cd codes
uvicorn api:app --host 0.0.0.0 --port 8000
```

或直接运行：

```bash
python api.py
```

服务启动后，浏览器访问 `http://localhost:8000` 会自动跳转到交互式 API 文档页面。

---

### API 接口说明

所有需要鉴权的接口，请求头中必须携带 `X-API-Key: <your-secret-key>`。

#### GET `/health` — 健康检查

无需鉴权。检查服务是否就绪，并返回当前加载的模型基本信息。

**响应示例：**
```json
{
  "status": "ok",
  "num_entities": 1234,
  "num_relations": 304,
  "num_exercises": 567,
  "num_kcs": 112
}
```

---

#### POST `/api/v1/recommend` — 习题推荐（核心接口）

根据学生当前的知识状态，计算所有习题的推荐评分，返回 Top-N 推荐结果。

**请求头：**
```
X-API-Key: your-secret-key
Content-Type: application/json
```

**请求体：**

| 字段 | 类型 | 必填 | 说明 |
|------|------|------|------|
| `uid` | string | 否 | 用户 ID，仅用于日志记录 |
| `mlkc` | object | 是 | 知识点掌握度，key 为知识点名（如 `"kc0"`），value 为 0~1 的浮点数 |
| `pkc` | object | 是 | 知识点在下一题中出现的概率，key/value 格式同上 |
| `exfr` | object | 否 | 习题遗忘率，key 为习题名（如 `"ex0"`），value 为 0~1；未提供的习题默认为 0.0 |
| `top_n` | int | 否 | 推荐列表长度，默认 10，最大 100 |

**请求示例：**
```json
{
  "uid": "student_001",
  "mlkc": {"kc0": 0.54, "kc1": 0.72, "kc3": 0.30},
  "pkc":  {"kc0": 0.30, "kc2": 0.60},
  "exfr": {"ex0": 0.10, "ex5": 0.50},
  "top_n": 10
}
```

**响应示例：**
```json
{
  "uid": "student_001",
  "top_n": 10,
  "recommendations": [
    {"exercise_id": 42, "exercise_name": "ex42", "score": 11.85, "knowledge_concepts": [1, 7]},
    {"exercise_id": 18, "exercise_name": "ex18", "score": 11.73, "knowledge_concepts": [2, 7]},
    {"exercise_id": 5,  "exercise_name": "ex5",  "score": 11.61, "knowledge_concepts": [0, 3, 7]}
  ]
}
```

`knowledge_concepts` 列出该题涉及的知识点 ID（与 Q 矩阵对应）。

---

#### GET `/api/v1/exercises` — 习题列表

返回所有习题及其涉及的知识点，可用于了解题库全貌。

**请求头：**
```
X-API-Key: your-secret-key
```

**响应示例：**
```json
{
  "exercises": [
    {"exercise_id": 0, "exercise_name": "ex0", "knowledge_concepts": [2, 5]},
    {"exercise_id": 1, "exercise_name": "ex1", "knowledge_concepts": [0, 2, 7]},
    ...
  ]
}
```

---

#### GET `/api/v1/knowledge-concepts` — 知识点列表

返回所有知识点的 ID 和名称。

**请求头：**
```
X-API-Key: your-secret-key
```

**响应示例：**
```json
{
  "knowledge_concepts": [
    {"kc_id": 0, "kc_name": "kc0"},
    {"kc_id": 1, "kc_name": "kc1"},
    ...
  ]
}
```

---

#### GET `/docs` — API 文档页面

交互式 Swagger UI 文档，CSS/JS 已下载至本地（`codes/static/swagger-ui/`），无需外网访问。访问根路径 `/` 会自动跳转至此页面。

---

### curl 调用示例

```bash
# 健康检查
curl http://localhost:8000/health

# 推荐接口
curl -X POST http://localhost:8000/api/v1/recommend \
  -H "X-API-Key: your-secret-key" \
  -H "Content-Type: application/json" \
  -d '{
    "uid": "student_001",
    "mlkc": {"kc0": 0.54, "kc1": 0.72},
    "pkc":  {"kc0": 0.30, "kc2": 0.60},
    "exfr": {"ex0": 0.10},
    "top_n": 10
  }'

# 习题列表
curl http://localhost:8000/api/v1/exercises \
  -H "X-API-Key: your-secret-key"

# 知识点列表
curl http://localhost:8000/api/v1/knowledge-concepts \
  -H "X-API-Key: your-secret-key"
```

---

## The interpretability of KG4Ex
To validate the interpretability of KG4Ex and the rationality of exercise recommendations, we conducted real interviews with 250 real students. The student interviews were conducted through questionnaire surveys. We are making the questionnaire content public here `questionnaire.txt`.


## Citation
If you find our work helpful, please kindly cite our research paper:
```
@inproceedings{10.1145/3583780.3614943,
author = {Guan, Quanlong and Xiao, Fang and Cheng, Xinghe and Fang, Liangda and Chen, Ziliang and Chen, Guanliang and Luo, Weiqi},
title = {KG4Ex: An Explainable Knowledge Graph-Based Approach for Exercise Recommendation},
url = {https://doi.org/10.1145/3583780.3614943},
booktitle = {Proceedings of the 32nd ACM International Conference on Information and Knowledge Management},
pages = {597–607},
year = {2023},
}

@article{10.1016/j.neunet.2024.106954，
author = {Quanlong Guan, Xinghe Cheng, Fang Xiao, Zhuzhou Li, Chaobo He, Liangda Fang, Guanliang Chen, Zhiguo Gong, Weiqi Luo},
title = {Explainable exercise recommendation with knowledge graph},
url = {https://doi.org/10.1016/j.neunet.2024.106954},
journal = {Neural Networks},
volume = {183},
pages = {106954},
year = {2025},
issn = {0893-6080},
}

```
