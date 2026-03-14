# KG4Ex Recommendation API — 接口文档

**Base URL：** `http://<HOST>:<PORT>`（默认 `http://0.0.0.0:8000`）
**版本：** `v1.0.0`

---

## 鉴权说明

除 `/health` 外，所有接口需在 HTTP Header 中携带：

```
X-API-Key: <your_api_key>
```

| 错误码 | 原因 |
|--------|------|
| `403` | API Key 无效 |
| `500` | 服务端未配置 API_KEY |

---

## 接口列表

| # | 方法 | 路径 | 鉴权 | 说明 |
|---|------|------|------|------|
| 1 | GET  | `/health` | 无 | 健康检查 |
| 2 | POST | `/api/v1/knowledge-state` | 是 | **用 DKT/LSTM 计算知识状态（mlkc/pkc/exfr）** |
| 3 | POST | `/api/v1/recommend` | 是 | 根据知识状态推荐习题 |
| 4 | GET  | `/api/v1/exercises` | 是 | 习题列表 |
| 5 | GET  | `/api/v1/knowledge-concepts` | 是 | 知识点列表 |

---

### 1. `GET /health` — 健康检查

**无需鉴权**

**描述：** 检查服务是否就绪，并返回引擎基本统计信息。

**请求示例：**
```bash
curl http://localhost:8000/health
```

**响应 200：**
```json
{
  "status": "ok",
  "num_entities": 1770,
  "num_relations": 304,
  "num_exercises": 1084,
  "num_kcs": 112
}
```

**响应 503（引擎未就绪）：**
```json
{
  "status": "unavailable",
  "detail": "推荐引擎尚未就绪"
}
```

---

### 2. `POST /api/v1/knowledge-state` — 计算知识状态（DKT）

**需要鉴权**

**描述：** 接收新学生的答题记录，用训练好的 DKT（LSTM）模型计算三个知识状态参数：

| 参数 | 计算方式 | 说明 |
|------|---------|------|
| `mlkc` | DKT/LSTM 在线推理 | 各 KC 当前掌握概率（模型最后一步输出） |
| `pkc` | 简单计数 | 各 KC 出现题数 / 总答题数 |
| `exfr` | 艾宾浩斯遗忘曲线 | `1 - 0.5^(距今天数 / T_half)` |

返回结果可**直接作为** `/api/v1/recommend` 的请求体输入。

**Request Headers：**
```
Content-Type: application/json
X-API-Key: <your_api_key>
```

**Request Body：**

| 字段 | 类型 | 必填 | 说明 |
|------|------|------|------|
| `uid` | `string` | 否 | 用户 ID，仅用于日志 |
| `answers` | `array` | **是** | 答题记录列表，按作答时间顺序排列，至少 1 条 |
| `answers[].exercise_id` | `integer` | **是** | 习题 ID（0-indexed，对应 `ex0`, `ex1`, ...） |
| `answers[].is_correct` | `boolean` | **是** | 是否答对 |
| `answers[].answered_at` | `string` | 否 | 作答时间（ISO 8601），用于计算 exfr；不传则该题 exfr=0.0 |
| `t_half_days` | `float` | 否 | 艾宾浩斯遗忘半衰期（天），默认 `1.0` |

**Request 示例：**
```bash
curl -X POST http://localhost:8000/api/v1/knowledge-state \
  -H "X-API-Key: your_key" \
  -H "Content-Type: application/json" \
  -d '{
    "uid": "new_student_001",
    "answers": [
      {"exercise_id": 0,  "is_correct": true,  "answered_at": "2024-01-10T10:00:00"},
      {"exercise_id": 3,  "is_correct": true,  "answered_at": "2024-01-10T10:10:00"},
      {"exercise_id": 4,  "is_correct": true,  "answered_at": "2024-01-10T10:20:00"},
      {"exercise_id": 1,  "is_correct": false, "answered_at": "2024-01-10T10:30:00"},
      {"exercise_id": 7,  "is_correct": false, "answered_at": "2024-01-10T10:40:00"}
    ],
    "t_half_days": 1.0
  }'
```

**响应 200：**
```json
{
  "uid": "new_student_001",
  "mlkc": {
    "kc0":  0.71,
    "kc1":  0.68,
    "kc3":  0.65,
    "kc19": 0.63,
    "kc80": 0.14,
    "kc81": 0.12
  },
  "pkc": {
    "kc0":  1.00,
    "kc1":  1.00,
    "kc3":  1.00,
    "kc19": 0.80,
    "kc80": 0.80,
    "kc81": 0.80
  },
  "exfr": {
    "ex0": 0.43,
    "ex3": 0.41,
    "ex4": 0.39,
    "ex1": 0.37,
    "ex7": 0.35
  }
}
```

**响应字段说明：**

| 字段 | 说明 |
|------|------|
| `mlkc` | 各 KC 掌握度，DKT 最后一步输出，只包含答题记录中出现过的 KC |
| `pkc` | 各 KC 出现概率，= 该 KC 涉及的题数 / 总答题数 |
| `exfr` | 各习题遗忘率，基于艾宾浩斯曲线计算；未传 `answered_at` 的题默认 0.0 |

**错误响应：**

| 状态码 | 说明 |
|--------|------|
| `403` | API Key 无效 |
| `422` | exercise_id 超出范围 |
| `503` | DKT 模型未加载（需先运行 `python dkt_module/train.py`） |
| `500` | 计算内部错误 |

**典型使用流程：**
```
POST /api/v1/knowledge-state  →  获取 mlkc / pkc / exfr
          ↓
POST /api/v1/recommend        →  传入上一步返回值，获取推荐习题
```

---

### 3. `POST /api/v1/recommend` — 习题推荐（核心接口）

**需要鉴权**

**描述：** 根据学生当前知识状态计算 Top-N 推荐习题。推荐评分由两部分组成：
- `fr1`：基于知识掌握度（mlkc）和知识点出现概率（pkc）计算的适配度
- `fr2`：基于习题遗忘率（exfr）计算的复习需求度

最终评分 `O_sel = fr1 + fr2`，按降序返回。

**Request Headers：**
```
Content-Type: application/json
X-API-Key: <your_api_key>
```

**Request Body：**

| 字段 | 类型 | 必填 | 说明 |
|------|------|------|------|
| `uid` | `string` | 否 | 用户 ID，仅用于日志，不影响计算 |
| `mlkc` | `object` | **是** | 知识点掌握度，key 为 `kc{整数}`，value 为 `[0.0, 1.0]` |
| `pkc` | `object` | **是** | 知识点出现概率，格式同 `mlkc` |
| `exfr` | `object` | 否 | 习题遗忘率，key 为 `ex{整数}`，value 为 `[0.0, 1.0]`；缺失时默认 `0.0` |
| `top_n` | `integer` | 否 | 推荐列表长度，范围 `[1, 100]`，默认 `10` |

**Request 示例：**
```bash
curl -X POST http://localhost:8000/api/v1/recommend \
  -H "X-API-Key: your_key" \
  -H "Content-Type: application/json" \
  -d '{
    "uid": "new_student_001",
    "mlkc": {"kc0": 0.71, "kc1": 0.68, "kc80": 0.14},
    "pkc":  {"kc0": 1.00, "kc1": 1.00, "kc80": 0.80},
    "exfr": {"ex0": 0.43, "ex1": 0.37},
    "top_n": 10
  }'
```

**响应 200：**
```json
{
  "uid": "new_student_001",
  "top_n": 10,
  "recommendations": [
    {
      "exercise_id": 1063,
      "exercise_name": "ex1063",
      "score": 33.9490,
      "knowledge_concepts": [92]
    },
    {
      "exercise_id": 141,
      "exercise_name": "ex141",
      "score": 33.8855,
      "knowledge_concepts": [75]
    }
  ]
}
```

**响应字段说明：**

| 字段 | 说明 |
|------|------|
| `recommendations[].exercise_id` | 习题序号（整数索引） |
| `recommendations[].exercise_name` | 习题名称（`ex{id}`） |
| `recommendations[].score` | 综合推荐评分（越高越优先） |
| `recommendations[].knowledge_concepts` | 该题涉及的知识点 ID 列表（来自 Q 矩阵） |

**错误响应：**

| 状态码 | 说明 |
|--------|------|
| `403` | API Key 无效 |
| `500` | 推荐计算内部错误 |
| `503` | 推荐引擎未就绪 |

---

### 4. `GET /api/v1/exercises` — 习题列表

**需要鉴权**

**描述：** 返回全部习题及其涉及的知识点。

**请求示例：**
```bash
curl http://localhost:8000/api/v1/exercises \
  -H "X-API-Key: your_key"
```

**响应 200：**
```json
{
  "exercises": [
    {"exercise_id": 0, "exercise_name": "ex0", "knowledge_concepts": [0, 1, 2, 3, 6, 12, 19]},
    {"exercise_id": 1, "exercise_name": "ex1", "knowledge_concepts": [0, 1, 2, 3, 4, 5, 6, 7]}
  ]
}
```

---

### 5. `GET /api/v1/knowledge-concepts` — 知识点列表

**需要鉴权**

**描述：** 返回全部知识点的 ID 和名称，可用于构造 `mlkc`/`pkc` 请求参数。

**请求示例：**
```bash
curl http://localhost:8000/api/v1/knowledge-concepts \
  -H "X-API-Key: your_key"
```

**响应 200：**
```json
{
  "knowledge_concepts": [
    {"kc_id": 0, "kc_name": "kc0"},
    {"kc_id": 1, "kc_name": "kc1"}
  ]
}
```

---

## 附：参数取值规范

| 参数 | Key 格式 | Value 范围 | 示例 |
|------|----------|-----------|------|
| `mlkc` | `kc{整数}` | `[0.0, 1.0]` | `"kc0": 0.54` |
| `pkc` | `kc{整数}` | `[0.0, 1.0]` | `"kc2": 0.60` |
| `exfr` | `ex{整数}` | `[0.0, 1.0]` | `"ex5": 0.30` |

> **注意：** value 会被自动量化（四舍五入到小数点后 2 位）后映射到对应的关系嵌入向量，例如 `0.543` → `mlkc0.54`。模型支持的关系精度为 `0.00` ~ `1.00`（步长 `0.01`，共 101 档）。

---

## 附：服务启动方式

```bash
cd codes
cp .env.example .env   # 编辑填写 API_KEY 等配置
uvicorn api:app --host 0.0.0.0 --port 8000
# 或直接运行
python api.py
```

启动后访问 `http://localhost:8000/docs` 可查看交互式 Swagger UI 文档。
