import logging
import math
import os
import sys
from contextlib import asynccontextmanager
from datetime import datetime
from typing import Dict, List, Optional

import torch
import uvicorn
from fastapi import FastAPI, Header, HTTPException, status
from fastapi.openapi.docs import get_swagger_ui_html
from fastapi.responses import JSONResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

import config
from recommender import RecommendationEngine

# DKT 模块（../dkt_module）
_dkt_dir = os.path.join(os.path.dirname(__file__), "..", "dkt_module")
sys.path.insert(0, _dkt_dir)
from model import DKT as DKTModel  # noqa: E402

# ---------------------------------------------------------------------------
# 日志
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)-8s %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# 全局对象（启动时加载一次）
# ---------------------------------------------------------------------------
engine: Optional[RecommendationEngine] = None
dkt_model: Optional[DKTModel] = None

_DKT_MODEL_PATH = os.path.join(
    os.path.dirname(__file__), "..", "dkt_module", "saved_model", "dkt.pt"
)


@asynccontextmanager
async def lifespan(app: FastAPI):
    global engine, dkt_model
    logger.info("Loading recommendation engine...")
    engine = RecommendationEngine()
    logger.info("Recommendation engine ready.")

    if os.path.exists(_DKT_MODEL_PATH):
        logger.info("Loading DKT model...")
        ckpt = torch.load(_DKT_MODEL_PATH, map_location="cpu")
        dkt_model = DKTModel(
            num_c=ckpt["num_c"],
            emb_size=ckpt["emb_size"],
            hidden_size=ckpt["hidden_size"],
            dropout=0.0,
        )
        dkt_model.load_state_dict(ckpt["model_state"])
        dkt_model.eval()
        logger.info("DKT model ready (num_c=%d).", ckpt["num_c"])
    else:
        logger.warning("DKT model not found at %s. /api/v1/knowledge-state will be unavailable.", _DKT_MODEL_PATH)

    yield
    engine = None
    dkt_model = None


# ---------------------------------------------------------------------------
# FastAPI 应用（关闭内置 /docs，改用本地静态资源）
# ---------------------------------------------------------------------------
app = FastAPI(
    title="KG4Ex Recommendation API",
    description="基于知识图谱的个性化习题推荐服务（KG4Ex, CIKM'23）",
    version="1.0.0",
    lifespan=lifespan,
    docs_url=None,    # 禁用默认 /docs（改为本地资源版本）
    redoc_url=None,   # 禁用默认 /redoc
)

# 挂载本地静态文件目录（swagger-ui CSS/JS）
_static_dir = os.path.join(os.path.dirname(__file__), "static")
app.mount("/static", StaticFiles(directory=_static_dir), name="static")


# ---------------------------------------------------------------------------
# 鉴权依赖
# ---------------------------------------------------------------------------
def verify_api_key(x_api_key: str = Header(..., alias="X-API-Key")) -> None:
    if not config.API_KEY:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="服务端未配置 API_KEY，请联系管理员。",
        )
    if x_api_key != config.API_KEY:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="API Key 无效。",
        )


# ---------------------------------------------------------------------------
# 请求 / 响应模型
# ---------------------------------------------------------------------------
class RecommendRequest(BaseModel):
    uid: Optional[str] = Field(None, description="用户 ID（可选，仅用于日志）")
    mlkc: Dict[str, float] = Field(
        ...,
        description="知识点掌握度，key 为知识点名（如 'kc0'），value 为 0~1 的浮点数",
        example={"kc0": 0.54, "kc1": 0.72},
    )
    pkc: Dict[str, float] = Field(
        ...,
        description="知识点出现概率，key 为知识点名，value 为 0~1",
        example={"kc0": 0.30, "kc2": 0.60},
    )
    exfr: Dict[str, float] = Field(
        default_factory=dict,
        description="习题遗忘率，key 为习题名（如 'ex0'），value 为 0~1；缺失时默认 0.0",
        example={"ex0": 0.10, "ex1": 0.50},
    )
    top_n: int = Field(10, ge=1, le=100, description="推荐列表长度，默认 10，最大 100")


class ExerciseItem(BaseModel):
    exercise_id: int
    exercise_name: str
    score: float
    knowledge_concepts: list


class RecommendResponse(BaseModel):
    uid: Optional[str]
    top_n: int
    recommendations: list


# ---------------------------------------------------------------------------
# 文档路由（本地静态资源）
# ---------------------------------------------------------------------------
@app.get("/", include_in_schema=False)
def root():
    """访问根路径直接跳转到 API 文档。"""
    return RedirectResponse(url="/docs")


@app.get("/docs", include_in_schema=False)
def custom_docs():
    """使用本地 CSS/JS 渲染 Swagger UI，不依赖外部 CDN。"""
    return get_swagger_ui_html(
        openapi_url=app.openapi_url,
        title=app.title + " — API 文档",
        swagger_js_url="/static/swagger-ui/swagger-ui-bundle.js",
        swagger_css_url="/static/swagger-ui/swagger-ui.css",
        swagger_favicon_url="/static/swagger-ui/favicon-32x32.png",
    )


# ---------------------------------------------------------------------------
# 路由
# ---------------------------------------------------------------------------
@app.get("/health", summary="健康检查（无需鉴权）")
def health():
    if engine is None:
        return JSONResponse(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            content={"status": "unavailable", "detail": "推荐引擎尚未就绪"},
        )
    return {
        "status": "ok",
        "num_entities": engine.num_entities,
        "num_relations": engine.num_relations,
        "num_exercises": engine.num_exercises,
        "num_kcs": engine.num_kcs,
    }


@app.post(
    "/api/v1/recommend",
    response_model=RecommendResponse,
    summary="习题推荐",
    description="根据学生当前知识状态（mlkc/pkc/exfr）计算 Top-N 推荐习题。",
)
def recommend(req: RecommendRequest, x_api_key: str = Header(..., alias="X-API-Key")):
    verify_api_key(x_api_key)
    if engine is None:
        raise HTTPException(status_code=503, detail="推荐引擎未就绪，请稍后重试。")

    logger.info("Recommend request: uid=%s top_n=%d", req.uid, req.top_n)
    try:
        results = engine.recommend(
            mlkc=req.mlkc,
            pkc=req.pkc,
            exfr=req.exfr,
            top_n=req.top_n,
        )
    except Exception as e:
        logger.exception("Recommendation failed")
        raise HTTPException(status_code=500, detail=f"推荐计算失败：{e}")

    return RecommendResponse(uid=req.uid, top_n=req.top_n, recommendations=results)


@app.get(
    "/api/v1/exercises",
    summary="习题列表",
    description="返回所有习题及其涉及的知识点。",
)
def list_exercises(x_api_key: str = Header(..., alias="X-API-Key")):
    verify_api_key(x_api_key)
    if engine is None:
        raise HTTPException(status_code=503, detail="推荐引擎未就绪。")
    return {"exercises": engine.get_exercises()}


@app.get(
    "/api/v1/knowledge-concepts",
    summary="知识点列表",
    description="返回所有知识点 ID 和名称。",
)
def list_kcs(x_api_key: str = Header(..., alias="X-API-Key")):
    verify_api_key(x_api_key)
    if engine is None:
        raise HTTPException(status_code=503, detail="推荐引擎未就绪。")
    return {"knowledge_concepts": engine.get_knowledge_concepts()}


# ---------------------------------------------------------------------------
# 知识状态计算接口（DKT）
# ---------------------------------------------------------------------------
class AnswerRecord(BaseModel):
    exercise_id: int = Field(..., description="习题 ID（0-indexed，对应 ex0, ex1, ...）")
    is_correct: bool = Field(..., description="是否答对")
    answered_at: Optional[datetime] = Field(
        None,
        description="作答时间（ISO 8601，用于计算遗忘率）。不传则遗忘率统一为 0.0",
    )


class KnowledgeStateRequest(BaseModel):
    uid: Optional[str] = Field(None, description="用户 ID（可选，仅用于日志）")
    answers: List[AnswerRecord] = Field(
        ...,
        min_length=1,
        description="答题记录列表，按作答时间顺序排列",
    )
    t_half_days: float = Field(
        1.0,
        gt=0,
        description="艾宾浩斯遗忘曲线半衰期（天），默认 1 天",
    )


class KnowledgeStateResponse(BaseModel):
    uid: Optional[str]
    mlkc: Dict[str, float] = Field(description="知识点掌握度（DKT 模型输出）")
    pkc: Dict[str, float] = Field(description="知识点出现概率（简单统计）")
    exfr: Dict[str, float] = Field(description="习题遗忘率（艾宾浩斯曲线）")


def _compute_knowledge_state(
    answers: List[AnswerRecord],
    Q: list,
    dkt: DKTModel,
    t_half_days: float,
) -> tuple:
    """返回 (mlkc, pkc, exfr)"""
    # 展开为 KC 级别的交互序列（一题可能涉及多个 KC）
    interactions = []
    for rec in answers:
        ex_id = rec.exercise_id
        kcs = [j for j, v in enumerate(Q[ex_id]) if v == 1]
        for kc in kcs:
            interactions.append((kc, int(rec.is_correct)))

    # mlkc —— DKT 最后一步对每个 KC 的掌握概率
    concepts_t = torch.tensor([[kc for kc, _ in interactions]], dtype=torch.long)
    responses_t = torch.tensor([[r for _, r in interactions]], dtype=torch.long)
    with torch.no_grad():
        y = dkt(concepts_t, responses_t)   # (1, seq_len, num_c)
    last_state = y[0, -1, :]              # (num_c,)
    seen_kcs = set(kc for kc, _ in interactions)
    mlkc = {f"kc{kc}": round(float(last_state[kc].item()), 2) for kc in seen_kcs}

    # pkc —— 各 KC 出现次数 / 总题数
    total_exs = len(answers)
    kc_count: Dict[int, int] = {}
    for rec in answers:
        for kc in [j for j, v in enumerate(Q[rec.exercise_id]) if v == 1]:
            kc_count[kc] = kc_count.get(kc, 0) + 1
    pkc = {f"kc{kc}": round(cnt / total_exs, 2) for kc, cnt in kc_count.items()}

    # exfr —— 艾宾浩斯遗忘曲线
    now = datetime.now()
    exfr: Dict[str, float] = {}
    for rec in answers:
        ex_key = f"ex{rec.exercise_id}"
        if rec.answered_at is None:
            exfr[ex_key] = 0.0
        else:
            t_days = (now - rec.answered_at.replace(tzinfo=None)).total_seconds() / 86400
            val = 1.0 - math.exp(-t_days * math.log(2) / t_half_days)
            exfr[ex_key] = round(min(max(val, 0.0), 1.0), 2)

    return mlkc, pkc, exfr


@app.post(
    "/api/v1/knowledge-state",
    response_model=KnowledgeStateResponse,
    summary="计算知识状态（DKT）",
    description=(
        "根据学生答题记录，用训练好的 DKT 模型计算三个知识状态参数：\n\n"
        "- **mlkc**：各知识点掌握度（DKT LSTM 输出）\n"
        "- **pkc**：各知识点出现概率（简单统计）\n"
        "- **exfr**：各习题遗忘率（艾宾浩斯曲线）\n\n"
        "返回结果可直接作为 `/api/v1/recommend` 的输入参数。"
    ),
)
def compute_knowledge_state(
    req: KnowledgeStateRequest,
    x_api_key: str = Header(..., alias="X-API-Key"),
):
    verify_api_key(x_api_key)
    if engine is None:
        raise HTTPException(status_code=503, detail="推荐引擎未就绪。")
    if dkt_model is None:
        raise HTTPException(
            status_code=503,
            detail="DKT 模型未加载。请先运行 python dkt_module/train.py 训练模型。",
        )

    logger.info("KnowledgeState request: uid=%s answers=%d", req.uid, len(req.answers))

    # 校验 exercise_id 范围
    for rec in req.answers:
        if rec.exercise_id < 0 or rec.exercise_id >= engine.num_exercises:
            raise HTTPException(
                status_code=422,
                detail=f"exercise_id={rec.exercise_id} 超出范围 [0, {engine.num_exercises - 1}]",
            )

    try:
        mlkc, pkc, exfr = _compute_knowledge_state(
            req.answers, engine._Q, dkt_model, req.t_half_days
        )
    except Exception as e:
        logger.exception("KnowledgeState computation failed")
        raise HTTPException(status_code=500, detail=f"计算失败：{e}")

    return KnowledgeStateResponse(uid=req.uid, mlkc=mlkc, pkc=pkc, exfr=exfr)


# ---------------------------------------------------------------------------
# 直接运行入口
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    uvicorn.run(
        "api:app",
        host=config.HOST,
        port=config.PORT,
        reload=False,
    )
