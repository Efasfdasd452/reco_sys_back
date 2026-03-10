import logging
import os
from contextlib import asynccontextmanager
from typing import Dict, Optional

import uvicorn
from fastapi import FastAPI, Header, HTTPException, status
from fastapi.openapi.docs import get_swagger_ui_html
from fastapi.responses import JSONResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

import config
from recommender import RecommendationEngine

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
# 全局推荐引擎（启动时加载一次）
# ---------------------------------------------------------------------------
engine: Optional[RecommendationEngine] = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global engine
    logger.info("Loading recommendation engine...")
    engine = RecommendationEngine()
    logger.info("Recommendation engine ready.")
    yield
    engine = None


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
# 直接运行入口
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    uvicorn.run(
        "api:app",
        host=config.HOST,
        port=config.PORT,
        reload=False,
    )
