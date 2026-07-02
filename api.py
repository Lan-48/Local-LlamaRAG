"""
第 9 节：FastAPI 后端
- POST /upload  上传文件入库
- POST /chat    问答 + 溯源
启动（在项目根目录 Local-LlamaRAG 下）：
    uvicorn api:app --reload --port 8000
接口文档：
    http://127.0.0.1:8000/docs
"""
from pathlib import Path
from dotenv import load_dotenv
from fastapi import FastAPI, File, HTTPException, UploadFile
from llama_index.core import Document
from pydantic import BaseModel, Field
from core.doc_parser import parse_single_file
from core.rag_engine import (
    DEFAULT_DOCS_DIR,
    build_or_load_vector_index,
    build_query_engine,
)

from fastapi.middleware.cors import CORSMiddleware

# 加载 .env（通义 API Key）
load_dotenv(Path(__file__).parent / ".env")
# 上传文件保存目录，和 rag_engine 用同一个
UPLOAD_DIR = Path(DEFAULT_DOCS_DIR)
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
ALLOWED_SUFFIXES = {".pdf", ".txt"}
# 创建 FastAPI 应用
# uvicorn api:app 里的 app 就是这个变量
# title / version 只显示在 /docs 文档页，不影响功能
app = FastAPI(title="Local-LlamaRAG", version="0.1.0")

# CORS 必须紧接在 app 创建后注册；允许 Vite 开发服务器跨域访问
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:5174",  # 5173 被占用时 Vite 会 fallback 到 5174
        "http://127.0.0.1:5174",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 问答引擎缓存：第一次 /chat 时创建，之后复用
# /upload 新文件后必须 reset，BM25 才能搜到新内容
_query_engine = None

def get_query_engine():
    """懒加载：没有缓存就 build_query_engine()，有就直接返回。"""
    global _query_engine
    if _query_engine is None:
        _query_engine = build_query_engine()
    return _query_engine

def reset_query_engine():
    """上传成功后清空缓存，下次 /chat 会重建引擎。"""
    global _query_engine
    _query_engine = None

# ── 请求/响应 JSON 结构（Pydantic 自动校验）──

class ChatRequest(BaseModel):
    """POST /chat 请求体：{"question": "你的问题"}"""

    # Field(...) 表示必填字段，且提供默认值
    question: str = Field(..., min_length=1, description="用户问题")

class ChatResponse(BaseModel):
    """POST /chat 响应体"""

    answer: str
    sources: list[str] = Field(default_factory=list, description="来源文件名")

class UploadResponse(BaseModel):
    """POST /upload 响应体"""

    message: str
    filename: str
    file_path: str

# ── 接口 ──

@app.get("/")
def root():
    """GET / 健康检查，确认服务在跑"""
    return {"status": "ok", "message": "Local-LlamaRAG API 运行中"}

@app.post("/upload", response_model=UploadResponse)
async def upload(file: UploadFile = File(...)):
    """
    POST /upload 上传 PDF/TXT 并入库
    file=File(...)：表单里必须有一个叫 file 的上传字段
    """
    suffix = Path(file.filename).suffix.lower()
    if suffix not in ALLOWED_SUFFIXES:
        raise HTTPException(
            status_code=400,
            detail=f"仅支持{','.join(ALLOWED_SUFFIXES)}, 收到：{suffix}",
        )

    save_path = UPLOAD_DIR/ file.filename # ① 定路径
    content = await file.read()           # ② 读内容
    save_path.write_bytes(content)        # ③ 存磁盘

    try:
        text = parse_single_file(str(save_path))
        if not text.strip():
            raise ValueError("解析结果为空")
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"解析失败：{e}")

    doc = Document(text=text, metadata={"file_path":str(save_path)})
    build_or_load_vector_index([doc])
    reset_query_engine()

    return UploadResponse(
        message="上传并入库成功",
        filename=file.filename,
        file_path=str(save_path)
    )

@app.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest):
    """
    POST ./chat 问答
    FastAPI 自动把 JSON 转成 ChatRequest , 用 req.question 取问题
    """
    try:
        engine = get_query_engine()
        response = engine.query(req.question)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"问答失败：{e}")

    sources: list[str] = []
    for node in response.source_nodes:
        file_path = node.node.metadata.get("file_path", "")
        if file_path:
            name = Path(file_path).name
            if name not in sources:
                sources.append(name)

    return ChatResponse(answer=str(response), sources=sources)