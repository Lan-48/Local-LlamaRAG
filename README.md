# Local-LlamaRAG

基于通义千问 + LlamaIndex + FAISS 的本地文档 RAG（检索增强生成）学习项目。

通过混合检索（向量语义检索 + BM25 关键词检索）与 LLM 重排，实现对本地文档（PDF / TXT / Excel）的智能问答，并附带来源溯源。前后端分离架构（FastAPI + React），代码注释详尽，按课程节次递进教学。

## 技术栈

| 层级 | 技术 |
|------|------|
| LLM | 通义千问 `qwen-turbo`（128K 上下文） |
| Embedding | 通义 `text-embedding-v3`（1024 维） |
| RAG 框架 | LlamaIndex |
| 向量检索 | FAISS（`IndexFlatL2`，CPU） |
| 关键词检索 | BM25 |
| 文档解析 | liteparse（本地离线 PDF 解析） |
| 后端 | FastAPI + Uvicorn |
| 前端 | React 19 + Vite 8 |

## 项目结构

```
Local-LlamaRAG/
├── .env                    # API 密钥配置
├── api.py                  # FastAPI 后端入口（第 9 节）
├── requirements.txt        # Python 依赖
├── core/
│   ├── doc_parser.py       # 文档解析器（PDF / TXT / Excel）
│   ├── rag_engine.py       # RAG 核心引擎（向量 + BM25 + 重排）
│   └── vector_store/       # 内核索引持久化目录
├── docs_upload/            # 上传文档存储目录（含测试语料集）
├── vector_store/           # 根目录向量索引存储（API 模式用）
└── frontend/               # React 前端应用
    └── src/
        ├── App.jsx          # 主组件（上传 + 问答 UI）
        └── api.js           # 前端 API 封装
```

## 快速开始

### 环境要求

- Python 3.12+
- Node.js 18+
- 通义千问 DashScope API Key（[申请地址](https://dashscope.console.aliyun.com/)）

### 1. 配置环境变量

在项目根目录创建 `.env` 文件：

```env
OPENAI_API_KEY=你的DashScope API Key
OPENAI_API_BASE=https://dashscope.aliyuncs.com/compatible-mode/v1
```

### 2. 启动后端

```bash
# 创建并激活虚拟环境
python -m venv venv
source venv/bin/activate   # Windows: venv\Scripts\activate

# 安装依赖
pip install -r requirements.txt

# 启动 FastAPI 服务（默认端口 8000）
uvicorn api:app --reload --port 8000
```

访问 `http://127.0.0.1:8000/docs` 查看 API 文档。

### 3. 启动前端

```bash
cd frontend
npm install
npm run dev
```

访问 `http://localhost:5173` 使用问答界面。

## 核心功能

### 文档解析与入库

- **PDF**：使用 `liteparse` 本地离线解析，无需云端服务
- **TXT**：UTF-8 编码直接读取
- **Excel**：预留接口，待接入

### RAG 检索引擎

按课程节次提供多个检索模式：

| 节次 | 模式 | 说明 |
|------|------|------|
| 第 6 节 | 纯向量检索 + LLM 重排 | 向量检索 top_k=6 → LLMRerank top_n=3 |
| 第 7 节 | BM25 + 向量混合检索 + LLM 重排 | QueryFusionRetriever 融合检索 → LLMRerank |
| 第 8 节 | V1 正式问答引擎 | 完整链路：解析 → FAISS 索引（增量）→ 混合检索 → 重排 → 查询 |
| 进阶 | ComposableGraph 四索引 | 向量 + 摘要 + 树形 + 关键词组合索引 |

### API 接口

| 端点 | 方法 | 功能 |
|------|------|------|
| `/` | GET | 健康检查 |
| `/upload` | POST | 上传 PDF/TXT 文件，自动解析入库 |
| `/chat` | POST | 智能问答，返回答案 + 参考来源文件列表 |

### 前端界面

- 文档上传区：选择 PDF/TXT 文件上传，实时反馈结果
- 智能问答区：输入问题，展示 LLM 回答及参考来源文件

## 测试语料集

项目在 `docs_upload/` 下预置了 5 组测试语料：

1. **三亚文旅** — 旅游攻略 + 餐饮价格表 + 景区详情
2. **Python 编程** — 基础语法 + 内置函数说明
3. **企业人事规章** — 员工管理制度 + 考勤福利细则
4. **LangChain & LlamaIndex** — 框架组件详解 + RAG 落地指南
5. **电商小家电** — 售后规则 + 产品参数表

## 注意事项

- `.env` 文件包含 API 密钥，请勿提交到版本控制
- 向量索引持久化在 `vector_store/` 目录，删除后会自动重建
- 上传新文档后查询引擎缓存会自动重置
