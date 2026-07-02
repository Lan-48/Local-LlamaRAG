"""
RAG 内核：FAISS 向量索引 + BM25 混合检索 + LLM 重排
（ComposableGraph 四索引保留作进阶参考，V1 主链路不用它）
"""
import logging
import os
import nest_asyncio

import faiss
import nest_asyncio
from dotenv import load_dotenv
from llama_index.core import (
    ComposableGraph,
    KeywordTableIndex,
    Settings,
    StorageContext,
    SummaryIndex,
    TreeIndex,
    VectorStoreIndex,
    load_index_from_storage,
)
from llama_index.core.base.llms.types import LLMMetadata
from llama_index.core.postprocessor import LLMRerank
from llama_index.core.query_engine import RetrieverQueryEngine
from llama_index.core.retrievers import QueryFusionRetriever
from llama_index.embeddings.openai import OpenAIEmbedding
from llama_index.llms.openai import OpenAI
from llama_index.retrievers.bm25 import BM25Retriever
from llama_index.vector_stores.faiss import FaissVectorStore

from .doc_parser import parse_all_dir

load_dotenv()

logging.basicConfig(level=logging.WARNING)
for name in ("httpx", "openai", "llama_index"):
    logging.getLogger(name).setLevel(logging.WARNING)


class DashScopeOpenAI(OpenAI):
    """通义兼容接口：绕过 OpenAI 模型表校验，API 仍用 qwen-turbo。"""

    @property
    def metadata(self) -> LLMMetadata:
        return LLMMetadata(
            context_window=131072,
            num_output=self.max_tokens or -1,
            is_chat_model=True,
            is_function_calling_model=False,
            model_name=self.model,
        )

    @property
    def _tokenizer(self):
        return None


OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
OPENAI_API_BASE = os.getenv("OPENAI_API_BASE")

Settings.llm = DashScopeOpenAI(
    model="qwen-turbo",
    api_key=OPENAI_API_KEY,
    api_base=OPENAI_API_BASE,
    temperature=0,
)

Settings.embed_model = OpenAIEmbedding(
    model="text-embedding-ada-002",
    model_name="text-embedding-v3",
    api_key=OPENAI_API_KEY,
    api_base=OPENAI_API_BASE,
    embed_batch_size=10,  # 通义 embedding 限制：单次请求最多 10 条文本
)

VECTOR_STORE_DIR = "./vector_store"
# V1 默认参数（以后 FastAPI / 前端 可改成从配置读取）
DEFAULT_DOCS_DIR = "./docs_upload"
DEFAULT_SIMILARITY_TOP_K = 6   # 混合检索先捞几条
DEFAULT_RERANK_TOP_N = 3       # 重排后留几条给 LLM

INDEX_SUMMARIES = [
    "向量索引：细节检索，如美食、产品参数、具体条款",
    "摘要索引：全文概括、总结类问题",
    "树形索引：跨文档、跨章节归纳梳理",
    "关键词索引：专有名词、时间、术语精准匹配",
]


def _get_indexed_file_paths(vec_index: VectorStoreIndex) -> set[str]:
    """从 docstore 读取已入库文档的 file_path，用于增量去重。"""
    paths: set[str] = set()
    for node in vec_index.docstore.docs.values():
        if node.metadata and node.metadata.get("file_path"):
            paths.add(node.metadata["file_path"])
    return paths


def build_or_load_vector_index(doc_list):
    """
    1. 本地有索引 → 加载 FAISS + docstore，仅增量插入新文档
    2. 本地无索引 → 全量构建并持久化
    """
    os.makedirs(VECTOR_STORE_DIR, exist_ok=True)
    index_marker = os.path.join(VECTOR_STORE_DIR, "index_store.json")

    if os.path.exists(index_marker):
        print("【加载本地向量索引，跳过已入库文档】")
        faiss_store = FaissVectorStore.from_persist_dir(VECTOR_STORE_DIR)
        storage_context = StorageContext.from_defaults(
            vector_store=faiss_store,
            persist_dir=VECTOR_STORE_DIR,
        )
        vec_index = load_index_from_storage(storage_context)

        indexed_paths = _get_indexed_file_paths(vec_index)
        new_docs = [
            doc for doc in doc_list
            if doc.metadata.get("file_path") not in indexed_paths
        ]
        if new_docs:
            print(f"【增量插入 {len(new_docs)} 份新文档】")
            # insert() 官方签名是 insert(document: Document)，一次插一份，不能传 list
            for doc in new_docs:
                vec_index.insert(doc)
            vec_index.storage_context.persist(persist_dir=VECTOR_STORE_DIR)
        else:
            print("【无新文档，复用已有向量索引】")
    else:
        print("【首次构建向量库，全文档向量化落地】")
        embed_dim = 1024  # 通义 text-embedding-v3
        faiss_raw = faiss.IndexFlatL2(embed_dim)
        faiss_store = FaissVectorStore(faiss_index=faiss_raw)
        storage_context = StorageContext.from_defaults(vector_store=faiss_store)
        vec_index = VectorStoreIndex.from_documents(
            doc_list, storage_context=storage_context
        )
        vec_index.storage_context.persist(persist_dir=VECTOR_STORE_DIR)

    return vec_index


def lesson_rerank_demo():
    """
    第 6 节：纯向量检索 + LLM 重排。
    retriever → LLMRerank → RetrieverQueryEngine
    """
    doc_list = parse_all_dir("./docs_upload")
    if not doc_list:
        raise ValueError("docs_upload 目录为空")

    vector_index = build_or_load_vector_index(doc_list)
    query = "三亚有什么特色美食？"

    retriever = vector_index.as_retriever(similarity_top_k=6)
    raw_nodes = retriever.retrieve(query)

    print(f"\n=== 重排前：检索到 {len(raw_nodes)} 条 ===")
    for i, n in enumerate(raw_nodes, start=1):
        preview = n.node.text[:80].replace("\n", " ")
        print(f"  [{i}] distance={n.score:.4f} | {preview}...")

    reranker = LLMRerank(top_n=3)
    reranked_nodes = reranker.postprocess_nodes(raw_nodes, query_str=query)

    print(f"\n=== 重排后：保留 {len(reranked_nodes)} 条 ===")
    for i, n in enumerate(reranked_nodes, start=1):
        preview = n.node.text[:80].replace("\n", " ")
        print(f"  [{i}] relevance={n.score:.1f} | {preview}...")

    query_engine = RetrieverQueryEngine(
        retriever=retriever,
        node_postprocessors=[reranker],
    )
    print("\n=== 最终答案 ===")
    print(query_engine.query(query))


def lesson_hybrid_demo():
    """
    第 7 节：BM25 + 向量混合检索 + LLM 重排。
    QueryFusionRetriever → LLMRerank → RetrieverQueryEngine
    """
    nest_asyncio.apply()

    doc_list = parse_all_dir("./docs_upload")
    if not doc_list:
        raise ValueError("docs_upload 目录为空")

    vector_index = build_or_load_vector_index(doc_list)

    vector_retriever = vector_index.as_retriever(similarity_top_k=6)
    bm25_retriever = BM25Retriever.from_defaults(
        docstore=vector_index.docstore,
        similarity_top_k=6,
        skip_stemming=True,  # 中文文档跳过英文词干
    )
    hybrid_retriever = QueryFusionRetriever(
        [vector_retriever, bm25_retriever],
        num_queries=1,
        use_async=True,
        similarity_top_k=6,
    )

    test_query = "LangChain什么时候开源？"
    vec_nodes = vector_retriever.retrieve(test_query)
    bm25_nodes = bm25_retriever.retrieve(test_query)
    hybrid_nodes = hybrid_retriever.retrieve(test_query)

    print(f"\n=== 对比检索：{test_query} ===")
    print(f"纯向量：{len(vec_nodes)} 条 | 第1条: {vec_nodes[0].node.text[:50]}...")
    print(f"纯BM25：{len(bm25_nodes)} 条 | 第1条: {bm25_nodes[0].node.text[:50]}...")
    print(f"混合后：{len(hybrid_nodes)} 条 | 第1条: {hybrid_nodes[0].node.text[:50]}...")

    reranker = LLMRerank(top_n=3)
    query_engine = RetrieverQueryEngine(
        retriever=hybrid_retriever,
        node_postprocessors=[reranker],
    )

    for q in ["三亚有什么特色美食？", "LangChain什么时候开源？"]:
        print(f"\n=== 问题：{q} ===")
        print(query_engine.query(q))

def build_query_engine(
    docs_dir: str = DEFAULT_DOCS_DIR,
    similarity_top_k: int = DEFAULT_SIMILARITY_TOP_K,
    rerank_top_n: int = DEFAULT_RERANK_TOP_N,
): 
    """
    V1 正式问答引擎（第 8 节封装入口）。
    内部链路：
    解析文档 → FAISS 向量索引（含增量）
        → 向量 + BM25 混合检索（QueryFusionRetriever）
        → LLM 重排（LLMRerank）
        → RetrieverQueryEngine
    返回值：query_engine，对外只调用 .query("问题") 即可。
    官方文档：https://developers.llamaindex.ai/python/framework/understanding/rag/querying/
    """

    # Hybrid 示例要求：异步融合前 apply 一次
    nest_asyncio.apply()

    # ① 解析 + 入库（复用已有函数）
    doc_list = parse_all_dir(docs_dir)
    if not doc_list:
        raise ValueError(f"目录为空：{docs_dir}")

    vector_index = build_or_load_vector_index(doc_list)

    # ② 向量检索器（语义）
    vector_retriever = vector_index.as_retriever(
        similarity_top_k = similarity_top_k,
    )

    # ③ BM25 检索器（关键词），复用 docstore 里已切好的片段
    bm25_retriever = BM25Retriever.from_defaults(
        docstore=vector_index.docstore,
        similarity_top_k = similarity_top_k,
        skip_stemming=True 
    )

    # ④ 混合检索器：合并向量 + BM25 结果
    hybrid_retriever = QueryFusionRetriever(
        [vector_retriever, bm25_retriever],
        num_queries=1,
        use_async=True,
        similarity_top_k=similarity_top_k,
    )

    # ⑤ 重排器：从召回结果里挑最相关的 top_n 条
    reranker = LLMRerank(top_n=rerank_top_n)

    # ⑥ 组装完整问答引擎并返回
    query_engine = RetrieverQueryEngine(
        retriever=hybrid_retriever,
        node_postprocessors=[reranker],
    )

    print("[引擎] 混合检索 + 重排 就绪")
    return query_engine



def build_composite_graph():
    """进阶：四类索引 + ComposableGraph（V1 主链路不用）。"""
    doc_list = parse_all_dir("./docs_upload")
    if not doc_list:
        raise ValueError("没有可用文档，请检查 docs_upload 目录")

    vector_index = build_or_load_vector_index(doc_list)
    summary_index = SummaryIndex.from_documents(doc_list)
    tree_index = TreeIndex.from_documents(doc_list)
    keyword_index = KeywordTableIndex.from_documents(doc_list)

    graph = ComposableGraph.from_indices(
        SummaryIndex,
        index_summaries=INDEX_SUMMARIES,
        children_indices=[vector_index, summary_index, tree_index, keyword_index],
    )

    print("[索引] 构建完成")
    return graph.as_query_engine()


if __name__ == "__main__":
    # 改这里切换练习：lesson_rerank_demo / lesson_hybrid_demo / build_composite_graph
    # lesson_hybrid_demo()
    
    engine = build_query_engine()

    question = [
        "三亚有什么特色美食？",
        "LangChain什么时候开源？",
    ]

    for q in question:
        print(f"\n=== 问题：{q} ===")
        print(engine.query(q))