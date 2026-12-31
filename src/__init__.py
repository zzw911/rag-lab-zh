"""可评测的 RAG 知识库问答系统（离线可运行）。

模块概览：
- loader    文档加载与 Markdown 结构解析
- chunker   三种分块策略
- embedding 字符 n-gram TF-IDF + 可选 LSA 降维
- index     纯 numpy 向量索引（余弦相似度）
- retriever BM25 / 向量 / RRF 混合检索
- rerank    轻量启发式重排
- prompt    提示词与上下文拼装
- llm       MockLLM 与 OpenAI 兼容接口
- answer    RAG 主流程与引用校验
- eval      检索与生成指标
"""

__version__ = "0.1.0"
