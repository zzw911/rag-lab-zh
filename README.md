# RAG Lab ZH · 中文检索实验室

同一个问题，换一种分块方式，答案会更好吗？用 8 篇中文技术笔记和 42 道标注题，在 CPU 上比较三种分块策略、四种检索配置。安装依赖后，默认流程离线运行，无需模型下载或 API Key。

**[评测报告](results/eval_report.md) · [问答示例](results/sample_answers.md) · [逐题数据](results/metrics.json) · [评测集](data/eval/qa.jsonl)**

## 找对了文章，为什么还会答偏？

给原来的 42 道题补上章节标注后，重排让首条文档命中达到 42/42，但只有 36/42 的首条结果选对了章节。运行 `python scripts/eval_sections.py`，可以查看每道题在重排前后的目标章节位置。

[案例分析与复现命令](docs/section-retrieval.md) · [逐题排名](results/sections.md) · [章节标注](data/eval/sections.json)

## 试一次问答

在仓库根目录用 Python 运行，建议使用独立的虚拟环境。本次验证环境为 Windows、Python 3.14、NumPy 2.4.6。

```bash
python -m pip install -r requirements.txt
python scripts/ask.py --show-retrieval "LoRA 的低秩分解如何减少可训练参数？"
```

第一条引用指向[《LoRA 与 PEFT 参数高效微调》](data/corpus/04_lora_peft.md)的第二节。原始更新矩阵有 d × k 个参数，分解后的两块矩阵共有 r × (d + k) 个参数。用 `--show-retrieval` 可以检查每个候选段落的来源和排名。

也可以运行 `python scripts/web/server.py`，在本机打开 [问答页](http://127.0.0.1:8765)，按 Ctrl+C 停止服务。

## 分块实验

保持检索和回答方式相同，只改变分块方式。每列分母均为 42 道题。

| 分块方式 | 文本块数 | 首条命中相关文档 | 回答覆盖全部标注关键词 |
| --- | ---: | ---: | ---: |
| 固定长度，保留重叠 | 81 | 41/42 | **25/42** |
| 按标题分块 | 58 | **42/42** | 23/42 |
| 按句子打包 | 61 | 41/42 | 22/42 |

按标题切分时，检索多命中了一题，但比固定长度少了两题覆盖全部关键词。可以从一个反例看出两种指标为什么会分开。

```bash
python scripts/ask.py --show-retrieval "KV Cache 为什么能加速推理？"
```

本次运行排在第一位的是[《KV Cache 与推理优化》](data/corpus/03_kv_cache_inference.md)第八节，回答讲的是投机解码。真正解释历史 K、V 复用机制的第二节只排到第四。文档选对了，选出的段落却没回答问题。试着加上 `--no-rerank`，比较两次输出的章节顺序。

## 复现实验

```bash
python -m pytest -q
python scripts/demo.py
```

演示会重建索引并覆盖 `results/` 下的报告、图表、示例和逐题数据。替换语料时，将 Markdown 放入 [data/corpus](data/corpus)，同步更新评测集中的问题、参考文档 ID、关键词和参考答案。

1. [分块](src/chunker.py)保留原文档 ID、章节和偏移量。
2. [检索](src/retriever.py)分别用 BM25 和字符 TF-IDF + LSA 排序，再用 RRF 融合两路排名。
3. [重排](src/rerank.py)利用标题、词项覆盖等信号调整顺序。[回答模块](src/answer.py)校验引用编号，默认从候选段落抽取句子。
4. [评测](src/eval.py)分别记录文档排名、引用和答案关键词，便于检查失败发生在哪一步。

## 评测边界

- 报告中的 Recall@1 统计第一篇文档是否命中任一标注文档。它无法判断段落是否相关。关键词匹配也可能漏掉同义表达。
- 默认生成器是抽取式 MockLLM。结果只描述这组小样本上的表现，不能据此推断真实大模型的回答准确率或幻觉率。
- 可选的 `--llm openai` 会向所配置的兼容服务发送问题和检索上下文。只对允许外发的内容使用。需显式设置 `RAG_LLM_BASE_URL`、`RAG_LLM_MODEL`、`RAG_LLM_API_KEY`。独立的向量接口使用 `RAG_EMBEDDING_` 前缀，默认评测不调用远程服务。
