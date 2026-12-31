# 示例问答（带引用溯源）

> 由默认策略（标题感知）离线运行生成；引用编号对应检索资料顺序。

## 示例 1

**问题**：Transformer 相比 RNN 在训练效率上的主要优势是什么？

**系统答案**：RNN/LSTM 按时间步串行计算，无法并行，长序列训练慢。[1]为什么用点积注意力：可写成矩阵乘法高度并行，GPU 上效率高，缩放后效果与加性注意力相当。[3]

**引用来源**：

- [1] 《Transformer 与自注意力》 / 一、从 RNN 到 Transformer（doc_id=01_transformer_attention）
- [3] 《Transformer 与自注意力》 / 七、高频追问（doc_id=01_transformer_attention）

**标准答案**：用自注意力替代循环结构，可以并行处理整条序列，训练更快。

**关键词命中**：2/3（并行、循环、序列）

**引用是否正确**：是（标准文档：01_transformer_attention）

## 示例 2

**问题**：KV Cache 为什么能加速自回归推理？

**系统答案**：验证阶段保持与大模型采样分布一致，输出质量不变，可带来 2 到 3 倍加速。[2]草稿模型与目标模型 tokenizer 必须一致，接受率越高加速越明显。[2]自回归解码时历史 token 的 K、V 不变，只有新 token 需要计算，因此可缓存复用。[3]没有 KV Cache 时每生成一个 token 都要重算整条序列注意力，计算量随长度平方增长。[3]

**引用来源**：

- [2] 《KV Cache 与推理优化》 / 八、投机解码与组合优化（doc_id=03_kv_cache_inference）
- [3] 《KV Cache 与推理优化》 / 二、KV Cache 原理（doc_id=03_kv_cache_inference）

**标准答案**：历史 token 的 K、V 不变，缓存后复用，避免每步重算整条序列。

**关键词命中**：3/3（K、V、复用、重算）

**引用是否正确**：是（标准文档：03_kv_cache_inference）

## 示例 3

**问题**：RAG 的离线阶段和在线阶段分别包含哪些步骤？

**系统答案**：离线：文档解析 → 分块（chunking）→ 向量化（embedding）→ 建立索引。[1]

**引用来源**：

- [1] 《RAG 原理与工程实践》 / 二、RAG 完整链路（doc_id=05_rag_fundamentals）

**标准答案**：离线：文档解析、分块、向量化、建索引；在线：检索、重排、拼上下文、生成、引用校验。

**关键词命中**：2/4（分块、向量化、重排、引用）

**引用是否正确**：是（标准文档：05_rag_fundamentals）

## 示例 4

**问题**：什么是 ReAct 循环？

**系统答案**：ReAct 是 Reasoning and Acting 的缩写，交替输出思考（Thought）、行动（Action）与观察（Observation）。[1]典型循环：分析状态并思考下一步 → 选择工具与参数 → 环境执行返回观察 → 继续思考。[1]

**引用来源**：

- [1] 《Agent 与工具调用》 / 二、ReAct 循环（doc_id=06_agent_tool_calling）

**标准答案**：交替输出思考 Thought、行动 Action 与观察 Observation，结合推理与行动直至给出最终答案。

**关键词命中**：3/3（Thought、Action、Observation）

**引用是否正确**：是（标准文档：06_agent_tool_calling）

## 示例 5

**问题**：线性量化的公式是什么？

**系统答案**：线性量化：q = round(x / scale) + zero_point，反量化 x ≈ (q - zero_point) × scale。[1]

**引用来源**：

- [1] 《量化基础与低比特推理》 / 二、量化的基本数学（doc_id=08_quantization）

**标准答案**：q = round(x / scale) + zero_point，反量化 x ≈ (q - zero_point) × scale。

**关键词命中**：3/3（scale、zero_point、round）

**引用是否正确**：是（标准文档：08_quantization）
