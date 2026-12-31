"""标准库 Web 问答界面（零第三方依赖）。

运行：
    $env:PYTHONIOENCODING='utf-8'
    python scripts/web/server.py
    # 浏览器打开 http://127.0.0.1:8765

页面通过 POST /api/ask 调用与 CLI / demo 完全相同的 RAGPipeline，
返回答案与引用来源；所有处理都在本机离线完成。
"""

from __future__ import annotations

import argparse
import json
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.answer import RAGPipeline
from src.chunker import STRATEGIES

HTML_PAGE = """<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>RAG 知识库问答演示</title>
<style>
  :root { color-scheme: light; }
  * { box-sizing: border-box; }
  body { margin: 0; font-family: "Microsoft YaHei", "PingFang SC", system-ui, sans-serif;
         background: #f4f6fb; color: #1f2430; }
  .wrap { max-width: 880px; margin: 0 auto; padding: 32px 20px 64px; }
  h1 { font-size: 26px; margin: 0 0 6px; }
  .sub { color: #5b6478; font-size: 14px; margin-bottom: 24px; }
  .card { background: #fff; border: 1px solid #e2e7f2; border-radius: 14px;
          padding: 20px; box-shadow: 0 6px 20px rgba(31, 36, 48, 0.06); margin-bottom: 18px; }
  textarea { width: 100%; min-height: 84px; resize: vertical; border: 1px solid #cdd5e6;
             border-radius: 10px; padding: 12px 14px; font-size: 15px; font-family: inherit; }
  textarea:focus { outline: 2px solid #86a8ff; border-color: transparent; }
  .row { display: flex; gap: 10px; align-items: center; margin-top: 12px; flex-wrap: wrap; }
  button { border: 0; border-radius: 9px; padding: 10px 20px; font-size: 15px; cursor: pointer;
           background: #3f6df0; color: #fff; }
  button:disabled { background: #9fb4f5; cursor: wait; }
  button.ghost { background: #eef2ff; color: #3150a8; }
  .examples { display: flex; gap: 8px; flex-wrap: wrap; margin-top: 12px; }
  .examples button { font-size: 13px; padding: 7px 12px; background: #f0f4ff; color: #3b4d78; }
  .answer-head { display: flex; justify-content: space-between; align-items: baseline; gap: 12px; }
  .answer-head h2 { font-size: 17px; margin: 0; }
  .meta { color: #8a93a8; font-size: 12px; }
  #answer { margin-top: 12px; line-height: 1.85; font-size: 15px; white-space: pre-wrap; }
  .sources { margin-top: 16px; border-top: 1px dashed #dfe5f1; padding-top: 12px; }
  .sources h3 { font-size: 14px; margin: 0 0 8px; color: #4a5468; }
  .source { font-size: 13px; color: #4a5468; margin: 5px 0; }
  .source b { color: #3150a8; }
  .error { color: #c0392b; }
</style>
</head>
<body>
<div class="wrap">
  <h1>RAG 知识库问答演示</h1>
  <div class="sub">离线检索增强生成 · BM25 + 向量混合检索 · RRF 融合 · 带引用溯源 · 8 篇大模型技术笔记</div>
  <div class="card">
    <textarea id="question" placeholder="输入你的问题，例如：KV Cache 为什么能加速自回归推理？"></textarea>
    <div class="row">
      <button id="ask">提问</button>
      <button id="clear" class="ghost">清空</button>
      <span class="meta" id="status"></span>
    </div>
    <div class="examples" id="examples"></div>
  </div>
  <div class="card" id="result" style="display:none">
    <div class="answer-head">
      <h2>回答</h2>
      <span class="meta" id="timing"></span>
    </div>
    <div id="answer"></div>
    <div class="sources" id="sources"></div>
  </div>
</div>
<script>
const EXAMPLES = [
  "KV Cache 为什么能加速自回归推理？",
  "LoRA 的低秩分解如何减少可训练参数量？",
  "BM25 和向量检索各自有什么优缺点？",
  "如何评测 RAG 系统的检索质量？",
  "什么是 ReAct 循环？"
];
const questionEl = document.getElementById("question");
const askBtn = document.getElementById("ask");
const clearBtn = document.getElementById("clear");
const statusEl = document.getElementById("status");
const resultEl = document.getElementById("result");
const answerEl = document.getElementById("answer");
const sourcesEl = document.getElementById("sources");
const timingEl = document.getElementById("timing");

function renderExamples() {
  const box = document.getElementById("examples");
  EXAMPLES.forEach((text) => {
    const btn = document.createElement("button");
    btn.textContent = text;
    btn.onclick = () => { questionEl.value = text; askQuestion(); };
    box.appendChild(btn);
  });
}

async function askQuestion() {
  const question = questionEl.value.trim();
  if (!question) { statusEl.textContent = "请先输入问题"; return; }
  askBtn.disabled = true;
  statusEl.textContent = "检索与生成中 ...";
  resultEl.style.display = "none";
  try {
    const response = await fetch("/api/ask", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question })
    });
    const data = await response.json();
    if (!response.ok) { throw new Error(data.error || ("HTTP " + response.status)); }
    answerEl.textContent = data.answer;
    timingEl.textContent = "检索 " + data.timings.retrieval_ms.toFixed(1) + " ms · 生成 " +
      data.timings.generation_ms.toFixed(1) + " ms";
    sourcesEl.innerHTML = "<h3>引用来源</h3>";
    if (!data.citations.length) {
      sourcesEl.innerHTML += "<div class='source'>（无引用，可能是资料不足的拒答）</div>";
    }
    data.citations.forEach((citation) => {
      const div = document.createElement("div");
      div.className = "source";
      div.textContent = "[" + citation.index + "] 《" + citation.title + "》 / " +
        (citation.section || "无章节") + "（doc_id=" + citation.doc_id + "）";
      sourcesEl.appendChild(div);
    });
    resultEl.style.display = "block";
    statusEl.textContent = "";
  } catch (error) {
    statusEl.textContent = "请求失败：" + error.message;
  } finally {
    askBtn.disabled = false;
  }
}

askBtn.onclick = askQuestion;
clearBtn.onclick = () => { questionEl.value = ""; statusEl.textContent = ""; resultEl.style.display = "none"; };
questionEl.addEventListener("keydown", (event) => {
  if (event.key === "Enter" && (event.ctrlKey || event.metaKey)) { askQuestion(); }
});
renderExamples();
</script>
</body>
</html>
"""


class RAGRequestHandler(BaseHTTPRequestHandler):
    pipeline: RAGPipeline = None  # type: ignore[assignment]

    def log_message(self, format_string, *args):  # noqa: A003
        print("[web] " + format_string % args, flush=True)

    def _send(self, status: int, body: bytes, content_type: str = "application/json; charset=utf-8") -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _send_json(self, status: int, payload: dict) -> None:
        self._send(status, json.dumps(payload, ensure_ascii=False).encode("utf-8"))

    def do_GET(self) -> None:  # noqa: N802
        if self.path in ("/", "/index.html"):
            self._send(200, HTML_PAGE.encode("utf-8"), "text/html; charset=utf-8")
        else:
            self._send_json(404, {"error": "not found"})

    def do_POST(self) -> None:  # noqa: N802
        if self.path != "/api/ask":
            self._send_json(404, {"error": "not found"})
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            payload = json.loads(self.rfile.read(length).decode("utf-8"))
        except (ValueError, json.JSONDecodeError):
            self._send_json(400, {"error": "请求体不是合法 JSON"})
            return
        question = str(payload.get("question", "")).strip()
        if not question:
            self._send_json(400, {"error": "question 不能为空"})
            return
        try:
            answer = self.pipeline.answer(question)
        except Exception as error:  # noqa: BLE001
            self._send_json(500, {"error": "服务端错误: {}".format(error)})
            return
        self._send_json(
            200,
            {
                "question": question,
                "answer": answer.answer,
                "citations": [citation.to_dict() for citation in answer.citations],
                "timings": {
                    "retrieval_ms": round(answer.retrieval_ms, 3),
                    "generation_ms": round(answer.generation_ms, 3),
                    "total_ms": round(answer.total_ms, 3),
                },
                "provider": answer.provider,
            },
        )


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="RAG 知识库问答 Web 演示（标准库实现）")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--strategy", default="heading_aware", choices=list(STRATEGIES))
    parser.add_argument(
        "--llm",
        default="mock",
        choices=["mock", "openai"],
        help="生成器：mock=离线抽取式（默认）；openai=OpenAI 兼容接口（需环境变量配置）",
    )
    args = parser.parse_args(argv)

    print("正在构建知识库索引 ...", flush=True)
    pipeline = RAGPipeline.build(corpus_dir=ROOT / "data" / "corpus", strategy=args.strategy)
    if args.llm == "openai":
        from src.llm import get_llm

        try:
            pipeline.llm = get_llm("openai")
            print("已接入真实 LLM：{}".format(pipeline.llm.provider_name))
        except RuntimeError as error:
            print("真实 LLM 不可用（{}），已回退离线 MockLLM。".format(error))
    RAGRequestHandler.pipeline = pipeline
    server = ThreadingHTTPServer((args.host, args.port), RAGRequestHandler)
    print(
        "服务已启动：http://{}:{}  （{} 个块，Ctrl+C 停止）".format(args.host, args.port, len(pipeline.chunks)),
        flush=True,
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n正在停止服务 ...")
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
