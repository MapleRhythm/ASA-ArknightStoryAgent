#!/usr/bin/env python3
"""Run the candidate narrative agent with CPU hybrid retrieval and an HTTP model."""
from __future__ import annotations

import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import sys
import threading
from urllib.parse import urlparse

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from asa_arknight_story_agent.narrative_agent import (  # noqa: E402
    DecisionError, Evidence, EvidenceError, NarrativeAgent,
)
from asa_arknight_story_agent.narrative_client import ModelError, NarrativeClient  # noqa: E402


def hybrid_search(index_dir: Path, embedding_model: Path):
    from asa_arknight_story_agent.config import QueryConfig
    from asa_arknight_story_agent.retrieval.hybrid import ArknightsHybridRetriever
    retriever = ArknightsHybridRetriever.from_paths(
        embedding_model_path=embedding_model, device="cpu", reranker_model_path=None,
        documents_path=index_dir / "documents.jsonl", faiss_index_path=index_dir / "faiss.index",
        bm25_tokens_path=index_dir / "bm25_tokens.pkl", minirag_index_path=None)
    config = QueryConfig(minirag_weight=0, minirag_mode_weights={}, enable_neighbor_expansion=False)

    def search(query, top_k):
        # Use BM25/dense RRF directly; the new policy is model-directed.
        hits = retriever.search_pre_rerank(query, config=config)
        output = []
        for hit in hits[:top_k]:
            doc = hit["document"]
            title = " / ".join(str(doc.get(k) or "") for k in ("activity_name", "story_name", "stage_code"))
            output.append(Evidence(str(doc["id"]), doc.get("clean_text") or doc.get("text") or "", title))
        return output
    return search


def handler_for(agent, model_name):
    lock = threading.Lock()

    class Handler(BaseHTTPRequestHandler):
        def send_json(self, status, value):
            data = json.dumps(value, ensure_ascii=False).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            if self.path == "/health":
                return self.send_json(200, dict(status="ready", model=model_name, retrieval="cpu_bm25_dense"))
            if self.path != "/":
                return self.send_json(404, dict(error="Not found"))
            data = (ROOT / "web/narrative.html").read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_POST(self):
            if self.path != "/api/ask":
                return self.send_json(404, dict(error="Not found"))
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if length < 1 or length > 65536:
                    return self.send_json(413, dict(error="问题或对话过长，请缩短后重试。"))
                payload = json.loads(self.rfile.read(length))
                if not isinstance(payload, dict) or not isinstance(payload.get("question"), str):
                    raise ValueError("请提供 question 字符串。")
                history = payload.get("history", [])
                if not isinstance(history, list) or any(not isinstance(x, dict)
                    or x.get("role") not in ("user", "assistant") or not isinstance(x.get("content"), str)
                    for x in history):
                    raise ValueError("对话格式不正确。")
                with lock:
                    result = agent.ask(payload["question"], history=history)
                self.send_json(200, result)
            except (DecisionError, EvidenceError) as exc:
                print(f"Evidence validation failed: {type(exc).__name__}", file=sys.stderr, flush=True)
                self.send_json(502, dict(error="本次证据或引文核验未完成，请稍后重试。"))
            except (ValueError, TypeError) as exc:
                self.send_json(400, dict(error=str(exc)))
            except ModelError as exc:
                # ModelError deliberately contains no keys, headers or provider response bodies.
                reason = getattr(exc.__context__, "reason", None)
                print(f"Model request failed: {exc}; transport={reason}", file=sys.stderr, flush=True)
                self.send_json(502, dict(error="模型服务未完成请求，请稍后重试。"))
            except Exception as exc:
                print(f"Narrative request failed: {type(exc).__name__}", file=sys.stderr, flush=True)
                self.send_json(502, dict(error="本次证据核验未完成，请稍后重试。"))
    return Handler


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index-dir", type=Path, required=True)
    parser.add_argument("--embedding-model", type=Path, required=True)
    parser.add_argument("--endpoint", default=os.environ.get("ASA_MODEL_ENDPOINT"))
    parser.add_argument("--model", default=os.environ.get("ASA_MODEL_NAME"))
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--max-retrieval-rounds", type=int, default=2)
    parser.add_argument("--reader-policy", choices=['premise-review','source-plan'], default='premise-review')
    parser.add_argument("--no-thinking-option", action="store_true",
                        help="Omit vendor-specific thinking option, e.g. for llama.cpp")
    args = parser.parse_args()
    if not args.endpoint or not args.model:
        parser.error("Set --endpoint and --model, or ASA_MODEL_ENDPOINT and ASA_MODEL_NAME")
    endpoint = urlparse(args.endpoint)
    if endpoint.scheme not in ("http", "https") or not endpoint.netloc or endpoint.username or endpoint.password:
        parser.error("Model endpoint must be an HTTP(S) URL without embedded credentials")
    client = NarrativeClient(args.endpoint, args.model,
        os.environ.get("ASA_MODEL_API_KEY", os.environ.get("BIGMODEL_API_KEY", "")),
        thinking=None if args.no_thinking_option else False)
    search = hybrid_search(args.index_dir, args.embedding_model)
    if args.reader_policy=='source-plan':
        from asa_arknight_story_agent.source_plan_reader import SourcePlanReader
        planner=NarrativeClient(args.endpoint,args.model,
            os.environ.get("ASA_MODEL_API_KEY",os.environ.get("BIGMODEL_API_KEY","")),
            max_tokens=4096,thinking=None if args.no_thinking_option else False)
        agent=SourcePlanReader(planner,client,search)
    else:
        agent = NarrativeAgent(client, search, max_retrieval_rounds=args.max_retrieval_rounds)
    server = ThreadingHTTPServer((args.host, args.port), handler_for(agent, args.model))
    print(f"ASA narrative candidate ready: http://{args.host}:{server.server_port}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
