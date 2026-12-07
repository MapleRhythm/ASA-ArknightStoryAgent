"""OpenAI-compatible, inference-only bridge for the sealed Bonsai2 adapters.

Imports GPU libraries only when BonsaiEngine is created. Requests are serialized;
each generation starts with a fresh cache and retains the original decoder path.
"""
from __future__ import annotations

import hashlib
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
from pathlib import Path
import time
import uuid

SOURCE_HASHES = {
    "backend.py": "397cbfa82e943bee67ea513cf6516170ccfc7eec6a12c2723a2697369effbd82",
    "ptuning_v2_hybrid.py": "4b1f00288ac04704192efc7775796756b036376675591f308ec6c04c0e1a467b",
}
ASSISTANT_SUFFIX = "<|im_start|>assistant\n<think>\n\n</think>\n\n"


def render_messages(messages: list[dict], *, thinking_template: str | None = None,
                    reasoning_effort: str = "low") -> str:
    if not isinstance(messages, list) or not messages:
        raise ValueError("messages must be a nonempty list")
    output = []
    for message in messages:
        if not isinstance(message, dict) or message.get("role") not in ("system", "user", "assistant"):
            raise ValueError("Only system, user and assistant text messages are supported")
        text = message.get("content")
        if not isinstance(text, str):
            raise ValueError("Message content must be text")
        if any(token in text for token in ("<|im_start|>", "<|im_end|>", "<|endoftext|>")):
            raise ValueError("Reserved message delimiters are not allowed inside message text")
        output.append(f'<|im_start|>{message["role"]}\n{text}<|im_end|>\n')
    if thinking_template is not None:
        if reasoning_effort not in ("low", "medium", "xhigh"):
            raise ValueError("Unsupported reasoning effort")
        from jinja2 import Environment
        def fail(message):
            raise ValueError(message)
        prompt = Environment(autoescape=False).from_string(thinking_template).render(
            messages=messages, tools=None, enable_thinking=True,
            reasoning_effort=reasoning_effort, add_generation_prompt=True, raise_exception=fail)
        if not prompt.endswith("<|im_start|>assistant\n<think>\n"):
            raise ValueError("Official template did not open the expected thinking section")
        return prompt
    return "".join(output) + ASSISTANT_SUFFIX


def validate_request(payload: dict, model_name: str, *, thinking_mode: str = "disabled") -> tuple[list[dict], int]:
    if not isinstance(payload, dict):
        raise ValueError("JSON object required")
    if payload.get("model", model_name) != model_name:
        raise ValueError("Unknown model; see /v1/models")
    if payload.get("stream", False) is not False or payload.get("temperature", 0) != 0:
        raise ValueError("This verification bridge supports nonstreaming greedy generation only")
    if payload.get("n", 1) != 1 or payload.get("stop"):
        raise ValueError("Multiple completions and custom stop strings are unsupported")
    thinking = payload.get("thinking")
    if thinking is not None and (not isinstance(thinking, dict) or thinking.get("type") != thinking_mode):
        raise ValueError("Requested thinking mode differs from the configured server mode")
    budget = payload.get("max_tokens", 1024)
    if type(budget) is not int or not 1 <= budget <= 4096:
        raise ValueError("max_tokens must be an integer in 1..4096")
    messages = payload.get("messages")
    render_messages(messages)
    return messages, budget


def decode_final_output(tokenizer, output: list[int], thinking_close: int | None) -> tuple[str, int]:
    """Keep reasoning out of API content; an unclosed section is an invalid answer."""
    if thinking_close is None:
        return tokenizer.decode(output, skip_special_tokens=True), 0
    if thinking_close not in output:
        return "", len(output)
    count = output.index(thinking_close) + 1
    return tokenizer.decode(output[count:], skip_special_tokens=True), count


class BonsaiEngine:
    def __init__(self, source: Path, adapter: Path | None, arm: str, *,
                 memory_limit_gib: float = 20, min_free_gib: float = 22,
                 thinking_mode: str = "disabled", reasoning_effort: str = "low"):
        import sys
        if arm not in ("base", "input", "v2"):
            raise ValueError("arm must be base, input or v2")
        if (arm == "base") != (adapter is None):
            raise ValueError("Only the base arm omits an adapter")
        if thinking_mode not in ("disabled", "enabled") or reasoning_effort not in ("low", "medium", "xhigh"):
            raise ValueError("Unsupported thinking configuration")
        if thinking_mode == "enabled" and arm == "v2":
            raise ValueError("Thinking is not validated for the v2 prefix decoder")
        for filename, expected in SOURCE_HASHES.items():
            if hashlib.sha256((source / filename).read_bytes()).hexdigest() != expected:
                raise ValueError(f"Sealed source identity mismatch: {filename}")
        import torch
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is required for the packed-backbone bridge")
        free, total = torch.cuda.mem_get_info()
        if not 0 < memory_limit_gib < total / 2**30 or min_free_gib < memory_limit_gib:
            raise ValueError("Invalid GPU memory budget")
        if free < min_free_gib * 2**30:
            raise RuntimeError("Not enough free VRAM for the configured shared-GPU budget")
        torch.cuda.set_per_process_memory_fraction(memory_limit_gib * 2**30 / total)
        sys.path.insert(0, str(source.resolve()))
        from backend import PromptEncoder, load_backend
        from ptuning_v2_hybrid import DeepPrefix, PrefixController, architecture, greedy_generate
        from tokenizers import Tokenizer
        self.torch, self.arm = torch, arm
        self.thinking_mode, self.reasoning_effort = thinking_mode, reasoning_effort
        self.model_name = "asa-bonsai2-base" if arm == "base" else f"asa-bonsai2-{arm}-1117"
        self.tokenizer = Tokenizer.from_file(str(source / "official/tokenizer.json"))
        self.eos = [self.tokenizer.token_to_id(t) for t in ("<|im_end|>", "<|endoftext|>")]
        if self.eos != [248046, 248044]:
            raise ValueError("EOS identity differs from the historical model")
        self.thinking_template = None
        self.thinking_close = None
        if thinking_mode == "enabled":
            self.thinking_template = json.loads((source / "artifact/tokenizer_gguf.json").read_text(encoding="utf-8"))["tokenizer.chat_template"]
            self.thinking_close = self.tokenizer.token_to_id("</think>")
            if self.thinking_close is None:
                raise ValueError("Checkpoint has no thinking-close token")
        self.model, manifest = load_backend(source / "artifact", dtype=torch.bfloat16)
        self.control = None
        if arm == "base":
            self.adapter = None
            weight_name = None
        elif arm == "input":
            self.adapter = PromptEncoder.load(adapter)
            self.adapter.eval()
            weight_name = "prompt_encoder.safetensors"
        elif arm == "v2":
            self.adapter = DeepPrefix.load(adapter, architecture(self.model.config), manifest["source_sha256"])
            self.control = PrefixController(self.model, self.adapter)
            self.greedy_generate = greedy_generate
            weight_name = "deep_prefix.safetensors"
        self.prefix_tokens = self.adapter.length if self.adapter is not None else 0
        self.identity = dict(adapter_arm=arm,
            adapter_sha256=hashlib.sha256((adapter / weight_name).read_bytes()).hexdigest() if adapter is not None else None,
            manifest_sha256=hashlib.sha256((source / "artifact/manifest.json").read_bytes()).hexdigest(),
            thinking_mode=thinking_mode, reasoning_effort=reasoning_effort if self.thinking_template else None,
            thinking_template_sha256=hashlib.sha256(self.thinking_template.encode()).hexdigest() if self.thinking_template else None,
            memory_limit_gib=memory_limit_gib, training_performed=False)

    def complete(self, messages: list[dict], max_tokens: int) -> dict:
        prompt = render_messages(messages, thinking_template=self.thinking_template,
                                 reasoning_effort=self.reasoning_effort)
        token_ids = self.tokenizer.encode(prompt, add_special_tokens=False).ids
        if not token_ids or len(token_ids) + self.prefix_tokens + max_tokens > 32768:
            raise ValueError("Context budget exceeded; refusing to truncate evidence")
        torch = self.torch
        started = time.monotonic()
        torch.cuda.reset_peak_memory_stats()
        ids = torch.tensor([token_ids], device="cuda")
        with torch.no_grad():
            if self.arm in ("base", "input"):
                embedded = self.model.model.embed_tokens(ids)
                if self.adapter is not None:
                    embedded = self.adapter.inject(embedded)
                output = self.model.generate(inputs_embeds=embedded,
                    attention_mask=torch.ones(embedded.shape[:2], device="cuda", dtype=torch.long),
                    max_new_tokens=max_tokens, do_sample=False, use_cache=True,
                    eos_token_id=self.eos, pad_token_id=self.eos[0])[0].tolist()
            else:
                # The sealed generator selects prefill/decode phases for DeepPrefix.
                output = self.greedy_generate(self.model, self.adapter, self.control,
                                             ids, max_tokens, self.eos)
        reason = "stop" if output and output[-1] in self.eos else "length"
        content, reasoning_tokens = decode_final_output(self.tokenizer, output, self.thinking_close)
        return dict(content=content, token_ids=output,
                    finish_reason=reason, usage=dict(prompt_tokens=len(token_ids),
                        completion_tokens=len(output), total_tokens=len(token_ids) + len(output)),
                    asa=dict(**self.identity, prefix_tokens=self.prefix_tokens, reasoning_tokens=reasoning_tokens,
                        prompt_sha256=hashlib.sha256(prompt.encode()).hexdigest(),
                        elapsed_seconds=round(time.monotonic() - started, 3),
                        peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                        peak_reserved_bytes=torch.cuda.max_memory_reserved()))

    def close(self):
        if self.control is not None:
            self.control.close()


def handler_for(engine, activity: dict):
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
                return self.send_json(200, dict(status="ready", model=engine.model_name))
            if self.path == "/v1/models":
                return self.send_json(200, dict(object="list", data=[dict(id=engine.model_name, object="model")]))
            self.send_json(404, dict(error="Not found"))

        def do_POST(self):
            if self.path != "/v1/chat/completions":
                return self.send_json(404, dict(error="Not found"))
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if not 0 < length <= 1024 * 1024:
                    return self.send_json(413, dict(error="Invalid request size"))
                payload = json.loads(self.rfile.read(length))
                messages, budget = validate_request(payload, engine.model_name,
                    thinking_mode=getattr(engine, "thinking_mode", "disabled"))
                activity["calls"] += 1
                result = engine.complete(messages, budget)
                self.send_json(200, dict(id="asa-" + uuid.uuid4().hex, object="chat.completion",
                    created=int(time.time()), model=engine.model_name,
                    choices=[dict(index=0, message=dict(role="assistant", content=result["content"]),
                                  finish_reason=result["finish_reason"])],
                    usage=result["usage"], asa=result["asa"], token_ids=result["token_ids"]))
            except (ValueError, TypeError) as exc:
                self.send_json(400, dict(error=str(exc)))
            except Exception as exc:
                activity["fatal"] = True
                print(f"Bonsai generation failed: {type(exc).__name__}", flush=True)
                self.send_json(503, dict(error="Model generation failed; bridge is stopping"))
            finally:
                activity["last_request"] = time.monotonic()
    return Handler


def serve(engine, host="127.0.0.1", port=18766, *, max_requests=0, idle_timeout=0):
    activity = dict(calls=0, last_request=time.monotonic(), fatal=False)
    server = HTTPServer((host, port), handler_for(engine, activity))
    server.timeout = 1
    print(json.dumps(dict(event="ready", host=host, port=server.server_port, model=engine.model_name)), flush=True)
    try:
        while not activity["fatal"]:
            if max_requests and activity["calls"] >= max_requests:
                break
            if idle_timeout and time.monotonic() - activity["last_request"] >= idle_timeout:
                break
            server.handle_request()
    finally:
        server.server_close()
        engine.close()
