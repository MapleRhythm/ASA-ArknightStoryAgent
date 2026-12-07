"""Full-evidence generation with the frozen packed backbone and an optional input adapter."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
import time


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--adapter", type=Path)
    parser.add_argument("--low-rank-adapter", type=Path)
    parser.add_argument("--indices", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--max-tokens", type=int, default=1024)
    parser.add_argument("--memory-limit-gib", type=float, default=20)
    parser.add_argument("--min-free-gib", type=float, default=22)
    parser.add_argument("--thinking-output", action="store_true", help="Require the thinking-close token and parse only the final answer")
    parser.add_argument("--thinking-token-budget", type=int, default=0,
                        help="Bound reasoning separately, then re-read the complete prompt plus reasoning and emit a final answer")
    args = parser.parse_args()
    if args.thinking_token_budget < 0 or (args.thinking_token_budget and not args.thinking_output):
        parser.error("A nonnegative thinking budget requires --thinking-output")
    rows = [json.loads(line) for line in args.data.read_text(encoding="utf-8").splitlines() if line.strip()]
    indices = [int(value) for value in args.indices.split(",")]
    if len(set(indices)) != len(indices) or any(index < 1 or index > len(rows) for index in indices):
        parser.error("Invalid indices")
    args.out.mkdir(parents=True, exist_ok=False)
    plan = dict(
        started_utc=datetime.now(timezone.utc).isoformat(), data_sha256=sha(args.data),
        source=str(args.source), adapter=str(args.adapter) if args.adapter else None,
        indices=indices, max_tokens=args.max_tokens, no_input_truncation=True,
        script_sha256=sha(Path(__file__)), training_performed=False,
        manifest_sha256=sha(args.source / "artifact/manifest.json"),
        adapter_sha256=sha(args.adapter / "prompt_encoder.safetensors") if args.adapter else None,
        low_rank_adapter_sha256=sha(args.low_rank_adapter / "low_rank.safetensors") if args.low_rank_adapter else None,
        thinking_output=args.thinking_output,
        thinking_token_budget=args.thinking_token_budget,
    )
    (args.out / "plan.json").write_text(json.dumps(plan, indent=2), encoding="utf-8")
    import torch
    free, total = torch.cuda.mem_get_info()
    if args.min_free_gib < args.memory_limit_gib or args.memory_limit_gib <= 0:
        raise ValueError("Invalid process/free GPU memory budget")
    if free < args.min_free_gib * 2**30:
        raise RuntimeError("Insufficient free VRAM before loading")
    torch.cuda.set_per_process_memory_fraction(args.memory_limit_gib * 2**30 / total)
    sys.path.insert(0, str(args.source.resolve()))
    from backend import PromptEncoder, load_backend
    from tokenizers import Tokenizer
    tokenizer = Tokenizer.from_file(str(args.source / "official/tokenizer.json"))
    model, manifest = load_backend(args.source / "artifact", dtype=torch.bfloat16)
    model.eval()
    adapter = PromptEncoder.load(args.adapter) if args.adapter else None
    if adapter is not None:
        adapter.eval()
    if args.low_rank_adapter:
        if adapter is None:
            raise ValueError("The low-rank checkpoint requires its frozen input adapter")
        import low_rank_adapter
        low_rank_adapter.load(model, args.low_rank_adapter,
                              expected_source=manifest["source_sha256"],
                              expected_input_adapter=plan["adapter_sha256"])
        model.eval()
    eos = [tokenizer.token_to_id(token) for token in ("<|im_end|>", "<|endoftext|>")]
    if any(value is None for value in eos):
        raise RuntimeError("Missing EOS tokens")
    thinking_close = tokenizer.token_to_id("</think>") if args.thinking_output else None
    if args.thinking_output and thinking_close is None:
        raise RuntimeError("Missing thinking-close token")
    generated_rows = []
    with (args.out / "generated.jsonl").open("x", encoding="utf-8") as stream:
        for index in indices:
            row = rows[index - 1]
            if row.get("truncated"):
                raise ValueError("Refusing a pre-truncated example")
            if args.thinking_output and not row["prompt"].endswith("<|im_start|>assistant\n<think>\n"):
                raise ValueError("Thinking parser requires the declared open-thinking prompt")
            ids = tokenizer.encode(row["prompt"], add_special_tokens=False).ids
            prefix_length = adapter.length if adapter is not None else 0
            if len(ids) + prefix_length + args.max_tokens + args.thinking_token_budget + 8 > 32768:
                raise ValueError("Context budget exceeded")
            torch.cuda.reset_peak_memory_stats()
            started = time.monotonic()
            reasoning_output, injected_separator = [], []
            reasoning_forced_close = False
            with torch.no_grad():
                embedded = model.model.embed_tokens(torch.tensor([ids], device="cuda"))
                if adapter is not None:
                    embedded = adapter.inject(embedded)
                if args.thinking_token_budget:
                    reasoning_output = model.generate(
                        inputs_embeds=embedded,
                        attention_mask=torch.ones(embedded.shape[:2], device="cuda", dtype=torch.long),
                        max_new_tokens=args.thinking_token_budget, do_sample=False, use_cache=True,
                        eos_token_id=[*eos, thinking_close], pad_token_id=eos[0],
                    )[0].tolist()
                    if reasoning_output and reasoning_output[-1] in eos:
                        raise RuntimeError("Reasoning ended the message without an answer section")
                    reasoning_forced_close = not reasoning_output or reasoning_output[-1] != thinking_close
                    injected_separator = ([] if not reasoning_forced_close else [thinking_close]) + tokenizer.encode("\n\n", add_special_tokens=False).ids
                    final_prompt_ids = ids + reasoning_output + injected_separator
                    # Fresh prefill avoids relying on unverified recurrent-cache
                    # continuation behavior. No original evidence is removed.
                    del embedded
                    embedded = model.model.embed_tokens(torch.tensor([final_prompt_ids], device="cuda"))
                    if adapter is not None:
                        embedded = adapter.inject(embedded)
                output = model.generate(
                    inputs_embeds=embedded,
                    attention_mask=torch.ones(embedded.shape[:2], device="cuda", dtype=torch.long),
                    max_new_tokens=args.max_tokens, do_sample=False, use_cache=True,
                    eos_token_id=eos, pad_token_id=eos[0],
                )[0].tolist()
            raw = tokenizer.decode(output, skip_special_tokens=not args.thinking_output or bool(args.thinking_token_budget))
            final_text = raw
            reasoning_tokens = 0
            if args.thinking_output and not args.thinking_token_budget:
                if thinking_close in output:
                    reasoning_tokens = output.index(thinking_close) + 1
                    final_text = tokenizer.decode(output[reasoning_tokens:], skip_special_tokens=True)
                else:
                    final_text = ""
            try:
                parsed = json.loads(final_text)
            except ValueError:
                parsed = None
            value = dict(
                id=row["id"], index=index, question=row["question"], raw_text=raw, parsed=parsed,
                valid_json=isinstance(parsed, dict), token_ids=output,
                prompt_sha256=hashlib.sha256(row["prompt"].encode()).hexdigest(),
                prompt_tokens=len(ids), prefix_tokens=prefix_length,
                elapsed_seconds=round(time.monotonic() - started, 3),
                finish_reason="stop" if output and output[-1] in eos else "length",
                peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                peak_reserved_bytes=torch.cuda.max_memory_reserved(),
            )
            if args.thinking_token_budget:
                value.update(reasoning_token_ids=reasoning_output,
                    injected_separator_token_ids=injected_separator,
                    reasoning_tokens=len(reasoning_output), answer_tokens=len(output),
                    total_generated_tokens=len(reasoning_output)+len(output),
                    reasoning_forced_close=reasoning_forced_close, thinking_closed=True,
                    final_prompt_token_sha256=hashlib.sha256(json.dumps(final_prompt_ids,separators=(",", ":")).encode()).hexdigest())
            elif args.thinking_output:
                value.update(final_text=final_text, reasoning_tokens=reasoning_tokens,
                             thinking_closed=thinking_close in output,
                             answer_tokens=len(output)-reasoning_tokens)
            stream.write(json.dumps(value, ensure_ascii=False) + "\n")
            stream.flush()
            generated_rows.append(value)
            print(json.dumps(dict(index=index, valid_json=value["valid_json"],
                                  seconds=value["elapsed_seconds"], tokens=len(output))), flush=True)
    receipt = dict(
        completed=True, items=len(generated_rows), source_sha256=manifest["source_sha256"],
        valid_json=sum(value["valid_json"] for value in generated_rows),
        truncated_outputs=sum(value["finish_reason"] == "length" for value in generated_rows),
        output_sha256=sha(args.out / "generated.jsonl"), training_performed=False,
    )
    (args.out / "receipt.json").write_text(json.dumps(receipt, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
