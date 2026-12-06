"""Experimental left-padded batch decoder; require explicit sequential equivalence check."""
from datetime import datetime, timezone
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def main():
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("--source", required=True, type=Path)
    a.add_argument("--data", required=True, type=Path)
    a.add_argument("--adapter", required=True, type=Path)
    a.add_argument("--low-rank-adapter", type=Path)
    a.add_argument("--out", required=True, type=Path)
    a.add_argument("--indices", required=True)
    a.add_argument("--batch-size", type=int, default=2)
    a.add_argument("--max-tokens", type=int, default=1024)
    a.add_argument("--memory-limit-gib", type=float, default=21)
    args = a.parse_args()
    rows = [json.loads(x) for x in args.data.read_text(encoding="utf-8").splitlines() if x.strip()]
    indices = [int(x) for x in args.indices.split(",")]
    if args.batch_size < 1 or len(set(indices)) != len(indices) or any(i < 1 or i > len(rows) for i in indices):
        a.error("Invalid batch size/indices")
    args.out.mkdir(parents=True, exist_ok=False)
    plan = dict(started_utc=datetime.now(timezone.utc).isoformat(), data_sha256=sha(args.data),
        script_sha256=sha(Path(__file__)), adapter_sha256=sha(args.adapter/"prompt_encoder.safetensors"),
        low_rank_sha256=sha(args.low_rank_adapter/"low_rank.safetensors") if args.low_rank_adapter else None,
        indices=indices, batch_size=args.batch_size, max_tokens=args.max_tokens,
        full_evidence=True, padding="left_whole_prefix_and_prompt", equivalence_not_assumed=True)
    (args.out/"plan.json").write_text(json.dumps(plan, indent=2), encoding="utf-8")
    import torch
    from tokenizers import Tokenizer
    free, total = torch.cuda.mem_get_info()
    if free < (args.memory_limit_gib+1)*2**30:
        raise RuntimeError("Insufficient free VRAM")
    torch.cuda.set_per_process_memory_fraction(args.memory_limit_gib*2**30/total)
    sys.path.insert(0, str(args.source))
    from backend import PromptEncoder, load_backend
    tokenizer = Tokenizer.from_file(str(args.source/"official/tokenizer.json"))
    model, manifest = load_backend(args.source/"artifact", dtype=torch.bfloat16)
    model.eval()
    encoder = PromptEncoder.load(args.adapter)
    encoder.eval()
    if args.low_rank_adapter:
        import low_rank_adapter
        low_rank_adapter.load(model, args.low_rank_adapter, expected_source=manifest["source_sha256"],
                              expected_input_adapter=plan["adapter_sha256"])
        model.eval()
    eos = [tokenizer.token_to_id(x) for x in ("<|im_end|>", "<|endoftext|>")]
    assert all(x is not None for x in eos)
    total_seconds = 0
    completed = 0
    with (args.out/"generated.jsonl").open("x", encoding="utf-8") as f:
        for start in range(0, len(indices), args.batch_size):
            chosen = indices[start:start+args.batch_size]
            batch = [rows[i-1] for i in chosen]
            tokens = [tokenizer.encode(row["prompt"], add_special_tokens=False).ids for row in batch]
            for row, ids in zip(batch, tokens):
                if row.get("truncated") or len(ids)+encoder.length+args.max_tokens > 32768:
                    raise ValueError("Invalid/truncated/overlength input")
                if any(d["text"] not in row["prompt"] for d in row["documents"]):
                    raise ValueError("Missing full passage")
            torch.cuda.reset_peak_memory_stats()
            started = time.monotonic()
            with torch.no_grad():
                embs = [encoder.inject(model.model.embed_tokens(torch.tensor([ids], device="cuda"))) for ids in tokens]
                maximum = max(e.shape[1] for e in embs)
                padded = torch.cat([torch.cat([e.new_zeros((1, maximum-e.shape[1], e.shape[2])), e], dim=1) for e in embs])
                mask = torch.stack([torch.cat([torch.zeros(maximum-e.shape[1], device="cuda", dtype=torch.long),
                                              torch.ones(e.shape[1], device="cuda", dtype=torch.long)]) for e in embs])
                outputs = model.generate(inputs_embeds=padded, attention_mask=mask,
                    max_new_tokens=args.max_tokens, do_sample=False, use_cache=True,
                    eos_token_id=eos, pad_token_id=eos[0]).tolist()
            elapsed = time.monotonic()-started
            total_seconds += elapsed
            for index, row, ids, output in zip(chosen, batch, tokens, outputs):
                first_eos = next((j for j, token in enumerate(output) if token in eos), None)
                if first_eos is not None:
                    output = output[:first_eos+1]
                raw = tokenizer.decode(output, skip_special_tokens=True)
                try:
                    parsed = json.loads(raw)
                except ValueError:
                    parsed = None
                value = dict(id=row["id"], index=index, question=row["question"], raw_text=raw, parsed=parsed,
                    valid_json=isinstance(parsed, dict), token_ids=output,
                    prompt_sha256=hashlib.sha256(row["prompt"].encode()).hexdigest(),
                    prompt_tokens=len(ids), prefix_tokens=encoder.length,
                    elapsed_seconds=elapsed/len(batch), batch_wall_seconds=elapsed, batch_indices=chosen,
                    finish_reason="stop" if first_eos is not None else "length",
                    peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                    peak_reserved_bytes=torch.cuda.max_memory_reserved())
                f.write(json.dumps(value, ensure_ascii=False)+"\n")
                f.flush()
                completed += 1
            print(json.dumps(dict(indices=chosen, batch_wall_seconds=round(elapsed,3),
                tokens=[len(x) for x in outputs], peak_allocated_bytes=torch.cuda.max_memory_allocated())), flush=True)
            del outputs, padded, mask, embs
    (args.out/"receipt.json").write_text(json.dumps(dict(completed=True, items=completed,
        elapsed_seconds=total_seconds, output_sha256=sha(args.out/"generated.jsonl")), indent=2), encoding="utf-8")

if __name__ == "__main__":
    main()
