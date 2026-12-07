"""Continue input PT or train final-layer low-rank residuals with complete evidence."""
from __future__ import annotations

import argparse
from contextlib import nullcontext
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import random
import sys
import time


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path: Path, value) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(temporary, path)


def backbone_hash(tensors) -> str:
    import torch
    digest = hashlib.sha256()
    for name, tensor in tensors:
        digest.update((name + str(tensor.dtype) + str(tuple(tensor.shape))).encode())
        digest.update(tensor.detach().reshape(-1).view(torch.uint8).cpu().numpy().tobytes())
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--input-adapter", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--strategy", choices=["input", "low_rank"], required=True)
    parser.add_argument("--steps", type=int, required=True)
    parser.add_argument("--lr", type=float, required=True)
    parser.add_argument("--rank", type=int, default=8)
    parser.add_argument("--alpha", type=float, default=16)
    parser.add_argument("--last-layers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=20261207)
    parser.add_argument("--checkpoint-every", type=int, default=50)
    parser.add_argument("--memory-limit-gib", type=float, default=21)
    parser.add_argument("--offload", action="store_true")
    parser.add_argument("--zero-init-check", action="store_true")
    parser.add_argument("--verify-reload", action="store_true")
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--init-low-rank-adapter", type=Path, help="Start a new data/optimizer run from existing low-rank weights")
    args = parser.parse_args()
    if args.steps < 1 or args.lr <= 0 or args.checkpoint_every < 1:
        parser.error("Invalid training budget")
    if args.init_low_rank_adapter and (args.strategy != "low_rank" or args.resume or args.zero_init_check):
        parser.error("Low-rank initialization needs a new low-rank run without zero-init checking")
    args.out.mkdir(parents=True, exist_ok=args.resume is not None)
    import torch
    import torch.nn.functional as F
    from tokenizers import Tokenizer
    sys.path.insert(0, str(args.source.resolve()))
    from backend import PromptEncoder, load_backend
    import low_rank_adapter
    torch.manual_seed(args.seed)
    free, total = torch.cuda.mem_get_info()
    if free < (args.memory_limit_gib + 2) * 2**30:
        raise RuntimeError("Insufficient free VRAM before training")
    torch.cuda.set_per_process_memory_fraction(args.memory_limit_gib * 2**30 / total)
    rows = [json.loads(line) for line in args.data.read_text(encoding="utf-8").splitlines() if line.strip()]
    tokenizer = Tokenizer.from_file(str(args.source / "official/tokenizer.json"))
    encoded = []
    for row in rows:
        if row.get("truncated") or len(row.get("documents", [])) != 20:
            raise ValueError("Each training row needs twenty complete passages")
        if any(document["text"] not in row["prompt"] for document in row["documents"]):
            raise ValueError("A training passage is absent from its prompt")
        prompt = tokenizer.encode(row["prompt"], add_special_tokens=False).ids
        target = tokenizer.encode(row["target"] + "<|im_end|>", add_special_tokens=False).ids
        if len(prompt) + len(target) + 16 > 32768:
            raise ValueError("Training context would exceed the model budget")
        encoded.append((row["id"], prompt, target))
    if not encoded:
        raise ValueError("Training data is empty")
    model, manifest = load_backend(args.source / "artifact", dtype=torch.bfloat16)
    original_tensors = list(model.named_parameters()) + list(model.named_buffers())
    before = backbone_hash(original_tensors)
    encoder = PromptEncoder.load(args.input_adapter)
    encoder.eval()
    lineage = dict(source_sha256=manifest["source_sha256"],
                   input_adapter_sha256=sha(args.input_adapter / "prompt_encoder.safetensors"))

    def probe_logits():
        model.eval()
        encoder.eval()
        with torch.no_grad():
            prompt = encoded[0][1]
            ids = torch.tensor([prompt], device="cuda")
            embedded = encoder.inject(model.model.embed_tokens(ids))
            return model(inputs_embeds=embedded, use_cache=False, logits_to_keep=1).logits[0, -1].float().cpu()

    initial_logits = probe_logits() if args.zero_init_check and args.strategy == "low_rank" else None
    targets = []
    if args.strategy == "low_rank":
        encoder.requires_grad_(False)
        encoder.eval()
        targets = low_rank_adapter.attach(model, args.rank, args.alpha, args.last_layers)
        if args.init_low_rank_adapter:
            loaded = low_rank_adapter.load(model, args.init_low_rank_adapter,
                expected_source=lineage["source_sha256"],
                expected_input_adapter=lineage["input_adapter_sha256"])
            if loaded != targets:
                raise ValueError("Initialization targets differ from requested training targets")
        parameters = low_rank_adapter.trainable_parameters(model, targets)
    else:
        parameters = list(encoder.parameters())
    initial_max_difference = None
    if initial_logits is not None:
        initial_max_difference = float((probe_logits() - initial_logits).abs().max())
        if initial_max_difference != 0:
            raise RuntimeError("Zero-initialized low-rank residual changed full-prompt logits")
    optimizer = torch.optim.AdamW(parameters, lr=args.lr)
    trainable_ids = {id(parameter) for parameter in parameters}
    if any(parameter.requires_grad for _, parameter in original_tensors if isinstance(parameter, torch.nn.Parameter)):
        raise RuntimeError("An original backbone parameter was unfrozen")
    plan = dict(
        started_utc=datetime.now(timezone.utc).isoformat(), strategy=args.strategy,
        source_sha256=manifest["source_sha256"], input_adapter_sha256=lineage["input_adapter_sha256"],
        data_sha256=sha(args.data), steps=args.steps, learning_rate=args.lr, seed=args.seed,
        trainable_parameters=sum(parameter.numel() for parameter in parameters),
        targets=targets, rank=args.rank, alpha=args.alpha, last_layers=args.last_layers,
        script_sha256=sha(Path(__file__)), adapter_code_sha256=sha(Path(low_rank_adapter.__file__)),
        backbone_before_sha256=before, activation_offload=args.offload, full_evidence=True,
        zero_init_full_prompt_logits_max_abs=initial_max_difference,
        memory_limit_gib=args.memory_limit_gib, completed=False,
        initial_low_rank_sha256=sha(args.init_low_rank_adapter / "low_rank.safetensors") if args.init_low_rank_adapter else None,
        initial_low_rank_path=str(args.init_low_rank_adapter) if args.init_low_rank_adapter else None,
        optimizer_reinitialized_for_new_run=bool(args.init_low_rank_adapter),
    )
    start_step = 0
    if args.resume:
        previous = json.loads((args.out / "plan.json").read_text(encoding="utf-8"))
        for key in ("strategy", "source_sha256", "input_adapter_sha256", "data_sha256",
                    "learning_rate", "seed", "targets", "rank", "alpha", "last_layers"):
            if previous[key] != plan[key]:
                raise ValueError(f"Resume configuration mismatch in {key}")
        for key in ("initial_low_rank_sha256", "initial_low_rank_path", "optimizer_reinitialized_for_new_run"):
            if key in previous:
                plan[key] = previous[key]
        if args.strategy == "low_rank":
            low_rank_adapter.load(model, args.resume, expected_source=lineage["source_sha256"],
                                  expected_input_adapter=lineage["input_adapter_sha256"])
        else:
            restored = PromptEncoder.load(args.resume)
            encoder.load_state_dict(restored.state_dict())
            del restored
        state = torch.load(args.resume / "training_state.pt", map_location="cpu", weights_only=True)
        optimizer.load_state_dict(state["optimizer"])
        torch.set_rng_state(state["torch_rng"])
        torch.cuda.set_rng_state(state["cuda_rng"])
        start_step = state["step"]
    write_json(args.out / "plan.json", plan)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.train()
    if args.strategy == "input":
        encoder.train()

    def checkpoint(step):
        destination = args.out / f"checkpoint-{step:06d}"
        temporary = args.out / f"checkpoint-{step:06d}.tmp-{os.getpid()}"
        if args.strategy == "low_rank":
            low_rank_adapter.save(model, targets, temporary, lineage)
        else:
            encoder.save(temporary, manifest["source_sha256"])
        torch.save(dict(step=step, optimizer=optimizer.state_dict(), torch_rng=torch.get_rng_state(),
                        cuda_rng=torch.cuda.get_rng_state()), temporary / "training_state.pt")
        write_json(temporary / "checkpoint_receipt.json", dict(step=step, complete=True))
        os.replace(temporary, destination)
        write_json(args.out / "latest_checkpoint.json", dict(step=step, path=str(destination)))

    order, current_epoch = [], None
    started_all = time.monotonic()
    for step in range(start_step, args.steps):
        epoch, position = divmod(step, len(encoded))
        if epoch != current_epoch:
            order = list(range(len(encoded)))
            random.Random(args.seed + epoch).shuffle(order)
            current_epoch = epoch
        row_id, prompt, target = encoded[order[position]]
        started = time.monotonic()
        torch.cuda.reset_peak_memory_stats()
        optimizer.zero_grad(set_to_none=True)
        offload = torch.autograd.graph.save_on_cpu(pin_memory=True) if args.offload else nullcontext()
        with offload:
            ids = torch.tensor([prompt + target], device="cuda")
            embedded = encoder.inject(model.model.embed_tokens(ids).detach())
            positions = torch.arange(encoder.length + len(prompt) - 1,
                                     encoder.length + len(prompt) + len(target) - 1, device="cuda")
            logits = model(inputs_embeds=embedded, use_cache=False, logits_to_keep=positions).logits[0]
            loss = F.cross_entropy(logits.float(), torch.tensor(target, device="cuda"))
            if not torch.isfinite(loss):
                raise RuntimeError("Nonfinite training loss")
            loss.backward()
        if any(parameter.grad is None or not torch.isfinite(parameter.grad).all() for parameter in parameters):
            raise RuntimeError("Missing or nonfinite adapter gradient")
        if any(parameter.grad is not None for _, parameter in original_tensors
               if isinstance(parameter, torch.nn.Parameter)):
            raise RuntimeError("An original backbone parameter received gradients")
        if {id(parameter) for group in optimizer.param_groups for parameter in group["params"]} != trainable_ids:
            raise RuntimeError("Optimizer parameter identity changed")
        norm = float(torch.nn.utils.clip_grad_norm_(parameters, 1.0))
        if not norm > 0:
            raise RuntimeError("Adapter gradient is zero")
        optimizer.step()
        progress = dict(step=step + 1, id=row_id, loss=float(loss.detach()), gradient_norm=norm,
                        prompt_tokens=len(prompt), target_tokens=len(target),
                        elapsed_seconds=round(time.monotonic() - started, 3),
                        peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                        peak_reserved_bytes=torch.cuda.max_memory_reserved())
        with (args.out / "progress.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(progress) + "\n")
        print(json.dumps(progress), flush=True)
        if (step + 1) % args.checkpoint_every == 0 or step + 1 == args.steps:
            checkpoint(step + 1)
        del logits, loss, embedded, ids
    reload_difference = None
    if args.verify_reload:
        reference_logits = probe_logits()
        final_path = args.out / f"checkpoint-{args.steps:06d}"
        if args.strategy == "low_rank":
            with torch.no_grad():
                for name in targets:
                    dict(model.named_modules())[name].low_rank_up.zero_()
            low_rank_adapter.load(model, final_path, expected_source=lineage["source_sha256"],
                                  expected_input_adapter=lineage["input_adapter_sha256"])
        else:
            restored = PromptEncoder.load(final_path)
            encoder.load_state_dict(restored.state_dict())
            del restored
        reload_difference = float((probe_logits() - reference_logits).abs().max())
        if reload_difference != 0:
            raise RuntimeError("Saved adapter reload changed full-prompt logits")
    after = backbone_hash(original_tensors)
    if before != after:
        raise RuntimeError("Frozen backbone tensors changed")
    receipt = dict(completed=True, optimizer_steps=args.steps, backbone_bytewise_unchanged=True,
                   backbone_sha256=after, elapsed_seconds=round(time.monotonic() - started_all, 3),
                   strategy=args.strategy, trainable_parameters=plan["trainable_parameters"])
    receipt["reload_full_prompt_logits_max_abs"] = reload_difference
    write_json(args.out / "receipt.json", receipt)
    print(json.dumps(receipt), flush=True)


if __name__ == "__main__":
    main()
