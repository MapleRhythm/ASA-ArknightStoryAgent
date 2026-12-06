"""Small trainable residuals around the existing frozen packed projections."""
from __future__ import annotations

import json
import math
from pathlib import Path

import torch
from torch import nn
import torch.nn.functional as F


class LowRankProjection(nn.Module):
    def __init__(self, base, rank: int, alpha: float):
        super().__init__()
        if rank < 1 or alpha <= 0 or len(base.shape) != 2 or base.embedding:
            raise ValueError("Require a positive rank and a packed linear projection")
        self.base = base
        self.rank, self.alpha = rank, alpha
        output_size, input_size = base.shape
        self.low_rank_down = nn.Parameter(torch.empty(rank, input_size, device=base.packed.device))
        self.low_rank_up = nn.Parameter(torch.zeros(output_size, rank, device=base.packed.device))
        nn.init.kaiming_uniform_(self.low_rank_down, a=math.sqrt(5))

    def forward(self, value):
        residual = F.linear(value, self.low_rank_down.to(value.dtype))
        residual = F.linear(residual, self.low_rank_up.to(value.dtype))
        return self.base(value) + residual * (self.alpha / self.rank)


def attach(model, rank: int, alpha: float, last_layers: int) -> list[str]:
    from backend import Packed, locate
    layer_count = len(model.model.layers)
    if not 1 <= last_layers <= layer_count:
        raise ValueError("Invalid final-layer count")
    targets = []
    for name, module in list(model.named_modules()):
        parts = name.split(".")
        if not isinstance(module, Packed) or module.embedding or "layers" not in parts:
            continue
        layer_index = int(parts[parts.index("layers") + 1])
        if layer_index < layer_count - last_layers:
            continue
        parent, attribute = locate(model, name)
        setattr(parent, attribute, LowRankProjection(module, rank, alpha))
        targets.append(name)
    if not targets:
        raise ValueError("No packed projections matched the requested layers")
    return targets


def trainable_parameters(model, targets):
    modules = dict(model.named_modules())
    return [parameter for name in targets for parameter in (
        modules[name].low_rank_down, modules[name].low_rank_up
    )]


def save(model, targets, path: Path, lineage: dict) -> None:
    from safetensors.torch import save_file
    path.mkdir(parents=True, exist_ok=True)
    modules = dict(model.named_modules())
    tensors, records = {}, []
    for name in targets:
        module = modules[name]
        records.append(dict(name=name, rank=module.rank, alpha=module.alpha,
                            shape=list(module.base.shape)))
        for attribute in ("low_rank_down", "low_rank_up"):
            tensors[name + "." + attribute] = getattr(module, attribute).detach().cpu().contiguous()
    save_file(tensors, str(path / "low_rank.safetensors"))
    config = dict(method="packed_projection_low_rank_residual", targets=records, lineage=lineage)
    (path / "adapter_config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")


def load(model, path: Path, *, expected_source: str, expected_input_adapter: str) -> list[str]:
    from backend import Packed, locate
    from safetensors.torch import load_file
    config = json.loads((path / "adapter_config.json").read_text(encoding="utf-8"))
    lineage = config["lineage"]
    if lineage["source_sha256"] != expected_source or lineage["input_adapter_sha256"] != expected_input_adapter:
        raise ValueError("Low-rank adapter lineage differs from the loaded backbone/input adapter")
    weights = load_file(str(path / "low_rank.safetensors"), device="cpu")
    targets = []
    for record in config["targets"]:
        name = record["name"]
        parent, attribute = locate(model, name)
        module = getattr(parent, attribute)
        if isinstance(module, Packed):
            module = LowRankProjection(module, record["rank"], record["alpha"])
            setattr(parent, attribute, module)
        if not isinstance(module, LowRankProjection) or list(module.base.shape) != record["shape"]:
            raise ValueError("Low-rank target architecture mismatch")
        if module.rank != record["rank"] or module.alpha != record["alpha"]:
            raise ValueError("Low-rank target configuration mismatch")
        with torch.no_grad():
            for key in ("low_rank_down", "low_rank_up"):
                target = getattr(module, key)
                value = weights[name + "." + key]
                if value.shape != target.shape:
                    raise ValueError("Low-rank tensor shape mismatch")
                target.copy_(value.to(target.device))
        targets.append(name)
    if len(weights) != 2 * len(targets) or len(set(targets)) != len(targets):
        raise ValueError("Unexpected low-rank tensors or duplicate targets")
    return targets
