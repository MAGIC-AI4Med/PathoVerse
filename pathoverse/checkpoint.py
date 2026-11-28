"""Versioned task weights and explicit training-state snapshots."""

import json
import os
import random
from pathlib import Path

import numpy as np
import torch
from huggingface_hub import split_torch_state_dict_into_shards
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from torch.distributed.tensor import DTensor

from .runtime import get_dist_info

FORMAT_VERSION = 1
FULL_FORMAT_VERSION = 2


def external_key(name):
    prefix = "llm."
    if name.startswith(prefix):
        layer = name[len(prefix) :]
        if ".shared_lora." in layer:
            layer, parameter = layer.split(".shared_lora.")
            return f"routed_lora.shared.{layer}.{parameter}"
        if ".family_lora." in layer:
            layer, rest = layer.split(".family_lora.")
            family, parameter = rest.split(".", 1)
            return f"routed_lora.family.{family}.{layer}.{parameter}"
        return None
    return None if name.startswith("llm.") else name


def _full_tensor(value):
    return value.full_tensor() if isinstance(value, DTensor) else value


def delta_state(model, *, sharded=False):
    writer = not sharded or get_dist_info()[0] == 0
    state = {}
    for name, value in model.state_dict().items():
        key = external_key(name)
        if key is not None:
            full = _full_tensor(value.detach())
            if writer:
                state[key] = full.to(device="cpu", copy=True).contiguous()
            del full
    for side, layer in [
        ("input", model.llm.get_input_embeddings()),
        ("output", model.llm.get_output_embeddings()),
    ]:
        weight = _full_tensor(layer.weight.detach())
        if writer:
            for name, token in zip(("reg", "srv"), model.task_ids):
                state[f"special_token_embeddings.{side}.{name}"] = (
                    weight[token].to(device="cpu", copy=True).contiguous()
                )
        del weight
    return state


def load_delta(model, state, allow_alignment=False):
    mapping = {
        external_key(k): k for k in model.state_dict() if external_key(k) is not None
    }
    row_keys = {
        f"special_token_embeddings.{s}.{t}"
        for s in ("input", "output")
        for t in ("reg", "srv")
    }
    expected = set(mapping) | row_keys
    missing, unexpected = expected - set(state), set(state) - expected
    if allow_alignment:
        missing = {k for k in missing if not k.startswith("routed_lora.")}
    if missing or unexpected:
        raise ValueError(
            f"Checkpoint mismatch: {len(missing)} missing (first 8: {sorted(missing)[:8]}), "
            f"{len(unexpected)} unexpected (first 8: {sorted(unexpected)[:8]})"
        )
    actual = model.state_dict()
    with torch.no_grad():
        for key, value in state.items():
            if key in row_keys:
                _, side, task = key.split(".")
                layer = (
                    model.llm.get_input_embeddings()
                    if side == "input"
                    else model.llm.get_output_embeddings()
                )
                target = layer.weight[model.task_ids[0 if task == "reg" else 1]]
            else:
                target = actual[mapping[key]]
            if target.shape != value.shape:
                raise ValueError(
                    f"{key}: expected {tuple(target.shape)}, received {tuple(value.shape)}"
                )
            target.copy_(value.to(device=target.device, dtype=target.dtype))


def save_full_weights(model, path, max_shard_size="2GB", *, sharded=False):
    """Save complete model tensors without cloning the entire backbone to CPU."""
    state = model.state_dict()
    writer = not sharded or get_dist_info()[0] == 0
    # Shape-only metadata yields identical shard plans across ranks.
    sizing = (
        {
            name: torch.empty(value.shape, dtype=value.dtype, device="meta")
            for name, value in state.items()
        }
        if sharded
        else state
    )
    split = split_torch_state_dict_into_shards(
        sizing,
        filename_pattern="model{suffix}.safetensors",
        max_shard_size=max_shard_size,
    )
    for filename, names in split.filename_to_tensors.items():
        shard = {}
        for name in names:
            full = _full_tensor(state[name].detach())
            if writer:
                # Copy tied tensors separately for safetensors.
                shard[name] = full.to(device="cpu", copy=True).contiguous()
            del full
        if writer:
            temporary = path / (filename + ".tmp")
            save_file(shard, str(temporary))
            os.replace(temporary, path / filename)
        del shard
    if writer:
        index = {"weight_map": split.tensor_to_filename}
        (path / "model.safetensors.index.json").write_text(
            json.dumps(index, indent=2) + "\n"
        )


def load_full_weights(model, path):
    """Stream and validate all tensors in a full checkpoint, including Qwen."""
    mapping = json.loads((path / "model.safetensors.index.json").read_text())[
        "weight_map"
    ]
    state = model.state_dict()
    missing, unexpected = set(state) - set(mapping), set(mapping) - set(state)
    if missing or unexpected:
        raise ValueError(
            f"Full checkpoint mismatch: {len(missing)} missing (first 8: {sorted(missing)[:8]}), "
            f"{len(unexpected)} unexpected (first 8: {sorted(unexpected)[:8]})"
        )
    shards = {}
    for name, filename in mapping.items():
        shards.setdefault(filename, []).append(name)
    with torch.no_grad():
        for filename, names in shards.items():
            with safe_open(path / filename, framework="pt", device="cpu") as shard:
                if set(shard.keys()) != set(names):
                    raise ValueError(
                        f"Full checkpoint shard does not match its index: {filename}"
                    )
                for name in names:
                    value = shard.get_tensor(name)
                    target = state[name]
                    if target.shape != value.shape:
                        raise ValueError(
                            f"{name}: expected {tuple(target.shape)}, received {tuple(value.shape)}"
                        )
                    target.copy_(value)
    # Preserve full weights during subsequent adapter tuning.
    model._has_full_backbone = True


def save_model(model, directory, *, max_shard_size="2GB", sharded=False):
    path = Path(directory)
    path.mkdir(parents=True, exist_ok=True)
    full = model.config.get("trainable") == "full" or getattr(
        model, "_has_full_backbone", False
    )
    writer = not sharded or get_dist_info()[0] == 0
    if full:
        save_full_weights(model, path, max_shard_size, sharded=sharded)
    else:
        state = delta_state(model, sharded=sharded)
        if writer:
            save_file(state, str(path / "model.safetensors.tmp"))
            os.replace(path / "model.safetensors.tmp", path / "model.safetensors")
    if not writer:
        return
    payload = {
        "format_version": FULL_FORMAT_VERSION if full else FORMAT_VERSION,
        "model": model.config,
    }
    (path / "config.json").write_text(json.dumps(payload, indent=2) + "\n")
    model.tokenizer.save_pretrained(path / "tokenizer")


def read_model_payload(directory):
    payload = json.loads((Path(directory) / "config.json").read_text())
    if payload.get("format_version") not in (FORMAT_VERSION, FULL_FORMAT_VERSION):
        raise ValueError("Unsupported PathoVerse checkpoint format")
    return payload


def load_model_weights(model, directory, allow_alignment=False):
    path = Path(directory)
    if read_model_payload(path)["format_version"] == FULL_FORMAT_VERSION:
        load_full_weights(model, path)
    else:
        load_delta(model, load_file(str(path / "model.safetensors")), allow_alignment)


def read_model_config(directory, backbone=None):
    config = read_model_payload(directory)["model"]
    if backbone:
        config["backbone"] = backbone
    return config


def rng_state():
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all(),
    }


def restore_rng(state):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    torch.cuda.set_rng_state_all(state["cuda"])
