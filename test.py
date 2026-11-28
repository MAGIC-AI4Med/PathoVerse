"""Predict and evaluate PathoVerse models."""

import argparse
import json
import os
import sys
from contextlib import nullcontext
from functools import partial
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm
from transformers import AutoTokenizer
from transformers.utils import logging as hf_logging

from pathoverse.checkpoint import load_model_weights, read_model_config
from pathoverse.config import load_config
from pathoverse.data import PathologyDataset, collate
from pathoverse.metrics import evaluate
from pathoverse.model import PathoVerse
from pathoverse.parallel import prediction_indices, shard_model, strategy_for, use_fsdp
from pathoverse.runtime import barrier, get_dist_info, move_to, setup


def predict_rows(model, loader, device, max_new_tokens, real_count=None):
    rank, world = get_dist_info()
    total = real_count
    if total is None and hasattr(loader, "dataset"):
        total = len(loader.dataset)
    seen = 0
    with tqdm(
        total=total,
        desc="Predicting" if world == 1 else "Predicting (rank 0)",
        unit="sample",
        disable=rank != 0,
        dynamic_ncols=True,
        mininterval=1,
    ) as progress:
        for batch in loader:
            predictions = model.predict(move_to(batch, device), max_new_tokens)
            count = 0
            for row, prediction, index in zip(
                batch["metadata"], predictions, batch["row_indices"], strict=True
            ):
                if real_count is None or seen < real_count:
                    yield dict(row, **prediction, row_index=index)
                    count += 1
                seen += 1
            progress.update(count)


def collect_predictions(records, output, rank, world):
    if world == 1:
        return list(records)
    with (
        TemporaryDirectory(dir=output, prefix=".prediction-")
        if rank == 0
        else nullcontext()
    ) as directory:
        shared = [directory]
        torch.distributed.broadcast_object_list(shared, src=0)
        directory = Path(shared[0])
        with (directory / f"{rank}.jsonl").open("w") as f:
            for row in records:
                f.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
        if rank == 0:
            print("Merging predictions...", file=sys.stderr, flush=True)
        barrier()
        if rank != 0:
            return None
        rows = []
        for r in range(world):
            with (directory / f"{r}.jsonl").open() as f:
                rows.extend(map(json.loads, f))
        return rows


def map_floats(value, convert):
    if isinstance(value, float):
        return convert(value)
    if isinstance(value, list):
        return [map_floats(v, convert) for v in value]
    if isinstance(value, dict):
        return {k: map_floats(v, convert) for k, v in value.items()}
    return value


def compact_prediction(row):
    """Suppress FP64 display tails while preserving FP32 prediction precision."""

    def shortest_fp32(value):
        number = np.float32(value)
        return float(str(number)) if float(number) == value else value

    result = dict(row)
    for key in ("mcqa_choice_logits", "regression_prediction", "survival_prediction"):
        if key in result:
            result[key] = map_floats(result[key], shortest_fp32)
    return result


def compact_metrics(metrics):
    return map_floats(metrics, lambda value: float(f"{value:.6g}"))


def write_json(path, value):
    with NamedTemporaryFile(
        mode="w", dir=path.parent, delete=False, encoding="utf-8"
    ) as f:
        temporary = Path(f.name)
        try:
            json.dump(value, f, indent=2, ensure_ascii=False, allow_nan=False)
            f.write("\n")
            f.close()
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/test.yaml")
    parser.add_argument(
        "--strategy", choices=("ddp", "fsdp"), help="Override test.strategy"
    )
    parser.add_argument("--checkpoint", help="Override checkpoint directory")
    parser.add_argument(
        "--backbone", help="Override the backbone model ID or local path"
    )
    parser.add_argument("--data", help="Override the JSON/JSONL input file")
    parser.add_argument("--output", help="Override the result directory")
    args = parser.parse_args()
    config = load_config(args.config)
    test = config["test"]
    strategy = strategy_for(test, args.strategy)
    for key in ("checkpoint", "backbone"):
        if getattr(args, key) is not None:
            config[key] = getattr(args, key)
    if args.data is not None:
        config["data"]["path"] = args.data
    if args.output is not None:
        test["output"] = args.output
    device = setup(test["seed"])
    rank, world = get_dist_info()
    if rank != 0:
        hf_logging.disable_progress_bar()
    sharded = use_fsdp(strategy, world)
    model_device = torch.device("cpu") if sharded else device
    config["world_size"] = world
    path = Path(config["checkpoint"])
    model_config = read_model_config(path, config.get("backbone"))
    # Prediction explicitly uses SDPA, including for checkpoints trained with FlashAttention.
    config["attention_backend"] = model_config["attention_backend"] = "sdpa"
    model_config["gradient_checkpointing"] = False
    if model_config.get("trainable") == "full":
        # Load inference weights in BF16.
        model_config["trainable"] = "all"
    tokenizer = AutoTokenizer.from_pretrained(path / "tokenizer")
    if rank == 0:
        print("Loading backbone...", file=sys.stderr, flush=True)
    model = (
        PathoVerse(model_config, tokenizer=tokenizer, device=model_device)
        .to(model_device)
        .eval()
    )
    if rank == 0:
        print("Loading PathoVerse checkpoint...", file=sys.stderr, flush=True)
    load_model_weights(model, path)
    if sharded:
        model.requires_grad_(False)
        shard_model(model, inference=True)
    data = dict(config["data"], wsi_sources=model_config["wsi_sources"])
    dataset = PathologyDataset(
        data["path"], tokenizer, data, training=False, progress=True
    )
    indices, real_count = prediction_indices(
        len(dataset), rank, world, synchronized=sharded
    )
    subset = Subset(dataset, indices)
    loader = DataLoader(
        subset,
        batch_size=test["batch_size"],
        num_workers=test["workers"],
        multiprocessing_context="spawn" if test["workers"] else None,
        pin_memory=True,
        collate_fn=partial(collate, pad_id=model.llm.config.pad_token_id),
    )
    output = Path(test["output"])
    output.mkdir(parents=True, exist_ok=True)
    rows = collect_predictions(
        predict_rows(model, loader, device, test["max_new_tokens"], real_count),
        output,
        rank,
        world,
    )
    if rank == 0:
        rows.sort(key=lambda x: x["row_index"])
        if [r["row_index"] for r in rows] != list(range(len(dataset))):
            raise RuntimeError(
                "Evaluation produced missing or duplicate sample indices"
            )
        rows = [compact_prediction(r) for r in rows]
        write_json(output / "predictions.json", rows)
        write_json(output / "resolved_config.json", config)
        (output / "predictions.jsonl").unlink(missing_ok=True)
        for shard in output.glob("predictions.rank*.jsonl"):
            if shard.stem.removeprefix("predictions.rank").isdigit():
                shard.unlink()
        metrics = evaluate(rows)
        if metrics:
            write_json(output / "metrics.json", compact_metrics(metrics))
            print(f"Saved metrics to {output / 'metrics.json'}")
        else:
            (output / "metrics.json").unlink(missing_ok=True)
            print("No reference labels; skipping evaluation.")
        print(f"Saved {len(rows)} predictions to {output / 'predictions.json'}")
    if torch.distributed.is_initialized():
        torch.distributed.destroy_process_group()


if __name__ == "__main__":
    main()
