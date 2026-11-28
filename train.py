"""Train PathoVerse."""

import argparse
import json
import logging
import math
import shutil
from contextlib import nullcontext
from functools import partial
from pathlib import Path

import torch
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, Sampler
from tqdm import tqdm
from transformers.utils import logging as hf_logging

from pathoverse.checkpoint import (
    FULL_FORMAT_VERSION,
    load_model_weights,
    read_model_payload,
    restore_rng,
    rng_state,
    save_model,
)
from pathoverse.config import load_config, resolve_sampling, training_data_config
from pathoverse.data import PathologyDataset, collate
from pathoverse.model import PathoVerse
from pathoverse.parallel import (
    clip_sharded_grad_norm,
    load_replicated_optimizer,
    load_sharded_optimizer,
    save_sharded_optimizer,
    shard_model,
    strategy_for,
    use_fsdp,
)
from pathoverse.runtime import barrier, get_dist_info, move_to, setup
from pathoverse.sampler import EffectiveBalancedSampler


class DrawSampler(Sampler):
    """Resume from a draw offset without loading discarded HDF5 files."""

    def __init__(self, sampler, start=0):
        self.sampler, self.start = sampler, start

    def __iter__(self):
        for draw, index in enumerate(self.sampler):
            if draw >= self.start:
                yield index, draw

    def __len__(self):
        return max(0, len(self.sampler) - self.start)


def parameter_groups(model, config):
    groups = {}
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        multiplier = (
            config["vision_lr_multiplier"]
            if name.startswith(("patch_resampler.", "wsi_projector."))
            else (config["family_lr_multiplier"] if ".family_lora." in name else 1.0)
        )
        groups.setdefault(multiplier, []).append(param)
    if not groups:
        raise ValueError("No trainable parameters")
    return [
        {"params": params, "lr": config["learning_rate"] * multiplier}
        for multiplier, params in groups.items()
    ]


def save_checkpoint(
    model, optimizer, output, epoch, next_batch, step, config, scheduler
):
    rank, world = get_dist_info()
    sharded = use_fsdp(strategy_for(config["train"]), world)
    path = output / f"step_{step:08d}"
    path.mkdir(parents=True, exist_ok=True)
    torch.save(rng_state(), path / f"rng_rank{rank}.pt")
    if sharded:
        save_model(model, path / "model", sharded=True)
        optimizer_state = {
            "optimizer_sharded": save_sharded_optimizer(optimizer, path / "optimizer")
        }
    elif rank == 0:
        save_model(model, path / "model")
        optimizer_state = {"optimizer": optimizer.state_dict()}
    if rank == 0:
        torch.save(
            {
                "format_version": 2 if sharded else 1,
                "epoch": epoch,
                "next_batch": next_batch,
                "step": step,
                **optimizer_state,
                "scheduler": scheduler.state_dict(),
                "config": config,
            },
            path / "training.pt",
        )
        (output / "latest").write_text(path.name + "\n")
    barrier()
    if rank == 0:
        checkpoints = sorted(output.glob("step_*"))
        for old in checkpoints[: -config["train"]["keep_checkpoints"]]:
            if old.is_dir():
                shutil.rmtree(old)
    barrier()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/train.yaml")
    parser.add_argument(
        "--strategy", choices=("ddp", "fsdp"), help="Override train.strategy"
    )
    parser.add_argument(
        "--stop-after",
        type=int,
        help="Stop after this optimizer step without changing the planned LR schedule",
    )
    args = parser.parse_args()
    config = load_config(args.config)
    config["data"] = training_data_config(config["data"])
    config["sampling"] = resolve_sampling(
        config.get("sampling"), cache_dir=config["data"].get("cache_dir", ".cache")
    )
    train = config["train"]
    strategy = strategy_for(train, args.strategy)
    if train.get("init_from") and train.get("resume_from"):
        raise ValueError("init_from and resume_from are mutually exclusive")
    source = (
        Path(train["resume_from"]) / "model"
        if train.get("resume_from")
        else train.get("init_from")
    )
    source_is_full = False
    if source:
        payload = read_model_payload(source)
        source_is_full = payload["format_version"] == FULL_FORMAT_VERSION
        model_config = payload["model"]
        model_config.update(config["model"])
        config["model"] = model_config
    if config["model"]["trainable"] in ("family_only", "shared_only") and not (
        train.get("init_from") or train.get("resume_from")
    ):
        raise ValueError(
            "Partial LoRA tuning requires initialized shared/visual/head weights: set init_from or resume_from"
        )
    device = setup(train["seed"])
    rank, world = get_dist_info()
    if rank != 0:
        hf_logging.disable_progress_bar()
    sharded = use_fsdp(strategy, world)
    model_device = torch.device("cpu") if sharded else device
    logging.basicConfig(
        level=logging.INFO if rank == 0 else logging.WARNING,
        format="%(asctime)s %(message)s",
    )
    output = Path(train["output"])
    output.mkdir(parents=True, exist_ok=True)
    if rank == 0:
        logging.info("Loading backbone")
    model = PathoVerse(
        config["model"],
        device=model_device,
        # Preserve full-checkpoint precision during adapter-only fine-tuning.
        backbone_dtype=torch.float32 if source_is_full else None,
    ).to(model_device)
    if source and rank == 0:
        logging.info("Loading PathoVerse checkpoint")
    if train.get("init_from"):
        load_model_weights(model, train["init_from"], allow_alignment=True)
    if train.get("resume_from"):
        load_model_weights(model, Path(train["resume_from"]) / "model")
    if sharded:
        shard_model(model)
    data_config = dict(config["data"], wsi_sources=config["model"]["wsi_sources"])
    dataset = PathologyDataset(
        data_config["path"],
        model.tokenizer,
        data_config,
        training=True,
        seed=train["seed"],
        progress=True,
    )
    config["data_fingerprint"] = dataset.text_cache_key
    config["world_size"] = world
    sampler = EffectiveBalancedSampler(
        dataset,
        batch_size=train["batch_size"],
        seed=train["seed"],
        **config["sampling"],
    )
    batches = math.ceil(len(sampler) / train["batch_size"])
    accumulation = train["gradient_accumulation"]
    if batches % accumulation:
        raise ValueError(
            "Batches per epoch must be divisible by gradient_accumulation; adjust batch size or accumulation"
        )
    steps_per_epoch = batches // accumulation
    total_steps = min(
        train.get("max_steps") or steps_per_epoch * train["epochs"],
        steps_per_epoch * train["epochs"],
    )
    warmup = max(1, round(total_steps * train["warmup_ratio"]))
    optimizer = torch.optim.AdamW(
        parameter_groups(model, train),
        betas=train["betas"],
        weight_decay=train["weight_decay"],
    )

    def lr_factor(step):
        if step < warmup:
            return 1e-4 + (1 - 1e-4) * step / warmup
        return 0.5 * (
            1
            + math.cos(
                math.pi * min(1.0, (step - warmup) / max(1, total_steps - warmup))
            )
        )

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_factor)
    epoch_start, batch_start, step = 0, 0, 0
    resume_rng = None
    if train.get("resume_from"):
        state = torch.load(
            Path(train["resume_from"]) / "training.pt",
            map_location="cpu",
            weights_only=False,
        )
        if state.get("format_version") not in (1, 2):
            raise ValueError("Unsupported training checkpoint format")
        old = state["config"]
        old["data"] = training_data_config(old["data"])
        sampler.version = old.get("sampler_version", 1)
        if sampler.version not in (1, 2):
            raise ValueError(f"Unsupported sampler version: {sampler.version}")
        for section in ("model", "data", "sampling", "data_fingerprint", "world_size"):
            if old[section] != config[section]:
                raise ValueError(
                    f"Resume requires the original {section} configuration"
                )
        for key in (
            "batch_size",
            "gradient_accumulation",
            "epochs",
            "max_steps",
            "learning_rate",
            "warmup_ratio",
            "weight_decay",
            "betas",
            "vision_lr_multiplier",
            "family_lr_multiplier",
            "grad_clip",
            "seed",
        ):
            if old["train"][key] != train[key]:
                raise ValueError(f"Resume cannot change train.{key}")
        if "optimizer_sharded" in state:
            load_sharded_optimizer(
                optimizer,
                Path(train["resume_from"]) / "optimizer",
                state["optimizer_sharded"],
            )
        else:
            load_replicated_optimizer(optimizer, state["optimizer"], fsdp=sharded)
        scheduler.load_state_dict(state["scheduler"])
        epoch_start, batch_start, step = (
            state["epoch"],
            state["next_batch"],
            state["step"],
        )
        resume_rng = torch.load(
            Path(train["resume_from"]) / f"rng_rank{rank}.pt", weights_only=False
        )
    config["sampler_version"] = sampler.version
    if rank == 0:
        (output / "resolved_config.json").write_text(
            json.dumps(config, indent=2) + "\n"
        )
        logging.info(
            "Trainable parameters: %s; optimizer steps: %s; world size: %s; strategy: %s",
            f"{sum(p.numel() for p in model.parameters() if p.requires_grad):,}",
            total_steps,
            world,
            strategy if world > 1 else "single",
        )
    runner = (
        DistributedDataParallel(
            model,
            device_ids=[device.index],
            broadcast_buffers=False,
            find_unused_parameters=True,
        )
        if world > 1 and not sharded
        else model
    )
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer.zero_grad(set_to_none=True)
    runner.train()
    last_saved = step if train.get("resume_from") else -1
    last_epoch, next_batch = epoch_start, batch_start
    stop = min(args.stop_after or total_steps, total_steps)
    if step < stop:
        sampler.prepare()
    with tqdm(
        total=max(stop, step),
        initial=step,
        desc="Training",
        unit="step",
        disable=rank != 0,
        dynamic_ncols=True,
        mininterval=1,
    ) as progress:
        for epoch in range(epoch_start, train["epochs"]):
            if step >= stop:
                break
            dataset.epoch = epoch
            sampler.set_epoch(epoch)
            start = batch_start if epoch == epoch_start else 0
            draws = DrawSampler(sampler, start * train["batch_size"])
            loader = DataLoader(
                dataset,
                batch_size=train["batch_size"],
                sampler=draws,
                num_workers=train["workers"],
                multiprocessing_context="spawn" if train["workers"] else None,
                pin_memory=True,
                collate_fn=partial(collate, pad_id=model.llm.config.pad_token_id),
                generator=torch.Generator().manual_seed(train["seed"] + epoch),
            )
            if resume_rng is not None:
                restore_rng(resume_rng)
                resume_rng = None
            for batch_number, batch in enumerate(loader, start=start):
                boundary = (batch_number + 1) % accumulation == 0
                # FSDP accumulates reduced shards each microbatch, not full gradients.
                sync = (
                    runner.no_sync()
                    if world > 1 and not sharded and not boundary
                    else nullcontext()
                )
                with sync:
                    result = runner(move_to(batch, device))
                    finite = torch.isfinite(result["loss"]).to(torch.int32)
                    if world > 1:
                        torch.distributed.all_reduce(
                            finite, op=torch.distributed.ReduceOp.MIN
                        )
                    if not finite:
                        raise FloatingPointError(
                            f"Nonfinite loss at epoch {epoch}, batch {batch_number}"
                        )
                    (result["loss"] / accumulation).backward()
                last_epoch, next_batch = epoch, batch_number + 1
                if not boundary:
                    continue
                grad_norm = (
                    clip_sharded_grad_norm(
                        trainable, train["grad_clip"] or math.inf, device
                    )
                    if sharded
                    else float(
                        torch.nn.utils.clip_grad_norm_(
                            trainable,
                            train["grad_clip"] or math.inf,
                            error_if_nonfinite=True,
                        )
                    )
                )
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                step += 1
                scheduler.step()
                if step % train["log_every"] == 0 or step == 1:
                    record = {
                        "step": step,
                        "epoch": epoch,
                        **{k: float(v.detach()) for k, v in result.items()},
                        "lr": scheduler.get_last_lr(),
                        "peak_memory_gb": torch.cuda.max_memory_allocated() / 1e9,
                        "grad_norm": grad_norm,
                    }
                    if rank == 0:
                        progress.set_postfix(
                            loss=f"{record['loss']:.4f}",
                            lr=f"{record['lr'][0]:.2e}",
                            refresh=False,
                        )
                        with (output / "train.jsonl").open("a") as f:
                            f.write(json.dumps(record) + "\n")
                progress.update(1)
                if step % train["save_every"] == 0 or step >= stop:
                    progress.set_description("Saving checkpoint")
                    save_checkpoint(
                        model,
                        optimizer,
                        output,
                        epoch,
                        next_batch,
                        step,
                        config,
                        scheduler,
                    )
                    last_saved = step
                    progress.set_description("Training")
                if step >= stop:
                    break
        if last_saved != step:
            progress.set_description("Saving checkpoint")
            save_checkpoint(
                model,
                optimizer,
                output,
                last_epoch,
                next_batch,
                step,
                config,
                scheduler,
            )
    if rank == 0:
        logging.info(
            "Finished at step %s. Model: %s/step_%08d/model", step, output, step
        )
    if torch.distributed.is_initialized():
        torch.distributed.destroy_process_group()


if __name__ == "__main__":
    main()
