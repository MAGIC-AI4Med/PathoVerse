"""JSON questions and precomputed HDF5 features; no image encoder is required."""

import hashlib
import json
import math
from functools import partial

import h5py
import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset

from .inputs import IGNORE, IMAGE
from .records import JsonRecords
from .routed_lora import ROUTE_FAMILIES

WSI_DIMS = {"titan": 768, "prism": 1280, "gigapath": 768, "chief": 768}


def encode_sample(row, tokenizer, training, max_length):
    messages = row["conversations"]
    if len(messages) != 2 or [x["from"] for x in messages] != ["human", "gpt"]:
        raise ValueError(f"{row['id']}: expected one human question and one gpt answer")
    question = messages[0]["value"]
    if "<image>" in question:
        question = "<image>\n" + question.replace("<image>", "").strip()
    prompt = f"<|im_start|>user\n{question}<|im_end|>\n<|im_start|>assistant\n"
    ids = []
    for i, chunk in enumerate(prompt.split("<image>")):
        if i:
            ids.append(IMAGE)
        ids.extend(tokenizer.encode(chunk, add_special_tokens=False))
    # Preserve the separator without exposing the reference answer.
    separator = tokenizer.encode("\n", add_special_tokens=False)
    context = [i for i in ids if i != IMAGE] + separator
    labels = [IGNORE] * len(ids)
    if training:
        answer = tokenizer.encode(
            messages[1]["value"] + "<|im_end|>", add_special_tokens=False
        )
        ids += answer + separator
        labels += answer + [IGNORE] * len(separator)
    if len(ids) > max_length:
        raise ValueError(
            f"{row['id']}: {len(ids)} tokens exceed max_length={max_length}; refusing to truncate supervision"
        )
    return {"input_ids": ids, "labels": labels, "context_ids": context}


def crop_bounds(height, width, training, cfg, generator):
    if not training:
        size = cfg.get("test_crop_size", 96)
        if size is None:
            return 0, 0, height, width
        return (
            (max(height, size) - size) // 2,
            (max(width, size) - size) // 2,
            size,
            size,
        )
    scale, ratio = cfg.get("crop_scale", [0.25, 0.5]), cfg.get("crop_ratio", [0.8, 1.2])
    log_ratio = torch.log(torch.tensor(ratio))
    for _ in range(10):
        area = (
            height * width * torch.empty(1).uniform_(*scale, generator=generator).item()
        )
        aspect = torch.exp(
            torch.empty(1).uniform_(*log_ratio.tolist(), generator=generator)
        ).item()
        w, h = round(math.sqrt(area * aspect)), round(math.sqrt(area / aspect))
        if 0 < w <= width and 0 < h <= height:
            top = torch.randint(height - h + 1, (), generator=generator).item()
            left = torch.randint(width - w + 1, (), generator=generator).item()
            break
    else:
        aspect = width / height
        w, h = (
            (width, round(width / ratio[0]))
            if aspect < ratio[0]
            else (
                (round(height * ratio[1]), height)
                if aspect > ratio[1]
                else (width, height)
            )
        )
        top, left = (height - h) // 2, (width - w) // 2
    limit = cfg.get("max_crop_cells", 9216)
    if limit and h * w > limit:
        new_h = min(int(math.sqrt(limit / (w / h))), h)
        new_w = min(int(new_h * (w / h)), w)
        top += torch.randint(h - new_h + 1, (), generator=generator).item()
        left += torch.randint(w - new_w + 1, (), generator=generator).item()
        h, w = new_h, new_w
    return top, left, h, w


def load_patch(path, training, cfg, generator):
    with h5py.File(path) as f:
        values = torch.from_numpy(f["features"][:].astype(np.float32))
        coords = torch.from_numpy(f["coords"][:].astype(np.int64))
        patch_size = int(f["coords"].attrs.get("patch_size_level0", 512))
    if not len(values) or values.ndim != 2 or not torch.isfinite(values).all():
        raise ValueError(f"Empty, malformed or nonfinite patch features: {path}")
    cells = coords // patch_size
    cells -= cells.min(0).values
    width, height = (cells.max(0).values + 1).tolist()
    top, left, h, w = crop_bounds(height, width, training, cfg, generator)
    inside = (
        (cells[:, 0] >= left)
        & (cells[:, 0] < left + w)
        & (cells[:, 1] >= top)
        & (cells[:, 1] < top + h)
    )
    if not training and not inside.any():
        # Anchor an empty crop on the nearest real patch.
        center = torch.tensor([(max(width, w) - 1) / 2, (max(height, h) - 1) / 2])
        anchor = cells[(cells.float() - center).square().sum(1).argmin()]
        left = min(max(int(anchor[0]) - w // 2, 0), max(width, w) - w)
        top = min(max(int(anchor[1]) - h // 2, 0), max(height, h) - h)
        inside = (
            (cells[:, 0] >= left)
            & (cells[:, 0] < left + w)
            & (cells[:, 1] >= top)
            & (cells[:, 1] < top + h)
        )
    grid = torch.zeros(values.shape[1], h, w)
    selected = inside.nonzero().flatten()
    x, y = cells[selected, 0] - left, cells[selected, 1] - top
    grid[:, y, x] = values[selected].T
    return grid


def load_global(path, dim):
    with h5py.File(path) as f:
        keys = (
            "feature",
            "features",
            "embedding",
            "embeddings",
            "feat",
            "slide_feature",
            "wsi_feature",
            "global_feature",
        )
        key = next((k for k in keys if k in f), None)
        if key is None:
            raise KeyError(f"No global feature dataset in {path}")
        value = np.asarray(f[key][:], dtype=np.float32)
    if value.ndim == 2:
        value = value.mean(axis=0)
    value = torch.from_numpy(value.reshape(-1))
    if value.shape != (dim,) or not torch.isfinite(value).all():
        raise ValueError(
            f"Expected finite {dim}-dimensional global feature in {path}, got {tuple(value.shape)}"
        )
    return value


class PathologyDataset(Dataset):
    def __init__(
        self, path, tokenizer, config, training=False, seed=42, *, progress=False
    ):
        self.config, self.training, self.seed, self.epoch = config, training, seed, 0
        cache_dir = config.get("cache_dir", ".cache")
        self.rows = JsonRecords(path, cache_dir, progress=progress)
        self.sources = config.get("wsi_sources", list(WSI_DIMS))
        self.text_cache_key = self.rows.fingerprint
        self.tokenizer = tokenizer
        self.encode = partial(
            encode_sample,
            tokenizer=tokenizer,
            training=training,
            max_length=config.get("max_length", 256000),
        )
        self.tokens = None
        backend = getattr(tokenizer, "backend_tokenizer", None)
        if backend is not None:
            # Hash the full tokenizer (including added task tokens) and encoding
            # mode. Bump the template version when encode_sample is changed.
            key = hashlib.sha256(
                json.dumps(
                    [
                        "chat-template-v1",
                        self.text_cache_key,
                        type(tokenizer).__name__,
                        backend.to_str(),
                        getattr(tokenizer, "split_special_tokens", False),
                        training,
                        config.get("max_length", 256000),
                    ]
                ).encode()
            ).hexdigest()
            self.tokens = JsonRecords.mapped(
                self.rows, self.encode, cache_dir, key, progress=progress
            )

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        # Draw positions give repeated rows distinct, reproducible crops.
        draw = index
        if isinstance(index, tuple):
            index, draw = index
        row = self.rows[index]
        if row.get("route_family") not in ROUTE_FAMILIES:
            raise ValueError(f"Invalid route_family in {row.get('id')}")
        if row["category"].split("::")[0] not in ("mcqa", "regression", "survival"):
            raise ValueError(f"Unsupported task: {row['category']}")
        sample = dict(
            self.tokens[index] if self.tokens is not None else self.encode(row),
            metadata=row,
            row_index=index,
            route_family=ROUTE_FAMILIES.index(row["route_family"]),
        )
        generator = torch.Generator().manual_seed(
            self.seed + self.epoch * 1000000007 + int(draw)
        )
        paths = row.get("image") or []
        paths = [paths] if isinstance(paths, str) else paths
        sample["patches"] = []
        if self.config.get("load_patch", True):
            for path in paths:
                grid = load_patch(path, self.training, self.config, generator)
                sample["patches"].append(grid)
        sample["wsi_features"] = []
        for source in self.sources:
            matches = [
                p for p in row["wsi_features"] if f"slide_features_{source}" in p
            ]
            if len(matches) != 1:
                raise ValueError(
                    f"{row['id']}: expected exactly one {source} feature path"
                )
            sample["wsi_features"].append(load_global(matches[0], WSI_DIMS[source]))
        return sample


def collate(samples, pad_id=0):
    result = {
        "metadata": [s["metadata"] for s in samples],
        "row_indices": [s["row_index"] for s in samples],
        "route_family": torch.tensor([s["route_family"] for s in samples]),
    }
    for key, pad in [
        ("input_ids", pad_id),
        ("labels", IGNORE),
        ("context_ids", pad_id),
    ]:
        seq = [torch.tensor(s[key], dtype=torch.long) for s in samples]
        result[key] = pad_sequence(seq, batch_first=True, padding_value=pad)
        if key != "labels":
            result["attention_mask" if key == "input_ids" else "context_mask"] = (
                pad_sequence(
                    [torch.ones(len(x), dtype=torch.bool) for x in seq],
                    batch_first=True,
                )
            )
    patches = [p for s in samples for p in s["patches"]]
    result["image_batch_indices"] = torch.tensor(
        [i for i, s in enumerate(samples) for _ in s["patches"]], dtype=torch.long
    )
    result["features"], result["feature_shapes"] = None, None
    if patches:
        c, h, w = (
            patches[0].shape[0],
            max(p.shape[1] for p in patches),
            max(p.shape[2] for p in patches),
        )
        result["features"] = torch.zeros(len(patches), c, h, w)
        result["feature_shapes"] = torch.tensor([p.shape[1:] for p in patches])
        for i, p in enumerate(patches):
            result["features"][i, :, : p.shape[1], : p.shape[2]] = p
    result["wsi_features"] = [
        torch.stack([s["wsi_features"][i] for s in samples])
        for i in range(len(samples[0]["wsi_features"]))
    ]
    regression = [s["metadata"].get("regression_targets") for s in samples]
    result["regression_targets"] = torch.tensor(
        [
            float("nan") if x is None else float(x[0] if isinstance(x, list) else x)
            for x in regression
        ]
    )
    result["survival_targets"] = [
        s["metadata"].get("survival_targets") for s in samples
    ]
    return result
