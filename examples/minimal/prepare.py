"""Create synthetic inputs and a small Qwen3.5 for a minimal training example.

Run from the repository root on one CUDA GPU, in a fresh output directory:

  python examples/minimal/prepare.py
  python train.py --config runs/minimal/train.yaml
  python test.py --config runs/minimal/test.yaml
  python examples/minimal/verify.py
"""

import argparse
import json
from pathlib import Path

import h5py
import numpy as np
import torch
import yaml
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import (
    PreTrainedTokenizerFast,
    Qwen3_5Config,
    Qwen3_5ForConditionalGeneration,
)


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--output", default="runs/minimal")
    args = parser.parse_args()
    root = Path(args.output)
    root.mkdir(parents=True, exist_ok=True)
    if (root / "train").exists():
        raise FileExistsError("Choose a fresh --output directory for a new run")
    torch.manual_seed(42)
    rng = np.random.default_rng(42)

    special = [
        "<pad>", "<unk>", "<|im_start|>", "<|im_end|>",
        "<|vision_start|>", "<|vision_end|>", "<|image_pad|>", "<|video_pad|>",
        "<REG>", "<SRV>", "<|endoftext|>",
    ]
    words = "user assistant value number score survival risk hazard A B A) B) low high What is the tumor class expression protein immune outcome ? <QUESTION> <CHOICES>".split()
    vocab = {word: i for i, word in enumerate(dict.fromkeys(special + words))}
    backend = Tokenizer(models.WordLevel(vocab, unk_token="<unk>"))
    backend.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=backend, pad_token="<pad>", unk_token="<unk>",
        eos_token="<|im_end|>", additional_special_tokens=special[2:],
    )
    config = Qwen3_5Config(
        text_config=dict(
            vocab_size=len(tokenizer), hidden_size=64, intermediate_size=128,
            num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
            head_dim=16, linear_key_head_dim=16, linear_value_head_dim=16,
            linear_num_key_heads=2, linear_num_value_heads=4,
            layer_types=["linear_attention", "full_attention"],
            max_position_embeddings=512, pad_token_id=vocab["<pad>"],
            eos_token_id=vocab["<|im_end|>"],
            rope_parameters=dict(rope_type="default", rope_theta=10000.0,
                                 partial_rotary_factor=1.0, mrope_section=[3, 3, 2]),
        ),
        vision_config=dict(depth=1, hidden_size=32, intermediate_size=64,
                           num_heads=4, out_hidden_size=64, num_position_embeddings=16),
        image_token_id=vocab["<|image_pad|>"], video_token_id=vocab["<|video_pad|>"],
        vision_start_token_id=vocab["<|vision_start|>"],
        vision_end_token_id=vocab["<|vision_end|>"],
    )
    backbone = root / "backbone"
    Qwen3_5ForConditionalGeneration(config).save_pretrained(backbone)
    tokenizer.save_pretrained(backbone)

    routes = [
        ("morphology_clinicopathology", "mcqa::class", "tumor class"),
        ("molecular_biomarker", "mcqa::biomarker", "tumor class"),
        ("transcriptomic_program", "regression::RNA", "expression score"),
        ("protein_program", "regression::protein", "protein score"),
        ("immune_microenvironment", "regression::immune_infil", "immune score"),
        ("outcome", "survival::OS", "survival risk"),
    ]
    for split, count in [("train", 4), ("test", 2)]:
        rows = []
        for i in range(count):
            case = f"synthetic-{split}-{i}"
            patch = root / "features" / "patch_features_keep" / f"{case}.h5"
            patch.parent.mkdir(parents=True, exist_ok=True)
            with h5py.File(patch, "w") as f:
                f["features"] = rng.normal(size=(16, 768)).astype("float32")
                f["coords"] = np.array([(x * 256, y * 256) for y in range(4) for x in range(4)])
                f["coords"].attrs["patch_size_level0"] = 256
            globals_ = []
            for source, dim in [("titan", 768), ("prism", 1280), ("gigapath", 768), ("chief", 768)]:
                path = root / "features" / f"slide_features_{source}" / f"{case}.h5"
                path.parent.mkdir(parents=True, exist_ok=True)
                with h5py.File(path, "w") as f:
                    f["features"] = rng.normal(size=(1, dim)).astype("float32")
                globals_.append(str(path))
            for route, category, query in routes:
                question = f"<image>\n<QUESTION>\nWhat is the {query} ?"
                answer, regression, survival = "<SRV>", None, None
                if category.startswith("mcqa"):
                    question += "\n<CHOICES>\nA) low\nB) high"
                    answer = "A) low" if i % 2 == 0 else "B) high"
                elif category.startswith("regression"):
                    answer, regression = "<REG>", float(i) / 4
                else:
                    survival = dict(time=float(i + 1), event=1, endpoint="OS",
                                    bins=dict(target_y=[int(j == i % 6) for j in range(6)],
                                              at_risk_mask=[int(j <= i % 6) for j in range(6)]))
                rows.append(dict(
                    id=f"{case}-{route}", case_id=case, slide_id=case,
                    category=category, route_family=route, project="SYNTHETIC",
                    image=[str(patch)], wsi_features=globals_,
                    conversations=[{"from": "human", "value": question}, {"from": "gpt", "value": answer}],
                    regression_targets=regression, survival_targets=survival,
                ))
        (root / f"{split}.json").write_text(json.dumps(rows, indent=2) + "\n")

    train = yaml.safe_load(Path("configs/train_from_scratch.yaml").read_text())
    model = train["model"]
    model.update(backbone=str(backbone), attention_backend="sdpa", trainable="all",
                 patch_dropout=0.0, wsi_modality_dropout=0.0, wsi_dropout=0.0, survival_dropout=0.0)
    model["resampler"].update(resampler_dim=32, num_heads=4, num_layers=1, dropout=0.0)
    model["lora"] = dict(rank=2, alpha=2, dropout=0.0)
    train["data"].update(path=str(root / "train.json"), cache_dir=str(root / "cache"),
                         max_length=512, crop_scale=[1.0, 1.0], crop_ratio=[1.0, 1.0],
                         max_crop_cells=16)
    train["sampling"].update(family_weights=dict(mcqa=1.0, regression=1.0, survival=1.0),
                             tiny_group_max_fraction=1.0, cache_dir=str(root / "cache"))
    train["train"].update(output=str(root / "train"), init_from=None, epochs=2,
                          max_steps=2, batch_size=6, workers=0, learning_rate=1e-3,
                          gradient_accumulation=2,
                          vision_lr_multiplier=1.0, save_every=1, log_every=1)
    (root / "train.yaml").write_text(yaml.safe_dump(train, sort_keys=False))
    test = dict(
        checkpoint=str(root / "train/step_00000002/model"), backbone=str(backbone),
        data=dict(train["data"], path=str(root / "test.json"), test_crop_size=4),
        test=dict(output=str(root / "test"), batch_size=2, workers=0, max_new_tokens=4, seed=42),
    )
    (root / "test.yaml").write_text(yaml.safe_dump(test, sort_keys=False))
    print(f"Prepared {root}: 24 training / 12 test questions; synthetic features only.")


if __name__ == "__main__":
    main()
