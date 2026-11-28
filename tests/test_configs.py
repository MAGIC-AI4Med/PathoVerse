import json
from pathlib import Path

from pathoverse.config import load_config, resolve_sampling, training_data_config


def test_default_config_templates():
    root = Path(__file__).resolve().parents[1]
    folder = root / "configs"
    train = load_config(folder / "train.yaml")
    source = train["train"].get("init_from") or train["train"].get("resume_from")
    assert source or "resampler" in train["model"]
    if train["model"]["trainable"] in ("family_only", "shared_only"):
        assert source

    scratch = load_config(folder / "train_from_scratch.yaml")
    assert not scratch["train"]["init_from"]
    assert not scratch["train"]["resume_from"]
    assert scratch["model"]["trainable"] == "all"
    assert "resampler" in scratch["model"]
    assert "lora" in scratch["model"]

    test = load_config(folder / "test.yaml")
    assert test["checkpoint"]
    assert test["data"]["path"]
    assert test["test"]["output"]
    assert len(json.loads((root / "examples/predict.json").read_text())) == 3


def test_sampling_recipe_preserves_defaults_and_allows_advanced_overrides():
    original = {
        "family_weights": {"mcqa": 0.35, "regression": 0.62, "survival": 0.03},
        "size_alpha": 0.5,
        "original_mix_by_family": {"mcqa": 0.6, "regression": 1.0, "survival": 1.0},
        "subfamily_weights_by_family": {
            "regression": {"RNA": 0.25, "protein": 0.40, "immune_infil": 0.35}
        },
        "balance_mcqa_labels": True,
        "label_balance_power": 0.5,
        "min_group_size_for_label_balance": 32,
        "tiny_group_size": 32,
        "tiny_group_max_fraction": 0.05,
        "max_unit_repeats_per_epoch": 3,
        "survival_unit": "patient",
        "default_unit": "slide",
        "mix_within_batch": True,
        "cache_dir": ".cache",
    }
    assert resolve_sampling() == original
    assert resolve_sampling(original) == original
    user_options = {
        "family_weights": {"mcqa": 0.5, "regression": 0.5},
        "size_alpha": 0.8,
        "balance_mcqa_labels": False,
    }
    resolved = resolve_sampling(user_options, cache_dir="my-cache")
    assert resolved == {**original, **user_options, "cache_dir": "my-cache"}
    assert (
        resolve_sampling({"cache_dir": None}, cache_dir="my-cache")["cache_dir"] is None
    )
    assert resolve_sampling() == original


def test_training_data_config_ignores_only_inference_crop_for_legacy_resume():
    original = {
        "path": "train.json",
        "load_patch": True,
        "crop_scale": [0.25, 0.5],
        "crop_ratio": [0.8, 1.2],
        "max_crop_cells": 9216,
    }
    legacy = dict(original, test_crop_size=96)
    assert training_data_config(legacy) == training_data_config(original) == original
    assert legacy["test_crop_size"] == 96
    assert training_data_config(dict(original, load_patch=False)) != original
