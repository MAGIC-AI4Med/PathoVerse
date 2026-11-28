"""Load and resolve YAML configurations."""

from pathlib import Path

import yaml


def load_config(path):
    config = yaml.safe_load(Path(path).read_text())
    if not isinstance(config, dict):
        raise ValueError("Configuration must be a mapping")
    return config


def training_data_config(data):
    """Exclude the inference-only crop size, including in legacy resume configs."""
    return {key: value for key, value in data.items() if key != "test_crop_size"}


def resolve_sampling(overrides=None, *, cache_dir=".cache"):
    """Expand the training recipe before saving or comparing resolved configs."""
    defaults = {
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
        "cache_dir": cache_dir,
    }
    if overrides is not None:
        if not isinstance(overrides, dict):
            raise ValueError("sampling must be a mapping")
        defaults.update(overrides)
    return defaults
